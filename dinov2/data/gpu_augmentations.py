# GPU-batched 3D data augmentation filters and vectorized iBOT 3D mask generation
# for 3DINO pretraining. Offloads heavy 3D Gaussian smooth/sharpen, 3D FFT Gibbs
# noise, histogram shift, contrast, flips/rotations, and mask sampling from CPU
# DataLoader workers onto CUDA.

from __future__ import annotations

import logging
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .augmentations import RandomResizedCrop3d

logger = logging.getLogger("dinov2")


class CPUCropOnlyDINO3d:
    """Lightweight CPU-side multi-crop transform paired with ``GPUDataAugmentationDINO3d``.

    Runs ONLY ``RandomResizedCrop3d`` on CPU (handling arbitrary raw scan shapes)
    and defers all 3D flips, 90-degree rotations, contrast/noise/histogram warps,
    3D Gaussian smooth/sharpen convolutions, and 3D FFT Gibbs noise to GPU.
    """

    def __init__(
        self,
        global_crops_in_slice_scale,
        global_crops_cross_slice_scale,
        local_crops_in_slice_scale,
        local_crops_cross_slice_scale,
        local_crops_number: int,
        global_crops_size: int = 96,
        local_crops_size: int = 48,
    ) -> None:
        self.local_crops_number = local_crops_number
        self.global_crop = RandomResizedCrop3d(
            global_crops_size,
            in_slice_scale=global_crops_in_slice_scale,
            cross_slice_scale=global_crops_cross_slice_scale,
        )
        self.local_crop = RandomResizedCrop3d(
            local_crops_size,
            in_slice_scale=local_crops_in_slice_scale,
            cross_slice_scale=local_crops_cross_slice_scale,
        )

    def __call__(self, image: torch.Tensor):
        if not isinstance(image, torch.Tensor):
            image = torch.as_tensor(image)
        if image.dtype not in (torch.float16, torch.float32, torch.bfloat16):
            image = image.float()
        # Ensure contiguous tensor before slicing/interpolation
        if not image.is_contiguous():
            image = image.contiguous()

        # Interpolate on CPU requires float32 on older PyTorch builds
        work = image.float() if image.dtype == torch.float16 else image

        global_crop_1 = self.global_crop(work)
        global_crop_2 = self.global_crop(work)
        local_crops = [self.local_crop(work) for _ in range(self.local_crops_number)]

        output = {
            "global_crops": [global_crop_1, global_crop_2],
            "global_crops_teacher": [global_crop_1, global_crop_2],
            "local_crops": local_crops,
            "offsets": (),
        }
        return output, None


def _build_1d_gaussian_kernels(
    sigmas: torch.Tensor,
    truncate: float = 4.0,
    max_radius: int = 8,
) -> Tuple[torch.Tensor, int]:
    """Build normalized 1D Gaussian kernels of shape ``(M, 1, K)`` for per-sample ``sigmas``."""
    device = sigmas.device
    max_sigma = float(sigmas.max().item())
    radius = max(1, min(max_radius, int(math.ceil(truncate * max_sigma))))
    coords = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)  # (K,)
    denom = (2.0 * sigmas.clamp(min=1e-4).pow(2)).unsqueeze(1)  # (M, 1)
    weights = torch.exp(-(coords.unsqueeze(0).pow(2)) / denom)  # (M, K)
    weights = weights / weights.sum(dim=1, keepdim=True).clamp(min=1e-8)
    return weights.unsqueeze(1), radius  # (M, 1, K)


def gaussian_smooth_3d_batched(
    x: torch.Tensor,
    sigma_x: torch.Tensor,
    sigma_y: torch.Tensor,
    sigma_z: torch.Tensor,
    truncate: float = 4.0,
) -> torch.Tensor:
    """Apply per-sample separable 3D Gaussian smoothing on ``(M, 1, H, W, D)`` via grouped Conv3d.

    Uses three 1D grouped convolutions along D, W, and H — mathematically equivalent
    to dense 3D Gaussian filtering at O(K) instead of O(K^3) cost per voxel.
    """
    m, c, h, w, d = x.shape
    if m == 0:
        return x
    assert c == 1, f"Expected single-channel 3D volume, got C={c}"

    kx, rx = _build_1d_gaussian_kernels(sigma_x, truncate=truncate)
    ky, ry = _build_1d_gaussian_kernels(sigma_y, truncate=truncate)
    kz, rz = _build_1d_gaussian_kernels(sigma_z, truncate=truncate)

    # Reshape (M, 1, H, W, D) -> (1, M, H, W, D) so groups=M applies unique sigma per sample
    out = x.float().transpose(0, 1)

    # Axis D (dim 4)
    out = F.pad(out, (rz, rz, 0, 0, 0, 0), mode="replicate")
    out = F.conv3d(out, kz.view(m, 1, 1, 1, -1), groups=m)

    # Axis W (dim 3)
    out = F.pad(out, (0, 0, ry, ry, 0, 0), mode="replicate")
    out = F.conv3d(out, ky.view(m, 1, 1, -1, 1), groups=m)

    # Axis H (dim 2)
    out = F.pad(out, (0, 0, 0, 0, rx, rx), mode="replicate")
    out = F.conv3d(out, kx.view(m, 1, -1, 1, 1), groups=m)

    return out.transpose(0, 1).contiguous()


def gaussian_sharpen_3d_batched(
    x: torch.Tensor,
    sigma1_range: Tuple[float, float] = (0.5, 1.0),
    sigma2_range: Tuple[float, float] = (0.5, 0.5),
    alpha_range: Tuple[float, float] = (10.0, 30.0),
) -> torch.Tensor:
    """GPU batched equivalent of MONAI ``RandGaussianSharpen``."""
    m = x.shape[0]
    if m == 0:
        return x
    device = x.device
    s1 = torch.empty(m, 3, device=device).uniform_(*sigma1_range)
    s2 = torch.empty(m, 3, device=device).uniform_(*sigma2_range)
    alpha = torch.empty(m, 1, 1, 1, 1, device=device).uniform_(*alpha_range)

    blurred = gaussian_smooth_3d_batched(x, s1[:, 0], s1[:, 1], s1[:, 2])
    filter_blurred = gaussian_smooth_3d_batched(blurred, s2[:, 0], s2[:, 1], s2[:, 2])
    return blurred + alpha * (blurred - filter_blurred)


def gibbs_noise_3d_batched(
    x: torch.Tensor,
    alpha_range: Tuple[float, float] = (0.0, 1.0),
) -> torch.Tensor:
    """GPU batched 3D Gibbs ringing artifact simulation via cuFFT (``torch.fft.fftn``)."""
    m, _, h, w, d = x.shape
    if m == 0:
        return x
    device = x.device

    # Normalized squared radial k-space coordinates in [0, 1]
    fh = torch.linspace(-1.0, 1.0, h, device=device, dtype=torch.float32)
    fw = torch.linspace(-1.0, 1.0, w, device=device, dtype=torch.float32)
    fd = torch.linspace(-1.0, 1.0, d, device=device, dtype=torch.float32)
    gh, gw, gd = torch.meshgrid(fh, fw, fd, indexing="ij")
    r2 = (gh * gh + gw * gw + gd * gd).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W, D)

    # alpha in [0, 1] controls high-frequency k-space truncation radius (1 - alpha)
    alpha = torch.empty(m, 1, 1, 1, 1, device=device, dtype=torch.float32).uniform_(*alpha_range)
    cutoff2 = (1.0 - alpha).clamp(min=0.05).pow(2) * 3.0  # max r2 at cube corner is 3.0
    k_mask = (r2 <= cutoff2).to(torch.float32)

    kspace = torch.fft.fftshift(torch.fft.fftn(x.float(), dim=(-3, -2, -1)), dim=(-3, -2, -1))
    kspace = kspace * k_mask
    out = torch.fft.ifftn(torch.fft.ifftshift(kspace, dim=(-3, -2, -1)), dim=(-3, -2, -1)).real
    return out


def adjust_contrast_3d_batched(
    x: torch.Tensor,
    gamma_range: Tuple[float, float] = (0.5, 2.0),
) -> torch.Tensor:
    """GPU batched equivalent of MONAI ``RandAdjustContrast``."""
    m = x.shape[0]
    if m == 0:
        return x
    xf = x.float()
    flat = xf.flatten(1)
    x_min = flat.min(dim=1).values.view(m, 1, 1, 1, 1)
    x_max = flat.max(dim=1).values.view(m, 1, 1, 1, 1)
    rng = (x_max - x_min).clamp(min=1e-7)
    gamma = torch.empty(m, 1, 1, 1, 1, device=x.device, dtype=torch.float32).uniform_(*gamma_range)
    norm = ((xf - x_min) / rng).clamp(0.0, 1.0)
    return norm.pow(gamma) * rng + x_min


def histogram_shift_3d_batched(
    x: torch.Tensor,
    num_control_points: int = 10,
) -> torch.Tensor:
    """GPU batched piecewise-linear histogram shift (equivalent to MONAI ``RandHistogramShift``)."""
    m = x.shape[0]
    if m == 0:
        return x
    device = x.device
    xf = x.float()
    flat = xf.flatten(1)  # (M, V)
    x_min = flat.min(dim=1, keepdim=True).values
    x_max = flat.max(dim=1, keepdim=True).values
    rng = (x_max - x_min).clamp(min=1e-7)
    norm = ((flat - x_min) / rng).clamp(0.0, 1.0)

    # Sample sorted random target control values in [0, 1] with fixed endpoints 0 and 1
    k = max(3, num_control_points)
    inner = torch.rand(m, k - 2, device=device, dtype=torch.float32)
    inner_sorted, _ = torch.sort(inner, dim=1)
    zeros = torch.zeros(m, 1, device=device, dtype=torch.float32)
    ones = torch.ones(m, 1, device=device, dtype=torch.float32)
    knots = torch.cat([zeros, inner_sorted, ones], dim=1)  # (M, K)

    scaled = norm * (k - 1)
    idx0 = scaled.floor().long().clamp(0, k - 2)
    idx1 = idx0 + 1
    frac = scaled - idx0.to(torch.float32)

    y0 = torch.gather(knots, 1, idx0)
    y1 = torch.gather(knots, 1, idx1)
    warped = (y0 + frac * (y1 - y0)) * rng + x_min
    return warped.view_as(xf)


class GPUDataAugmentationDINO3d(nn.Module):
    """Batched GPU implementation of ``DataAugmentationDINO3d`` filters.

    Expects cropped tensors ``global_crops`` of shape ``(2 * B, 1, G, G, G)``
    (where first ``B`` are global crop 1 and last ``B`` are global crop 2) and
    ``local_crops`` of shape ``(n_local * B, 1, L, L, L)``.
    """

    def __init__(
        self,
        flip_prob: float = 0.3,
        rot90_prob: float = 0.3,
        gaussian_smooth_sigma: Tuple[float, float] = (0.25, 1.5),
    ) -> None:
        super().__init__()
        self.flip_prob = flip_prob
        self.rot90_prob = rot90_prob
        self.gaussian_smooth_sigma = gaussian_smooth_sigma

    @staticmethod
    def _apply_geometric(x: torch.Tensor, flip_prob: float, rot90_prob: float) -> torch.Tensor:
        b = x.shape[0]
        device = x.device
        out = x.clone()

        # Independent random flips along H, W, D
        for dim in (2, 3, 4):
            sel = torch.rand(b, device=device) < flip_prob
            if bool(sel.any().item()):
                out[sel] = torch.flip(out[sel], dims=(dim,))

        # Independent random 90-degree rotations in (H, W), (W, D), (H, D)
        for dims in ((2, 3), (3, 4), (2, 4)):
            if out.shape[dims[0]] != out.shape[dims[1]]:
                continue
            sel = torch.rand(b, device=device) < rot90_prob
            if bool(sel.any().item()):
                ks = torch.randint(1, 4, (b,), device=device)
                for k in (1, 2, 3):
                    sub = sel & (ks == k)
                    if bool(sub.any().item()):
                        out[sub] = torch.rot90(out[sub], k=k, dims=dims)
        return out

    @staticmethod
    def _apply_intensity_oneof(x: torch.Tensor) -> torch.Tensor:
        """Matches ``OneOf([RandAdjustContrast(0.8), RandGaussianNoise(0.8), RandHistogramShift(0.8)])``."""
        b = x.shape[0]
        device = x.device
        out = x.float()

        choice = torch.randint(0, 3, (b,), device=device)
        apply_mask = torch.rand(b, device=device) < 0.8

        c_mask = (choice == 0) & apply_mask
        if bool(c_mask.any().item()):
            out[c_mask] = adjust_contrast_3d_batched(out[c_mask], gamma_range=(0.5, 2.0))

        n_mask = (choice == 1) & apply_mask
        if bool(n_mask.any().item()):
            m = int(n_mask.sum().item())
            stds = torch.empty(m, 1, 1, 1, 1, device=device).uniform_(0.0, 0.002)
            out[n_mask] = out[n_mask] + torch.randn_like(out[n_mask]) * stds

        h_mask = (choice == 2) & apply_mask
        if bool(h_mask.any().item()):
            out[h_mask] = histogram_shift_3d_batched(out[h_mask], num_control_points=10)

        return out

    def _apply_smooth_or_sharpen(self, x: torch.Tensor, prob: float) -> torch.Tensor:
        b = x.shape[0]
        device = x.device
        out = x.float()
        active = torch.rand(b, device=device) < prob
        if not bool(active.any().item()):
            return out

        use_smooth = active & (torch.rand(b, device=device) < 0.5)
        use_sharpen = active & (~use_smooth)

        if bool(use_smooth.any().item()):
            m = int(use_smooth.sum().item())
            sig = torch.empty(m, 3, device=device).uniform_(*self.gaussian_smooth_sigma)
            out[use_smooth] = gaussian_smooth_3d_batched(out[use_smooth], sig[:, 0], sig[:, 1], sig[:, 2])

        if bool(use_sharpen.any().item()):
            out[use_sharpen] = gaussian_sharpen_3d_batched(out[use_sharpen])

        return out

    @torch.no_grad()
    def forward(
        self,
        global_crops: torch.Tensor,
        local_crops: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        orig_dtype = global_crops.dtype
        half_b = global_crops.shape[0] // 2
        g1, g2 = global_crops[:half_b], global_crops[half_b:]

        # Global crop 1: geometric -> intensity OneOf -> OneOf(Smooth(1.0), Sharpen(1.0))
        g1 = self._apply_geometric(g1, self.flip_prob, self.rot90_prob)
        g1 = self._apply_intensity_oneof(g1)
        g1 = self._apply_smooth_or_sharpen(g1, prob=1.0)

        # Global crop 2: geometric -> intensity OneOf -> OneOf(Smooth(0.1), Sharpen(0.1)) -> Gibbs(0.2)
        g2 = self._apply_geometric(g2, self.flip_prob, self.rot90_prob)
        g2 = self._apply_intensity_oneof(g2)
        g2 = self._apply_smooth_or_sharpen(g2, prob=0.1)
        gibbs_mask = torch.rand(g2.shape[0], device=g2.device) < 0.2
        if bool(gibbs_mask.any().item()):
            g2[gibbs_mask] = gibbs_noise_3d_batched(g2[gibbs_mask])

        out_global = torch.cat([g1, g2], dim=0).to(dtype=orig_dtype)

        out_local = None
        if local_crops is not None and local_crops.numel() > 0:
            loc = self._apply_geometric(local_crops, self.flip_prob, self.rot90_prob)
            loc = self._apply_intensity_oneof(loc)
            smooth_mask = torch.rand(loc.shape[0], device=loc.device) < 0.5
            if bool(smooth_mask.any().item()):
                m = int(smooth_mask.sum().item())
                sig = torch.empty(m, 3, device=loc.device).uniform_(*self.gaussian_smooth_sigma)
                loc[smooth_mask] = gaussian_smooth_3d_batched(loc[smooth_mask], sig[:, 0], sig[:, 1], sig[:, 2])
            out_local = loc.to(dtype=orig_dtype)

        return out_global, out_local


@torch.no_grad()
def generate_masks_gpu(
    batch_size: int,
    n_tokens: int,
    mask_ratio_tuple: Tuple[float, float],
    mask_probability: float,
    device: torch.device,
) -> Dict[str, object]:
    """Vectorized GPU replacement for CPU ``MaskingGenerator3d`` loop in ``collate_data_and_cast``.

    Produces the exact same dictionary fields (``collated_masks``, ``mask_indices_list``,
    ``masks_weight``, ``upperbound``, ``n_masked_patches``) directly on ``device``.
    """
    n_samples_masked = int(batch_size * mask_probability)
    probs = torch.linspace(mask_ratio_tuple[0], mask_ratio_tuple[1], n_samples_masked + 1, device=device)

    counts = torch.zeros(batch_size, dtype=torch.long, device=device)
    upperbound = 0
    if n_samples_masked > 0:
        prob_min = probs[:-1]
        prob_max = probs[1:]
        max_counts = (n_tokens * prob_max).long()
        rand_u = torch.rand(n_samples_masked, device=device)
        sampled_probs = prob_min + rand_u * (prob_max - prob_min)
        counts[:n_samples_masked] = torch.minimum((n_tokens * sampled_probs).long(), max_counts)
        upperbound = int(max_counts.sum().item())

    # Shuffle which batch items receive masks
    perm = torch.randperm(batch_size, device=device)
    counts = counts[perm]

    # Sample `counts[i]` uniform distinct masked tokens per batch item without loops
    rand_scores = torch.rand(batch_size, n_tokens, device=device)
    ranks = torch.argsort(torch.argsort(rand_scores, dim=1), dim=1)
    collated_masks = ranks < counts.unsqueeze(1)  # (B, N) bool

    mask_indices_list = collated_masks.flatten().nonzero(as_tuple=False).flatten()
    masks_weight = (
        (1.0 / collated_masks.sum(-1).clamp(min=1.0))
        .unsqueeze(-1)
        .expand_as(collated_masks)[collated_masks]
    )
    n_masked_patches = torch.full((1,), fill_value=mask_indices_list.shape[0], dtype=torch.long, device=device)

    return {
        "collated_masks": collated_masks,
        "mask_indices_list": mask_indices_list,
        "masks_weight": masks_weight,
        "upperbound": upperbound,
        "n_masked_patches": n_masked_patches,
    }
