# GPU-batched 3D data augmentation filters and vectorized iBOT 3D mask generation
# for 3DINO pretraining. Offloads heavy 3D Gaussian smooth/sharpen, 3D FFT Gibbs
# noise, histogram shift, contrast, flips/rotations, and mask sampling from CPU
# DataLoader workers onto CUDA.

from __future__ import annotations

from functools import lru_cache, partial
import logging
import math
from typing import Dict, Optional, Tuple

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
    # The kernel shape is known on the host. Mask unused taps on the device.
    support = (truncate * sigmas.max()).ceil().clamp(min=1, max=max_radius)
    coords = torch.arange(-max_radius, max_radius + 1, device=device, dtype=torch.float32)  # (K,)
    denom = (2.0 * sigmas.clamp(min=1e-4).pow(2)).unsqueeze(1)  # (M, 1)
    weights = torch.exp(-(coords.unsqueeze(0).pow(2)) / denom)  # (M, K)
    weights = weights.masked_fill(coords.abs() > support, 0.0)
    weights = weights / weights.sum(dim=1, keepdim=True).clamp(min=1e-8)
    return weights.unsqueeze(1), max_radius  # (M, 1, K)


def gaussian_smooth_3d_batched(
    x: torch.Tensor,
    sigma_x: torch.Tensor,
    sigma_y: torch.Tensor,
    sigma_z: torch.Tensor,
    truncate: float = 4.0,
    max_radius: int = 8,
) -> torch.Tensor:
    """Apply per-sample separable 3D Gaussian smoothing on ``(M, 1, H, W, D)`` via grouped Conv3d.

    Uses three 1D grouped convolutions along D, W, and H — mathematically equivalent
    to dense 3D Gaussian filtering at O(K) instead of O(K^3) cost per voxel.
    """
    m, c, h, w, d = x.shape
    if m == 0:
        return x
    assert c == 1, f"Expected single-channel 3D volume, got C={c}"

    kx, rx = _build_1d_gaussian_kernels(sigma_x, truncate=truncate, max_radius=max_radius)
    ky, ry = _build_1d_gaussian_kernels(sigma_y, truncate=truncate, max_radius=max_radius)
    kz, rz = _build_1d_gaussian_kernels(sigma_z, truncate=truncate, max_radius=max_radius)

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


def _radius_for_sigma(sigma_range):
    return max(1, min(8, math.ceil(4.0 * sigma_range[1])))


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

    blurred = gaussian_smooth_3d_batched(x, *s1.unbind(1), max_radius=_radius_for_sigma(sigma1_range))
    filter_blurred = gaussian_smooth_3d_batched(blurred, *s2.unbind(1), max_radius=_radius_for_sigma(sigma2_range))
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

    # fftfreq uses the same bin order as fftn, including the unique Nyquist bin.
    fh, fw, fd = (torch.fft.fftfreq(n, d=0.5, device=device, dtype=torch.float32) for n in (h, w, d))
    r2 = fh.square()[:, None, None] + fw.square()[None, :, None] + fd.square()[None, None, :]

    # alpha in [0, 1] controls high-frequency k-space truncation radius (1 - alpha)
    alpha = torch.empty(m, 1, 1, 1, 1, device=device, dtype=torch.float32).uniform_(*alpha_range)
    cutoff2 = (1.0 - alpha).clamp(min=0.05).pow(2) * 3.0  # max r2 at cube corner is 3.0
    k_mask = (r2 <= cutoff2).to(torch.float32)

    kspace = torch.fft.fftn(x.float(), dim=(-3, -2, -1))
    kspace = kspace * k_mask
    out = torch.fft.ifftn(kspace, dim=(-3, -2, -1)).real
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

    def _smooth(self, x):
        sigmas = torch.empty(x.shape[0], 3, device=x.device).uniform_(*self.gaussian_smooth_sigma)
        radius = _radius_for_sigma(self.gaussian_smooth_sigma)
        return gaussian_smooth_3d_batched(x, *sigmas.unbind(1), max_radius=radius)

    @staticmethod
    def _add_noise(x):
        stds = torch.empty(x.shape[0], 1, 1, 1, 1, device=x.device).uniform_(0.0, 0.002)
        return x + torch.randn_like(x) * stds

    def _augment(self, x, filter_prob, sharpen=False, gibbs=False):
        # Pick crop indices on the CPU. One small transfer supplies every filter
        # with its indices and lets us skip empty groups without waiting on CUDA.
        b = x.shape[0]
        operations = []
        flips = torch.rand(3, b, device="cpu") < self.flip_prob
        for dim, selected in enumerate(flips, start=2):
            operations.append((selected, partial(torch.flip, dims=(dim,))))

        rotate = torch.rand(3, b, device="cpu") < self.rot90_prob
        turns = torch.randint(1, 4, (3, b), device="cpu")
        for plane, dims in enumerate(((2, 3), (3, 4), (2, 4))):
            if x.shape[dims[0]] != x.shape[dims[1]]:
                continue
            for k in (1, 2, 3):
                selected = rotate[plane] & (turns[plane] == k)
                operations.append((selected, partial(torch.rot90, k=k, dims=dims)))

        choice = torch.randint(3, (b,), device="cpu")
        active = torch.rand(b, device="cpu") < 0.8
        for i, op in enumerate((adjust_contrast_3d_batched, self._add_noise, histogram_shift_3d_batched)):
            operations.append((active & (choice == i), op))

        filtered = torch.rand(b, device="cpu") < filter_prob
        if sharpen:
            smooth = torch.rand(b, device="cpu") < 0.5
            operations.append((filtered & smooth, self._smooth))
            operations.append((filtered & ~smooth, gaussian_sharpen_3d_batched))
        else:
            operations.append((filtered, self._smooth))
        if gibbs:
            operations.append((torch.rand(b, device="cpu") < 0.2, gibbs_noise_3d_batched))

        groups = [mask.nonzero().flatten() for mask, _ in operations]
        indices = torch.cat(groups).to(device=x.device, non_blocking=True)
        groups = indices.split([group.numel() for group in groups])
        out = x.to(dtype=torch.float32, copy=True)
        for group, (_, op) in zip(groups, operations):
            if group.numel():
                out.index_copy_(0, group, op(out.index_select(0, group)))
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

        g1 = self._augment(g1, filter_prob=1.0, sharpen=True)
        g2 = self._augment(g2, filter_prob=0.1, sharpen=True, gibbs=True)
        out_global = torch.cat([g1, g2], dim=0).to(dtype=orig_dtype)

        out_local = None
        if local_crops is not None and local_crops.numel() > 0:
            out_local = self._augment(local_crops, filter_prob=0.5).to(dtype=orig_dtype)

        return out_global, out_local


@lru_cache(maxsize=32)
def _mask_ratio_bins(low, high, n_samples_masked, n_tokens):
    edges = torch.linspace(low, high, n_samples_masked + 1, device="cpu", dtype=torch.float32)
    upperbound = int((edges[1:] * n_tokens).long().sum())
    return edges, upperbound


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
    edges, upperbound = _mask_ratio_bins(*mask_ratio_tuple, n_samples_masked, n_tokens)

    counts = torch.zeros(batch_size, dtype=torch.long, device=device)
    if n_samples_masked > 0:
        probs = edges.to(device=device, non_blocking=True)
        prob_min = probs[:-1]
        prob_max = probs[1:]
        max_counts = (n_tokens * prob_max).long()
        rand_u = torch.rand(n_samples_masked, device=device)
        sampled_probs = prob_min + rand_u * (prob_max - prob_min)
        counts[:n_samples_masked] = torch.minimum((n_tokens * sampled_probs).long(), max_counts)

    # Shuffle which batch items receive masks
    perm = torch.randperm(batch_size, device=device)
    counts = counts[perm]

    # Sample `counts[i]` uniform distinct masked tokens per batch item without loops
    rand_scores = torch.rand(batch_size, n_tokens, device=device)
    ranks = torch.argsort(torch.argsort(rand_scores, dim=1), dim=1)
    collated_masks = ranks < counts.unsqueeze(1)  # (B, N) bool

    mask_indices_list = collated_masks.flatten().nonzero(as_tuple=False).flatten()
    sample_weights = 1.0 / counts.clamp(min=1)
    masks_weight = sample_weights.index_select(0, mask_indices_list // n_tokens)
    n_masked_patches = torch.full((1,), fill_value=mask_indices_list.shape[0], dtype=torch.long, device=device)

    return {
        "collated_masks": collated_masks,
        "mask_indices_list": mask_indices_list,
        "masks_weight": masks_weight,
        "upperbound": upperbound,
        "n_masked_patches": n_masked_patches,
    }
