"""Unit tests for GPU-batched 3D augmentations and vectorized GPU iBOT masking."""

from __future__ import annotations

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import pytest
import torch
from monai.transforms import GaussianSmooth

from dinov2.data.collate import collate_crops_only
from dinov2.data.gpu_augmentations import (
    CPUCropOnlyDINO3d,
    GPUDataAugmentationDINO3d,
    adjust_contrast_3d_batched,
    gaussian_sharpen_3d_batched,
    gaussian_smooth_3d_batched,
    generate_masks_gpu,
    gibbs_noise_3d_batched,
    histogram_shift_3d_batched,
)


def test_gpu_augmentation_shapes_and_dtypes():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    aug = GPUDataAugmentationDINO3d().to(device)

    global_crops = torch.randn(4, 1, 16, 16, 16, device=device, dtype=torch.float16)
    local_crops = torch.randn(8, 1, 8, 8, 8, device=device, dtype=torch.float16)

    g_out, l_out = aug(global_crops, local_crops)
    assert g_out.shape == global_crops.shape
    assert g_out.dtype == torch.float16
    assert l_out is not None and l_out.shape == local_crops.shape
    assert l_out.dtype == torch.float16
    assert torch.isfinite(g_out).all()
    assert torch.isfinite(l_out).all()
    # Zero parameters/buffers ensures checkpoint state_dict compatibility
    assert len(list(aug.parameters())) == 0
    assert len(list(aug.buffers())) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA synchronization check")
def test_filter_dispatch_does_not_wait_for_cuda_scalars():
    augment = GPUDataAugmentationDINO3d()
    crops = torch.randn(8, 1, 8, 8, 8, device="cuda")
    previous = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        augment(crops, crops)
    finally:
        torch.cuda.set_sync_debug_mode(previous)


def test_separable_gaussian_smooth_matches_monai_interior():
    torch.manual_seed(0)
    x = torch.randn(1, 1, 24, 24, 24, dtype=torch.float32)
    sig = torch.tensor([1.0])
    got = gaussian_smooth_3d_batched(x, sig, sig, sig)
    ref = torch.as_tensor(GaussianSmooth(sigma=1.0, approx="sampled")(x[0])).unsqueeze(0)
    # Interior voxels (away from replicate vs zero border padding) should match to float32 precision
    assert torch.allclose(got[:, :, 5:-5, 5:-5, 5:-5], ref[:, :, 5:-5, 5:-5, 5:-5], atol=1e-4)

    const = torch.full((3, 1, 12, 12, 12), 0.75, dtype=torch.float32)
    sig3 = torch.tensor([0.5, 1.0, 1.5])
    assert torch.allclose(gaussian_smooth_3d_batched(const, sig3, sig3, sig3), const, atol=1e-5)


@pytest.mark.parametrize("shape", [(16, 16, 16), (15, 16, 17)])
def test_gibbs_preserves_dc_and_filters_whole_frequency_pairs(shape):
    # Pass the fundamental along H and reject its second harmonic.
    h, w, d = shape
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    angle = torch.arange(h, device=device) * (2 * torch.pi / h)
    low = (0.7 + angle.cos() + angle.sin())[:, None, None].expand(h, w, d)
    volume = (low + (2 * angle).cos()[:, None, None])[None, None]
    filtered = gibbs_noise_3d_batched(volume, alpha_range=(0.9, 0.9))
    assert torch.allclose(filtered[0, 0], low, atol=1e-6)

    dc_only = gibbs_noise_3d_batched(volume, alpha_range=(1.0, 1.0))
    assert torch.allclose(dc_only, torch.full_like(volume, 0.7), atol=1e-6)


def test_sharpen_gibbs_contrast_histogram_finite():
    x = torch.rand(4, 1, 12, 12, 12, dtype=torch.float32) * 2.0 - 1.0
    assert torch.isfinite(gaussian_sharpen_3d_batched(x)).all()
    assert torch.isfinite(gibbs_noise_3d_batched(x)).all()

    c = adjust_contrast_3d_batched(x)
    assert c.min().item() >= x.min().item() - 1e-4
    assert c.max().item() <= x.max().item() + 1e-4

    h = histogram_shift_3d_batched(x)
    assert h.min().item() >= x.min().item() - 1e-4
    assert h.max().item() <= x.max().item() + 1e-4


def test_cpu_crop_only_output_structure():
    cropper = CPUCropOnlyDINO3d(
        global_crops_in_slice_scale=(0.48, 1.0),
        global_crops_cross_slice_scale=(0.5, 1.0),
        local_crops_in_slice_scale=(0.16, 0.48),
        local_crops_cross_slice_scale=(0.2, 0.5),
        local_crops_number=4,
        global_crops_size=16,
        local_crops_size=8,
    )
    vol = torch.randn(1, 32, 32, 24, dtype=torch.float16)
    out, label = cropper(vol)
    assert label is None
    assert len(out["global_crops"]) == 2
    assert len(out["local_crops"]) == 4
    assert all(c.shape == (1, 16, 16, 16) for c in out["global_crops"])
    assert all(c.shape == (1, 8, 8, 8) for c in out["local_crops"])


def test_generate_masks_gpu_invariants():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B, N = 16, 216
    out = generate_masks_gpu(
        batch_size=B,
        n_tokens=N,
        mask_ratio_tuple=(0.2, 0.75),
        mask_probability=0.5,
        device=device,
    )
    masks = out["collated_masks"]
    assert masks.shape == (B, N)
    assert masks.dtype == torch.bool
    per_sample = masks.sum(dim=1)
    assert int((per_sample == 0).sum().item()) == B // 2
    assert out["mask_indices_list"].numel() == int(per_sample.sum().item())
    assert int(out["n_masked_patches"].item()) == out["mask_indices_list"].numel()
    assert out["masks_weight"].numel() == out["mask_indices_list"].numel()
    expected_weights = (1 / per_sample.clamp(min=1))[:, None].expand_as(masks)[masks]
    assert torch.equal(expected_weights, out["masks_weight"])
    assert out["upperbound"] >= out["mask_indices_list"].numel()


def test_collate_crops_only():
    samples = [
        (
            {
                "global_crops": [torch.zeros(1, 8, 8, 8), torch.ones(1, 8, 8, 8)],
                "local_crops": [torch.zeros(1, 4, 4, 4) for _ in range(3)],
            },
            None,
        )
        for _ in range(2)
    ]
    collated = collate_crops_only(samples, dtype=torch.float16)
    assert collated["collated_global_crops"].shape == (4, 1, 8, 8, 8)
    assert collated["collated_local_crops"].shape == (6, 1, 4, 4, 4)
    assert collated["collated_global_crops"].dtype == torch.float16
