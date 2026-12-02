"""Unit tests for offline CPU+GPU 3D pre-caching and fast sharded FP16 cache loaders."""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import nibabel as nib
import numpy as np
import pytest
import torch
from monai.data import CacheNTransDataset
from monai.transforms import Compose, Lambdad, LoadImaged, ScaleIntensityRangePercentilesd

from dinov2.data.augmentations import CropForegroundSwapSliceDims
from dinov2.data.fast_cache import (
    FastNpyDictDataset,
    FastNpyPretrainDataset,
    _extract_post_transforms,
    is_precached_datalist,
)
from tools.precache_3d import (
    exact_dual_quantiles,
    exact_histogram_quantile,
    fast_load_nifti,
    get_slice_permutation,
    gpu_crop_foreground,
    gpu_scale_intensity_percentiles,
    main as precache_main,
)


class _DummyCompose:
    def __init__(self, transforms):
        self.transforms = list(transforms)

    def __call__(self, x):
        for t in self.transforms:
            x = t(x)
        return x


class LoadImagedStub:
    def __call__(self, d):
        return d


class ResizedStub:
    def __call__(self, d):
        return d


class CenterSpatialCropd:
    def __call__(self, d):
        d["center_cropped"] = True
        return d


class LambdadStub:
    def __call__(self, d):
        d["label_mapped"] = True
        return d


class RandFlipd:
    def randomize(self):
        pass

    def __call__(self, d):
        d["flipped"] = True
        return d


def test_exact_quantiles_match_numpy():
    rng = np.random.default_rng(42)
    # 1) Normal distribution
    arr = rng.normal(loc=50.0, scale=25.0, size=(3_000_000,)).astype(np.float32)
    t = torch.from_numpy(arr)
    for q in (0.0005, 0.05, 0.5, 0.9995):
        got = exact_histogram_quantile(t, q)
        expected = float(np.percentile(arr, q * 100.0))
        assert abs(got - expected) < 1e-3, f"q={q}: got={got}, expected={expected}"

    lo, hi = exact_dual_quantiles(t, 0.0005, 0.9995)
    exp_lo, exp_hi = np.percentile(arr, [0.05, 99.95])
    assert abs(lo - float(exp_lo)) < 1e-4
    assert abs(hi - float(exp_hi)) < 1e-4

    # 2) CT-like distribution with huge constant air background (-1024.0)
    ct = np.full((2_500_000,), -1024.0, dtype=np.float32)
    ct[:700_000] = rng.uniform(-500.0, 1500.0, size=700_000).astype(np.float32)
    t_ct = torch.from_numpy(ct)
    for q in (0.0005, 0.5, 0.9995):
        got = exact_histogram_quantile(t_ct, q)
        expected = float(np.percentile(ct, q * 100.0))
        assert abs(got - expected) < 1e-3

    lo_ct, hi_ct = exact_dual_quantiles(t_ct, 0.0005, 0.9995)
    exp_lo_ct, exp_hi_ct = np.percentile(ct, [0.05, 99.95])
    assert abs(lo_ct - float(exp_lo_ct)) < 1e-4
    assert abs(hi_ct - float(exp_hi_ct)) < 1e-4


def test_gpu_scale_intensity_percentiles_and_crop():
    vol = torch.full((1, 16, 16, 16), -100.0, dtype=torch.float32)
    vol[:, 4:12, 3:11, 2:10] = torch.linspace(0.0, 100.0, 8 * 8 * 8).reshape(1, 8, 8, 8)
    scaled = gpu_scale_intensity_percentiles(vol, lower=0.05, upper=99.95, b_min=-1.0, b_max=1.0, clip=True)
    assert scaled.min().item() >= -1.0 - 1e-6
    assert scaled.max().item() <= 1.0 + 1e-6

    cropped, _ = gpu_crop_foreground(scaled, min_int=-1.0)
    assert cropped.shape == (1, 8, 8, 8)
    assert cropped.is_contiguous()


def test_get_slice_permutation():
    assert get_slice_permutation([0.5, 0.5, 1.0]) == (0, 1, 2, 3)
    assert get_slice_permutation([0.5, 1.0, 0.5]) == (0, 1, 3, 2)
    assert get_slice_permutation([1.0, 0.5, 0.5]) == (0, 2, 3, 1)


def test_4d_single_frame_proxy_matches_full_load(tmp_path: Path):
    rng = np.random.default_rng(7)
    data4d = rng.integers(-200, 1200, size=(24, 24, 16, 6), dtype=np.int16)
    for ext in (".nii", ".nii.gz"):
        p = tmp_path / f"series{ext}"
        nib.save(nib.Nifti1Image(data4d, np.eye(4)), p)

        seed = 123
        expected_frame = random.Random(seed).randint(0, 5)
        arr_one, slope, inter, _, _ = fast_load_nifti(str(p), single_frame_seed=seed)
        assert arr_one.shape == (1, 24, 24, 16)
        assert slope == 1.0 and inter == 0.0
        np.testing.assert_array_equal(arr_one[0], data4d[..., expected_frame])


def test_extract_post_transforms_preserves_classification_tail():
    class LoadImaged(LoadImagedStub):
        pass

    class Resized(ResizedStub):
        pass

    class Lambdad(LambdadStub):
        pass

    val_tf = _DummyCompose([LoadImaged(), Resized(), CenterSpatialCropd(), Lambdad()])
    post = _extract_post_transforms(val_tf, skip_n=None)
    assert post is not None
    out = post({})
    assert out["center_cropped"] is True
    assert out["label_mapped"] is True

    train_tf = _DummyCompose([LoadImaged(), Resized(), RandFlipd(), Lambdad()])
    post_train = _extract_post_transforms(train_tf, skip_n=None)
    out_train = post_train({})
    assert out_train["flipped"] is True
    assert out_train["label_mapped"] is True


def _stock_monai_pretrain_transform():
    def _select_time(x):
        if x.shape[0] > 1:
            t = random.randint(0, x.shape[0] - 1)
            x = x[t : t + 1]
        return x

    return Compose(
        [
            LoadImaged(keys=["image"], ensure_channel_first=True),
            Lambdad(keys=["image"], func=_select_time),
            Lambdad(keys=["image"], func=lambda x: torch.nan_to_num(x, torch.nanmean(x).item())),
            ScaleIntensityRangePercentilesd(keys=["image"], lower=0.05, upper=99.95, b_min=-1, b_max=1, clip=True),
            CropForegroundSwapSliceDims(select_fn=lambda x: x > -1),
        ]
    )


def test_precache_parity_and_monai_dropin_with_example_nifti(tmp_path: Path):
    sample_nii = Path(REPO_ROOT) / "notebooks/example_imgs/BraTS_T1_PCA/orig.nii.gz"
    if not sample_nii.exists():
        pytest.skip("Example NIfTI not found")

    arr, _, _, _, _ = fast_load_nifti(str(sample_nii))
    assert arr.ndim == 4 and arr.shape[0] == 1

    datalist = [
        {
            "image": str(sample_nii.resolve()),
            "shape": list(arr.shape[1:]),
            "spacing": [1.0, 1.0, 1.0],
        }
    ]
    datalist_path = tmp_path / "pretrain.json"
    datalist_path.write_text(json.dumps(datalist))

    # 1) Stock MONAI CacheNTransDataset reference
    ref_cache = tmp_path / "ref_monai"
    ref_ds = CacheNTransDataset(datalist, transform=_stock_monai_pretrain_transform(), cache_n_trans=5, cache_dir=str(ref_cache))
    ref_tensor = torch.as_tensor(ref_ds[0])

    # 2) precache_3d --mode fast-npy --dtype float32 should match MONAI to float32 precision
    npy_f32_cache = tmp_path / "npy_f32"
    npy_f32_manifest = tmp_path / "npy_f32.json"
    rc = precache_main(
        [
            "--datalist", str(datalist_path),
            "--cache-dir", str(npy_f32_cache),
            "--output-datalist", str(npy_f32_manifest),
            "--task", "pretrain",
            "--mode", "fast-npy",
            "--device", "cpu",
            "--dtype", "float32",
            "--num-readers", "1",
        ]
    )
    assert rc == 0
    manifest_f32 = json.loads(npy_f32_manifest.read_text())
    assert is_precached_datalist(manifest_f32)
    got_f32 = FastNpyPretrainDataset(manifest_f32, transform=None)[0]
    assert got_f32.shape == ref_tensor.shape
    max_diff_f32 = (got_f32 - ref_tensor).abs().max().item()
    assert max_diff_f32 < 1e-5, f"FP32 max diff vs MONAI too large: {max_diff_f32}"

    # 3) precache_3d --mode fast-npy --dtype float16
    npy_f16_cache = tmp_path / "npy_f16"
    npy_f16_manifest = tmp_path / "npy_f16.json"
    rc = precache_main(
        [
            "--datalist", str(datalist_path),
            "--cache-dir", str(npy_f16_cache),
            "--output-datalist", str(npy_f16_manifest),
            "--task", "pretrain",
            "--mode", "fast-npy",
            "--device", "cpu",
            "--dtype", "float16",
            "--num-readers", "1",
        ]
    )
    assert rc == 0
    manifest_f16 = json.loads(npy_f16_manifest.read_text())
    got_f16 = FastNpyPretrainDataset(manifest_f16, transform=None)[0]
    assert got_f16.shape == ref_tensor.shape
    assert (got_f16 - ref_tensor).abs().max().item() < 1e-3

    # Verify FastNpyDictDataset loads image + scalar label cleanly
    dict_ds = FastNpyDictDataset([{"cached_image": manifest_f16[0]["cached_image"], "label": 1}], transform=None)
    sample = dict_ds[0]
    assert sample["image"].shape == ref_tensor.shape
    assert sample["label"] == 1

    # 4) precache_3d --mode monai writes drop-in .pt files that CacheNTransDataset hits directly
    monai_dropin_cache = tmp_path / "monai_dropin"
    rc = precache_main(
        [
            "--datalist", str(datalist_path),
            "--cache-dir", str(monai_dropin_cache),
            "--task", "pretrain",
            "--mode", "monai",
            "--device", "cpu",
            "--dtype", "float32",
            "--num-readers", "1",
        ]
    )
    assert rc == 0

    def _must_not_run(_):
        raise AssertionError("CacheNTransDataset missed the prebuilt --mode monai cache")

    sentinel_tf = Compose([_must_not_run] * 5)
    hit_ds = CacheNTransDataset(datalist, transform=sentinel_tf, cache_n_trans=5, cache_dir=str(monai_dropin_cache))
    hit_tensor = torch.as_tensor(hit_ds[0])
    assert hit_tensor.shape == ref_tensor.shape
    assert (hit_tensor - ref_tensor).abs().max().item() < 1e-5


def test_precache_multiprocess_cpu_workers(tmp_path: Path):
    rng = np.random.default_rng(11)
    datalist = []
    for i in range(4):
        p = tmp_path / f"vol_{i}.nii.gz"
        vol = np.full((32, 32, 24), -1024, dtype=np.int16)
        vol[4:28, 4:28, 2:22] = rng.integers(-200, 800, size=(24, 24, 20), dtype=np.int16)
        nib.save(nib.Nifti1Image(vol, np.eye(4)), p)
        datalist.append({"image": str(p), "shape": [32, 32, 24], "spacing": [1.0, 1.0, 2.0]})

    datalist_path = tmp_path / "mp.json"
    datalist_path.write_text(json.dumps(datalist))
    cache_dir = tmp_path / "cache"
    manifest_path = tmp_path / "manifest.json"

    rc = precache_main(
        [
            "--datalist", str(datalist_path),
            "--cache-dir", str(cache_dir),
            "--output-datalist", str(manifest_path),
            "--task", "pretrain",
            "--mode", "fast-npy",
            "--device", "cpu",
            "--dtype", "float16",
            "--num-readers", "2",
        ]
    )
    assert rc == 0
    manifest = json.loads(manifest_path.read_text())
    assert len(manifest) == 4
    # Re-running with skip_existing should be a fast no-op preserving order
    rc2 = precache_main(
        [
            "--datalist", str(datalist_path),
            "--cache-dir", str(cache_dir),
            "--output-datalist", str(manifest_path),
            "--task", "pretrain",
            "--mode", "fast-npy",
            "--device", "cpu",
            "--dtype", "float16",
            "--num-readers", "2",
        ]
    )
    assert rc2 == 0
    ds = FastNpyPretrainDataset(json.loads(manifest_path.read_text()), transform=None)
    assert len(ds) == 4
    for i in range(4):
        assert ds[i].shape == (1, 24, 24, 20)
