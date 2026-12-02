"""Unit tests for offline CPU+GPU 3D pre-caching and fast sharded FP16 cache loaders."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import pickletools
import random
import sys
from typing import Optional
import zipfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import nibabel as nib
import numpy as np
import pytest
import torch
from monai.data import CacheNTransDataset, MetaTensor
from monai.data.utils import pickle_hashing
from monai.transforms import Compose, Lambdad, LoadImaged, Orientationd, ScaleIntensityRangePercentilesd, Spacingd

from dinov2.configs import dinov2_default_config_3d
from dinov2.data.augmentations import CropForegroundSwapSliceDims, DataAugmentationDINO3d
from dinov2.data.collate import collate_crops_only, collate_data_and_cast
from dinov2.data.fast_cache import (
    FastNpyDictDataset,
    FastNpyPretrainDataset,
    _extract_post_transforms,
    is_precached_datalist,
)
from dinov2.data.gpu_augmentations import CPUCropOnlyDINO3d, GPUDataAugmentationDINO3d, generate_masks_gpu
from dinov2.data.loaders import make_dataset_3d
from dinov2.data.masking import MaskingGenerator3d
import tools.precache_3d as precache_3d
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


def _write_pretrain_volumes(tmp_path: Path) -> list:
    """Three small volumes with a background border: in-plane axes first, in-plane axes last, and a 4D series."""
    rng = np.random.default_rng(5)
    items = []
    for name, shape, spacing, dtype in (
        ("ct.nii.gz", (32, 36, 20), (0.8, 0.8, 2.5), np.int16),
        ("mr.nii.gz", (20, 34, 36), (2.5, 0.8, 0.8), np.float32),
        ("series.nii", (30, 32, 18, 3), (1.0, 1.0, 2.0), np.int16),
    ):
        vol = (300 * np.abs(rng.standard_normal(shape))).astype(dtype)
        vol[:3] = 0  # background, so that the foreground crop removes something
        vol[:, :, -2:] = 0
        nib.save(nib.Nifti1Image(vol, np.diag(spacing + (1.0,))), tmp_path / name)
        items.append({"image": str(tmp_path / name), "shape": list(shape), "spacing": list(spacing)})
    return items


def _write_datalist(tmp_path: Path) -> tuple:
    items = _write_pretrain_volumes(tmp_path)
    datalist_path = tmp_path / "pretrain.json"
    datalist_path.write_text(json.dumps(items))
    return items, datalist_path


def _stock_cache_entries(items: list, cache_dir: Path, seed: int) -> dict:
    """Let stock MONAI fill a cache directory for ``items`` and return its entries by file name."""
    transform = _stock_monai_pretrain_transform()
    ref_ds = CacheNTransDataset(
        items, transform=transform, cache_n_trans=len(transform.transforms), cache_dir=str(cache_dir)
    )
    for index in range(len(items)):
        random.seed(seed + index)  # the tool draws the frame of a 4D volume from the same per-entry seed
        ref_ds[index]
    return {p.name: torch.load(p) for p in cache_dir.glob("*.pt")}


def _same_metadata(a, b) -> bool:
    """Compare MetaTensor metadata: nested dicts and lists of arrays, tensors, numbers (NaN included) and strings."""
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same_metadata(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same_metadata(x, y) for x, y in zip(a, b))
    if isinstance(a, (np.ndarray, torch.Tensor)):
        same_kind = type(a) is type(b) and a.dtype == b.dtype
        return same_kind and np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)
    if isinstance(a, float) and math.isnan(a):
        return isinstance(b, float) and math.isnan(b)
    return type(a) is type(b) and a == b


def _cached_transform_must_not_run(_):
    raise AssertionError("a cached transform ran: the prebuilt cache was missed")


needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


class _ReportsCuda(torch.Tensor):
    """A CPU tensor that reports a CUDA device, so that the tool takes the branches it has for GPU tensors."""

    @property
    def device(self):
        return torch.device("cuda")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=needs_cuda)])
def test_segmentation_cache_uses_image_voxel_centers_and_label_affine(tmp_path, device):
    # The ten leftward voxels have 3 mm spacing: their centers span 27 mm.
    affine = np.array([[0, -3, 0, 31], [1.5, 0, 0, -2], [0, 0, 2, 10], [0, 0, 0, 1]])
    mask = np.zeros((6, 10, 8), np.uint8)
    mask[3:5, 2:7, 1:4] = 1
    image = mask.astype(np.float32) * 100
    img_path, lbl_path = tmp_path / "image.nii", tmp_path / "label.nii"
    nib.save(nib.Nifti1Image(image, affine), img_path)
    # Encode the same physical mask with a different origin.
    shifted_affine = affine.copy()
    shifted_affine[:3, 3] += 2 * affine[:3, 0]
    nib.save(nib.Nifti1Image(np.roll(mask, -2, axis=0), shifted_affine), lbl_path)
    item = {"image": str(img_path), "label": str(lbl_path)}
    datalist = tmp_path / "split.json"
    datalist.write_text(json.dumps({"training": [item]}))
    cache = tmp_path / "cache"
    assert precache_main([
        "--task", "segmentation", "--mode", "fast-npy", "--dataset-name", "BTCV", "--device", device,
        "--num-readers", "1", "--datalist", str(datalist), "--cache-dir", str(cache), "--image-size", "1",
    ]) == 0
    entry, = json.loads((cache / "precached_datalist.json").read_text())["training"]

    keys = ("image", "label")
    expected = {k: MetaTensor(torch.as_tensor(a[None]), affine=affine) for k, a in zip(keys, (image, mask))}
    expected = Orientationd(keys, axcodes="RAS")(expected)
    expected = Spacingd(keys, pixdim=(1.5, 1.5, 2), mode=("bilinear", "nearest"))(expected)
    result = np.load(entry["cached_image"])
    assert result.shape == (1, 19, 6, 8)
    np.testing.assert_allclose(result, ((expected["image"] + 175) / 425 * 2 - 1).numpy(), atol=1e-6)
    np.testing.assert_array_equal(np.load(entry["cached_label"]), expected["label"].numpy())


def test_crop_foreground_of_gpu_tensors_on_the_pinned_pytorch():
    volume = torch.full((2, 12, 14, 10), -1.0)
    volume[0, 3:9, 2:11, 4:7] = 0.5
    volume[1, 5:10, 2:6, 3:8] = 0.25  # the foreground of all channels: [3:10, 2:11, 3:8]
    label = torch.arange(volume[:1].numel(), dtype=torch.float32).reshape(1, 12, 14, 10)
    for img in (volume, volume[:1]):
        expected, (expected_label,) = gpu_crop_foreground(img, min_int=-1.0, extra_tensors=[label])
        cropped, (cropped_label,) = gpu_crop_foreground(
            img.as_subclass(_ReportsCuda), min_int=-1.0, extra_tensors=[label.as_subclass(_ReportsCuda)]
        )
        assert cropped.shape == expected.shape == ((2, 7, 9, 5) if img is volume else (1, 6, 9, 3))
        assert torch.equal(cropped, expected) and torch.equal(cropped_label, expected_label)

    background = torch.full((1, 4, 5, 6), -1.0)
    assert gpu_crop_foreground(background.as_subclass(_ReportsCuda), min_int=-1.0)[0].shape == background.shape


@pytest.mark.parametrize(
    "options",
    [
        ["--num-readers", "1"],
        ["--num-readers", "2"],
        ["--num-readers", "2", "--executor", "processes"],
        ["--num-readers", "1", "--device", "cuda"],  # MONAI's transforms run on the CPU whatever the device
    ],
    ids=["inline", "threads", "processes", "device-ignored"],
)
def test_default_mode_writes_what_stock_monai_caches(tmp_path: Path, options: list):
    items, datalist_path = _write_datalist(tmp_path)
    cache_dir = tmp_path / "cache"
    argv = ["--datalist", str(datalist_path), "--cache-dir", str(cache_dir), "--seed", "3"] + options
    assert precache_main(argv) == 0

    expected = _stock_cache_entries(items, tmp_path / "stock", seed=3)
    assert len(expected) == len(items)
    # MONAI's files and the manifest, nothing else: no .npy files, nothing left of the staging
    assert sorted(p.name for p in cache_dir.iterdir()) == sorted([*expected, "precached_datalist.json"])
    written = {name: torch.load(cache_dir / name) for name in expected}
    for name, entry in written.items():
        assert type(entry) is MetaTensor and entry.dtype == torch.float32
        assert torch.equal(entry.as_tensor(), expected[name].as_tensor())
        assert _same_metadata(entry.meta, expected[name].meta)
        assert _same_metadata(entry.applied_operations, expected[name].applied_operations)

    # the dataset of training returns the entries as they are stored
    dataset = make_dataset_3d(
        dataset_path=str(datalist_path),
        cache_path=str(cache_dir),
        data_min_axis_size=0,
        transform=Compose([_cached_transform_must_not_run] * 5),
        cache_n_trans=5,
    )
    for index, item in enumerate(items):
        entry = written[f"{pickle_hashing(item).decode()}.pt"]
        volume = dataset[index]
        assert type(volume) is MetaTensor and torch.equal(volume.as_tensor(), entry.as_tensor())
        assert _same_metadata(volume.meta, entry.meta)

    # the manifest is the datalist itself: training hits the cache with either file
    assert json.loads((cache_dir / "precached_datalist.json").read_text()) == items

    # a second run finds the entries and leaves them alone
    stamps = {p.name: p.stat().st_mtime_ns for p in cache_dir.glob("*.pt")}
    assert precache_main(argv) == 0
    assert {p.name: p.stat().st_mtime_ns for p in cache_dir.glob("*.pt")} == stamps


def test_repeated_datalist_entries_share_one_cache_file(tmp_path: Path):
    items = _write_pretrain_volumes(tmp_path)[:1] * 2
    datalist_path = tmp_path / "pretrain.json"
    datalist_path.write_text(json.dumps(items))
    cache_dir = tmp_path / "cache"
    assert precache_main(["--datalist", str(datalist_path), "--cache-dir", str(cache_dir), "--num-readers", "2"]) == 0

    expected = _stock_cache_entries(items[:1], tmp_path / "stock", seed=0)
    (name,) = expected
    assert sorted(p.name for p in cache_dir.iterdir()) == sorted([name, "precached_datalist.json"])
    assert torch.equal(torch.load(cache_dir / name), expected[name])
    assert json.loads((cache_dir / "precached_datalist.json").read_text()) == items


def test_monai_cli_rebuilds_files_only_when_requested(tmp_path):
    from omegaconf import OmegaConf
    from dinov2.data.precache3d import build_cache

    items, path = _write_datalist(tmp_path)
    cache = tmp_path / "cache"
    argv = ["--datalist", str(path), "--cache-dir", str(cache), "--num-readers", "1"]
    assert precache_main(argv) == 0
    target = cache / f"{pickle_hashing(items[0]).decode()}.pt"
    shared_cache = tmp_path / "training-cache"
    cfg = OmegaConf.create({"train": {
        "cache_dir": str(shared_cache), "dataset_path": str(path), "data_min_axis_size": 0,
    }})
    assert build_cache(cfg, num_workers=0, seed=0) == (len(items), 0, [])
    for cache_file in shared_cache.glob("*.pt"):
        assert (cache / cache_file.name).read_bytes() == cache_file.read_bytes()

    expected = torch.load(target)
    target.write_bytes(b"PK")
    with pytest.raises(RuntimeError, match="not a complete, readable cache file"):
        precache_main(argv)
    assert target.read_bytes() == b"PK"
    assert precache_main(argv + ["--no-skip-existing"]) == 0
    assert torch.equal(torch.load(target), expected)


def test_monai_cache_files_need_only_monai_to_load(tmp_path: Path):
    _, datalist_path = _write_datalist(tmp_path)
    cache_dir = tmp_path / "cache"
    assert precache_main(["--datalist", str(datalist_path), "--cache-dir", str(cache_dir), "--num-readers", "1"]) == 0

    pt_files = sorted(cache_dir.glob("*.pt"))
    assert len(pt_files) == 3
    for pt_file in pt_files:
        with zipfile.ZipFile(pt_file) as archive:
            pickled = archive.read(next(name for name in archive.namelist() if name.endswith("data.pkl")))
        # the packages of every class and function that unpickling the file imports ("module name" pairs)
        modules = {arg.split(".")[0].split()[0] for op, arg, _ in pickletools.genops(pickled) if op.name == "GLOBAL"}
        assert {"monai", "torch"} <= modules <= {"monai", "torch", "numpy", "collections", "_codecs"}


def test_fp16_npy_storage_is_opt_in(tmp_path: Path):
    _, datalist_path = _write_datalist(tmp_path)
    base = ["--datalist", str(datalist_path), "--device", "cpu", "--num-readers", "1"]

    # MONAI cache files hold float32, and the tool writes those of pretraining only
    for rejected in (["--dtype", "float16"], ["--task", "segmentation", "--dataset-name", "BTCV"]):
        with pytest.raises(SystemExit):
            precache_main(base + ["--cache-dir", str(tmp_path / "rejected")] + rejected)
    assert not (tmp_path / "rejected").exists()

    for extra, dtype in (([], np.float32), (["--dtype", "float16"], np.float16)):
        cache_dir = tmp_path / f"npy_{np.dtype(dtype).name}"
        assert precache_main(base + ["--cache-dir", str(cache_dir), "--mode", "fast-npy"] + extra) == 0
        manifest = json.loads((cache_dir / "precached_datalist.json").read_text())
        assert is_precached_datalist(manifest) and not list(cache_dir.glob("*.pt"))
        assert all(np.load(entry["cached_image"]).dtype == dtype for entry in manifest)

    # a pipeline shorter than the cached prefix it is said to have is refused, as CacheNTransDataset refuses it
    with pytest.raises(ValueError, match="cannot skip 5 cached transforms"):
        FastNpyPretrainDataset(manifest, transform=Compose([_cached_transform_must_not_run] * 2), skip_n_transforms=5)


@pytest.mark.parametrize("on_cuda", [False, pytest.param(True, marks=needs_cuda)], ids=["reported-cuda", "cuda"])
def test_fast_npy_through_the_gpu_path(tmp_path: Path, monkeypatch, on_cuda: bool):
    if not on_cuda:
        # the reader and writer pools of the GPU path and its branches for GPU tensors, without a GPU
        to_device, cpu = precache_3d._to_gpu_float32, torch.device("cpu")
        monkeypatch.setattr(
            precache_3d,
            "_to_gpu_float32",
            lambda arr, slope, inter, device: to_device(arr, slope, inter, cpu).as_subclass(_ReportsCuda),
        )
    items, datalist_path = _write_datalist(tmp_path)
    manifests = {}
    for device in ("cpu", "cuda"):
        cache_dir = tmp_path / device
        argv = ["--datalist", str(datalist_path), "--cache-dir", str(cache_dir), "--mode", "fast-npy"]
        assert precache_main(argv + ["--device", device, "--num-readers", "2", "--seed", "3"]) == 0
        manifests[device] = json.loads((cache_dir / "precached_datalist.json").read_text())

    assert [entry["image"] for entry in manifests["cuda"]] == [item["image"] for item in items]
    by_cpu_path = FastNpyPretrainDataset(manifests["cpu"])
    by_gpu_path = FastNpyPretrainDataset(manifests["cuda"])
    for index in range(len(items)):
        assert by_gpu_path[index].dtype == torch.float32 and by_gpu_path[index].shape == by_cpu_path[index].shape
        assert (by_gpu_path[index] - by_cpu_path[index]).abs().max().item() < 1e-5


GLOBAL_SIZE, LOCAL_SIZE, PATCH_SIZE = 32, 16, 8
N_TOKENS = (GLOBAL_SIZE // PATCH_SIZE) ** 3


def _assert_valid_ibot_masks(batch: dict, n_global_crops: int) -> None:
    cfg = dinov2_default_config_3d
    masks = batch["collated_masks"]
    assert masks.dtype == torch.bool and masks.shape == (n_global_crops, N_TOKENS)
    per_crop = masks.sum(-1)
    masked = per_crop[per_crop > 0]
    assert len(masked) == int(n_global_crops * cfg.ibot.mask_sample_probability)
    low, high = cfg.ibot.mask_ratio_min_max
    assert int(N_TOKENS * low) <= masked.min() and masked.max() <= int(N_TOKENS * high)
    assert torch.equal(batch["mask_indices_list"], masks.flatten().nonzero().flatten())
    assert batch["n_masked_patches"].item() == per_crop.sum().item() == batch["masks_weight"].numel()
    # the weights of every masked crop sum to one
    assert math.isclose(batch["masks_weight"].sum().item(), len(masked), rel_tol=1e-4)
    assert batch["upperbound"] >= per_crop.sum().item()


@pytest.mark.parametrize(
    "gpu_augmentations",
    [None, "cpu", pytest.param("cuda", marks=needs_cuda)],
    ids=["cpu-aug", "gpu-aug-on-cpu", "gpu-aug-on-cuda"],
)
@pytest.mark.parametrize("n_cached", [5, 1], ids=["five-cached", "one-cached"])
@pytest.mark.parametrize("mode", ["monai", "fast-npy"])
def test_cache_hit_gives_two_global_eight_local_crops_and_ibot_masks(
    tmp_path: Path, mode: str, n_cached: int, gpu_augmentations: Optional[str]
):
    """``gpu_augmentations`` is the device of the GPU augmentation path, None for the augmentation in the workers."""
    items, datalist_path = _write_datalist(tmp_path)
    cache_dir = tmp_path / "cache"
    manifest_path = tmp_path / "manifest.json"
    argv = ["--datalist", str(datalist_path), "--cache-dir", str(cache_dir), "--output-datalist", str(manifest_path)]
    assert precache_main(argv + ["--mode", mode, "--device", "cpu", "--num-readers", "1"]) == 0

    cfg = dinov2_default_config_3d
    assert cfg.crops.local_crops_number == 8
    augmentation = (CPUCropOnlyDINO3d if gpu_augmentations else DataAugmentationDINO3d)(
        cfg.crops.global_crops_in_slice_scale,
        cfg.crops.global_crops_cross_slice_scale,
        cfg.crops.local_crops_in_slice_scale,
        cfg.crops.local_crops_cross_slice_scale,
        cfg.crops.local_crops_number,
        global_crops_size=GLOBAL_SIZE,
        local_crops_size=LOCAL_SIZE,
    )
    # the cached prefix of the pipeline, whatever its length, is what the cache replaces
    dataset = make_dataset_3d(
        dataset_path=str(manifest_path if mode == "fast-npy" else datalist_path),
        cache_path=str(cache_dir),
        data_min_axis_size=0,
        transform=Compose([_cached_transform_must_not_run] * n_cached + [augmentation]),
        cache_n_trans=n_cached,
    )
    assert len(dataset) == len(items)
    samples = [dataset[index] for index in range(len(dataset))]
    for crops, target in samples:
        assert target is None
        assert [tuple(c.shape) for c in crops["global_crops"]] == [(1, GLOBAL_SIZE, GLOBAL_SIZE, GLOBAL_SIZE)] * 2
        assert [tuple(c.shape) for c in crops["local_crops"]] == [(1, LOCAL_SIZE, LOCAL_SIZE, LOCAL_SIZE)] * 8

    if gpu_augmentations:
        device = torch.device(gpu_augmentations)
        batch = collate_crops_only(samples, dtype=torch.half)
        global_crops, local_crops = GPUDataAugmentationDINO3d()(
            batch["collated_global_crops"].to(device), batch["collated_local_crops"].to(device)
        )
        batch = generate_masks_gpu(
            batch_size=global_crops.shape[0],
            n_tokens=N_TOKENS,
            mask_ratio_tuple=tuple(cfg.ibot.mask_ratio_min_max),
            mask_probability=cfg.ibot.mask_sample_probability,
            device=device,
        )
    else:
        batch = collate_data_and_cast(
            samples,
            mask_ratio_tuple=cfg.ibot.mask_ratio_min_max,
            mask_probability=cfg.ibot.mask_sample_probability,
            dtype=torch.half,
            n_tokens=N_TOKENS,
            mask_generator=MaskingGenerator3d(input_size=(GLOBAL_SIZE // PATCH_SIZE,) * 3),
        )
        global_crops, local_crops = batch["collated_global_crops"], batch["collated_local_crops"]

    assert global_crops.shape == (2 * len(items), 1, GLOBAL_SIZE, GLOBAL_SIZE, GLOBAL_SIZE)
    assert local_crops.shape == (8 * len(items), 1, LOCAL_SIZE, LOCAL_SIZE, LOCAL_SIZE)
    assert global_crops.dtype == local_crops.dtype == torch.half
    assert torch.isfinite(global_crops).all() and torch.isfinite(local_crops).all()
    _assert_valid_ibot_masks(batch, n_global_crops=2 * len(items))
