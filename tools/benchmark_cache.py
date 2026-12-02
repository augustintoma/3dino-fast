#!/usr/bin/env python3
"""Benchmark initial 3D cache construction and warm reads vs stock MONAI CacheNTransDataset.

Measures:
  1. End-to-end cold cache construction wall time, throughput (vols/s), and disk usage on:
     - Stock MONAI CacheNTransDataset (serial & multi-worker DataLoader cold pass)
     - tools/precache_3d.py --mode monai --dtype float32 (drop-in MONAI .pt)
     - tools/precache_3d.py --mode fast-npy --dtype float16 (sharded FP16 .npy + manifest)
  2. Warm cache read latency (MONAI .pt pickle load vs FastNpyPretrainDataset .npy load).
  3. Per-stage timing breakdown (decompress, NaN check, percentiles, scale+crop, disk save)
     on both the bundled BraTS MRI (144x160x144) and a synthetic CT-sized volume (512x512x128 int16).
  4. 4D multi-frame NIfTI single-frame ArrayProxy loading speedup.
  5. Numerical parity (FP32 and FP16 max abs diff vs stock MONAI).

Example:
    python tools/benchmark_cache.py --device cpu --workers 2 --num-scans 12
    python tools/benchmark_cache.py --device cuda --workers 16 --num-scans 64
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import nibabel as nib
import numpy as np
import torch
from monai.data import CacheNTransDataset
from monai.transforms import Compose, Lambdad, LoadImaged, ScaleIntensityRangePercentilesd

from dinov2.data.augmentations import CropForegroundSwapSliceDims
from dinov2.data.fast_cache import FastNpyPretrainDataset
from tools.precache_3d import (
    _fast_gzip,
    exact_dual_quantiles,
    fast_load_nifti,
    gpu_crop_foreground,
    gpu_scale_intensity_percentiles,
    main as precache_main,
    process_pretrain_on_device,
)


def _dir_size_bytes(path: Path) -> int:
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total


def _make_monai_transform():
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


def _create_synthetic_ct(path: Path, shape=(512, 512, 128), seed=0) -> None:
    """Create a realistic int16 CT-like .nii.gz with air border (-1024) and foreground body."""
    rng = np.random.default_rng(seed)
    vol = np.full(shape, -1024, dtype=np.int16)
    h, w, d = shape
    bh0, bh1 = int(h * 0.12), int(h * 0.88)
    bw0, bw1 = int(w * 0.12), int(w * 0.88)
    bd0, bd1 = int(d * 0.05), int(d * 0.95)
    # Smooth-ish structured intensities so gzip compression ratio resembles real CT (~3-4x).
    yy, xx = np.ogrid[bh0:bh1, bw0:bw1]
    body = (((yy - h / 2) / (h * 0.35)) ** 2 + ((xx - w / 2) / (w * 0.35)) ** 2) <= 1.0
    slab = np.full((bh1 - bh0, bw1 - bw0, bd1 - bd0), -1024, dtype=np.int16)
    tissue = rng.integers(-120, 350, size=(body.sum(), bd1 - bd0), dtype=np.int16)
    slab[body] = tissue
    vol[bh0:bh1, bw0:bw1, bd0:bd1] = slab
    nib.save(nib.Nifti1Image(vol, np.diag([0.75, 0.75, 1.5, 1.0])), path)


def benchmark_dataset(
    label: str,
    src_nifti: Path,
    spacing: list[float],
    num_scans: int,
    workers: int,
    device: str,
    work_dir: Path,
) -> None:
    print(f"\n{'=' * 72}")
    print(f"Dataset: {label} ({num_scans} scans, workers={workers}, device={device}, gzip={'isal' if _fast_gzip else 'stdlib'})")
    print(f"{'=' * 72}")

    # Materialize distinct files so OS/MONAI treat each entry as a distinct scan.
    scans_dir = work_dir / "scans"
    scans_dir.mkdir(parents=True, exist_ok=True)
    hdr_shape = list(nib.load(str(src_nifti)).shape[:3])
    src_mb = src_nifti.stat().st_size / (1024 * 1024)
    print(f"Input NIfTI shape={hdr_shape}, compressed size={src_mb:.2f} MB/scan")

    datalist = []
    for i in range(num_scans):
        dst = scans_dir / f"scan_{i:03d}.nii.gz"
        shutil.copyfile(src_nifti, dst)
        datalist.append({"image": str(dst), "shape": hdr_shape, "spacing": spacing})

    datalist_path = work_dir / "datalist.json"
    datalist_path.write_text(json.dumps(datalist))

    # 1) Stock MONAI CacheNTransDataset (cold build, 1 worker — matching sequential/default warm-up)
    monai_cache_1 = work_dir / "monai_cache_1w"
    tf = _make_monai_transform()
    ds_monai = CacheNTransDataset(datalist, transform=tf, cache_n_trans=5, cache_dir=str(monai_cache_1))
    t0 = time.perf_counter()
    ref_first = None
    for i in range(num_scans):
        v = ds_monai[i]
        if i == 0:
            ref_first = torch.as_tensor(v)
    t_monai_1w = time.perf_counter() - t0
    size_monai_mb = _dir_size_bytes(monai_cache_1) / (1024 * 1024)

    # 2) Stock MONAI CacheNTransDataset cold build through DataLoader with `workers` workers
    monai_cache_nw = work_dir / "monai_cache_nw"
    ds_monai_nw = CacheNTransDataset(datalist, transform=_make_monai_transform(), cache_n_trans=5, cache_dir=str(monai_cache_nw))
    loader_nw = torch.utils.data.DataLoader(ds_monai_nw, batch_size=1, num_workers=workers, shuffle=False)
    t0 = time.perf_counter()
    for _ in loader_nw:
        pass
    t_monai_nw = time.perf_counter() - t0

    # 3) precache_3d --mode monai --dtype float32
    pre_monai_dir = work_dir / "precache_monai_f32"
    t0 = time.perf_counter()
    rc = precache_main(
        [
            "--datalist", str(datalist_path),
            "--cache-dir", str(pre_monai_dir),
            "--task", "pretrain",
            "--mode", "monai",
            "--device", device,
            "--dtype", "float32",
            "--num-readers", str(workers),
            "--num-writers", str(min(4, workers)),
        ]
    )
    assert rc == 0
    t_pre_monai = time.perf_counter() - t0
    size_pre_monai_mb = _dir_size_bytes(pre_monai_dir) / (1024 * 1024)

    # 4) precache_3d --mode fast-npy --dtype float16
    pre_npy_dir = work_dir / "precache_fast_npy_f16"
    manifest_path = work_dir / "precached_f16.json"
    t0 = time.perf_counter()
    rc = precache_main(
        [
            "--datalist", str(datalist_path),
            "--cache-dir", str(pre_npy_dir),
            "--output-datalist", str(manifest_path),
            "--task", "pretrain",
            "--mode", "fast-npy",
            "--device", device,
            "--dtype", "float16",
            "--num-readers", str(workers),
            "--num-writers", str(min(4, workers)),
        ]
    )
    assert rc == 0
    t_pre_npy = time.perf_counter() - t0
    size_pre_npy_mb = _dir_size_bytes(pre_npy_dir) / (1024 * 1024)

    # 5) Warm reads: stock MONAI .pt vs FastNpyPretrainDataset .npy
    t0 = time.perf_counter()
    for i in range(num_scans):
        _ = ds_monai[i]
    t_warm_monai = time.perf_counter() - t0

    manifest = json.loads(manifest_path.read_text())
    fast_ds = FastNpyPretrainDataset(manifest, transform=None)
    t0 = time.perf_counter()
    fast_first = None
    for i in range(num_scans):
        v = fast_ds[i]
        if i == 0:
            fast_first = v
    t_warm_fast = time.perf_counter() - t0

    # 6) Parity check (FP32 & FP16 vs MONAI)
    pre_monai_hit = CacheNTransDataset(datalist[:1], transform=Compose([lambda x: x] * 5), cache_n_trans=5, cache_dir=str(pre_monai_dir))
    got_f32 = torch.as_tensor(pre_monai_hit[0])
    max_err_f32 = (got_f32 - ref_first).abs().max().item()
    max_err_f16 = (fast_first - ref_first).abs().max().item()
    mean_err_f16 = (fast_first - ref_first).abs().mean().item()

    print("\n--- Cold Initial Cache Construction ---")
    print(f"{'Method':42s} {'Wall (s)':>9s} {'Vols/s':>8s} {'vs MONAI-1w':>12s} {'vs MONAI-nw':>12s} {'Cache MB':>10s}")
    print(f"{'Stock MONAI CacheNTrans (1 worker)':42s} {t_monai_1w:9.2f} {num_scans/t_monai_1w:8.2f} {'1.00x':>12s} {t_monai_nw/t_monai_1w:11.2f}x {size_monai_mb:10.1f}")
    print(f"{f'Stock MONAI DataLoader ({workers} workers)':42s} {t_monai_nw:9.2f} {num_scans/t_monai_nw:8.2f} {t_monai_1w/t_monai_nw:11.2f}x {'1.00x':>12s} {size_monai_mb:10.1f}")
    print(f"{f'precache_3d --mode monai fp32 ({workers}w)':42s} {t_pre_monai:9.2f} {num_scans/t_pre_monai:8.2f} {t_monai_1w/t_pre_monai:11.2f}x {t_monai_nw/t_pre_monai:11.2f}x {size_pre_monai_mb:10.1f}")
    print(f"{f'precache_3d --mode fast-npy fp16 ({workers}w)':42s} {t_pre_npy:9.2f} {num_scans/t_pre_npy:8.2f} {t_monai_1w/t_pre_npy:11.2f}x {t_monai_nw/t_pre_npy:11.2f}x {size_pre_npy_mb:10.1f}")

    print("\n--- Warm Cache Read Latency ---")
    print(f"Stock MONAI .pt load:   {t_warm_monai*1000/num_scans:6.2f} ms/vol ({num_scans/t_warm_monai:6.1f} vols/s)")
    print(f"FastNpy FP16 .npy load: {t_warm_fast*1000/num_scans:6.2f} ms/vol ({num_scans/t_warm_fast:6.1f} vols/s) -> {t_warm_monai/t_warm_fast:.2f}x faster")
    print(f"Disk footprint:         {size_monai_mb:.1f} MB -> {size_pre_npy_mb:.1f} MB ({size_monai_mb/max(size_pre_npy_mb, 1e-6):.2f}x smaller)")

    print("\n--- Numerical Parity vs Stock MONAI ---")
    print(f"Cropped shape: MONAI={tuple(ref_first.shape)}, precache={tuple(got_f32.shape)} (exact match: {got_f32.shape == ref_first.shape})")
    print(f"FP32 max abs diff: {max_err_f32:.2e}")
    print(f"FP16 max abs diff: {max_err_f16:.2e}, mean abs diff: {mean_err_f16:.2e}")


def benchmark_stage_breakdown(src_nifti: Path, label: str, device_str: str, work_dir: Path) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n--- Single-Volume Stage Breakdown: {label} (device={device_str}) ---")
    dev = torch.device(device_str)
    item = {"image": str(src_nifti), "shape": list(nib.load(str(src_nifti)).shape[:3]), "spacing": [1.0, 1.0, 1.0]}

    # Stock MONAI stages
    t0 = time.perf_counter()
    d = LoadImaged(keys=["image"], ensure_channel_first=True)(dict(item))
    t_m_load = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    d = Lambdad(keys=["image"], func=lambda x: torch.nan_to_num(x, torch.nanmean(x).item()))(d)
    t_m_nan = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    d = ScaleIntensityRangePercentilesd(keys=["image"], lower=0.05, upper=99.95, b_min=-1, b_max=1, clip=True)(d)
    t_m_scale = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    out_m = CropForegroundSwapSliceDims(select_fn=lambda x: x > -1)(d)
    t_m_crop = (time.perf_counter() - t0) * 1000

    pt_file = work_dir / "stage_monai.pt"
    t0 = time.perf_counter()
    torch.save(out_m, pt_file)
    t_m_save = (time.perf_counter() - t0) * 1000

    # precache_3d stages
    t0 = time.perf_counter()
    loaded_img = fast_load_nifti(str(src_nifti), single_frame_seed=0)
    t_p_load = (time.perf_counter() - t0) * 1000

    arr, slope, inter, _, _ = loaded_img
    was_int = arr.dtype.kind in ("i", "u")
    t0 = time.perf_counter()
    img = torch.from_numpy(arr)
    if dev.type == "cuda":
        img = img.pin_memory().to(dev, non_blocking=True)
    if img.dtype != torch.float32:
        img = img.to(torch.float32)
    if slope != 1.0:
        img.mul_(slope)
    if inter != 0.0:
        img.add_(inter)
    if not was_int and bool(torch.isnan(img).any().item()):
        img = torch.nan_to_num(img, nan=float(torch.nanmean(img).item()))
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_p_nan = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    img = gpu_scale_intensity_percentiles(img, lower=0.05, upper=99.95, b_min=-1.0, b_max=1.0, clip=True, inplace=True)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_p_scale = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    img, _ = gpu_crop_foreground(img, min_int=-1.0)
    arr_out = img.to(torch.float16).cpu().numpy()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_p_crop = (time.perf_counter() - t0) * 1000

    npy_file = work_dir / "stage_fast.npy"
    t0 = time.perf_counter()
    np.save(npy_file, arr_out, allow_pickle=False)
    t_p_save = (time.perf_counter() - t0) * 1000

    m_tot = t_m_load + t_m_nan + t_m_scale + t_m_crop + t_m_save
    p_tot = t_p_load + t_p_nan + t_p_scale + t_p_crop + t_p_save
    print(f"{'Stage':28s} {'MONAI (ms)':>11s} {'precache_3d (ms)':>17s} {'Speedup':>9s}")
    for name, tm, tp in [
        ("NIfTI decompress + load", t_m_load, t_p_load),
        ("Cast + NaN handling", t_m_nan, t_p_nan),
        ("Percentiles + scaling", t_m_scale, t_p_scale),
        ("Foreground crop + cast", t_m_crop, t_p_crop),
        ("Cache write (.pt vs .npy)", t_m_save, t_p_save),
        ("TOTAL (single volume)", m_tot, p_tot),
    ]:
        print(f"{name:28s} {tm:11.1f} {tp:17.1f} {tm/max(tp, 1e-6):8.2f}x")


def benchmark_4d_single_frame(work_dir: Path) -> None:
    print("\n--- 4D Multi-Frame NIfTI (96x96x64x16 int16) ---")
    rng = np.random.default_rng(3)
    data4d = rng.integers(-100, 1000, size=(96, 96, 64, 16), dtype=np.int16)
    for ext in (".nii", ".nii.gz"):
        p = work_dir / f"series4d{ext}"
        nib.save(nib.Nifti1Image(data4d, np.eye(4)), p)

        t0 = time.perf_counter()
        d = LoadImaged(keys=["image"], ensure_channel_first=True)({"image": str(p)})
        _ = d["image"][7:8]
        t_monai = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        arr, *_ = fast_load_nifti(str(p), single_frame_seed=0)
        t_fast = (time.perf_counter() - t0) * 1000
        print(f"4D {ext:7s}: MONAI full load = {t_monai:6.1f} ms | ArrayProxy 1-frame = {t_fast:6.1f} ms ({t_monai/t_fast:.2f}x faster)")


def main() -> int:
    parser = argparse.ArgumentParser("Benchmark 3DINO initial cache construction")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 2))
    parser.add_argument("--num-scans", type=int, default=8)
    parser.add_argument("--ct-num-scans", type=int, default=4)
    args = parser.parse_args()

    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device)
    print(f"PyTorch {torch.__version__}, NumPy {np.__version__}, CPU count={os.cpu_count()}, device={device}")

    with tempfile.TemporaryDirectory(prefix="bench_3dino_cache_") as td:
        td_path = Path(td)
        brats_nii = Path(REPO_ROOT) / "notebooks/example_imgs/BraTS_T1_PCA/orig.nii.gz"
        if brats_nii.exists():
            benchmark_dataset("Bundled BraTS T1 MRI (144x160x144 float32)", brats_nii, [1.0, 1.0, 1.0], args.num_scans, args.workers, device, td_path / "brats")
            benchmark_stage_breakdown(brats_nii, "BraTS MRI 144x160x144 float32", device, td_path / "brats_stage")

        ct_nii = td_path / "synthetic_ct.nii.gz"
        _create_synthetic_ct(ct_nii, shape=(512, 512, 128), seed=42)
        benchmark_dataset("Synthetic CT (512x512x128 int16)", ct_nii, [0.75, 0.75, 1.5], args.ct_num_scans, args.workers, device, td_path / "ct")
        benchmark_stage_breakdown(ct_nii, "Synthetic CT 512x512x128 int16", device, td_path / "ct_stage")

        benchmark_4d_single_frame(td_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
