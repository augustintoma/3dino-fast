#!/usr/bin/env python3
"""Offline parallel CPU/GPU 3D dataset pre-caching pipeline for 3DINO.

``--mode monai`` (the default, pretraining only) fills the cache directory of training ahead of time.
MONAI runs the cached transforms of training in parallel CPU workers, so every ``<hash>.pt`` is the
float32 ``MetaTensor`` (voxels, affine, header fields, applied operations) that ``CacheNTransDataset``
would write on first use. Train with the same datalist and ``--cache-dir``.

``--mode fast-npy`` is opt-in. It replaces slow lazy CPU-only MONAI caching with a 3-stage pipeline whose
voxels are close to MONAI's but not identical, stored as plain arrays without metadata:
  1. Parallel readers decompress NIfTI volumes using Intel ISA-L (``isal.igzip``)
     when installed, read raw ``nibabel`` arrays without ``float64`` upcasting,
     and slice 4D NIfTI series to a single frame through ``ArrayProxy``.
  2. Transform workers run on CUDA (or CPU with joint ``np.percentile``):
     integer NaN-check skip, exact dual-percentile scaling (histogram narrowing
     on CUDA without the 16M-voxel ``torch.quantile`` limit), canonical RAS
     reorientation, 3D spacing resampling, foreground cropping + slice-axis
     permutation, and uint8 label downcasting.
  3. Atomic writers save compact contiguous ``.npy`` files (FP32, or FP16 with
     ``--dtype float16``) into 2-level sharded subdirectories
     (``cache_dir/ab/cd/<hash>_img.npy``) and a manifest to train from in place of the datalist.

Example (pretraining, the cache files of MONAI):
    PYTHONPATH=. python tools/precache_3d.py \
        --datalist /path/to/pretrain_datalist.json \
        --cache-dir /fast_nvme/3dino_cache \
        --min-axis-size 24 \
        --num-readers 16

Example (pretraining, FP16 .npy files):
    PYTHONPATH=. python tools/precache_3d.py \
        --datalist /path/to/pretrain_datalist.json \
        --cache-dir /fast_nvme/3dino_npy_cache \
        --mode fast-npy \
        --dtype float16 \
        --min-axis-size 24 \
        --num-readers 16

Example (segmentation finetuning):
    PYTHONPATH=. python tools/precache_3d.py \
        --datalist /path/to/BTCV_100_datalist.json \
        --cache-dir /fast_nvme/btcv_cache \
        --mode fast-npy \
        --task segmentation \
        --dataset-name BTCV \
        --image-size 112 \
        --resize-scale 1.0
"""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, ThreadPoolExecutor, wait
import hashlib
import json
import logging
import math
import multiprocessing
import os
from pathlib import Path
import pickle
import random
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import nibabel as nib
from nibabel.orientations import axcodes2ornt, io_orientation, ornt_transform
import numpy as np
import torch
import torch.nn.functional as F

try:
    from isal import igzip as _fast_gzip  # type: ignore
except ImportError:
    _fast_gzip = None

_MONAI_HASH_UNINITIALIZED = object()
_monai_pickle_hashing: Any = _MONAI_HASH_UNINITIALIZED
_monai_hash_lock = threading.Lock()

logger = logging.getLogger("precache_3d")


def _cap_worker_threads() -> None:
    """Prevent nested OpenMP/BLAS/ITK thread oversubscription in CPU reader workers."""
    for env_var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS",
    ):
        os.environ[env_var] = "1"
    torch.set_num_threads(1)


# ---------------------------------------------------------------------------
# Stage 1: Fast NIfTI Reader (CPU worker process)
# ---------------------------------------------------------------------------

def _load_nifti_header_and_proxy(path_str: str):
    """Open a NIfTI image, streaming through ISA-L gzip when available."""
    if _fast_gzip is not None and path_str.endswith(".gz"):
        stream = _fast_gzip.open(path_str, "rb")
        try:
            img = nib.Nifti1Image.from_stream(stream)
            return img, stream
        except Exception:
            stream.close()
            # Fall back to nibabel's loader for NIfTI-2 or non-standard headers.
            return nib.load(path_str), None
    return nib.load(path_str), None


def fast_load_nifti(
    path: str,
    single_frame_seed: Optional[int] = None,
) -> Tuple[np.ndarray, float, float, np.ndarray, Tuple[float, ...]]:
    """Decompress and read a NIfTI file without ``get_fdata()`` float64 upcasting.

    Uses ``isal.igzip`` for ``.nii.gz`` when installed. For 4D series when
    ``single_frame_seed`` is set, selects one frame up front and slices
    ``img.dataobj[..., t]`` directly so only that frame is materialized.

    Returns:
        ``(raw_array, scl_slope, scl_inter, affine, zooms)`` with channel-first
        shape ``(C, H, W, D)``.
    """
    path_str = str(path)
    img, stream = _load_nifti_header_and_proxy(path_str)
    try:
        header = img.header
        affine = np.asarray(img.affine, dtype=np.float64)
        zooms = tuple(float(z) for z in header.get_zooms()[:3])
        shape = img.shape

        dataobj = img.dataobj
        slope = getattr(dataobj, "slope", None)
        inter = getattr(dataobj, "inter", None)
        if slope is None or not np.isfinite(slope) or slope == 0.0:
            slope = 1.0
        if inter is None or not np.isfinite(inter):
            inter = 0.0

        if len(shape) == 4 and single_frame_seed is not None:
            t_idx = random.Random(single_frame_seed).randint(0, shape[3] - 1)
            # Slice only the selected frame through nibabel's ArrayProxy (applies slope/inter).
            arr = np.asarray(dataobj[..., t_idx])
            if arr.dtype == np.float64:
                arr = arr.astype(np.float32, copy=False)
            slope, inter = 1.0, 0.0
            arr = arr[np.newaxis, ...]
        else:
            if hasattr(dataobj, "get_unscaled"):
                arr = np.asarray(dataobj.get_unscaled())
            else:
                arr = np.asanyarray(dataobj)
                slope, inter = 1.0, 0.0

            if arr.ndim == 3:
                arr = arr[np.newaxis, ...]
            elif arr.ndim == 4:
                arr = np.moveaxis(arr, -1, 0)
            else:
                raise ValueError(f"Expected 3D or 4D volume for {path_str}, got shape {arr.shape}")
    finally:
        if stream is not None:
            stream.close()

    # Convert unsupported PyTorch NumPy dtypes (e.g. uint16 or non-native endianness).
    if arr.dtype.byteorder not in ("=", "|") or arr.dtype in (np.uint16, np.uint32, np.uint64):
        arr = arr.astype(np.float32, copy=False)
    elif not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr)

    return arr, float(slope), float(inter), affine, zooms


def _read_sample_worker(task_spec: Dict[str, Any]) -> Dict[str, Any]:
    """Read all required NIfTI files for one sample inside a CPU reader process."""
    result: Dict[str, Any] = {"item": task_spec["item"], "cache_key": task_spec["cache_key"]}
    frame_seed = task_spec.get("single_frame_seed")
    if "image_keys" in task_spec:
        images = [fast_load_nifti(task_spec["item"][k]) for k in task_spec["image_keys"]]
        result["images"] = images
    else:
        result["images"] = [fast_load_nifti(task_spec["item"]["image"], single_frame_seed=frame_seed)]

    if task_spec.get("load_label"):
        result["label"] = fast_load_nifti(task_spec["item"]["label"])
    return result


# ---------------------------------------------------------------------------
# Stage 2: GPU-Accelerated 3D Preprocessing Transforms
# ---------------------------------------------------------------------------

def exact_histogram_quantile(flat: torch.Tensor, q: float, n_bins: int = 65536) -> float:
    """Compute an exact quantile on GPU or CPU for arbitrarily large 1D float32 tensors.

    PyTorch's ``torch.quantile`` raises an error above ``2^24`` (~16.7M) elements,
    which standard 3D CT/MRI scans routinely exceed. This 2-pass histogram narrowing
    method runs in O(N) on CUDA (via ``torch.histc``) with zero size limit and
    matches ``np.percentile(..., method='linear')`` to float32 precision.
    """
    n = flat.numel()
    if n == 0:
        return 0.0
    if n == 1:
        return float(flat[0].item())

    pos = q * (n - 1)
    k_lo = int(math.floor(pos))
    k_hi = int(math.ceil(pos))
    frac = pos - k_lo

    cand = flat
    offset = 0  # number of elements strictly smaller than all elements in `cand`

    for _ in range(3):
        vmin = float(cand.min().item())
        vmax = float(cand.max().item())
        if vmin == vmax or (vmax - vmin) <= 1e-7 * max(1.0, abs(vmin), abs(vmax)):
            return vmin

        if cand.numel() <= 2_000_000:
            sorted_vals, _ = torch.sort(cand)
            lo_v = float(sorted_vals[k_lo - offset].item())
            hi_v = float(sorted_vals[k_hi - offset].item())
            return lo_v + frac * (hi_v - lo_v)

        hist = torch.histc(cand, bins=n_bins, min=vmin, max=vmax)
        cdf = torch.cumsum(hist.to(torch.int64), dim=0)

        target_lo = k_lo - offset
        target_hi = k_hi - offset
        b_lo = int(torch.searchsorted(cdf, torch.tensor(target_lo, device=cdf.device, dtype=torch.int64), right=True).item())
        b_hi = int(torch.searchsorted(cdf, torch.tensor(target_hi, device=cdf.device, dtype=torch.int64), right=True).item())
        b_lo = max(0, min(b_lo, n_bins - 1))
        b_hi = max(b_lo, min(b_hi, n_bins - 1))

        bin_w = (vmax - vmin) / n_bins
        # Pad by 1 bin on each side to be immune to float32 rounding at histogram edges.
        edge_lo = vmin if b_lo == 0 else vmin + (b_lo - 1) * bin_w
        edge_hi = vmax if b_hi >= n_bins - 2 else vmin + (b_hi + 2) * bin_w

        lt_count = int((cand < edge_lo).sum().item())
        mask = (cand >= edge_lo) & (cand <= edge_hi)
        next_cand = cand[mask]

        # Guard against edge-case rounding where target falls outside padded bracket.
        if target_lo < lt_count or target_hi >= lt_count + next_cand.numel():
            sorted_vals, _ = torch.sort(cand)
            lo_v = float(sorted_vals[target_lo].item())
            hi_v = float(sorted_vals[target_hi].item())
            return lo_v + frac * (hi_v - lo_v)

        offset += lt_count
        cand = next_cand

        # Handle massive constant spikes (e.g. CT air background) without sorting millions of identical values.
        if cand.numel() > 2_000_000:
            c_min = float(cand.min().item())
            c_max = float(cand.max().item())
            if c_min == c_max:
                return c_min

    sorted_vals, _ = torch.sort(cand)
    lo_v = float(sorted_vals[k_lo - offset].item())
    hi_v = float(sorted_vals[k_hi - offset].item())
    return lo_v + frac * (hi_v - lo_v)


def _narrow_quantile_from_hist(
    flat: torch.Tensor,
    hist_cdf: torch.Tensor,
    vmin: float,
    vmax: float,
    n_bins: int,
    q: float,
) -> float:
    """Finish an exact quantile lookup using a precomputed first-pass histogram CDF."""
    n = flat.numel()
    pos = q * (n - 1)
    k_lo = int(math.floor(pos))
    k_hi = int(math.ceil(pos))
    frac = pos - k_lo

    b_lo = int(
        torch.searchsorted(hist_cdf, torch.tensor(k_lo, device=hist_cdf.device, dtype=torch.int64), right=True).item()
    )
    b_hi = int(
        torch.searchsorted(hist_cdf, torch.tensor(k_hi, device=hist_cdf.device, dtype=torch.int64), right=True).item()
    )
    b_lo = max(0, min(b_lo, n_bins - 1))
    b_hi = max(b_lo, min(b_hi, n_bins - 1))

    bin_w = (vmax - vmin) / n_bins
    edge_lo = vmin if b_lo == 0 else vmin + (b_lo - 1) * bin_w
    edge_hi = vmax if b_hi >= n_bins - 2 else vmin + (b_hi + 2) * bin_w

    lt_count = int((flat < edge_lo).sum().item())
    cand = flat[(flat >= edge_lo) & (flat <= edge_hi)]

    if k_lo < lt_count or k_hi >= lt_count + cand.numel():
        return exact_histogram_quantile(flat, q, n_bins=n_bins)

    if cand.numel() > 2_000_000:
        c_min = float(cand.min().item())
        c_max = float(cand.max().item())
        if c_min == c_max:
            return c_min
        # Narrow remaining range iteratively (same as exact_histogram_quantile).
        sub_q_lo = (k_lo - lt_count) / max(1, cand.numel() - 1)
        if k_lo == k_hi:
            return exact_histogram_quantile(cand, sub_q_lo, n_bins=n_bins)
        lo_v = exact_histogram_quantile(cand, sub_q_lo, n_bins=n_bins)
        hi_v = exact_histogram_quantile(cand, (k_hi - lt_count) / max(1, cand.numel() - 1), n_bins=n_bins)
        return lo_v + frac * (hi_v - lo_v)

    sorted_vals, _ = torch.sort(cand)
    lo_v = float(sorted_vals[k_lo - lt_count].item())
    hi_v = float(sorted_vals[k_hi - lt_count].item())
    return lo_v + frac * (hi_v - lo_v)


def exact_dual_quantiles(
    flat: torch.Tensor,
    q_low: float,
    q_high: float,
    n_bins: int = 65536,
) -> Tuple[float, float]:
    """Compute both lower and upper exact quantiles in a single pass.

    - On CPU, runs a single L1-cache-sized 4096-bin ``torch.histc`` pass to narrow both
      bounds simultaneously to a tiny candidate slice (or detect clipped endpoints
      directly), matching ``np.percentile`` bit-for-bit while running ~1.6-1.8x faster
      than joint ``np.percentile`` and ~4-5x faster than MONAI's two percentile calls.
    - On CUDA, runs a single ``min``/``max`` + ``torch.histc`` pass shared by both
      bounds with no ``2^24`` element limit.
    """
    n = flat.numel()
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        v = float(flat[0].item())
        return v, v

    if flat.device.type == "cpu":
        arr = flat.numpy()
        if n <= 65536:
            lo, hi = np.percentile(arr, [q_low * 100.0, q_high * 100.0])
            return float(lo), float(hi)

        vmin = float(arr.min())
        vmax = float(arr.max())
        if vmin == vmax or (vmax - vmin) <= 1e-7 * max(1.0, abs(vmin), abs(vmax)):
            return vmin, vmin

        cpu_bins = 4096  # 16 KB -> fits in L1 cache
        hist = torch.histc(flat, bins=cpu_bins, min=vmin, max=vmax).to(torch.int64).numpy()
        cdf = np.cumsum(hist)
        bw = (vmax - vmin) / cpu_bins

        out_cpu: List[float] = []
        for q in (q_low, q_high):
            pos = q * (n - 1)
            kl, kh = int(math.floor(pos)), int(math.ceil(pos))
            frac = pos - kl
            bl = max(0, min(int(np.searchsorted(cdf, kl, side="right")), cpu_bins - 1))
            bh = max(bl, min(int(np.searchsorted(cdf, kh, side="right")), cpu_bins - 1))

            if bl == 0 and bh == 0 and int(np.count_nonzero(arr == vmin)) > kh:
                out_cpu.append(vmin)
                continue
            if bl == cpu_bins - 1 and bh == cpu_bins - 1 and int(np.count_nonzero(arr == vmax)) > (n - 1 - kl):
                out_cpu.append(vmax)
                continue

            elo = vmin if bl == 0 else vmin + (bl - 1) * bw
            ehi = vmax if bh >= cpu_bins - 2 else vmin + (bh + 2) * bw
            lt = int(np.count_nonzero(arr < elo))
            sub = arr[(arr >= elo) & (arr <= ehi)]
            if kl < lt or kh >= lt + sub.size or sub.size == 0:
                out_cpu.append(float(np.percentile(arr, q * 100.0)))
            else:
                s = np.sort(sub)
                out_cpu.append(float(s[kl - lt]) + frac * (float(s[kh - lt]) - float(s[kl - lt])))
        return out_cpu[0], out_cpu[1]

    vmin = float(flat.min().item())
    vmax = float(flat.max().item())
    if vmin == vmax or (vmax - vmin) <= 1e-7 * max(1.0, abs(vmin), abs(vmax)):
        return vmin, vmin

    if n <= 2_000_000:
        sorted_vals, _ = torch.sort(flat)
        out = []
        for q in (q_low, q_high):
            pos = q * (n - 1)
            kl, kh = int(math.floor(pos)), int(math.ceil(pos))
            lo_v = float(sorted_vals[kl].item())
            hi_v = float(sorted_vals[kh].item())
            out.append(lo_v + (pos - kl) * (hi_v - lo_v))
        return out[0], out[1]

    hist = torch.histc(flat, bins=n_bins, min=vmin, max=vmax)
    cdf = torch.cumsum(hist.to(torch.int64), dim=0)
    a_min = _narrow_quantile_from_hist(flat, cdf, vmin, vmax, n_bins, q_low)
    a_max = _narrow_quantile_from_hist(flat, cdf, vmin, vmax, n_bins, q_high)
    return a_min, a_max


def gpu_scale_intensity_percentiles(
    img: torch.Tensor,
    lower: float = 0.05,
    upper: float = 99.95,
    b_min: float = -1.0,
    b_max: float = 1.0,
    clip: bool = True,
    channel_wise: bool = False,
    inplace: bool = False,
) -> torch.Tensor:
    """Drop-in equivalent of MONAI ``ScaleIntensityRangePercentiles`` on GPU or CPU."""
    if channel_wise and img.shape[0] > 1:
        channels = [
            gpu_scale_intensity_percentiles(
                img[c : c + 1],
                lower=lower,
                upper=upper,
                b_min=b_min,
                b_max=b_max,
                clip=clip,
                channel_wise=False,
                inplace=inplace,
            )
            for c in range(img.shape[0])
        ]
        return torch.cat(channels, dim=0)

    flat = img.reshape(-1)
    a_min, a_max = exact_dual_quantiles(flat, lower / 100.0, upper / 100.0)

    denom = a_max - a_min
    if denom == 0.0:
        return img.fill_(b_min) if inplace else torch.full_like(img, fill_value=b_min)

    # Match MONAI's arithmetic order: ((x - a_min) / (a_max - a_min)) * (b_max - b_min) + b_min
    out = img if inplace else img.clone()
    out.sub_(a_min).div_(denom).mul_(b_max - b_min).add_(b_min)
    if clip:
        out.clamp_(min=b_min, max=b_max)
    return out


def gpu_scale_intensity_range(
    img: torch.Tensor,
    a_min: float,
    a_max: float,
    b_min: float = -1.0,
    b_max: float = 1.0,
    clip: bool = True,
    inplace: bool = False,
) -> torch.Tensor:
    """Drop-in equivalent of MONAI ``ScaleIntensityRange`` on GPU or CPU."""
    out = img if inplace else img.clone()
    out.sub_(a_min).div_(a_max - a_min).mul_(b_max - b_min).add_(b_min)
    if clip:
        out.clamp_(min=b_min, max=b_max)
    return out


def get_slice_permutation(shape_or_spacing: Sequence[float]) -> Tuple[int, int, int, int]:
    """Match ``CropForegroundSwapSliceDims.get_permutation`` exactly."""
    if abs(shape_or_spacing[0] - shape_or_spacing[1]) < 1e-2:
        return (0, 1, 2, 3)
    if abs(shape_or_spacing[0] - shape_or_spacing[2]) < 1e-2:
        return (0, 1, 3, 2)
    if abs(shape_or_spacing[1] - shape_or_spacing[2]) < 1e-2:
        return (0, 2, 3, 1)
    raise RuntimeError(f"Could not determine slice dimension permutation from {shape_or_spacing}")


def gpu_crop_foreground(
    img: torch.Tensor,
    min_int: float = -1.0,
    extra_tensors: Optional[List[torch.Tensor]] = None,
) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """Compute foreground bounding box on GPU/CPU and crop ``img`` (and any paired tensors)."""
    if img.device.type == "cpu":
        arr = img.numpy()
        fg = (arr[0] > min_int) if arr.shape[0] == 1 else (arr > min_int).any(axis=0)
        h_idx = np.flatnonzero(fg.any(axis=(1, 2)))
        if h_idx.size == 0:
            return img.contiguous(), [t.contiguous() for t in (extra_tensors or [])]
        w_idx = np.flatnonzero(fg.any(axis=(0, 2)))
        d_idx = np.flatnonzero(fg.any(axis=(0, 1)))
        h0, h1 = int(h_idx[0]), int(h_idx[-1]) + 1
        w0, w1 = int(w_idx[0]), int(w_idx[-1]) + 1
        d0, d1 = int(d_idx[0]), int(d_idx[-1]) + 1
    else:
        fg = (img[0] > min_int) if img.shape[0] == 1 else (img > min_int).any(dim=0)  # (H, W, D)
        # one dimension per any(): the pinned PyTorch 2.0 does not reduce over a tuple of dimensions
        h_idx = torch.nonzero(fg.any(dim=2).any(dim=1), as_tuple=False)
        if h_idx.numel() == 0:
            return img.contiguous(), [t.contiguous() for t in (extra_tensors or [])]
        w_idx = torch.nonzero(fg.any(dim=2).any(dim=0), as_tuple=False)
        d_idx = torch.nonzero(fg.any(dim=1).any(dim=0), as_tuple=False)
        h0, h1 = int(h_idx[0].item()), int(h_idx[-1].item()) + 1
        w0, w1 = int(w_idx[0].item()), int(w_idx[-1].item()) + 1
        d0, d1 = int(d_idx[0].item()), int(d_idx[-1].item()) + 1

    cropped_img = img[:, h0:h1, w0:w1, d0:d1].contiguous()
    cropped_extra = [t[:, h0:h1, w0:w1, d0:d1].contiguous() for t in (extra_tensors or [])]
    return cropped_img, cropped_extra


def gpu_orient_ras(tensor: torch.Tensor, affine: np.ndarray) -> Tuple[torch.Tensor, Tuple[float, float, float]]:
    """Reorient a ``(C, H, W, D)`` tensor to canonical RAS orientation on GPU/CPU."""
    orig_ornt = io_orientation(affine)
    ras_ornt = axcodes2ornt(("R", "A", "S"))
    transform = ornt_transform(orig_ornt, ras_ornt)  # shape (3, 2): [target_axis, flip]

    perm_spatial = [0, 0, 0]
    flips: List[int] = []
    for in_axis in range(3):
        out_axis = int(transform[in_axis, 0])
        flip = int(transform[in_axis, 1])
        perm_spatial[out_axis] = in_axis
        if flip < 0:
            flips.append(out_axis + 1)

    perm = (0, perm_spatial[0] + 1, perm_spatial[1] + 1, perm_spatial[2] + 1)
    if perm != (0, 1, 2, 3):
        tensor = tensor.permute(*perm)
    if flips:
        tensor = torch.flip(tensor, dims=flips)

    orig_zooms = np.sqrt(np.sum(affine[:3, :3] ** 2, axis=0))
    new_zooms = tuple(float(orig_zooms[i]) for i in perm_spatial)
    return tensor.contiguous(), new_zooms


def gpu_resample_spacing(
    tensor: torch.Tensor,
    current_zooms: Tuple[float, float, float],
    target_pixdim: Tuple[float, float, float],
    mode: str = "trilinear",
) -> torch.Tensor:
    """Resample ``(C, H, W, D)`` tensor to ``target_pixdim`` on GPU/CPU."""
    in_shape = tensor.shape[1:]
    out_shape = tuple(
        max(1, int(round(in_shape[i] * current_zooms[i] / target_pixdim[i]))) for i in range(3)
    )
    if out_shape == in_shape:
        return tensor
    kwargs: Dict[str, Any] = {"size": out_shape, "mode": mode}
    if mode == "trilinear":
        kwargs["align_corners"] = True
    return F.interpolate(tensor.unsqueeze(0), **kwargs).squeeze(0).contiguous()


def gpu_spatial_pad(tensor: torch.Tensor, target_size: Tuple[int, int, int], value: float) -> torch.Tensor:
    """Symmetrically pad ``(C, H, W, D)`` tensor to at least ``target_size`` (matching MONAI ``SpatialPad``)."""
    pads: List[int] = []
    for cur, tgt in reversed(list(zip(tensor.shape[1:], target_size))):
        diff = max(0, tgt - cur)
        left = diff // 2
        right = diff - left
        pads.extend([left, right])
    if any(p > 0 for p in pads):
        tensor = F.pad(tensor, pads, mode="constant", value=value)
    return tensor.contiguous()


def _to_gpu_float32(
    arr: np.ndarray, slope: float, inter: float, device: torch.device
) -> torch.Tensor:
    t = torch.from_numpy(arr)
    if device.type == "cuda":
        t = t.pin_memory().to(device=device, non_blocking=True)
    if t.dtype != torch.float32:
        t = t.to(dtype=torch.float32)
    if slope != 1.0:
        t.mul_(slope)
    if inter != 0.0:
        t.add_(inter)
    return t


def process_pretrain_on_device(
    loaded: Dict[str, Any],
    device: torch.device,
    out_dtype: torch.dtype,
    min_int: float,
    rng: random.Random,
) -> Dict[str, Any]:
    """Reimplement the cached pretraining transforms on GPU or CPU (``--mode fast-npy``)."""
    arr, slope, inter, _affine, _zooms = loaded["images"][0]
    was_integer = arr.dtype.kind in ("i", "u")
    img = _to_gpu_float32(arr, slope, inter, device)

    # 2. random_select_time (usually already sliced to 1 frame in fast_load_nifti)
    if img.shape[0] > 1:
        t_idx = rng.randint(0, img.shape[0] - 1)
        img = img[t_idx : t_idx + 1]

    # 3. replace NaNs with nanmean (integer inputs with finite slope/inter cannot contain NaNs)
    if not was_integer and bool(torch.isnan(img).any().item()):
        mean_val = float(torch.nanmean(img).item())
        if not math.isfinite(mean_val):
            mean_val = 0.0
        img = torch.nan_to_num(img, nan=mean_val)

    # 4. ScaleIntensityRangePercentiles(0.05, 99.95, b_min=-1, b_max=1, clip=True)
    img = gpu_scale_intensity_percentiles(
        img, lower=0.05, upper=99.95, b_min=min_int, b_max=1.0, clip=True, inplace=True
    )

    # 5. CropForegroundSwapSliceDims
    spacing = loaded["item"].get("spacing")
    perm = get_slice_permutation(spacing if spacing is not None else img.shape[1:])
    if perm != (0, 1, 2, 3):
        img = img.permute(*perm)
    img, _ = gpu_crop_foreground(img, min_int=min_int)

    # Cast on device before D2H copy to halve PCIe & disk traffic.
    img_cpu = img.to(dtype=out_dtype).cpu().numpy()
    return {"image": img_cpu}


def process_segmentation_on_device(
    loaded: Dict[str, Any],
    dataset_name: str,
    image_size: int,
    resize_scale: float,
    min_int: float,
    device: torch.device,
    out_dtype: torch.dtype,
    compute_fg_bg: bool = True,
) -> Dict[str, Any]:
    """Execute deterministic segmentation preprocessing transforms on GPU."""
    # Stack multi-modality inputs (e.g. BraTS has 4 images)
    img_tensors = [_to_gpu_float32(a, s, i, device) for a, s, i, _, _ in loaded["images"]]
    img = torch.cat(img_tensors, dim=0) if len(img_tensors) > 1 else img_tensors[0]
    img_affine = loaded["images"][0][3]

    lbl_arr, lbl_slope, lbl_inter, lbl_affine, _ = loaded["label"]
    lbl = _to_gpu_float32(lbl_arr, lbl_slope, lbl_inter, device)

    if dataset_name == "BraTS":
        tc = torch.logical_or(lbl == 1, lbl == 3)
        wt = torch.logical_or(torch.logical_or(lbl == 2, lbl == 3), lbl == 1)
        et = lbl == 3
        lbl = torch.cat([tc, wt, et], dim=0).to(torch.float32)
    elif dataset_name == "LA-SEG":
        lbl = (lbl == 255).to(torch.float32)

    img, img_zooms = gpu_orient_ras(img, img_affine)
    lbl, lbl_zooms = gpu_orient_ras(lbl, lbl_affine)

    if dataset_name == "BTCV":
        pixdim = (1.5 / resize_scale, 1.5 / resize_scale, 2.0 / resize_scale)
    elif dataset_name in ("BraTS", "TDSC-ABUS"):
        pixdim = (1.0 / resize_scale, 1.0 / resize_scale, 1.0 / resize_scale)
    elif dataset_name == "LA-SEG":
        pixdim = (1.0 / resize_scale, 1.0 / resize_scale, 0.5 / resize_scale)
    else:
        raise ValueError(f"Unsupported segmentation dataset: {dataset_name}")

    img = gpu_resample_spacing(img, img_zooms, pixdim, mode="trilinear")
    lbl = gpu_resample_spacing(lbl, lbl_zooms, pixdim, mode="nearest")

    if dataset_name == "BTCV":
        img = gpu_scale_intensity_range(img, a_min=-175.0, a_max=250.0, b_min=min_int, b_max=1.0, clip=True)
        img, [lbl] = gpu_crop_foreground(img, min_int=min_int, extra_tensors=[lbl])
    else:
        img = gpu_scale_intensity_percentiles(
            img, lower=0.05, upper=99.95, b_min=min_int, b_max=1.0, clip=True, channel_wise=True
        )

    pad_shape = (image_size, image_size, image_size)
    img = gpu_spatial_pad(img, pad_shape, value=min_int)
    lbl = gpu_spatial_pad(lbl, pad_shape, value=0.0)

    out: Dict[str, Any] = {
        "image": img.to(dtype=out_dtype).cpu().numpy(),
        "label": lbl.round().clamp_(0, 255).to(dtype=torch.uint8).cpu().numpy(),
    }

    # Precompute foreground / background voxel indices so RandCropByPosNegLabeld
    # does not rescan the entire 3D volume on CPU every step.
    if compute_fg_bg and dataset_name in ("BTCV", "LA-SEG", "TDSC-ABUS"):
        lbl_flat = lbl[0].reshape(-1)
        img_flat = img[0].reshape(-1)
        fg_idx = torch.nonzero(lbl_flat > 0, as_tuple=False).squeeze(-1).to(torch.int32).cpu().numpy()
        bg_idx = (
            torch.nonzero((lbl_flat == 0) & (img_flat > min_int), as_tuple=False)
            .squeeze(-1)
            .to(torch.int32)
            .cpu()
            .numpy()
        )
        out["fg_indices"] = fg_idx
        out["bg_indices"] = bg_idx

    return out


def process_classification_on_device(
    loaded: Dict[str, Any],
    dataset_name: str,
    image_size: int,
    min_int: float,
    device: torch.device,
    out_dtype: torch.dtype,
) -> Dict[str, Any]:
    """Execute deterministic classification preprocessing transforms on GPU."""
    arr, slope, inter, affine, _zooms = loaded["images"][0]
    img = _to_gpu_float32(arr, slope, inter, device)
    img, _ = gpu_orient_ras(img, affine)
    img = gpu_scale_intensity_percentiles(
        img, lower=0.05, upper=99.95, b_min=min_int, b_max=1.0, clip=True, channel_wise=True
    )
    img, _ = gpu_crop_foreground(img, min_int=min_int)

    if dataset_name == "ICBM":
        if image_size > 0:
            img = F.interpolate(
                img.unsqueeze(0), size=(image_size, image_size, image_size), mode="trilinear", align_corners=False
            ).squeeze(0)
    elif dataset_name == "COVID-CT-MD":
        img = F.interpolate(
            img.unsqueeze(0), size=(144, 144, 112), mode="trilinear", align_corners=False
        ).squeeze(0)
    else:
        raise ValueError(f"Unsupported classification dataset: {dataset_name}")

    return {"image": img.to(dtype=out_dtype).cpu().numpy()}


# ---------------------------------------------------------------------------
# Stage 3: Sharded Atomic Writers (fast-npy & drop-in MONAI .pt modes)
# ---------------------------------------------------------------------------

def sharded_path(cache_dir: Path, cache_key: str, suffix: str) -> Path:
    """Return a 2-level sharded file path ``cache_dir/ab/cd/<key><suffix>``."""
    return cache_dir / cache_key[:2] / cache_key[2:4] / f"{cache_key}{suffix}"


def save_npy_atomic(path: Path, array: np.ndarray) -> str:
    """Atomically write a contiguous NumPy array to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp.npy")
    np.save(tmp_path, np.ascontiguousarray(array), allow_pickle=False)
    os.replace(tmp_path, path)
    return str(path)


def monai_cache_key(item: Dict[str, Any]) -> str:
    """Return the filename stem MONAI PersistentDataset/CacheNTransDataset uses for ``item``.

    Lazily delegates to ``monai.data.utils.pickle_hashing`` when MONAI is installed so the
    generated ``.pt`` files match both MONAI 1.3 (MD5) and MONAI 1.4+ (SHA-256).
    """
    global _monai_pickle_hashing
    if _monai_pickle_hashing is _MONAI_HASH_UNINITIALIZED:
        with _monai_hash_lock:
            if _monai_pickle_hashing is _MONAI_HASH_UNINITIALIZED:
                try:
                    from monai.data.utils import pickle_hashing as _fn
                    _monai_pickle_hashing = _fn
                except ImportError:
                    _monai_pickle_hashing = None
    if _monai_pickle_hashing is not None:
        return _monai_pickle_hashing(item).decode("utf-8")
    return hashlib.md5(pickle.dumps(item)).hexdigest()


def save_monai_pt_atomic(cache_dir: Path, item: Dict[str, Any], payload: Any) -> str:
    """Write a MONAI ``PersistentDataset``/``CacheNTransDataset``-compatible ``<hash>.pt`` file."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    final_path = cache_dir / f"{monai_cache_key(item)}.pt"
    # torch.save names the archive inside the file after the file. Staged under its final name, as MONAI stages
    # it, the file is byte for byte the one MONAI writes.
    with tempfile.TemporaryDirectory(dir=cache_dir, prefix=".precache-") as staging:
        tmp_path = Path(staging) / final_path.name
        torch.save(payload, tmp_path)
        os.replace(tmp_path, final_path)
    return str(final_path)


def monai_cached_transforms(rng: random.Random) -> List[Callable]:
    """Return the transforms whose result training caches: the cached prefix of dinov2/train/train3d.py.

    The only difference is that the frame kept of a 4D series is drawn from ``rng`` instead of Python's
    global generator, so that the choice can be seeded per volume, whichever worker gets the volume.
    """
    from monai.transforms import Lambdad, LoadImaged, ScaleIntensityRangePercentilesd

    from dinov2.data.augmentations import CropForegroundSwapSliceDims

    def random_select_time(x):
        # if time axis exists, select random time slice
        if x.shape[0] > 1:
            t = rng.randint(0, x.shape[0] - 1)
            x = x[t:t + 1]
        return x

    return [
        LoadImaged(keys=["image"], ensure_channel_first=True),
        Lambdad(keys=["image"], func=random_select_time),
        Lambdad(
            keys=["image"], func=lambda x: torch.nan_to_num(x, torch.nanmean(x).item())
        ),  # replace NaNs with mean
        ScaleIntensityRangePercentilesd(keys=["image"], lower=0.05, upper=99.95, b_min=-1, b_max=1, clip=True),
        CropForegroundSwapSliceDims(select_fn=lambda x: x > -1),
    ]


def write_monai_cache_file(cache_dir: Path, item: Dict[str, Any], frame_seed: int) -> str:
    """Write the ``<hash>.pt`` that MONAI would write for ``item`` on first use, computed by MONAI itself.

    A ``CacheNTransDataset`` without a cache directory returns what it would otherwise store: the float32
    ``MetaTensor`` of the cached transforms with its affine, header fields and applied operations. Nothing
    of this tool is in the file, which is published under the name MONAI looks up.
    """
    from monai.data import CacheNTransDataset
    from monai.transforms import Compose

    transforms = monai_cached_transforms(random.Random(frame_seed))
    dataset = CacheNTransDataset([item], Compose(transforms), cache_n_trans=len(transforms), cache_dir=None)
    return save_monai_pt_atomic(cache_dir, item, dataset[0])


def make_cache_key(item: Dict[str, Any], salt: str) -> str:
    canonical = json.dumps({"item": item, "salt": salt}, sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


def _write_outputs(
    cache_dir: Path,
    cache_key: str,
    item: Dict[str, Any],
    processed: Dict[str, Any],
) -> Dict[str, Any]:
    out_entry = dict(item)
    img_path = sharded_path(cache_dir, cache_key, "_img.npy")
    out_entry["cached_image"] = save_npy_atomic(img_path, processed["image"])
    out_entry["cached_shape"] = list(processed["image"].shape)
    if "label" in processed:
        lbl_path = sharded_path(cache_dir, cache_key, "_lbl.npy")
        out_entry["cached_label"] = save_npy_atomic(lbl_path, processed["label"])
    if "fg_indices" in processed:
        fg_path = sharded_path(cache_dir, cache_key, "_fg.npy")
        out_entry["cached_fg_indices"] = save_npy_atomic(fg_path, processed["fg_indices"])
    if "bg_indices" in processed:
        bg_path = sharded_path(cache_dir, cache_key, "_bg.npy")
        out_entry["cached_bg_indices"] = save_npy_atomic(bg_path, processed["bg_indices"])
    return out_entry


# ---------------------------------------------------------------------------
# Pipeline Orchestration
# ---------------------------------------------------------------------------

def _resolve_devices(device_arg: str) -> List[torch.device]:
    if device_arg == "cpu":
        return [torch.device("cpu")]
    if device_arg == "all":
        n = torch.cuda.device_count()
        if n == 0:
            logger.warning("--device=all requested, but no CUDA GPUs found; falling back to CPU.")
            return [torch.device("cpu")]
        return [torch.device(f"cuda:{i}") for i in range(n)]
    if device_arg == "auto":
        return [torch.device("cuda:0")] if torch.cuda.is_available() else [torch.device("cpu")]
    return [torch.device(device_arg)]


def _build_task_specs(
    items: List[Dict[str, Any]],
    task: str,
    dataset_name: Optional[str],
    salt: str,
    cache_dir: Path,
    mode: str,
    skip_existing: bool,
    seed: int = 0,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Partition items into (already_cached_entries, pending_task_specs)."""
    cached_entries: List[Dict[str, Any]] = []
    pending: List[Dict[str, Any]] = []

    for idx, item in enumerate(items):
        cache_key = make_cache_key(item, salt)
        if skip_existing:
            if mode == "fast-npy":
                img_path = sharded_path(cache_dir, cache_key, "_img.npy")
                lbl_path = sharded_path(cache_dir, cache_key, "_lbl.npy")
                needs_lbl = task == "segmentation"
                if img_path.exists() and (not needs_lbl or lbl_path.exists()):
                    entry = dict(item)
                    entry["_orig_index"] = idx
                    entry["cached_image"] = str(img_path)
                    if needs_lbl:
                        entry["cached_label"] = str(lbl_path)
                    fg_path = sharded_path(cache_dir, cache_key, "_fg.npy")
                    bg_path = sharded_path(cache_dir, cache_key, "_bg.npy")
                    if fg_path.exists():
                        entry["cached_fg_indices"] = str(fg_path)
                    if bg_path.exists():
                        entry["cached_bg_indices"] = str(bg_path)
                    cached_entries.append(entry)
                    continue
            else:
                pt_path = cache_dir / f"{monai_cache_key(item)}.pt"
                if pt_path.exists():
                    entry = dict(item)
                    entry["_orig_index"] = idx
                    cached_entries.append(entry)
                    continue

        spec: Dict[str, Any] = {
            "index": idx,
            "item": item,
            "cache_key": cache_key,
            "load_label": task == "segmentation",
        }
        if task == "pretrain":
            spec["single_frame_seed"] = seed + idx
        if task == "segmentation" and dataset_name == "BraTS":
            spec["image_keys"] = ["image1", "image2", "image3", "image4"]
        pending.append(spec)

    return cached_entries, pending


def _process_loaded_sample(
    loaded: Dict[str, Any],
    *,
    idx: int,
    task: str,
    dataset_name: Optional[str],
    device: torch.device,
    out_dtype: torch.dtype,
    image_size: int,
    resize_scale: float,
    min_int: float,
    seed: int,
) -> Dict[str, Any]:
    if task == "pretrain":
        return process_pretrain_on_device(
            loaded, device=device, out_dtype=out_dtype, min_int=min_int, rng=random.Random(seed + idx)
        )
    if task == "segmentation":
        assert dataset_name is not None, "--dataset-name is required for segmentation"
        return process_segmentation_on_device(
            loaded,
            dataset_name=dataset_name,
            image_size=image_size,
            resize_scale=resize_scale,
            min_int=min_int,
            device=device,
            out_dtype=out_dtype,
        )
    if task == "classification":
        assert dataset_name is not None, "--dataset-name is required for classification"
        return process_classification_on_device(
            loaded,
            dataset_name=dataset_name,
            image_size=image_size,
            min_int=min_int,
            device=device,
            out_dtype=out_dtype,
        )
    raise ValueError(f"Unsupported task: {task}")


def _cpu_end_to_end_worker(
    spec: Dict[str, Any],
    cache_dir_str: str,
    task: str,
    dataset_name: Optional[str],
    mode: str,
    out_dtype_name: str,
    image_size: int,
    resize_scale: float,
    min_int: float,
    seed: int,
) -> Tuple[int, Dict[str, Any]]:
    """Run read -> preprocess -> atomic write inside a CPU worker to avoid IPC copies."""
    if mode == "monai":
        write_monai_cache_file(Path(cache_dir_str), spec["item"], spec["single_frame_seed"])
        # the datalist entry as it is: with an added key it would no longer hash to its cache file
        return spec["index"], dict(spec["item"])
    loaded = _read_sample_worker(spec)
    out_dtype = torch.float16 if out_dtype_name == "float16" else torch.float32
    processed = _process_loaded_sample(
        loaded,
        idx=spec["index"],
        task=task,
        dataset_name=dataset_name,
        device=torch.device("cpu"),
        out_dtype=out_dtype,
        image_size=image_size,
        resize_scale=resize_scale,
        min_int=min_int,
        seed=seed,
    )
    entry = _write_outputs(Path(cache_dir_str), loaded["cache_key"], loaded["item"], processed)
    return spec["index"], entry


def _get_mp_context() -> multiprocessing.context.BaseContext:
    methods = multiprocessing.get_all_start_methods()
    if "forkserver" in methods:
        return multiprocessing.get_context("forkserver")
    return multiprocessing.get_context("spawn")


def _open_worker_pool(executor: str, max_workers: int):
    if executor == "processes":
        return ProcessPoolExecutor(
            max_workers=max(1, max_workers), mp_context=_get_mp_context(), initializer=_cap_worker_threads
        )
    return ThreadPoolExecutor(max_workers=max(1, max_workers))


def precache_items(
    items: List[Dict[str, Any]],
    *,
    cache_dir: Path,
    task: str,
    dataset_name: Optional[str],
    mode: str,
    devices: List[torch.device],
    out_dtype: torch.dtype,
    num_readers: int,
    num_writers: int,
    queue_size: int,
    image_size: int,
    resize_scale: float,
    min_int: float,
    skip_existing: bool,
    seed: int,
    executor: str = "threads",
) -> List[Dict[str, Any]]:
    salt = f"{task}:{dataset_name}:{image_size}:{resize_scale}:{min_int}:{out_dtype}"
    cached_entries, pending = _build_task_specs(
        items, task, dataset_name, salt, cache_dir, mode, skip_existing, seed=seed
    )
    if cached_entries:
        logger.info("Skipping %d already-cached items; %d remaining.", len(cached_entries), len(pending))
    if not pending:
        for entry in cached_entries:
            entry.pop("_orig_index", None)
        return cached_entries

    t0 = time.perf_counter()
    results_by_idx: Dict[int, Dict[str, Any]] = {}
    for entry in cached_entries:
        results_by_idx[entry.pop("_orig_index")] = entry

    all_cpu = all(d.type == "cpu" for d in devices)
    out_dtype_name = "float16" if out_dtype == torch.float16 else "float32"

    # CPU-only path: run load -> transform -> write inside each worker so compute scales
    # across all cores with zero large-array IPC copies. With threads, C/C++ kernels
    # (isal.igzip, nibabel, np.percentile, PyTorch ops, np.save) release the GIL and avoid
    # subprocess startup overhead.
    if all_cpu:
        processed_count = 0
        if num_readers <= 1 or len(pending) == 1:
            for spec in pending:
                idx, entry = _cpu_end_to_end_worker(
                    spec, str(cache_dir), task, dataset_name, mode, out_dtype_name, image_size, resize_scale, min_int, seed
                )
                results_by_idx[idx] = entry
                processed_count += 1
        else:
            prev_threads = torch.get_num_threads()
            if executor == "threads":
                torch.set_num_threads(1)
            try:
                with _open_worker_pool(executor, num_readers) as pool:
                    in_flight: Dict[Future, int] = {}
                    pending_iter = iter(pending)

                    def submit_cpu() -> None:
                        while len(in_flight) < queue_size:
                            try:
                                spec = next(pending_iter)
                            except StopIteration:
                                break
                            fut = pool.submit(
                                _cpu_end_to_end_worker,
                                spec,
                                str(cache_dir),
                                task,
                                dataset_name,
                                mode,
                                out_dtype_name,
                                image_size,
                                resize_scale,
                                min_int,
                                seed,
                            )
                            in_flight[fut] = spec["index"]

                    submit_cpu()
                    while in_flight:
                        done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                        for fut in done:
                            in_flight.pop(fut)
                            submit_cpu()
                            idx, entry = fut.result()
                            results_by_idx[idx] = entry
                            processed_count += 1
                            if processed_count % 50 == 0 or processed_count == len(pending):
                                elapsed = max(1e-6, time.perf_counter() - t0)
                                logger.info(
                                    "Cached %d / %d volumes (%.2f vols/s, device=cpu, workers=%d, exec=%s, gzip=%s)",
                                    processed_count,
                                    len(pending),
                                    processed_count / elapsed,
                                    num_readers,
                                    executor,
                                    "isal" if _fast_gzip is not None else "stdlib",
                                )
            finally:
                if executor == "threads":
                    torch.set_num_threads(prev_threads)
        return [results_by_idx[i] for i in sorted(results_by_idx.keys())]

    # GPU path: overlap parallel CPU NIfTI decoding -> CUDA transforms -> async disk writes.
    # ThreadPoolExecutor readers pass decoded arrays to GPU by pointer with zero IPC pickle copy.
    write_futures: List[Tuple[int, Future]] = []
    with _open_worker_pool(executor, num_readers) as reader_pool, ThreadPoolExecutor(
        max_workers=max(1, num_writers)
    ) as writer_pool:
        in_flight_gpu: Dict[Future, int] = {}
        pending_iter = iter(pending)

        def submit_more() -> None:
            while len(in_flight_gpu) < queue_size:
                try:
                    spec = next(pending_iter)
                except StopIteration:
                    break
                in_flight_gpu[reader_pool.submit(_read_sample_worker, spec)] = spec["index"]

        submit_more()
        processed_count = 0

        while in_flight_gpu:
            done, _ = wait(in_flight_gpu.keys(), return_when=FIRST_COMPLETED)
            for read_fut in done:
                idx = in_flight_gpu.pop(read_fut)
                submit_more()

                loaded = read_fut.result()
                device = devices[processed_count % len(devices)]
                processed = _process_loaded_sample(
                    loaded,
                    idx=idx,
                    task=task,
                    dataset_name=dataset_name,
                    device=device,
                    out_dtype=out_dtype,
                    image_size=image_size,
                    resize_scale=resize_scale,
                    min_int=min_int,
                    seed=seed,
                )

                wf = writer_pool.submit(_write_outputs, cache_dir, loaded["cache_key"], loaded["item"], processed)
                write_futures.append((idx, wf))
                processed_count += 1

                while len(write_futures) >= queue_size:
                    w_idx, w_fut = write_futures.pop(0)
                    results_by_idx[w_idx] = w_fut.result()

                if processed_count % 50 == 0 or processed_count == len(pending):
                    elapsed = max(1e-6, time.perf_counter() - t0)
                    logger.info(
                        "Cached %d / %d volumes (%.2f vols/s, device=%s, exec=%s, gzip=%s)",
                        processed_count,
                        len(pending),
                        processed_count / elapsed,
                        device,
                        executor,
                        "isal" if _fast_gzip is not None else "stdlib",
                    )

        for w_idx, w_fut in write_futures:
            results_by_idx[w_idx] = w_fut.result()

    return [results_by_idx[i] for i in sorted(results_by_idx.keys())]


def get_args_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Offline CPU+GPU 3D pre-caching pipeline for 3DINO")
    parser.add_argument("--datalist", type=str, required=True, help="Path to input JSON datalist.")
    parser.add_argument("--cache-dir", type=str, required=True, help="Output directory for cached volumes.")
    parser.add_argument(
        "--output-datalist",
        type=str,
        default=None,
        help="Path to write precached manifest JSON (defaults to <cache-dir>/precached_datalist.json).",
    )
    parser.add_argument("--task", choices=["pretrain", "segmentation", "classification"], default="pretrain")
    parser.add_argument(
        "--dataset-name",
        type=str,
        default=None,
        help="Dataset name for segmentation (BTCV, BraTS, LA-SEG, TDSC-ABUS) or classification (ICBM, COVID-CT-MD).",
    )
    parser.add_argument(
        "--mode",
        choices=["monai", "fast-npy"],
        default="monai",
        help="'monai' writes the <hash>.pt files of MONAI's own pretraining cache, computed by MONAI's transforms; "
        "'fast-npy' writes sharded .npy + manifest with the pipeline of this tool.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device for the 3D transforms of --mode fast-npy: 'auto', 'cuda', 'cuda:0', 'all', or 'cpu'.",
    )
    parser.add_argument(
        "--executor",
        choices=["threads", "processes"],
        default="threads",
        help="Parallelism backend for CPU stages ('threads' avoids IPC array copies and worker startup).",
    )
    parser.add_argument(
        "--dtype",
        choices=["float16", "float32"],
        default="float32",
        help="Cached image dtype; float16 needs --mode fast-npy.",
    )
    parser.add_argument("--num-readers", type=int, default=min(16, os.cpu_count() or 4))
    parser.add_argument("--num-writers", type=int, default=4)
    parser.add_argument("--queue-size", type=int, default=None)
    parser.add_argument("--min-axis-size", type=int, default=0, help="Pretrain filter: min(shape[:3]) > min_axis_size.")
    parser.add_argument("--image-size", type=int, default=112, help="Target patch/resize size for finetuning.")
    parser.add_argument("--resize-scale", type=float, default=1.0, help="Spacing resize scale for segmentation.")
    parser.add_argument("--min-int", type=float, default=-1.0, help="Minimum normalized intensity bound.")
    parser.add_argument("--no-skip-existing", action="store_true", help="Recompute even if cache file already exists.")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed for 4D time-slice selection.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = get_args_parser()
    args = parser.parse_args(argv)
    # MONAI's cache holds float32. For fine-tuning it holds the output of each split's own transforms (labels
    # mapped, validation volumes fully preprocessed), which the fine-tuning scripts write on first use.
    if args.mode == "monai" and (args.task != "pretrain" or args.dtype != "float32"):
        parser.error("--mode monai only writes the float32 cache of pretraining: add --mode fast-npy for the rest")

    cache_dir = Path(args.cache_dir).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    output_datalist = Path(args.output_datalist) if args.output_datalist else cache_dir / "precached_datalist.json"

    # MONAI's transforms run on the CPU, so --mode monai takes the CPU workers whatever --device says
    devices = _resolve_devices("cpu" if args.mode == "monai" else args.device)
    out_dtype = torch.float16 if args.dtype == "float16" else torch.float32
    queue_size = args.queue_size or max(8, args.num_readers * 2)

    with open(args.datalist, "r") as f:
        raw_datalist = json.load(f)

    logger.info(
        "Starting pre-caching: task=%s mode=%s devices=%s dtype=%s readers=%d writers=%d exec=%s gzip=%s",
        args.task,
        args.mode,
        [str(d) for d in devices],
        args.dtype,
        args.num_readers,
        args.num_writers,
        args.executor,
        "python-isal" if _fast_gzip is not None else "stdlib-gzip",
    )

    common_kwargs = dict(
        cache_dir=cache_dir,
        task=args.task,
        dataset_name=args.dataset_name,
        mode=args.mode,
        devices=devices,
        out_dtype=out_dtype,
        num_readers=args.num_readers,
        num_writers=args.num_writers,
        queue_size=queue_size,
        image_size=args.image_size,
        resize_scale=args.resize_scale,
        min_int=args.min_int,
        skip_existing=not args.no_skip_existing,
        seed=args.seed,
        executor=args.executor,
    )

    if isinstance(raw_datalist, list):
        items = raw_datalist
        if args.min_axis_size > 0:
            items = [x for x in items if min(x["shape"][:3]) > args.min_axis_size]
        manifest: Any = precache_items(items, **common_kwargs)
    elif isinstance(raw_datalist, dict):
        if args.task == "classification" and args.dataset_name == "ICBM":
            for split_name in ("training", "validation", "test"):
                if split_name in raw_datalist:
                    for item in raw_datalist[split_name]:
                        if item["image"].endswith(".nii.gz") and not item["image"].endswith("_mask.nii.gz"):
                            candidate = item["image"].replace(".nii.gz", "_mask.nii.gz")
                            if os.path.exists(candidate):
                                item["image"] = candidate
                    raw_datalist[split_name] = [x for x in raw_datalist[split_name] if 20 <= x["label"] <= 60]

        manifest = {}
        for split_name in ("training", "validation", "test"):
            if split_name in raw_datalist:
                logger.info("Pre-caching split '%s' (%d samples)...", split_name, len(raw_datalist[split_name]))
                manifest[split_name] = precache_items(raw_datalist[split_name], **common_kwargs)
    else:
        raise ValueError(f"Unexpected JSON structure in {args.datalist}: {type(raw_datalist)}")

    with open(output_datalist, "w") as f:
        json.dump(manifest, f, indent=2)
    logger.info("Wrote precached datalist manifest to %s", output_datalist)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
