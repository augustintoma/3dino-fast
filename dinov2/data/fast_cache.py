# Fast sharded NumPy cache dataset loaders that bypass MONAI PersistentDataset /
# CacheNTransDataset ZIP+pickle+MetaTensor serialization overhead.

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

logger = logging.getLogger("dinov2")


_PRECACHED_DICT_TRANSFORM_NAMES = frozenset(
    {
        "LoadImaged",
        "EnsureChannelFirstd",
        "EnsureTyped",
        "ConcatItemsd",
        "DeleteItemsd",
        "ConvertToMultiChannelBasedOnBratsClassesd",
        "Orientationd",
        "Spacingd",
        "ScaleIntensityRanged",
        "ScaleIntensityRangePercentilesd",
        "CropForegroundd",
        "SpatialPadd",
        "Resized",
        "Identityd",
        "FgBgToIndicesd",
    }
)


def _extract_post_transforms(transform: Optional[Callable], skip_n: Optional[int] = None) -> Optional[Callable]:
    """Return only the post-cache suffix of a MONAI/torchvision Compose pipeline.

    Args:
        transform: Original transform (usually a MONAI ``Compose``).
        skip_n: If provided, skip the first ``skip_n`` transforms (matching
            ``CacheNTransDataset(..., cache_n_trans=skip_n)``). Otherwise skip
            the leading deterministic preprocessing prefix already executed by
            ``tools/precache_3d.py`` while preserving trailing transforms such as
            ``CenterSpatialCropd`` or label-mapping ``Lambdad`` as well as all
            ``Randomizable`` transforms.
    """
    if transform is None:
        return None

    sub_transforms = getattr(transform, "transforms", None)
    if sub_transforms is None:
        return transform

    if skip_n is not None:
        if skip_n > len(sub_transforms):
            # CacheNTransDataset refuses such a pipeline too; skipping all of it would drop the augmentation silently
            raise ValueError(f"cannot skip {skip_n} cached transforms: the pipeline has {len(sub_transforms)}")
        remaining = list(sub_transforms[skip_n:])
    else:
        # Find the last transform in the leading prefix that belongs to the
        # offline-precached image/label preprocessing stage (before any random
        # transform or CenterSpatialCropd).
        last_cached_idx = -1
        for idx, t in enumerate(sub_transforms):
            cls_name = type(t).__name__
            if hasattr(t, "randomize") or cls_name == "CenterSpatialCropd":
                break
            if cls_name in _PRECACHED_DICT_TRANSFORM_NAMES:
                last_cached_idx = idx
        remaining = list(sub_transforms[last_cached_idx + 1 :])

    if not remaining:
        return None
    if len(remaining) == 1:
        return remaining[0]

    # Reuse the same Compose class as the input transform if possible.
    return type(transform)(remaining)


def is_precached_datalist(datalist: Sequence[Dict[str, Any]]) -> bool:
    """Return True if a datalist was produced by ``tools/precache_3d.py``."""
    return bool(datalist) and isinstance(datalist[0], dict) and "cached_image" in datalist[0]


def _load_npy_as_tensor(path: str, dtype: Optional[torch.dtype] = None, use_mmap: bool = False) -> torch.Tensor:
    """Load a contiguous ``.npy`` volume into a PyTorch tensor."""
    if use_mmap:
        arr = np.load(path, mmap_mode="r")
        # Copy into a writable contiguous buffer only when casting or needed by downstream transforms.
        tensor = torch.from_numpy(np.array(arr, copy=True))
    else:
        arr = np.load(path)
        if not arr.flags.writeable or not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr)
        tensor = torch.from_numpy(arr)

    if dtype is not None and tensor.dtype != dtype:
        tensor = tensor.to(dtype=dtype)
    return tensor


class FastNpyPretrainDataset(Dataset):
    """Zero-pickle dataset loader for pre-cached sharded FP16/FP32 ``.npy`` volumes.

    Expects datalist entries emitted by ``tools/precache_3d.py --task pretrain --mode fast-npy``,
    each containing ``{"cached_image": "/path/to/ab/cd/<hash>.npy", ...}``.

    ``transform`` is the pipeline of training. Its first ``skip_n_transforms`` transforms are the cached ones
    (``cache_n_trans`` of ``CacheNTransDataset``): the ``.npy`` files hold their result, so they are not run.

    ``local_first`` (``dinov2.data.local_window.LocalFirst``) reads a file from its copy on the local disk when
    there is one.
    """

    def __init__(
        self,
        data: List[Dict[str, Any]],
        transform: Optional[Callable] = None,
        skip_n_transforms: int = 0,
        output_dtype: Optional[torch.dtype] = torch.float32,
        use_mmap: bool = False,
        local_first: Optional[Callable] = None,
    ) -> None:
        self.data = data
        self.transform = _extract_post_transforms(transform, skip_n=skip_n_transforms)
        self.output_dtype = output_dtype
        self.use_mmap = use_mmap
        self.local_first = local_first

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int) -> Any:
        item = self.data[index]

        def load(path: str) -> torch.Tensor:
            return _load_npy_as_tensor(path, dtype=self.output_dtype, use_mmap=self.use_mmap)

        if self.local_first is None:
            img = load(item["cached_image"])
        else:
            img = self.local_first(item["cached_image"], load)
        if self.transform is not None:
            return self.transform(img)
        return img


class FastNpyDictDataset(Dataset):
    """Zero-pickle dict dataset loader for pre-cached segmentation/classification volumes.

    Expects datalist entries emitted by ``tools/precache_3d.py --mode fast-npy``,
    containing ``cached_image`` and optionally ``cached_label`` (or scalar ``label``).
    """

    def __init__(
        self,
        data: List[Dict[str, Any]],
        transform: Optional[Callable] = None,
        image_dtype: Optional[torch.dtype] = torch.float32,
        label_dtype: Optional[torch.dtype] = torch.float32,
        use_mmap: bool = False,
    ) -> None:
        self.data = data
        self.transform = _extract_post_transforms(transform, skip_n=None)
        self.image_dtype = image_dtype
        self.label_dtype = label_dtype
        self.use_mmap = use_mmap

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        entry = self.data[index]
        sample: Dict[str, Any] = {
            "image": _load_npy_as_tensor(entry["cached_image"], dtype=self.image_dtype, use_mmap=self.use_mmap),
        }

        if "cached_label" in entry and entry["cached_label"] is not None:
            sample["label"] = _load_npy_as_tensor(
                entry["cached_label"], dtype=self.label_dtype, use_mmap=self.use_mmap
            )
        elif "label" in entry:
            sample["label"] = entry["label"]

        if "cached_fg_indices" in entry and entry["cached_fg_indices"] is not None:
            fg_arr = np.load(entry["cached_fg_indices"])
            sample["fg_indices"] = fg_arr
            sample["label_fg_indices"] = fg_arr
        if "cached_bg_indices" in entry and entry["cached_bg_indices"] is not None:
            bg_arr = np.load(entry["cached_bg_indices"])
            sample["bg_indices"] = bg_arr
            sample["label_bg_indices"] = bg_arr

        if self.transform is not None:
            sample = self.transform(sample)
        return sample
