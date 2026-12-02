"""Unit tests for worker thread capping, per-worker MONAI RNG seeding, prefetching, and transform speedups."""

from __future__ import annotations

import copy
import os
import sys
import types

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import nibabel as nib
import numpy as np
import pytest
import torch
from monai.data import Dataset as MonaiDataset
from monai.transforms import Compose, RandFlipd, RandScaleIntensityd, Randomizable
from torch.utils.data import ConcatDataset, Subset, TensorDataset

from dinov2.data.augmentations import DataAugmentationDINO3d
from dinov2.data.loaders import SamplerType, _worker_init_fn, make_data_loader
from dinov2.data.worker_seeding import seed_transforms, seed_worker_transforms
from dinov2.eval.segmentation_3d.augmentations import make_transforms


def test_worker_init_fn_caps_threads():
    prev = torch.get_num_threads()
    try:
        _worker_init_fn(0)
        for var in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS",
        ):
            assert os.environ[var] == "1"
        assert torch.get_num_threads() == 1
    finally:
        torch.set_num_threads(prev)


def test_make_data_loader_handles_zero_workers_and_prefetch():
    ds = TensorDataset(torch.zeros(8, 2))
    loader0 = make_data_loader(
        dataset=ds,
        batch_size=2,
        num_workers=0,
        sampler_type=None,
        persistent_workers=True,  # must safely coerce to False when num_workers == 0
        prefetch_factor=1,
    )
    assert loader0.persistent_workers is False
    assert loader0.worker_init_fn is None

    loader2 = make_data_loader(
        dataset=ds,
        batch_size=2,
        num_workers=2,
        sampler_type=None,
        persistent_workers=True,
        prefetch_factor=1,
    )
    assert loader2.persistent_workers is True
    assert loader2.worker_init_fn is _worker_init_fn
    assert loader2.prefetch_factor == 1


def _make_small_dino_aug():
    return DataAugmentationDINO3d(
        global_crops_in_slice_scale=(0.48, 1.0),
        global_crops_cross_slice_scale=(0.5, 1.0),
        local_crops_in_slice_scale=(0.16, 0.48),
        local_crops_cross_slice_scale=(0.2, 0.5),
        local_crops_number=2,
        global_crops_size=16,
        local_crops_size=8,
    )


def _collate_worker_and_tensor(samples):
    info = torch.utils.data.get_worker_info()
    worker_id = info.id if info is not None else -1
    first = samples[0]
    if isinstance(first, tuple):
        tensor = first[0]["global_crops"][0]
    else:
        tensor = first["image"]
    return {"worker": worker_id, "tensor": torch.as_tensor(tensor)}


def _first_batch_per_worker(dataset, worker_init_fn=_worker_init_fn, num_workers=3):
    loader = make_data_loader(
        dataset=dataset,
        batch_size=1,
        num_workers=num_workers,
        shuffle=False,
        sampler_type=None,
        drop_last=False,
        collate_fn=_collate_worker_and_tensor,
        worker_init_fn=worker_init_fn,
    )
    seen = {}
    for batch in loader:
        wid = int(batch["worker"])
        if wid not in seen:
            seen[wid] = batch["tensor"]
        if len(seen) == num_workers:
            break
    return [seen[i] for i in range(num_workers)]


def test_seed_transforms_reaches_all_dino_randomizables():
    aug = _make_small_dino_aug()
    n_reseeded = seed_transforms(aug, 1234)
    assert n_reseeded == 31

    # Same seed reproduces exact outputs; different seeds diverge
    vol = torch.linspace(-1.0, 1.0, 24 * 24 * 24).reshape(1, 24, 24, 24)
    aug_a, aug_b, aug_c = (copy.deepcopy(aug) for _ in range(3))
    seed_transforms(aug_a, 7)
    seed_transforms(aug_b, 7)
    seed_transforms(aug_c, 8)
    out_a = aug_a(vol)[0]["global_crops"][0]
    out_b = aug_b(vol)[0]["global_crops"][0]
    out_c = aug_c(vol)[0]["global_crops"][0]
    assert torch.equal(out_a, out_b)
    assert not torch.equal(out_a, out_c)


def test_dataloader_workers_get_independent_augmentations():
    vol = torch.linspace(-1.0, 1.0, 24 * 24 * 24).reshape(1, 24, 24, 24)
    pretrain_ds = MonaiDataset(data=[vol] * 12, transform=_make_small_dino_aug())
    ft_tf = Compose([RandFlipd(keys=["image"], prob=0.5, spatial_axis=0), RandScaleIntensityd(keys=["image"], factors=0.3, prob=1.0)])
    ft_ds = MonaiDataset(data=[{"image": vol}] * 12, transform=ft_tf)

    for ds in (pretrain_ds, ft_ds):
        # Default hook: every worker produces distinct augmentations
        torch.manual_seed(42)
        worker_outs = _first_batch_per_worker(ds, worker_init_fn=_worker_init_fn, num_workers=3)
        for i in range(3):
            for j in range(i + 1, 3):
                assert not torch.equal(worker_outs[i], worker_outs[j])

        # Fixed torch seed reproduces worker outputs
        torch.manual_seed(42)
        worker_outs_again = _first_batch_per_worker(ds, worker_init_fn=_worker_init_fn, num_workers=3)
        for a, b in zip(worker_outs, worker_outs_again):
            assert torch.equal(a, b)

        # Without hook (PyTorch default): all workers replay identical RNG sequences
        shared_outs = _first_batch_per_worker(ds, worker_init_fn=None, num_workers=3)
        assert torch.equal(shared_outs[0], shared_outs[1])
        assert torch.equal(shared_outs[0], shared_outs[2])


def test_seed_worker_transforms_unwraps_datasets_without_scanning_samples(monkeypatch):
    class _TrapSample:
        def set_random_state(self, seed=None, state=None):
            raise AssertionError("samples must not be scanned")

    tf = Compose([RandScaleIntensityd(keys="image", factors=0.1, prob=1.0)])
    base = MonaiDataset(data=[_TrapSample()], transform=tf)
    for idx, wrapped in enumerate((base, Subset(base, [0]), ConcatDataset([base]))):
        info = types.SimpleNamespace(id=0, seed=99 + idx, dataset=wrapped)
        monkeypatch.setattr(torch.utils.data, "get_worker_info", lambda: info)
        before = tf.transforms[0].R.get_state()[1].tobytes()
        seed_worker_transforms(0)
        after = tf.transforms[0].R.get_state()[1].tobytes()
        assert after != before


def test_fg_bg_indices_cached_before_random_crop(tmp_path):
    rng = np.random.default_rng(0)
    img_path = tmp_path / "vol.nii.gz"
    lbl_path = tmp_path / "lbl.nii.gz"
    img = rng.uniform(-100, 200, (32, 32, 32)).astype(np.float32)
    lbl = np.zeros((32, 32, 32), dtype=np.uint8)
    lbl[10:22, 10:22, 10:22] = 1
    nib.save(nib.Nifti1Image(img, np.eye(4)), img_path)
    nib.save(nib.Nifti1Image(lbl, np.eye(4)), lbl_path)

    # Verify FgBgToIndicesd sits in the deterministic cached prefix before RandCropByPosNegLabeld
    seg_tr, _ = make_transforms("BTCV", image_size=16, resize_scale=1.0, min_int=-1.0)
    rand_idx = next(i for i, t in enumerate(seg_tr.transforms) if isinstance(t, Randomizable))
    cached_prefix = Compose(seg_tr.transforms[:rand_idx])
    cached_sample = cached_prefix({"image": str(img_path), "label": str(lbl_path)})
    assert "label_fg_indices" in cached_sample and "label_bg_indices" in cached_sample
    assert len(cached_sample["label_fg_indices"]) > 0

    crops = seg_tr({"image": str(img_path), "label": str(lbl_path)})
    assert len(crops) == 4
    assert tuple(crops[0]["image"].shape) == (1, 16, 16, 16)
