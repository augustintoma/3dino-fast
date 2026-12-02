# Author: Tony Xu
#
# This code is adapted from the original DINOv2 repository: https://github.com/facebookresearch/dinov2
# This code is licensed under the CC BY-NC-ND 4.0 license
# found in the LICENSE file in the root directory of this source tree.

"""
Construction of the 3D pretraining data pipeline: cached preprocessing, augmentation, dataset and loader.

This module only depends on the data package, so it can be imported on machines without a GPU
(for example by a tool that prepares the cache, or by tests) as well as by the training script.
"""

from functools import partial
import logging
import random

from monai.transforms import Compose, LoadImaged, ScaleIntensityRangePercentilesd, Lambdad
import torch

import dinov2.distributed as distributed
from dinov2.configs import pretraining_dataset_path

from .augmentations import CropForegroundSwapSliceDims, DataAugmentationDINO3d
from .collate import collate_crops_only, collate_data_and_cast
from .crop_sets import OneBatchAtATime, RepeatedAugmentation, collate_crop_sets
from .gpu_augmentations import CPUCropOnlyDINO3d
from .loaders import SamplerType, make_data_loader, make_dataset_3d
from .local_window import LocalFirst, LocalWindowSampler, WindowIndex, WindowLayout, cache_sources, start_copier
from .masking import MaskingGenerator3d


logger = logging.getLogger("dinov2")


def random_select_time(x):
    # if time axis exists, select random time slice
    if x.shape[0] > 1:
        t = random.randint(0, x.shape[0] - 1)
        x = x[t:t + 1]
    return x


def make_legacy_cached_preprocessing():
    """
    The cached preprocessing written as five separate transforms. It defines the result;
    make_cached_preprocessing() computes the same tensor faster and falls back to this list
    for inputs it does not handle.
    """
    return [
        LoadImaged(keys=["image"], ensure_channel_first=True),
        Lambdad(keys=["image"], func=random_select_time),
        Lambdad(
            keys=["image"], func=lambda x: torch.nan_to_num(x, torch.nanmean(x).item())
        ),  # replace NaNs with mean
        ScaleIntensityRangePercentilesd(keys=["image"], lower=0.05, upper=99.95, b_min=-1, b_max=1, clip=True),
        CropForegroundSwapSliceDims(select_fn=lambda x: x > -1),
    ]


def make_cached_preprocessing():
    """
    Transforms applied once per volume. Their result is what MONAI writes to the cache directory,
    so everything in this list must not depend on the crop configuration.
    """
    from .fast_preprocess import LoadScaleCropForeground3d

    # the parameters must match the ones in make_legacy_cached_preprocessing()
    return [
        LoadScaleCropForeground3d(
            lower=0.05, upper=99.95, b_min=-1, b_max=1, fallback=make_legacy_cached_preprocessing()
        ),
    ]


def uses_gpu_augmentations(cfg):
    """Whether the intensity filters, flips, rotations and iBOT masks are computed on the GPU, by the model."""
    return bool(cfg.train.get("gpu_augmentations", False))


def make_pretrain_augmentation(cfg):
    """
    Random multi-crop augmentation applied to the cached volume every time it is sampled.

    With cfg.train.gpu_augmentations the data loader workers only crop and resize; everything else is applied
    to the whole batch on the GPU (GPUDataAugmentationDINO3d in the model).
    """
    augmentation = CPUCropOnlyDINO3d if uses_gpu_augmentations(cfg) else DataAugmentationDINO3d
    return augmentation(
        cfg.crops.global_crops_in_slice_scale,
        cfg.crops.global_crops_cross_slice_scale,
        cfg.crops.local_crops_in_slice_scale,
        cfg.crops.local_crops_cross_slice_scale,
        cfg.crops.local_crops_number,
        global_crops_size=cfg.crops.global_crops_size,
        local_crops_size=cfg.crops.local_crops_size,
    )


def crop_sets_per_volume(cfg):
    """Number of training samples made from every volume a data loader worker loads (dinov2/data/crop_sets.py)."""
    count = int(cfg.train.get("crop_sets_per_volume", 1))
    if count < 1:
        raise ValueError(f"train.crop_sets_per_volume must be 1 or more, got {count}")
    return count


def local_window_layout(cfg):
    """
    The window of the cache on the local disk that cfg.train.local_window describes (dinov2/data/local_window.py).

    Returns:
        Its layout, or None if no directory is set: training then reads every sample from the cache itself.
    """
    window = cfg.train.get("local_window")
    if not window or not window.get("dir"):
        return None
    return WindowLayout(window.dir, window.get("chunks", 16384))


def make_pretrain_dataset(cfg, augment=True):
    """
    Creates the pretraining dataset described by the config.

    Args:
        cfg: Training config (uses cfg.train.dataset_path, cfg.train.cache_dir, cfg.train.data_min_axis_size,
            cfg.train.local_window and, if augment is True, cfg.crops and cfg.train.crop_sets_per_volume).
        augment: If False, the dataset stops after the cached preprocessing and returns the cached volume.
    Returns:
        The created dataset. With cfg.train.crop_sets_per_volume above 1, an item of the augmented dataset is
        the list of that many samples of the volume.
    """
    dataset_path = pretraining_dataset_path(cfg)
    # Compose the loading and intensity scaling here to cache transforms in monai persistent dataset
    cached = make_cached_preprocessing()
    transforms = cached
    if augment:
        count = crop_sets_per_volume(cfg)
        augmentation = make_pretrain_augmentation(cfg)
        transforms = cached + [augmentation if count == 1 else RepeatedAugmentation(augmentation, count)]
    layout = local_window_layout(cfg)
    return make_dataset_3d(
        dataset_path=dataset_path,
        cache_path=cfg.train.cache_dir,
        data_min_axis_size=cfg.train.data_min_axis_size,
        transform=Compose(transforms),
        cache_n_trans=len(cached),
        local_first=None if layout is None else LocalFirst(layout),
    )


def make_local_window_sampler(cfg, dataset, seed=0):
    """
    Creates the sampler that draws from the window of the cache on the local disk, and starts the copier that
    fills the window (the first training process of a machine does; the copier ends with it).

    Args:
        cfg: Training config with cfg.train.local_window.dir set.
        dataset: The pretraining dataset.
        seed: Seed of the sampler.
    Returns:
        The created sampler.
    """
    layout = local_window_layout(cfg)
    index = WindowIndex(cache_sources(dataset), layout.n_chunks)
    copier = start_copier(cfg) if distributed.get_local_rank() == 0 else None
    logger.info(f"sampler: local window in {layout.root}")
    return LocalWindowSampler(
        layout=layout, index=index, seed=seed, samples_per_draw=crop_sets_per_volume(cfg), copier=copier
    )


def make_pretrain_collate(cfg, inputs_dtype):
    """
    Creates the collate function of the pretraining loader.

    The batches hold the collated crops and the iBOT masks. With cfg.train.gpu_augmentations they hold the
    crops only, and the model draws the masks on the GPU.

    Args:
        cfg: Training config.
        inputs_dtype: dtype the collated crops are cast to.
    Returns:
        The collate function.
    """
    if uses_gpu_augmentations(cfg):
        logger.info("Using GPU-accelerated 3D augmentations and GPU iBOT masking (CPUCropOnlyDINO3d on CPU workers).")
        return partial(collate_crops_only, dtype=inputs_dtype)
    img_size = cfg.crops.global_crops_size
    patch_size = cfg.student.patch_size
    n_tokens = (img_size // patch_size) ** 3
    mask_generator = MaskingGenerator3d(
        input_size=(img_size // patch_size, img_size // patch_size, img_size // patch_size)
    )
    return partial(
        collate_data_and_cast,
        mask_ratio_tuple=cfg.ibot.mask_ratio_min_max,
        mask_probability=cfg.ibot.mask_sample_probability,
        n_tokens=n_tokens,
        mask_generator=mask_generator,
        dtype=inputs_dtype,
    )


def make_pretrain_data_loader(cfg, inputs_dtype, seed=0):
    """
    Creates the infinite pretraining data loader: dataset, collate function and sharded sampler.

    With cfg.train.local_window.dir the sampler draws from the volumes whose cache files are on the local disk
    at that moment, instead of from the whole dataset.

    With cfg.train.crop_sets_per_volume above 1 the workers make that many batches from every batch of volumes
    they load. The loader still yields one batch at a time.

    Args:
        cfg: Training config.
        inputs_dtype: dtype the collated crops are cast to.
        seed: Seed of the sampler.
    Returns:
        The created data loader.
    """
    collate_fn = make_pretrain_collate(cfg, inputs_dtype)
    count = crop_sets_per_volume(cfg)
    if count > 1:
        logger.info(f"making {count} crop sets from every loaded volume")
        collate_fn = partial(collate_crop_sets, collate=collate_fn, count=count)

    # setup data loader
    dataset = make_pretrain_dataset(cfg)
    sampler_type = SamplerType.SHARDED_INFINITE
    sampler = None
    if local_window_layout(cfg) is not None:
        sampler = make_local_window_sampler(cfg, dataset, seed=seed)
    data_loader = make_data_loader(
        dataset=dataset,
        batch_size=cfg.train.batch_size_per_gpu,
        num_workers=cfg.train.num_workers,
        shuffle=True,
        seed=seed,
        sampler_type=sampler_type,
        sampler=sampler,
        sampler_advance=0,
        drop_last=True,
        persistent_workers=(cfg.train.num_workers > 0),
        prefetch_factor=1 if cfg.train.num_workers > 0 else None,
        collate_fn=collate_fn,
    )
    return data_loader if count == 1 else OneBatchAtATime(data_loader, seed=seed)
