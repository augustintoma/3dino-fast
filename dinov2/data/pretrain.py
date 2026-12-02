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
import random

from monai.transforms import Compose, LoadImaged, ScaleIntensityRangePercentilesd, Lambdad
import torch

from .augmentations import CropForegroundSwapSliceDims, DataAugmentationDINO3d
from .collate import collate_data_and_cast
from .loaders import SamplerType, make_data_loader, make_dataset_3d
from .masking import MaskingGenerator3d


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


def make_pretrain_augmentation(cfg):
    """Random multi-crop augmentation applied to the cached volume every time it is sampled."""
    return DataAugmentationDINO3d(
        cfg.crops.global_crops_in_slice_scale,
        cfg.crops.global_crops_cross_slice_scale,
        cfg.crops.local_crops_in_slice_scale,
        cfg.crops.local_crops_cross_slice_scale,
        cfg.crops.local_crops_number,
        global_crops_size=cfg.crops.global_crops_size,
        local_crops_size=cfg.crops.local_crops_size,
    )


def make_pretrain_dataset(cfg, augment=True):
    """
    Creates the pretraining dataset described by the config.

    Args:
        cfg: Training config (uses cfg.train.dataset_path, cfg.train.cache_dir, cfg.train.data_min_axis_size
            and, if augment is True, cfg.crops).
        augment: If False, the dataset stops after the cached preprocessing and returns the cached volume.
    Returns:
        The created dataset.
    """
    # Compose the loading and intensity scaling here to cache transforms in monai persistent dataset
    cached = make_cached_preprocessing()
    transforms = cached + [make_pretrain_augmentation(cfg)] if augment else cached
    return make_dataset_3d(
        dataset_path=cfg.train.dataset_path,
        cache_path=cfg.train.cache_dir,
        data_min_axis_size=cfg.train.data_min_axis_size,
        transform=Compose(transforms),
        cache_n_trans=len(cached),
    )


def make_pretrain_data_loader(cfg, inputs_dtype, seed=0):
    """
    Creates the infinite pretraining data loader: dataset, masking collate and sharded sampler.

    Args:
        cfg: Training config.
        inputs_dtype: dtype the collated crops are cast to.
        seed: Seed of the sampler.
    Returns:
        The created data loader.
    """
    # setup data preprocessing
    img_size = cfg.crops.global_crops_size
    patch_size = cfg.student.patch_size
    n_tokens = (img_size // patch_size) ** 3
    mask_generator = MaskingGenerator3d(
        input_size=(img_size // patch_size, img_size // patch_size, img_size // patch_size)
    )

    # data collate
    collate_fn = partial(
        collate_data_and_cast,
        mask_ratio_tuple=cfg.ibot.mask_ratio_min_max,
        mask_probability=cfg.ibot.mask_sample_probability,
        n_tokens=n_tokens,
        mask_generator=mask_generator,
        dtype=inputs_dtype,
    )

    # setup data loader
    dataset = make_pretrain_dataset(cfg)
    sampler_type = SamplerType.SHARDED_INFINITE
    return make_data_loader(
        dataset=dataset,
        batch_size=cfg.train.batch_size_per_gpu,
        num_workers=cfg.train.num_workers,
        shuffle=True,
        seed=seed,
        sampler_type=sampler_type,
        sampler_advance=0,
        drop_last=True,
        collate_fn=collate_fn,
    )
