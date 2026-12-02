import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from monai.transforms import Lambdad, LoadImaged, ScaleIntensityRangePercentilesd  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from dinov2.configs import dinov2_default_config_3d  # noqa: E402
from dinov2.data.augmentations import CropForegroundSwapSliceDims, DataAugmentationDINO3d  # noqa: E402
from dinov2.data.fast_preprocess import LoadScaleCropForeground3d  # noqa: E402
from dinov2.data.gpu_augmentations import CPUCropOnlyDINO3d  # noqa: E402
from dinov2.data.pretrain import make_pretrain_data_loader, make_pretrain_dataset  # noqa: E402


def _write_volume(path, shape, seed, spacing=(1.0, 1.0, 2.0)):
    rng = np.random.default_rng(seed)
    vol = (300 * np.abs(rng.standard_normal(shape))).astype(np.int16)
    vol[:4] = 0  # constant border, so the foreground crop removes something
    vol[:, :, -3:] = 0
    nib.save(nib.Nifti1Image(vol, np.diag(list(spacing) + [1.0])), str(path))
    return {"image": str(path), "shape": list(shape), "spacing": list(spacing)}


@pytest.fixture
def workspace(tmp_path):
    items = [_write_volume(tmp_path / f"vol{i}.nii.gz", (40, 44, 32), seed=i) for i in range(5)]
    # the smallest axis is below train.data_min_axis_size, so this one is never part of the dataset
    too_small = _write_volume(tmp_path / "too_small.nii.gz", (40, 44, 20), seed=9)
    datalist = tmp_path / "datalist.json"
    datalist.write_text(json.dumps(items + [too_small]))
    cfg = OmegaConf.merge(
        OmegaConf.create(dinov2_default_config_3d),
        OmegaConf.create(
            {
                "train": {
                    "dataset_path": str(datalist),
                    "cache_dir": str(tmp_path / "cache"),
                    "batch_size_per_gpu": 2,
                    "num_workers": 0,
                },
                "crops": {"global_crops_size": 32, "local_crops_size": 16},
            }
        ),
    )
    return cfg, items, tmp_path


def test_pipeline_is_the_one_train3d_used_to_build(workspace):
    cfg, items, _ = workspace
    dataset = make_pretrain_dataset(cfg)

    assert len(dataset) == len(items)
    assert dataset.cache_n_trans == 1
    preprocess, augment = dataset.transform.transforms
    assert isinstance(preprocess, LoadScaleCropForeground3d)
    assert (preprocess.lower, preprocess.upper, preprocess.b_min, preprocess.b_max) == (0.05, 99.95, -1, 1)
    assert isinstance(augment, DataAugmentationDINO3d)
    assert (augment.global_crops_size, augment.local_crops_size, augment.local_crops_number) == (32, 16, 8)

    # the five transforms train3d used to build are kept as the reference and the fallback of the single one
    load, select_time, nan_fix, scale, crop = preprocess.fallback
    assert isinstance(load, LoadImaged) and isinstance(select_time, Lambdad) and isinstance(nan_fix, Lambdad)
    assert isinstance(scale, ScaleIntensityRangePercentilesd)
    assert (scale.scaler.lower, scale.scaler.upper) == (0.05, 99.95)
    assert (scale.scaler.b_min, scale.scaler.b_max, scale.scaler.clip) == (-1, 1, True)
    assert isinstance(crop, CropForegroundSwapSliceDims)

    # without the augmentation the dataset returns what is cached
    cached_only = make_pretrain_dataset(cfg, augment=False)
    assert len(cached_only.transform.transforms) == 1
    volume = cached_only[0]
    assert volume.dtype == torch.float32 and volume.shape[0] == 1
    assert tuple(volume.shape[1:]) != tuple(items[0]["shape"])  # the constant border was cropped
    assert len(os.listdir(cfg.train.cache_dir)) == 1


def test_pretrain_loader_yields_the_batch_layout_the_trainer_expects(workspace):
    cfg, _, _ = workspace
    batch = next(iter(make_pretrain_data_loader(cfg, inputs_dtype=torch.half, seed=0)))

    b = cfg.train.batch_size_per_gpu
    assert batch["collated_global_crops"].shape == (2 * b, 1, 32, 32, 32)
    assert batch["collated_local_crops"].shape == (8 * b, 1, 16, 16, 16)
    assert batch["collated_global_crops"].dtype == batch["collated_local_crops"].dtype == torch.half
    assert batch["collated_masks"].shape == (2 * b, 8) and batch["collated_masks"].dtype == torch.bool
    assert batch["n_masked_patches"].item() == batch["mask_indices_list"].numel() == batch["masks_weight"].numel()
    assert isinstance(batch["upperbound"], int)


def test_with_gpu_augmentations_the_workers_only_crop_and_the_batch_holds_no_masks(workspace):
    cfg, _, _ = workspace
    cfg.train.gpu_augmentations = True

    # the cached preprocessing is the same; only what follows it changes
    dataset = make_pretrain_dataset(cfg)
    preprocess, augment = dataset.transform.transforms
    assert dataset.cache_n_trans == 1 and isinstance(preprocess, LoadScaleCropForeground3d)
    assert isinstance(augment, CPUCropOnlyDINO3d)

    # the model augments the crops and draws the masks on the GPU, so the loader delivers the crops alone
    batch = next(iter(make_pretrain_data_loader(cfg, inputs_dtype=torch.half, seed=0)))
    b = cfg.train.batch_size_per_gpu
    assert set(batch) == {"collated_global_crops", "collated_local_crops"}
    assert batch["collated_global_crops"].shape == (2 * b, 1, 32, 32, 32)
    assert batch["collated_local_crops"].shape == (8 * b, 1, 16, 16, 16)
    assert batch["collated_global_crops"].dtype == batch["collated_local_crops"].dtype == torch.half
