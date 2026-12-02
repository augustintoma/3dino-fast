import argparse
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import nibabel as nib
import numpy as np
import pytest
import torch

from dinov2.data.loaders import (
    make_classification_dataset_3d,
    make_segmentation_dataset_3d,
    preprocessing_cache_dir,
)
from dinov2.data.transforms import make_classification_transform_3d
from dinov2.eval.segmentation_3d.augmentations import make_transforms


def _write_seg_datalist(tmp_path, n_train):
    items = [{"image": f"img{i}.nii.gz", "label": f"lab{i}.nii.gz"} for i in range(n_train)]
    with open(tmp_path / "BTCV_100_datalist.json", "w") as f:
        json.dump({"training": items, "validation": items[:1], "test": items[:1]}, f)
    return items


@pytest.mark.parametrize("n_train,batch_size", [(3, 4), (3, 5), (1, 4), (2, 4), (3, 6)])
def test_small_train_set_replication(tmp_path, n_train, batch_size):
    items = _write_seg_datalist(tmp_path, n_train)
    train_ds, *_ = make_segmentation_dataset_3d("BTCV", 100, str(tmp_path), None, None, None, batch_size)
    assert len(train_ds) == batch_size
    expected = [items[i % n_train]["image"] for i in range(batch_size)]
    assert [d["image"] for d in train_ds.data] == expected


def test_train_set_larger_than_batch_size_unchanged(tmp_path):
    items = _write_seg_datalist(tmp_path, 5)
    train_ds, *_ = make_segmentation_dataset_3d("BTCV", 100, str(tmp_path), None, None, None, 4)
    assert [d["image"] for d in train_ds.data] == [d["image"] for d in items]


def test_vis_pca_random_select_time():
    from dinov2.eval.vis_pca import random_select_time

    torch.manual_seed(0)
    x = torch.arange(5, dtype=torch.float32).reshape(5, 1, 1, 1).expand(5, 2, 2, 2)
    seen = set()
    for _ in range(200):
        out = random_select_time(x)
        assert out.shape == (1, 2, 2, 2)
        seen.add(int(out[0, 0, 0, 0]))
    assert seen == {0, 1, 2, 3, 4}

    single = torch.zeros(1, 2, 2, 2)
    assert random_select_time(single) is single


def test_get_cfg_from_args_cache_dir_precedence(tmp_path):
    from dinov2.utils.config import get_cfg_from_args_3d

    config_file = os.path.join(REPO_ROOT, "dinov2", "configs", "train", "vit3d_highres.yaml")

    def _make_args(cache_dir, opts=()):
        return argparse.Namespace(
            config_file=config_file,
            output_dir=str(tmp_path),
            cache_dir=cache_dir,
            opts=list(opts),
        )

    assert get_cfg_from_args_3d(_make_args(None)).train.cache_dir is None
    assert get_cfg_from_args_3d(_make_args("/data/cache")).train.cache_dir == "/data/cache"
    assert get_cfg_from_args_3d(_make_args(None, ["train.cache_dir=/from/opts"])).train.cache_dir == "/from/opts"
    assert get_cfg_from_args_3d(_make_args("/data/cache", ["train.cache_dir=/from/opts"])).train.cache_dir == "/data/cache"

    config_file = tmp_path / "cache.yaml"
    config_file.write_text("train:\n  cache_dir: /from/yaml\n")
    assert get_cfg_from_args_3d(_make_args(None)).train.cache_dir == "/from/yaml"
    assert get_cfg_from_args_3d(_make_args("None")).train.cache_dir is None


def test_default_dataset_path_is_required_only_for_pretraining(tmp_path):
    from dinov2.data.pretrain import make_pretrain_dataset
    from dinov2.utils.config import get_cfg_from_args_3d, setup_3d

    config_file = os.path.join(REPO_ROOT, "dinov2", "configs", "ssl3d_default_config.yaml")
    args = argparse.Namespace(config_file=config_file, output_dir=str(tmp_path), cache_dir=None, opts=[])
    cfg = get_cfg_from_args_3d(args)
    assert cfg.train.dataset_path == ""
    with pytest.raises(ValueError, match="train.dataset_path"):
        setup_3d(args, require_dataset=True)
    with pytest.raises(ValueError, match="train.dataset_path"):
        make_pretrain_dataset(cfg, augment=False)


@pytest.mark.parametrize("norm_layer", [None, torch.nn.LayerNorm])
def test_patch_embed_flops_includes_depth(norm_layer):
    from dinov2.layers.patch_embed3d import PatchEmbed3d

    layer = PatchEmbed3d((8, 15, 24), (2, 3, 4), in_chans=2, embed_dim=7, norm_layer=norm_layer)
    outputs = 4 * 5 * 6 * 7
    assert layer.flops() == outputs * 2 * 2 * 3 * 4 + (outputs if norm_layer else 0)


def test_preprocessing_cache_dir_formatting():
    assert preprocessing_cache_dir(None, "seg", "BraTS", image_size=96) is None

    d1 = preprocessing_cache_dir("/tmp/cache", "seg", "BraTS", image_size=96, resize_scale=1.0, min_int=-1.0)
    d2 = preprocessing_cache_dir("/tmp/cache", "seg", "BraTS", min_int=-1.0, resize_scale=1.0, image_size=96)
    d3 = preprocessing_cache_dir("/tmp/cache", "seg", "BraTS", image_size=112, resize_scale=1.0, min_int=-1.0)

    assert d1 == d2
    assert d1 != d3
    assert os.path.dirname(d1) == "/tmp/cache"
    assert os.path.basename(d1) == "seg-BraTS-image_size=96-min_int=-1.0-resize_scale=1.0"


def test_segmentation_cache_isolated_across_image_size_and_scale(tmp_path):
    rng = np.random.default_rng(0)
    img_path = tmp_path / "scan.nii.gz"
    lbl_path = tmp_path / "scan_seg.nii.gz"
    nib.save(nib.Nifti1Image(rng.uniform(0, 255, (24, 24, 24)).astype(np.float32), np.eye(4)), img_path)
    nib.save(nib.Nifti1Image(rng.integers(0, 2, (24, 24, 24)).astype(np.uint8), np.eye(4)), lbl_path)

    entry = [{"image": str(img_path), "label": str(lbl_path)}]
    with open(tmp_path / "TDSC-ABUS_100_datalist.json", "w") as f:
        json.dump({"training": entry, "validation": entry, "test": entry}, f)

    cache_root = str(tmp_path / "cache")

    # Run 1: image_size=32, resize_scale=1.0
    tr1, val1 = make_transforms("TDSC-ABUS", image_size=32, resize_scale=1.0, min_int=-1.0)
    c1 = preprocessing_cache_dir(cache_root, "seg", "TDSC-ABUS", image_size=32, resize_scale=1.0, min_int=-1.0)
    _, val_ds1, *_ = make_segmentation_dataset_3d("TDSC-ABUS", 100, str(tmp_path), tr1, val1, c1, batch_size=1)
    assert tuple(val_ds1[0]["image"].shape) == (1, 32, 32, 32)

    # Run 2: change image_size to 48 using the same cache root
    tr2, val2 = make_transforms("TDSC-ABUS", image_size=48, resize_scale=1.0, min_int=-1.0)
    c2 = preprocessing_cache_dir(cache_root, "seg", "TDSC-ABUS", image_size=48, resize_scale=1.0, min_int=-1.0)
    _, val_ds2, *_ = make_segmentation_dataset_3d("TDSC-ABUS", 100, str(tmp_path), tr2, val2, c2, batch_size=1)
    assert tuple(val_ds2[0]["image"].shape) == (1, 48, 48, 48)

    # Run 3: change resize_scale to 0.5 with image_size=16
    tr3, val3 = make_transforms("TDSC-ABUS", image_size=16, resize_scale=0.5, min_int=-1.0)
    c3 = preprocessing_cache_dir(cache_root, "seg", "TDSC-ABUS", image_size=16, resize_scale=0.5, min_int=-1.0)
    _, val_ds3, *_ = make_segmentation_dataset_3d("TDSC-ABUS", 100, str(tmp_path), tr3, val3, c3, batch_size=1)
    assert tuple(val_ds3[0]["image"].shape) == (1, 16, 16, 16)

    # Confirm un-scoped shared directory would indeed serve the stale (1, 32, 32, 32) tensor for Run 2
    _, stale_val_ds, *_ = make_segmentation_dataset_3d("TDSC-ABUS", 100, str(tmp_path), tr2, val2, c1, batch_size=1)
    assert tuple(stale_val_ds[0]["image"].shape) == (1, 32, 32, 32)


def test_classification_cache_isolated_across_image_size(tmp_path):
    rng = np.random.default_rng(1)
    img_path = tmp_path / "ct.nii.gz"
    nib.save(nib.Nifti1Image(rng.integers(-500, 500, (96, 96, 96)).astype(np.int16), np.eye(4)), img_path)

    entry = [{"image": str(img_path), "label": 1}]
    with open(tmp_path / "COVID-CT-MD_cls_datalist.json", "w") as f:
        json.dump({"training": entry, "validation": entry, "test": entry}, f)

    cache_root = str(tmp_path / "cache")

    tr1, val1 = make_classification_transform_3d("COVID-CT-MD", image_size=48, min_int=-1.0)
    c1 = preprocessing_cache_dir(cache_root, "cls", "COVID-CT-MD", image_size=48, min_int=-1.0)
    _, val_ds1, _, _ = make_classification_dataset_3d("COVID-CT-MD", 100, str(tmp_path), tr1, val1, c1, dataset_seed=0)
    assert tuple(val_ds1[0]["image"].shape) == (1, 48, 48, 48)

    tr2, val2 = make_classification_transform_3d("COVID-CT-MD", image_size=64, min_int=-1.0)
    c2 = preprocessing_cache_dir(cache_root, "cls", "COVID-CT-MD", image_size=64, min_int=-1.0)
    _, val_ds2, _, _ = make_classification_dataset_3d("COVID-CT-MD", 100, str(tmp_path), tr2, val2, c2, dataset_seed=0)
    assert tuple(val_ds2[0]["image"].shape) == (1, 64, 64, 64)

    # Confirm an un-scoped shared directory serves the stale (1, 48, 48, 48) volume
    _, stale_val_ds, _, _ = make_classification_dataset_3d(
        "COVID-CT-MD", 100, str(tmp_path), tr2, val2, c1, dataset_seed=0
    )
    assert tuple(stale_val_ds[0]["image"].shape) == (1, 48, 48, 48)
