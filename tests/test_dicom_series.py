"""The single-pass preprocessing on DICOM series: the same result as the original transforms, which read them with
monai's ITK reader (or its pydicom reader where itk is not installed)."""

import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from monai.data import MetaTensor  # noqa: E402
import monai.data.image_reader as image_reader  # noqa: E402
from monai.transforms.utils import reset_ops_id  # noqa: E402
import numpy as np  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from dinov2.configs import dinov2_default_config_3d  # noqa: E402
import dinov2.data.fast_preprocess as fast_preprocess  # noqa: E402
from dinov2.data.precache3d import build_cache  # noqa: E402
from dinov2.data.pretrain import (  # noqa: E402
    make_cached_preprocessing,
    make_legacy_cached_preprocessing,
    make_pretrain_dataset,
)

sitk = pytest.importorskip("SimpleITK")  # writes the series of these tests
pytest.importorskip("itk")  # monai's reader for a directory of DICOM files

SHAPE = (24, 40, 36)  # slices, rows, columns
LARGE = (104, 100, 104)  # above the million voxels where monai switches from torch.quantile to np.percentile


def _values(seed, shape=SHAPE):
    """Positive noise with constant slabs on three faces, so that the foreground crop removes something."""
    values = 400 * np.abs(np.random.default_rng(seed).standard_normal(shape))
    values[:3] = 0
    values[:, -4:] = 0
    values[:, :, :3] = 0
    return values


def _write_series(directory, array, spacing=(0.8, 0.8, 2.5), direction=(1, 0, 0, 0, 1, 0, 0, 0, 1), intercept=None,
                  shuffled_names=False, series_uid="1.2.826.0.1.3680043.2.1125.1.1"):
    """Writes array (slices, rows, columns) as one DICOM file per slice and returns the datalist entry."""
    os.makedirs(directory, exist_ok=True)
    image = sitk.GetImageFromArray(array)
    image.SetSpacing(spacing)
    image.SetOrigin((-100.0, -120.0, 30.0))
    image.SetDirection(direction)
    orientation = [image.GetDirection()[i] for i in (0, 3, 6, 1, 4, 7)]
    tags = {
        "0008|0031": "120000",
        "0008|0021": "20240101",
        "0008|0008": "DERIVED\\SECONDARY",
        "0008|0060": "CT",
        "0020|000e": series_uid,
        "0020|0037": "\\".join(map(str, orientation)),
    }
    if intercept is not None:
        tags.update({"0028|1053": "1", "0028|1052": str(intercept)})
    names = list(range(image.GetDepth()))
    if shuffled_names:
        random.Random(0).shuffle(names)
    writer = sitk.ImageFileWriter()
    writer.KeepOriginalImageUIDOn()
    for index in range(image.GetDepth()):
        image_slice = image[:, :, index]
        for tag, value in tags.items():
            image_slice.SetMetaData(tag, value)
        position = image.TransformIndexToPhysicalPoint((0, 0, index))
        image_slice.SetMetaData("0020|0032", "\\".join(map(str, position)))
        image_slice.SetMetaData("0020|0013", str(index + 1))
        writer.SetFileName(os.path.join(directory, f"{series_uid[-3:]}_{names[index]:04d}.dcm"))
        writer.Execute(image_slice)
    return {"image": str(directory), "shape": list(image.GetSize()), "spacing": list(spacing)}


def _legacy(item):
    for transform in make_legacy_cached_preprocessing():
        item = transform(item)
    return item


def _new(item):
    """The new transform applied to an item; _new.single_pass tells whether it computed the result itself."""
    (transform,) = make_cached_preprocessing()
    single_pass = transform._single_pass

    def spy(data):
        result = single_pass(data)
        _new.single_pass = result is not None
        return result

    _new.single_pass = False
    transform._single_pass = spy
    return transform(item)


def _outcome(function, item, seed=7):
    random.seed(seed)
    try:
        result = function(dict(item))
    except Exception as error:
        return "error", type(error), str(error), random.random()
    return "ok", result, None, random.random()


def _assert_same(item, single_pass=True):
    """The new transform must return what the original five return, and leave `random` in the same state."""
    expected, result = _outcome(_legacy, item), _outcome(_new, item)
    assert (expected[0], result[0]) == ("ok", "ok"), (expected[:3], result[:3])
    expected_tensor, tensor = expected[1], result[1]
    assert type(tensor) is type(expected_tensor) is MetaTensor
    assert tensor.dtype == expected_tensor.dtype == torch.float32 and tensor.shape == expected_tensor.shape
    assert torch.equal(tensor.as_tensor(), expected_tensor.as_tensor())
    assert fast_preprocess._same(tensor.meta, expected_tensor.meta)
    for each in (tensor, expected_tensor):
        reset_ops_id(each)
    assert fast_preprocess._same(tensor.applied_operations, expected_tensor.applied_operations)
    assert result[3] == expected[3]
    assert _new.single_pass == single_pass
    return tensor


SERIES = {
    "int16": lambda d: _write_series(d, _values(0).astype(np.int16)),
    # a CT: stored values with a rescale intercept, which the reader returns as 32-bit integers
    "int16 with intercept -1024": lambda d: _write_series(d, (_values(1) - 1024).astype(np.int16), intercept=-1024),
    "uint16": lambda d: _write_series(d, _values(2).astype(np.uint16)),
    # 32-bit integers that fit neither int16 nor uint16
    "uint16 beyond 16 bits with its intercept": lambda d: _write_series(
        d, (_values(3) * 120).clip(0, 65000).astype(np.uint16), intercept=-1024
    ),
    "file names in another order than the slices": lambda d: _write_series(
        d, _values(4).astype(np.int16), shuffled_names=True
    ),
    "sagittal slices": lambda d: _write_series(
        d, _values(5).astype(np.int16), direction=(0, 0, -1, 1, 0, 0, 0, -1, 0)
    ),
    "above 1e6 voxels": lambda d: _write_series(d, (_values(6, LARGE) - 1024).astype(np.int16), intercept=-1024),
    # the datalist names another pair of axes as the in-plane ones
    "in-plane axes last": lambda d: dict(_write_series(d, _values(7).astype(np.int16)), spacing=[2.5, 0.8, 0.8]),
    "axes taken from the shape": lambda d: dict(
        _write_series(d, _values(8, (30, 30, 22)).astype(np.int16)), spacing=None
    ),
}


@pytest.mark.parametrize("name", SERIES)
def test_series_gives_what_the_original_transforms_give(tmp_path, name):
    item = SERIES[name](tmp_path / "series")
    result = _assert_same(item)
    assert result.is_contiguous() and result.shape[0] == 1
    assert sorted(result.meta) == sorted(_legacy(dict(item)).meta)  # the geometry of the reader, nothing else


def test_series_read_by_the_pydicom_reader(tmp_path, monkeypatch):
    pytest.importorskip("pydicom")
    monkeypatch.setattr(image_reader, "has_itk", False)  # as without itk: monai then selects its pydicom reader
    item = _write_series(tmp_path / "series", (_values(0) - 1024).astype(np.int16), intercept=-1024)
    (transform,) = make_cached_preprocessing()
    reader, _ = fast_preprocess._series_reader(transform.fallback[0]._loader, item["image"])
    assert type(reader).__name__ == "PydicomReader"
    _assert_same(item)


def test_what_the_reader_refuses_is_left_to_the_original_transforms(tmp_path):
    good = _write_series(tmp_path / "good", _values(0).astype(np.int16))

    os.makedirs(tmp_path / "empty")
    (tmp_path / "no_dicom").mkdir()
    (tmp_path / "no_dicom" / "notes.txt").write_text("not a DICOM file")
    for name in ("empty", "no_dicom", "does_not_exist"):
        expected = _outcome(_legacy, dict(good, image=str(tmp_path / name)))
        result = _outcome(_new, dict(good, image=str(tmp_path / name)))
        assert expected[0] == result[0] == "error" and expected[1:] == result[1:]

    # without spacing that names the in-plane axes, the original transforms raise their own error
    no_pair = dict(good, spacing=[0.7, 1.0, 2.5])
    expected, result = _outcome(_legacy, no_pair), _outcome(_new, no_pair)
    assert expected[:3] == result[:3] == ("error", RuntimeError, "Could not determine slice dimension permutation")


def test_volume_with_several_series_in_one_directory_is_read_as_the_original_reads_it(tmp_path):
    item = _write_series(tmp_path / "series", _values(0).astype(np.int16))
    other_series = "1.2.826.0.1.3680043.2.1125.1.2"
    _write_series(tmp_path / "series", _values(1, (10, 40, 36)).astype(np.int16), series_uid=other_series)
    with pytest.warns(UserWarning, match="more than one DICOM series"):
        _assert_same(item)


def test_cache_is_built_from_series_and_training_reads_it_without_the_files(tmp_path):
    items = [
        _write_series(tmp_path / f"series{i}", (_values(i) - 1024).astype(np.int16), intercept=-1024) for i in range(3)
    ]
    datalist = tmp_path / "datalist.json"
    datalist.write_text(json.dumps(items))
    cfg = OmegaConf.merge(
        OmegaConf.create(dinov2_default_config_3d),
        OmegaConf.create(
            {"train": {"dataset_path": str(datalist), "cache_dir": str(tmp_path / "cache"), "data_min_axis_size": 0}}
        ),
    )
    expected = [_legacy(dict(item)).as_tensor() for item in items]

    assert build_cache(cfg, num_workers=0) == (3, 0, [])
    for item in items:  # the cache alone must be enough from here on
        for name in os.listdir(item["image"]):
            os.remove(os.path.join(item["image"], name))
    dataset = make_pretrain_dataset(cfg, augment=False)
    for index, volume in enumerate(expected):
        assert torch.equal(dataset[index].as_tensor(), volume)
