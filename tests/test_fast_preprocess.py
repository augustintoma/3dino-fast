import gzip
import json
import os
import random
import signal
import struct
import sys
import zlib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from monai.data import MetaTensor  # noqa: E402
from monai.transforms.utils import reset_ops_id  # noqa: E402
from monai.transforms import Compose  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from dinov2.configs import dinov2_default_config_3d  # noqa: E402
import dinov2.data.fast_preprocess as fast_preprocess  # noqa: E402
from dinov2.data.fast_preprocess import LoadScaleCropForeground3d  # noqa: E402
from dinov2.data.loaders import make_dataset_3d  # noqa: E402
from dinov2.data.pretrain import (  # noqa: E402
    make_cached_preprocessing,
    make_legacy_cached_preprocessing,
    make_pretrain_dataset,
)

SHAPE = (40, 44, 32)
LARGE = (104, 100, 104)  # just above the million voxels where monai switches from torch.quantile to np.percentile


def _values(seed, shape=SHAPE, padded=True):
    """Positive noise; with `padded`, constant slabs on three faces so that the foreground crop removes something."""
    values = 400 * np.abs(np.random.default_rng(seed).standard_normal(shape))
    if padded:
        values[:5] = 0
        values[:, -4:] = 0
        values[:, :, :3] = 0
    return values


def _save(path, array, spacing=(1.0, 1.0, 2.0), slope_inter=None, image_class=nib.Nifti1Image, big_endian=False):
    header = image_class.header_class(endianness=">") if big_endian else None
    affine = np.eye(4)
    for axis, size in enumerate(spacing or ()):
        affine[axis, axis] = size
    image = image_class(array, affine, header)
    image.header.set_data_dtype(array.dtype)
    if slope_inter is not None:
        image.header.set_slope_inter(*slope_inter)
    nib.save(image, str(path))
    return {"image": str(path), "shape": list(array.shape[:3]), "spacing": list(spacing) if spacing else spacing}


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
    """What a preprocessing function does with an item: its result or its error, plus the next random number."""
    random.seed(seed)
    try:
        result = function(dict(item))
    except Exception as error:
        return "error", type(error), str(error), random.random()
    return "ok", result, None, random.random()


def _assert_same_tensor(result, expected):
    """Same voxels, same metadata, same record of applied operations (which transform object ran is not compared)."""
    assert type(result) is type(expected) is MetaTensor
    assert result.dtype == expected.dtype == torch.float32
    assert result.shape == expected.shape
    assert torch.equal(result.as_tensor(), expected.as_tensor())
    assert fast_preprocess._same(result.meta, expected.meta)
    assert result.meta["affine"].dtype == torch.float64 and len(expected.applied_operations) == 3
    for tensor in (result, expected):
        reset_ops_id(tensor)
    assert fast_preprocess._same(result.applied_operations, expected.applied_operations)
    assert result.pending_operations == expected.pending_operations == []


def _assert_same(item, single_pass, seed=7):
    """The new transform must return what the original five return, and leave `random` in the same state."""
    kind, expected, _, expected_random = _outcome(_legacy, item, seed)
    new_kind, result, _, result_random = _outcome(_new, item, seed)
    assert (kind, new_kind) == ("ok", "ok")
    _assert_same_tensor(result, expected)
    assert result_random == expected_random
    assert _new.single_pass == single_pass
    return result


INTEGER_AND_FLOAT_VOLUMES = {
    "int16": lambda p: _save(p, _values(0).astype(np.int16)),
    "uint8": lambda p: _save(p, (_values(1) / 8).clip(0, 255).astype(np.uint8)),
    "int32 beyond float32 integer precision": lambda p: _save(p, (_values(2) * 2**20).astype(np.int32)),
    "uint16 with intercept -1024": lambda p: _save(p, (_values(3) + 24).astype(np.uint16), slope_inter=(1.0, -1024.0)),
    "int16 with slope 0.5 and intercept 3": lambda p: _save(p, _values(4).astype(np.int16), slope_inter=(0.5, 3.0)),
    "float32": lambda p: _save(p, _values(5).astype(np.float32)),
    "float32 with slope and intercept": lambda p: _save(p, _values(6).astype(np.float32), slope_inter=(1.5, -7.0)),
    "float64": lambda p: _save(p, _values(7).astype(np.float64)),
    "big endian int16": lambda p: _save(p, _values(8).astype(np.int16), big_endian=True),
    "nothing to crop": lambda p: _save(p, (1 + _values(9, padded=False)).astype(np.float32)),
    # monai computes percentiles with torch.quantile up to 1e6 voxels and with np.percentile above
    "int16 above 1e6 voxels": lambda p: _save(p, _values(15, LARGE).astype(np.int16)),
    "float32 above 1e6 voxels": lambda p: _save(p, _values(16, LARGE).astype(np.float32)),
    "uint8 above 1e6 voxels": lambda p: _save(p, (_values(17, LARGE) / 8).clip(0, 255).astype(np.uint8)),
    "int8 above 1e6 voxels": lambda p: _save(p, (_values(18, LARGE) / 8 - 100).clip(-128, 127).astype(np.int8)),
    "uint16 with intercept -1024 above 1e6 voxels": lambda p: _save(
        p, (_values(19, LARGE) + 24).astype(np.uint16), slope_inter=(1.0, -1024.0)
    ),
    "int16 with slope 0.37 above 1e6 voxels": lambda p: _save(
        p, _values(20, LARGE).astype(np.int16), slope_inter=(0.37, -11.5)
    ),
    "int32 above 1e6 voxels": lambda p: _save(p, (_values(21, LARGE) * 2**20).astype(np.int32)),
    "float64 above 1e6 voxels": lambda p: _save(p, _values(22, LARGE).astype(np.float64)),
    "float32 with slope and intercept above 1e6 voxels": lambda p: _save(
        p, _values(23, LARGE).astype(np.float32), slope_inter=(1.5, -7.0)
    ),
    "big endian int16 above 1e6 voxels": lambda p: _save(p, _values(24, LARGE).astype(np.int16), big_endian=True),
    "big endian float32 above 1e6 voxels": lambda p: _save(p, _values(25, LARGE).astype(np.float32), big_endian=True),
    # ties: most voxels share the value of the lower percentile, and few distinct values around the upper one
    "float32 mostly zero above 1e6 voxels": lambda p: _save(
        p, np.where(_values(26, LARGE) > 500, _values(26, LARGE), 0).astype(np.float32)
    ),
    "int16 with few distinct values above 1e6 voxels": lambda p: _save(p, (_values(27, LARGE) / 300).astype(np.int16)),
    "in-plane dims 0 and 2 above 1e6 voxels": lambda p: _save(
        p, _values(28, LARGE).astype(np.float32), spacing=(0.9, 3.0, 0.9)
    ),
    "in-plane dims 1 and 2 above 1e6 voxels": lambda p: _save(
        p, _values(29, LARGE).astype(np.int16), spacing=(3.0, 0.9, 0.9)
    ),
    "4D with two frames above 1e6 voxels": lambda p: _save(
        p, np.stack([_values(30, LARGE) * (1 + 0.2 * t) for t in range(2)], -1).astype(np.int16)
    ),
    "in-plane dims 0 and 2": lambda p: _save(p, _values(10).astype(np.int16), spacing=(0.9, 3.0, 0.9)),
    "in-plane dims 1 and 2": lambda p: _save(p, _values(11).astype(np.int16), spacing=(3.0, 0.9, 0.9)),
    "4D with one frame": lambda p: _save(p, _values(12, SHAPE + (1,)).astype(np.int16)),
    "4D with six frames": lambda p: _save(
        p, np.stack([_values(13) * (1 + 0.2 * t) for t in range(6)], -1).astype(np.int16)
    ),
    "4D with six frames and intercept": lambda p: _save(
        p, np.stack([_values(14) * (1 + 0.2 * t) for t in range(6)], -1).astype(np.uint16), slope_inter=(1.0, -1024.0)
    ),
}


@pytest.mark.parametrize("name", INTEGER_AND_FLOAT_VOLUMES)
@pytest.mark.parametrize("suffix", [".nii.gz", ".nii"])
def test_single_pass_equals_the_original_transforms(tmp_path, name, suffix):
    item = INTEGER_AND_FLOAT_VOLUMES[name](tmp_path / f"volume{suffix}")
    for seed in (7, 8) if name.startswith("4D") else (7,):  # 4D volumes are compared on more than one frame
        result = _assert_same(item, single_pass=True, seed=seed)

    assert result.is_contiguous()
    assert result.untyped_storage().nbytes() == result.numel() * 4  # the tensor owns the crop and nothing else
    assert result.meta["filename_or_obj"] == item["image"]
    voxels = int(np.prod(item["shape"]))
    assert (voxels > 1_000_000) == ("above 1e6 voxels" in name)
    assert (result.numel() == voxels) == (name == "nothing to crop")


def test_axes_are_taken_from_the_shape_when_spacing_is_none(tmp_path):
    cube_in_plane = _save(tmp_path / "a.nii.gz", _values(0, (36, 36, 28)).astype(np.int16), spacing=None)
    assert _assert_same(cube_in_plane, single_pass=True).shape[1:] == (31, 32, 25)
    in_plane_0_2 = _save(tmp_path / "b.nii.gz", _values(1, (36, 28, 36)).astype(np.int16), spacing=None)
    assert _assert_same(in_plane_0_2, single_pass=True).shape[1:] == (31, 33, 24)


def test_time_frames_are_drawn_like_the_original_transforms(tmp_path):
    frames = np.stack([_values(0) * (1 + 0.2 * t) for t in range(6)], -1).astype(np.int16)
    item = _save(tmp_path / "volume.nii.gz", frames)
    seen = set()
    for seed in range(12):
        seen.add(float(_assert_same(item, single_pass=True, seed=seed).sum()))
    assert len(seen) > 1  # different seeds do select different frames


def test_without_isal_the_result_is_the_same(tmp_path, monkeypatch):
    monkeypatch.setattr(fast_preprocess, "zlib", zlib)
    _assert_same(_save(tmp_path / "volume.nii.gz", _values(0).astype(np.int16)), single_pass=True)


def test_negative_slope_reverses_the_order_of_the_stored_values(tmp_path):
    for i, (shape, dtype) in enumerate([(SHAPE, np.int16), (LARGE, np.int16), (LARGE, np.uint8), (LARGE, np.float32)]):
        values = (_values(i, shape) / (8 if dtype is np.uint8 else 1)).clip(0, 255 if dtype is np.uint8 else None)
        item = _save(tmp_path / f"{i}.nii.gz", values.astype(dtype), slope_inter=(-0.5, 3.0))
        _assert_same(item, single_pass=True)


def test_header_extensions_are_skipped(tmp_path):
    image = nib.Nifti1Image(_values(0).astype(np.int16), np.diag([1.0, 1.0, 2.0, 1.0]))
    image.header.extensions.append(nib.nifti1.Nifti1Extension("comment", b"acquired on a tuesday " * 40))
    for suffix in (".nii.gz", ".nii"):
        nib.save(image, str(tmp_path / f"volume{suffix}"))
        item = {"image": str(tmp_path / f"volume{suffix}"), "shape": list(SHAPE), "spacing": [1.0, 1.0, 2.0]}
        assert fast_preprocess._read_nifti(item["image"])[0].get_data_offset() > 352  # the data starts later
        _assert_same(item, single_pass=True)


def _statistics(values, ranks):
    scan = fast_preprocess._scan(values, ranks)
    return None if scan is None else [float(value) for value in scan.statistics]


@pytest.mark.parametrize("dtype", ["int16", "uint8", "float32"])
@pytest.mark.parametrize("order", ["as drawn", "ascending", "descending", "long runs of equal values"])
def test_order_statistics_are_exact(dtype, order):
    rng = np.random.default_rng(len(dtype) + len(order))
    shape = (int(rng.integers(60, 90)), int(rng.integers(100, 130)), int(rng.integers(100, 130)))
    values = 300 * rng.standard_normal(shape)
    if order == "long runs of equal values":
        values = np.clip(values, -250, 600)
    values = (values.clip(0, 255) if dtype == "uint8" else values).astype(dtype)
    if order in ("ascending", "descending"):  # every line reaches further into one end than all lines before it
        values = np.sort(values.reshape(-1))[:: 1 if order == "ascending" else -1].reshape(shape).copy()
    expected = np.sort(values.reshape(-1))
    n = values.size
    near_the_ends = [0, 1, n // 2000, n // 2000 + 1, n - n // 2000 - 2, n - n // 2000 - 1, n - 2, n - 1]
    for ranks in (near_the_ends, [517, 518], [n - 9, n - 8], [n // 2 - 1, n // 2], [3, n // 3, n - 4]):
        assert _statistics(values, ranks) == [float(expected[rank]) for rank in ranks]


def test_line_extremes_give_the_bounding_box():
    values = np.zeros((30, 40, 50), np.float32)
    values[4:21, 7:33, 11:48] = np.random.default_rng(0).uniform(1, 2, (17, 26, 37))
    scan = fast_preprocess._scan(values, [0, values.size - 1])
    assert scan.box_above(0) == (slice(4, 21), slice(7, 33), slice(11, 48))
    assert scan.box_above(np.float32(2)) is None
    assert scan.box_below(1) == (slice(0, 30), slice(0, 40), slice(0, 50))
    assert fast_preprocess._scan(-values, [0]).box_below(0) == (slice(4, 21), slice(7, 33), slice(11, 48))
    assert fast_preprocess._scan(-values, [0]).box_below(np.float32(-2)) is None


def test_scan_reports_nan_and_infinity():
    values = np.random.default_rng(0).uniform(0, 1, (100, 110, 120)).astype(np.float32)
    n = values.size
    ranks = [600, 601, n - 1000, n - 999]
    assert _statistics(values, ranks) is not None
    for position in (0, 7, n // 2 + 1, n - 1):
        for bad in (np.nan, np.inf, -np.inf):
            spoiled = values.copy()
            spoiled.reshape(-1)[position] = bad
            assert _statistics(spoiled, ranks) is None
            assert _statistics(spoiled, [n // 2, n // 2 + 1]) is None


def test_arithmetic_is_checked_against_monai(tmp_path, monkeypatch):
    assert fast_preprocess._reproduces_monai(0.05, 99.95, -1, 1)
    assert fast_preprocess._reproduces_monai(1, 99, 0.0, 1.0)
    assert fast_preprocess._reproduces_monai(2.5, 97.5, -1, 1)
    (transform,) = make_cached_preprocessing()
    assert transform.exact

    # an installation on which the check fails uses the original transforms for everything
    monkeypatch.setattr(fast_preprocess, "_reproduces_monai", lambda *parameters: False)
    with pytest.warns(UserWarning, match="using the original transforms"):
        _assert_same(_save(tmp_path / "volume.nii.gz", _values(0).astype(np.int16)), single_pass=False)


def test_check_against_monai_notices_different_arithmetic(monkeypatch):
    numpy_percentile, torch_quantile = fast_preprocess._numpy_percentile, fast_preprocess._torch_quantile

    def other_rank_expression(n, q):  # numpy's expression for its other methods: equal, but rounded differently
        previous, following, _ = numpy_percentile(n, q)
        weight = n * (q / 100) + (1 + (q / 100) * -1) - 1 - previous
        if previous == following or not 0 <= weight < 1:
            return numpy_percentile(n, q)

        def interpolate(a, b):
            difference = float(np.float32(b) - np.float32(a))
            return np.float32(float(b) - difference * (1 - weight) if weight >= 0.5 else float(a) + difference * weight)

        return previous, following, interpolate

    def in_float32(n, q):  # interpolating in float32, as numpy 2 does
        previous, following, _ = numpy_percentile(n, q)
        weight = np.float32((n - 1) * (q / 100) - previous)
        return previous, following, lambda a, b: np.float32(a + (b - a) * weight)

    def rank_in_float64(n, q):  # torch.quantile computes the rank and the weight in float32
        virtual = (n - 1) * (q / 100)
        previous = min(int(virtual), n - 1)
        following = min(previous + 1, n - 1)
        weight = virtual - previous
        return previous, following, lambda a, b: torch.tensor(np.float32(a + float(b - a) * weight))

    def divided_in_float32(n, q):  # monai divides the percentile by 100 before converting it to float32
        rank = torch.tensor(float(q)) / 100.0 * (n - 1)
        previous, weight = rank.long(), rank - rank.long()
        interpolate = torch_quantile(n, q)[2]
        del interpolate  # the weight below replaces the one of the real function
        return int(previous), int(rank.ceil().long()), lambda a, b: torch.as_tensor(np.float32(a)).reshape(1).lerp_(
            torch.as_tensor(np.float32(b)).reshape(1), weight
        )[0]

    # percentiles for which dividing in float32 gives another float32 than dividing in float64
    tenths = np.arange(1, 1000) / 10
    differing = [q for q in tenths if float(torch.tensor(float(q)) / 100.0) != float(np.float32(q / 100))]
    assert len(differing) > 10

    fast_preprocess._reproduces_monai.cache_clear()
    try:
        for name, imitation, percentiles in (
            ("_numpy_percentile", other_rank_expression, (0.05, 99.95)),
            ("_numpy_percentile", in_float32, (0.05, 99.95)),
            ("_torch_quantile", rank_in_float64, (0.05, 99.95)),
            ("_torch_quantile", divided_in_float32, (float(differing[0]), float(differing[-1]))),
        ):
            assert fast_preprocess._reproduces_monai(*percentiles, -1, 1)
            fast_preprocess._reproduces_monai.cache_clear()
            monkeypatch.setattr(fast_preprocess, name, imitation)
            assert not fast_preprocess._reproduces_monai(*percentiles, -1, 1), imitation.__name__
            monkeypatch.undo()
            fast_preprocess._reproduces_monai.cache_clear()
    finally:
        monkeypatch.undo()
        fast_preprocess._reproduces_monai.cache_clear()


def test_whole_result_is_checked_against_the_fallback(monkeypatch):
    from monai.transforms import LoadImaged

    random.seed(3)
    state = random.getstate()
    assert LoadScaleCropForeground3d(0.05, 99.95, -1, 1, make_legacy_cached_preprocessing()).exact
    assert random.getstate() == state  # the check draws a time frame, and puts the state back

    # the same parameters and kinds of transforms are not checked again
    monkeypatch.setattr(fast_preprocess, "_same_as_fallback", lambda transform, item: 1 / 0)
    assert LoadScaleCropForeground3d(0.05, 99.95, -1, 1, make_legacy_cached_preprocessing()).exact
    monkeypatch.undo()

    # a fallback that computes something else: other percentiles, or a loader that reorients the volume
    fast_preprocess._fallback_checks.clear()
    try:
        with pytest.warns(UserWarning, match="using the original transforms"):
            assert not LoadScaleCropForeground3d(1, 99, -1, 1, make_legacy_cached_preprocessing()).exact
        reoriented = make_legacy_cached_preprocessing()
        reoriented[0] = LoadImaged(keys=["image"], ensure_channel_first=True, as_closest_canonical=True)
        fast_preprocess._fallback_checks.clear()
        with pytest.warns(UserWarning, match="using the original transforms"):
            assert not LoadScaleCropForeground3d(0.05, 99.95, -1, 1, reoriented).exact
        fast_preprocess._fallback_checks.clear()
        with pytest.warns(UserWarning, match="using the original transforms"):
            assert not LoadScaleCropForeground3d(0.05, 99.95, -1, 1, make_legacy_cached_preprocessing()[:4]).exact
    finally:
        fast_preprocess._fallback_checks.clear()


def test_ranks_and_weights_are_the_ones_numpy_computes():
    # The weight has to match to the last bit. numpy's default method computes the rank as (n - 1) * q; the
    # expression of its other methods, n * q + (1 - q) - 1, is the same number but rounds differently.
    internals = pytest.importorskip("numpy.lib.function_base")
    if not all(hasattr(internals, name) for name in ("_QuantileMethods", "_get_indexes", "_get_gamma")):
        pytest.skip("this numpy version keeps its percentile helpers elsewhere")
    linear = internals._QuantileMethods["linear"]
    rng = np.random.default_rng(0)
    sizes = list(range(2, 3000)) + [1_000_001, 1_010_000, 1_002_001, 78_643_200, 2**31 + 2001]
    sizes += [int(n) for n in rng.integers(1_000_001, 2_000_000_000, 3000)]
    sizes += [2000 * int(k) + d for k in rng.integers(500, 1_000_000, 1000) for d in (0, 1, 2)]  # index near an integer
    empty = np.empty(0, np.float32)
    different_from_the_other_expression = 0
    for q in (0.05, 99.95, 0, 100, 1, 99.5, 50):
        quantile = np.true_divide(np.asarray(q), 100)
        for n in sizes:
            virtual = np.asanyarray(linear["get_virtual_index"](n, quantile))
            previous, following = internals._get_indexes(empty, virtual, n)
            weight = float(internals._get_gamma(virtual, previous, linear))
            previous, following = int(previous) % n, int(following) % n
            ours = fast_preprocess._numpy_percentile(n, q)
            assert ours[:2] == (previous, following)
            if previous != following:
                # interpolating between 0 and 1 returns the weight itself (above one half: 1 - (1 - weight))
                expected = weight if weight < 0.5 else 1 - 1 * (1 - weight)
                assert ours[2](np.float32(0), np.float32(1)) == np.float32(expected)
                other = float(internals._compute_virtual_index(n, quantile, 1, 1))
                different_from_the_other_expression += other != float(virtual)
    assert different_from_the_other_expression > 1000  # the two expressions really are told apart here


def test_rank_expression_decides_voxel_values(tmp_path):
    # A volume on which the two expressions for the rank give upper percentiles that differ in the last bit:
    # the two values the percentile lies between are far apart (0 and 1500), and for this number of voxels the
    # weights differ by 1e-10. With the other expression more than half of the voxels come out differently.
    shape = (101, 100, 100)
    n = int(np.prod(shape))
    rank = int((n - 1) * (99.95 / 100))
    rng = np.random.default_rng(0)
    values = rng.uniform(-0.999, -0.001, n).astype(np.float32)
    order = rng.permutation(n)
    values[order[:506]] = -1  # the lower percentile is -1
    values[order[506]] = 0  # the voxel at the rank of the upper percentile ...
    values[order[507:507 + n - 1 - rank]] = 3000
    values[order[507]] = 1500  # ... and its neighbour
    assert np.sort(values)[rank] == 0 and np.sort(values)[rank + 1] == 1500
    for suffix in (".nii", ".nii.gz"):
        _assert_same(_save(tmp_path / f"volume{suffix}", values.reshape(shape)), single_pass=True)

    other = n * (99.95 / 100) + (1 + (99.95 / 100) * -1) - 1
    assert int(other) == rank and other - rank != (n - 1) * (99.95 / 100) - rank


@pytest.mark.parametrize("q", [0.05, 99.95, 0, 100, 1, 2.5, 33.3, 50, 99])
def test_small_volumes_follow_torch_quantile_as_monai_calls_it(q):
    for n in (2, 3, 17, 1000, 4097, 65_537, 999_983, 1_000_000):
        values = fast_preprocess._sorted_values_with_sensitive_neighbours(n, fast_preprocess._torch_quantile, q)
        previous, following, interpolate = fast_preprocess._torch_quantile(n, q)
        by_monai = fast_preprocess.percentile(torch.from_numpy(values), q)
        assert torch.equal(interpolate(values[previous], values[following]), torch.as_tensor(by_monai))


@pytest.mark.parametrize("q", [0.05, 99.95, 0, 100, 1, 2.5, 33.3, 50, 99])
def test_large_volumes_follow_numpy_percentile(q):
    for n in (2, 3, 17, 1000, 4097, 65_537, 1_000_001, 1_010_000, 1_234_567):
        values = fast_preprocess._sorted_values_with_sensitive_neighbours(n, fast_preprocess._numpy_percentile, q)
        previous, following, interpolate = fast_preprocess._numpy_percentile(n, q)
        assert interpolate(values[previous], values[following]) == np.float32(np.percentile(values, q))


def _with_scale_factors(path, array, slope, inter):
    """Saves a volume and then writes the scale factors into the header as they are, without nibabel's checks."""
    item = _save(str(path).replace(".gz", ""), array)
    content = bytearray(open(item["image"], "rb").read())
    struct.pack_into("<ff", content, 112, slope, inter)  # scl_slope and scl_inter
    if str(path).endswith(".gz"):
        os.remove(item["image"])
        content = gzip.compress(bytes(content))
    with open(path, "wb") as f:
        f.write(content)
    return dict(item, image=str(path))


@pytest.mark.parametrize("slope,inter", [(0.0, 0.0), (float("nan"), 0.0), (float("nan"), float("nan")),
                                         (float("inf"), 5.0), (-float("inf"), 0.0), (0.0, 37.5)])
@pytest.mark.parametrize("dtype", ["int16", "uint8", "float32", "int32"])
@pytest.mark.parametrize("suffix", [".nii", ".nii.gz"])
def test_scale_factors_that_mean_no_scaling(tmp_path, slope, inter, dtype, suffix):
    # Many tools write a slope of 0 for "no scaling"; nibabel treats 0, NaN and infinity that way
    # (and writes 1 itself, so that files saved with nibabel never show it).
    values = (_values(0) / 8).clip(0, 255) if dtype == "uint8" else _values(0)
    item = _with_scale_factors(tmp_path / f"volume{suffix}", values.astype(dtype), slope, inter)
    assert nib.load(item["image"]).header.get_slope_inter() == (None, None)
    _assert_same(item, single_pass=True)


@pytest.mark.parametrize("slope,inter", [(1.0, float("nan")), (2.0, float("inf")), (1.0, -float("inf"))])
def test_scale_factors_nibabel_rejects_fail_like_before(tmp_path, slope, inter):
    item = _with_scale_factors(tmp_path / "volume.nii.gz", _values(0).astype(np.int16), slope, inter)
    outcome = _assert_same_outcome(item)
    assert outcome[:2] == ("error", nib.spatialimages.HeaderDataError)


def test_headers_whose_affines_disagree_get_monais_correction(tmp_path):
    # monai rewrites the affine when it disagrees with the voxel sizes of the header; the metadata must follow
    image = nib.Nifti1Image(_values(0).astype(np.int16), np.diag([0.8, 0.8, 2.5, 1.0]))
    image.header["pixdim"][1:4] = (1.0, 1.0, 1.0)
    image.header.set_qform(np.diag([0.7, 0.7, 2.0, 1.0]), code=1)
    image.header.set_sform(np.diag([0.8, 0.8, 2.5, 1.0]), code=0)
    nib.save(image, str(tmp_path / "volume.nii.gz"))
    item = {"image": str(tmp_path / "volume.nii.gz"), "shape": list(SHAPE), "spacing": [0.8, 0.8, 2.5]}
    result = _assert_same(item, single_pass=True)
    assert not torch.equal(result.affine, torch.eye(4, dtype=torch.float64))

    oblique = np.array([[0.0, -0.8, 0.1, 12.0], [0.8, 0.0, 0.0, -30.0], [0.0, 0.2, 2.5, 7.0], [0.0, 0.0, 0.0, 1.0]])
    nib.save(nib.Nifti1Image(_values(1).astype(np.float32), oblique), str(tmp_path / "oblique.nii"))
    result = _assert_same(dict(item, image=str(tmp_path / "oblique.nii")), single_pass=True)
    assert result.affine[0, 1] != 0 and result.affine[0, 3] != 12.0  # not diagonal, and moved by the crop


def test_metadata_is_what_the_original_transforms_report(tmp_path):
    item = _save(tmp_path / "volume.nii.gz", _values(0).astype(np.int16), spacing=(0.9, 3.0, 0.9))
    result = _assert_same(item, single_pass=True)
    assert torch.allclose(result.pixdim, torch.tensor([0.9, 3.0, 0.9], dtype=torch.float64), atol=1e-6)
    assert [operation["class"] for operation in result.applied_operations] == [
        "Lambda", "Lambda", "CropForegroundSwapSliceDims"
    ]
    cropped = result.applied_operations[-1]
    assert tuple(cropped["orig_size"]) == (40, 32, 44) and "cropped" in cropped["extra_info"]

    # the crops training takes from the cached volume carry the geometry, as with the original transforms
    from monai.transforms import RandSpatialCrop
    crop = RandSpatialCrop((8, 8, 8), random_size=False)
    crop.set_random_state(seed=0)
    from_new = crop(result)
    crop.set_random_state(seed=0)
    from_original = crop(_legacy(dict(item)))
    assert torch.equal(from_new.affine, from_original.affine) and torch.equal(from_new.pixdim, from_original.pixdim)


def _open_files_and_maps():
    return len(os.listdir("/proc/self/fd")), sum(".nii" in line for line in open("/proc/self/maps"))


@pytest.mark.skipif(not os.path.exists("/proc/self/maps"), reason="needs /proc")
def test_files_and_memory_maps_are_closed(tmp_path):
    good = _save(tmp_path / "good.nii", _values(0).astype(np.float32))
    scaled = _save(tmp_path / "scaled.nii", _values(1).astype(np.float32), slope_inter=(1.5, -7.0))
    with_nan = _save(tmp_path / "nan.nii", _with_outliers(0, np.nan))
    compressed = _save(tmp_path / "good.nii.gz", _values(2).astype(np.int16))
    no_pair = dict(good, spacing=[0.7, 1.0, 2.5])
    truncated = dict(good, image=str(tmp_path / "truncated.nii"))
    (tmp_path / "truncated.nii").write_bytes(open(good["image"], "rb").read()[:-10])
    (transform,) = make_cached_preprocessing()
    before = None
    for _ in range(3):
        for item in (good, scaled, with_nan, compressed, no_pair, truncated):
            try:
                transform(dict(item))
            except Exception:
                pass
        import gc
        gc.collect()
        if before is None:
            before = _open_files_and_maps()
    assert _open_files_and_maps() == before and before[1] == 0


def test_a_header_announcing_more_than_the_file_holds_allocates_nothing(tmp_path, monkeypatch):
    item = _save(tmp_path / "small.nii", _values(0).astype(np.float64))
    content = bytearray(open(item["image"], "rb").read())
    struct.pack_into("<8h", content, 40, 3, 32767, 32767, 32767, 1, 1, 1, 1)  # dim: 2.8e14 bytes of voxels
    (tmp_path / "huge.nii.gz").write_bytes(gzip.compress(bytes(content)))
    (tmp_path / "huge.nii").write_bytes(bytes(content))

    class NoDecompress:
        decompressobj = staticmethod(zlib.decompressobj)

        @staticmethod
        def decompress(*args, **kwargs):
            raise AssertionError("the file cannot hold what its header announces: nothing should be inflated")

    monkeypatch.setattr(fast_preprocess, "zlib", NoDecompress)
    assert fast_preprocess._read_nifti(str(tmp_path / "huge.nii.gz")) is None
    assert fast_preprocess._read_nifti(str(tmp_path / "huge.nii")) is None


def test_scaled_float_files_are_not_copied_into_memory(tmp_path, monkeypatch):
    sources = []
    proxy = fast_preprocess.ArrayProxy
    monkeypatch.setattr(
        fast_preprocess, "ArrayProxy", lambda source, spec: sources.append(source) or proxy(source, spec)
    )
    for suffix in (".nii", ".nii.gz"):
        item = _save(tmp_path / f"volume{suffix}", _values(0).astype(np.float32), slope_inter=(1.5, -7.0))
        _assert_same(item, single_pass=True)
    # the uncompressed file is read by nibabel through its own memory map, the inflated one is used in place
    assert isinstance(sources[0], str) and sources[0].endswith(".nii")
    assert not isinstance(sources[1], str) and type(sources[1].getbuffer().obj) is not bytearray


def _gzip_members(*parts):
    return b"".join(gzip.compress(part) for part in parts)


def test_unusual_gzip_files_behave_like_the_original_transforms(tmp_path):
    good = _save(tmp_path / "good.nii", _values(0, LARGE).astype(np.int16))
    content = open(good["image"], "rb").read()
    expected = _legacy(dict(good)).as_tensor()

    def check(name, data, single_pass):
        (tmp_path / name).write_bytes(data)
        outcome = _assert_same_outcome(dict(good, image=str(tmp_path / name)))
        if outcome[0] == "ok":
            assert torch.equal(torch.as_tensor(outcome[1]), expected)
            assert _new.single_pass == single_pass
        return outcome[0]

    whole = gzip.compress(content)
    assert check("plain.nii.gz", whole, single_pass=True) == "ok"
    # several gzip members: only the original transforms read them
    assert check("two_members.nii.gz", _gzip_members(content[:5000], content[5000:]), single_pass=False) == "ok"
    assert check("header_alone.nii.gz", _gzip_members(content[:352], content[352:]), single_pass=False) == "ok"
    # bytes after the image data are ignored by both
    assert check("longer.nii.gz", gzip.compress(content + b"\0" * 1000), single_pass=True) == "ok"
    check("trailing_garbage.nii.gz", whole + b"garbage after the gzip member", single_pass=True)
    check("trailing_zeros.nii.gz", whole + b"\0" * 64, single_pass=True)
    # damaged files: whatever the original transforms do with them
    check("wrong_checksum.nii.gz", whole[:-8] + bytes([whole[-8] ^ 0xFF]) + whole[-7:], single_pass=False)
    check("wrong_length.nii.gz", whole[:-4] + bytes([whole[-4] ^ 0xFF]) + whole[-3:], single_pass=False)
    middle = len(whole) // 2
    check("damaged.nii.gz", whole[:middle] + bytes([whole[middle] ^ 0xFF]) + whole[middle + 1:], single_pass=False)
    assert check("cut_off.nii.gz", whole[: len(whole) - 2000], single_pass=False) == "error"
    assert check("data_cut_off.nii.gz", gzip.compress(content[:-1]), single_pass=False) == "error"
    assert check("data_cut_off.nii", content[:-1], single_pass=False) == "error"
    assert check("empty.nii.gz", b"", single_pass=False) == "error"
    assert check("empty.nii", b"", single_pass=False) == "error"


def _with_outliers(seed, outlier, dtype="f4"):
    """A volume in which the largest values are replaced by `outlier`."""
    values = _values(seed)
    return np.where(values > 900, outlier, values).astype(dtype)


FALLBACK_VOLUMES = {
    "float32 with NaN": lambda p: _save(p / "v.nii.gz", _with_outliers(0, np.nan)),
    "float32 with infinity": lambda p: _save(p / "v.nii.gz", _with_outliers(1, np.inf)),
    "float32 with -infinity": lambda p: _save(p / "v.nii.gz", _with_outliers(4, -np.inf)),
    "float64 beyond the float32 range": lambda p: _save(p / "v.nii.gz", _with_outliers(5, 1e39, "f8")),
    "4D with NaN": lambda p: _save(
        p / "v.nii.gz", np.stack([_with_outliers(2, np.nan) * (1 + 0.2 * t) for t in range(4)], -1)
    ),
    "NIfTI-2": lambda p: _save(p / "v.nii.gz", _values(3).astype(np.int16), image_class=nib.Nifti2Image),
}


@pytest.mark.parametrize("name", FALLBACK_VOLUMES)
def test_inputs_outside_the_single_pass_go_through_the_original_transforms(tmp_path, name):
    item = FALLBACK_VOLUMES[name](tmp_path)
    for seed in (7, 8) if name.startswith("4D") else (7,):
        _assert_same(item, single_pass=False, seed=seed)


def test_other_file_formats_go_through_the_original_transforms(tmp_path):
    np.save(tmp_path / "volume.npy", _values(0).astype(np.float32))
    item = {"image": str(tmp_path / "volume.npy"), "shape": list(SHAPE), "spacing": [1.0, 1.0, 2.0]}
    _assert_same(item, single_pass=False)

    two_files = [_save(tmp_path / f"{i}.nii.gz", _values(i).astype(np.int16))["image"] for i in range(2)]
    _assert_same({"image": two_files, "shape": list(SHAPE), "spacing": [1.0, 1.0, 2.0]}, single_pass=False)


def _assert_same_outcome(item):
    expected, result = _outcome(_legacy, item), _outcome(_new, item)
    assert expected[0] == result[0]
    if expected[0] == "error":
        assert expected[1:] == result[1:]  # same exception type, same message, same use of `random`
    else:
        _assert_same_tensor(result[1], expected[1])
        assert expected[3] == result[3]
    return result


def test_failures_are_the_ones_the_original_transforms_raise(tmp_path):
    good = _save(tmp_path / "good.nii.gz", _values(0).astype(np.int16))

    missing_spacing = {k: v for k, v in good.items() if k != "spacing"}
    assert _assert_same_outcome(missing_spacing)[:3] == ("error", KeyError, "'spacing'")

    no_in_plane_pair = dict(good, spacing=[0.7, 1.0, 2.5])
    assert _assert_same_outcome(no_in_plane_pair)[:3] == (
        "error", RuntimeError, "Could not determine slice dimension permutation"
    )

    assert _assert_same_outcome(dict(good, image=str(tmp_path / "does_not_exist.nii.gz")))[0] == "error"

    (tmp_path / "corrupt.nii.gz").write_bytes(b"this is not a nifti file")
    assert _assert_same_outcome(dict(good, image=str(tmp_path / "corrupt.nii.gz")))[0] == "error"

    truncated = tmp_path / "truncated.nii.gz"
    truncated.write_bytes(open(good["image"], "rb").read()[:2000])
    assert _assert_same_outcome(dict(good, image=str(truncated)))[0] == "error"

    flat_image = _values(1, (40, 44), padded=False).astype(np.int16)
    two_dimensional = _save(tmp_path / "2d.nii.gz", flat_image, spacing=(1.0, 1.0))
    assert _assert_same_outcome(dict(two_dimensional, spacing=[1.0, 1.0, 2.0]))[0] == "error"


def test_gzip_member_that_goes_on_after_the_voxels_is_not_inflated_to_its_end(tmp_path, monkeypatch):
    good = _save(tmp_path / "good.nii", _values(0).astype(np.int16))
    content = open(good["image"], "rb").read()
    # the original transforms stop reading where the voxels end; so must this one, however long the member is
    monkeypatch.setattr(fast_preprocess, "_MAX_TRAILING_BYTES", 1000)
    for name, surplus, single_pass in (("a_little_longer", 1000, True), ("much_longer", 5000, False)):
        (tmp_path / f"{name}.nii.gz").write_bytes(gzip.compress(content + b"\0" * surplus))
        item = dict(good, image=str(tmp_path / f"{name}.nii.gz"))
        assert (fast_preprocess._read_nifti(item["image"]) is not None) == single_pass
        _assert_same(item, single_pass=single_pass)


def test_compressed_files_are_read_and_only_uncompressed_ones_are_mapped(tmp_path, monkeypatch):
    # a mapped file that another process truncates kills this process when its pages are touched; a .nii.gz is
    # as easily rewritten as it is small, so it is read like the original transforms read it
    mapped = []

    class Recorded(fast_preprocess.mmap.mmap):
        def __new__(cls, *args, **kwargs):
            mapped.append(args)
            return super().__new__(cls, *args, **kwargs)

    monkeypatch.setattr(fast_preprocess.mmap, "mmap", Recorded)
    _assert_same(_save(tmp_path / "volume.nii.gz", _values(0).astype(np.int16)), single_pass=True)
    assert mapped == []
    _assert_same(_save(tmp_path / "volume.nii", _values(0).astype(np.int16)), single_pass=True)
    assert mapped  # by this transform, and by nibabel for the original ones


def test_damaged_headers_are_left_to_the_original_transforms(tmp_path, monkeypatch):
    frames = np.stack([_values(seed).astype(np.int16) for seed in range(3)], -1)
    good = _save(tmp_path / "good.nii", frames)
    content = open(good["image"], "rb").read()

    # a negative number of frames
    negative_dim = bytearray(content)
    struct.pack_into("<h", negative_dim, 48, -2)
    (tmp_path / "negative_dim.nii").write_bytes(bytes(negative_dim))
    assert fast_preprocess._read_nifti(str(tmp_path / "negative_dim.nii")) is None
    _assert_same_outcome(dict(good, image=str(tmp_path / "negative_dim.nii")))

    # voxels that start far behind the header: nothing of the gap is read or copied
    monkeypatch.setattr(fast_preprocess, "_MAX_DATA_OFFSET", 1024)
    header = bytearray(content[:352])
    struct.pack_into("<f", header, 108, 4096.0)  # vox_offset
    (tmp_path / "gap.nii").write_bytes(bytes(header) + b"\0" * (4096 - 352) + content[352:])
    assert nib.load(str(tmp_path / "gap.nii")).dataobj.offset == 4096
    assert fast_preprocess._read_nifti(str(tmp_path / "gap.nii")) is None
    for seed in (7, 8):
        _assert_same(dict(good, image=str(tmp_path / "gap.nii")), single_pass=False, seed=seed)


def test_named_pipe_is_not_opened(tmp_path):
    good = _save(tmp_path / "good.nii.gz", _values(0).astype(np.int16))
    os.mkfifo(tmp_path / "pipe.nii.gz")

    interrupted = []

    def give_up(signum, frame):
        interrupted.append(True)
        raise TimeoutError("opening the pipe blocks")

    previous = signal.signal(signal.SIGALRM, give_up)
    signal.setitimer(signal.ITIMER_REAL, 5, 5)  # again and again: an open() that blocks is interrupted every time
    try:
        assert fast_preprocess._read_nifti(str(tmp_path / "pipe.nii.gz")) is None
        assert _assert_same_outcome(dict(good, image=str(tmp_path / "pipe.nii.gz")))[0] == "error"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    assert not interrupted


def test_fallback_leaves_random_numbers_alone_that_this_call_did_not_draw(tmp_path):
    item = _save(tmp_path / "volume.nii.gz", _with_outliers(0, np.nan))  # 3D and with NaN: nothing is drawn
    (transform,) = make_cached_preprocessing()
    single_pass = transform._single_pass

    def while_another_thread_draws(data):
        random.random()
        return single_pass(data)

    transform._single_pass = while_another_thread_draws
    random.seed(3)
    expected = [random.random() for _ in range(2)][1]
    random.seed(3)
    transform(dict(item))
    assert random.random() == expected


def test_constant_volume_is_handled_like_the_original_transforms(tmp_path):
    item = _save(tmp_path / "constant.nii.gz", np.full(SHAPE, 17, dtype=np.int16))
    kind, result, _, _ = _assert_same_outcome(item)
    assert kind == "ok" and result.numel() == 0  # nothing is foreground, so the crop is empty, as before


def test_parameters_match_the_original_transforms():
    (transform,) = make_cached_preprocessing()
    scaler = transform.fallback[3].scaler
    assert (transform.lower, transform.upper) == (scaler.lower, scaler.upper) == (0.05, 99.95)
    assert (transform.b_min, transform.b_max) == (scaler.b_min, scaler.b_max) == (-1, 1)
    assert scaler.clip is True
    assert [type(t) for t in transform.fallback] == [type(t) for t in make_legacy_cached_preprocessing()]


def test_cache_written_by_the_original_transforms_keeps_working_and_new_files_are_smaller(tmp_path):
    item = _save(tmp_path / "volume.nii.gz", _values(0).astype(np.int16))
    datalist, cache_dir = tmp_path / "datalist.json", tmp_path / "cache"
    datalist.write_text(json.dumps([item]))
    cfg = OmegaConf.merge(
        OmegaConf.create(dinov2_default_config_3d),
        OmegaConf.create({"train": {"dataset_path": str(datalist), "cache_dir": str(cache_dir)}}),
    )

    # the cache as the five separate transforms wrote it
    old = make_dataset_3d(
        dataset_path=str(datalist),
        cache_path=str(cache_dir),
        data_min_axis_size=cfg.train.data_min_axis_size,
        transform=Compose(make_legacy_cached_preprocessing()),
        cache_n_trans=5,
    )
    old_output = old[0]
    (cache_file,) = os.listdir(cache_dir)
    old_stat = os.stat(cache_dir / cache_file)

    # the current dataset finds that file under the same name, reads it and leaves it alone
    new = make_pretrain_dataset(cfg, augment=False)
    from_old_cache = new[0]
    assert os.listdir(cache_dir) == [cache_file]
    assert os.stat(cache_dir / cache_file).st_mtime_ns == old_stat.st_mtime_ns
    assert isinstance(from_old_cache, MetaTensor)
    recomputed = _new(item).as_tensor()
    assert torch.equal(from_old_cache.as_tensor(), recomputed)
    assert torch.equal(old_output.as_tensor(), recomputed)

    # a file written now has the same name and values, and holds the crop instead of the whole volume
    os.remove(cache_dir / cache_file)
    from_new_cache = make_pretrain_dataset(cfg, augment=False)[0]
    assert os.listdir(cache_dir) == [cache_file]
    reloaded = torch.load(cache_dir / cache_file)
    assert torch.equal(reloaded.as_tensor(), recomputed) and torch.equal(from_new_cache.as_tensor(), recomputed)
    _assert_same_tensor(reloaded, old_output)  # also the metadata and the applied operations
    volume_bytes, crop_bytes = int(np.prod(SHAPE)) * 4, recomputed.numel() * 4
    assert crop_bytes < volume_bytes
    assert old_stat.st_size >= volume_bytes
    # the file holds the crop and the metadata, not the whole volume
    assert crop_bytes <= os.stat(cache_dir / cache_file).st_size < crop_bytes + 32768 < volume_bytes
