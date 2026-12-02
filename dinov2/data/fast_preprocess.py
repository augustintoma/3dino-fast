# This code is licensed under the CC BY-NC-ND 4.0 license
# found in the LICENSE file in the root directory of this source tree.

"""
Fast, exact version of the cached pretraining preprocessing for NIfTI volumes.

The cached preprocessing is: load the image as float32 (channel first), keep one random frame of 4D data,
replace NaNs, rescale the [lower, upper] percentile range to [b_min, b_max] with clipping, move the in-plane
dimensions first and crop to the foreground. Written as five separate transforms, a volume is traversed more
than a dozen times, partitioned twice and copied several times along the way.

What those transforms compute for a voxel depends only on its stored value and on two numbers, the two
percentiles of the volume. LoadScaleCropForeground3d uses that to produce the same tensor, bit for bit, without
building any intermediate volume:

  * the file is inflated in one call and its voxels are used in place;
  * one pass over the stored voxels, a cache-sized slab at a time, takes the smallest and largest value of every
    line of voxels. Lines that reach into the lowest or highest part of the value range hand over those voxels,
    which gives the few order statistics the percentiles are interpolated from without sorting or partitioning
    the volume; the interpolation itself follows numpy.percentile (or torch.quantile for small volumes);
  * the same line extremes give the foreground box, and only the voxels inside it are converted, written
    straight to their final position. For 8 and 16 bit integers the conversion is a table lookup.

Inputs outside what is reproduced exactly are handed to the original transforms unchanged.
"""

from collections.abc import Mapping
import contextlib
import functools
import io
import math
import mmap
import os
from pathlib import Path
import random
import stat
import sys
import tempfile
import threading
import warnings

from monai.data import ImageReader, ITKReader, MetaTensor, NibabelReader, PydicomReader
from monai.transforms import ScaleIntensityRangePercentiles, Transform
from monai.utils import MetaKeys
from monai.transforms.utils_pytorch_numpy_unification import percentile
import nibabel as nib
from nibabel.arrayproxy import ArrayProxy
import numpy as np
import torch

from .augmentations import CropForegroundSwapSliceDims

try:  # optional dependency: ISA-L inflates gzip two to three times as fast as zlib
    from isal import isal_zlib as zlib
except ImportError:
    import zlib


# monai's CropForeground stores box coordinates as int16; larger volumes are left to the original transforms
_MAX_AXIS_SIZE = 2**15 - 1
# monai computes percentiles with np.percentile above this many voxels and with torch.quantile up to it
_NUMPY_PERCENTILE_ABOVE = 1_000_000
# bytes of voxels reduced to line extremes at a time: a slab stays in the second-level CPU cache
_SLAB_BYTES = 1 << 19
# a tail of the value range is cut back to the voxels it needs once it holds this many more than twice that
_TAIL_SLACK = 1 << 14
# a NIfTI-1 header is 348 bytes, followed by 4 bytes that announce header extensions
_HEADER_SIZE = 348
# deflate cannot expand its input by more than this factor
_MAX_INFLATION = 1032
# files whose voxels start later than this (very large header extensions) are left to the original transforms
_MAX_DATA_OFFSET = 1 << 24
# bytes a gzip member may hold after the voxels
_MAX_TRAILING_BYTES = 1 << 20


_before_draw = threading.local()


class LoadScaleCropForeground3d(Transform):
    """
    Loads a 3D or 4D NIfTI-1 volume and returns it intensity-scaled, with the in-plane dimensions first and
    cropped to its foreground: a float32 MetaTensor of shape (1, H, W, D).

    The result equals the output of the transforms in `fallback` applied one after the other, which must be the
    original five cached transforms built with the same parameters: the same voxel values (torch.equal), the same
    metadata (header fields, affine) and the same record of applied operations. Like the original result, the
    returned tensor is contiguous and owns just the crop.

    Whenever an input is outside what this transform reproduces exactly, it hands the item to `fallback`
    unchanged, so such inputs behave as before: paths that do not end in .nii or .nii.gz, files that are not
    single-file NIfTI-1 or cannot be read, data that is not 3D or 4D or not of integer or floating point type,
    axes longer than 32767 voxels, values that are NaN or infinite after loading, and volumes whose two
    percentiles coincide or that have no foreground.

    When the transform is created, its arithmetic is compared with numpy's and monai's on synthetic data, and its
    whole result with that of `fallback` on a few small files (once per process and set of parameters). If
    anything differs, for example with a library version that interpolates percentiles differently, every item
    goes to `fallback`.

    Args:
        lower: Lower percentile, mapped to b_min.
        upper: Upper percentile, mapped to b_max.
        b_min: Value the lower percentile is mapped to. Voxels above it are foreground.
        b_max: Value the upper percentile is mapped to.
        fallback: The original cached transforms: LoadImaged, the selection of a time frame, the replacement of
            NaNs, ScaleIntensityRangePercentilesd and CropForegroundSwapSliceDims.
    """

    def __init__(self, lower, upper, b_min, b_max, fallback):
        self.lower = lower
        self.upper = upper
        self.b_min = b_min
        self.b_max = b_max
        self.fallback = list(fallback)
        self.exact = sys.byteorder == "little" and _reproduces_monai(lower, upper, b_min, b_max)
        self.exact = self.exact and _reproduces_fallback(self)
        if not self.exact:
            warnings.warn(
                "The fast cached preprocessing does not reproduce the original transforms with the installed "
                "library versions; using the original transforms instead."
            )

    def __call__(self, data):
        _before_draw.state = None  # the state of `random` right before this call draws a time frame, if it does
        output = self._single_pass(data) if self.exact else None
        if output is None:
            if _before_draw.state is not None:
                # the original transforms must draw the same time frame they would have drawn on their own
                random.setstate(_before_draw.state)
            for transform in self.fallback:
                data = transform(data)
            return data
        return output

    def _single_pass(self, data):
        """Returns the preprocessed tensor, or None if the item has to go through the original transforms."""
        path = _nifti_path(data)
        if path is None:
            try:
                return self._convert_series(data)
            except Exception:
                return None  # as below
        loaded = _read_nifti(path)
        if loaded is None:
            return None
        header, content = loaded
        try:
            return self._convert(data, path, header, content)
        except Exception:
            return None  # whatever went wrong: the original transforms decide what happens with this item
        finally:
            if isinstance(content, mmap.mmap):
                with contextlib.suppress(BufferError):
                    content.close()

    def _convert(self, data, path, header, content):
        shape, dtype = header.get_data_shape(), header.get_data_dtype()
        # in-plane dimensions first, as in CropForegroundSwapSliceDims; an item without usable spacing is left to
        # the original transforms, which raise their error in their own order
        spacing = dict(data)["spacing"]
        permutation = CropForegroundSwapSliceDims.get_permutation(spacing if spacing is not None else shape[:3])
        if permutation is None:
            return None
        axes = [p - 1 for p in permutation[1:]]
        # the voxels as they are stored: first axis fastest, so indexed (frame,) z, y, x
        stored = np.frombuffer(
            content, dtype=dtype, count=int(np.prod(shape, dtype=np.int64)), offset=int(header.get_data_offset())
        ).reshape(shape[::-1])
        frame_index = None
        if len(shape) == 4:
            # if time axis exists, select random time slice
            if shape[3] > 1:
                _before_draw.state = random.getstate()
                frame_index = random.randint(0, shape[3] - 1)
            else:
                frame_index = 0
            stored = stored[frame_index]

        if dtype.kind in "iu" and dtype.itemsize <= 2:
            converted = self._small_integers(stored, header, axes)
        else:
            source = io.BytesIO(content) if isinstance(content, bytes) else path  # neither copies the file
            converted = self._floats(stored, header, source, frame_index, axes)
        if converted is None:
            return None
        output, box = converted
        # the box (z, y, x) in the order of the result's axes
        box = [box[2 - axis] for axis in axes]
        return self._with_metadata(torch.from_numpy(output).unsqueeze(0), data["image"], shape, permutation, box)

    def _convert_series(self, data):
        """
        A DICOM series: a directory that monai's loader reads as one volume, with its ITK or its pydicom reader.

        The reader of the original transforms loads the series, exactly as it does for them, so the voxels, their
        order and the geometry are the reader's. What the original transforms do with the loaded array afterwards
        (the conversion to float32, the two percentiles, the scaling, the permutation and the crop) is done here in
        one pass, as for a NIfTI file.
        """
        image = data.get("image") if isinstance(data, Mapping) else None
        selected = _series_reader(self.fallback[0]._loader, image)
        if selected is None:
            return None
        reader, filename = selected
        loaded = reader.read(filename)
        array, meta = reader.get_data(loaded)
        channel = meta.get(MetaKeys.ORIGINAL_CHANNEL_DIM)
        if not (isinstance(array, np.ndarray) and array.ndim == 3 and array.dtype.kind in "iuf"):
            return None
        if not (isinstance(channel, float) and math.isnan(channel)):  # only volumes without a channel axis
            return None
        shape = array.shape
        if min(shape) == 0 or max(shape) > _MAX_AXIS_SIZE or array.dtype.itemsize > 8:
            return None
        spacing = dict(data)["spacing"]
        permutation = CropForegroundSwapSliceDims.get_permutation(spacing if spacing is not None else shape[:3])
        if permutation is None:
            return None
        axes = [p - 1 for p in permutation[1:]]

        # indexed z, y, x like the stored voxels of a NIfTI file; for the ITK reader this is its image buffer
        stored = _narrowed(np.ascontiguousarray(array.T))
        if stored.dtype.kind in "iu" and stored.dtype.itemsize <= 2:
            converted = self._small_integers(stored, None, axes)
        else:
            converted = self._floats(stored, None, None, None, axes)
        if converted is None:
            return None
        output, box = converted
        box = [box[2 - axis] for axis in axes]
        return self._with_metadata(
            torch.from_numpy(output).unsqueeze(0), image, shape, permutation, box, reader=_AlreadyRead(meta, array.ndim)
        )

    def _with_metadata(self, output, image, shape, permutation, box, reader=None):
        """
        Returns the converted voxels as the MetaTensor the original transforms return for this file: the metadata
        monai's reader takes from the header (with the corrections it applies), the affine moved by the crop, and
        the record of the applied operations.

        All of that is produced by monai's own code, run on a stand-in that has the shape of the volume but no
        memory of its own: the original loader with a reader that skips the voxels, the two Lambda transforms
        with a function that changes nothing, and the cropping of CropForeground for the box found here.

        Args:
            output: Converted voxels, shape (1, H, W, D) after the permutation and the crop.
            image: The "image" entry of the datalist item.
            shape: Shape of the stored volume.
            permutation: The permutation of the loaded (channel, x, y, z) tensor.
            box: Slices of the crop along the three spatial axes of the result.
            reader: The reader that gives monai's loader the metadata of this volume without its voxels. The
                header-only reader of a NIfTI file if None.
        Returns:
            The MetaTensor, or None if monai's loader would not read this file the way this transform did.
        """
        try:
            loader, select_frame, replace_nan, _, crop = self.fallback
            if reader is None:
                reader = _HeaderOnlyReader.like_the_reader_of(loader._loader, image)
            twin = loader._loader(image, reader=reader)
            if not isinstance(twin, MetaTensor):
                return None  # whatever the loader returns without metadata tracking, it is the loader's to return
            standin = MetaTensor(torch.zeros((), dtype=torch.float32).expand(1, *shape[:3]))
            standin.copy_meta_from(twin)
            for transform in (select_frame, replace_nan):  # each of them records itself
                standin = transform._lambd(img=standin, func=_unchanged)
            standin = standin.permute(*permutation)
            # what CropForeground.compute_bounding_box returns for this box
            box_start = np.asarray([axis.start for axis in box], dtype=np.int16)
            box_end = np.asarray([axis.stop for axis in box], dtype=np.int16)
            size = box_end - box_start
            box_start = box_start - np.floor_divide(np.asarray(size.tolist()) - size, 2)
            box_end = box_start + np.asarray(size.tolist())
            cropped = crop.crop_pad(standin, box_start, box_end, None, lazy=crop.lazy)
            if tuple(cropped.shape) != tuple(output.shape):
                return None
            result = MetaTensor(output)
            result.copy_meta_from(cropped)
            return result
        except Exception:
            return None

    def _small_integers(self, stored, header, axes):
        """
        8 and 16 bit integers. A stored value always gives the same result, so the percentiles are searched on
        the stored integers and the conversion of the volume is one lookup per voxel in a table of 256 or 65536
        results, computed with the arithmetic of the original transforms.
        """
        native = stored.dtype.newbyteorder("=")
        if stored.dtype != native:
            stored = stored.astype(native)
        size = 1 << (8 * native.itemsize)
        smallest = int(np.iinfo(native).min)
        sorted_stored = np.arange(smallest, smallest + size).astype(native)
        # what the loader returns for every stored value; without a header the values are the loaded ones
        sorted_loaded = sorted_stored.astype(np.float32) if header is None else _loaded_values(sorted_stored, header)
        if not np.isfinite(sorted_loaded).all():
            return None
        steps = np.diff(sorted_loaded)
        if (steps >= 0).all():
            increasing = True
        elif (steps <= 0).all():  # negative slope in the header: the largest stored values are the smallest loaded
            increasing = False
        else:
            return None

        n = stored.size
        percentiles = self._percentiles(n)
        ranks = [rank for previous, following, _ in percentiles for rank in (previous, following)]
        scan = _scan(stored, ranks if increasing else [n - 1 - rank for rank in ranks])
        scaling = self._scaling(percentiles, [sorted_loaded[int(value) - smallest] for value in scan.statistics])
        if scaling is None:
            return None

        # the result grows (or falls) with the stored value, so the foreground is one comparison of integers
        foreground = scaling(sorted_loaded) > self.b_min
        n_foreground = int(np.count_nonzero(foreground))
        if n_foreground == 0:
            return None
        if n_foreground == size:
            box = tuple(slice(0, length) for length in stored.shape)
        elif increasing and foreground[size - n_foreground:].all():
            box = scan.box_above(sorted_stored[size - n_foreground - 1])
        elif not increasing and foreground[:n_foreground].all():
            box = scan.box_below(sorted_stored[n_foreground])
        else:
            return None
        if box is None:
            return None

        # the unsigned view of a stored value (its bit pattern) is its index in the table
        table = scaling(np.roll(sorted_loaded, smallest))

        def convert(source, out):
            np.take(table, source, out=out, mode="clip")  # no index can be out of range; "clip" skips the check

        return _convert_box(stored.view(f"u{native.itemsize}"), box, axes, convert), box

    def _floats(self, stored, header, source, frame_index, axes):
        """Floating point data and wider integers: the arithmetic of the original transforms, slab by slab."""
        slope, inter = (1.0, 0.0) if header is None else _slope_and_intercept(header)
        with np.errstate(all="ignore"):
            if (slope, inter) == (1.0, 0.0):
                loaded = stored if stored.dtype == np.dtype("<f4") else stored.astype(np.float32)
            else:  # scaled by nibabel, exactly as the original loader does it; `source` is the file or its content
                proxy = ArrayProxy(
                    source,
                    (header.get_data_shape(), header.get_data_dtype(), int(header.get_data_offset()), slope, inter),
                )
                scaled = np.asanyarray(proxy) if frame_index is None else np.asanyarray(proxy[..., frame_index])
                loaded = np.ascontiguousarray(scaled.T, dtype=np.float32)

        percentiles = self._percentiles(loaded.size)
        scan = _scan(loaded, [rank for previous, following, _ in percentiles for rank in (previous, following)])
        if scan is None:
            return None
        scaling = self._scaling(percentiles, scan.statistics)
        if scaling is None:
            return None
        threshold = scaling.background_threshold()
        if threshold is None:
            return None
        box = scan.box_above(threshold)
        if box is None:
            return None
        return _convert_box(loaded, box, axes, scaling.convert), box

    def _percentiles(self, n):
        """How monai computes the two percentiles of a volume of n voxels: see _numpy_percentile."""
        # monai uses np.percentile above a million voxels and torch.quantile up to it
        plan = _numpy_percentile if n > _NUMPY_PERCENTILE_ABOVE else _torch_quantile
        return [plan(n, q) for q in (self.lower, self.upper)]

    def _scaling(self, percentiles, statistics):
        """
        The intensity scaling monai's ScaleIntensityRangePercentiles applies, or None if the volume has to go
        through the original transforms (percentiles that are not finite or that coincide).

        Args:
            percentiles: Result of _percentiles().
            statistics: The loaded values at the four ranks the two percentiles are interpolated from.
        """
        scaling = _Scaling(
            percentiles[0][2](statistics[0], statistics[1]),
            percentiles[1][2](statistics[2], statistics[3]),
            self.b_min,
            self.b_max,
        )
        return scaling if scaling.valid else None


class _Scaling:
    """monai's ScaleIntensityRange (with clipping) for given limits: the same operations in the same order."""

    def __init__(self, a_min, a_max, b_min, b_max):
        self.a_min = torch.as_tensor(a_min, dtype=torch.float32)
        self.a_max = torch.as_tensor(a_max, dtype=torch.float32)
        self.width = self.a_max - self.a_min
        self.b_min = b_min
        self.b_max = b_max
        # monai handles a_min == a_max differently (no scaling, no clipping); that case is not reproduced here,
        # nor are limits in the wrong order or so far apart that their difference overflows
        self.valid = bool(torch.isfinite(self.a_min) and torch.isfinite(self.a_max) and torch.isfinite(self.width))
        self.valid = self.valid and bool(self.width > 0)
        self._a_min = np.float32(self.a_min.item())

    def convert(self, source, out):
        """Writes the scaled values of a float32 array into the C-contiguous float32 array `out`."""
        np.subtract(source, self._a_min, out=out)
        scaled = torch.from_numpy(out)
        scaled.div_(self.width).mul_(self.b_max - self.b_min).add_(self.b_min)
        scaled.clamp_(self.b_min, self.b_max)

    def __call__(self, values):
        """Scaled copy of a float32 array."""
        out = np.empty(values.shape, np.float32)
        self.convert(values, out)
        return out

    def background_threshold(self):
        """
        The largest float32 whose scaled value is not above b_min, or None if there is none between the limits.
        The scaling never decreases when its input increases, so the voxels above this value are exactly the
        foreground. Found by bisection over the float32 values between the two limits.
        """
        def is_foreground(key):
            return bool(self(_from_ordered_key(key).reshape(1))[0] > self.b_min)

        low, high = _ordered_key(self.a_min.item()), _ordered_key(self.a_max.item())
        if is_foreground(low) or not is_foreground(high):
            return None
        while high - low > 1:
            middle = (low + high) // 2
            if is_foreground(middle):
                high = middle
            else:
                low = middle
        return _from_ordered_key(low)


def _ordered_key(value):
    """An integer that orders float32 values like the values themselves."""
    bits = int(np.array([value], dtype=np.float32).view(np.int32)[0])
    return bits if bits >= 0 else -(bits & 0x7FFFFFFF)


def _from_ordered_key(key):
    bits = key if key >= 0 else (-key) | 0x80000000
    return np.array([bits], dtype=np.uint32).view(np.float32)[0]


def _numpy_percentile(n, q):
    """
    numpy.percentile (linear method) of n float32 values, as monai uses it: the ranks of the two values of the
    sorted array it interpolates between, and a function that interpolates between them. The result is the
    float32 monai converts numpy's float64 result to.

    The expressions are numpy's own (numpy/lib/function_base.py: the "linear" entry of _QuantileMethods,
    _get_indexes, _get_gamma and _lerp), in the same order, because the rounding of the intermediate results
    decides the last bits of the weight: the rank is (n - 1) * q / 100, the difference of the two values is
    taken in float32 and the rest in float64.
    """
    virtual = (n - 1) * (q / 100)
    if virtual >= n - 1:
        previous = following = n - 1
    elif virtual < 0:
        previous = following = 0
    else:
        previous = math.floor(virtual)
        following = previous + 1
    weight = virtual - math.floor(virtual)

    def interpolate(a, b):
        with np.errstate(all="ignore"):
            difference = float(np.subtract(np.float32(b), np.float32(a)))
            if weight >= 0.5:
                return np.float32(float(b) - difference * (1 - weight))
            return np.float32(float(a) + difference * weight)

    return previous, following, interpolate


def _torch_quantile(n, q):
    """
    torch.quantile of n float32 values, called as monai calls it for the percentile q: the ranks of the two values
    of the sorted tensor it interpolates between, and a function that interpolates between them.

    monai divides q by 100 in float64 and converts the result to float32; the rank, the weight and the
    interpolation are then float32 tensor operations, the ones torch.quantile performs.
    """
    rank = torch.as_tensor(np.asarray(q) / 100.0, dtype=torch.float32) * (n - 1)
    previous = rank.long()
    weight = rank - previous
    following = rank.ceil().long()

    def interpolate(a, b):
        return torch.as_tensor(np.float32(a)).reshape(1).lerp_(torch.as_tensor(np.float32(b)).reshape(1), weight)[0]

    return int(previous), int(following), interpolate


class _Tail:
    """
    The `count` smallest (or largest) of all the values handed to add(), found without sorting them all.

    Once more than enough values are held, the tail is cut back: `bound` becomes the count-th smallest value seen
    so far, and only the values below it are kept. From then on a value that is not below the bound cannot be
    one of the count smallest, except as a repetition of the bound itself, so such values are not even looked
    at: a row of voxels is skipped as a whole if its minimum is not below the bound.
    """

    def __init__(self, count, largest):
        self.count = count
        self.largest = largest
        self.beyond = np.greater if largest else np.less
        self.bound = None
        self.parts = []
        self.size = 0

    def add(self, rows, extremes):
        """Takes what a slab of rows contributes, given the minimum (for the largest values: maximum) of each row."""
        if self.count == 0:
            return
        if self.bound is None:
            found = rows.reshape(-1)
        else:
            reaching = self.beyond(extremes, self.bound)
            if not reaching.any():
                return
            found = rows[reaching]
            found = found[self.beyond(found, self.bound)]
        self.parts.append(found)
        self.size += found.size
        if self.size >= 2 * self.count + _TAIL_SLACK:
            self._cut_back()

    def _cut_back(self):
        values = np.concatenate(self.parts)
        position = values.size - self.count if self.largest else self.count - 1
        values.partition(position)
        self.bound = values[position]
        values = values[position + 1:] if self.largest else values[:position]
        values = values[self.beyond(values, self.bound)]
        self.parts = [values]
        self.size = values.size

    def sorted_values(self):
        """All values beyond the bound in ascending order. Every other value of the tail equals the bound."""
        return np.sort(np.concatenate(self.parts)) if self.parts else np.empty(0)


class _Scan:
    """What one pass over the voxels of a volume leaves behind: see _scan()."""

    def __init__(self, statistics, row_min, row_max, column_min, column_max):
        self.statistics = statistics
        self.row_min = row_min  # indexed (z, y): extremes of the lines of voxels along x
        self.row_max = row_max
        self.column_min = column_min  # indexed (x)
        self.column_max = column_max

    def box_above(self, threshold):
        """Slices (z, y, x) of the bounding box of the voxels above the threshold, or None if there are none."""
        return _bounding_box(
            self.row_max.max(axis=1) > threshold, self.row_max.max(axis=0) > threshold, self.column_max > threshold
        )

    def box_below(self, threshold):
        """Slices (z, y, x) of the bounding box of the voxels below the threshold, or None if there are none."""
        return _bounding_box(
            self.row_min.min(axis=1) < threshold, self.row_min.min(axis=0) < threshold, self.column_min < threshold
        )


def _bounding_box(*occupied):
    """Slices from the first to the last True of each boolean array, or None if one of them has none."""
    box = []
    for line in occupied:
        indices = np.flatnonzero(line)
        if indices.size == 0:
            return None
        box.append(slice(int(indices[0]), int(indices[-1]) + 1))
    return tuple(box)


def _scan(volume, ranks):
    """
    One pass over a volume of integers or float32, indexed (z, y, x) and contiguous, that collects

      * the smallest and largest value of every line of voxels along x, and of every plane of constant x;
      * the values at the given ranks (0-based) of the sorted volume, exactly.

    The volume is read a slab of lines at a time, so the reductions run on voxels that are in the CPU cache. The
    ranks are expected near both ends of the sorted volume, as the percentiles of the intensity scaling are: the
    voxels that can have these ranks are collected from the lines whose extremes reach far enough (see _Tail).
    Ranks further than an eighth into the volume are found by partitioning it instead.

    Returns:
        A _Scan, or None if floating point data holds NaN or infinity.
    """
    n = volume.size
    rows = volume.reshape(-1, volume.shape[2])
    low_count = max((rank + 1 for rank in ranks if rank < n // 2), default=0)
    high_count = max((n - rank for rank in ranks if rank >= n // 2), default=0)
    near_the_ends = max(low_count, high_count) <= n // 8 + 2
    low = _Tail(low_count if near_the_ends else 0, largest=False)
    high = _Tail(high_count if near_the_ends else 0, largest=True)

    row_min = np.empty(len(rows), rows.dtype)
    row_max = np.empty(len(rows), rows.dtype)
    column_min = column_max = None
    step = max(1, _SLAB_BYTES // max(1, rows[0].nbytes))
    for start in range(0, len(rows), step):
        slab = rows[start:start + step]
        slab_min = slab.min(axis=1, out=row_min[start:start + step])
        slab_max = slab.max(axis=1, out=row_max[start:start + step])
        if column_min is None:
            column_min, column_max = slab.min(axis=0), slab.max(axis=0)
        else:
            np.minimum(column_min, slab.min(axis=0), out=column_min)
            np.maximum(column_max, slab.max(axis=0), out=column_max)
        low.add(slab, slab_min)
        high.add(slab, slab_max)
    # NaN propagates through minimum and maximum, so these two numbers see every NaN and infinity
    if volume.dtype.kind == "f" and not (np.isfinite(row_min.min()) and np.isfinite(row_max.max())):
        return None

    if near_the_ends:
        below, above = low.sorted_values(), high.sorted_values()
        statistics = []
        for rank in ranks:
            from_top = n - 1 - rank
            if rank < n // 2:
                statistics.append(below[rank] if rank < below.size else low.bound)
            else:
                statistics.append(above[above.size - 1 - from_top] if from_top < above.size else high.bound)
    else:
        partitioned = np.partition(volume.reshape(-1), sorted(set(ranks)))
        statistics = [partitioned[rank] for rank in ranks]
    shape = volume.shape[:2]
    return _Scan(statistics, row_min.reshape(shape), row_max.reshape(shape), column_min, column_max)


def _convert_box(stored, box, axes, convert):
    """
    Converts the voxels of stored[box] and returns them as a C-contiguous float32 array with reordered axes.

    Going from the order of the file (first axis fastest) to a C-contiguous array transposes the volume. Done
    in one sweep, either the reads or the writes stride through hundreds of megabytes. Here the volume is walked
    along the middle axis of the result instead: for one index on that axis, the source and the destination are
    a 2D slab of a few hundred kilobytes each, so the transposition happens inside the CPU cache.

    Args:
        stored: Array indexed (z, y, x), as the voxels are stored.
        box: Slices (z, y, x) of the part to convert.
        axes: For each axis of the result, which of x=0, y=1, z=2 it is.
        convert: Function (source, out) writing the converted values of a 2D slab into a C-contiguous float32
            array of the same shape.
    """
    stored = stored[box]
    stored_axes = [2 - axis for axis in axes]  # axis of `stored` for each axis of the result
    out = np.empty([stored.shape[axis] for axis in stored_axes], np.float32)
    middle = stored_axes[1]
    slab_axes = [axis for axis in range(3) if axis != middle]
    transpose = (stored_axes[0], stored_axes[2]) != tuple(slab_axes)
    slab = np.empty([stored.shape[axis] for axis in slab_axes], np.float32)
    index = [slice(None)] * 3
    for i in range(stored.shape[middle]):
        index[middle] = i
        convert(stored[tuple(index)], slab)
        out[:, i, :] = slab.T if transpose else slab
    return out


def _nifti_path(data):
    """Path of the image if the item points to a single .nii or .nii.gz file, else None."""
    image = data.get("image") if isinstance(data, Mapping) else None
    if not isinstance(image, (str, os.PathLike)):
        return None
    path = os.path.expanduser(os.fspath(image))
    if not isinstance(path, str) or not path.endswith((".nii", ".nii.gz")):
        return None
    return path


def _series_reader(loader, image):
    """
    The reader monai's loader selects for a DICOM series, with the file name as the loader passes it on.

    Returns:
        (reader, filename), or None if the image is not a directory or the loader would not read it with its ITK
        or its pydicom reader.
    """
    if not isinstance(image, (str, os.PathLike)) or not loader.auto_select:
        return None
    filename = (f"{Path(image).expanduser()}",)
    if not os.path.isdir(filename[0]):
        return None
    reader = next((reader for reader in loader.readers[::-1] if reader.verify_suffix(filename)), None)
    return (reader, filename) if type(reader) in (ITKReader, PydicomReader) else None


def _narrowed(stored):
    """
    The same integers in 16 bits if all of them fit. A reader returns the volume of a CT with a rescale intercept
    as 32-bit integers; in 16 bits its conversion is the table lookup of _small_integers.
    """
    if stored.dtype.kind not in "iu" or stored.dtype.itemsize <= 2:
        return stored
    smallest, largest = int(stored.min()), int(stored.max())
    for dtype in (np.int16, np.uint16):
        if np.iinfo(dtype).min <= smallest and largest <= np.iinfo(dtype).max:
            return stored.astype(dtype)
    return stored


class _AlreadyRead(ImageReader):
    """Gives monai's loader the metadata of a volume that a reader has loaded already, without its voxels."""

    def __init__(self, meta, n_dims):
        super().__init__()
        self.meta, self.n_dims = meta, n_dims

    def verify_suffix(self, filename):
        return True

    def read(self, data, **kwargs):
        return self  # anything but None: the loader takes None for a file that no reader could read

    def get_data(self, img):
        return np.zeros((1,) * self.n_dims, dtype=np.float32), self.meta  # only the number of dimensions counts


def _read_nifti(path):
    """
    Reads a single-file NIfTI-1 image of a 3D or 4D volume of numbers.

    A .nii.gz file is inflated in one call into a buffer of the size its header announces (the gzip checksum is
    verified); a .nii file is memory-mapped. The header, including its extensions, is parsed by nibabel.

    Returns:
        The header and a buffer with the content of the uncompressed file (bytes, or the memory map of a .nii
        file, which the caller closes), or None if the file cannot be read this way: the original transforms then
        report the problem, or read the file their own way.
    """
    content = None
    try:
        if not stat.S_ISREG(os.stat(path).st_mode):
            return None  # opening a named pipe would block
        compressed = path.endswith(".gz")
        with open(path, "rb") as f:
            if compressed:
                content = f.read()  # not mapped: a file that shrinks under a map kills the process
            else:
                content = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        if compressed:
            start = zlib.decompressobj(wbits=31).decompress(content[: 1 << 16], _HEADER_SIZE)
        else:
            start = content[:_HEADER_SIZE]
        if len(start) < _HEADER_SIZE or start[344:348] != b"n+1\x00":
            return None
        header = nib.Nifti1Header(start)
        shape, dtype, offset = header.get_data_shape(), header.get_data_dtype(), int(header.get_data_offset())
        if dtype.kind not in "iuf" or dtype.itemsize > 8 or len(shape) not in (3, 4):
            return None
        if min(shape) <= 0 or max(shape[:3]) > _MAX_AXIS_SIZE or not _HEADER_SIZE + 4 <= offset <= _MAX_DATA_OFFSET:
            return None
        size = offset + int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
        if compressed:
            if size > _MAX_INFLATION * len(content):
                return None  # the header announces more than the file can hold: nothing is allocated for it
            # at most a little more than the header announces: a member that goes on is left to the original
            # transforms, which stop reading where the voxels end
            inflater = zlib.decompressobj(wbits=31)
            inflated = inflater.decompress(content, size + _MAX_TRAILING_BYTES)
            if not inflater.eof:
                return None
            content = inflated
        if len(content) < size:
            return None
        # nibabel's own reading of the header: raises for headers and extensions it does not accept
        header = nib.Nifti1Header.from_fileobj(io.BytesIO(content[:offset]))
        header.get_slope_inter()
        result, content = (header, content), None
        return result
    except Exception:
        return None
    finally:
        if isinstance(content, mmap.mmap):
            content.close()


def _slope_and_intercept(header):
    """The scale factors of the header as nibabel's loader uses them: no scaling is slope 1 and intercept 0."""
    slope, inter = header.get_slope_inter()
    return 1.0 if slope is None else slope, 0.0 if inter is None else inter


def _loaded_values(stored, header):
    """The float32 values the original loader returns for an array of stored values: nibabel's scaling, cast."""
    proxy = ArrayProxy(io.BytesIO(stored.tobytes()), (stored.shape, stored.dtype, 0, *_slope_and_intercept(header)))
    with np.errstate(all="ignore"):
        return np.asanyarray(proxy).astype(np.float32)


class _HeaderOnlyReader(NibabelReader):
    """monai's NIfTI reader without the voxels: everything it reports about a file except the data."""

    def _get_array_data(self, img):
        return np.zeros((1,) * len(img.shape), dtype=np.float32)  # only the number of dimensions is looked at

    @classmethod
    def like_the_reader_of(cls, loader, image):
        """
        The header-only counterpart of the reader `loader` (a monai LoadImage) selects for this file. Raises if
        that is not a NibabelReader with the options this module assumes.
        """
        filename = tuple(f"{os.path.expanduser(os.fspath(name))}" for name in (image,))
        reader = next(reader for reader in loader.readers[::-1] if reader.verify_suffix(filename))
        if type(reader) is not NibabelReader or reader.as_closest_canonical or reader.squeeze_non_spatial_dims:
            raise ValueError("not the reader this module reproduces")
        return cls(channel_dim=reader.channel_dim, **reader.kwargs)


def _unchanged(x):
    return x


@contextlib.contextmanager
def _single_threaded():
    """
    Runs torch with one thread. The checks below need no more, and a process that has not started torch's thread
    pool can safely fork workers afterwards.
    """
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


# array sizes on which the interpolation is compared with the libraries: from 3 up to about 200,000
_CHECK_SIZES = sorted({int(1.25**i) + 2 for i in range(56)})


def _sorted_values_with_sensitive_neighbours(n, plan, q):
    """
    A sorted float32 array of n values, made for comparing the percentile q with a library's result: the two
    values the percentile is interpolated between are chosen so that the interpolation nearly cancels. A weight
    that differs in its last bits, a different rank or a different rounding then changes the float32 result.
    """
    previous, following, interpolate = plan(n, q)
    weight = float(interpolate(np.float32(0), np.float32(1)))
    if 1e-6 < weight < 0.5:
        a, b = np.float32(-1), np.float32(1 / weight - 1)  # a + (b - a) * weight is close to 0
    elif 0.5 <= weight < 1 - 1e-6:
        a, b = np.float32(1 - 1 / (1 - weight)), np.float32(1)  # b - (b - a) * (1 - weight) is close to 0
    else:
        a, b = np.float32(-1), np.float32(1)
    values = np.full(n, a - 1, np.float32)
    values[following:] = b + 1
    values[following] = b
    values[previous] = a  # last, so that it is the value at the rank when both ranks are the same
    return values


@functools.lru_cache(maxsize=None)
def _reproduces_monai(lower, upper, b_min, b_max):
    """
    Whether, with the installed libraries, the percentile and scaling arithmetic of this module gives exactly
    what monai's ScaleIntensityRangePercentiles gives. Takes about a tenth of a second, once per process.
    """
    try:
        with _single_threaded(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # the interpolation: against numpy.percentile, and against monai's percentile(), which uses
            # torch.quantile for arrays of these sizes
            for n in _CHECK_SIZES:
                for q in (lower, upper):
                    values = _sorted_values_with_sensitive_neighbours(n, _numpy_percentile, q)
                    previous, following, interpolate = _numpy_percentile(n, q)
                    if interpolate(values[previous], values[following]) != np.float32(np.percentile(values, q)):
                        return False
                    if n > 5000:
                        continue
                    values = _sorted_values_with_sensitive_neighbours(n, _torch_quantile, q)
                    previous, following, interpolate = _torch_quantile(n, q)
                    by_monai = torch.as_tensor(percentile(torch.from_numpy(values), q))
                    if not torch.equal(interpolate(values[previous], values[following]), by_monai):
                        return False

            # everything together, against monai's transform: on a volume just large enough for it to use
            # numpy.percentile and on a smaller one, with both percentiles between two voxels that are far apart
            rng = np.random.default_rng(0)
            for shape in ((11, 301, 303), (5, 97, 103)):
                n = int(np.prod(shape))
                plan = _numpy_percentile if n > _NUMPY_PERCENTILE_ABOVE else _torch_quantile
                percentiles = [plan(n, q) for q in (lower, upper)]
                values = rng.uniform(0, 1000, n).astype(np.float32)
                values[: percentiles[0][0] + 1] = -1000
                values[percentiles[1][1]:] = 3000
                scaler = ScaleIntensityRangePercentiles(lower=lower, upper=upper, b_min=b_min, b_max=b_max, clip=True)
                expected = scaler(torch.from_numpy(values.copy()).reshape(1, n, 1, 1))
                ranks = [rank for previous, following, _ in percentiles for rank in (previous, following)]
                statistics = _scan(values.reshape(shape), ranks).statistics
                scaling = _Scaling(
                    percentiles[0][2](statistics[0], statistics[1]),
                    percentiles[1][2](statistics[2], statistics[3]),
                    b_min,
                    b_max,
                )
                if not scaling.valid:
                    return False
                if not torch.equal(torch.as_tensor(expected).reshape(-1), torch.from_numpy(scaling(values))):
                    return False
        return True
    except Exception:
        return False


_fallback_checks = {}


def _reproduces_fallback(transform):
    """
    Whether the transform returns, for a few small files written for the purpose, exactly what its fallback
    returns: voxels, metadata and record of applied operations. Checked once per process for each set of
    parameters; python's random state is left as it was.
    """
    key = (transform.lower, transform.upper, transform.b_min, transform.b_max)
    key += tuple(type(t) for t in transform.fallback)
    if key not in _fallback_checks:
        state = random.getstate()
        try:
            with tempfile.TemporaryDirectory() as directory, warnings.catch_warnings(), _single_threaded():
                warnings.simplefilter("ignore")
                _fallback_checks[key] = all(_same_as_fallback(transform, item) for item in _check_items(directory))
        except Exception:
            _fallback_checks[key] = False
        finally:
            random.setstate(state)
    return _fallback_checks[key]


def _check_items(directory):
    """Two small volumes whose headers have what real files have: an oblique-free but not canonical affine,
    scale factors, anisotropic spacing along another axis, several frames."""
    rng = np.random.default_rng(0)
    affine = np.array([[0.0, -0.8, 0.0, 12.0], [0.8, 0.0, 0.0, -30.0], [0.0, 0.0, 2.5, 7.0], [0.0, 0.0, 0.0, 1.0]])
    integers = (300 * np.abs(rng.standard_normal((18, 20, 16)))).astype(np.int16)
    integers[:3] = 0
    integers[:, :, -2:] = 0
    image = nib.Nifti1Image(integers, affine)
    image.header.set_slope_inter(0.5, -20.0)
    nib.save(image, os.path.join(directory, "integers.nii.gz"))

    frames = np.abs(rng.standard_normal((12, 14, 15, 3))).astype(np.float32)
    frames[:, :2] = 0
    frames[-3:] = 0
    nib.save(nib.Nifti1Image(frames, np.diag([2.5, 0.8, 0.8, 1.0])), os.path.join(directory, "frames.nii"))
    return [
        {"image": os.path.join(directory, "integers.nii.gz"), "spacing": [0.8, 0.8, 2.5]},
        {"image": os.path.join(directory, "frames.nii"), "spacing": [2.5, 0.8, 0.8]},
    ]


def _same_as_fallback(transform, item):
    random.seed(0)
    expected = dict(item)
    for original in transform.fallback:
        expected = original(expected)
    random.seed(0)
    result = transform._single_pass(dict(item))
    if result is None or type(result) is not type(expected) or result.shape != expected.shape:
        return False
    if not torch.equal(torch.as_tensor(result), torch.as_tensor(expected)):
        return False
    if isinstance(expected, MetaTensor):
        return _same(result.meta, expected.meta) and _same(result.applied_operations, expected.applied_operations)
    return True


def _same(a, b):
    """Whether two pieces of metadata (nested dicts and lists of arrays, tensors, numbers and strings) are equal."""
    if type(a) is not type(b):
        return False
    if isinstance(a, Mapping):
        return a.keys() == b.keys() and all(_same(a[key], b[key]) for key in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, (torch.Tensor, np.ndarray)):
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape or a.dtype != b.dtype:
            return False
        try:
            return bool(np.array_equal(a, b, equal_nan=True))
        except TypeError:  # strings and objects have no NaN
            return bool(np.array_equal(a, b))
    if isinstance(a, float) and a != a:
        return b != b
    return bool(a == b)
