# This code is licensed under the CC BY-NC-ND 4.0 license
# found in the LICENSE file in the root directory of this source tree.

"""
Where does the time of the cached preprocessing go?

Runs the cached preprocessing on one volume, outside of training, and prints

  1. the time of each of the five transforms whose result training caches,
  2. the functions inside them that take the most time (cProfile),
  3. in a checkout that has the single-pass transform (dinov2/data/fast_preprocess.py): its time, and whether its
     result is the same.

Example:
    PYTHONPATH=. python notes/slow_first_epoch/profile_cached_preprocessing.py volume.nii.gz --spacing 0.8 0.8 1.5

Everything runs on one thread, as it does inside a data loader worker.
"""

import argparse
import cProfile
import importlib.util
import logging
import os
import pstats
import random
import sys
import time
import warnings

from monai.transforms import LoadImaged, Lambdad, ScaleIntensityRangePercentilesd
import nibabel as nib
import numpy as np
import torch

from dinov2.data import CropForegroundSwapSliceDims

STEPS = [
    "load the file as float32, channel first",
    "keep one random frame of 4D data",
    "replace NaNs by the mean",
    "rescale the percentile range to [-1, 1]",
    "move in-plane axes first, crop to foreground",
]


def get_args_parser():
    parser = argparse.ArgumentParser("Profile the cached preprocessing", description=__doc__.split("\n\n")[0])
    parser.add_argument("image", help="a volume the training datalist could point to")
    parser.add_argument("--spacing", type=float, nargs=3, default=None, help="voxel spacing of the datalist entry")
    parser.add_argument("--repeats", type=int, default=3, help="every time is the best of this many runs")
    parser.add_argument("--top", type=int, default=12, help="number of functions to list")
    return parser


def random_select_time(x):
    # if time axis exists, select random time slice
    if x.shape[0] > 1:
        t = random.randint(0, x.shape[0] - 1)
        x = x[t:t + 1]
    return x


def original_transforms():
    """The five transforms at the start of the pretraining data pipeline, as dinov2/train/train3d.py composed them
    when these notes were written. Their result is what gets written to the cache directory."""
    return [
        LoadImaged(keys=["image"], ensure_channel_first=True),
        Lambdad(keys=["image"], func=random_select_time),
        Lambdad(keys=["image"], func=lambda x: torch.nan_to_num(x, torch.nanmean(x).item())),  # replace NaNs with mean
        ScaleIntensityRangePercentilesd(keys=["image"], lower=0.05, upper=99.95, b_min=-1, b_max=1, clip=True),
        CropForegroundSwapSliceDims(select_fn=lambda x: x > -1),
    ]


def single_pass_transform():
    """The transform that computes the same result in one pass, or None in a checkout that does not have it."""
    if importlib.util.find_spec("dinov2.data.fast_preprocess") is None:
        return None
    from dinov2.data.pretrain import make_cached_preprocessing

    (transform,) = make_cached_preprocessing()
    return transform


def time_each_transform(transforms, item, repeats):
    """Best time of every transform over the given number of runs, and the final result."""
    best = [float("inf")] * len(transforms)
    for _ in range(repeats):
        random.seed(0)
        data = dict(item)
        for i, transform in enumerate(transforms):
            start = time.perf_counter()
            data = transform(data)
            best[i] = min(best[i], time.perf_counter() - start)
    return best, data


def main(args):
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    logging.disable(logging.WARNING)

    shape = nib.load(args.image).shape
    voxels = int(np.prod(shape[:3]))
    item = {"image": args.image, "shape": list(shape[:3]), "spacing": args.spacing}
    megabytes = os.path.getsize(args.image) / 1e6
    print(f"{args.image}: {megabytes:.1f} MB on disk, shape {tuple(shape)}, {voxels / 1e6:.1f} million voxels")
    print(f"as float32 one copy of the volume is {voxels * 4 / 1e6:.0f} MB\n")

    original = original_transforms()
    seconds, expected = time_each_transform(original, item, args.repeats)
    total = sum(seconds)
    print("1. the five original transforms")
    for step, transform, spent in zip(STEPS, original, seconds):
        print(f"   {spent:7.3f} s  {100 * spent / total:3.0f}%  {type(transform).__name__:32s} {step}")
    print(f"   {total:7.3f} s  total\n")

    print(f"2. the {args.top} functions that take the most time in them (own time, without what they call)")
    profile = cProfile.Profile()
    random.seed(0)
    data = dict(item)
    profile.enable()
    for transform in original:
        data = transform(data)
    profile.disable()
    stats = pstats.Stats(profile)
    rows = sorted(stats.stats.items(), key=lambda row: -row[1][2])[: args.top]
    for (filename, line, name), (_, calls, own_time, _, _) in rows:
        where = name if filename == "~" else f"{os.path.basename(filename)}:{line} {name}"
        print(f"   {own_time:7.3f} s  {calls:6d} calls  {where}")

    single_pass = single_pass_transform()
    if single_pass is None:
        return 0
    (spent,), result = time_each_transform([single_pass], item, args.repeats)
    same = result.shape == expected.shape and torch.equal(torch.as_tensor(result), torch.as_tensor(expected))
    print("\n3. the single-pass transform")
    print(f"   {spent:7.3f} s  {total / spent:.1f} times faster, result {'identical' if same else 'DIFFERENT'}")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main(get_args_parser().parse_args()))
