# This code is licensed under the CC BY-NC-ND 4.0 license
# found in the LICENSE file in the root directory of this source tree.

"""
How long does the first pass over a dataset take, and how long the second?

Iterates a datalist twice through the pretraining data pipeline (data loader workers, cached preprocessing,
augmentation), starting with an empty cache directory: the first pass builds the cache, the second one reads it.

The cached preprocessing is the five transforms of the original training script. In a checkout that has the
single-pass transform (dinov2/data/fast_preprocess.py) that one is used instead, as training does there, unless
--original is given.

Example:
    PYTHONPATH=. python notes/slow_first_epoch/time_first_epoch.py path/to/datalist.json --num-workers 4
"""

import argparse
import logging
import os
import sys
import tempfile
import time
import warnings

from monai.transforms import Compose
from omegaconf import OmegaConf
import torch

from dinov2.configs import dinov2_default_config_3d
from dinov2.data import DataAugmentationDINO3d, make_dataset_3d

from profile_cached_preprocessing import original_transforms, single_pass_transform


def get_args_parser():
    parser = argparse.ArgumentParser("Time the first epoch", description=__doc__.split("\n\n")[0])
    parser.add_argument("datalist", help="JSON datalist, as train.dataset_path")
    parser.add_argument("--num-workers", type=int, default=4, help="data loader workers")
    parser.add_argument("--batch-size", type=int, default=8, help="volumes per batch")
    parser.add_argument("--original", action="store_true", help="use the five original transforms in any checkout")
    parser.add_argument("--cache-root", default=None, help="where the temporary cache directory is created")
    return parser


def augmentation(cfg):
    """The augmentation that follows the cached transforms, as the training script builds it."""
    return DataAugmentationDINO3d(
        cfg.crops.global_crops_in_slice_scale,
        cfg.crops.global_crops_cross_slice_scale,
        cfg.crops.local_crops_in_slice_scale,
        cfg.crops.local_crops_cross_slice_scale,
        cfg.crops.local_crops_number,
        global_crops_size=cfg.crops.global_crops_size,
        local_crops_size=cfg.crops.local_crops_size,
    )


def _count(samples):
    return len(samples)


def main(args):
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    logging.disable(logging.WARNING)
    cfg = OmegaConf.create(dinov2_default_config_3d)
    single_pass = None if args.original else single_pass_transform()
    cached = original_transforms() if single_pass is None else [single_pass]
    # the dataset caches the result of the first five transforms unless it is told another number
    cache_n_trans = {} if single_pass is None else {"cache_n_trans": 1}
    with tempfile.TemporaryDirectory(dir=args.cache_root) as cache_dir:
        dataset = make_dataset_3d(
            dataset_path=args.datalist,
            cache_path=cache_dir,
            data_min_axis_size=cfg.train.data_min_axis_size,
            transform=Compose(cached + [augmentation(cfg)]),
            **cache_n_trans,
        )
        print(f"{len(dataset)} volumes, {args.num_workers} workers, batches of {args.batch_size}, "
              f"{'original transforms' if single_pass is None else 'single-pass transform'}")
        for epoch in ("first pass, empty cache", "second pass, cache filled"):
            loader = torch.utils.data.DataLoader(
                dataset, batch_size=args.batch_size, num_workers=args.num_workers, collate_fn=_count
            )
            start = time.perf_counter()
            first_batch = None
            for _ in loader:
                if first_batch is None:
                    first_batch = time.perf_counter() - start
            print(f"   {epoch}: {time.perf_counter() - start:6.1f} s, first batch after {first_batch:5.1f} s")
        size = sum(os.path.getsize(os.path.join(cache_dir, name)) for name in os.listdir(cache_dir))
        print(f"   cache: {size / 1e9:.2f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main(get_args_parser().parse_args()))
