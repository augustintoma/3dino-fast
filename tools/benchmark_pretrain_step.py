#!/usr/bin/env python3
r"""Benchmark the pretraining iteration on a populated cache.

Builds the data loader of dinov2/train/train3d.py for its two pipelines,

  standard  crops, augmentations and iBOT masks in the data loader workers
  gpu       train.gpu_augmentations=true: the workers only crop and resize, the rest runs on the device

and measures, for every worker count asked for,

  data wait    how long the loop blocks on the data loader for the next batch
  step         how long the model step takes on that batch
  peak memory  resident set size of the main process and of each worker, and the allocated CUDA memory

A pass without workers times what one sample costs a worker: reading the cached volume, the transform, the
trilinear resizes of the two global and eight local crops inside it (on the CPU in both pipelines) and the
collate. In the gpu pipeline the transform is nothing but these ten crop resizes.

With CUDA the step is the one of do_train on the model of the config, in a single process. Without CUDA a small
ViT stands in for the model and the device side of the gpu pipeline runs on the CPU: step and total times are
then CPU numbers that say nothing about a GPU. What the pass without workers measures does not depend on it.

The data loader delivers in rounds: its workers each finish a batch of volumes at about the same time, and with
train.crop_sets_per_volume above 1 each of these holds that many training batches. The loop gets the batches of
a round without waiting and then waits for the next round. A run therefore times a whole number of rounds:
--iterations is rounded up to a multiple of the number of workers times the crop sets per volume. Fewer
iterations than a round can miss the wait altogether, and any part of a round has more or less than its share of
the waiting.

Batches that take unequal times break this pattern up: some rounds are longer than others, and the timed
iterations can begin with more batches waiting in the data loader than they end with, or with fewer. The fewer
rounds a run times, the further its samples per second can be from what the loader keeps up. A run therefore
times 10 rounds unless --iterations asks for something else, and the table says when a run timed fewer.

Cache entries that are missing are built before anything is timed. A resident set size includes the pages a
forked worker still shares with the main process, so the sizes of the processes add up to more than is in use.

Examples:
    # any machine: 32 generated volumes, batches of 16
    python tools/benchmark_pretrain_step.py --output-dir /tmp/pretrain_step \
        --synthetic-volumes 32 --num-workers 0,2,4 train.batch_size_per_gpu=16

    # training machine: config, datalist and cache directory of training, on one GPU;
    # the 10 rounds of 32 workers are 320 timed iterations
    python tools/benchmark_pretrain_step.py --output-dir /tmp/pretrain_step \
        --config-file dinov2/configs/ssl3d_default_config.yaml --cache-dir path/to/cache_dir \
        --num-workers 32
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from functools import partial
import gc
import json
import math
import multiprocessing
import os
from pathlib import Path
import statistics
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from monai.data import PersistentDataset
import nibabel as nib
import numpy as np
from omegaconf import OmegaConf
import torch
from torch.utils.data import Subset

from dinov2.data import make_data_loader
import dinov2.data.augmentations as augmentations
from dinov2.data.crop_sets import RepeatedAugmentation, collate_crop_sets
from dinov2.data.gpu_augmentations import GPUDataAugmentationDINO3d, generate_masks_gpu
from dinov2.data.pretrain import (
    crop_sets_per_volume,
    make_pretrain_augmentation,
    make_pretrain_collate,
    make_pretrain_data_loader,
    make_pretrain_dataset,
)
import dinov2.distributed as distributed
from dinov2.fsdp import get_param_dtype
from dinov2.models.vision_transformer import DinoVisionTransformer3d
from dinov2.utils.config import apply_scaling_rules_to_cfg, get_cfg_from_args_3d


PIPELINES = ("standard", "gpu")

CPU_NOTE = (
    "CUDA is not used: a small ViT on the CPU stands in for the model, and what the gpu pipeline leaves to the "
    "device (augmentations, masks) runs on the CPU in the main process. Step and total times are CPU numbers "
    "and say nothing about a GPU."
)
DATA_ONLY_NOTE = "No model step: the loop only takes batches, which shows what the data loader can deliver."

# rounds of the data loader a run times when --iterations is not given
ROUNDS = 10


def _shapes(text):
    return [tuple(int(size) for size in shape.split("x")) for shape in text.split(",")]


def get_args_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    default_config = os.path.join(REPO_ROOT, "dinov2", "configs", "ssl3d_default_config.yaml")
    parser.add_argument("--config-file", default=default_config, metavar="FILE", help="as for train3d.py")
    parser.add_argument("--output-dir", required=True, help="directory of report.json and of generated volumes")
    parser.add_argument("--cache-dir", default=None, help="as for train3d.py")
    parser.add_argument(
        "--synthetic-volumes", type=int, default=0, metavar="N",
        help="generate N volumes in the output directory and use them instead of train.dataset_path",
    )
    parser.add_argument(
        "--synthetic-shapes", type=_shapes, default=[(512, 512, 128), (256, 256, 160)], metavar="HxWxD,...",
        help="shapes the generated volumes cycle through",
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--pipeline", choices=["both", *PIPELINES], default="both")
    parser.add_argument(
        "--num-workers", type=lambda text: [int(count) for count in text.split(",")], default=None, metavar="N,...",
        help="worker counts, one run each (default: train.num_workers)",
    )
    parser.add_argument(
        "--iterations", type=int,
        help="timed iterations per run, rounded up to whole rounds of the data loader, which are workers x crop sets "
        f"per volume iterations each (default: {ROUNDS} rounds, at least 20 iterations)",
    )
    parser.add_argument(
        "--warmup", type=int, help="untimed iterations (default: one round of the data loader, at least 3)",
    )
    parser.add_argument(
        "--worker-free-batches", type=int, default=2,
        help="training batches to profile without workers, rounded up to a whole number of crop-set groups",
    )
    parser.add_argument("--data-only", action="store_true", help="do not run a model step")
    parser.add_argument("opts", nargs=argparse.REMAINDER, default=None, help="config overrides, as for train3d.py")
    return parser


def make_synthetic_dataset(directory, n_volumes, shapes):
    """Write n_volumes int16 volumes (noise inside a constant margin) and their datalist; returns its path."""
    directory.mkdir(parents=True, exist_ok=True)
    datalist = []
    for i in range(n_volumes):
        shape = shapes[i % len(shapes)]
        path = directory / f"volume_{i:03d}_{'x'.join(str(size) for size in shape)}.nii"
        # a volume is determined by its name, so one that exists can be kept, and with it its cache entry
        if not path.exists():
            # the margin scales to the lowest value, which the cached foreground crop removes
            volume = np.full(shape, -1024, dtype=np.int16)
            inside = tuple(slice(size // 8, size - size // 8) for size in shape)
            volume[inside] = np.random.default_rng(i).integers(-120, 350, size=volume[inside].shape, dtype=np.int16)
            nib.save(nib.Nifti1Image(volume, np.diag([0.75, 0.75, 1.5, 1.0])), path)
        datalist.append({"image": str(path), "shape": list(shape), "spacing": [0.75, 0.75, 1.5]})
    datalist_path = directory / "datalist.json"
    datalist_path.write_text(json.dumps(datalist))
    return datalist_path


def make_config(args):
    """Training config for the arguments; generates the volumes they ask for."""
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.synthetic_volumes:
        datalist_path = make_synthetic_dataset(output_dir / "volumes", args.synthetic_volumes, args.synthetic_shapes)
        args.opts = args.opts + [f"train.dataset_path={datalist_path}"]
        if args.cache_dir is None:
            args.cache_dir = str(output_dir / "cache")
    return get_cfg_from_args_3d(args)


def pipeline_config(cfg, name):
    return OmegaConf.merge(cfg, {"train": {"gpu_augmentations": name == "gpu"}})


# The data setup is the one of do_train: both build it with dinov2/data/pretrain.py.


def inputs_dtype(cfg):
    """The dtype do_train casts the crops to."""
    return get_param_dtype(cfg.compute_precision.student.backbone)


def sample_transform_and_collate(cfg):
    """Transform applied to a cached volume and collate function of the pipeline cfg selects, as in do_train."""
    transform = make_pretrain_augmentation(cfg)
    collate = make_pretrain_collate(cfg, inputs_dtype(cfg))
    count = crop_sets_per_volume(cfg)
    if count > 1:
        return RepeatedAugmentation(transform, count), partial(collate_crop_sets, collate=collate, count=count)
    return transform, collate


def make_dataset(cfg, augment):
    """Dataset of do_train; without the augmentation it returns the cached volume."""
    return make_pretrain_dataset(cfg, augment=augment)


def make_loader(cfg, num_workers):
    """Data loader of do_train for the pipeline cfg selects, with the given number of workers."""
    cfg = OmegaConf.merge(cfg, {"train": {"num_workers": num_workers}})
    return make_pretrain_data_loader(cfg, inputs_dtype=inputs_dtype(cfg), seed=0)


def populate_cache(cfg, num_workers):
    """Build the cache entries that are missing, so that no timed iteration runs the cached transforms.

    Returns the number of volumes and the number of entries built.
    """
    dataset = make_dataset(cfg, augment=False)
    missing = []
    # a datalist written by tools/precache_3d.py names its cache files itself and has nothing to build
    if isinstance(dataset, PersistentDataset):
        if dataset.cache_dir is None:
            raise ValueError("the benchmark needs a cache: pass --cache-dir, as for train3d.py")
        cached = set(os.listdir(dataset.cache_dir))
        for index, item in enumerate(dataset.data):
            # the file name PersistentDataset looks up for this item
            if f"{dataset.hash_func(item).decode('utf-8')}{dataset.transform_hash}.pt" not in cached:
                missing.append(index)
    loader = make_data_loader(
        dataset=Subset(dataset, missing),
        batch_size=1,
        num_workers=min(num_workers, len(missing)),
        shuffle=False,
        sampler_type=None,
        drop_last=False,
        collate_fn=len,  # reading an entry builds it; the volume itself is not needed here
    )
    for _ in loader:
        pass
    return len(dataset), len(missing)


def _clocks():
    """Wall clock and CPU time of this process, in seconds."""
    return np.array([time.perf_counter(), time.process_time()])


@contextmanager
def record_resizes():
    """Time the interpolate calls of RandomResizedCrop3d and count the voxels entering and leaving them."""
    record = {"seconds": np.zeros(2), "calls": 0, "voxels_in": 0, "voxels_out": 0}
    interpolate = augmentations.interpolate

    def timed_interpolate(crop, *args, **kwargs):
        start = _clocks()
        resized = interpolate(crop, *args, **kwargs)
        record["seconds"] += _clocks() - start
        record["calls"] += 1
        record["voxels_in"] += crop.numel()
        record["voxels_out"] += resized.numel()
        return resized

    augmentations.interpolate = timed_interpolate
    try:
        yield record
    finally:
        augmentations.interpolate = interpolate


def time_worker_free(cfg, n_batches):
    """Time in the main process what the workers do for a sample: cache read, transform, resizes and collate."""
    volumes = make_dataset(cfg, augment=False)
    sample_transform, collate_fn = sample_transform_and_collate(cfg)
    batch_size = cfg.train.batch_size_per_gpu
    count = crop_sets_per_volume(cfg)
    n_volumes = math.ceil(n_batches / count) * batch_size
    n_samples = n_volumes * count
    order = torch.randperm(len(volumes), generator=torch.Generator().manual_seed(0)).tolist()
    seconds = {stage: np.zeros(2) for stage in ("read", "transform", "resize", "collate")}
    volume_voxels = 0

    n_threads = torch.get_num_threads()
    torch.set_num_threads(1)  # as in a worker, see _worker_init_fn
    try:
        with record_resizes() as resizes:
            samples = []
            for i in range(n_volumes):
                start = _clocks()
                volume = volumes[order[i % len(order)]]
                read = _clocks()
                samples.append(sample_transform(volume))
                transformed = _clocks()
                seconds["read"] += read - start
                seconds["transform"] += transformed - read
                volume_voxels += volume.numel()
                if len(samples) == batch_size:
                    collate_fn(samples)
                    seconds["collate"] += _clocks() - transformed
                    samples = []
    finally:
        torch.set_num_threads(n_threads)

    n_crops = 2 + cfg.crops.local_crops_number
    if resizes["calls"] != n_samples * n_crops:
        raise RuntimeError(
            f"timed {resizes['calls']} resizes in {n_samples} samples of {n_crops} crops: "
            "record_resizes no longer sees the resizes of RandomResizedCrop3d"
        )
    seconds["resize"] = resizes["seconds"]
    seconds["data_wait"] = seconds["read"] + seconds["transform"] + seconds["collate"]
    wall_ms, cpu_ms = ({stage: 1000 * value[i] / n_samples for stage, value in seconds.items()} for i in (0, 1))
    return {
        "volumes_read": n_volumes,
        "samples": n_samples,
        "per_sample_ms": wall_ms,
        "per_sample_cpu_ms": cpu_ms,
        "resize_fraction_of_data_wait": wall_ms["resize"] / wall_ms["data_wait"],
        "resizes_per_sample": n_crops,
        "voxels_per_sample": {
            "volume": volume_voxels / n_samples,
            "resize_in": resizes["voxels_in"] / n_samples,
            "resize_out": resizes["voxels_out"] / n_samples,
        },
    }


class StandInStep:
    """Model step for a machine without CUDA, where SSLMetaArch.forward_backward cannot run.

    Does on the CPU what the gpu pipeline leaves to the device, then a forward and a backward pass of a small
    ViT over the global and the local crops and an optimizer step.
    """

    description = "stand-in ViT on the CPU (embed_dim 64, depth 2)"

    def __init__(self, cfg):
        self.cfg = cfg
        self.gpu_aug = GPUDataAugmentationDINO3d() if cfg.train.gpu_augmentations else None
        self.backbone = DinoVisionTransformer3d(
            img_size=cfg.crops.global_crops_size, patch_size=cfg.student.patch_size, embed_dim=64, depth=2, num_heads=4
        )
        self.backbone.train()
        self.optimizer = torch.optim.AdamW(self.backbone.parameters())

    def __call__(self, data, iteration):
        cfg = self.cfg
        global_crops = data["collated_global_crops"]
        local_crops = data["collated_local_crops"]
        if self.gpu_aug is not None:
            global_crops, local_crops = self.gpu_aug(global_crops, local_crops)
        if "collated_masks" in data:
            masks = data["collated_masks"]
        else:
            masks = generate_masks_gpu(
                batch_size=global_crops.shape[0],
                n_tokens=(cfg.crops.global_crops_size // cfg.student.patch_size) ** 3,
                mask_ratio_tuple=tuple(cfg.ibot.mask_ratio_min_max),
                mask_probability=cfg.ibot.mask_sample_probability,
                device=global_crops.device,
            )["collated_masks"]

        # convolutions are not implemented for half precision on the CPU
        global_output = self.backbone(global_crops.float(), masks=masks, is_training=True)
        local_output = self.backbone(local_crops.float(), is_training=True)
        loss = global_output["x_norm_patchtokens"].square().mean() + local_output["x_norm_clstoken"].square().mean()
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()


class TrainingStep:
    """The body of the loop of do_train on the model of the config; needs CUDA and xFormers."""

    def __init__(self, cfg):
        # importing the trainer also sets the cudnn and TF32 switches training runs with
        from dinov2.train import train3d
        from dinov2.train.ssl_meta_arch import SSLMetaArch

        self.cfg = cfg
        self.description = f"SSLMetaArch ({cfg.student.arch})"
        self.model = SSLMetaArch(cfg).to(torch.device("cuda"))
        self.model.prepare_for_distributed_training()
        self.model.train()
        self.optimizer = train3d.build_optimizer(cfg, self.model.get_params_groups())
        self.schedules = train3d.build_schedulers(cfg)
        self.apply_optim_scheduler = train3d.apply_optim_scheduler

    def __call__(self, data, iteration):
        cfg, model, optimizer = self.cfg, self.model, self.optimizer
        fp16_scaler = model.fp16_scaler

        # apply schedules
        lr, wd, mom, teacher_temp, last_layer_lr = (schedule[iteration] for schedule in self.schedules)
        self.apply_optim_scheduler(optimizer, lr, wd, last_layer_lr)

        # compute losses
        optimizer.zero_grad(set_to_none=True)
        loss_dict = model.forward_backward(data, teacher_temp=teacher_temp)

        # do_train reads the losses every iteration, before the update, which waits for the device
        losses = torch.stack([loss.detach().float() for loss in loss_dict.values()]).tolist()
        if not math.isfinite(sum(losses)):
            raise RuntimeError(f"non-finite loss in iteration {iteration}")

        # clip gradients
        if fp16_scaler is not None:
            if cfg.optim.clip_grad:
                fp16_scaler.unscale_(optimizer)
                for v in model.student.values():
                    v.clip_grad_norm_(cfg.optim.clip_grad)
            fp16_scaler.step(optimizer)
            fp16_scaler.update()
        else:
            if cfg.optim.clip_grad:
                for v in model.student.values():
                    v.clip_grad_norm_(cfg.optim.clip_grad)
            optimizer.step()

        # perform teacher EMA update
        model.update_teacher(mom)
        torch.cuda.synchronize()


def _status_mb(pid, field):
    """A memory field of /proc/<pid>/status (VmRSS: resident now, VmHWM: its peak) in MB, None if unavailable."""
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith(field + ":"):
                    return int(line.split()[1]) / 1024  # the kernel reports kB
    except OSError:
        pass
    return None


def _restart_peak_rss():
    """Make VmHWM of this process count from now on, so that every run reports its own peak."""
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
    except OSError:
        pass  # the peak then covers the process since its start


def _summary(values):
    ordered = sorted(values)
    return {
        "mean": statistics.fmean(ordered),
        "median": statistics.median(ordered),
        "p90": ordered[math.ceil(0.9 * len(ordered)) - 1],
        "max": ordered[-1],
    }


def loader_round(cfg, num_workers):
    """Number of training batches in a round of the data loader, in which every worker delivers a batch of volumes."""
    return max(1, num_workers) * crop_sets_per_volume(cfg)


def timed_iterations(asked, round_size):
    """Timed iterations of a run: those asked for, or ROUNDS rounds and at least 20, as whole rounds."""
    if asked is None:
        asked = max(20, ROUNDS * round_size)
    return math.ceil(asked / round_size) * round_size


def run_loop(cfg, num_workers, step, iterations, warmup):
    """Run warmup + iterations training iterations on a new data loader and return what was measured.

    The timed iterations are rounded up to a whole number of rounds of the data loader. Workers that each finish a
    batch of volumes at about the same time give the loop the training batches of a round without waiting and then
    make it wait for the next round: every wait is then timed once per round, wherever in a round the timed
    iterations start. Without a number of iterations the run times ROUNDS rounds, which evens out rounds of
    unequal length.
    """
    round_size = loader_round(cfg, num_workers)
    iterations = timed_iterations(iterations, round_size)
    if warmup is None:
        # the first round has the start of the workers in it
        warmup = max(3, round_size)
    loader = make_loader(cfg, num_workers)
    on_cuda = isinstance(step, TrainingStep)
    if on_cuda:
        torch.cuda.reset_peak_memory_stats()
    _restart_peak_rss()
    main_rss_before = _status_mb(os.getpid(), "VmRSS")
    other_children = multiprocessing.active_children()

    start = time.perf_counter()
    batches = iter(loader)
    wait_ms, step_ms = [], []
    for iteration in range(warmup + iterations):
        asked = time.perf_counter()
        data = next(batches)
        received = done = time.perf_counter()
        if step is not None:
            step(data, iteration)
            done = time.perf_counter()
        if iteration == 0:
            first_batch_s = received - start
            # OneBatchAtATime starts its underlying DataLoader on the first next().
            workers = [child for child in multiprocessing.active_children() if child not in other_children]
        if iteration >= warmup:
            wait_ms.append(1000 * (received - asked))
            step_ms.append(1000 * (done - received))

    total_ms = [wait + step for wait, step in zip(wait_ms, step_ms)]
    result = {
        "num_workers": num_workers,
        "warmup": warmup,
        "iterations": iterations,
        "loader_round": round_size,
        "first_batch_s": first_batch_s,
        "data_wait_ms": _summary(wait_ms),
        "step_ms": _summary(step_ms) if step is not None else None,
        "total_ms": _summary(total_ms),
        "data_wait_fraction": sum(wait_ms) / sum(total_ms),
        "samples_per_s": 1000 * cfg.train.batch_size_per_gpu * iterations / sum(total_ms),
        "main_rss_before_mb": main_rss_before,
        "main_peak_rss_mb": _status_mb(os.getpid(), "VmHWM"),
        "worker_peak_rss_mb": [_status_mb(worker.pid, "VmHWM") for worker in workers],
        "cuda_peak_allocated_mb": torch.cuda.max_memory_allocated() / 2**20 if on_cuda else None,
    }
    # MONAI keeps the error of an image reader that is not installed in a reference cycle with the frames of the
    # calls that built the transforms, and one of these frames holds the loader. Until that cycle is collected
    # the del below would not stop the workers: they would run on into the next measurement, and the garbage
    # collector would stop them somewhere in it, which takes 5 seconds per worker.
    gc.collect()
    del data, batches, loader  # stops the workers
    return result


def benchmark(args):
    cfg = make_config(args)
    use_cuda = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
    worker_counts = args.num_workers or [cfg.train.num_workers]
    if use_cuda and not args.data_only:
        # as setup_3d does for training: the FSDP wrappers of the model need the process group
        if not distributed.is_enabled():
            distributed.enable(overwrite=True)
        apply_scaling_rules_to_cfg(cfg)

    n_volumes, n_built = populate_cache(cfg, max(worker_counts))
    report = {
        "device": "cuda" if use_cuda else "cpu",
        "model": "none",
        "notes": [DATA_ONLY_NOTE] if args.data_only else ([] if use_cuda else [CPU_NOTE]),
        "environment": {
            "torch": torch.__version__,
            "cuda_device": torch.cuda.get_device_name() if use_cuda else None,
            "cpu_count": os.cpu_count(),
            "torch_threads": torch.get_num_threads(),
            # what else runs on the machine decides how much the CPU side of these numbers is worth
            "load_average": os.getloadavg()[0],
        },
        "config": {
            "config_file": args.config_file,
            "dataset_path": cfg.train.dataset_path,
            "batch_size": cfg.train.batch_size_per_gpu,
            "crop_sets_per_volume": crop_sets_per_volume(cfg),
            "global_crops_size": cfg.crops.global_crops_size,
            "local_crops_size": cfg.crops.local_crops_size,
            "local_crops_number": cfg.crops.local_crops_number,
            "inputs_dtype": str(inputs_dtype(cfg)),
            "warmup": args.warmup,
            "iterations": args.iterations,
        },
        "cache": {"directory": cfg.train.cache_dir, "volumes": n_volumes, "built": n_built},
        "pipelines": {},
    }

    for name in PIPELINES if args.pipeline == "both" else [args.pipeline]:
        pipeline_cfg = pipeline_config(cfg, name)
        worker_free = time_worker_free(pipeline_cfg, args.worker_free_batches)
        step = None
        if not args.data_only:
            step = TrainingStep(pipeline_cfg) if use_cuda else StandInStep(pipeline_cfg)
            report["model"] = step.description
        runs = [run_loop(pipeline_cfg, n, step, args.iterations, args.warmup) for n in worker_counts]
        report["pipelines"][name] = {"worker_free": worker_free, "runs": runs}

        # release the model before the one of the next pipeline is built
        del step
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()
    return report


def print_report(report):
    config, cache, environment = report["config"], report["cache"], report["environment"]
    print(f"device: {report['device']}    model: {report['model']}")
    print(f"{environment['cpu_count']} CPUs, load average {environment['load_average']:.1f} before the benchmark")
    for note in report["notes"]:
        print(f"NOTE: {note}")
    print(f"cache: {cache['volumes']} volumes, {cache['built']} built now, in {cache['directory'] or 'the datalist'}")
    print(
        f"batch: {config['batch_size']} volumes, each with 2 crops of {config['global_crops_size']}^3 and "
        f"{config['local_crops_number']} of {config['local_crops_size']}^3 voxels"
    )
    for name, pipeline in report["pipelines"].items():
        worker_free = pipeline["worker_free"]
        wall, cpu = worker_free["per_sample_ms"], worker_free["per_sample_cpu_ms"]
        voxels = {key: value / 1e6 for key, value in worker_free["voxels_per_sample"].items()}
        print(f"\n{name} pipeline, one sample without workers (ms of wall clock / of CPU time):")
        print(
            f"  read {wall['read']:.1f} / {cpu['read']:.1f}   transform {wall['transform']:.1f} / "
            f"{cpu['transform']:.1f}, of which {worker_free['resizes_per_sample']} resizes {wall['resize']:.1f} / "
            f"{cpu['resize']:.1f}   collate {wall['collate']:.1f} / {cpu['collate']:.1f}   "
            f"data wait {wall['data_wait']:.1f} / {cpu['data_wait']:.1f}"
        )
        print(
            f"  the resizes are {worker_free['resize_fraction_of_data_wait']:.0%} of the data wait; they read "
            f"{voxels['resize_in']:.2f}M voxels and return {voxels['resize_out']:.2f}M per sample. "
            f"Cache reads average {voxels['volume']:.2f}M voxels per sample."
        )
        print(
            "  workers  warmup  timed  wait ms: mean  median     p90   step ms  total ms  wait/total  samples/s"
            "  first batch s  RSS MB: main  worker max  CUDA MB"
        )
        for run in pipeline["runs"]:
            wait = run["data_wait_ms"]
            cells = {
                "step": run["step_ms"] and run["step_ms"]["mean"],
                "main": run["main_peak_rss_mb"],
                "worker": max((rss for rss in run["worker_peak_rss_mb"] if rss is not None), default=None),
                "cuda": run["cuda_peak_allocated_mb"],
            }
            cells = {key: "-" if value is None else f"{value:.0f}" for key, value in cells.items()}
            print(
                f"  {run['num_workers']:7d} {run['warmup']:7d} {run['iterations']:6d} "
                f"{wait['mean']:14.0f} {wait['median']:7.0f} {wait['p90']:7.0f} "
                f"{cells['step']:>9s} {run['total_ms']['mean']:9.0f} {run['data_wait_fraction']:11.0%} "
                f"{run['samples_per_s']:10.2f} {run['first_batch_s']:14.1f} {cells['main']:>13s} "
                f"{cells['worker']:>11s} {cells['cuda']:>8s}"
            )
        asked = config["iterations"]
        if asked is not None and any(run["iterations"] != asked for run in pipeline["runs"]):
            print(
                f"  timed iterations: {asked} were asked for, rounded up to whole rounds of the data loader "
                "(workers x crop sets per volume)"
            )
        if any(run["iterations"] < ROUNDS * run["loader_round"] for run in pipeline["runs"]):
            print(
                f"  fewer than {ROUNDS} rounds of the data loader were timed: samples/s can be far from what the "
                "loader keeps up when its batches take unequal times"
            )


def main(argv=None):
    args = get_args_parser().parse_args(argv)
    report = benchmark(args)
    report_path = os.path.join(args.output_dir, "report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print_report(report)
    print(f"\nreport written to {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
