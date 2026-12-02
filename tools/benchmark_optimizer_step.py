#!/usr/bin/env python3
"""Time AdamW.step() on the parameter groups of a 3DINO pretraining configuration.

torch 2.0.0 has three implementations of the same update:
  for-loop  one parameter tensor at a time (foreach=False); for reference
  foreach   one batched call per operation and parameter group; what pretraining uses (optim.adamw_fused=false)
  fused     one CUDA kernel call per parameter group (optim.adamw_fused=true)

The model is built from the configuration as for training (SSLMetaArch, without FSDP), the student parameters
get fixed random gradients, and only optimizer.step() is timed, with the device synchronized before and after
each step. Under FSDP every rank updates only its shard of these tensors; here one process updates all of them.

The fused kernel needs the parameters on a CUDA device and is reported as skipped elsewhere. --tiny swaps in a
model small enough for a CPU, to check that the tool runs: those timings say nothing about training.

Examples:
    python tools/benchmark_optimizer_step.py
    python tools/benchmark_optimizer_step.py --config-file dinov2/configs/train/vit3d_highres.yaml --steps 100
    python tools/benchmark_optimizer_step.py --tiny --device cpu
"""

from __future__ import annotations

import argparse
from functools import partial
import os
import statistics
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from omegaconf import OmegaConf
import torch

from dinov2.configs import dinov2_default_config_3d
from dinov2.layers import MemEffAttention, NestedTensorBlock as Block
from dinov2.models import vision_transformer as vits
from dinov2.train.ssl_meta_arch import SSLMetaArch
from dinov2.train.train3d import apply_optim_scheduler, build_optimizer

# implementation -> how it is selected
VARIANTS = {
    "for-loop": "foreach=False, reference",
    "foreach": "optim.adamw_fused=false",
    "fused": "optim.adamw_fused=true",
}

TINY_OPTS = [
    "student.arch=vit_tiny_3d",
    "dino.head_n_prototypes=64",
    "dino.head_hidden_dim=32",
    "dino.head_bottleneck_dim=16",
    "ibot.head_n_prototypes=64",
    "ibot.head_hidden_dim=32",
    "ibot.head_bottleneck_dim=16",
]


def vit_tiny_3d(patch_size=16, **kwargs):
    """Not a training architecture: four narrow blocks, so that this tool can be tried without a GPU."""
    return vits.DinoVisionTransformer3d(
        patch_size=patch_size,
        embed_dim=32,
        depth=4,
        num_heads=2,
        mlp_ratio=2,
        block_fn=partial(Block, attn_class=MemEffAttention),
        **kwargs,
    )


def load_config(config_file="", opts=(), tiny=False):
    """The default configuration, then the file, then "PATH.KEY=VALUE" overrides, merged as for training."""
    cfg = OmegaConf.create(dinov2_default_config_3d)
    if config_file:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(config_file))
    if tiny:
        vits.vit_tiny_3d = vit_tiny_3d  # build_model() looks the architecture up by name in that module
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(TINY_OPTS))
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(opts)))
    # the values of the weights do not matter for the timing
    cfg.student.pretrained_weights = cfg.student.full_pretrained_weights = ""
    return cfg


def build_model(cfg, device):
    """SSLMetaArch as in training. The optimizer only gets the student, so only the student is moved."""
    model = SSLMetaArch(cfg)
    model.student.to(device)
    return model


def build_variant(name, cfg, model):
    """The optimizer of one implementation, on the parameter groups do_train() passes to build_optimizer()."""
    params_groups = model.get_params_groups()
    if name == "for-loop":
        params_groups = [{**group, "foreach": False} for group in params_groups]
    cfg = OmegaConf.merge(cfg, {"optim": {"adamw_fused": name == "fused"}})
    optimizer = build_optimizer(cfg, params_groups)
    # per-group learning rate and weight decay, as the schedules set them at every iteration
    apply_optim_scheduler(optimizer, cfg.optim.base_lr, cfg.optim.weight_decay, cfg.optim.base_lr)
    return optimizer


def time_steps(optimizer, device, steps, warmup):
    """Seconds of each optimizer.step() after the first `warmup` ones, which also allocate the optimizer state."""
    seconds = []
    for _ in range(warmup + steps):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds.append(time.perf_counter() - start)
    return seconds[warmup:]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config-file", default="", metavar="FILE", help="training config, merged over the default")
    parser.add_argument("--tiny", action="store_true", help="time a tiny stand-in model (to try the tool on a CPU)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=50, help="timed steps per implementation")
    parser.add_argument("--warmup", type=int, default=5, help="steps before the timed ones")
    parser.add_argument("opts", nargs=argparse.REMAINDER, help='config overrides: "PATH.KEY=VALUE" pairs')
    args = parser.parse_args(argv)

    device = torch.device(args.device)
    cfg = load_config(args.config_file, args.opts, args.tiny)
    torch.manual_seed(0)
    model = build_model(cfg, device)
    params_groups = model.get_params_groups()
    params = [p for group in params_groups for p in group["params"]]
    for p in params:
        p.grad = torch.randn_like(p)

    results = {
        "device": str(device),
        "param_groups": len(params_groups),
        "tensors": len(params),
        "elements": sum(p.numel() for p in params),
        "step_seconds": {},
        "skipped": {},
    }
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    print(
        f"AdamW.step() on {hardware}, torch {torch.__version__}: {results['tensors']} tensors with "
        f"{results['elements'] / 1e6:.2f} M elements in {results['param_groups']} parameter groups; "
        f"{args.steps} timed steps per implementation, {args.warmup} before them"
    )
    print(f"{'implementation':36s}{'median ms':>12s}{'min ms':>12s}")
    for name, selected_by in VARIANTS.items():
        label = f"{name} ({selected_by})"
        if name == "fused" and device.type != "cuda":
            results["skipped"][name] = f"the fused kernel needs the parameters on a CUDA device, not on {device}"
            print(f"{label:36s}skipped: {results['skipped'][name]}")
            continue
        seconds = time_steps(build_variant(name, cfg, model), device, args.steps, args.warmup)
        results["step_seconds"][name] = seconds
        print(f"{label:36s}{statistics.median(seconds) * 1e3:12.3f}{min(seconds) * 1e3:12.3f}")
    return results


if __name__ == "__main__":
    main()
