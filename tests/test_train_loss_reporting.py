"""Tests for the loss reporting and the non-finite loss check of the pretraining loop (train3d.do_train)."""

from __future__ import annotations

import contextlib
import logging
import multiprocessing
import os
import sys
import traceback

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import pytest
import torch
from fvcore.common.checkpoint import Checkpointer
from omegaconf import OmegaConf
from torch import nn

import dinov2.distributed as distributed
import dinov2.train.train3d as train3d
from dinov2.configs import dinov2_default_config_3d
from dinov2.logging import MetricLogger

N_ITER = 6
LOSS_KEYS = ("dino_local_crops_loss", "dino_global_crops_loss", "koleo_loss", "ibot_loss")
FP32_LOSS_KEYS = tuple(k for k in LOSS_KEYS if k != "koleo_loss")
# Tensor methods that read a tensor from the host: on a GPU tensor each of them waits for the GPU
HOST_READS = ("item", "tolist", "cpu", "numpy", "__bool__", "__float__", "__int__", "__index__")
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"))]


class LossTensor(torch.Tensor):
    """Marks the loss tensors handed to do_train(): every tensor computed from them keeps the mark."""


@contextlib.contextmanager
def spy_on_host_reads(tag):
    """Record, as (tag(), method), the host reads of loss tensors and those of any other GPU tensor.

    A CPU tensor does not tell where it would live in a real run, hence the LossTensor mark: the same
    count then works on CPU and on CUDA.
    """
    loss_reads, other_gpu_reads, in_read = [], [], []

    def recording(name, method):
        def wrapper(self, *args, **kwargs):
            # The call of a LossTensor method comes back here through __torch_function__: count it once
            if not in_read:
                if isinstance(self, LossTensor):
                    loss_reads.append((tag(), name))
                elif self.is_cuda:
                    other_gpu_reads.append((tag(), name))
            in_read.append(name)
            try:
                return method(self, *args, **kwargs)
            finally:
                in_read.pop()

        return wrapper

    with pytest.MonkeyPatch.context() as mp:
        for name in HOST_READS:
            mp.setattr(torch.Tensor, name, recording(name, getattr(torch.Tensor, name)))
        yield loss_reads, other_gpu_reads


class _Linear(nn.Linear):
    """nn.Linear with the clip_grad_norm_ method do_train() calls on the FSDP-wrapped student modules."""

    def clip_grad_norm_(self, max_norm):
        return nn.utils.clip_grad_norm_(self.parameters(), max_norm)


class _GradScaler(torch.cuda.amp.GradScaler):
    """GradScaler that counts its update() calls: do_train() makes one after each optimizer step it attempts."""

    n_updates = 0

    def update(self, new_scale=None):
        self.n_updates += 1
        super().update(new_scale)


class TinySSLModel(nn.Module):
    """Stand-in for SSLMetaArch: the interface do_train() uses, a few weights, the four loss terms.

    ``bad_step`` makes one loss term of that iteration ``bad_value``, as a diverging forward pass would,
    so the gradients of that iteration are not finite either.
    """

    def __init__(self, device, grad_scaler, bad_step, bad_value):
        super().__init__()
        self.device = device
        self.bad_step, self.bad_value = bad_step, bad_value
        # torch only enables the GradScaler on CUDA: on CPU it passes everything through, which still takes
        # do_train() through its scaler branch
        self.fp16_scaler = _GradScaler(enabled=device.type == "cuda") if grad_scaler else None
        self.student = nn.ModuleDict({"backbone": _Linear(8, 8), "dino_head": _Linear(8, 4)})
        self.teacher = nn.ModuleDict({"backbone": _Linear(8, 8), "dino_head": _Linear(8, 4)})
        self.teacher.requires_grad_(False)
        self.to(device)
        self.n_forward = 0
        self.n_teacher_updates = 0
        self.weights_before_step = None
        self.reference = []

    def forward_backward(self, images, teacher_temp):
        step = self.n_forward
        self.n_forward += 1
        self.weights_before_step = {k: v.clone() for k, v in self.state_dict().items()}

        x = images["collated_global_crops"].to(self.device, torch.float32).flatten(1)
        feats = self.student["backbone"](x)
        logits = self.student["dino_head"](feats)
        with torch.no_grad():
            target = self.teacher["dino_head"](self.teacher["backbone"](x))
        losses = {
            "dino_local_crops_loss": (logits - target).pow(2).mean(),
            "dino_global_crops_loss": logits.abs().mean(),
            "koleo_loss": feats.pow(2).mean(),
            "ibot_loss": (logits - target).abs().mean() / teacher_temp,
        }
        if step == self.bad_step:
            losses["dino_global_crops_loss"] = losses["dino_global_crops_loss"] * self.bad_value

        total = sum(losses.values())
        (total if self.fp16_scaler is None else self.fp16_scaler.scale(total)).backward()
        # Reported in half precision: the real KoLeo term keeps the dtype of the backbone features, fp16 by default
        losses["koleo_loss"] = losses["koleo_loss"].half()

        # The reporting of the original loop, on copies: one all_reduce() per loss here, and its
        # v.item() / world_size after the run, so that this bookkeeping reads nothing from the GPU meanwhile
        reference = {k: v.detach().clone() for k, v in losses.items()}
        if distributed.get_global_size() > 1:
            for v in reference.values():
                torch.distributed.all_reduce(v)
        self.reference.append(reference)

        return {k: v.as_subclass(LossTensor) for k, v in losses.items()}

    def update_teacher(self, m):
        self.n_teacher_updates += 1
        with torch.no_grad():
            for ps, pt in zip(self.student.parameters(), self.teacher.parameters()):
                pt.mul_(m).add_(ps, alpha=1 - m)

    def get_params_groups(self):
        multipliers = {"lr_multiplier": 1.0, "wd_multiplier": 1.0}
        return [
            {"params": list(m.parameters()), "is_last_layer": k == "dino_head", **multipliers}
            for k, m in self.student.items()
        ]


class _Messages(logging.Handler):
    def __init__(self):
        super().__init__()
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def run_loop(output_dir, device="cpu", grad_scaler=False, bad_step=None, bad_value=float("nan"), seed=0):
    """Run the real do_train() around the stand-in model and report what happened as plain Python data."""
    cfg = OmegaConf.create(dinov2_default_config_3d)
    cfg.train.output_dir = str(output_dir)
    cfg.train.cache_dir = None
    cfg.train.OFFICIAL_EPOCH_LENGTH = N_ITER
    cfg.optim.epochs = 1
    cfg.optim.warmup_epochs = 0
    cfg.optim.freeze_last_layer_epochs = 0
    cfg.optim.lr = 1e-2
    cfg.evaluation.eval_period_iterations = 0  # no teacher export: it is not part of what is tested here
    os.makedirs(cfg.train.output_dir, exist_ok=True)

    torch.manual_seed(seed)
    model = TinySSLModel(torch.device(device), grad_scaler, bad_step, bad_value)
    batches = [{"collated_global_crops": torch.randn(4, 2, 2, 2)} for _ in range(N_ITER)]
    logged, optimizers = [], []

    class RecordingMetricLogger(MetricLogger):
        def update(self, **kwargs):
            if "total_loss" in kwargs:
                logged.append(kwargs)
            super().update(**kwargs)

    build_optimizer = train3d.build_optimizer

    def recording_build_optimizer(*args, **kwargs):
        optimizers.append(build_optimizer(*args, **kwargs))
        return optimizers[-1]

    log, handler = logging.getLogger("dinov2"), _Messages()
    level = log.level
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    try:
        with pytest.MonkeyPatch.context() as mp, spy_on_host_reads(lambda: model.n_forward - 1) as reads:
            # In-memory batches instead of a dataset, and the plain checkpointer: the model is not FSDP-wrapped
            mp.setattr(train3d, "make_pretrain_data_loader", lambda *args, **kwargs: batches)
            mp.setattr(train3d, "FSDPCheckpointer", Checkpointer)
            mp.setattr(train3d, "MetricLogger", RecordingMetricLogger)
            mp.setattr(train3d, "build_optimizer", recording_build_optimizer)
            try:
                train3d.do_train(cfg, model, resume=False)
                stopped = False
            except AssertionError:
                stopped = True
    finally:
        log.removeHandler(handler)
        log.setLevel(level)

    (optimizer,) = optimizers
    scaler, world_size = model.fp16_scaler, distributed.get_global_size()
    return {
        "stopped": stopped,
        "messages": handler.messages,
        "n_forward": model.n_forward,
        "n_teacher_updates": model.n_teacher_updates,
        "weights_untouched": all(torch.equal(v, model.weights_before_step[k]) for k, v in model.state_dict().items()),
        "weights_finite": all(bool(torch.isfinite(v).all()) for v in model.state_dict().values()),
        "optimizer_steps": sorted({int(state["step"]) for state in optimizer.state.values()}),
        "optimizer_finite": all(
            bool(torch.isfinite(v).all()) for state in optimizer.state.values() for v in state.values()
        ),
        "n_scaler_updates": None if scaler is None else scaler.n_updates,
        "final_checkpoint": os.path.exists(os.path.join(cfg.train.output_dir, "model_final.pth")),
        "logged": logged,
        "reference": [{k: v.item() / world_size for k, v in step.items()} for step in model.reference],
        "loss_reads": reads[0],
        "other_gpu_reads": reads[1],
    }


def check_logged(run, n_steps, exact_keys=LOSS_KEYS):
    assert len(run["logged"]) == n_steps
    for logged, reference in zip(run["logged"], run["reference"]):
        assert set(logged) == {"total_loss", *LOSS_KEYS}
        for key in LOSS_KEYS:
            # 2e-3: half precision keeps three significant digits, see the test with several processes
            assert logged[key] == (reference[key] if key in exact_keys else pytest.approx(reference[key], rel=2e-3))
        assert logged["total_loss"] == sum(logged[key] for key in LOSS_KEYS)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("grad_scaler", [False, True])
def test_logged_losses_are_the_per_step_item_values(tmp_path, device, grad_scaler):
    run = run_loop(tmp_path, device, grad_scaler)

    assert not run["stopped"] and run["n_forward"] == N_ITER
    check_logged(run, N_ITER)
    assert run["final_checkpoint"]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("grad_scaler", [False, True])
def test_one_host_read_of_the_losses_per_iteration(tmp_path, device, grad_scaler):
    run = run_loop(tmp_path, device, grad_scaler)

    assert [step for step, _ in run["loss_reads"]] == list(range(N_ITER))
    if not grad_scaler:  # an enabled GradScaler reads its own inf flag from the GPU in step()
        assert run["other_gpu_reads"] == []


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("grad_scaler", [False, True])
@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("bad_step", [0, 3, N_ITER - 1])
def test_non_finite_loss_stops_at_its_step_before_the_update(tmp_path, device, grad_scaler, bad_value, bad_step):
    run = run_loop(tmp_path, device, grad_scaler, bad_step=bad_step, bad_value=bad_value)

    assert run["stopped"]
    assert run["n_forward"] == bad_step + 1  # at the iteration of the bad loss, not one later
    # The student, the EMA teacher and the optimizer are as the last good iteration left them
    assert run["weights_untouched"] and run["weights_finite"]
    assert run["n_teacher_updates"] == bad_step
    assert run["optimizer_steps"] == ([bad_step] if bad_step else []) and run["optimizer_finite"]
    assert run["n_scaler_updates"] in (None, bad_step)
    # Nothing is logged for the bad iteration and, when it is the last one, no final checkpoint is written
    check_logged(run, bad_step)
    assert not run["final_checkpoint"]
    assert [step for step, _ in run["loss_reads"]] == list(range(bad_step + 1))
    assert any("NaN detected" in m and f"iteration {bad_step}" in m for m in run["messages"])


def _rank_main(rank, world_size, tmp_dir, bad_step, queue):
    try:
        torch.set_num_threads(1)
        init_method = "file://" + os.path.join(tmp_dir, "rendezvous")
        torch.distributed.init_process_group("gloo", init_method=init_method, rank=rank, world_size=world_size)
        # Every rank has its own data, and only the last one diverges
        bad_step = bad_step if rank == world_size - 1 else None
        queue.put((rank, run_loop(os.path.join(tmp_dir, f"rank{rank}"), bad_step=bad_step, seed=rank)))
    except Exception:
        queue.put((rank, traceback.format_exc()))


def test_three_ranks_log_the_mean_and_stop_together(tmp_path):
    """Three processes and not two: with a world size that is not a power of two, a float32 division on the
    device does not give the v.item() / world_size of the per-loss reporting."""
    world_size, bad_step = 3, 3
    # Like spawn, forkserver starts the ranks from a clean process, but they share the imports that take
    # most of their start-up time
    ctx = multiprocessing.get_context("forkserver")
    ctx.set_forkserver_preload(["torch", "monai.transforms"])
    queue = ctx.Queue()
    ranks = [
        ctx.Process(target=_rank_main, args=(rank, world_size, str(tmp_path), bad_step, queue), daemon=True)
        for rank in range(world_size)
    ]
    for process in ranks:
        process.start()
    runs = {}
    try:
        for _ in ranks:
            rank, run = queue.get(timeout=120)
            assert isinstance(run, dict), run  # a rank that failed sends its traceback
            runs[rank] = run
    finally:
        for process in ranks:
            process.kill()
            process.join()

    for run in runs.values():
        # The mean over the ranks is not finite on any of them: all stop, including those with finite losses
        assert run["stopped"] and run["n_forward"] == bad_step + 1
        assert run["weights_untouched"] and run["weights_finite"]
        assert run["n_teacher_updates"] == bad_step and run["optimizer_steps"] == [bad_step]
        # The half precision term is the one difference with the per-loss all_reduce(): the stacked vector is
        # summed in float32, so the sum of that term over the ranks is no longer rounded to half precision
        check_logged(run, bad_step, exact_keys=FP32_LOSS_KEYS)
        assert [step for step, _ in run["loss_reads"]] == list(range(bad_step + 1))
        assert run["logged"] == runs[0]["logged"]
