"""Tests for the opt-in fused AdamW (optim.adamw_fused) and tools/benchmark_optimizer_step.py."""

from __future__ import annotations

import io
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import pytest
import torch

from dinov2.configs import dinov2_default_config_3d
from dinov2.fsdp import ShardedGradScaler
from dinov2.train.train3d import FusedAdamW, apply_optim_scheduler, build_optimizer
from tools.benchmark_optimizer_step import build_model, load_config, main as benchmark_main

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _tiny_model(device="cpu", fused=False, copy_of=None):
    """Configuration and SSLMetaArch of the benchmark tool's tiny model.

    Its get_params_groups() is what do_train() passes to build_optimizer(). `copy_of` gives the new model the
    parameter values of an existing one (the weight-normalized heads rule out copy.deepcopy()).
    """
    torch.manual_seed(0)
    cfg = load_config(tiny=True, opts=[f"optim.adamw_fused={fused}"])
    model = build_model(cfg, device)
    if copy_of is not None:
        model.load_state_dict(copy_of.state_dict())
    return cfg, model


def _options(group):
    return {k: v for k, v in group.items() if k != "params"}


def _same_tensors(params, expected):
    return len(params) == len(expected) and all(p is q for p, q in zip(params, expected))


def _set_equal_gradients(*models):
    for params in zip(*(model.student.parameters() for model in models)):
        grad = torch.randn_like(params[0])
        for p in params:
            p.grad = grad.clone()


def _assert_same_parameters(model, expected, **tolerance):
    for p, q in zip(model.student.parameters(), expected.student.parameters()):
        torch.testing.assert_close(p, q, **tolerance)


def _through_checkpoint_file(state_dict):
    """What FSDPCheckpointer does to the optimizer state: torch.save(), then torch.load() onto the CPU."""
    buffer = io.BytesIO()
    torch.save(state_dict, buffer)
    buffer.seek(0)
    return torch.load(buffer, map_location=torch.device("cpu"))


@pytest.fixture
def cpu_parameters_pass_as_cuda(monkeypatch):
    """Let torch 2.0.0 construct a fused optimizer without a GPU.

    The fused kernel only exists for CUDA and the constructor checks that. With the check satisfied, the code
    around the kernel (group options, checkpoints) can be tested here; such an optimizer must never step.
    """
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))


def test_fused_adamw_is_off_by_default_and_the_optimizer_unchanged():
    assert dinov2_default_config_3d.optim.adamw_fused is False

    cfg, model = _tiny_model()
    optimizer = build_optimizer(cfg, model.get_params_groups())
    # what build_optimizer() returned before the option existed
    expected = torch.optim.AdamW(model.get_params_groups(), betas=(cfg.optim.adamw_beta1, cfg.optim.adamw_beta2))

    assert type(optimizer) is torch.optim.AdamW
    assert optimizer.defaults == expected.defaults
    assert len(optimizer.param_groups) == len(expected.param_groups) > 1
    for group, expected_group in zip(optimizer.param_groups, expected.param_groups):
        assert _options(group) == _options(expected_group)
        assert group["foreach"] is True and group["fused"] is None
        assert _same_tensors(group["params"], expected_group["params"])

    # a configuration written before the option existed
    del cfg.optim["adamw_fused"]
    assert type(build_optimizer(cfg, model.get_params_groups())) is torch.optim.AdamW


def test_fused_adamw_refuses_parameters_that_are_not_on_cuda():
    cfg, model = _tiny_model(fused=True)
    with pytest.raises(RuntimeError, match="optim.adamw_fused=true") as error:
        build_optimizer(cfg, model.get_params_groups())
    # torch's own reason is passed on
    assert "requires all the params to be CUDA" in str(error.value)


def test_fused_adamw_differs_from_the_default_only_in_the_implementation(cpu_parameters_pass_as_cuda):
    cfg, model = _tiny_model(fused=True)
    params_groups = model.get_params_groups()
    # Building the default optimizer first leaves foreach=True and fused=None in the very dicts that are passed
    # on: torch would keep both, whatever the constructor of the fused optimizer is told.
    expected = torch.optim.AdamW(params_groups, betas=(cfg.optim.adamw_beta1, cfg.optim.adamw_beta2))
    optimizer = build_optimizer(cfg, params_groups)

    assert isinstance(optimizer, FusedAdamW)
    assert optimizer.defaults == {**expected.defaults, "foreach": False, "fused": True}
    assert len(optimizer.param_groups) == len(expected.param_groups)
    for group, expected_group in zip(optimizer.param_groups, expected.param_groups):
        assert _options(group) == {**_options(expected_group), "foreach": False, "fused": True}
        assert _same_tensors(group["params"], expected_group["params"])
    # GradScaler.step() must keep unscaling the gradients, checking them and skipping the step by itself
    assert not getattr(optimizer, "_step_supports_amp_scaling", False)


def test_checkpoints_do_not_depend_on_the_adamw_implementation(cpu_parameters_pass_as_cuda):
    cfg, model = _tiny_model()
    default = build_optimizer(cfg, model.get_params_groups())
    apply_optim_scheduler(default, 1e-3, 0.04, 1e-3)
    for _ in range(2):
        _set_equal_gradients(model)
        default.step()

    # default -> fused: the checkpoint says foreach=True and has "step" as a scalar on the CPU
    fused_cfg, fused_model = _tiny_model(fused=True, copy_of=model)
    fused = build_optimizer(fused_cfg, fused_model.get_params_groups())
    fused.load_state_dict(_through_checkpoint_file(default.state_dict()))
    for group, default_group in zip(fused.param_groups, default.param_groups):
        assert _options(group) == {**_options(default_group), "foreach": False, "fused": True}
    assert len(fused.state) == len(default.state) > 0
    for p, q in zip(fused_model.student.parameters(), model.student.parameters()):
        step = fused.state[p]["step"]
        assert step.shape == (1,) and step.dtype == torch.float32 and step.device == p.device and step.item() == 2
        assert torch.equal(fused.state[p]["exp_avg_sq"], default.state[q]["exp_avg_sq"])

    # fused -> default: nothing in the checkpoint selects the fused kernel, and the default optimizer goes on
    # as if it had never been interrupted
    checkpoint = _through_checkpoint_file(fused.state_dict())
    assert not any("fused" in group or "foreach" in group for group in checkpoint["param_groups"])
    _, resumed_model = _tiny_model(copy_of=model)
    resumed = build_optimizer(cfg, resumed_model.get_params_groups())
    resumed.load_state_dict(checkpoint)
    assert type(resumed) is torch.optim.AdamW
    for group, default_group in zip(resumed.param_groups, default.param_groups):
        assert _options(group) == {**_options(default_group), "foreach": None, "fused": None}
    _set_equal_gradients(model, resumed_model)
    default.step()
    resumed.step()
    _assert_same_parameters(resumed_model, model, rtol=1e-6, atol=1e-8)


def test_benchmark_tool_runs_on_a_tiny_model_without_cuda(capsys):
    results = benchmark_main(["--tiny", "--device", "cpu", "--steps", "2", "--warmup", "1"])
    printed = capsys.readouterr().out

    assert results["param_groups"] > 1 and results["tensors"] > results["param_groups"]
    assert set(results["step_seconds"]) == {"for-loop", "foreach"}
    assert all(len(seconds) == 2 and min(seconds) > 0 for seconds in results["step_seconds"].values())
    assert "CUDA" in results["skipped"]["fused"]
    assert [line for line in printed.splitlines() if line.startswith("fused") and "skipped" in line]


@needs_cuda
def test_fused_step_matches_the_default_optimizer():
    cfg, model = _tiny_model("cuda")
    fused_cfg, fused_model = _tiny_model("cuda", fused=True, copy_of=model)
    default = build_optimizer(cfg, model.get_params_groups())
    fused = build_optimizer(fused_cfg, fused_model.get_params_groups())

    assert isinstance(fused, FusedAdamW)
    assert fused.defaults["fused"] is True and fused.defaults["foreach"] is False
    assert all(group["fused"] is True and group["foreach"] is False for group in fused.param_groups)

    before = [p.detach().clone() for p in fused_model.student.parameters()]
    for optimizer in (default, fused):
        apply_optim_scheduler(optimizer, 1e-3, 0.04, 1e-3)
    for _ in range(3):
        _set_equal_gradients(model, fused_model)
        default.step()
        fused.step()

    assert all(not torch.equal(p, b) for p, b in zip(fused_model.student.parameters(), before))
    assert all(state["step"].is_cuda and state["step"].item() == 3 for state in fused.state.values())
    # the smallest update in these groups is about 1e-4 per step
    _assert_same_parameters(fused_model, model, rtol=1e-5, atol=1e-6)


def _scaled_step(scaler, optimizer, params, clip, poison=False):
    """One update the way do_train() makes it: scaled backward, optionally unscale to clip, step, update."""
    optimizer.zero_grad(set_to_none=True)
    # a loss with a non-zero gradient for every element, also for the parameters that start at zero
    scaler.scale(sum(p.sum() for p in params)).backward()
    if poison:
        params[0].grad.view(-1)[0] = float("inf")
    if clip:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, 3.0)
    scaler.step(optimizer)
    scaler.update()


@needs_cuda
@pytest.mark.parametrize("clip", [True, False])
def test_grad_scaler_skips_a_fused_step_with_non_finite_gradients(clip):
    cfg, model = _tiny_model("cuda")
    fused_cfg, fused_model = _tiny_model("cuda", fused=True, copy_of=model)
    default = build_optimizer(cfg, model.get_params_groups())
    fused = build_optimizer(fused_cfg, fused_model.get_params_groups())
    params, fused_params = list(model.student.parameters()), list(fused_model.student.parameters())
    before = [p.detach().clone() for p in fused_params]

    scaler, fused_scaler = (torch.cuda.amp.GradScaler(init_scale=1024.0) for _ in range(2))
    _scaled_step(scaler, default, params, clip, poison=True)
    _scaled_step(fused_scaler, fused, fused_params, clip, poison=True)
    assert all(torch.equal(p, b) for p, b in zip(fused_params, before))
    assert fused_scaler.get_scale() == scaler.get_scale() == 512.0

    _scaled_step(scaler, default, params, clip)
    _scaled_step(fused_scaler, fused, fused_params, clip)
    assert all(not torch.equal(p, b) for p, b in zip(fused_params, before))
    assert all(state["step"].item() == 1 for state in fused.state.values())
    assert fused_scaler.get_scale() == scaler.get_scale() == 512.0
    _assert_same_parameters(fused_model, model, rtol=1e-5, atol=1e-6)


def _rank_with_or_without_finite_gradients(rank, rendezvous, results):
    """Rank 1 gets a non-finite gradient and rank 0 does not; each reports whether its parameters stayed put."""
    torch.cuda.set_device(rank)
    torch.distributed.init_process_group("nccl", init_method=f"file://{rendezvous}", rank=rank, world_size=2)
    cfg, model = _tiny_model("cuda", fused=True)
    optimizer = build_optimizer(cfg, model.get_params_groups())
    params = list(model.student.parameters())
    before = [p.detach().clone() for p in params]
    scaler = ShardedGradScaler(init_scale=1024.0)
    _scaled_step(scaler, optimizer, params, clip=True, poison=rank == 1)
    results.put((rank, all(torch.equal(p, b) for p, b in zip(params, before)), scaler.get_scale()))
    torch.distributed.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA devices")
def test_non_finite_gradients_on_one_rank_skip_the_fused_step_on_every_rank(tmp_path):
    # ShardedGradScaler.unscale_() reduces the inf/NaN check over the ranks: all of them skip the step and lower
    # the scale, or the shards of a parameter and the loss scales would drift apart.
    context = torch.multiprocessing.get_context("spawn")
    results = context.Queue()
    workers = [
        context.Process(target=_rank_with_or_without_finite_gradients, args=(rank, tmp_path / "rendezvous", results))
        for rank in range(2)
    ]
    for worker in workers:
        worker.start()
    try:
        reported = sorted(results.get(timeout=180) for _ in workers)
    finally:
        for worker in workers:
            worker.join(timeout=30)
            if worker.is_alive():
                worker.terminate()
    assert reported == [(0, True, 512.0), (1, True, 512.0)]


@needs_cuda
@pytest.mark.parametrize("saved_fused, resumed_fused", [(True, True), (False, True), (True, False)])
def test_resume_from_a_checkpoint_of_either_implementation(saved_fused, resumed_fused):
    cfg, model = _tiny_model("cuda", fused=saved_fused)
    optimizer = build_optimizer(cfg, model.get_params_groups())
    apply_optim_scheduler(optimizer, 1e-3, 0.04, 1e-3)
    for _ in range(2):
        _set_equal_gradients(model)
        optimizer.step()

    resumed_cfg, resumed_model = _tiny_model("cuda", fused=resumed_fused, copy_of=model)
    resumed = build_optimizer(resumed_cfg, resumed_model.get_params_groups())
    resumed.load_state_dict(_through_checkpoint_file(optimizer.state_dict()))
    assert isinstance(resumed, FusedAdamW) == resumed_fused
    assert all(bool(group["fused"]) == resumed_fused for group in resumed.param_groups)

    # the third step of the resumed run against the third step of the run that was not interrupted
    _set_equal_gradients(model, resumed_model)
    optimizer.step()
    resumed.step()
    assert all(state["step"].item() == 3 for state in resumed.state.values())
    _assert_same_parameters(resumed_model, model, rtol=1e-5, atol=1e-6)


@needs_cuda
def test_benchmark_tool_times_the_fused_kernel_on_cuda():
    results = benchmark_main(["--tiny", "--device", "cuda", "--steps", "2", "--warmup", "1"])
    assert set(results["step_seconds"]) == {"for-loop", "foreach", "fused"}
    assert not results["skipped"]
