"""Mixed precision in segmentation fine-tuning.

Covers the configured autocast, FP32 logits for the losses and metrics, gradient scaling for FP16 only, the
learning-rate schedule when the scaler skips an update, and the FP32 fallbacks for the two operators that have no BF16
kernel on CUDA in PyTorch 2.0 (grid_sample and trilinear upsampling).

Without CUDA the code runs under CPU autocast, which only supports BF16. The three decoders are pushed through a
training and a sliding-window validation step under FP16, BF16 and FP32 in the CUDA tests.
"""

from __future__ import annotations

import math
import os
import sys
from contextlib import nullcontext
from functools import partial

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import pytest
import torch
import torch.nn as nn
from monai.losses import DiceCELoss
from monai.optimizers import WarmupCosineSchedule
from omegaconf import OmegaConf

from dinov2.configs import dinov2_default_config_3d
from dinov2.eval import segmentation3d
from dinov2.eval.segmentation3d import make_mixed_precision, train_iter, val_iter
from dinov2.eval.segmentation_3d.adapter_modules import MSDeformAttn, deform_inputs
from dinov2.eval.segmentation_3d.metrics import get_metric
from dinov2.eval.segmentation_3d.segmentation_heads import LinearDecoderHead, UNETRHead, ViTAdapterUNETRHead
from dinov2.eval.segmentation_3d.vit_adapter import ViTAdapter, upsample_trilinear
from dinov2.eval.setup import get_autocast_dtype
from dinov2.models.vision_transformer import DinoVisionTransformer3d


IMAGE_SIZE = 32
NUM_CLASSES = 2  # background and foreground, as in LA-SEG
HEADS = {"UNETR": UNETRHead, "Linear": LinearDecoderHead, "ViTAdapterUNETR": ViTAdapterUNETRHead}
CPU_BF16 = partial(torch.autocast, "cpu", dtype=torch.bfloat16)
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def make_vit():
    # High-resolution ViT-L configuration with a smaller embedding for the AMP tests.
    torch.manual_seed(0)
    return DinoVisionTransformer3d(
        img_size=112, patch_size=16, in_chans=1, embed_dim=32, depth=24, num_heads=4, block_chunks=4
    )


def make_head(name, autocast_ctx):
    return HEADS[name](make_vit(), 1, IMAGE_SIZE, NUM_CLASSES, autocast_ctx)


@pytest.mark.parametrize("head_name", ["UNETR", "ViTAdapterUNETR"])
@pytest.mark.parametrize("block_chunks,patch_size", [(0, 16), (2, 8)])
def test_base_backbone_uses_all_four_stages(head_name, block_chunks, patch_size):
    vit = DinoVisionTransformer3d(
        img_size=96, patch_size=patch_size, in_chans=1, embed_dim=32,
        depth=12, num_heads=4, block_chunks=block_chunks,
    )
    model = HEADS[head_name](vit, 1, IMAGE_SIZE, NUM_CLASSES, nullcontext).eval()
    called = []
    blocks = ([b for chunk in vit.blocks for b in chunk if not isinstance(b, nn.Identity)]
              if block_chunks else vit.blocks)
    for i, block in enumerate(blocks):
        block.register_forward_hook(lambda *args, index=i: called.append(index))

    head = model.feature_model if head_name == "ViTAdapterUNETR" else model
    assert tuple(head.stage_ends) == (2, 5, 8, 11)
    with torch.no_grad():
        out = model(make_batch()["image"])
    assert out.shape == (1, NUM_CLASSES, IMAGE_SIZE, IMAGE_SIZE, IMAGE_SIZE)
    assert called == list(range(12))


def make_batch(depth=IMAGE_SIZE):
    generator = torch.Generator().manual_seed(0)
    shape = (1, 1, depth, IMAGE_SIZE, IMAGE_SIZE)
    return {
        "image": torch.rand(shape, generator=generator) * 2 - 1,
        "label": (torch.rand(shape, generator=generator) > 0.5).float(),
    }


def make_optimizer_and_scheduler(model):
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    # no warmup: the learning rate of the first update must not be zero
    return optimizer, WarmupCosineSchedule(optimizer, warmup_steps=0, t_total=10)


def record_output_dtype(module, dtypes):
    module.register_forward_hook(lambda _module, _inputs, output: dtypes.append(output.dtype))


def record_input_dtypes(monkeypatch, name):
    """Record the dtypes of the tensors that reach torch.nn.functional.<name>."""
    function, dtypes = getattr(torch.nn.functional, name), []

    def recording_function(*args, **kwargs):
        dtypes.extend(arg.dtype for arg in args if isinstance(arg, torch.Tensor))
        return function(*args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, name, recording_function)
    return dtypes


class Recorder:
    """Wraps a loss or a metric and records the logits it is given and whether autocast is still on."""

    def __init__(self, fn):
        self.fn = fn

    def __call__(self, logits, target):
        self.dtype = logits.dtype
        self.shape = tuple(logits.shape)
        self.under_autocast = torch.is_autocast_enabled() or torch.is_autocast_cpu_enabled()
        return self.fn(logits, target)


class SkippingScaler:
    """What train_iter relies on from torch.cuda.amp.GradScaler, which only works on CUDA tensors: step() leaves
    the optimizer alone when a gradient is not finite, and update() then lowers the scale."""

    def __init__(self):
        self._scale = 2.0 ** 16
        self._found_inf = False

    def scale(self, loss):
        return loss * self._scale

    def get_scale(self):
        return self._scale

    def step(self, optimizer):
        grads = [p.grad for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
        self._found_inf = not all(torch.isfinite(grad).all() for grad in grads)
        if not self._found_inf:
            for grad in grads:
                grad.div_(self._scale)
            optimizer.step()

    def update(self):
        if self._found_inf:
            self._scale *= 0.5


def scaled_logits_loss(logits, target):
    return (logits * target).mean()


def constant_batch(label_value):
    return {"image": torch.ones(1, 1, 2, 2, 2), "label": torch.full((1, 1, 2, 2, 2), label_value)}


@pytest.fixture
def cuda_is_noop(monkeypatch):
    """train_iter and val_iter move the batch with .cuda(): keep it where it is, so that they run without a GPU."""
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)


def config_autocast_dtype(param_dtype):
    cfg = OmegaConf.create(dinov2_default_config_3d)
    cfg.compute_precision.teacher.backbone.mixed_precision.param_dtype = param_dtype
    return get_autocast_dtype(cfg)


@pytest.mark.parametrize(
    "param_dtype, autocast_enabled, has_scaler",
    [("fp16", True, True), ("bf16", True, False), ("fp32", False, False)],
)
def test_autocast_and_scaler_follow_the_configured_precision(monkeypatch, param_dtype, autocast_enabled, has_scaler):
    autocast_dtype = config_autocast_dtype(param_dtype)

    # record how the two torch.cuda.amp objects are built: neither can be switched on without CUDA
    autocast_kwargs = []
    monkeypatch.setattr(torch.cuda.amp, "autocast", lambda **kwargs: autocast_kwargs.append(kwargs))
    monkeypatch.setattr(torch.cuda.amp, "GradScaler", lambda: "scaler")
    autocast_ctx, scaler = make_mixed_precision(autocast_dtype)
    autocast_ctx()

    assert autocast_kwargs == [{"enabled": autocast_enabled, "dtype": autocast_dtype}]
    assert scaler == ("scaler" if has_scaler else None)


def test_train_iter_computes_the_loss_from_fp32_logits(cuda_is_noop):
    model = nn.Conv3d(1, NUM_CLASSES, kernel_size=1)
    optimizer, scheduler = make_optimizer_and_scheduler(model)
    loss_fn = Recorder(DiceCELoss(to_onehot_y=True, softmax=True))
    weight = model.weight.detach().clone()
    model_dtypes = []
    record_output_dtype(model, model_dtypes)

    loss = train_iter(model, make_batch(), optimizer, scheduler, loss_fn, scaler=None, autocast_ctx=CPU_BF16)

    assert model_dtypes == [torch.bfloat16]  # the forward pass ran under autocast
    assert loss_fn.dtype == torch.float32
    assert not loss_fn.under_autocast
    assert math.isfinite(loss)
    assert not torch.equal(model.weight, weight)
    assert scheduler.last_epoch == 1


def test_val_iter_blends_fp32_windows_and_scores_fp32_logits(cuda_is_noop, monkeypatch):
    model = nn.Conv3d(1, NUM_CLASSES, kernel_size=1)
    metric = Recorder(get_metric("LA-SEG"))
    model_dtypes, window_dtypes = [], []
    record_output_dtype(model, model_dtypes)
    sliding_window_inference = segmentation3d.sliding_window_inference

    def recording_inference(inputs, roi_size, sw_batch_size, predictor, **kwargs):
        def recording_predictor(window):
            logits = predictor(window)
            window_dtypes.append(logits.dtype)
            return logits

        return sliding_window_inference(inputs, roi_size, sw_batch_size, recording_predictor, **kwargs)

    monkeypatch.setattr(segmentation3d, "sliding_window_inference", recording_inference)

    batch = make_batch(depth=IMAGE_SIZE + 16)  # two windows along the first axis
    with torch.no_grad():
        dice, per_class_dice = val_iter(
            model, batch, metric, (IMAGE_SIZE,) * 3, batch_size=1, overlap=0.5, autocast_ctx=CPU_BF16
        )

    assert model_dtypes == [torch.bfloat16] * 2  # every window was predicted under autocast
    assert window_dtypes == [torch.float32] * 2
    assert metric.dtype == torch.float32
    assert metric.shape == (1, NUM_CLASSES, IMAGE_SIZE + 16, IMAGE_SIZE, IMAGE_SIZE)
    assert not metric.under_autocast
    assert 0.0 <= dice <= 1.0
    assert len(per_class_dice) == NUM_CLASSES


def test_scheduler_waits_for_a_successful_optimizer_step(cuda_is_noop):
    model = nn.Conv3d(1, 1, kernel_size=1)
    optimizer, scheduler = make_optimizer_and_scheduler(model)
    scaler = SkippingScaler()
    weight = model.weight.detach().clone()
    learning_rate = scheduler.get_last_lr()

    # non-finite gradients: the scaler skips the update, and the schedule must not move either
    loss = train_iter(model, constant_batch(float("inf")), optimizer, scheduler, scaled_logits_loss, scaler)
    assert not math.isfinite(loss)
    assert torch.equal(model.weight, weight)
    assert scheduler.last_epoch == 0
    assert scheduler.get_last_lr() == learning_rate

    loss = train_iter(model, constant_batch(1.0), optimizer, scheduler, scaled_logits_loss, scaler)
    assert math.isfinite(loss)
    assert not torch.equal(model.weight, weight)
    assert scheduler.last_epoch == 1

    # without a scaler (BF16, FP32) every iteration is an update
    train_iter(model, constant_batch(1.0), optimizer, scheduler, scaled_logits_loss, scaler=None)
    assert scheduler.last_epoch == 2


def test_deformable_attention_samples_in_fp32_under_bf16_autocast(monkeypatch):
    torch.manual_seed(0)
    attn = MSDeformAttn(d_model=64, n_levels=3, n_heads=8, n_points=2, ratio=0.5)
    (reference_points, spatial_shapes, level_start_index), _ = deform_inputs(torch.zeros(1, 1, 32, 32, 32))
    query = torch.randn(1, 8, 64)
    feat = torch.randn(1, 584, 64)
    expected = attn(query, reference_points, feat, spatial_shapes, level_start_index)

    grid_sample_dtypes = record_input_dtypes(monkeypatch, "grid_sample")
    with CPU_BF16():
        out = attn(query, reference_points, feat, spatial_shapes, level_start_index)

    # the sampled values and the grid of each of the three levels
    assert grid_sample_dtypes == [torch.float32] * 6
    assert out.dtype == torch.bfloat16
    assert torch.allclose(out.float(), expected, atol=0.01)  # BF16 rounding only


def test_adapter_keeps_bf16_away_from_grid_sample_and_trilinear_upsampling(monkeypatch):
    grid_sample_dtypes = record_input_dtypes(monkeypatch, "grid_sample")
    interpolate_dtypes = record_input_dtypes(monkeypatch, "interpolate")
    adapter = ViTAdapter(make_vit(), input_channels=1)

    with CPU_BF16():
        features = adapter(make_batch()["image"])
    sum(feature.float().mean() for feature in features).backward()

    assert features[0].dtype == torch.bfloat16  # the adapter ran under autocast
    assert set(grid_sample_dtypes) == {torch.float32}
    # the position embedding and the three upsampled ViT feature maps
    assert interpolate_dtypes == [torch.float32] * 4


def test_linear_decoder_upsamples_its_logits_in_fp32(monkeypatch):
    interpolate_dtypes = record_input_dtypes(monkeypatch, "interpolate")
    model = make_head("Linear", CPU_BF16)
    conv_dtypes = []
    record_output_dtype(model.conv_seg, conv_dtypes)

    logits = model(make_batch()["image"])
    logits.mean().backward()

    assert conv_dtypes == [torch.bfloat16]  # the decoder ran under autocast
    # the position embedding and the logits
    assert interpolate_dtypes == [torch.float32] * 2
    assert logits.dtype == torch.float32
    assert logits.shape == (1, NUM_CLASSES, IMAGE_SIZE, IMAGE_SIZE, IMAGE_SIZE)


@pytest.mark.parametrize(
    "dtype, kernel_dtype",
    [(torch.bfloat16, torch.float32), (torch.half, torch.half), (torch.float32, torch.float32)],
    ids=["bf16", "fp16", "fp32"],
)
def test_upsample_trilinear_only_takes_bf16_through_fp32(monkeypatch, dtype, kernel_dtype):
    kernel_dtypes = []

    def fake_interpolate(input, **kwargs):  # the CPU has no FP16 kernel: only the dtypes matter here
        kernel_dtypes.append(input.dtype)
        return input

    monkeypatch.setattr(torch.nn.functional, "interpolate", fake_interpolate)
    out = upsample_trilinear(torch.zeros(1, 1, 2, 2, 2, dtype=dtype), scale_factor=2)

    assert kernel_dtypes == [kernel_dtype]
    assert out.dtype == dtype


@needs_cuda
@pytest.mark.parametrize("head_name", list(HEADS))
@pytest.mark.parametrize("param_dtype", ["fp16", "bf16", "fp32"])
def test_cuda_train_and_val_step(head_name, param_dtype):
    autocast_dtype = config_autocast_dtype(param_dtype)
    if autocast_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("this GPU does not support BF16")

    autocast_ctx, scaler = make_mixed_precision(autocast_dtype)
    assert (scaler is not None) == (param_dtype == "fp16")
    model = make_head(head_name, autocast_ctx).cuda()
    optimizer, scheduler = make_optimizer_and_scheduler(model)
    loss_fn = Recorder(DiceCELoss(to_onehot_y=True, softmax=True))
    before = [p.detach().clone() for p in model.parameters()]
    decoder_dtypes = []
    record_output_dtype(model.conv_seg if head_name == "Linear" else model.out, decoder_dtypes)

    # a fresh FP16 scaler may skip updates until it has lowered its scale: the schedule must wait for the first one
    for _ in range(8):
        loss = train_iter(model, make_batch(), optimizer, scheduler, loss_fn, scaler, autocast_ctx)
        updated = any(not torch.equal(b, p) for b, p in zip(before, model.parameters()))
        assert math.isfinite(loss)
        assert loss_fn.dtype == torch.float32
        assert not loss_fn.under_autocast
        assert scheduler.last_epoch == int(updated)
        if updated:
            break
    assert updated
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert set(decoder_dtypes) == {autocast_dtype}

    model.eval()
    decoder_dtypes.clear()
    metric = Recorder(get_metric("LA-SEG"))
    with torch.no_grad():
        dice, per_class_dice = val_iter(
            model, make_batch(depth=IMAGE_SIZE + 16), metric, (IMAGE_SIZE,) * 3, batch_size=2, overlap=0.5,
            autocast_ctx=autocast_ctx,
        )

    assert decoder_dtypes == [autocast_dtype]  # both windows in one forward pass
    assert metric.dtype == torch.float32
    assert metric.shape == (1, NUM_CLASSES, IMAGE_SIZE + 16, IMAGE_SIZE, IMAGE_SIZE)
    assert not metric.under_autocast
    assert 0.0 <= dice <= 1.0
    assert len(per_class_dice) == NUM_CLASSES


@needs_cuda
def test_cuda_grad_scaler_skip_does_not_advance_the_scheduler():
    autocast_ctx, scaler = make_mixed_precision(torch.half)
    model = nn.Conv3d(1, 1, kernel_size=1).cuda()
    optimizer, scheduler = make_optimizer_and_scheduler(model)
    weight = model.weight.detach().clone()

    loss = train_iter(
        model, constant_batch(float("inf")), optimizer, scheduler, scaled_logits_loss, scaler, autocast_ctx
    )
    assert not math.isfinite(loss)
    assert torch.equal(model.weight, weight)
    assert scheduler.last_epoch == 0
    assert scaler.get_scale() == 2.0 ** 15  # the scaler backed off

    # a small target keeps the scaled FP16 gradients of this step finite
    loss = train_iter(model, constant_batch(1e-3), optimizer, scheduler, scaled_logits_loss, scaler, autocast_ctx)
    assert math.isfinite(loss)
    assert not torch.equal(model.weight, weight)
    assert scheduler.last_epoch == 1
