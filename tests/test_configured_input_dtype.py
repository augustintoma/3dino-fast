"""Pretraining crops follow compute_precision; the grad scaler exists for FP16 only and survives a resume."""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import sys
from functools import partial

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import nibabel as nib
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

import dinov2.distributed as distributed
import dinov2.models.vision_transformer as vits
from dinov2.configs import dinov2_default_config_3d
from dinov2.data.gpu_augmentations import GPUDataAugmentationDINO3d
from dinov2.fsdp import ShardedGradScaler, get_fsdp_wrapper, get_param_dtype
from dinov2.train import train3d
from dinov2.train.ssl_meta_arch import SSLMetaArch

PRECISIONS = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}

# A scaler state no fresh scaler has, as if the scale had already moved during the run.
SCALER_STATE = {
    "scale": 1024.0,
    "growth_factor": 2.0,
    "backoff_factor": 0.5,
    "growth_interval": 2000,
    "_growth_tracker": 7,
}


def _make_cfg(tmp_path, precision, gpu_augmentations=False, **overrides):
    """The default pretraining config, shrunk to a model, crops and schedule that train in milliseconds."""
    backbone = {"mixed_precision": {"param_dtype": precision, "reduce_dtype": precision}}
    head = {"mixed_precision": {"param_dtype": precision}}
    modules = {"backbone": backbone, "dino_head": head, "ibot_head": head}
    head_size = {"head_n_prototypes": 16, "head_bottleneck_dim": 8, "head_hidden_dim": 16, "head_nlayers": 2}
    tiny = {
        "compute_precision": {"student": modules, "teacher": modules},
        # With layerscale at its default of 1e-5 the class tokens of different crops are about 1e-7 apart in a model
        # this small: less than FP16 resolves, and the KoLeo loss takes the log of their distance.
        "student": {"arch": "vit_test_3d", "patch_size": 8, "block_chunks": 1, "layerscale": 1.0},
        "crops": {"global_crops_size": 16, "local_crops_size": 8, "local_crops_number": 2},
        "dino": head_size,
        "ibot": head_size,
        "train": {
            "batch_size_per_gpu": 2,
            "num_workers": 0,
            "OFFICIAL_EPOCH_LENGTH": 2,
            "dataset_path": str(tmp_path / "datalist.json"),
            "output_dir": str(tmp_path / "output"),
            "cache_dir": str(tmp_path / "cache"),
            "gpu_augmentations": gpu_augmentations,
        },
        # lr is normally derived from the batch size by setup_3d
        "optim": {"epochs": 1, "warmup_epochs": 0, "lr": 1e-3},
    }
    return OmegaConf.merge(dinov2_default_config_3d, tiny, overrides)


@pytest.fixture(autouse=True)
def one_thread():
    """The tensors are tiny: more intra-op threads only add contention, in particular next to worker processes."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.fixture
def tiny_arch(monkeypatch):
    """Register a two-block ViT under the name the test config asks for."""

    def vit_test_3d(patch_size=16, **kwargs):
        return vits.DinoVisionTransformer3d(
            patch_size=patch_size,
            embed_dim=32,
            depth=2,
            num_heads=2,
            mlp_ratio=2,
            block_fn=partial(vits.Block, attn_class=vits.MemEffAttention),
            **kwargs,
        )

    monkeypatch.setattr(vits, "vit_test_3d", vit_test_3d, raising=False)


@pytest.fixture
def dataset(tmp_path):
    """Two small volumes, their datalist and the output directory of the config from _make_cfg."""
    rng = np.random.default_rng(0)
    entries = []
    for i in range(2):
        path = tmp_path / f"scan{i}.nii.gz"
        nib.save(nib.Nifti1Image(rng.uniform(0, 255, (32, 32, 32)).astype(np.float32), np.eye(4)), path)
        entries.append({"image": str(path), "spacing": [1.0, 1.0, 1.0], "shape": [32, 32, 32]})
    with open(tmp_path / "datalist.json", "w") as f:
        json.dump(entries, f)
    (tmp_path / "output").mkdir()


@pytest.fixture
def scaler_without_cuda(monkeypatch):
    """Without CUDA a GradScaler disables itself and keeps no state; keep it enabled so its state can be tested."""
    monkeypatch.setattr("torch.cuda.amp.grad_scaler.amp_definitely_not_available", lambda: False)


@pytest.fixture
def train_on_cpu(monkeypatch, tiny_arch, dataset, scaler_without_cuda):
    """Run do_train with its real data pipeline and checkpointer, and a stand-in for the model step.

    The step needs CUDA, FSDP and xFormers, so forward_backward only records the batch it is given. Returns the
    model and the recorded batches.
    """
    # The model is not FSDP-wrapped here, so there is no FSDP state dict type for FSDPCheckpointer to switch.
    monkeypatch.setattr(FSDP, "state_dict_type", lambda *args, **kwargs: contextlib.nullcontext())

    def run(cfg, resume=False, scaler_state=None):
        cfg.optim.clip_grad = 0.0  # clip_grad_norm_ is a method of the FSDP wrapper
        model = SSLMetaArch(cfg)
        batches = []

        def forward_backward(images, teacher_temp):
            batches.append(images)
            return {"dino_local_crops_loss": torch.tensor(1.0), "ibot_loss": torch.tensor(1.0)}

        model.forward_backward = forward_backward
        model.update_teacher = lambda momentum: None
        if model.fp16_scaler is not None:
            # Stepping a ShardedGradScaler reduces its inf check across ranks on CUDA.
            model.fp16_scaler.step = lambda optimizer: optimizer.step()
            model.fp16_scaler.update = lambda: None
            if scaler_state is not None:
                model.fp16_scaler.load_state_dict(scaler_state)
        train3d.do_train(cfg, model, resume=resume)
        return model, batches

    return run


@pytest.fixture
def one_gpu_process_group(monkeypatch, tmp_path):
    """What dinov2.distributed.enable() sets up for a single-GPU run; FSDP needs an initialised process group."""
    rendezvous = tmp_path / "rendezvous"
    torch.distributed.init_process_group("nccl", init_method=f"file://{rendezvous}", rank=0, world_size=1)
    monkeypatch.setattr(distributed, "_LOCAL_RANK", 0)
    monkeypatch.setattr(distributed, "_LOCAL_WORLD_SIZE", 1)
    yield
    torch.distributed.destroy_process_group()


class _NoCheckpoints:
    """Stands in for PeriodicCheckpointer where checkpoints cannot be written.

    On one rank FSDP falls back to NO_SHARD, and torch 2.0 does not write the LOCAL_STATE_DICT that
    FSDPCheckpointer saves for parameters that are not sharded.
    """

    def __init__(self, *args, **kwargs):
        pass

    def step(self, iteration, **kwargs):
        pass


@pytest.mark.parametrize("precision", PRECISIONS)
def test_param_dtype_follows_config(tmp_path, precision):
    backbone_cfg = _make_cfg(tmp_path, precision).compute_precision.student.backbone
    assert get_param_dtype(backbone_cfg) == PRECISIONS[precision]
    # FSDP computes in the same dtype, so the cast it applies to the inputs of the backbone has nothing left to do.
    assert get_fsdp_wrapper(backbone_cfg).keywords["mixed_precision"].param_dtype == PRECISIONS[precision]


def test_param_dtype_rejects_unknown_name(tmp_path):
    backbone_cfg = _make_cfg(tmp_path, "fp8").compute_precision.student.backbone
    with pytest.raises(ValueError, match="fp8.*bf16.*fp16.*fp32"):
        get_param_dtype(backbone_cfg)
    with pytest.raises(ValueError, match="fp8"):
        get_fsdp_wrapper(backbone_cfg)


@pytest.mark.parametrize("gpu_augmentations", [False, True], ids=["cpu_aug", "gpu_aug"])
@pytest.mark.parametrize("precision", PRECISIONS)
def test_do_train_casts_crops_to_configured_dtype(tmp_path, train_on_cpu, precision, gpu_augmentations):
    # Two workers, so that the crops are cast in a worker and cross the process boundary as they do in training.
    cfg = _make_cfg(tmp_path, precision, gpu_augmentations, train={"num_workers": 2})
    _, batches = train_on_cpu(cfg)

    assert len(batches) == 2
    for batch in batches:
        assert batch["collated_global_crops"].shape == (4, 1, 16, 16, 16)
        assert batch["collated_local_crops"].shape == (4, 1, 8, 8, 8)
        assert batch["collated_global_crops"].dtype == PRECISIONS[precision]
        assert batch["collated_local_crops"].dtype == PRECISIONS[precision]
        # The iBOT masks come from the collate function unless they are drawn on the GPU.
        assert ("collated_masks" in batch) == (not gpu_augmentations)


@pytest.mark.parametrize("precision", PRECISIONS)
def test_gpu_augmentations_return_the_dtype_they_are_given(precision):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    augment = GPUDataAugmentationDINO3d()

    for seed in range(5):  # the filters are drawn at random: cover more than one combination
        torch.manual_seed(seed)
        global_crops = (torch.rand(4, 1, 16, 16, 16, device=device) * 2 - 1).to(PRECISIONS[precision])
        local_crops = (torch.rand(8, 1, 8, 8, 8, device=device) * 2 - 1).to(PRECISIONS[precision])
        out_global, out_local = augment(global_crops, local_crops)

        assert out_global.dtype == out_local.dtype == PRECISIONS[precision]
        assert out_global.shape == global_crops.shape and out_local.shape == local_crops.shape
        assert torch.isfinite(out_global.float()).all() and torch.isfinite(out_local.float()).all()


@pytest.mark.parametrize(
    "precision, grad_scaler, has_scaler",
    [("fp16", True, True), ("bf16", True, False), ("fp32", True, False), ("fp16", False, False)],
)
def test_grad_scaler_is_created_for_fp16_only(
    tmp_path, tiny_arch, scaler_without_cuda, caplog, precision, grad_scaler, has_scaler
):
    cfg = _make_cfg(tmp_path, precision, compute_precision={"grad_scaler": grad_scaler})
    with caplog.at_level(logging.WARNING, logger="dinov2"):
        model = SSLMetaArch(cfg)

    if has_scaler:
        assert isinstance(model.fp16_scaler, ShardedGradScaler)
    else:
        assert model.fp16_scaler is None
    # A scaler that was asked for and is not created is reported.
    assert ("grad_scaler" in caplog.text) == (grad_scaler and not has_scaler)


def test_grad_scaler_follows_every_fp16_use_in_the_student(tmp_path, tiny_arch, scaler_without_cuda):
    # Heads in fp16 backpropagate in fp16, whatever the dtype of the backbone and of the crops.
    cfg = _make_cfg(tmp_path, "bf16")
    cfg.compute_precision.student.dino_head.mixed_precision.param_dtype = "fp16"
    assert isinstance(SSLMetaArch(cfg).fp16_scaler, ShardedGradScaler)

    # Gradients computed in bf16 still pass through fp16 when that is the dtype they are reduced in.
    cfg = _make_cfg(tmp_path, "bf16")
    cfg.compute_precision.student.backbone.mixed_precision.reduce_dtype = "fp16"
    assert isinstance(SSLMetaArch(cfg).fp16_scaler, ShardedGradScaler)

    # The ibot_head entry is unused when iBOT shares the DINO head.
    cfg = _make_cfg(tmp_path, "bf16", ibot={"separate_head": False})
    cfg.compute_precision.student.ibot_head.mixed_precision.param_dtype = "fp16"
    assert SSLMetaArch(cfg).fp16_scaler is None


@pytest.mark.parametrize("precision", PRECISIONS)
def test_resumed_run_keeps_dtype_and_scaler_state(tmp_path, train_on_cpu, precision):
    cfg = _make_cfg(tmp_path, precision)
    train_on_cpu(cfg, scaler_state=SCALER_STATE)
    checkpoint = torch.load(tmp_path / "output" / "model_final.rank_0.pth")

    cfg.optim.epochs = 2  # two more iterations
    resumed, batches = train_on_cpu(cfg, resume=True)

    assert checkpoint["iteration"] == 1
    assert len(batches) == 2
    assert all(batch["collated_global_crops"].dtype == PRECISIONS[precision] for batch in batches)
    assert all(batch["collated_local_crops"].dtype == PRECISIONS[precision] for batch in batches)
    if precision == "fp16":
        assert checkpoint["fp16_scaler"] == SCALER_STATE
        assert resumed.fp16_scaler.state_dict() == SCALER_STATE
    else:
        assert "fp16_scaler" not in checkpoint
        assert resumed.fp16_scaler is None


def test_resume_from_checkpoint_without_scaler_state(tmp_path, train_on_cpu):
    # Checkpoints written before the scaler was saved have no entry for it: its state then stays the initial one.
    cfg = _make_cfg(tmp_path, "fp16")
    train_on_cpu(cfg, scaler_state=SCALER_STATE)
    path = tmp_path / "output" / "model_final.rank_0.pth"
    checkpoint = torch.load(path)
    del checkpoint["fp16_scaler"]
    torch.save(checkpoint, path)

    cfg.optim.epochs = 2
    resumed, batches = train_on_cpu(cfg, resume=True)

    assert len(batches) == 2
    assert resumed.fp16_scaler.state_dict() == ShardedGradScaler().state_dict()


def test_resume_with_another_precision(tmp_path, train_on_cpu):
    # The dtype is not part of the checkpoint: like every other setting it follows the config of the resumed run.
    train_on_cpu(_make_cfg(tmp_path, "fp16"), scaler_state=SCALER_STATE)

    resumed, batches = train_on_cpu(_make_cfg(tmp_path, "bf16", optim={"epochs": 2}), resume=True)

    assert len(batches) == 2
    assert all(batch["collated_global_crops"].dtype == torch.bfloat16 for batch in batches)
    assert resumed.fp16_scaler is None


def test_training_checkpoint_frequency_in_epochs(tmp_path, train_on_cpu):
    cfg = _make_cfg(tmp_path, "bf16", train={"saveckp_freq": 2}, optim={"epochs": 3})
    train_on_cpu(cfg)
    names = {path.name for path in (tmp_path / "output").glob("*.pth")}
    # Three two-update epochs: the second epoch ends at iteration 3.
    assert names == {"model_0000003.rank_0.pth", "model_final.rank_0.pth"}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("separate_head", [False, True])
def test_fsdp_streams_shared_by_backbones_and_heads(one_gpu_process_group, separate_head):
    model = SSLMetaArch.__new__(SSLMetaArch)
    torch.nn.Module.__init__(model)
    model.need_to_synchronize_fsdp_streams = True
    names = ["backbone", "dino_head"] + (["ibot_head"] if separate_head else [])
    for role in ("student", "teacher"):
        modules = torch.nn.ModuleDict()
        for name in names:
            layer = torch.nn.Linear(2, 2).cuda()
            if name == "backbone":
                layer = torch.nn.Sequential(FSDP(layer))
            modules[name] = FSDP(layer)
            modules[name](torch.ones(1, 2, device="cuda"))  # FSDP creates streams on first use
        setattr(model, role, modules)

    streams = model.teacher.backbone._streams
    assert streams and model.student.backbone._streams is not streams
    model.fsdp_synchronize_streams()
    assert all(module._streams is streams for module in FSDP.fsdp_modules(model))
    assert model.need_to_synchronize_fsdp_streams is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("gpu_augmentations", [False, True], ids=["cpu_aug", "gpu_aug"])
@pytest.mark.parametrize("precision", PRECISIONS)
def test_training_steps_on_cuda(
    tmp_path, monkeypatch, tiny_arch, dataset, one_gpu_process_group, precision, gpu_augmentations
):
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 needs an Ampere or newer GPU")
    cfg = _make_cfg(tmp_path, precision, gpu_augmentations)
    model = SSLMetaArch(cfg).cuda()
    model.prepare_for_distributed_training()

    seen = {}

    def record(name):
        def hook(module, args):
            crops = args[0] if isinstance(args[0], list) else [args[0]]
            seen.setdefault(name, []).extend(crop.dtype for crop in crops)

        return hook

    for name in ("student", "teacher"):
        backbone = getattr(model, name)["backbone"]
        # What forward_backward hands to the FSDP wrapper, before FSDP casts it to param_dtype ...
        backbone.register_forward_pre_hook(record(f"{name} entry"))
        # ... and what the ViT computes on.
        backbone.module.patch_embed.register_forward_pre_hook(record(f"{name} patch_embed"))

    monkeypatch.setattr(train3d, "PeriodicCheckpointer", _NoCheckpoints)
    metrics = train3d.do_train(cfg, model)

    # Two iterations: the student gets the global and the local crops, the teacher the global crops.
    assert seen["student entry"] == seen["student patch_embed"] == [PRECISIONS[precision]] * 4
    assert seen["teacher entry"] == seen["teacher patch_embed"] == [PRECISIONS[precision]] * 2
    assert all(math.isfinite(value) for value in metrics.values())
    if precision == "fp16":
        # The scaler was stepped: its growth counter has moved or, after a skipped step, its scale.
        assert model.fp16_scaler.state_dict() != ShardedGradScaler().state_dict()
    else:
        assert model.fp16_scaler is None
