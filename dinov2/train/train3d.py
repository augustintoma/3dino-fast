# Author: Tony Xu
#
# This code is adapted from the original DINOv2 repository: https://github.com/facebookresearch/dinov2
# This code is licensed under the CC BY-NC-ND 4.0 license
# found in the LICENSE file in the root directory of this source tree.

import argparse
import logging
import math
import os

from fvcore.common.checkpoint import PeriodicCheckpointer
import torch

from dinov2.data.pretrain import make_pretrain_data_loader
import dinov2.distributed as distributed
from dinov2.fsdp import FSDPCheckpointer, get_param_dtype
from dinov2.logging import MetricLogger
from dinov2.utils.config import setup_3d
from dinov2.utils.utils import CosineScheduler

from dinov2.train.ssl_meta_arch import SSLMetaArch

torch.backends.cuda.matmul.allow_tf32 = True  # PyTorch 1.12 sets this to False by default
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
logger = logging.getLogger("dinov2")


def get_args_parser(add_help: bool = True):
    parser = argparse.ArgumentParser("3DINO training", add_help=add_help)
    parser.add_argument("--config-file", default="", metavar="FILE", help="path to config file")
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Whether to not attempt to resume from the checkpoint directory. ",
    )
    parser.add_argument("--eval-only", action="store_true", help="perform evaluation only")
    parser.add_argument("--eval", type=str, default="", help="Eval type to perform")
    parser.add_argument(
        "opts",
        help="""
Modify config options at the end of the command. For Yacs configs, use
space-separated "PATH.KEY VALUE" pairs.
For python-based LazyConfig, use "path.key=value".
        """.strip(),
        default=None,
        nargs=argparse.REMAINDER,
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        default="",
        type=str,
        help="Output directory to save logs and checkpoints",
    )
    parser.add_argument("--local-rank", default=0, type=int, help="Variable for distributed computing.")
    parser.add_argument(
        "--cache-dir",
        default=None,
        type=str,
        help="path to cache directory for monai persistent dataset"
    )

    return parser


class FusedAdamW(torch.optim.AdamW):
    """AdamW that updates each parameter group with one call of torch's fused CUDA kernel (optim.adamw_fused).

    Only the kernel is meant to differ from the default optimizer. The comments say what torch 2.0.0 would do
    differently with a plain ``torch.optim.AdamW(fused=True)`` in this training loop. Parameters the kernel cannot
    update (anything but floating point tensors on CUDA) are an error, there is no fallback.
    """

    def __init__(self, params_groups, betas):
        # torch rejects foreach=True next to fused only as a constructor argument. In a group, which is where
        # SSLMetaArch.get_maybe_fused_params_for_submodel() sets it, fused silently wins, and a group that already
        # has a "fused" entry keeps it whatever the constructor is told. Set both where step() reads them.
        params_groups = [{**group, "foreach": False, "fused": True} for group in params_groups]
        try:
            super().__init__(params_groups, betas=betas, foreach=False, fused=True)
        except RuntimeError as error:
            raise RuntimeError(
                f"optim.adamw_fused=true cannot be used with these parameters: {error} (torch {torch.__version__}). "
                "Move the model to its CUDA device before building the optimizer, or set optim.adamw_fused=false."
            ) from error
        # A fused optimizer sets this flag, and GradScaler.step() then leaves the inf/NaN check to the kernel. On
        # torch 2.0.0 that loses the check here: step() repeats it on the local rank only, replacing the result
        # that ShardedGradScaler.unscale_() reduced over all ranks, and _fused_adamw() ignores it once the
        # gradients are unscaled, as they are for clipping. A step with non-finite gradients would be applied.
        # Without the flag the scaler skips that step itself, as it does for the default optimizer.
        self._step_supports_amp_scaling = False

    def state_dict(self):
        # Optimizer.load_state_dict() takes the options of every group from the checkpoint. Keep the choice of
        # implementation out of it: the configuration decides, and a run resumed with optim.adamw_fused=false
        # must not find itself on the fused kernel.
        state_dict = super().state_dict()
        state_dict["param_groups"] = [
            {k: v for k, v in group.items() if k not in ("foreach", "fused")} for group in state_dict["param_groups"]
        ]
        return state_dict

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        for group in self.param_groups:
            group.update(foreach=False, fused=True)
        # The kernel reads "step" on the device of its parameter, where torch creates it with shape (1,). A loaded
        # one stays where the checkpoint was read to (the CPU) on torch 2.0.0, and the default optimizer stores a
        # scalar.
        for p, state in self.state.items():
            state["step"] = state["step"].to(p.device, torch.float32).reshape(1)


def build_optimizer(cfg, params_groups):
    betas = (cfg.optim.adamw_beta1, cfg.optim.adamw_beta2)
    if cfg.optim.get("adamw_fused", False):
        logger.info("Using the fused AdamW kernel (optim.adamw_fused).")
        return FusedAdamW(params_groups, betas=betas)
    return torch.optim.AdamW(params_groups, betas=betas)


def build_schedulers(cfg):
    OFFICIAL_EPOCH_LENGTH = cfg.train.OFFICIAL_EPOCH_LENGTH
    lr = dict(
        base_value=cfg.optim["lr"],
        final_value=cfg.optim["min_lr"],
        total_iters=cfg.optim["epochs"] * OFFICIAL_EPOCH_LENGTH,
        warmup_iters=cfg.optim["warmup_epochs"] * OFFICIAL_EPOCH_LENGTH,
        start_warmup_value=0,
    )
    wd = dict(
        base_value=cfg.optim["weight_decay"],
        final_value=cfg.optim["weight_decay_end"],
        total_iters=cfg.optim["epochs"] * OFFICIAL_EPOCH_LENGTH,
    )
    momentum = dict(
        base_value=cfg.teacher["momentum_teacher"],
        final_value=cfg.teacher["final_momentum_teacher"],
        total_iters=cfg.optim["epochs"] * OFFICIAL_EPOCH_LENGTH,
    )
    teacher_temp = dict(
        base_value=cfg.teacher["teacher_temp"],
        final_value=cfg.teacher["teacher_temp"],
        total_iters=cfg.teacher["warmup_teacher_temp_epochs"] * OFFICIAL_EPOCH_LENGTH,
        warmup_iters=cfg.teacher["warmup_teacher_temp_epochs"] * OFFICIAL_EPOCH_LENGTH,
        start_warmup_value=cfg.teacher["warmup_teacher_temp"],
    )

    lr_schedule = CosineScheduler(**lr)
    wd_schedule = CosineScheduler(**wd)
    momentum_schedule = CosineScheduler(**momentum)
    teacher_temp_schedule = CosineScheduler(**teacher_temp)
    last_layer_lr_schedule = CosineScheduler(**lr)

    last_layer_lr_schedule.schedule[
        : cfg.optim["freeze_last_layer_epochs"] * OFFICIAL_EPOCH_LENGTH
    ] = 0  # mimicking the original schedules

    logger.info("Schedulers ready.")

    return (
        lr_schedule,
        wd_schedule,
        momentum_schedule,
        teacher_temp_schedule,
        last_layer_lr_schedule,
    )


def apply_optim_scheduler(optimizer, lr, wd, last_layer_lr):
    for param_group in optimizer.param_groups:
        is_last_layer = param_group["is_last_layer"]
        lr_multiplier = param_group["lr_multiplier"]
        wd_multiplier = param_group["wd_multiplier"]
        param_group["weight_decay"] = wd * wd_multiplier
        param_group["lr"] = (last_layer_lr if is_last_layer else lr) * lr_multiplier


def do_test(cfg, model, iteration):
    new_state_dict = model.teacher.state_dict()

    if distributed.is_main_process():
        iterstring = str(iteration)
        eval_dir = os.path.join(cfg.train.output_dir, "eval", iterstring)
        os.makedirs(eval_dir, exist_ok=True)
        # save teacher checkpoint
        teacher_ckp_path = os.path.join(eval_dir, "teacher_checkpoint.pth")
        torch.save({"teacher": new_state_dict}, teacher_ckp_path)


def do_train(cfg, model, resume=False):
    checkpoint_epochs = cfg.train.saveckp_freq
    if type(checkpoint_epochs) is not int or checkpoint_epochs < 1:
        raise ValueError("train.saveckp_freq must be a positive number of whole epochs")
    model.train()
    # The crops are cast once, in the data loader workers, to the dtype the student backbone computes in.
    inputs_dtype = get_param_dtype(cfg.compute_precision.student.backbone)
    logger.info("Crops are cast to {}".format(inputs_dtype))
    fp16_scaler = model.fp16_scaler  # for mixed precision training

    # setup optimizer
    optimizer = build_optimizer(cfg, model.get_params_groups())
    (
        lr_schedule,
        wd_schedule,
        momentum_schedule,
        teacher_temp_schedule,
        last_layer_lr_schedule,
    ) = build_schedulers(cfg)

    # checkpointer
    checkpointer = FSDPCheckpointer(model, cfg.train.output_dir, optimizer=optimizer, save_to_disk=True)
    if fp16_scaler is not None:
        # Without its scale and growth counter a resumed run would start again from the initial scale.
        checkpointer.add_checkpointable("fp16_scaler", fp16_scaler)
    start_iter = checkpointer.resume_or_load(cfg.MODEL.WEIGHTS, resume=resume).get("iteration", -1) + 1
    OFFICIAL_EPOCH_LENGTH = cfg.train.OFFICIAL_EPOCH_LENGTH
    max_iter = cfg.optim.epochs * OFFICIAL_EPOCH_LENGTH

    periodic_checkpointer = PeriodicCheckpointer(
        checkpointer,
        period=checkpoint_epochs * OFFICIAL_EPOCH_LENGTH,
        max_iter=max_iter,
        max_to_keep=3,
    )

    # setup data loader (transforms, cached dataset, collate and sampler are built in dinov2/data/pretrain.py)
    data_loader = make_pretrain_data_loader(cfg, inputs_dtype=inputs_dtype, seed=start_iter)

    # training loop
    iteration = start_iter

    logger.info("Starting training from iteration {}".format(start_iter))
    metrics_file = os.path.join(cfg.train.output_dir, "training_metrics.json")
    metric_logger = MetricLogger(delimiter="  ", output_file=metrics_file)
    header = "Training"

    for data in metric_logger.log_every(
        data_loader,
        5,
        header,
        max_iter,
        start_iter,
    ):
        current_batch_size = data["collated_global_crops"].shape[0] / 2
        if iteration > max_iter:
            return

        # apply schedules
        lr = lr_schedule[iteration]
        wd = wd_schedule[iteration]
        mom = momentum_schedule[iteration]
        teacher_temp = teacher_temp_schedule[iteration]
        last_layer_lr = last_layer_lr_schedule[iteration]
        apply_optim_scheduler(optimizer, lr, wd, last_layer_lr)

        # compute losses
        optimizer.zero_grad(set_to_none=True)
        loss_dict = model.forward_backward(data, teacher_temp=teacher_temp)

        # Coalesce distributed all_reduce and host sync into a single stacked tensor transfer. It comes before
        # the update so that a non-finite loss stops every process at this iteration, while the student, the
        # optimizer state and the EMA teacher are still those of the last good iteration.
        loss_keys = list(loss_dict.keys())
        loss_vec = torch.stack([loss_dict[k].detach().float() for k in loss_keys])
        world_size = distributed.get_global_size()
        if world_size > 1:
            torch.distributed.all_reduce(loss_vec)
        # Divide on the host, in double precision, to log exactly v.item() / world_size for each loss: a float32
        # division on the device rounds that differently unless the world size is a power of two
        loss_dict_reduced = {k: v / world_size for k, v in zip(loss_keys, loss_vec.tolist())}
        losses_reduced = sum(loss_dict_reduced.values())

        # isfinite and not isnan: the gradients of an infinite loss are no more usable than those of a NaN
        if not math.isfinite(losses_reduced):
            logger.info(f"NaN detected at iteration {iteration}: {loss_dict_reduced}")
            raise AssertionError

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

        metric_logger.update(lr=lr)
        metric_logger.update(wd=wd)
        metric_logger.update(mom=mom)
        metric_logger.update(last_layer_lr=last_layer_lr)
        metric_logger.update(current_batch_size=current_batch_size)
        metric_logger.update(total_loss=losses_reduced, **loss_dict_reduced)

        # checkpointing and testing
        if cfg.evaluation.eval_period_iterations > 0 and (iteration + 1) % cfg.evaluation.eval_period_iterations == 0:
            do_test(cfg, model, f"training_{iteration}")
            torch.cuda.synchronize()
        periodic_checkpointer.step(iteration)

        iteration = iteration + 1

    metric_logger.synchronize_between_processes()
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


def main(args):
    cfg = setup_3d(args, require_dataset=not args.eval_only)

    model = SSLMetaArch(cfg).to(torch.device("cuda"))
    model.prepare_for_distributed_training()

    logger.info("Model:\n{}".format(model))
    if args.eval_only:
        iteration = (
            FSDPCheckpointer(model, save_dir=cfg.train.output_dir)
            .resume_or_load(cfg.MODEL.WEIGHTS, resume=not args.no_resume)
            .get("iteration", -1)
            + 1
        )
        return do_test(cfg, model, f"manual_{iteration}")

    do_train(cfg, model, resume=not args.no_resume)


if __name__ == "__main__":
    args = get_args_parser(add_help=True).parse_args()
    main(args)
