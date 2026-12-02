# Author: Tony Xu
#
# This code is licensed under the CC BY-NC-ND 4.0 license
# found in the LICENSE file in the root directory of this source tree.

from dinov2.data.loaders import make_segmentation_dataset_3d, preprocessing_cache_dir
from dinov2.data import DictDatasetWithIndex, SamplerType, make_data_loader
import dinov2.distributed as distributed
from dinov2.eval.segmentation_3d.segmentation_heads import UNETRHead, LinearDecoderHead, ViTAdapterUNETRHead
from dinov2.eval.setup import get_args_parser, setup_and_build_model_3d
from dinov2.eval.segmentation_3d.augmentations import make_transforms
from dinov2.eval.segmentation_3d.metrics import get_metric
from dinov2.eval.utils import all_gather_and_flatten

import torch
from torch.nn.parallel import DistributedDataParallel
import json
import logging
import os
from functools import partial
from monai.losses import DiceCELoss, DiceLoss
from monai.inferers import sliding_window_inference
from monai.data.utils import list_data_collate
from monai.optimizers import WarmupCosineSchedule


def add_seg_args(parser):
    parser.add_argument(
        "--dataset-name",
        type=str,
        help="Name of finetuning dataset",
    )
    parser.add_argument(
        "--dataset-percent",
        type=int,
        help="Percent of finetuning dataset to use",
        default=100
    )
    parser.add_argument(
        "--base-data-dir",
        type=str,
        help="Base data directory for finetuning dataset",
    )
    parser.add_argument(
        "--segmentation-head",
        type=str,
        help="Segmentation head",
    )
    parser.add_argument(
        "--train-feature-model",
        action="store_true",
        help="Freeze feature model or not",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        help="Total epochs",
    )
    parser.add_argument(
        "--epoch-length",
        type=int,
        help="Iterations to perform per epoch",
    )
    parser.add_argument(
        "--eval-iters",
        type=int,
        help="Iterations to perform per evaluation",
    )
    parser.add_argument(
        "--warmup-iters",
        type=int,
        help="Warmup iterations",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        help="Image side length",
    )
    parser.add_argument(
        "--resize-scale",
        type=float,
        help="Scale factor for resizing images",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        help="Batch size",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        help="Number of workers for data loading",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        help="Learning rate",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        help="path to cache directory for monai persistent dataset"
    )

    return parser


def make_mixed_precision(autocast_dtype):
    """Autocast factory and gradient scaler for the configured dtype (see get_autocast_dtype).

    Autocast is on for FP16 and BF16 and off for FP32. Only FP16 gets a gradient scaler: BF16 has the exponent
    range of FP32, so its gradients do not underflow.
    """
    autocast_ctx = partial(torch.cuda.amp.autocast, enabled=autocast_dtype != torch.float, dtype=autocast_dtype)
    scaler = torch.cuda.amp.GradScaler() if autocast_dtype == torch.half else None
    return autocast_ctx, scaler


def forward_fp32(model, x, autocast_ctx=None):
    """Forward pass under the configured autocast; the logits are returned in FP32 for the losses and metrics."""
    if autocast_ctx is None:
        return model(x).float()
    with autocast_ctx():
        logits = model(x)
    return logits.float()


def train_iter(model, batch, optimizer, scheduler, loss_function, scaler, autocast_ctx=None):
    x = batch["image"].cuda(non_blocking=True)
    y = batch["label"].cuda(non_blocking=True)
    optimizer.zero_grad(set_to_none=True)
    logits = forward_fp32(model, x, autocast_ctx)
    # Compute Dice/CE loss in FP32 for numerical stability while keeping forward/backward in AMP
    loss = loss_function(logits, y)
    if scaler is None:
        loss.backward()
        optimizer.step()
        scheduler.step()
    else:
        scaler.scale(loss).backward()
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        # scaler.step() skips optimizer.step() when a gradient is inf/NaN, and update() then lowers the scale:
        # a skipped update must not use up a step of the learning-rate schedule
        if scaler.get_scale() >= scale:
            scheduler.step()
    return loss.item()


def val_iter(model, batch, metric, image_size, batch_size, overlap=0.5, autocast_ctx=None):
    x = batch["image"].cuda(non_blocking=True)
    y = batch["label"].cuda(non_blocking=True)
    # Each window is predicted under autocast and returned in FP32, so that the windows are blended in FP32
    predictor = partial(forward_fp32, model, autocast_ctx=autocast_ctx)
    logits = sliding_window_inference(x, image_size, batch_size, predictor, overlap=overlap)

    iter_metric = metric(logits.float(), y)
    return iter_metric


def evaluate(model, loader, metric, image_size, batch_size, overlap, autocast_ctx=None):
    """Mean Dice and per-class Dice over the cases of the loader's dataset, each case counted once.

    The loader yields one case per batch, with its index in the dataset under "index" (DictDatasetWithIndex), and
    with several ranks only the cases of this rank. The distributed sampler gives every rank the same number of
    cases: it repeats cases from the start of the dataset when their number is not a multiple of the number of ranks.
    """
    case_metrics = []
    with torch.no_grad():
        for batch in loader:
            dice, per_cls_dice = val_iter(
                model=model,
                batch=batch,
                image_size=image_size,
                batch_size=batch_size,
                metric=metric,
                overlap=overlap,
                autocast_ctx=autocast_ctx,
            )
            case_metrics.append([batch["index"].item(), dice, *per_cls_dice])

    if distributed.get_global_size() > 1:
        # one row per case, in the order of the ranks; float64 holds the indices and the metrics exactly
        case_metrics = all_gather_and_flatten(torch.tensor(case_metrics, dtype=torch.float64).cuda()).tolist()
    # of a case that was repeated for another rank, the row of the first rank counts
    per_case = {}
    for index, *values in case_metrics:
        per_case.setdefault(int(index), values)
    if sorted(per_case) != list(range(len(loader.dataset))):
        raise RuntimeError(f"evaluated cases {sorted(per_case)} of {len(loader.dataset)}")
    # summed in the order of the dataset, whatever the number of ranks
    dice, *per_cls_dice = [sum(values) / len(per_case) for values in zip(*(per_case[i] for i in sorted(per_case)))]
    return dice, per_cls_dice


def do_finetune(feature_model, autocast_dtype, args):

    # get transforms, dataset, dataloaders
    min_int = -1.0
    train_transforms, val_transforms = make_transforms(
        args.dataset_name,
        args.image_size,
        args.resize_scale,
        min_int=min_int
    )
    cache_dir = preprocessing_cache_dir(
        args.cache_dir,
        "seg",
        args.dataset_name,
        image_size=args.image_size,
        resize_scale=args.resize_scale,
        min_int=min_int,
    )
    num_ranks = distributed.get_global_size()
    train_ds, val_ds, test_ds, input_channels, num_classes = make_segmentation_dataset_3d(
        args.dataset_name,
        args.dataset_percent,
        args.base_data_dir,
        train_transforms,
        val_transforms,
        cache_dir,
        max(args.batch_size, num_ranks)
    )
    train_loader = make_data_loader(
        dataset=train_ds,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=True,
        seed=0,
        sampler_type=SamplerType.INFINITE,
        drop_last=False,
        persistent_workers=(args.num_workers > 0),
        collate_fn=list_data_collate
    )
    val_loader = make_data_loader(
        dataset=DictDatasetWithIndex(val_ds),
        batch_size=1,
        num_workers=args.num_workers,
        shuffle=False,
        seed=0,
        sampler_type=SamplerType.DISTRIBUTED,
        drop_last=False,
        persistent_workers=(args.num_workers > 0),
        collate_fn=list_data_collate
    )
    test_loader = make_data_loader(
        dataset=DictDatasetWithIndex(test_ds),
        batch_size=1,
        num_workers=args.num_workers,
        shuffle=False,
        seed=0,
        sampler_type=SamplerType.DISTRIBUTED,
        drop_last=False,
        persistent_workers=False,
        collate_fn=list_data_collate
    )

    # get model
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    autocast_ctx, scaler = make_mixed_precision(autocast_dtype)
    if args.segmentation_head == 'UNETR':
        seg_model = UNETRHead(feature_model, input_channels, args.image_size, num_classes, autocast_ctx)
    elif args.segmentation_head == 'Linear':
        seg_model = LinearDecoderHead(feature_model, input_channels, args.image_size, num_classes, autocast_ctx)
    elif args.segmentation_head == 'ViTAdapterUNETR':
        seg_model = ViTAdapterUNETRHead(feature_model, input_channels, args.image_size, num_classes, autocast_ctx)
    else:
        raise ValueError(f"Unknown segmentation head: {args.segmentation_head}")
    if num_ranks > 1:
        # Batch norm (in the Linear head) would normalize with the statistics of one rank's batch and leave every
        # rank its own running statistics for validation. Nothing changes in a model without batch norm.
        seg_model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(seg_model)

    if args.train_feature_model:
        if args.segmentation_head == 'ViTAdapterUNETR':
            seg_model.feature_model.vit_model.train()
        else:
            seg_model.feature_model.train()

    else:
        if args.segmentation_head == 'ViTAdapterUNETR':
            seg_model.feature_model.vit_model.eval()
            for param in seg_model.feature_model.vit_model.parameters():
                param.requires_grad = False
        else:
            seg_model.feature_model.eval()
            for param in seg_model.feature_model.parameters():
                param.requires_grad = False

    trainable_params = [name for name, param in seg_model.named_parameters() if param.requires_grad]
    print(f"Trainable parameters: {trainable_params}")

    # get optimizer, scheduler, loss function, metric
    optimizer = torch.optim.AdamW(filter(lambda x: x.requires_grad, seg_model.parameters()), lr=args.learning_rate)
    max_iter = args.epochs * args.epoch_length
    scheduler = WarmupCosineSchedule(
        optimizer,
        warmup_steps=args.warmup_iters,
        t_total=max_iter
    )

    if args.dataset_name == 'BTCV' or args.dataset_name == 'LA-SEG' or args.dataset_name == 'TDSC-ABUS':
        loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)
    elif args.dataset_name == 'BraTS':
        loss_fn = DiceLoss(smooth_nr=0, smooth_dr=1e-5, squared_pred=True, to_onehot_y=False, sigmoid=True)
    else:
        raise ValueError(f"Unknown dataset name: {args.dataset_name}")

    dice_metric = get_metric(args.dataset_name)

    seg_model.cuda()
    loss_fn.cuda()

    # train_model is what the training step calls: with several ranks it averages the gradients over them.
    # seg_model stays the module itself, for evaluation and for checkpoints with the same keys as before.
    train_model = seg_model
    if num_ranks > 1:
        # A trained ViT has parameters that no head uses (mask_token; its last norm under the ViT-Adapter), which
        # DDP only accepts when it is told. find_unused_parameters does not work with the gradient checkpointing
        # of the ViT-Adapter; static_graph does: the set of used parameters is the same in every iteration.
        train_model = DistributedDataParallel(seg_model, static_graph=args.train_feature_model)

    best_val_dice = -1
    best_path = os.path.join(args.output_dir, "best_model.pth")
    train_loss_sum = 0
    num_updates = 0
    iters_list = []
    train_loss_list = []
    val_dice_list = []
    val_per_cls_dice_list = []

    train_batches = iter(train_loader)
    for it in range(max_iter + 1):

        # The schedule has max_iter updates, at it = 0 ... max_iter - 1. At it == max_iter the loop used to train
        # once more; only its validation is left, which now follows the last update (when eval_iters divides
        # max_iter, as before).
        if it < max_iter:
            # train for one iteration
            train_loss = train_iter(
                model=train_model,
                batch=next(train_batches),
                optimizer=optimizer,
                scheduler=scheduler,
                loss_function=loss_fn,
                scaler=scaler,
                autocast_ctx=autocast_ctx,
            )
            train_loss_sum += train_loss
            num_updates += 1

            if it % 100 == 0:
                print(f"[Iter {it}], Train loss: {train_loss}", flush=True)

        # no second validation of the same weights (eval_iters == 1)
        if it % args.eval_iters == 0 and num_updates > 0:
            # valdation
            seg_model.eval()
            avg_val_dice, avg_per_cls_val_dice = evaluate(
                model=seg_model,
                loader=val_loader,
                image_size=(args.image_size,) * 3,
                batch_size=args.batch_size,
                metric=dice_metric,
                overlap=0.,
                autocast_ctx=autocast_ctx,
            )
            # the first validation follows one update, the last one eval_iters - 1
            avg_train_loss = train_loss_sum / num_updates

            train_loss_list.append(avg_train_loss)
            val_dice_list.append(avg_val_dice)
            val_per_cls_dice_list.append(avg_per_cls_val_dice)
            iters_list.append(it)
            train_loss_sum = 0
            num_updates = 0

            print(f"[Iter {it}], Train loss: {avg_train_loss}, Val dice: {avg_val_dice}")
            print(f"Val per class dice: {avg_per_cls_val_dice}")

            # save best model
            if avg_val_dice > best_val_dice:
                best_val_dice = avg_val_dice
                print(f"Saving best model with val dice: {best_val_dice} on iter: {it}")
                if distributed.is_main_process():
                    torch.save(seg_model.state_dict(), best_path)

            # set back to train mode
            seg_model.train()
            if not args.train_feature_model:
                if args.segmentation_head == 'ViTAdapterUNETR':
                    seg_model.feature_model.vit_model.eval()
                else:
                    seg_model.feature_model.eval()

    # test
    if distributed.is_main_process():
        if best_val_dice > -1 and os.path.isfile(best_path):
            seg_model.load_state_dict(torch.load(best_path, map_location="cpu"))
        else:
            logging.getLogger("dinov2").warning("No best checkpoint for this run. Testing the final weights.")
    if num_ranks > 1:
        # the other ranks have written no checkpoint: they take the best weights from rank zero
        for tensor in seg_model.state_dict().values():
            torch.distributed.broadcast(tensor, src=0)
    seg_model.eval()

    avg_test_dice, avg_per_cls_test_dice = evaluate(
        model=seg_model,
        loader=test_loader,
        image_size=(args.image_size,) * 3,
        batch_size=args.batch_size,
        metric=dice_metric,
        overlap=0.75,
        autocast_ctx=autocast_ctx,
    )

    print(f"Test dice: {avg_test_dice}")
    print(f"Test per class dice: {avg_per_cls_test_dice}")

    if not distributed.is_main_process():
        return  # rank zero alone writes the results
    with open(f'{args.output_dir}/results.json', 'w') as fp:
        json.dump({
            'iters_list': iters_list,
            'train_loss_list': train_loss_list,
            'val_dice_list': val_dice_list,
            'val_per_cls_dice_list': val_per_cls_dice_list,
            'test_dice': avg_test_dice,
            'test_per_cls_dice': avg_per_cls_test_dice,
        }, fp)


def main(args):
    feature_model, autocast_dtype = setup_and_build_model_3d(args)
    do_finetune(feature_model, autocast_dtype, args)


if __name__ == "__main__":
    args = add_seg_args(get_args_parser(add_help=True)).parse_args()
    main(args)
