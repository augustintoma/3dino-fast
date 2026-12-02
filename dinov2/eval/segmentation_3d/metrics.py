# Author: Tony Xu
#
# This code is licensed under the CC BY-NC-ND 4.0 license
# found in the LICENSE file in the root directory of this source tree.

from monai.metrics import DiceMetric
from monai.metrics.utils import do_metric_reduction
from monai.transforms import AsDiscrete, Compose, Activations
from monai.data import decollate_batch


def reduce_batch(dice_metric, dice):
    """Reduce the Dice scores of one batch as dice_metric.aggregate() does in a single process.

    In a distributed run aggregate() gathers the batches that the ranks are evaluating at that moment and returns
    the mean over all of them on every rank, which is not the metric of this rank's batch.
    """
    return do_metric_reduction(dice, dice_metric.reduction)[0]


class BTCVMetrics:

    def __init__(self):
        self.post_label = AsDiscrete(to_onehot=14)
        self.post_pred = AsDiscrete(argmax=True, to_onehot=14)
        self.dice_metric = DiceMetric(include_background=True, reduction="mean", get_not_nans=False)
        self.dice_metric_batch = DiceMetric(include_background=True, reduction="mean_batch", get_not_nans=False)

    def __call__(self, pred, target):
        target_list = decollate_batch(target)
        target_list = [self.post_label(t) for t in target_list]
        pred_list = decollate_batch(pred)
        pred_list = [self.post_pred(p) for p in pred_list]

        dice = self.dice_metric(y_pred=pred_list, y=target_list)
        dice_batch = self.dice_metric_batch(y_pred=pred_list, y=target_list)

        avg_dice = reduce_batch(self.dice_metric, dice).item()
        class_dice = reduce_batch(self.dice_metric_batch, dice_batch)
        class_dice = [d.item() for d in class_dice]

        self.dice_metric.reset()
        self.dice_metric_batch.reset()

        return avg_dice, class_dice


class BraTSMetrics:

    def __init__(self):
        self.post_pred = Compose([Activations(sigmoid=True), AsDiscrete(threshold=0.5)])
        self.dice_metric = DiceMetric(include_background=True, reduction="mean")
        self.dice_metric_batch = DiceMetric(include_background=True, reduction="mean_batch")

    def __call__(self, pred, target):
        pred_list = decollate_batch(pred)
        pred_list = [self.post_pred(p) for p in pred_list]

        dice = self.dice_metric(y_pred=pred_list, y=target)
        dice_batch = self.dice_metric_batch(y_pred=pred_list, y=target)

        avg_dice = reduce_batch(self.dice_metric, dice).item()
        class_dice = reduce_batch(self.dice_metric_batch, dice_batch)
        metric_tc = class_dice[0].item()
        metric_wt = class_dice[1].item()
        metric_et = class_dice[2].item()

        self.dice_metric.reset()
        self.dice_metric_batch.reset()

        return avg_dice, (metric_tc, metric_wt, metric_et)


class LASEGMetrics(BTCVMetrics):

    def __init__(self):
        super().__init__()
        self.post_label = AsDiscrete(to_onehot=2)
        self.post_pred = AsDiscrete(argmax=True, to_onehot=2)


def get_metric(dataset_name):
    if dataset_name == "BTCV":
        return BTCVMetrics()
    elif dataset_name == "BraTS":
        return BraTSMetrics()
    elif dataset_name == "LA-SEG":
        return LASEGMetrics()
    elif dataset_name == "TDSC-ABUS":
        return LASEGMetrics()  # same as LA-SEG
    else:
        raise ValueError(f"Unknown dataset name: {dataset_name}")
