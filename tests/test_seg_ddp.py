"""Segmentation fine-tuning on one rank and on two (DistributedDataParallel).

do_finetune runs on a stand-in model and on synthetic cases. Every rank is a process of its own in a
torch.distributed process group: the Gloo backend on CPU, NCCL in the CUDA test. A rank writes what it observed to a
JSON report, and the tests compare the reports with the files that the run left behind.

Each rank is given an output directory of its own, so that the files show which rank wrote them.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys
import time
import traceback
import warnings

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import pytest
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from dinov2.eval import segmentation3d
from dinov2.eval.segmentation_3d.metrics import get_metric


IMAGE_SIZE = 8
NUM_CLASSES = 2  # background and foreground, as in LA-SEG
# 5 validation and 3 test cases: on two ranks the distributed sampler repeats a case to give both ranks as many
NUM_CASES = {"train": 4, "val": 5, "test": 3}
CROPS_PER_CASE = 2
EPOCHS, EPOCH_LENGTH, EVAL_ITERS = 2, 3, 3
MAX_ITER = EPOCHS * EPOCH_LENGTH
TIMEOUT = 120  # seconds for all the ranks of a run; a run takes a few seconds


def make_case(split, index):
    generator = torch.Generator().manual_seed(100 * list(NUM_CASES).index(split) + index)
    # validation and test cases differ in size, like real volumes: the longer ones take two windows
    depth = IMAGE_SIZE if split == "train" else IMAGE_SIZE + 4 * (index % 2)
    image = 4 * torch.randn(1, depth, IMAGE_SIZE, IMAGE_SIZE, generator=generator)
    # The validation labels are the opposite of what training teaches, so that validation gets worse while training
    # goes on: the best weights are then not the last ones, and the other ranks need them from rank zero for the test
    label = image < 0 if split == "val" else image > 0
    return {"image": image, "label": label.float()}


class Crops(torch.utils.data.Dataset):
    """Training cases: a list of crops each, as RandCropByPosNegLabeld returns them."""

    def __init__(self, minimum_size, loaded):
        self.minimum_size = minimum_size
        self.loaded = loaded

    def __len__(self):
        return max(NUM_CASES["train"], self.minimum_size)

    def __getitem__(self, index):
        index = int(index) % NUM_CASES["train"]
        self.loaded.append(index)
        return [make_case("train", CROPS_PER_CASE * index + crop) for crop in range(CROPS_PER_CASE)]


class Cases(torch.utils.data.Dataset):
    """Validation or test cases; records which cases were loaded, in that order."""

    def __init__(self, split, loaded):
        self.split = split
        self.loaded = loaded

    def __len__(self):
        return NUM_CASES[self.split]

    def __getitem__(self, index):
        self.loaded.append((self.split, index))
        return make_case(self.split, index)


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Conv3d(1, 4, kernel_size=1)
        # like the mask token of the ViT: a parameter that no segmentation head uses
        self.mask_token = nn.Parameter(torch.zeros(1, 4))

    def forward(self, x):
        return self.embed(x)


class TinyHead(nn.Module):
    """Stands in for the decoders, which take too long for a test of the loop."""

    def __init__(self, feature_model, input_channels, image_size, num_classes, autocast_ctx):
        super().__init__()
        self.feature_model = feature_model
        self.merge = nn.Conv3d(4, 4, kernel_size=1)
        self.out = nn.Conv3d(4, num_classes, kernel_size=1)

    def forward(self, x):
        features = self.merge(self.feature_model(x))
        # gradient checkpointing, as in the ViT-Adapter: DistributedDataParallel cannot search for unused parameters
        # (find_unused_parameters) in a model that uses it
        if features.requires_grad:
            return checkpoint(self.out, features)
        return self.out(features)


class TinyBatchNormHead(TinyHead):
    """With batch norm, like the Linear decoder."""

    def __init__(self, *args):
        super().__init__(*args)
        self.bn = nn.BatchNorm3d(4)

    def forward(self, x):
        return self.out(self.bn(self.merge(self.feature_model(x))))


def run_rank(config):
    """One rank of a fine-tuning run; called in a process of its own (see run_ranks)."""
    torch.set_num_threads(1)
    warnings.simplefilter("ignore")
    rank, workdir, on_cuda = config["rank"], config["workdir"], config["backend"] == "nccl"
    if on_cuda:
        torch.cuda.set_device(rank)
    else:
        # do_finetune moves the model and the batches with .cuda(): leave them where they are
        torch.Tensor.cuda = lambda self, *args, **kwargs: self
        nn.Module.cuda = lambda self, *args, **kwargs: self
    torch.distributed.init_process_group(
        config["backend"],
        init_method=f"file://{workdir}/rendezvous",
        rank=rank,
        world_size=config["world_size"],
        timeout=datetime.timedelta(seconds=60),
    )
    # as in a real run, the ranks do not start from the same random numbers
    torch.manual_seed(rank)
    NUM_CASES["train"] = config["train_cases"]

    loaded, training_cases, losses, case_metrics, updates, created = [], [], [], [], [], {}

    def recording_head(head_class):
        def make_head(*args):
            created["model"] = head_class(*args)
            return created["model"]

        return make_head

    def recording_schedule(optimizer, **kwargs):
        optimizer.register_step_post_hook(lambda *args: updates.append(1))
        created["scheduler"] = WarmupCosineSchedule(optimizer, **kwargs)
        return created["scheduler"]

    def recording_train_iter(**kwargs):
        losses.append(train_iter(**kwargs))
        return losses[-1]

    def recording_val_iter(**kwargs):
        case_metrics.append(val_iter(**kwargs))
        return case_metrics[-1]

    train_iter, val_iter = segmentation3d.train_iter, segmentation3d.val_iter
    WarmupCosineSchedule = segmentation3d.WarmupCosineSchedule
    segmentation3d.train_iter, segmentation3d.val_iter = recording_train_iter, recording_val_iter
    segmentation3d.WarmupCosineSchedule = recording_schedule
    segmentation3d.UNETRHead = recording_head(TinyHead)
    segmentation3d.LinearDecoderHead = recording_head(TinyBatchNormHead)
    segmentation3d.make_segmentation_dataset_3d = lambda *args: (
        Crops(args[-1], training_cases), Cases("val", loaded), Cases("test", loaded), 1, NUM_CLASSES
    )

    output_dir = os.path.join(workdir, f"output_rank{rank}")
    os.makedirs(output_dir)
    if config.get("stale_checkpoint"):
        with open(os.path.join(output_dir, "best_model.pth"), "wb") as f:
            f.write(b"checkpoint from another run")
    args = argparse.Namespace(
        dataset_name="LA-SEG",
        dataset_percent=100,
        base_data_dir=None,
        cache_dir=None,
        segmentation_head=config["segmentation_head"],
        train_feature_model=config["train_feature_model"],
        epochs=config.get("epochs", EPOCHS),
        epoch_length=EPOCH_LENGTH,
        eval_iters=EVAL_ITERS,
        warmup_iters=0,
        image_size=IMAGE_SIZE,
        resize_scale=1.0,
        batch_size=config.get("batch_size", 2),
        num_workers=0,
        learning_rate=0.05,
        output_dir=output_dir,
    )
    error = None
    try:
        # FP16 on CUDA, to take autocast and the gradient scaler through DistributedDataParallel as well
        segmentation3d.do_finetune(TinyBackbone(), torch.half if on_cuda else torch.float, args)
    except Exception:
        error = traceback.format_exc()
        print(error, flush=True)

    report = {
        "error": error,
        "updates": len(updates),
        "scheduler_steps": created["scheduler"].last_epoch if "scheduler" in created else None,
        "losses": losses,
        "training_cases": training_cases,
        # one case per batch and no workers: the cases were evaluated in the order in which they were loaded
        "evaluations": [
            [split, index, dice, list(per_cls_dice)]
            for (split, index), (dice, per_cls_dice) in zip(loaded, case_metrics)
        ],
        "module_types": sorted({type(module).__name__ for module in created["model"].modules()})
        if "model" in created
        else None,
        "files": sorted(os.listdir(output_dir)),
    }
    with open(os.path.join(workdir, f"report_rank{rank}.json"), "w") as f:
        json.dump(report, f)
    return 0 if error is None else 1


def run_ranks(workdir, world_size, check=True, **config):
    """Run do_finetune on world_size ranks, a process each, and return their reports."""
    config = {"backend": "gloo", "segmentation_head": "UNETR", "train_feature_model": False, **config}
    config.setdefault("train_cases", NUM_CASES["train"])
    config.update(world_size=world_size, workdir=str(workdir))
    env = dict(os.environ, OMP_NUM_THREADS="1", XFORMERS_DISABLED="1")
    logs = [open(os.path.join(workdir, f"rank{rank}.log"), "w") for rank in range(world_size)]
    processes = [
        subprocess.Popen(
            [sys.executable, __file__, json.dumps(dict(config, rank=rank))],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        for rank, log in enumerate(logs)
    ]
    try:
        deadline = time.monotonic() + TIMEOUT
        while any(process.poll() is None for process in processes) and time.monotonic() < deadline:
            if any(process.poll() not in (None, 0) for process in processes):
                # a rank whose peer has failed may wait for it forever: give it a moment to fail as well
                deadline = min(deadline, time.monotonic() + 10)
            time.sleep(0.05)
    finally:
        for process, log in zip(processes, logs):
            if process.poll() is None:
                process.kill()
            process.wait()
            log.close()

    output = ""
    for rank in range(world_size):
        with open(os.path.join(workdir, f"rank{rank}.log")) as f:
            output += f"\n--- rank {rank} (exit code {processes[rank].returncode})\n{f.read()[-3000:]}"
    reports = []
    for rank in range(world_size):
        report_path = os.path.join(workdir, f"report_rank{rank}.json")
        assert os.path.exists(report_path), output
        with open(report_path) as f:
            reports.append(json.load(f))
    if check:
        assert [process.returncode for process in processes] == [0] * world_size, output
    return reports


def load_results(workdir, rank=0):
    with open(os.path.join(workdir, f"output_rank{rank}", "results.json")) as f:
        return json.load(f)


def check_every_case_is_counted_once(reports, results, tolerance=0.0):
    """The metrics in results.json are the means over the cases of the split, each case counted once, summed in
    the order of the dataset as a single process does."""
    logged = {
        "val": list(zip(results["val_dice_list"], results["val_per_cls_dice_list"])),
        "test": [(results["test_dice"], results["test_per_cls_dice"])],
    }
    for split, rounds in logged.items():
        num_cases = NUM_CASES[split]
        cases_per_rank = -(-num_cases // len(reports))  # the sampler gives every rank the same number of cases
        evaluations = [[e for e in report["evaluations"] if e[0] == split] for report in reports]
        assert [len(e) for e in evaluations] == [cases_per_rank * len(rounds)] * len(reports)

        for round_index, (dice, per_cls_dice) in enumerate(rounds):
            cases = {}
            for rank_evaluations in evaluations:
                first = round_index * cases_per_rank
                for _, index, case_dice, case_per_cls_dice in rank_evaluations[first:first + cases_per_rank]:
                    values = [case_dice, *case_per_cls_dice]
                    # a case that the sampler repeated on another rank: the ranks hold the same weights
                    assert cases.setdefault(index, values) == pytest.approx(values, rel=0, abs=tolerance)
            assert sorted(cases) == list(range(num_cases))
            expected = [sum(values) / num_cases for values in zip(*(cases[index] for index in range(num_cases)))]
            assert [dice, *per_cls_dice] == pytest.approx(expected, rel=1e-12)


@pytest.fixture(scope="module")
def single_process_run(tmp_path_factory):
    workdir = tmp_path_factory.mktemp("single_process")
    (report,) = run_ranks(workdir, world_size=1)
    return report, load_results(workdir)


def test_single_process_run_makes_the_configured_number_of_updates(single_process_run):
    report, _ = single_process_run
    assert len(report["losses"]) == MAX_ITER
    assert report["updates"] == MAX_ITER
    assert report["scheduler_steps"] == MAX_ITER


def test_logged_loss_is_the_mean_over_the_updates_since_the_last_validation(single_process_run):
    report, results = single_process_run
    losses = report["losses"]
    # validation follows the first update, then every eval_iters updates, and the last update
    assert results["iters_list"] == [0, 3, 6]
    expected = [losses[0], sum(losses[1:4]) / 3, sum(losses[4:6]) / 2]
    assert results["train_loss_list"] == pytest.approx(expected, rel=1e-12)


def test_single_process_run_counts_every_case_once_and_keeps_batch_norm(single_process_run, tmp_path):
    report, results = single_process_run
    assert report["files"] == ["best_model.pth", "results.json"]
    check_every_case_is_counted_once([report], results)

    (report,) = run_ranks(tmp_path, world_size=1, segmentation_head="Linear")
    assert "BatchNorm3d" in report["module_types"]
    assert "SyncBatchNorm" not in report["module_types"]
    check_every_case_is_counted_once([report], load_results(tmp_path))


@pytest.mark.parametrize("dataset_name, num_classes", [("BTCV", 14), ("BraTS", 3), ("LA-SEG", 2)])
def test_metrics_of_a_batch_are_what_monai_aggregates_in_a_single_process(dataset_name, num_classes):
    # The metric classes reduce the Dice scores of a batch themselves: on several ranks DiceMetric.aggregate() returns
    # the mean over the batches of all ranks. In one process, as here, the two are the same.
    metric = get_metric(dataset_name)
    generator = torch.Generator().manual_seed(0)
    pred = torch.randn(2, num_classes, 6, 6, 6, generator=generator)
    if dataset_name == "BraTS":
        target = (torch.rand(2, num_classes, 6, 6, 6, generator=generator) > 0.5).float()
        target[0, 1] = 0  # the first case lacks a class: its Dice is NaN, which the reductions leave out
        y = target
    else:
        target = torch.randint(0, num_classes, (2, 1, 6, 6, 6), generator=generator).float()
        target[0][target[0] == 1] = 0
        y = [metric.post_label(case_target) for case_target in target]
    y_pred = [metric.post_pred(case_pred) for case_pred in pred]
    expected = []
    for dice_metric in (metric.dice_metric, metric.dice_metric_batch):
        dice_metric(y_pred=y_pred, y=y)
        expected.append(dice_metric.aggregate())
        dice_metric.reset()

    dice, per_cls_dice = metric(pred, target)

    assert dice == expected[0].item()
    assert list(per_cls_dice) == expected[1].tolist()
    assert all(value == value for value in per_cls_dice)  # no NaN


def single_process_test_metrics(checkpoint_path):
    """Test metrics of a checkpoint, computed by one process over all the cases, without a sampler."""
    model = TinyHead(TinyBackbone(), 1, IMAGE_SIZE, NUM_CLASSES, None)
    model.load_state_dict(torch.load(checkpoint_path))
    model.eval()
    metric = get_metric("LA-SEG")
    rows = []
    with torch.no_grad():
        for index in range(NUM_CASES["test"]):
            batch = {key: value[None] for key, value in make_case("test", index).items()}
            dice, per_cls_dice = segmentation3d.val_iter(
                model, batch, metric, (IMAGE_SIZE,) * 3, batch_size=2, overlap=0.75
            )
            rows.append([dice, *per_cls_dice])
    return [sum(values) / len(rows) for values in zip(*rows)]


@pytest.mark.parametrize("train_feature_model", [False, True], ids=["frozen_backbone", "trained_backbone"])
def test_two_ranks_count_every_case_once_and_only_rank_zero_writes(tmp_path, monkeypatch, train_feature_model):
    reports = run_ranks(tmp_path, world_size=2, train_feature_model=train_feature_model)

    for report in reports:
        assert len(report["losses"]) == MAX_ITER
        assert report["updates"] == MAX_ITER
        assert report["scheduler_steps"] == MAX_ITER
    assert reports[0]["files"] == ["best_model.pth", "results.json"]
    assert reports[1]["files"] == []

    results = load_results(tmp_path)
    assert results["iters_list"] == [0, 3, 6]
    # 5 cases on 2 ranks: 6 evaluations per validation, one of them of a case that the other rank evaluates too
    assert len(reports[0]["evaluations"]) == len(reports[1]["evaluations"]) == 3 * 3 + 2
    check_every_case_is_counted_once(reports, results)

    # The best validation is the first one (see make_case), so that the ranks could only evaluate the same weights
    # in the test (which check_every_case_is_counted_once has compared) with the checkpoint of rank zero
    assert results["val_dice_list"][0] == max(results["val_dice_list"])
    assert results["val_dice_list"][0] > results["val_dice_list"][-1]
    # a single process that evaluates the checkpoint gets the test metrics of the two ranks
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    expected = single_process_test_metrics(os.path.join(tmp_path, "output_rank0", "best_model.pth"))
    assert [results["test_dice"], *results["test_per_cls_dice"]] == pytest.approx(expected, rel=1e-9)


def test_batch_norm_becomes_sync_batch_norm_on_two_ranks(tmp_path):
    reports = run_ranks(tmp_path, world_size=2, check=False, segmentation_head="Linear")
    for report in reports:
        assert "SyncBatchNorm" in report["module_types"]
        assert "BatchNorm3d" not in report["module_types"]
        # PyTorch 2.0 has no SyncBatchNorm on CPU and DistributedDataParallel refuses the model there: the run
        # goes no further without CUDA (test_cuda_two_ranks_train_and_evaluate_with_nccl trains this model)
        assert report["error"] is None or "SyncBatchNorm layers only work with GPU modules" in report["error"]


@pytest.mark.parametrize("num_cases", [1, 5])
def test_every_training_case_is_used_across_ranks(tmp_path, num_cases):
    reports = run_ranks(tmp_path, world_size=2, train_cases=num_cases, batch_size=1)
    assert all(len(report["training_cases"]) == MAX_ITER for report in reports)
    assert {case for report in reports for case in report["training_cases"]} == set(range(num_cases))


@pytest.mark.parametrize("stale_checkpoint", [False, True])
def test_zero_updates_evaluates_current_weights(tmp_path, stale_checkpoint):
    reports = run_ranks(tmp_path, world_size=2, epochs=0, stale_checkpoint=stale_checkpoint)
    assert all(report["updates"] == 0 for report in reports)
    results = load_results(tmp_path)
    assert results["val_dice_list"] == []
    check_every_case_is_counted_once(reports, results)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_two_ranks_train_and_evaluate_with_nccl(tmp_path):
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two GPUs, one for each rank")

    # the model with batch norm: SyncBatchNorm, FP16 autocast and the gradient scaler under DistributedDataParallel
    reports = run_ranks(tmp_path, world_size=2, backend="nccl", segmentation_head="Linear")

    for report in reports:
        assert len(report["losses"]) == MAX_ITER
        assert all(loss == loss for loss in report["losses"])  # no NaN
        # the gradient scaler may skip updates, on both ranks alike, and the schedule waits for them
        assert report["updates"] == report["scheduler_steps"] == reports[0]["updates"]
        assert report["updates"] <= MAX_ITER
        assert "SyncBatchNorm" in report["module_types"]
        assert "BatchNorm3d" not in report["module_types"]
    assert reports[0]["files"] == ["best_model.pth", "results.json"]
    assert reports[1]["files"] == []
    # two GPUs need not agree to the last bit on the case that both ranks evaluate
    check_every_case_is_counted_once(reports, load_results(tmp_path), tolerance=0.02)


if __name__ == "__main__":
    sys.exit(run_rank(json.loads(sys.argv[1])))
