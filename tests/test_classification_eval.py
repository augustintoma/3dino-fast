"""Tests for linear classification evaluation (dinov2/eval/linear3d.py): the precision of the frozen backbone and
of the linear heads, the test predictions and their export, and the selection of the best head and checkpoint."""

import contextlib
import faulthandler
import importlib.metadata
import importlib.util
import itertools
import json
import os
import socket
import sys
import time
import types
from functools import partial

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

if importlib.util.find_spec("pkg_resources") is None:
    # torchmetrics 0.10.3 imports these two names from pkg_resources, which recent setuptools no longer ship
    _pkg_resources = types.ModuleType("pkg_resources")
    _pkg_resources.DistributionNotFound = importlib.metadata.PackageNotFoundError
    _pkg_resources.get_distribution = lambda name: types.SimpleNamespace(version=importlib.metadata.version(name))
    sys.modules["pkg_resources"] = _pkg_resources

import nibabel as nib
import numpy as np
import pytest
import torch
import torch.multiprocessing as mp
import torch.nn as nn
from fvcore.common.checkpoint import Checkpointer
from monai.data import MetaTensor, list_data_collate

from dinov2.data import DictDatasetWithIndex, SamplerType, make_data_loader
from dinov2.data.samplers import ShardedInfiniteSampler
import dinov2.distributed as distributed
from dinov2.eval import linear3d  # not "from ... import test_on_datasets": pytest would collect it as a test
from dinov2.eval.metrics import MetricType, build_metric
from dinov2.eval.utils import ModelWithIntermediateLayers, gather_by_sample_id
from dinov2.models.vision_transformer import DinoVisionTransformer3d


BATCH_SIZE = 4
NUM_CLASSES = 3
TOKEN_DIM = 8


def _redirect_cuda_to_cpu(set_attribute=setattr):
    """linear3d.py addresses the current CUDA device directly: keep everything on the CPU, with or without CUDA."""
    set_attribute(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    set_attribute(torch.cuda, "current_device", lambda: torch.device("cpu"))
    set_attribute(torch.cuda, "synchronize", lambda *args, **kwargs: None)
    # no pinned memory in the data loaders and no CUDA memory statistics in the logs
    set_attribute(torch.cuda, "is_available", lambda: False)


@pytest.fixture
def on_cpu(monkeypatch):
    _redirect_cuda_to_cpu(monkeypatch.setattr)


def _autocast_enabled():
    return torch.is_autocast_enabled() or torch.is_autocast_cpu_enabled()


class TinyBackbone(nn.Module):
    """Stand-in for the ViT: linear blocks over (batch, tokens, dim) inputs whose first token is the class token."""

    def __init__(self, depth=4):
        super().__init__()
        self.blocks = nn.ModuleList(nn.Linear(TOKEN_DIM, TOKEN_DIM) for _ in range(depth))
        self.autocast_states = set()

    def get_intermediate_layers(self, x, n=1, return_class_token=False):
        self.autocast_states.add(_autocast_enabled())
        outputs = []
        for block in self.blocks:
            x = block(x)
            outputs.append(x)
        return tuple((output[:, 1:], output[:, 0]) for output in outputs[-n:])


class SyntheticDataset(torch.utils.data.Dataset):
    """Yields dicts with a MetaTensor image and its label, like the MONAI datasets of run_eval_linear."""

    def __init__(self, images, labels):
        self.images = images
        self.labels = labels

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        return {"image": MetaTensor(self.images[index]), "label": int(self.labels[index])}


def _make_tiny_problem(n_samples, autocast_ctx=contextlib.nullcontext):
    """A frozen stand-in backbone and a dataset of token sequences; the same in every process."""
    torch.manual_seed(0)
    backbone = TinyBackbone().cuda()
    feature_model = ModelWithIntermediateLayers(backbone, 4, autocast_ctx)
    dataset = SyntheticDataset(torch.randn(n_samples, 5, TOKEN_DIM), torch.arange(n_samples) % NUM_CLASSES)
    return backbone, feature_model, dataset


def _make_classifiers(feature_model, dataset):
    sample_output = feature_model(dataset[0]["image"].unsqueeze(0).cuda())
    return linear3d.setup_linear_classifiers(sample_output, [1, 4], [1e-3, 1e-2], BATCH_SIZE, NUM_CLASSES)


def _make_metric():
    return build_metric(MetricType.MEAN_ACCURACY, num_classes=NUM_CLASSES, ks=(1,))


def _make_eval_loader(dataset):
    # as in run_eval_linear; without a process group there is nothing to distribute
    sampler_type = SamplerType.DISTRIBUTED if distributed.is_enabled() else None
    return make_data_loader(
        dataset=dataset,
        batch_size=BATCH_SIZE,
        num_workers=0,
        sampler_type=sampler_type,
        drop_last=False,
        shuffle=False,
    )


def _record_head_inputs(classifiers):
    """Records the dtype of what reaches every linear layer, and whether autocast is on there."""
    head_inputs = set()

    def hook(module, inputs):
        head_inputs.add((inputs[0].dtype, _autocast_enabled()))

    for classifier in linear3d.remove_ddp_wrapper(classifiers).classifiers_dict.values():
        classifier.linear.register_forward_pre_hook(hook)
    return head_inputs


def _run_linear_eval(feature_model, dataset, output_dir, max_iter, eval_period):
    """What run_eval_linear does once it has the datasets: train the heads, then test the one selected on val."""
    classifiers, param_groups = _make_classifiers(feature_model, dataset)
    head_inputs = _record_head_inputs(classifiers)
    optimizer = torch.optim.SGD(param_groups, momentum=0.9, weight_decay=0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max_iter, eta_min=0)
    train_data_loader = make_data_loader(
        dataset=dataset,
        batch_size=BATCH_SIZE,
        num_workers=0,
        shuffle=True,
        seed=0,
        sampler_type=SamplerType.SHARDED_INFINITE,
        drop_last=True,
    )
    metric = _make_metric()
    metrics_file_path = os.path.join(output_dir, "results_eval_linear.json")
    val_results, feature_model, classifiers, iteration = linear3d.eval_linear(
        feature_model=feature_model,
        linear_classifiers=classifiers,
        train_data_loader=train_data_loader,
        val_data_loader=_make_eval_loader(dataset),
        metrics_file_path=metrics_file_path,
        optimizer=optimizer,
        scheduler=scheduler,
        output_dir=str(output_dir),
        max_iter=max_iter,
        checkpoint_period=max_iter,
        running_checkpoint_period=max_iter,
        eval_period=eval_period,
        metric=metric,
        checkpointer=Checkpointer(
            classifiers,
            str(output_dir),
            save_to_disk=distributed.is_main_process(),
            optimizer=optimizer,
            scheduler=scheduler,
        ),
        start_iter=0,
    )
    test_results = linear3d.test_on_datasets(
        feature_model,
        classifiers,
        _make_eval_loader(DictDatasetWithIndex(dataset)),
        metric,
        metrics_file_path,
        iteration,
        val_results["best_classifier"]["name"],
    )
    return classifiers, head_inputs, val_results, test_results


def _classifier_weights(classifiers):
    return {k: v.cpu() for k, v in linear3d.remove_ddp_wrapper(classifiers).state_dict().items()}


def _assert_same_weights(weights, expected):
    assert weights.keys() == expected.keys()
    for key, value in weights.items():
        assert torch.equal(value, expected[key].cpu()), key


def _read_json_records(output_dir):
    with open(os.path.join(output_dir, "results_eval_linear.json")) as f:
        return [json.loads(line) for line in f if line.startswith("{")]


def test_backbone_runs_under_autocast_and_heads_get_fp32(on_cpu, tmp_path):
    # run_eval_linear builds the CUDA autocast context the same way; bfloat16 is the dtype CPU autocast supports
    autocast_ctx = partial(torch.autocast, "cpu", enabled=True, dtype=torch.bfloat16)
    backbone, feature_model, dataset = _make_tiny_problem(n_samples=8, autocast_ctx=autocast_ctx)

    features = feature_model(dataset.images)
    assert {tensor.dtype for tokens in features for tensor in tokens} == {torch.bfloat16}

    classifiers, head_inputs, _, _ = _run_linear_eval(feature_model, dataset, tmp_path, max_iter=4, eval_period=2)

    assert backbone.autocast_states == {True}
    # in training, validation and test: every linear layer gets float32, outside autocast
    assert head_inputs == {(torch.float32, False)}
    assert {logits.dtype for logits in classifiers(features).values()} == {torch.float32}


def test_gather_by_sample_id_keeps_the_first_occurrence_of_each_sample_in_id_order():
    sample_ids = torch.tensor([4, 2, 0, 3, 1, 0, 2])
    # row i holds the value i, in a batch as MONAI collates it: such a batch cannot be indexed with an array
    rows = list_data_collate([MetaTensor(torch.full((2,), float(i))) for i in range(7)])

    gathered_ids, gathered_rows = gather_by_sample_id(sample_ids, rows)

    assert gathered_ids.tolist() == [0, 1, 2, 3, 4]
    assert gathered_rows.tolist() == [[2.0, 2.0], [4.0, 4.0], [1.0, 1.0], [3.0, 3.0], [0.0, 0.0]]


def test_predictions_are_those_of_the_selected_head_once_per_sample_in_id_order(on_cpu, tmp_path):
    _, feature_model, dataset = _make_tiny_problem(n_samples=5)
    classifiers, _ = _make_classifiers(feature_model, dataset)
    selected = list(classifiers.classifiers_dict)[5]
    # the selected head predicts class 0 for every sample, which is right for samples 0 and 3
    classifiers.classifiers_dict[selected].linear.bias.data[0] = 10.0
    # out of order, and samples 0 and 2 twice, as when a distributed sampler pads
    data_loader = torch.utils.data.DataLoader(
        DictDatasetWithIndex(dataset), batch_size=BATCH_SIZE, sampler=[4, 2, 0, 3, 1, 0, 2]
    )

    results = linear3d.test_on_datasets(
        feature_model, classifiers, data_loader, _make_metric(), str(tmp_path / "results.json"), 0, selected
    )

    assert results["best_classifier"]["name"] == selected
    pred_dict = results["best_classifier"]["pred_dict"]
    assert pred_dict["index"] == [0, 1, 2, 3, 4]
    assert pred_dict["target"] == dataset.labels.tolist()
    logits = {name: head(feature_model(dataset.images)) for name, head in classifiers.classifiers_dict.items()}
    preds = torch.tensor(pred_dict["preds"])
    assert torch.allclose(preds, logits.pop(selected), atol=1e-6)
    assert not any(torch.allclose(preds, other, atol=1e-6) for other in logits.values())
    # 2 of the 5 samples are right; with the repeated samples it would be 3 of 7
    assert results["best_classifier"]["accuracy"] == pytest.approx(2 / 5)


def test_all_zero_validation_accuracy_still_selects_a_head(on_cpu, tmp_path):
    _, feature_model, dataset = _make_tiny_problem(n_samples=5)
    classifiers, _ = _make_classifiers(feature_model, dataset)
    for classifier in classifiers.classifiers_dict.values():
        classifier.linear.weight.data.zero_()
        classifier.linear.bias.data.copy_(torch.tensor([1.0, 0.0, 0.0]))  # every head predicts class 0
    dataset.labels = torch.ones(5, dtype=torch.long)  # and no sample is of class 0
    metric, metrics_file_path = _make_metric(), str(tmp_path / "results.json")

    val_results = linear3d.evaluate_linear_classifiers(
        feature_model, classifiers, _make_eval_loader(dataset), metric, metrics_file_path, 0
    )

    assert val_results["best_classifier"]["accuracy"] == 0
    selected = val_results["best_classifier"]["name"]
    assert selected in classifiers.classifiers_dict

    test_results = linear3d.test_on_datasets(
        feature_model,
        classifiers,
        _make_eval_loader(DictDatasetWithIndex(dataset)),
        metric,
        metrics_file_path,
        0,
        selected,
    )

    assert test_results["best_classifier"]["name"] == selected
    assert test_results["best_classifier"]["accuracy"] == 0
    assert test_results["best_classifier"]["pred_dict"]["preds"] == [[1.0, 0.0, 0.0]] * 5


def test_run_without_validation_finishes_with_the_final_classifiers(on_cpu, tmp_path):
    _, feature_model, dataset = _make_tiny_problem(n_samples=7)

    # eval_period 0: no validation during training, hence no best checkpoint at the end
    classifiers, _, val_results, test_results = _run_linear_eval(
        feature_model, dataset, tmp_path, max_iter=3, eval_period=0
    )

    assert not os.path.exists(tmp_path / "best_val.pth")
    _assert_same_weights(_classifier_weights(classifiers), torch.load(tmp_path / "model_final.pth")["model"])
    assert val_results["best_classifier"]["name"] in classifiers.classifiers_dict
    assert test_results["best_classifier"]["name"] == val_results["best_classifier"]["name"]
    assert test_results["best_classifier"]["pred_dict"]["index"] == list(range(7))


def test_best_checkpoint_is_loaded_for_the_final_validation_and_test(on_cpu, tmp_path):
    _, feature_model, dataset = _make_tiny_problem(n_samples=7)

    # validation after iterations 1 and 3, training goes on until iteration 4
    classifiers, _, _, _ = _run_linear_eval(feature_model, dataset, tmp_path, max_iter=5, eval_period=2)

    weights = _classifier_weights(classifiers)
    _assert_same_weights(weights, torch.load(tmp_path / "best_val.pth")["model"])
    final_weights = torch.load(tmp_path / "model_final.pth")["model"]
    assert any(not torch.equal(value, final_weights[key]) for key, value in weights.items())


def test_run_eval_linear_without_best_checkpoint_exports_the_test_results(on_cpu, monkeypatch, tmp_path):
    # run_eval_linear asks the process group how to split the validation and test sets: here there is one process
    single_process_sampler = partial(torch.utils.data.DistributedSampler, num_replicas=1, rank=0)
    monkeypatch.setattr(torch.utils.data, "DistributedSampler", single_process_sampler)
    rng = np.random.default_rng(0)
    ages = {"training": [25, 35, 45, 55, 22, 33], "validation": [28, 38, 48], "test": [21, 31, 41, 51, 59]}
    datalist = {}
    for split, split_ages in ages.items():
        datalist[split] = []
        for i, age in enumerate(split_ages):
            image_path = str(tmp_path / f"{split}{i}_mask.nii.gz")
            nib.save(nib.Nifti1Image(rng.uniform(0, 255, (24, 24, 24)).astype(np.float32), np.eye(4)), image_path)
            datalist[split].append({"image": image_path, "label": age})
    with open(tmp_path / "ICBM_cls_datalist.json", "w") as f:
        json.dump(datalist, f)
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    torch.manual_seed(0)
    model = DinoVisionTransformer3d(img_size=32, patch_size=16, in_chans=1, embed_dim=32, depth=4, num_heads=4)

    # 3 iterations, and the first validation would be after 10: there is no best checkpoint at the end
    results = linear3d.run_eval_linear(
        model=model,
        model_name="",
        output_dir=str(output_dir),
        dataset_name="ICBM",
        dataset_percent=100,
        base_data_dir=str(tmp_path),
        batch_size=2,
        data_cache_path=None,
        image_size=32,
        epochs=1,
        epoch_length=3,
        num_workers=0,
        save_checkpoint_frequency=1,
        eval_period_iterations=10,
        learning_rates=[1e-3, 1e-2],
        autocast_dtype=torch.half,
        dataset_seed=0,
        resume=False,
    )

    assert not os.path.exists(output_dir / "best_val.pth")
    pred_dict = results["test_ICBM_pred_dict"]
    assert pred_dict["index"] == [0, 1, 2, 3, 4]
    assert pred_dict["target"] == [0, 1, 2, 3, 3]  # the age groups of the test samples
    assert len(pred_dict["preds"]) == 5 and all(len(logits) == 4 for logits in pred_dict["preds"])
    correct = torch.tensor(pred_dict["preds"]).argmax(dim=1) == torch.tensor(pred_dict["target"])
    assert results["test_ICBM_accuracy"] == pytest.approx(100 * correct.float().mean().item())
    # plain lists and numbers only: what json writes is what comes back
    assert json.loads(json.dumps(results)) == results
    test_record = _read_json_records(output_dir)[-1]["best_classifier"]
    assert test_record["name"] == results["best_classifier"]
    assert test_record["pred_dict"] == pred_dict


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.parametrize("shuffle,new_shuffle", [(False, False), (True, False), (True, True)])
def test_sharded_sampler_advance_matches_samples_consumed_on_each_rank(shuffle, new_shuffle):
    for rank in range(3):
        sampler = partial(
            ShardedInfiniteSampler, sample_count=10, start=rank, step=3, seed=19,
            shuffle=shuffle, use_new_shuffle_tensor_slice=new_shuffle,
        )
        reference = list(itertools.islice(sampler(), 50))
        for consumed in (3, 9, 10, 24):
            resumed = list(itertools.islice(sampler(advance=consumed), 11))
            assert resumed == reference[consumed:consumed + 11]


def test_resume_linear_replays_uninterrupted_batches_and_weights(on_cpu, monkeypatch, tmp_path):
    backbone, _, dataset = _make_tiny_problem(n_samples=7)
    draws = []

    class TrainingSet(SyntheticDataset):
        def __getitem__(self, index):
            draws.append(index)
            return super().__getitem__(index)

    train = TrainingSet(dataset.images, dataset.labels)
    monkeypatch.setattr(
        linear3d, "make_classification_dataset_3d", lambda **kwargs: (train, dataset, dataset, NUM_CLASSES)
    )
    monkeypatch.setattr(linear3d, "make_classification_transform_3d", lambda *args, **kwargs: (None, None))
    single_process_sampler = partial(torch.utils.data.DistributedSampler, num_replicas=1, rank=0)
    monkeypatch.setattr(torch.utils.data, "DistributedSampler", single_process_sampler)
    load = Checkpointer.resume_or_load
    loads = []

    def record_load(self, path, resume=True):
        loads.append(path)
        return load(self, path, resume=resume)

    monkeypatch.setattr(Checkpointer, "resume_or_load", record_load)
    run = partial(
        linear3d.run_eval_linear, model=backbone, model_name="", output_dir=str(tmp_path), dataset_name="ICBM",
        dataset_percent=100, base_data_dir="", batch_size=BATCH_SIZE, data_cache_path=None, image_size=16,
        epochs=6, epoch_length=1, num_workers=0, save_checkpoint_frequency=2, eval_period_iterations=0,
        learning_rates=[0.01], autocast_dtype=torch.half, dataset_seed=0,
    )
    run(resume=False)
    # The first access samples the feature shape before the training data loader starts.
    reference_draws = draws[1:]
    reference = torch.load(tmp_path / "model_final.pth")["model"]
    assert len(reference_draws) == 6 * BATCH_SIZE
    assert len(loads) == 1

    (tmp_path / "last_checkpoint").write_text("model_0000001.pth")
    draws.clear()
    loads.clear()
    run(resume=True)
    assert len(loads) == 1
    assert draws[1:] == reference_draws[2 * BATCH_SIZE:]
    _assert_same_weights(torch.load(tmp_path / "model_final.pth")["model"], reference)

    draws.clear()
    run(resume=True)
    assert draws == [0]  # resuming a finished run only needs the feature shape


def _two_rank_worker(rank, backend, port, output_dir):
    # a worker that hangs says where and ends, before the test gives up on it
    faulthandler.dump_traceback_later(180, exit=True)
    torch.set_num_threads(1)
    if backend == "nccl":
        torch.cuda.set_device(rank)
    else:
        _redirect_cuda_to_cpu()
        # gloo copies what it gathers in a thread of its own, where the inference mode of the caller does not
        # hold, and PyTorch refuses to write to inference tensors there: run evaluate_dict under no_grad instead
        linear3d.evaluate_dict = torch.no_grad()(linear3d.evaluate_dict.__wrapped__)
    torch.distributed.init_process_group(backend, init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2)
    # 7 samples for 2 processes: the distributed sampler gives sample 0 to both of them
    _, feature_model, dataset = _make_tiny_problem(n_samples=7)

    # validation after iterations 1 and 3, training goes on until iteration 4
    classifiers, _, val_results, test_results = _run_linear_eval(
        feature_model, dataset, os.path.join(output_dir, "export"), max_iter=5, eval_period=2
    )
    selected = linear3d.remove_ddp_wrapper(classifiers).classifiers_dict[val_results["best_classifier"]["name"]]
    with torch.no_grad():
        # the reference: all samples in order, in this process alone
        reference = selected(feature_model(dataset.images.cuda())).cpu()
    export = {
        "weights": _classifier_weights(classifiers),
        "test_results": test_results,
        "reference": reference,
        "labels": dataset.labels.tolist(),
    }

    # an earlier evaluation has left a best checkpoint
    slow_checkpoint_dir = os.path.join(output_dir, "slow_checkpoint")
    _run_linear_eval(feature_model, dataset, slow_checkpoint_dir, max_iter=2, eval_period=2)
    if rank == 0:
        save = Checkpointer.save

        def slow_save(self, name, **kwargs):
            if name == "best_val":
                time.sleep(1)
            save(self, name, **kwargs)

        Checkpointer.save = slow_save
    # the only validation is at the last iteration: the main process replaces the best checkpoint while the
    # other process is already through with training
    classifiers, _, _, test_results = _run_linear_eval(
        feature_model, dataset, slow_checkpoint_dir, max_iter=2, eval_period=2
    )
    slow_checkpoint = {"weights": _classifier_weights(classifiers), "test_results": test_results}

    torch.save({"export": export, "slow_checkpoint": slow_checkpoint}, os.path.join(output_dir, f"rank{rank}.pth"))
    # leave without tearing down the process group and the interpreter: a gloo thread may still be waiting for
    # the GIL to release the tensors of its last operation, and PyTorch 2.0 then deadlocks or aborts
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


@pytest.fixture(
    scope="module",
    params=[
        "gloo",
        pytest.param(
            "nccl", marks=pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA devices")
        ),
    ],
)
def two_rank_run(request, tmp_path_factory):
    """Runs _two_rank_worker in two processes, once for all tests; returns the directory with their results."""
    output_dir = tmp_path_factory.mktemp("two_ranks")
    for name in ("export", "slow_checkpoint"):
        (output_dir / name).mkdir()
    context = mp.get_context("spawn")
    args = (request.param, _free_port(), str(output_dir))
    processes = [context.Process(target=_two_rank_worker, args=(rank, *args)) for rank in range(2)]
    for process in processes:
        process.start()
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        exitcodes = [process.exitcode for process in processes]
        # when a process has failed, the other one waits for it in vain
        if any(exitcodes) or None not in exitcodes:
            break
        time.sleep(0.1)
    for process in processes:
        process.kill()
        process.join()
    assert exitcodes == [0, 0]
    return output_dir


def test_two_ranks_export_every_test_sample_once(two_rank_run):
    rank0, rank1 = (torch.load(two_rank_run / f"rank{rank}.pth")["export"] for rank in range(2))
    # both processes test the best checkpoint, which the main process wrote before training went on
    best_weights = torch.load(two_rank_run / "export" / "best_val.pth")["model"]
    _assert_same_weights(rank0["weights"], best_weights)
    _assert_same_weights(rank1["weights"], best_weights)
    final_weights = torch.load(two_rank_run / "export" / "model_final.pth")["model"]
    assert any(not torch.equal(value, final_weights[key]) for key, value in best_weights.items())

    assert rank0["test_results"] == rank1["test_results"]
    pred_dict = rank0["test_results"]["best_classifier"]["pred_dict"]
    assert pred_dict["index"] == list(range(7))
    assert pred_dict["target"] == rank0["labels"]
    assert torch.allclose(torch.tensor(pred_dict["preds"]), rank0["reference"], atol=1e-6)
    # the test accuracy counts each of the 7 samples once
    correct = torch.tensor(pred_dict["preds"]).argmax(dim=1) == torch.tensor(pred_dict["target"])
    assert rank0["test_results"]["best_classifier"]["accuracy"] == pytest.approx(correct.float().mean().item())

    # only the main process writes the results: two validations during training, the final one and the test
    records = _read_json_records(two_rank_run / "export")
    assert len(records) == 4
    assert records[-1] == rank0["test_results"]


def test_two_ranks_wait_for_the_best_checkpoint_of_the_last_iteration(two_rank_run):
    rank0, rank1 = (torch.load(two_rank_run / f"rank{rank}.pth")["slow_checkpoint"] for rank in range(2))
    best_weights = torch.load(two_rank_run / "slow_checkpoint" / "best_val.pth")["model"]
    _assert_same_weights(rank0["weights"], best_weights)
    _assert_same_weights(rank1["weights"], best_weights)
    assert rank0["test_results"] == rank1["test_results"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("autocast_dtype", [torch.half, torch.bfloat16])
def test_cuda_backbone_runs_under_autocast_and_heads_get_fp32(autocast_dtype, tmp_path):
    if autocast_dtype is torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("the CUDA device does not support bfloat16")
    torch.manual_seed(0)
    # with the default block the attention is the plain one, which does not need xformers
    backbone = DinoVisionTransformer3d(img_size=32, patch_size=16, in_chans=1, embed_dim=32, depth=4, num_heads=4)
    backbone = backbone.cuda()
    # as in run_eval_linear
    autocast_ctx = partial(torch.cuda.amp.autocast, enabled=True, dtype=autocast_dtype)
    feature_model = ModelWithIntermediateLayers(backbone, 4, autocast_ctx)
    dataset = SyntheticDataset(torch.randn(8, 1, 32, 32, 32), torch.arange(8) % NUM_CLASSES)

    backbone_states = set()

    def hook(module, inputs, output):
        backbone_states.add((torch.is_autocast_enabled(), torch.get_autocast_gpu_dtype(), output.dtype))

    backbone.patch_embed.register_forward_hook(hook)

    classifiers, head_inputs, _, test_results = _run_linear_eval(
        feature_model, dataset, tmp_path, max_iter=4, eval_period=2
    )

    # the patch embedding runs in the configured precision
    assert backbone_states == {(True, autocast_dtype, autocast_dtype)}
    # in training, validation and test: every linear layer gets float32, outside autocast
    assert head_inputs == {(torch.float32, False)}
    features = feature_model(dataset.images.cuda())
    assert {logits.dtype for logits in classifiers(features).values()} == {torch.float32}
    assert test_results["best_classifier"]["pred_dict"]["index"] == list(range(8))
