"""Tests for tools/benchmark_pretrain_step.py, the benchmark of the pretraining iteration on a populated cache."""

from __future__ import annotations

import gc
import json
import multiprocessing
import os
import subprocess
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import pytest
import torch

import dinov2.data.augmentations as augmentations
from dinov2.data.gpu_augmentations import CPUCropOnlyDINO3d
import dinov2.data.pretrain as pretrain
from tools import benchmark_pretrain_step as bench


# four small volumes, batches of two and crops of 32 and 16 voxels: a run takes a few seconds on the CPU
TINY = [
    "--synthetic-volumes", "4",
    "--synthetic-shapes", "40x40x32,48x48x28",
    "train.batch_size_per_gpu=2",
    "crops.global_crops_size=32",
    "crops.local_crops_size=16",
]
BATCH_SIZE = 2
CROP_VOXELS = 2 * 32**3 + 8 * 16**3
READ_SECONDS = 0.2


class SlowReads(torch.utils.data.Dataset):
    """A dataset on slow storage: every read of a volume takes READ_SECONDS longer."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        time.sleep(READ_SECONDS)
        return self.dataset[index]


def _run(output_dir, *options):
    assert bench.main(["--output-dir", str(output_dir), *options, *TINY]) == 0
    with open(output_dir / "report.json") as f:
        return json.load(f)


def _tiny_config(output_dir):
    return bench.make_config(bench.get_args_parser().parse_args(["--output-dir", str(output_dir), *TINY]))


def _check_run(run, iterations, with_step):
    for key in ("data_wait_ms", "total_ms") + (("step_ms",) if with_step else ()):
        stats = run[key]
        assert set(stats) == {"mean", "median", "p90", "max"}
        assert 0 < stats["median"] <= stats["p90"] <= stats["max"]
        assert 0 < stats["mean"] <= stats["max"]
    step_mean = run["step_ms"]["mean"] if with_step else 0.0
    assert run["total_ms"]["mean"] == pytest.approx(run["data_wait_ms"]["mean"] + step_mean)
    assert run["data_wait_fraction"] == pytest.approx(run["data_wait_ms"]["mean"] / run["total_ms"]["mean"])
    assert run["samples_per_s"] == pytest.approx(1000 * BATCH_SIZE / run["total_ms"]["mean"])
    assert run["iterations"] == iterations
    assert run["first_batch_s"] > 0
    assert len(run["worker_peak_rss_mb"]) == run["num_workers"]
    if sys.platform == "linux":
        # the kernel counts resident pages in per-CPU batches, so two readings can disagree by a few pages
        assert run["main_peak_rss_mb"] > run["main_rss_before_mb"] - 1 > 0
        assert all(rss > 0 for rss in run["worker_peak_rss_mb"])


def test_cpu_run_reports_wait_step_and_memory_for_both_pipelines(tmp_path, capsys):
    report = _run(tmp_path, "--device", "cpu", "--num-workers", "0,2", "--iterations", "3", "--warmup", "1")
    assert report["config"]["iterations"] == 3

    # without CUDA the report has to say that its step times are CPU numbers of a stand-in model
    assert report["device"] == "cpu"
    assert "stand-in" in report["model"]
    assert any("CPU numbers" in note for note in report["notes"])
    printed = capsys.readouterr().out
    assert "CPU numbers" in printed

    assert report["config"]["batch_size"] == BATCH_SIZE
    assert report["cache"]["volumes"] == 4
    assert report["cache"]["built"] == 4
    assert len(os.listdir(report["cache"]["directory"])) == 4

    assert list(report["pipelines"]) == ["standard", "gpu"]
    for name, pipeline in report["pipelines"].items():
        worker_free = pipeline["worker_free"]
        assert worker_free["samples"] == 2 * BATCH_SIZE
        for clock in ("per_sample_ms", "per_sample_cpu_ms"):
            stages = worker_free[clock]
            assert set(stages) == {"read", "transform", "resize", "collate", "data_wait"}
            assert stages["data_wait"] == pytest.approx(stages["read"] + stages["transform"] + stages["collate"])
            # the resizes are a part of the transform
            assert 0 < stages["resize"] < stages["transform"]
        wall = worker_free["per_sample_ms"]
        assert worker_free["resize_fraction_of_data_wait"] == pytest.approx(wall["resize"] / wall["data_wait"])
        assert worker_free["resizes_per_sample"] == 10
        assert worker_free["voxels_per_sample"]["resize_out"] == CROP_VOXELS
        assert 0 < worker_free["voxels_per_sample"]["resize_in"] <= 10 * worker_free["voxels_per_sample"]["volume"]

        assert [run["num_workers"] for run in pipeline["runs"]] == [0, 2]
        for run in pipeline["runs"]:
            # two workers deliver two batches per round, so three iterations become four
            _check_run(run, iterations=4 if run["num_workers"] == 2 else 3, with_step=True)
            assert run["loader_round"] == max(1, run["num_workers"])
            assert run["cuda_peak_allocated_mb"] is None
        assert f"{name} pipeline" in printed
    assert "timed iterations: 3 were asked for" in printed
    assert "fewer than 10 rounds of the data loader were timed" in printed

    # in the gpu pipeline the transform is the ten crop resizes and little else
    gpu, standard = (report["pipelines"][name]["worker_free"]["per_sample_cpu_ms"] for name in ("gpu", "standard"))
    assert gpu["transform"] < standard["transform"]


def test_repeated_crop_sets_are_accounted_for_in_worker_and_loader_timings(tmp_path, monkeypatch):
    cfg = bench.pipeline_config(_tiny_config(tmp_path), "gpu")
    cfg.train.crop_sets_per_volume = 3
    bench.populate_cache(cfg, num_workers=0)

    # One worker batch reads two volumes and emits three training batches.
    volumes = bench.make_dataset(cfg, augment=False)
    reads = []

    class CountReads:
        def __len__(self):
            return len(volumes)

        def __getitem__(self, index):
            reads.append(index)
            return volumes[index]

    monkeypatch.setattr(bench, "make_dataset", lambda cfg, augment: CountReads())
    profile = bench.time_worker_free(cfg, n_batches=2)
    assert len(reads) == profile["volumes_read"] == BATCH_SIZE
    assert profile["samples"] == 3 * BATCH_SIZE
    assert profile["voxels_per_sample"]["volume"] == sum(volumes[i].numel() for i in reads) / profile["samples"]
    assert profile["voxels_per_sample"]["resize_out"] == CROP_VOXELS

    # A round of two workers is two worker batches, which are six training batches.
    iterations = []
    run = bench.run_loop(cfg, 2, lambda batch, iteration: iterations.append(iteration), iterations=2, warmup=None)
    assert run["loader_round"] == run["warmup"] == run["iterations"] == 2 * 3
    assert iterations == list(range(run["warmup"] + run["iterations"]))
    assert len(run["worker_peak_rss_mb"]) == 2
    if sys.platform == "linux":
        assert all(rss > 0 for rss in run["worker_peak_rss_mb"])


@pytest.mark.parametrize(
    "asked, round_size, timed",
    [
        (None, 1, 20),  # without workers ten rounds are ten iterations, which is too few
        (None, 3, 30),
        (None, 32 * 4, 1280),
        (20, 8, 24),
        (96, 32, 96),
        (2, 6, 6),
    ],
)
def test_a_run_times_whole_rounds_and_ten_of_them_unless_asked_otherwise(asked, round_size, timed):
    assert bench.timed_iterations(asked, round_size) == timed


def test_default_run_times_ten_rounds_and_has_no_note_on_them(tmp_path, capsys):
    report = _run(tmp_path, "--device", "cpu", "--data-only", "--pipeline", "gpu", "--num-workers", "0,3")
    assert report["config"]["iterations"] is None
    runs = report["pipelines"]["gpu"]["runs"]
    assert [(run["loader_round"], run["iterations"]) for run in runs] == [(1, 20), (3, 30)]
    printed = capsys.readouterr().out
    assert "were asked for" not in printed
    assert "fewer than" not in printed


# iterations asked for and timed: a round and a half of two workers, and a third of a round of their crop sets
@pytest.mark.parametrize("crop_sets, iterations, timed", [(1, 3, 4), (3, 2, 6)])
def test_reported_throughput_is_what_slow_storage_can_deliver(tmp_path, monkeypatch, crop_sets, iterations, timed):
    cfg = bench.pipeline_config(_tiny_config(tmp_path), "gpu")
    cfg.train.crop_sets_per_volume = crop_sets
    bench.populate_cache(cfg, num_workers=0)
    make_dataset_3d = pretrain.make_dataset_3d
    monkeypatch.setattr(pretrain, "make_dataset_3d", lambda **kwargs: SlowReads(make_dataset_3d(**kwargs)))

    # A worker reads a volume in READ_SECONDS at best and makes crop_sets samples from it. Both workers have their
    # batches ready at the same time, so the loop takes a round of them without waiting and then waits for the
    # next: timed over a part of a round, the loader seems to deliver more than the storage can.
    workers = 2
    limit = workers * crop_sets / READ_SECONDS
    run = bench.run_loop(cfg, workers, None, iterations=iterations, warmup=None)
    assert run["iterations"] == timed
    assert 0.5 * limit < run["samples_per_s"] <= limit


def test_workers_of_a_run_are_stopped_when_it_returns(tmp_path):
    cfg = bench.pipeline_config(_tiny_config(tmp_path), "gpu")
    bench.populate_cache(cfg, num_workers=0)
    before = multiprocessing.active_children()

    # A short run is over before the garbage collector runs on its own. Workers that only a collection stops would
    # then still be there in the next run, and stopping them late takes 5 seconds each.
    gc.collect()
    gc.disable()
    try:
        run = bench.run_loop(cfg, 2, None, iterations=2, warmup=None)
    finally:
        gc.enable()
    assert len(run["worker_peak_rss_mb"]) == 2
    assert [child for child in multiprocessing.active_children() if child not in before] == []


def test_batches_of_both_pipelines_have_the_layout_the_model_step_reads(tmp_path):
    cfg = _tiny_config(tmp_path)
    assert bench.populate_cache(cfg, num_workers=0) == (4, 4)
    for name in bench.PIPELINES:
        pipeline_cfg = bench.pipeline_config(cfg, name)
        batch = next(iter(bench.make_loader(pipeline_cfg, num_workers=0)))
        assert batch["collated_global_crops"].shape == (2 * BATCH_SIZE, 1, 32, 32, 32)
        assert batch["collated_local_crops"].shape == (8 * BATCH_SIZE, 1, 16, 16, 16)
        assert batch["collated_global_crops"].dtype == batch["collated_local_crops"].dtype
        assert batch["collated_global_crops"].dtype == bench.inputs_dtype(pipeline_cfg) == torch.half
        # the masks come from the collate function in the standard pipeline and from the device in the gpu one
        assert ("collated_masks" in batch) == (name == "standard")
        if name == "standard":
            assert batch["collated_masks"].shape == (2 * BATCH_SIZE, 2**3)
            assert int(batch["n_masked_patches"]) == int(batch["collated_masks"].sum()) > 0
        else:
            assert isinstance(bench.sample_transform_and_collate(pipeline_cfg)[0], CPUCropOnlyDINO3d)

        step = bench.StandInStep(pipeline_cfg)
        before = [p.detach().clone() for p in step.backbone.parameters()]
        step(batch, iteration=0)
        assert any(not torch.equal(p, q) for p, q in zip(step.backbone.parameters(), before))


def test_populated_cache_is_not_rebuilt_and_data_only_skips_the_step(tmp_path, monkeypatch):
    options = ("--device", "cpu", "--data-only", "--pipeline", "gpu", "--num-workers", "1", "--iterations", "2")
    first = _run(tmp_path, *options)
    assert first["cache"]["built"] == 4

    def must_not_run(_):
        raise AssertionError("a cached transform ran although the cache is populated")

    monkeypatch.setattr(pretrain, "make_cached_preprocessing", lambda: [must_not_run])
    second = _run(tmp_path, *options)
    assert second["cache"]["volumes"] == 4
    assert second["cache"]["built"] == 0

    assert second["model"] == "none"
    assert not any("CPU numbers" in note for note in second["notes"])
    assert list(second["pipelines"]) == ["gpu"]
    (run,) = second["pipelines"]["gpu"]["runs"]
    assert run["step_ms"] is None
    _check_run(run, iterations=2, with_step=False)


def test_run_without_a_cache_is_refused(tmp_path):
    datalist_path = bench.make_synthetic_dataset(tmp_path / "volumes", 2, [(40, 40, 32)])
    with pytest.raises(ValueError, match="needs a cache"):
        bench.main(["--output-dir", str(tmp_path), "--device", "cpu", f"train.dataset_path={datalist_path}"])


def test_record_resizes_times_the_ten_crops_and_restores_interpolate():
    original = augmentations.interpolate
    crop = CPUCropOnlyDINO3d((0.48, 1.0), (0.5, 1.0), (0.16, 0.48), (0.2, 0.5), 8, 32, 16)
    volume = torch.rand(1, 40, 40, 32)
    with bench.record_resizes() as resizes:
        crop(volume)
    assert augmentations.interpolate is original
    assert resizes["calls"] == 10
    assert resizes["voxels_out"] == CROP_VOXELS
    assert 0 < resizes["voxels_in"] <= 10 * volume.numel()
    wall_s, cpu_s = resizes["seconds"]
    assert wall_s > 0 and cpu_s > 0

    # the timer must not stay in place when the timed code fails
    with pytest.raises(ZeroDivisionError):
        with bench.record_resizes():
            1 / 0
    assert augmentations.interpolate is original


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_run_steps_the_training_model(tmp_path):
    # In a process of its own: the model needs the distributed mode of training, which stays enabled and would
    # change what the tests that run after this one see.
    command = [
        sys.executable, os.path.join(REPO_ROOT, "tools", "benchmark_pretrain_step.py"),
        "--output-dir", str(tmp_path), "--device", "cuda", "--num-workers", "2", "--iterations", "4", "--warmup", "2",
        *TINY,
        # the smallest architecture there is, with small heads: the test is about the loop, not the model
        "train.batch_size_per_gpu=4",
        "student.arch=vit_base_3d",
        "dino.head_n_prototypes=256", "dino.head_hidden_dim=128", "dino.head_bottleneck_dim=64",
        "ibot.head_n_prototypes=256", "ibot.head_hidden_dim=128", "ibot.head_bottleneck_dim=64",
    ]
    subprocess.run(command, check=True)
    with open(tmp_path / "report.json") as f:
        report = json.load(f)

    assert report["device"] == "cuda"
    assert report["model"] == "SSLMetaArch (vit_base_3d)"
    assert report["notes"] == []
    assert report["config"]["batch_size"] == 4
    assert list(report["pipelines"]) == ["standard", "gpu"]
    for pipeline in report["pipelines"].values():
        (run,) = pipeline["runs"]
        assert run["iterations"] == 4
        assert run["step_ms"]["mean"] > 0
        assert run["total_ms"]["mean"] == pytest.approx(run["data_wait_ms"]["mean"] + run["step_ms"]["mean"])
        # at least the weights of the student and the teacher are allocated
        assert run["cuda_peak_allocated_mb"] > 100
        assert len(run["worker_peak_rss_mb"]) == 2
