from collections import Counter
from contextlib import contextmanager
import errno
import json
import multiprocessing
import os
from pathlib import Path
import random
import re
import shutil
import signal
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from monai.data import MetaTensor  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from dinov2.configs import dinov2_default_config_3d  # noqa: E402
import dinov2.data.precache3d as precache3d  # noqa: E402
from dinov2.data.precache3d import build_cache, cache_file_name, get_args_parser, main  # noqa: E402
from dinov2.data.pretrain import make_cached_preprocessing, make_pretrain_dataset  # noqa: E402


def _write_volume(path, shape, seed, spacing=(1.0, 1.0, 2.0)):
    rng = np.random.default_rng(seed)
    vol = (300 * np.abs(rng.standard_normal(shape))).astype(np.int16)
    vol[:4] = 0  # constant border, so the foreground crop removes something
    vol[:, :, -3:] = 0
    nib.save(nib.Nifti1Image(vol, np.diag(list(spacing) + [1.0])), str(path))
    return {"image": str(path), "shape": list(shape), "spacing": list(spacing)}


@pytest.fixture
def workspace(tmp_path):
    items = [_write_volume(tmp_path / f"vol{i}.nii.gz", (40, 44, 32), seed=i) for i in range(5)]
    # the smallest axis is below train.data_min_axis_size, so this one is never part of the dataset
    too_small = _write_volume(tmp_path / "too_small.nii.gz", (40, 44, 20), seed=9)
    datalist = tmp_path / "datalist.json"
    datalist.write_text(json.dumps(items + [too_small]))
    cfg = OmegaConf.merge(
        OmegaConf.create(dinov2_default_config_3d),
        OmegaConf.create(
            {
                "train": {
                    "dataset_path": str(datalist),
                    "cache_dir": str(tmp_path / "cache"),
                    "batch_size_per_gpu": 2,
                    "num_workers": 0,
                },
                "crops": {"global_crops_size": 32, "local_crops_size": 16},
            }
        ),
    )
    return cfg, items, tmp_path


@pytest.fixture(autouse=True)
def fail_instead_of_hanging():
    """A build that waits for a worker process that is gone would wait forever: its test fails instead."""

    def give_up(signum, frame):
        raise TimeoutError("the build does not come to an end")

    previous = signal.signal(signal.SIGALRM, give_up)
    signal.alarm(120)
    yield
    signal.alarm(0)
    signal.signal(signal.SIGALRM, previous)


@pytest.fixture(autouse=True)
def restore_torch_threads():
    """main() leaves PyTorch with a single thread; the tests that follow get the original number back."""
    threads = torch.get_num_threads()
    yield
    torch.set_num_threads(threads)


def _cache_files(cfg):
    return sorted(f for f in os.listdir(cfg.train.cache_dir) if f.endswith(".pt"))


def _set_datalist(cfg, items):
    with open(cfg.train.dataset_path, "w") as f:
        json.dump(items, f)


def _with_cache_dir(cfg, cache_dir):
    return OmegaConf.merge(cfg, {"train": {"cache_dir": str(cache_dir)}})


def _names(cfg):
    """Cache file name of every entry of the dataset. Creates the cache directory."""
    dataset = make_pretrain_dataset(cfg, augment=False)
    return [cache_file_name(dataset, index) for index in range(len(dataset))]


def _load(cfg, name):
    return torch.load(os.path.join(cfg.train.cache_dir, name))


def _same(a, b):
    return torch.equal(torch.as_tensor(a), torch.as_tensor(b))


def _preprocessed(item, seed=0, index=0):
    """What the cached transforms return for an entry when python's generator is seeded as the builder seeds it."""
    state = random.getstate()
    random.seed(seed + index)
    try:
        output = dict(item)
        for transform in make_cached_preprocessing():
            output = transform(output)
        return output
    finally:
        random.setstate(state)


def _seed_for_another_frame(item, seed):
    """A seed with which the builder keeps another frame of this 4D volume than with the given one."""
    kept = _preprocessed(item, seed)
    return next(other for other in range(seed + 1, seed + 100) if not _same(_preprocessed(item, other), kept))


def _wait_until(condition):
    """Gives up after a minute, so that a mistake fails a test instead of blocking it."""
    deadline = time.monotonic() + 60
    while not condition():
        if time.monotonic() > deadline:
            raise TimeoutError("waited a minute in vain")
        time.sleep(0.01)


def _at_the_start_of_each_volume(monkeypatch, hook):
    """
    Makes the datasets the builder creates from now on call hook(item) when the preprocessing of a volume starts.
    Worker processes inherit this if they are forked (start_method="fork").
    """
    make_dataset = precache3d.make_pretrain_dataset

    def make_dataset_with_hook(cfg, augment=True):
        dataset = make_dataset(cfg, augment=augment)
        preprocess = dataset._pre_transform

        def preprocess_after_hook(item):
            hook(item)
            return preprocess(item)

        dataset._pre_transform = preprocess_after_hook
        return dataset

    monkeypatch.setattr(precache3d, "make_pretrain_dataset", make_dataset_with_hook)


def test_build_cache_writes_the_files_training_reads(workspace):
    cfg, items, _ = workspace

    assert build_cache(cfg, num_workers=2) == (len(items), 0, [])
    files = _cache_files(cfg)
    assert len(files) == len(items)

    # each file holds exactly what the cached transforms produce for that volume
    dataset = make_pretrain_dataset(cfg)
    for index, item in enumerate(items):
        expected = dict(item)
        for transform in make_cached_preprocessing():
            expected = transform(expected)
        cached = torch.load(os.path.join(cfg.train.cache_dir, cache_file_name(dataset, index)))
        assert torch.equal(torch.as_tensor(cached), torch.as_tensor(expected))
        assert cached.shape[1:] != tuple(item["shape"])  # the constant border was cropped

    # training finds them: nothing is rewritten and the crops come out as usual
    mtimes = {f: os.stat(os.path.join(cfg.train.cache_dir, f)).st_mtime_ns for f in files}
    for index in range(len(items)):
        output, _ = dataset[index]
        assert [tuple(c.shape) for c in output["global_crops"]] == [(1, 32, 32, 32)] * 2
        assert [tuple(c.shape) for c in output["local_crops"]] == [(1, 16, 16, 16)] * 8
    assert _cache_files(cfg) == files
    assert {f: os.stat(os.path.join(cfg.train.cache_dir, f)).st_mtime_ns for f in files} == mtimes

    # a second run has nothing left to do
    assert build_cache(cfg, num_workers=2) == (0, len(items), [])


def test_unreadable_volume_is_reported_and_the_rest_are_cached(workspace):
    cfg, items, tmp_path = workspace
    with open(items[2]["image"], "wb") as f:
        f.write(b"this is not a nifti file")

    n_written, n_cached, failures = build_cache(cfg, num_workers=2)
    assert (n_written, n_cached) == (len(items) - 1, 0)
    assert [(f["index"], f["image"]) for f in failures] == [(2, items[2]["image"])]
    assert failures[0]["error"]
    assert len(_cache_files(cfg)) == len(items) - 1

    # the command line entry point exits non-zero and writes the list of failures
    config_file, failures_file = tmp_path / "config.yaml", tmp_path / "failures.json"
    OmegaConf.save(cfg, config_file)
    args = get_args_parser().parse_args(
        ["--config-file", str(config_file), "--cache-dir", cfg.train.cache_dir, "--num-workers", "0",
         "--failures-file", str(failures_file)]
    )
    assert main(args) == 1
    assert [f["image"] for f in json.loads(failures_file.read_text())] == [items[2]["image"]]


def test_datalist_of_volumes_that_are_already_preprocessed_is_refused(workspace):
    cfg, items, tmp_path = workspace
    # what tools/precache_3d.py writes next to its .npy files: training reads those and uses no cache directory
    _set_datalist(cfg, [{"cached_image": str(tmp_path / "ab" / "cd" / "volume_img.npy"), "shape": [40, 44, 32]}])
    with pytest.raises(ValueError, match="already preprocessed"):
        build_cache(cfg, num_workers=0)
    with pytest.raises(ValueError, match="already preprocessed"):
        build_cache(cfg, num_workers=2)


def test_shards_cover_the_dataset_exactly_once(workspace):
    cfg, items, _ = workspace

    assert build_cache(cfg, num_workers=0, shard_index=0, num_shards=2) == (3, 0, [])
    assert build_cache(cfg, num_workers=0, shard_index=1, num_shards=2) == (2, 0, [])
    assert len(_cache_files(cfg)) == len(items)
    assert build_cache(cfg, num_workers=0, shard_index=0, num_shards=2) == (0, 3, [])
    with pytest.raises(ValueError):
        build_cache(cfg, num_workers=0, shard_index=2, num_shards=2)


def test_files_are_the_ones_monai_writes_and_nothing_else_is_left_behind(workspace):
    cfg, items, tmp_path = workspace
    # one volume of every kind: the fast path and the original transforms (here for NaN)
    with_nan = nib.load(items[1]["image"]).get_fdata().astype(np.float32)
    with_nan[20, 20, 10] = np.nan
    nib.save(nib.Nifti1Image(with_nan, np.diag([1.0, 1.0, 2.0, 1.0])), items[1]["image"])

    assert build_cache(cfg, num_workers=2) == (len(items), 0, [])
    assert sorted(os.listdir(cfg.train.cache_dir)) == _cache_files(cfg)  # no temporary files

    # the same volumes cached by MONAI itself, the way training does it
    by_monai = OmegaConf.merge(cfg, {"train": {"cache_dir": str(tmp_path / "cache_by_monai")}})
    dataset = make_pretrain_dataset(by_monai, augment=False)
    for index in range(len(items)):
        dataset[index]
    assert _cache_files(by_monai) == _cache_files(cfg)
    for name in _cache_files(cfg):
        ours = torch.load(os.path.join(cfg.train.cache_dir, name))
        theirs = torch.load(os.path.join(by_monai.train.cache_dir, name))
        assert type(ours) is type(theirs) and ours.dtype == theirs.dtype and ours.shape == theirs.shape
        assert torch.equal(torch.as_tensor(ours), torch.as_tensor(theirs))
        if isinstance(ours, MetaTensor):  # whichever transform returns one: its metadata is cached with it
            assert ours.meta.keys() == theirs.meta.keys() and torch.equal(ours.affine, theirs.affine)
    # and each file holds an object of the type the transforms return for its volume
    for name, item in zip(_names(cfg), items):
        assert type(_load(cfg, name)) is type(_preprocessed(item))


def test_largest_volumes_are_processed_first(workspace, monkeypatch):
    cfg, items, tmp_path = workspace
    shapes = [(40, 44, 32), (48, 52, 40), (36, 36, 28), (64, 64, 48), (40, 40, 30)]
    items = [_write_volume(tmp_path / f"sized{i}.nii.gz", shape, seed=i) for i, shape in enumerate(shapes)]
    with open(cfg.train.dataset_path, "w") as f:
        json.dump(items, f)

    order = []
    monkeypatch.setattr(precache3d, "write_cache_file", lambda dataset, index, staging, overwrite: order.append(index) or True)
    assert build_cache(cfg, num_workers=0) == (len(items), 0, [])
    assert order == [3, 1, 0, 4, 2]


def test_a_failed_write_is_reported_and_leaves_no_file(workspace, monkeypatch):
    cfg, items, _ = workspace

    def full_disk(obj, f, **kwargs):
        with open(f, "wb") as partial:
            partial.write(b"partial")
        raise OSError("No space left on device")

    monkeypatch.setattr(torch, "save", full_disk)
    n_written, n_cached, failures = build_cache(cfg, num_workers=0)
    assert (n_written, n_cached) == (0, 0)
    assert [f["index"] for f in failures] == list(range(len(items)))
    assert all("No space left on device" in f["error"] for f in failures)
    assert os.listdir(cfg.train.cache_dir) == []


def test_repeated_datalist_entries_are_processed_once(workspace):
    cfg, items, _ = workspace
    with open(cfg.train.dataset_path, "w") as f:
        json.dump(items + items[:2], f)

    # the repetitions count as nothing: neither written nor already there
    assert build_cache(cfg, num_workers=0) == (len(items), 0, [])
    assert len(_cache_files(cfg)) == len(items)
    assert build_cache(cfg, num_workers=0) == (0, len(items), [])


def test_repeated_entries_in_different_shards_are_written_once_and_by_one_shard(workspace):
    cfg, items, tmp_path = workspace
    # the first two entries are the same volume: shards of every second entry would each hold one of them
    _set_datalist(cfg, items[:1] + items)
    files = list(dict.fromkeys(_names(cfg)))
    assert len(files) == len(items)

    # a cache directory per shard shows what each of them writes: every second file, not every second entry
    shards = [_with_cache_dir(cfg, tmp_path / f"cache_of_shard{index}") for index in range(2)]
    assert build_cache(shards[0], num_workers=0, shard_index=0, num_shards=2) == (3, 0, [])
    assert build_cache(shards[1], num_workers=0, shard_index=1, num_shards=2) == (2, 0, [])
    assert _cache_files(shards[0]) == sorted(files[0::2]) and _cache_files(shards[1]) == sorted(files[1::2])

    # and in a common cache directory the second shard finds none of its files written by the first
    assert build_cache(cfg, num_workers=2, shard_index=0, num_shards=2) == (3, 0, [])
    assert build_cache(cfg, num_workers=2, shard_index=1, num_shards=2) == (2, 0, [])
    assert _cache_files(cfg) == sorted(files)


def test_two_builders_at_once_keep_the_file_that_is_published_first(workspace):
    cfg, _, tmp_path = workspace
    item = _write_volume(tmp_path / "frames.nii.gz", (40, 44, 32, 6), seed=0)
    _set_datalist(cfg, [item])
    (name,) = _names(cfg)
    target = Path(cfg.train.cache_dir) / name
    other_seed = _seed_for_another_frame(item, 0)  # so that the file tells which builder wrote it
    second_is_computing, first_is_published = tmp_path / "second_is_computing", tmp_path / "first_is_published"

    def build(seed, hook, result):
        torch.set_num_threads(1)  # as main() does: a forked process cannot use the threads PyTorch had in its parent
        _at_the_start_of_each_volume(pytest.MonkeyPatch(), hook)  # in the process of this builder only
        result.write_text(json.dumps(build_cache(cfg, num_workers=0, seed=seed)))

    def compute_when_the_second_is_computing(item):
        _wait_until(second_is_computing.exists)

    def compute_when_the_first_is_published(item):
        second_is_computing.touch()
        _wait_until(first_is_published.exists)

    # both find no file and compute the volume; the second is still at it when the first publishes its file
    fork = multiprocessing.get_context("fork")
    builders = [
        fork.Process(target=build, args=(0, compute_when_the_second_is_computing, tmp_path / "first.json")),
        fork.Process(target=build, args=(other_seed, compute_when_the_first_is_published, tmp_path / "second.json")),
    ]
    for builder in builders:
        builder.start()
    try:
        _wait_until(target.exists)
        published = os.stat(target)
        first_is_published.touch()
        for builder in builders:
            builder.join()
    finally:
        for builder in builders:
            builder.kill()

    assert json.loads((tmp_path / "first.json").read_text()) == [1, 0, []]
    assert json.loads((tmp_path / "second.json").read_text()) == [0, 1, []]
    # the file of the first builder, and still the very file it published: not replaced, not written again
    assert _same(torch.load(target), _preprocessed(item, seed=0))
    now = os.stat(target)
    assert (now.st_ino, now.st_mtime_ns, now.st_size) == (published.st_ino, published.st_mtime_ns, published.st_size)
    assert os.listdir(cfg.train.cache_dir) == [name]


def test_empty_and_truncated_files_are_reported_and_left_alone(workspace):
    cfg, items, tmp_path = workspace
    names = _names(cfg)
    cache = Path(cfg.train.cache_dir)
    complete = _with_cache_dir(cfg, tmp_path / "complete")
    assert build_cache(complete, num_workers=0) == (len(items), 0, [])
    half = (Path(complete.train.cache_dir) / names[1]).read_bytes()
    half = half[: len(half) // 2]
    (cache / names[0]).touch()  # what a full disk or a killed copy leaves behind
    (cache / names[1]).write_bytes(half)
    (cache / names[2]).mkdir()
    before = [os.stat(cache / name) for name in names[:3]]

    n_written, n_cached, failures = build_cache(cfg, num_workers=2)
    assert (n_written, n_cached) == (2, 0)
    assert [(f["index"], f["image"]) for f in failures] == [(i, items[i]["image"]) for i in range(3)]
    for name, failure in zip(names, failures):
        assert str(cache / name) in failure["error"] and "delete it and run again" in failure["error"]
    for name, was in zip(names, before):
        now = os.stat(cache / name)
        assert (now.st_ino, now.st_mtime_ns, now.st_size) == (was.st_ino, was.st_mtime_ns, was.st_size)
    assert (cache / names[1]).read_bytes() == half and os.listdir(cache / names[2]) == []
    for name, item in zip(names[3:], items[3:]):
        assert _same(_load(cfg, name), _preprocessed(item))

    # doing what the message says completes the cache
    (cache / names[0]).unlink()
    (cache / names[1]).unlink()
    (cache / names[2]).rmdir()
    assert build_cache(cfg, num_workers=2) == (3, 2, [])
    assert sorted(os.listdir(cache)) == sorted(names)


@pytest.mark.parametrize("prefix", [b"P", b"PK", b"PK\x03"])
def test_truncated_zip_header_is_not_a_cache_hit(tmp_path, prefix):
    target = tmp_path / "partial.pt"
    target.write_bytes(prefix)
    with pytest.raises(ValueError, match="not a complete, readable cache file"):
        precache3d.is_cached(target)


def test_cache_file_in_the_older_format_of_torch_counts_as_cached(workspace):
    cfg, items, _ = workspace
    names = _names(cfg)
    old_format = Path(cfg.train.cache_dir) / names[0]
    torch.save(_preprocessed(items[0]), old_format, _use_new_zipfile_serialization=False)
    content = old_format.read_bytes()

    assert build_cache(cfg, num_workers=0) == (len(items) - 1, 1, [])
    assert old_format.read_bytes() == content


def test_unusable_file_that_appears_during_the_run_is_reported_and_left_alone(workspace, monkeypatch):
    cfg, items, _ = workspace
    names = _names(cfg)
    cache = Path(cfg.train.cache_dir)

    def empty_files_appear(item):
        if item["image"] == items[0]["image"]:
            (cache / names[0]).touch()  # while this volume is computed
            (cache / names[4]).touch()  # before that volume is started

    _at_the_start_of_each_volume(monkeypatch, empty_files_appear)
    n_written, n_cached, failures = build_cache(cfg, num_workers=0)
    assert (n_written, n_cached) == (3, 0)
    assert [f["index"] for f in failures] == [0, 4]
    for index, failure in zip((0, 4), failures):
        assert str(cache / names[index]) in failure["error"] and "delete it and run again" in failure["error"]
        assert os.path.getsize(cache / names[index]) == 0
    assert sorted(os.listdir(cache)) == sorted(names)


def _no_hard_links(source, target):
    raise OSError(errno.EPERM, "Operation not permitted")


@pytest.mark.parametrize("hard_links", [True, False])
def test_file_published_by_another_process_during_the_run_is_kept(workspace, monkeypatch, hard_links):
    cfg, items, _ = workspace
    names = _names(cfg)
    cache = Path(cfg.train.cache_dir)
    if not hard_links:
        monkeypatch.setattr(os, "link", _no_hard_links)
    started = []

    def files_of_another_process_appear(item):
        started.append(item["image"])
        if item["image"] == items[0]["image"]:
            (cache / names[0]).write_bytes(b"published while this volume was computed")
            (cache / names[3]).write_bytes(b"published before that volume was started")

    _at_the_start_of_each_volume(monkeypatch, files_of_another_process_appear)
    assert build_cache(cfg, num_workers=0) == (len(items) - 2, 2, [])
    assert (cache / names[0]).read_bytes() == b"published while this volume was computed"
    assert (cache / names[3]).read_bytes() == b"published before that volume was started"
    assert items[3]["image"] not in started  # no work is spent on a volume whose file is there
    for index in (1, 2, 4):
        assert _same(_load(cfg, names[index]), _preprocessed(items[index]))
    assert sorted(os.listdir(cache)) == sorted(names)


def test_cache_is_built_on_a_file_system_without_hard_links(workspace, monkeypatch):
    cfg, items, _ = workspace
    monkeypatch.setattr(os, "link", _no_hard_links)

    assert build_cache(cfg, num_workers=2, start_method="fork") == (len(items), 0, [])
    names = _names(cfg)
    for name, item in zip(names, items):
        assert _same(_load(cfg, name), _preprocessed(item))
    assert sorted(os.listdir(cfg.train.cache_dir)) == sorted(names)
    assert build_cache(cfg, num_workers=2, start_method="fork") == (0, len(items), [])


def test_leftovers_of_other_runs_are_not_taken_for_cache_files(workspace):
    cfg, items, tmp_path = workspace
    names = _names(cfg)
    cache = Path(cfg.train.cache_dir)
    complete = _with_cache_dir(cfg, tmp_path / "complete")
    assert build_cache(complete, num_workers=0) == (len(items), 0, [])
    # the staging directory of a run that was killed, and a temporary file of the first version of the script
    (cache / ".precache-killed").mkdir()
    shutil.copy(Path(complete.train.cache_dir) / names[0], cache / ".precache-killed" / names[0])
    (cache / f".{names[1]}.somehost.123.tmp").write_bytes(b"partial")

    assert build_cache(cfg, num_workers=2) == (len(items), 0, [])
    assert _cache_files(cfg) == sorted(names)
    assert sorted(set(os.listdir(cache)) - set(names)) == [f".{names[1]}.somehost.123.tmp", ".precache-killed"]
    assert os.listdir(cache / ".precache-killed") == [names[0]]


def test_cache_file_gets_its_name_only_when_it_is_complete(workspace, monkeypatch):
    cfg, items, _ = workspace
    cache = Path(cfg.train.cache_dir)
    save = torch.save
    written = []

    def save_and_look(obj, f, **kwargs):
        save(obj, f, **kwargs)
        written.append(Path(f))
        # written in a directory of this run inside the cache directory, and not visible to training yet
        assert Path(f).parent.parent == cache and Path(f).parent.name.startswith(".precache-")
        assert not (cache / Path(f).name).exists()
        assert os.listdir(Path(f).parent) == [Path(f).name]  # the files that are published have left it

    monkeypatch.setattr(torch, "save", save_and_look)
    assert build_cache(cfg, num_workers=0) == (len(items), 0, [])
    assert sorted(path.name for path in written) == sorted(os.listdir(cache)) == sorted(_names(cfg))
    assert all(os.stat(cache / path.name).st_nlink == 1 and not path.parent.exists() for path in written)


def test_volume_that_kills_its_worker_is_reported_and_everything_else_is_cached(workspace, monkeypatch):
    cfg, items, tmp_path = workspace
    images = [item["image"] for item in items]
    attempts, first_is_in_progress = tmp_path / "attempts", tmp_path / "first_is_in_progress"

    def second_volume_kills_its_worker(item):
        index = images.index(item["image"])
        with open(attempts, "a") as f:
            f.write(f"{index}\n")
        if index == 0 and not first_is_in_progress.exists():
            first_is_in_progress.touch()
            time.sleep(600)  # in progress in one worker when the second volume kills the other
        if index == 1:
            _wait_until(first_is_in_progress.exists)
            os.kill(os.getpid(), signal.SIGKILL)  # what the kernel does to a process that uses too much memory

    _at_the_start_of_each_volume(monkeypatch, second_volume_kills_its_worker)
    n_written, n_cached, failures = build_cache(cfg, num_workers=2, start_method="fork")
    assert (n_written, n_cached) == (len(items) - 1, 0)
    assert [(f["index"], f["image"]) for f in failures] == [(1, images[1])]
    assert "the worker process died while processing this volume" in failures[0]["error"]
    names = _names(cfg)
    assert sorted(os.listdir(cfg.train.cache_dir)) == sorted(names[:1] + names[2:])
    for index in (0, 2, 3, 4):
        assert _same(_load(cfg, names[index]), _preprocessed(items[index]))
    # the two volumes that were in progress were tried again, each on its own; the others were handed out once
    assert Counter(attempts.read_text().split()) == {"0": 2, "1": 2, "2": 1, "3": 1, "4": 1}


def test_volume_whose_worker_dies_once_is_cached_when_it_is_tried_again(workspace, monkeypatch):
    cfg, items, tmp_path = workspace
    images = [item["image"] for item in items]
    attempts, died = tmp_path / "attempts", tmp_path / "died"

    def worker_of_the_second_volume_exits_once(item):
        index = images.index(item["image"])
        with open(attempts, "a") as f:
            f.write(f"{index}\n")
        if index == 1 and not died.exists():
            died.touch()
            os._exit(1)

    _at_the_start_of_each_volume(monkeypatch, worker_of_the_second_volume_exits_once)
    assert build_cache(cfg, num_workers=1, start_method="fork") == (len(items), 0, [])
    names = _names(cfg)
    for name, item in zip(names, items):
        assert _same(_load(cfg, name), _preprocessed(item))
    assert sorted(os.listdir(cfg.train.cache_dir)) == sorted(names)
    assert Counter(attempts.read_text().split()) == {"0": 1, "1": 2, "2": 1, "3": 1, "4": 1}


def test_free_worker_gets_the_next_largest_volume_while_another_is_busy(workspace, monkeypatch):
    cfg, _, tmp_path = workspace
    shapes = [(40, 44, 32), (48, 52, 40), (36, 36, 28), (64, 64, 48), (40, 40, 30)]
    items = [_write_volume(tmp_path / f"sized{i}.nii.gz", shape, seed=i) for i, shape in enumerate(shapes)]
    _set_datalist(cfg, items)
    images = [item["image"] for item in items]
    started = tmp_path / "started"

    def largest_volume_takes_until_the_others_are_cached(item):
        with open(started, "a") as f:
            ignores_ctrl_c = signal.getsignal(signal.SIGINT) is signal.SIG_IGN
            f.write(f"{images.index(item['image'])} {torch.get_num_threads()} {ignores_ctrl_c}\n")
        if item["image"] == images[3]:
            _wait_until(lambda: len(_cache_files(cfg)) == len(items) - 1)

    class CountingExecutor(precache3d.ProcessPoolExecutor):
        """Notes, whenever something is handed to the workers, how much they have not finished."""

        def submit(self, *args):
            self.futures = getattr(self, "futures", []) + [super().submit(*args)]
            outstanding.append(sum(not future.done() for future in self.futures))
            return self.futures[-1]

    outstanding = []
    _at_the_start_of_each_volume(monkeypatch, largest_volume_takes_until_the_others_are_cached)
    monkeypatch.setattr(precache3d, "ProcessPoolExecutor", CountingExecutor)
    assert build_cache(cfg, num_workers=2, start_method="fork") == (len(items), 0, [])
    order, threads, ignores_ctrl_c = zip(*(line.split() for line in started.read_text().splitlines()))
    # the two largest at once, then the other worker alone through the rest, in the order of their size
    assert set(order[:2]) == {"3", "1"} and order[2:] == ("0", "4", "2")
    assert max(outstanding) == 2  # a volume is handed out when a worker is free for it, not before
    assert set(threads) == {"1"}  # one volume per core
    assert set(ignores_ctrl_c) == {"True"}  # the builder is the one that stops the run


def test_pool_that_refuses_a_volume_because_a_worker_died_is_replaced(workspace, monkeypatch):
    cfg, items, _ = workspace
    refused = []

    class RefusingExecutor(precache3d.ProcessPoolExecutor):
        """Refuses the third volume once, as an executor does that lost a worker which was not processing one."""

        def submit(self, function, *args):
            if args[:1] == (2,) and not refused:
                refused.append(args)
                raise precache3d.BrokenProcessPool("A child process terminated abruptly")
            return super().submit(function, *args)

    monkeypatch.setattr(precache3d, "ProcessPoolExecutor", RefusingExecutor)
    assert build_cache(cfg, num_workers=2) == (len(items), 0, [])
    assert len(refused) == 1 and sorted(os.listdir(cfg.train.cache_dir)) == sorted(_names(cfg))


@pytest.mark.parametrize("start_method", ["spawn", "forkserver"])
def test_workers_that_are_not_forked_build_the_same_cache(workspace, start_method):
    cfg, items, _ = workspace

    assert build_cache(cfg, num_workers=2, start_method=start_method) == (len(items), 0, [])
    names = _names(cfg)
    for name, item in zip(names, items):
        assert _same(_load(cfg, name), _preprocessed(item))
    assert sorted(os.listdir(cfg.train.cache_dir)) == sorted(names)


@pytest.mark.parametrize("start_method", ["fork", "spawn"])
def test_workers_that_cannot_start_end_the_build_with_an_error(workspace, monkeypatch, start_method):
    cfg, _, _ = workspace
    make_dataset = precache3d.make_pretrain_dataset

    def make_dataset_then_lose_the_datalist(cfg, augment=True):
        dataset = make_dataset(cfg, augment=augment)  # works here; the workers come later and find no datalist
        os.unlink(cfg.train.dataset_path)
        return dataset

    monkeypatch.setattr(precache3d, "make_pretrain_dataset", make_dataset_then_lose_the_datalist)
    with pytest.raises(RuntimeError, match="the worker processes do not start"):
        build_cache(cfg, num_workers=2, start_method=start_method)
    assert os.listdir(cfg.train.cache_dir) == []


def test_datalist_that_changes_before_the_workers_read_it_is_reported(workspace, monkeypatch):
    cfg, items, _ = workspace
    names = _names(cfg)
    make_dataset = precache3d.make_pretrain_dataset
    builder = os.getpid()

    def make_dataset_then_change_the_datalist(cfg, augment=True):
        dataset = make_dataset(cfg, augment=augment)
        if os.getpid() == builder:  # two entries swapped and two gone, for the workers that come later
            _set_datalist(cfg, [items[1], items[0], items[2]])
        return dataset

    monkeypatch.setattr(precache3d, "make_pretrain_dataset", make_dataset_then_change_the_datalist)
    n_written, n_cached, failures = build_cache(cfg, num_workers=2)
    assert (n_written, n_cached) == (1, 0)
    assert [f["index"] for f in failures] == [0, 1, 3, 4]
    assert all("the datalist changed" in f["error"] for f in failures)
    assert os.listdir(cfg.train.cache_dir) == [names[2]]
    assert _same(_load(cfg, names[2]), _preprocessed(items[2]))


def test_seed_decides_the_frames_of_4d_volumes_for_any_number_of_workers(workspace):
    cfg, _, tmp_path = workspace
    items = [_write_volume(tmp_path / f"frames{i}.nii.gz", (40, 44, 32, 6), seed=i) for i in range(4)]
    _set_datalist(cfg, items)
    names = _names(cfg)

    for seed, num_workers in ((7, 0), (7, 1), (7, 3), (_seed_for_another_frame(items[0], 7), 2)):
        run = _with_cache_dir(cfg, tmp_path / f"cache_with_seed_{seed}_and_{num_workers}_workers")
        assert build_cache(run, num_workers=num_workers, seed=seed) == (len(items), 0, [])
        for index, item in enumerate(items):
            # python's generator is seeded with the seed plus the index of the volume before its transforms run
            assert _same(_load(run, names[index]), _preprocessed(item, seed, index))

    # the same from the command line
    config_file = tmp_path / "config.yaml"
    OmegaConf.save(cfg, config_file)
    args = ["--config-file", str(config_file), "--cache-dir", cfg.train.cache_dir, "--num-workers", "2", "--seed", "7"]
    assert main(get_args_parser().parse_args(args)) == 0
    for index, item in enumerate(items):
        assert _same(_load(cfg, names[index]), _preprocessed(item, 7, index))


def test_seed_is_drawn_and_printed_and_the_random_state_of_the_caller_is_kept(workspace, capsys):
    cfg, _, tmp_path = workspace
    items = [_write_volume(tmp_path / f"frames{i}.nii.gz", (40, 44, 32, 6), seed=i) for i in range(3)]
    _set_datalist(cfg, items)
    random.seed(1)
    state = random.getstate()

    assert build_cache(cfg, num_workers=0) == (len(items), 0, [])
    assert random.getstate() == state
    seed = int(re.search(r"seed (\d+)", capsys.readouterr().out).group(1))
    for index, (name, item) in enumerate(zip(_names(cfg), items)):
        assert _same(_load(cfg, name), _preprocessed(item, seed, index))  # the printed seed repeats the run


def test_main_passes_seed_and_start_method_on_and_leaves_pytorch_one_thread(workspace, monkeypatch):
    cfg, _, tmp_path = workspace
    config_file = tmp_path / "config.yaml"
    OmegaConf.save(cfg, config_file)
    args = ["--config-file", str(config_file), "--cache-dir", cfg.train.cache_dir]
    calls = []

    def build(cfg, **options):
        calls.append((options["seed"], options["start_method"], torch.get_num_threads()))
        return 0, 0, []

    monkeypatch.setattr(precache3d, "build_cache", build)
    torch.set_num_threads(2)
    assert main(get_args_parser().parse_args(args + ["--seed", "5", "--start-method", "spawn"])) == 0
    assert main(get_args_parser().parse_args(args)) == 0
    # by default the seed is drawn and multiprocessing chooses how to start the workers
    assert calls == [(5, "spawn", 1), (None, None, 1)]


def test_command_line_with_spawned_workers(workspace):
    cfg, _, tmp_path = workspace
    items = [_write_volume(tmp_path / f"frames{i}.nii.gz", (40, 44, 32, 6), seed=i) for i in range(3)]
    _set_datalist(cfg, items)
    config_file = tmp_path / "config.yaml"
    OmegaConf.save(cfg, config_file)

    # the script as the main module is where spawned workers differ most from forked ones
    run = subprocess.run(
        [sys.executable, precache3d.__file__, "--config-file", str(config_file), "--cache-dir", cfg.train.cache_dir,
         "--num-workers", "2", "--start-method", "spawn", "--seed", "3"],
        env=dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path)),
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    assert "wrote 3 cache files, 0 were already there, 0 failed" in run.stdout
    names = _names(cfg)
    for index, item in enumerate(items):
        assert _same(_load(cfg, names[index]), _preprocessed(item, 3, index))
    assert sorted(os.listdir(cfg.train.cache_dir)) == sorted(names)


@contextmanager
def _build_with_volumes_that_take_ten_minutes(cfg, tmp_path):
    """
    Runs the command line tool with two workers and volumes that take ten minutes: this file as a script, see its
    end. Yields the process and the process ids of its workers once both of them are at a volume.
    """
    config_file, in_progress = tmp_path / "config.yaml", tmp_path / "in_progress"
    OmegaConf.save(cfg, config_file)
    in_progress.mkdir()
    builder = subprocess.Popen(
        [sys.executable, __file__, str(in_progress), "--config-file", str(config_file),
         "--cache-dir", cfg.train.cache_dir, "--num-workers", "2", "--start-method", "fork"],
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_until(lambda: len(os.listdir(in_progress)) == 2)
        yield builder, [int(pid) for pid in os.listdir(in_progress)]
    finally:
        try:
            os.killpg(builder.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _has_ended(pid):
    """Whether a process is gone, or has ended and is only waiting for its parent to take note."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] == "Z"
    except FileNotFoundError:
        return True


@pytest.mark.parametrize("interrupted", ["the builder", "its process group"])
def test_ctrl_c_stops_the_workers_at_once_and_leaves_nothing_behind(workspace, interrupted):
    cfg, _, tmp_path = workspace
    with _build_with_volumes_that_take_ten_minutes(cfg, tmp_path) as (builder, workers):
        # a terminal sends Ctrl-C to the builder and its workers, kill -INT to the builder only
        if interrupted == "the builder":
            builder.send_signal(signal.SIGINT)
        else:
            os.killpg(builder.pid, signal.SIGINT)
        assert builder.wait(timeout=60) == -signal.SIGINT
        assert all(_has_ended(pid) for pid in workers)
    assert os.listdir(cfg.train.cache_dir) == []


def test_workers_end_with_a_builder_that_is_killed(workspace):
    cfg, items, tmp_path = workspace
    with _build_with_volumes_that_take_ten_minutes(cfg, tmp_path) as (builder, workers):
        builder.kill()
        builder.wait()
        _wait_until(lambda: all(_has_ended(pid) for pid in workers))
    # nobody was left to remove the staging directory, but it is not in the way of the next run
    (staging,) = os.listdir(cfg.train.cache_dir)
    assert staging.startswith(".precache-")
    assert build_cache(cfg, num_workers=0) == (len(items), 0, [])
    assert sorted(os.listdir(cfg.train.cache_dir)) == sorted(_names(cfg) + [staging])


def test_ctrl_c_without_workers_leaves_nothing_behind(workspace, monkeypatch):
    cfg, _, _ = workspace

    def interrupted(obj, f, **kwargs):
        with open(f, "wb") as partial:
            partial.write(b"partial")
        raise KeyboardInterrupt

    monkeypatch.setattr(torch, "save", interrupted)
    random.seed(1)
    state = random.getstate()
    with pytest.raises(KeyboardInterrupt):
        build_cache(cfg, num_workers=0)
    assert os.listdir(cfg.train.cache_dir) == []
    assert random.getstate() == state


if __name__ == "__main__":
    # the build of _build_with_volumes_that_take_ten_minutes: the command line tool, but a worker that starts on a
    # volume leaves a file named after its process id in the directory given as the first argument, and waits
    def takes_ten_minutes(item):
        Path(sys.argv[1], str(os.getpid())).touch()
        time.sleep(600)

    _at_the_start_of_each_volume(pytest.MonkeyPatch(), takes_ten_minutes)
    sys.exit(main(get_args_parser().parse_args(sys.argv[2:])))
