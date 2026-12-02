"""Tests of the window of the cache on the local disk (dinov2/data/local_window.py)."""

import json
import logging
import os
import signal
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from monai.transforms import Compose, Lambdad  # noqa: E402
import numpy as np  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from dinov2.configs import dinov2_default_config_3d  # noqa: E402
from dinov2.data import local_window, pretrain  # noqa: E402
from dinov2.data.fast_cache import FastNpyPretrainDataset  # noqa: E402
from dinov2.data.loaders import make_dataset_3d  # noqa: E402
from dinov2.data.local_window import (  # noqa: E402
    LocalFirst,
    LocalFirstCacheNTransDataset,
    LocalWindowSampler,
    WindowCopier,
    WindowIndex,
    WindowInUse,
    WindowLayout,
    cache_sources,
    read_window,
)
from dinov2.data.pretrain import local_window_layout, make_pretrain_data_loader  # noqa: E402

N_CHUNKS = 4


@pytest.fixture
def even_chunks(monkeypatch):
    """Volume i is in chunk i % n_chunks, whatever the temporary directory of the test is called."""

    def key(source):
        number = int(os.path.basename(source).split(".")[0].split("_")[1])
        return number, f"{number:016x}"

    monkeypatch.setattr(local_window, "_key", key)


def make_cache(directory, count=24, voxels=500):
    """Writes `count` float16 volumes; volume i is filled with the value i. Returns their paths."""
    os.makedirs(directory)
    sources = []
    for i in range(count):
        sources.append(os.path.join(directory, f"volume_{i:03d}.npy"))
        np.save(sources[-1], np.full(voxels, i, dtype=np.float16))
    return sources


@pytest.fixture
def copier_of(tmp_path):
    """Creates copiers for <tmp_path>/window and closes them after the test."""
    copiers = []

    def make(sources, n_chunks=N_CHUNKS, **options):
        for name, value in dict(budget_bytes=1 << 30, grace=0.0, threads=4, seed=0).items():
            options.setdefault(name, value)
        copiers.append(WindowCopier(WindowLayout(tmp_path / "window", n_chunks), sources, **options))
        return copiers[-1]

    yield make
    for copier in copiers:
        copier.close()


def publish(layout, index, chunks):
    """Does what the copier does to make chunks available: `chunks` is {chunk: serial number of the stay}."""
    os.makedirs(layout.root, exist_ok=True)
    window = {"version": 1, "sources": index.fingerprint, "chunks": {str(c): s for c, s in chunks.items()}}
    local_window._write_json(os.path.join(layout.root, "window.json"), window)


def use(copier, samples):
    """Does what the samplers of training do: reports {chunk: number of samples drawn from it}."""
    stays = read_window(copier.layout)["chunks"]
    uses = {f"{chunk}:{stays[str(chunk)]}": count for chunk, count in samples.items()}
    path = os.path.join(copier.layout.root, "usage", "training.json")
    local_window._write_json(path, {"sources": copier.index.fingerprint, "uses": uses, "crop_sets": uses})


def content(path):
    with open(path, "rb") as f:
        return f.read()


def partial_files(root):
    return [name for _, _, names in os.walk(root) for name in names if name.endswith(".tmp")]


def test_every_cache_file_has_one_place_in_the_window(tmp_path):
    layout = WindowLayout(tmp_path / "window", 16)
    sources = [f"/cold/cache/{i % 7:02x}/{i % 3:02x}/{i:06d}_img.npy" for i in range(300)]
    sources += ["/cold/a/same_name.pt", "/cold/b/same_name.pt"]  # the directory is part of what tells files apart

    places = [layout.place(source) for source in sources]
    assert len(set(places)) == len(sources)
    for (chunk, name), source in zip(places, sources):
        assert 0 <= chunk < 16 and name.endswith(os.path.basename(source))
    assert len({chunk for chunk, _ in places}) == 16
    chunk, name = places[0]
    assert layout.local_path(sources[0]) == os.path.join(str(tmp_path), "window", "chunks", f"{chunk:06d}", name)
    assert WindowLayout(tmp_path / "elsewhere", 16).place(sources[0]) == places[0]  # only the cache file decides

    index = WindowIndex(sources, 16)
    assert index.chunk_of.tolist() == [chunk for chunk, _ in places]
    members = [index.members(chunk).tolist() for chunk in range(16)]
    assert sorted(volume for chunk in members for volume in chunk) == list(range(len(sources)))
    assert all(index.chunk_of[volume] == chunk for chunk in range(16) for volume in members[chunk])
    # the fingerprint names the set of files, not their order
    assert WindowIndex(sources[::-1], 16).fingerprint == index.fingerprint
    assert WindowIndex(sources[1:], 16).fingerprint != index.fingerprint


def test_copier_fills_the_window_with_complete_copies(tmp_path, even_chunks, copier_of):
    sources = make_cache(tmp_path / "cache")
    copier = copier_of(sources)
    copier.run(exit_when_full=True, pause=0)

    assert sorted(copier.chunks()) == list(range(N_CHUNKS)) and copier.waiting_for == "nothing"
    for source in sources:
        assert content(copier.layout.local_path(source)) == content(source)
    assert copier.used() == sum(os.path.getsize(source) for source in sources)
    assert not partial_files(copier.layout.root)
    window = read_window(copier.layout)
    assert sorted(window["chunks"]) == ["0", "1", "2", "3"] and window["sources"] == copier.index.fingerprint
    assert len(set(window["chunks"].values())) == N_CHUNKS  # every stay in the window has its own number


def test_copier_stays_within_its_budget_until_training_has_used_the_volumes(tmp_path, even_chunks, copier_of):
    sources = make_cache(tmp_path / "cache")
    chunk_bytes = 6 * os.path.getsize(sources[0])
    copier = copier_of(sources, budget_bytes=2 * chunk_bytes + 100, reuse=2)
    copier.run(exit_when_full=True, pause=0)

    oldest, newest = copier.chunks()
    assert copier.used() == 2 * chunk_bytes and copier.waiting_for == "room"

    # every volume was used once, and reuse asks for twice: nothing leaves
    use(copier, {oldest: 6, newest: 6})
    assert not copier.step() and copier.chunks() == [oldest, newest]

    # the newest chunk has been used often enough, the oldest has not: it is the oldest ones that have to go first
    # only among those that may go, so the newest leaves
    use(copier, {oldest: 6, newest: 12})
    assert not copier.step()  # it left the window ...
    assert copier.chunks() == [oldest] and list(read_window(copier.layout)["chunks"]) == [str(oldest)]
    assert os.path.isdir(copier.layout.chunk_dir(newest))  # ... and its files are removed in the next round
    assert copier.step()
    assert not os.path.exists(copier.layout.chunk_dir(newest))
    assert len(copier.chunks()) == 2 and newest not in copier.chunks() and copier.used() == 2 * chunk_bytes


def test_files_of_a_chunk_that_left_stay_for_the_samples_still_being_loaded(tmp_path, even_chunks, copier_of):
    sources = make_cache(tmp_path / "cache")
    chunk_bytes = 6 * os.path.getsize(sources[0])
    copier = copier_of(sources, budget_bytes=2 * chunk_bytes + 100, grace=3600)
    copier.run(exit_when_full=True, pause=0)
    oldest, newest = copier.chunks()

    use(copier, {oldest: 6, newest: 6})
    for _ in range(3):
        assert not copier.step()
    # the oldest chunk is not drawn from any more, but a data loader worker that still loads one of its volumes
    # finds the file. Its space is not given to the next chunk before it is removed
    assert list(read_window(copier.layout)["chunks"]) == [str(newest)]
    assert all(os.path.exists(copier.layout.local_path(sources[i])) for i in range(24) if i % N_CHUNKS == oldest)
    assert copier.waiting_for == "room" and copier.used() == 2 * chunk_bytes


def test_disk_pressure_retires_a_used_chunk_even_below_the_configured_budget(
    tmp_path, even_chunks, copier_of, monkeypatch
):
    sources = make_cache(tmp_path / "cache")
    chunk_bytes = 6 * os.path.getsize(sources[0])
    copier = copier_of(sources, budget_bytes=4 * chunk_bytes, threads=1)
    assert copier.step() and copier.step()
    oldest, other = copier.chunks()
    # Another process took the remaining capacity. Removing one chunk frees enough to admit its replacement.
    usage = local_window.shutil.disk_usage(tmp_path)
    capacity = copier.used() + int(local_window._GIB / 16)
    monkeypatch.setattr(local_window.shutil, "disk_usage", lambda _: usage._replace(free=capacity - copier.used()))
    use(copier, {oldest: 6})
    copier.step()
    assert copier.chunks() == [other] and copier.waiting_for == "disk"
    assert copier.step() and len(copier.chunks()) == 2 and oldest not in copier.chunks()


def test_prefill_never_retires_chunks(tmp_path, even_chunks, copier_of):
    sources = make_cache(tmp_path / "cache")
    chunk_bytes = 6 * os.path.getsize(sources[0])
    with pytest.raises(ValueError, match="reuse"):
        copier_of(sources, reuse=-1)
    copier = copier_of(sources, budget_bytes=2 * chunk_bytes, reuse=0)
    copier.run(exit_when_full=True, pause=0)
    assert len(copier.chunks()) == 2 and not copier._retired


def test_samplers_are_told_that_a_chunk_left_before_the_next_copies_start(
    tmp_path, even_chunks, copier_of, monkeypatch
):
    sources = make_cache(tmp_path / "cache", count=36)
    chunk_bytes = 6 * os.path.getsize(sources[0])
    copier = copier_of(sources, n_chunks=6, budget_bytes=4 * chunk_bytes + 100, grace=3600)
    assert copier.step() and len(copier.chunks()) == 3
    oldest = copier.chunks()[0]
    use(copier, dict.fromkeys(copier.chunks(), 6))

    listed = []
    copy_file = local_window._copy_file

    def copy_and_look(*arguments):
        listed.append(str(oldest) in read_window(copier.layout)["chunks"])
        return copy_file(*arguments)

    monkeypatch.setattr(local_window, "_copy_file", copy_and_look)
    before = time.monotonic()
    # one round: the copier looks ahead, takes the oldest chunk out of the window, and copies the next one
    assert copier.step() and len(listed) == 6
    assert oldest not in copier.chunks() and len(copier.chunks()) == 3
    assert not any(listed)
    # the time its files stay starts when the samplers can know, however long the copies take after that
    assert copier._retired[oldest] >= before + 3600 and os.path.isdir(copier.layout.chunk_dir(oldest))


def test_copier_goes_through_the_whole_cache_and_starts_over_in_another_order(tmp_path, even_chunks, copier_of):
    sources = make_cache(tmp_path / "cache", count=36)
    chunk_bytes = 6 * os.path.getsize(sources[0])
    copier = copier_of(sources, n_chunks=6, budget_bytes=2 * chunk_bytes + 100)
    in_window, orders = {0: set(), 1: set()}, {}
    for _ in range(200):
        copier.step()
        current = copier._state["pass"]
        if current > 1:
            break
        in_window[current].update(copier.chunks())
        orders[current] = list(copier._orders[current])
        use(copier, dict.fromkeys(copier.chunks(), 6))  # training is faster than the copier

    assert in_window[0] == in_window[1] == set(range(6))
    assert sorted(orders[0]) == sorted(orders[1]) == list(range(6)) and orders[0] != orders[1]
    assert copier.used() <= copier.budget


def test_copier_copies_as_many_small_chunks_at_a_time_as_it_takes_to_keep_its_threads_busy(
    tmp_path, even_chunks, copier_of
):
    sources = make_cache(tmp_path / "cache")
    copier = copier_of(sources, n_chunks=24, threads=2)  # one volume per chunk
    assert copier.step() and len(copier.chunks()) == 8
    assert copier.step() and len(copier.chunks()) == 16
    copier.run(exit_when_full=True, pause=0)
    assert len(copier.chunks()) == 24 and not copier.step()

    # a chunk with many volumes is a round of its own
    large = WindowCopier(WindowLayout(tmp_path / "other_window", 2), sources, budget_bytes=1 << 30, threads=2)
    try:
        assert large.step() and len(large.chunks()) == 1
    finally:
        large.close()


def test_copier_takes_over_what_a_previous_one_left(tmp_path, even_chunks, copier_of, monkeypatch):
    sources = make_cache(tmp_path / "cache")
    first = copier_of(sources)
    first.run(exit_when_full=True, pause=0)
    stays = read_window(first.layout)["chunks"]
    first.close()

    # an interrupted copy: a file of chunk 1 is missing, and what was written of it is there under another name
    victim = first.layout.local_path(sources[5])
    os.unlink(victim)
    with open(f"{victim}.tmp", "wb") as f:
        f.write(b"the first half")
    copied = []
    copy_file = local_window._copy_file
    monkeypatch.setattr(
        local_window, "_copy_file", lambda source, *rest: copied.append(source) or copy_file(source, *rest)
    )

    second = copier_of(sources)
    # the complete chunks are in the window at once, as the same stays, so what training drew from them counts
    assert sorted(second.chunks()) == [0, 2, 3]
    assert read_window(second.layout)["chunks"] == {chunk: stay for chunk, stay in stays.items() if chunk != "1"}
    second.run(exit_when_full=True, pause=0)

    assert copied == [sources[5]] and content(victim) == content(sources[5])
    assert sorted(second.chunks()) == [0, 1, 2, 3] and not partial_files(second.layout.root)
    assert read_window(second.layout)["chunks"]["1"] not in stays.values()


def test_copier_keeps_the_chunks_for_another_list_of_volumes_of_the_same_cache(
    tmp_path, even_chunks, copier_of, monkeypatch
):
    sources = make_cache(tmp_path / "cache")
    first = copier_of(sources)
    first.run(exit_when_full=True, pause=0)
    stays = read_window(first.layout)["chunks"]
    first.close()
    monkeypatch.setattr(local_window, "_copy_file", lambda *_: pytest.fail("nothing has to be copied again"))

    # the high-resolution stage: the same cache without its small volumes (here all of chunk 3 and a few more)
    fewer = [source for i, source in enumerate(sources) if i % N_CHUNKS != 3 and i % 5]
    second = copier_of(fewer)
    second.run(exit_when_full=True, pause=0)

    assert sorted(second.chunks()) == [0, 1, 2] and second.waiting_for == "nothing"
    assert not os.path.exists(second.layout.chunk_dir(3))  # no volume of the list is in it: its space is freed
    window = read_window(second.layout)
    assert window["sources"] == second.index.fingerprint != first.index.fingerprint
    # these are new stays: what training drew from the chunks for the other list does not count for this one
    assert not set(window["chunks"].values()) & set(stays.values())
    # the copies of the volumes that are not listed any more stay until their chunk goes
    assert second.used() == 18 * os.path.getsize(sources[0])


def test_one_copier_fills_a_window_directory(tmp_path, even_chunks, copier_of):
    sources = make_cache(tmp_path / "cache")
    first = copier_of(sources)
    with pytest.raises(WindowInUse, match="another copier"):
        WindowCopier(first.layout, sources)
    with pytest.raises(ValueError, match="different datalist"):
        WindowCopier(first.layout, sources[1:])
    first.close()
    copier_of(sources)  # the directory is free again when the copier is gone

    with pytest.raises(ValueError, match="filled with 4 chunks, not 8"):
        WindowLayout(tmp_path / "window", 8).check()


def test_a_cache_file_that_cannot_be_copied_does_not_stop_the_copier(tmp_path, even_chunks, copier_of, caplog):
    sources = make_cache(tmp_path / "cache")
    os.unlink(sources[6])
    copier = copier_of(sources)
    with caplog.at_level(logging.WARNING, logger="dinov2"):
        copier.run(exit_when_full=True, pause=0)

    assert sorted(copier.chunks()) == list(range(N_CHUNKS))  # its chunk is available with the other volumes
    assert not os.path.exists(copier.layout.local_path(sources[6]))
    assert all(os.path.exists(copier.layout.local_path(source)) for source in sources[:6] + sources[7:])
    assert any("cannot copy" in record.message and sources[6] in record.message for record in caplog.records)


def test_empty_cache_is_not_published_and_a_populated_cache_can_be_retried(tmp_path, even_chunks, copier_of):
    source = tmp_path / "volume_000.npy"
    copier = copier_of([str(source)], n_chunks=1)
    with pytest.raises(RuntimeError, match="populate the source cache"):
        copier.step()
    assert read_window(copier.layout)["chunks"] == {}
    np.save(source, np.ones(2))
    assert copier.step() and copier.chunks() == [0]


def test_heartbeat_recreates_a_deleted_manifest(tmp_path, even_chunks, copier_of):
    copier = copier_of(make_cache(tmp_path / "cache"))
    copier.run(exit_when_full=True)
    manifest = read_window(copier.layout)
    os.unlink(os.path.join(copier.layout.root, "window.json"))
    copier._next_heartbeat = 0
    copier.step()
    assert read_window(copier.layout) == manifest


def test_parent_death_interrupts_a_copy_in_progress(tmp_path, even_chunks, copier_of, monkeypatch):
    copier = copier_of(make_cache(tmp_path / "cache"))
    copying = threading.Event()
    opened = []

    def blocked(source, target, stopping):
        opened.append(source)
        copying.set()
        assert stopping.wait(5), "the copier did not notice its parent had exited"
        raise InterruptedError

    monkeypatch.setattr(local_window, "_copy_file", blocked)
    copier.run(should_stop=copying.is_set)
    assert not copier.chunks() and 1 <= len(opened) <= copier.threads


def test_counts_all_worker_failures_on_a_partial_copy(tmp_path, even_chunks, copier_of, monkeypatch):
    sources = make_cache(tmp_path / "cache")
    copier = copier_of(sources)
    copy = local_window._copy_file

    def fail_even(source, target, stopping):
        if sources.index(source) % 2 == 0:
            raise OSError("bad file")
        return copy(source, target, stopping)

    monkeypatch.setattr(local_window, "_copy_file", fail_even)
    monkeypatch.setattr(copier.stopping, "wait", lambda _: False)
    copier.step()
    assert copier._counts["failed"] == 6 * sum(chunk % 2 == 0 for chunk in copier._orders[0][:3])
    assert all(chunk % 2 for chunk in copier.chunks())


def test_a_chunk_larger_than_half_the_budget_is_an_error(tmp_path, even_chunks, copier_of):
    sources = make_cache(tmp_path / "cache")
    copier = copier_of(sources, budget_bytes=int(1.5 * 6 * os.path.getsize(sources[0])))
    with pytest.raises(ValueError, match="less than two chunks: raise train.local_window.budget_gb"):
        copier.step()


def test_a_copy_has_its_name_only_when_it_is_complete(tmp_path, monkeypatch):
    source, target = str(tmp_path / "volume.npy"), str(tmp_path / "copy.npy")
    with open(source, "wb") as f:
        f.write(os.urandom(100_000))
    seen = {}
    fsync = os.fsync

    def look_and_sync(descriptor):
        seen.update(target=os.path.exists(target), partial=os.path.getsize(f"{target}.tmp"))
        fsync(descriptor)

    monkeypatch.setattr(os, "fsync", look_and_sync)
    assert local_window._copy_file(source, target, threading.Event()) == 100_000
    assert seen == {"target": False, "partial": 100_000}
    assert content(target) == content(source) and not partial_files(tmp_path)

    # a copy that fails or is interrupted leaves nothing behind
    def fail(descriptor):
        raise OSError("no space left on device")

    monkeypatch.setattr(os, "fsync", fail)
    with pytest.raises(OSError, match="no space left"):
        local_window._copy_file(source, str(tmp_path / "second.npy"), threading.Event())
    stopping = threading.Event()
    stopping.set()
    with pytest.raises(InterruptedError):
        local_window._copy_file(source, str(tmp_path / "third.npy"), stopping)
    assert sorted(os.listdir(tmp_path)) == ["copy.npy", "volume.npy"]


def take(sampler, count):
    iterator = iter(sampler)
    return [next(iterator) for _ in range(count)]


def window_of(tmp_path, count=24, n_chunks=N_CHUNKS):
    """A layout and an index for volumes that only exist as names (a sampler does not read files)."""
    sources = [f"/cache/volume_{i:03d}.npy" for i in range(count)]
    return WindowLayout(tmp_path / "window", n_chunks), WindowIndex(sources, n_chunks)


def sampler_of(layout, index, **options):
    options.setdefault("refresh", 0.0)  # look at the window before every draw
    options.setdefault("start", 0)
    options.setdefault("step", 1)
    return LocalWindowSampler(layout=layout, index=index, **options)


def test_sampler_draws_the_volumes_of_the_window_in_shuffled_passes(tmp_path, even_chunks):
    layout, index = window_of(tmp_path)
    publish(layout, index, {1: 1, 2: 2})
    drawn = take(sampler_of(layout, index), 36)

    in_window = [i for i in range(24) if i % N_CHUNKS in (1, 2)]
    assert sorted(drawn[:12]) == sorted(drawn[12:24]) == sorted(drawn[24:]) == in_window
    assert drawn[:12] != drawn[12:24] and drawn[:12] != in_window
    assert take(sampler_of(layout, index), 36) == drawn  # the seed decides
    assert take(sampler_of(layout, index, seed=1), 12) != drawn[:12]


def test_processes_of_a_machine_share_the_volumes_of_the_window(tmp_path, even_chunks):
    layout, index = window_of(tmp_path)
    publish(layout, index, {chunk: chunk + 1 for chunk in range(N_CHUNKS)})
    shares = [take(sampler_of(layout, index, start=rank, step=3), 8) for rank in range(3)]

    assert sorted(volume for share in shares for volume in share) == list(range(24))  # nothing twice, nothing left out
    assert [len(set(share)) for share in shares] == [8, 8, 8]

    # a process whose share of a small window is empty draws from all of it rather than wait
    publish(layout, index, {0: 9})
    only = WindowIndex(["/cache/volume_000.npy", "/cache/volume_001.npy"], N_CHUNKS)
    publish(layout, only, {0: 9})
    assert take(sampler_of(layout, only, start=1, step=2), 3) == [0, 0, 0]


def test_global_rank_changes_the_order_within_the_same_local_shard(tmp_path, even_chunks, monkeypatch):
    layout, index = window_of(tmp_path)
    publish(layout, index, {chunk: chunk + 1 for chunk in range(N_CHUNKS)})

    def draw(global_rank):
        monkeypatch.setattr(local_window.distributed, "get_global_rank", lambda: global_rank)
        return take(sampler_of(layout, index, start=0, step=2), 12)

    node0, node1 = draw(0), draw(2)
    assert sorted(node0) == sorted(node1) and node0 != node1
    assert draw(2) == node1


def test_crop_sets_do_not_advance_chunk_eviction(tmp_path, even_chunks, copier_of):
    sources = make_cache(tmp_path / "cache")
    chunk_bytes = 6 * os.path.getsize(sources[0])
    copier = copier_of(sources, budget_bytes=2 * chunk_bytes)
    copier.run(exit_when_full=True)
    sampler = sampler_of(copier.layout, copier.index, samples_per_draw=4)
    sampler.report_every = 0
    iterator = iter(sampler)
    for _ in range(4):
        next(iterator)
    assert sum(copier._uses().values()) == pytest.approx(3 / 6)
    before = copier.chunks()
    stays = read_window(copier.layout)["chunks"]
    legacy = {f"{chunk}:{stays[str(chunk)]}": 100 for chunk in before}
    local_window._write_json(
        os.path.join(copier.layout.root, "usage", "old-rank.json"), {"sources": copier.index.fingerprint, "uses": legacy}
    )
    assert not copier.step() and copier.chunks() == before
    for _ in range(9):
        next(iterator)
    assert list(copier._uses().values()) == [1, 1]
    copier.step()
    assert len(copier.chunks()) == 1


def test_sampler_follows_the_window(tmp_path, even_chunks):
    layout, index = window_of(tmp_path)
    chunk = {c: [i for i in range(24) if i % N_CHUNKS == c] for c in range(N_CHUNKS)}
    publish(layout, index, {0: 1, 1: 2})
    iterator = iter(sampler_of(layout, index))
    first = [next(iterator) for _ in range(5)]
    assert set(first) <= set(chunk[0] + chunk[1])

    # chunk 0 leaves and chunk 2 enters: the pass goes on with what is left of chunk 1, and with chunk 2
    publish(layout, index, {1: 2, 2: 3})
    rest = sorted(set(chunk[1]) - set(first)) + chunk[2]
    assert sorted(next(iterator) for _ in range(len(rest))) == sorted(rest)
    # and the passes after that are over the two chunks of the window
    assert sorted(next(iterator) for _ in range(12)) == sorted(chunk[1] + chunk[2])


def test_sampler_reports_the_samples_it_drew_from_every_chunk(tmp_path, even_chunks):
    layout, index = window_of(tmp_path)
    publish(layout, index, {0: 5, 1: 6})
    sampler = sampler_of(layout, index, samples_per_draw=2)
    sampler.report_every = 0.0
    iterator = iter(sampler)

    def reported():
        (name,) = os.listdir(os.path.join(layout.root, "usage"))
        with open(os.path.join(layout.root, "usage", name)) as f:
            return json.load(f)

    drawn = [next(iterator) for _ in range(10)]
    counted = drawn[:-1]  # the report is written when the sampler looks at the window, before the next draw
    in_chunk_0 = sum(volume % N_CHUNKS == 0 for volume in counted)
    assert reported() == {
        "sources": index.fingerprint,
        "uses": {"0:5": in_chunk_0, "1:6": len(counted) - in_chunk_0},
        "crop_sets": {"0:5": 2 * in_chunk_0, "1:6": 2 * (len(counted) - in_chunk_0)},
    }

    # a chunk that left and came back starts again: the samples count for one stay in the window
    publish(layout, index, {1: 6})
    next(iterator)
    publish(layout, index, {0: 7, 1: 6})
    again = [next(iterator) for _ in range(8)]
    uses = reported()["uses"]
    assert "0:5" not in uses and uses.get("0:7", 0) == sum(volume % N_CHUNKS == 0 for volume in again[:-1])
    assert uses["1:6"] > len(counted) - in_chunk_0


def test_sampler_waits_until_the_copier_made_volumes_of_its_list_available(tmp_path, even_chunks):
    layout, index = window_of(tmp_path)
    other = WindowIndex([f"/cache/volume_{i:03d}.npy" for i in range(8)], N_CHUNKS)
    publish(layout, other, {0: 1})  # a window for another list of volumes is not one to draw from
    threading.Timer(0.4, publish, (layout, index, {2: 1})).start()
    started = time.monotonic()
    volume = next(iter(sampler_of(layout, index, refresh=0.01)))

    assert time.monotonic() - started >= 0.3 and volume % N_CHUNKS == 2


def test_precached_volumes_are_read_from_the_window_when_they_are_there(tmp_path, even_chunks, copier_of, caplog):
    sources = make_cache(tmp_path / "cache")
    layout = WindowLayout(tmp_path / "window", N_CHUNKS)
    dataset = FastNpyPretrainDataset([{"cached_image": source} for source in sources], local_first=LocalFirst(layout))
    assert cache_sources(dataset) == sources

    assert dataset[5].tolist() == [5.0] * 500  # no window yet: from the cache
    copier_of(sources).run(exit_when_full=True, pause=0)
    volume = dataset[5]
    assert volume.tolist() == [5.0] * 500 and volume.dtype == torch.float32
    # the copy is what is read. Nothing changes a copy; the test does, to tell the two files apart
    np.save(layout.local_path(sources[5]), np.full(3, 77, dtype=np.float16))
    assert dataset[5].tolist() == [77.0] * 3
    os.unlink(layout.local_path(sources[5]))
    assert dataset[5].tolist() == [5.0] * 500
    assert (dataset.local_first._local, dataset.local_first._cold) == (2, 2)

    # a copy that cannot be read is no reason to fail: the cache has the volume
    with open(layout.local_path(sources[6]), "wb") as f:
        f.write(b"not a volume")
    with caplog.at_level(logging.WARNING, logger="dinov2"):
        assert dataset[6].tolist() == [6.0] * 500
    assert "could not read" in caplog.text and sources[6] in caplog.text


def test_monai_cache_files_are_read_from_the_window_when_they_are_there(tmp_path, copier_of):
    datalist = tmp_path / "datalist.json"
    datalist.write_text(json.dumps([{"value": i} for i in range(12)]))
    layout = WindowLayout(tmp_path / "window", N_CHUNKS)
    dataset = make_dataset_3d(
        dataset_path=str(datalist),
        cache_path=str(tmp_path / "cache"),
        data_min_axis_size=0,
        transform=Compose(
            [
                Lambdad(keys="value", func=lambda value: torch.full((2, 2), float(value))),  # cached
                Lambdad(keys="value", func=lambda volume: volume + 0.5),
            ]
        ),
        cache_n_trans=1,
        local_first=LocalFirst(layout),
    )
    assert isinstance(dataset, LocalFirstCacheNTransDataset)

    # without a window this is the dataset of MONAI: it computes what is not cached and writes it to the cache
    assert [dataset[i]["value"].tolist() for i in range(12)] == [[[i + 0.5] * 2] * 2 for i in range(12)]
    sources = cache_sources(dataset)
    assert sorted(os.path.basename(source) for source in sources) == sorted(os.listdir(tmp_path / "cache"))

    copier_of(sources).run(exit_when_full=True, pause=0)
    assert all(content(layout.local_path(source)) == content(source) for source in sources)
    torch.save({"value": torch.full((2, 2), 70.0)}, layout.local_path(sources[4]))  # to tell the two files apart
    assert dataset[4]["value"].tolist() == [[70.5] * 2] * 2
    os.unlink(layout.local_path(sources[4]))
    assert dataset[4]["value"].tolist() == [[4.5] * 2] * 2
    assert len(os.listdir(tmp_path / "cache")) == 12  # the dataset writes to the cache, never to the window


def test_a_window_needs_a_cache(tmp_path):
    datalist = tmp_path / "datalist.json"
    datalist.write_text(json.dumps([{"value": 1}]))
    dataset = make_dataset_3d(
        dataset_path=str(datalist), cache_path=None, data_min_axis_size=0, transform=Compose([]), cache_n_trans=0
    )
    with pytest.raises(ValueError, match="needs a cache"):
        cache_sources(dataset)


def test_training_reads_local_copies_while_the_window_rolls_through_the_cache(tmp_path, even_chunks, copier_of):
    sources = make_cache(tmp_path / "cache", count=36)
    chunk_bytes = 6 * os.path.getsize(sources[0])
    copier = copier_of(sources, n_chunks=6, budget_bytes=3 * chunk_bytes + 100, grace=1.0)
    layout = copier.layout
    dataset = FastNpyPretrainDataset([{"cached_image": source} for source in sources], local_first=LocalFirst(layout))
    sampler = sampler_of(layout, WindowIndex(sources, 6), refresh=0.01)
    sampler.report_every = 0.01
    loader = torch.utils.data.DataLoader(dataset, batch_size=4, sampler=sampler, num_workers=0)
    rolling = threading.Thread(target=copier.run, kwargs={"pause": 0.01})
    rolling.start()

    seen = set()
    deadline = time.monotonic() + 120
    try:
        for batch in loader:
            assert bool((batch == batch[:, :1]).all())  # every volume is whole
            seen.update(int(value) for value in batch[:, 0])
            assert time.monotonic() < deadline
            if copier._state["pass"] >= 1 and len(seen) == 36:
                break
    finally:
        copier.stopping.set()
        rolling.join()

    # the cache holds six chunks and the window three: everything was trained on, from the local disk only
    assert (dataset.local_first._cold, dataset.local_first._local > 100) == (0, True)
    assert copier.used() <= copier.budget and len(copier.chunks()) <= 3


def _write_manifest(tmp_path, count=8):
    """A precached manifest of small float16 volumes, as tools/precache_3d.py --mode fast-npy writes it."""
    os.makedirs(tmp_path / "cache")
    items = []
    for i in range(count):
        path = str(tmp_path / "cache" / f"volume_{i:03d}.npy")
        np.save(path, np.random.default_rng(i).uniform(-1, 1, (1, 40, 44, 32)).astype(np.float16))
        items.append({"image": f"volume_{i}.nii.gz", "cached_image": path, "shape": [40, 44, 32], "spacing": [1, 1, 2]})
    (tmp_path / "manifest.json").write_text(json.dumps(items))
    return items


def _window_config(tmp_path, **window):
    settings = {
        "train": {
            "dataset_path": str(tmp_path / "manifest.json"),
            "cache_dir": None,
            "batch_size_per_gpu": 2,
            "num_workers": 2,
            "local_window": {"dir": str(tmp_path / "window"), "chunks": 4, "budget_gb": 1, **window},
        },
        "crops": {"global_crops_size": 32, "local_crops_size": 16},
    }
    return OmegaConf.merge(OmegaConf.create(dinov2_default_config_3d), OmegaConf.create(settings))


def test_the_window_is_off_unless_a_directory_is_set(tmp_path):
    cfg = OmegaConf.create(dinov2_default_config_3d)
    assert cfg.train.local_window.dir is None and local_window_layout(cfg) is None
    del cfg.train["local_window"]  # a config saved before the setting existed
    assert local_window_layout(cfg) is None
    layout = local_window_layout(_window_config(tmp_path))
    assert (layout.root, layout.n_chunks) == (str(tmp_path / "window"), 4)


def test_the_script_fills_the_window_and_ends(tmp_path, capsys):
    items = _write_manifest(tmp_path)
    config_file = tmp_path / "config.yaml"
    OmegaConf.save(_window_config(tmp_path), config_file)
    arguments = ["--config-file", str(config_file), "--exit-when-full", "train.local_window.threads=2"]

    handlers = [signal.getsignal(number) for number in (signal.SIGTERM, signal.SIGINT)]
    assert local_window.main(local_window.get_args_parser().parse_args(arguments)) == 0
    # the script stops cleanly on these signals while it runs, and leaves them as they were
    assert [signal.getsignal(number) for number in (signal.SIGTERM, signal.SIGINT)] == handlers
    layout = WindowLayout(tmp_path / "window", 4)
    assert all(content(layout.local_path(item["cached_image"])) == content(item["cached_image"]) for item in items)
    assert read_window(layout)["chunks"]

    # without a directory there is nothing to fill
    arguments[-1] = "train.local_window.dir=null"
    assert local_window.main(local_window.get_args_parser().parse_args(arguments)) == 2
    assert "set train.local_window.dir" in capsys.readouterr().err


def test_training_reports_a_conflicting_standalone_copier(tmp_path, copier_of, capfd):
    items = _write_manifest(tmp_path)
    cfg = _window_config(tmp_path)
    copier_of([item["cached_image"] for item in items[1:]])
    sampler = pretrain.make_local_window_sampler(cfg, pretrain.make_pretrain_dataset(cfg))
    try:
        assert sampler._copier.wait(timeout=40) != 0
        with pytest.raises(RuntimeError, match="local window copier failed"):
            next(iter(sampler))
        logs = capfd.readouterr()
        assert "different datalist" in logs.out + logs.err
    finally:
        sampler._copier.terminate()
        sampler._copier.wait(timeout=10)


def test_pretraining_loader_starts_the_copier_and_draws_from_the_window(tmp_path, monkeypatch):
    items = _write_manifest(tmp_path)
    cfg = _window_config(tmp_path)
    started = []
    monkeypatch.setattr(pretrain, "start_copier", lambda cfg: started.append(local_window.start_copier(cfg)))
    try:
        batch = next(iter(make_pretrain_data_loader(cfg, inputs_dtype=torch.half, seed=0)))

        assert batch["collated_global_crops"].shape == (4, 1, 32, 32, 32)
        assert batch["collated_local_crops"].shape == (16, 1, 16, 16, 16)
        assert batch["collated_global_crops"].dtype == torch.half
        # the copier is a process of its own, started with the config of training; it fills the window
        (copier,) = started
        layout = WindowLayout(tmp_path / "window", 4)
        deadline = time.monotonic() + 60
        while not all(os.path.exists(layout.local_path(item["cached_image"])) for item in items):
            assert copier.poll() is None and time.monotonic() < deadline
            time.sleep(0.1)
        assert all(content(layout.local_path(item["cached_image"])) == content(item["cached_image"]) for item in items)
    finally:
        for copier in started:
            copier.terminate()
            copier.wait(30)
