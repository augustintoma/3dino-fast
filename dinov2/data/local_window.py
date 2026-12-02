# This code is licensed under the CC BY-NC-ND 4.0 license
# found in the LICENSE file in the root directory of this source tree.

"""
Train from a window of the cache on the local disk while the cache itself stays on slow storage.

Pretraining reads one cache file per sample, at random over the whole dataset. When the cache is on storage that
is slow to read (a mounted bucket, a network file system) and the fast local disk is too small to hold it, every
sample is a cold read and the GPUs wait for the storage. With train.local_window.dir set, a part of the cache,
the window, is kept on the local disk and training reads only from there:

  - The copier (WindowCopier, started by training, or this file run as a script) copies the cache to the window
    directory one chunk at a time. A chunk is a fixed pseudo-random group of volumes. Every file is read once,
    from start to end, with many files at the same time, which is what such storage is fastest at.
  - The sampler (LocalWindowSampler) draws only volumes whose chunk is in the window, so the data loader workers
    read local files. Training never waits for the copier: it keeps drawing from what is there.
  - When the window is full, the copier removes the oldest chunk whose volumes were used at least
    train.local_window.reuse times on average, and copies the next one. When every chunk has been in the window
    the next pass over the cache starts, in another order.

How often a volume is used while it is in the window follows from the two speeds: if the GPUs consume samples
N times faster than the storage delivers volumes, a volume is used about N times before it leaves (the copier
logs the number). Every use is another random set of crops. What changes compared to sampling the whole dataset
is that a batch is drawn from the volumes in the window, and that the uses of one volume are close together in
time instead of spread over the run.

Example (fill the window before training starts; without --exit-when-full it keeps the window rolling):
    PYTHONPATH=. python dinov2/data/local_window.py \
        --config-file dinov2/configs/ssl3d_default_config.yaml \
        --cache-dir path/to/cache_dir \
        --exit-when-full \
        train.local_window.dir=/mnt/local_ssd/3dino_window

The window directory belongs to the copier: it removes what it finds there. One copier fills a directory at a
time, a second one that is started for it ends at once. The copier can be stopped and started again, also for
another list of volumes of the same cache (the high-resolution stage, which filters small volumes differently):
it keeps the chunks that are there and copies what they miss. A copy gets its name when it is complete, and a
cache file that is not in the window is read from the cache, so training gets the same data whatever the copier
does, only slower.
"""

import argparse
import atexit
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import logging
import os
import random
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

from monai.data import CacheNTransDataset
import numpy as np
from omegaconf import OmegaConf
import torch
from torch.utils.data.sampler import Sampler

import dinov2.distributed as distributed
from dinov2.data.fast_cache import FastNpyPretrainDataset


logger = logging.getLogger("dinov2")

_BLOCK = 8 << 20  # bytes per read of the copier
_STOP_SIGNALS = (signal.SIGTERM, signal.SIGINT)
_GIB = float(1 << 30)


class WindowInUse(RuntimeError):
    """Another copier is filling the window directory."""


def _key(source):
    """First 64 bits of the hash of a cache file path (the chunk and the process share of the volume), and the rest."""
    digest = hashlib.sha1(os.fsencode(source)).digest()
    return int.from_bytes(digest[:8], "big"), digest[8:16].hex()


def _read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _write_json(path, content):
    """Replaces a file in one step, so that a reader sees the old content or the new one."""
    partial = f"{path}.{os.getpid()}.tmp"
    with open(partial, "w") as f:
        json.dump(content, f)
    os.replace(partial, path)


class WindowLayout:
    """
    Where the copy of a cache file is in the window directory.

    The chunk of a volume is a hash of the path of its cache file, so it does not depend on the datalist the
    volume is listed in or on its position there. The copy of path/to/<name> is <root>/chunks/<chunk>/<hash>-<name>.
    """

    def __init__(self, root, n_chunks):
        self.root = os.path.abspath(os.fspath(root))
        self.n_chunks = int(n_chunks)
        if self.n_chunks < 1:
            raise ValueError(f"train.local_window.chunks must be positive, got {n_chunks}")

    def chunk_dir(self, chunk):
        return os.path.join(self.root, "chunks", f"{chunk:06d}")

    def place(self, source):
        """Chunk of a cache file, and the name of its copy in the directory of the chunk."""
        key, name = _key(source)
        return key % self.n_chunks, f"{name}-{os.path.basename(source)}"

    def local_path(self, source):
        chunk, name = self.place(source)
        return os.path.join(self.chunk_dir(chunk), name)

    def check(self, create=False):
        """Refuses a window directory that was filled with another number of chunks: its copies are elsewhere."""
        path = os.path.join(self.root, "layout.json")
        expected = {"version": 1, "chunks": self.n_chunks}
        stored = _read_json(path)
        if stored is None and create:
            _write_json(path, expected)
        elif stored is not None and stored != expected:
            raise ValueError(
                f"{self.root} was filled with {stored.get('chunks')} chunks, not {self.n_chunks}: "
                "set train.local_window.chunks to that number, or empty the directory"
            )


class WindowIndex:
    """
    The chunk of every volume of a dataset and the volumes of every chunk, by position in the dataset.

    Args:
        sources: The cache file of every volume (cache_sources).
        n_chunks: Number of chunks of the window layout.
    """

    def __init__(self, sources, n_chunks):
        keys = np.fromiter((_key(source)[0] for source in sources), dtype=np.uint64, count=len(sources))
        self.chunk_of = (keys % np.uint64(n_chunks)).astype(np.int64)
        # the bits the chunk does not use decide which process of a machine draws the volume
        self.slot_of = keys // np.uint64(n_chunks)
        self._order = np.argsort(self.chunk_of, kind="stable")
        self._bounds = np.searchsorted(self.chunk_of[self._order], np.arange(n_chunks + 1))
        # says which list of volumes a window was filled for: the same for the same files in any order
        self.fingerprint = f"{len(keys)}-{int(keys.sum(dtype=np.uint64)):016x}"

    def members(self, chunk):
        """Positions of the volumes of a chunk."""
        return self._order[self._bounds[chunk]:self._bounds[chunk + 1]]


def _cache_file(dataset, item):
    """The file MONAI caches a datalist item in (PersistentDataset._cachecheck)."""
    return dataset.cache_dir / f"{dataset.hash_func(item).decode('utf-8')}{dataset.transform_hash}.pt"


def cache_sources(dataset):
    """
    The cache file of every volume of a pretraining dataset, by position in the dataset.

    Raises:
        ValueError: The dataset has no cache directory, so there is nothing to keep a window of.
    """
    if isinstance(dataset, FastNpyPretrainDataset):
        return [item["cached_image"] for item in dataset.data]
    if dataset.cache_dir is None:
        raise ValueError("train.local_window needs a cache: give --cache-dir, or train from a precached manifest")
    return [str(_cache_file(dataset, item)) for item in dataset.data]


class LocalFirst:
    """
    Reads the cache file of a volume from the window if its copy is there, and from the cache itself if not.

    Both give the same result: a copy has its name only once it is complete. Reads that go to the cache are slow.
    They are rare while the sampler draws from the window, so many of them mean that something is wrong (no
    copier, another datalist): each data loader worker counts them and says so in the log.
    """

    report_every = 600.0  # seconds

    def __init__(self, layout):
        self.layout = layout
        self._local = self._cold = 0
        self._reported = time.monotonic()

    def __call__(self, source, load, load_source=None):
        """
        Args:
            source: Path of the cache file.
            load: Function that reads a cache file, given its path.
            load_source: What to call with `source` instead of `load` when the copy cannot be used.
        Returns:
            What the function returned.
        """
        local = self.layout.local_path(source)
        try:
            result = load(local)
            self._local += 1
        except Exception as error:
            # no copy (any more): the copier removes chunks while training runs. A copy that cannot be read is
            # not worth stopping for either, because the cache has the file
            if not isinstance(error, FileNotFoundError):
                logger.warning(f"local window: could not read {local} ({error!r}), reading {source}")
            result = (load_source or load)(source)
            self._cold += 1
        self._report()
        return result

    def _report(self):
        now = time.monotonic()
        if now - self._reported < self.report_every:
            return
        total = self._local + self._cold
        if self._cold > 0.02 * total:
            logger.warning(
                f"local window: {self._cold} of the last {total} volumes of this worker were not in "
                f"{self.layout.root} and were read from the cache"
            )
        self._local = self._cold = 0
        self._reported = now


def _torch_load(path):
    try:
        return torch.load(path, weights_only=False)  # what MONAI caches is a pickled MetaTensor
    except TypeError:  # a torch without the argument
        return torch.load(path)


class LocalFirstCacheNTransDataset(CacheNTransDataset):
    """CacheNTransDataset that looks for a cache file in the local window before it looks in the cache directory."""

    def __init__(self, *args, local_first, **kwargs):
        super().__init__(*args, **kwargs)
        self.local_first = local_first

    def _cachecheck(self, item_transformed):
        if self.cache_dir is None:
            return super()._cachecheck(item_transformed)
        source = str(_cache_file(self, item_transformed))
        # without a copy this is the dataset of MONAI: it reads the cache file, or computes and writes it
        fallback = super()._cachecheck
        return self.local_first(source, _torch_load, lambda _: fallback(item_transformed))


def read_window(layout):
    """
    What the copier last published: {"sources": the list of volumes the window is filled for (a fingerprint),
    "chunks": {chunk: serial number of its stay in the window}}. None if there is no window yet.
    """
    return _read_json(os.path.join(layout.root, "window.json"))


class LocalWindowSampler(Sampler):
    """
    Infinite sampler over the volumes whose chunk is in the local window.

    Every process of a machine draws from its own share of the volumes, in shuffled passes over what is in the
    window. A chunk that enters the window joins the pass that is under way, and a chunk that leaves is dropped
    from the rest of it. While the window is empty the sampler waits.

    The sampler writes volume draws and crop-set counts to <window>/usage/. The copier uses the volume draws
    to decide when a chunk has been read often enough to make room for others.

    Args:
        layout: Layout of the window directory.
        index: WindowIndex of the dataset.
        seed: Seed of the shuffling.
        start: Which share of the volumes this process draws (default: its rank on its machine).
        step: Number of shares (default: number of training processes on the machine).
        samples_per_draw: Number of training samples made from each volume that is drawn.
        refresh: Seconds between two looks at the window.
        copier: Copier subprocess started by this rank, if any.
    """

    report_every = 5.0  # seconds between two updates of the usage file
    stale_after = 300.0  # seconds without a sign of the copier before a warning

    def __init__(self, *, layout, index, seed=0, start=None, step=None, samples_per_draw=1, refresh=2.0, copier=None):
        self.layout = layout
        self.index = index
        self._seed = seed
        self._start = distributed.get_local_rank() if start is None else start
        self._step = distributed.get_local_size() if step is None else step
        self._samples_per_draw = samples_per_draw
        self._copier = copier
        self._refresh = refresh
        self._drawn = np.zeros(layout.n_chunks, dtype=np.int64)
        self._usage_file = os.path.join(
            layout.root, "usage", f"{socket.gethostname()}-{os.getpid()}-{self._start}of{self._step}.json"
        )
        self._next_look = self._next_report = self._next_complaint = 0.0
        self._checked = False

    def __iter__(self):
        generator = np.random.default_rng([self._seed, distributed.get_global_rank()])
        window = {}
        pending = np.empty(0, dtype=np.int64)
        position = 0
        while True:
            latest = self._look(window)
            if latest is not None:
                # finish the pass with what stayed and what entered
                stayed = {chunk for chunk, serial in latest.items() if window.get(chunk) == serial}
                entered = [chunk for chunk in latest if chunk not in stayed]
                rest = pending[position:]
                rest = rest[np.isin(self.index.chunk_of[rest], list(stayed))]
                pending, position = generator.permutation(np.concatenate([rest, self._share(entered)])), 0
                # the samples of a chunk count for one stay in the window
                self._drawn[np.array([chunk for chunk in window if chunk not in stayed], dtype=np.int64)] = 0
                window = latest
            if position == len(pending):
                pending, position = generator.permutation(self._share(list(window), or_all=True)), 0
            volume = int(pending[position])
            position += 1
            self._drawn[self.index.chunk_of[volume]] += 1
            yield volume

    def _share(self, chunks, or_all=False):
        """The volumes of some chunks that this process draws: its share, or all of them if the share is empty."""
        volumes = [self.index.members(chunk) for chunk in chunks]
        volumes = np.concatenate(volumes) if volumes else np.empty(0, dtype=np.int64)
        mine = volumes[self.index.slot_of[volumes] % np.uint64(self._step) == self._start]
        return volumes if or_all and not len(mine) else mine

    def _look(self, window):
        """
        Reads the window, at most every `refresh` seconds, and waits while it has nothing to draw from.

        Returns:
            The chunks of the window if they are not the given ones, None otherwise.
        """
        if window and time.monotonic() < self._next_look:
            return None
        waiting_since, said = time.monotonic(), None
        while True:
            self._next_look = time.monotonic() + self._refresh
            latest = self._read()
            self._report({chunk: serial for chunk, serial in latest.items() if window.get(chunk) == serial})
            if latest:
                return latest if latest != window else None
            now = time.monotonic()
            if said is None or now - said >= 30:
                logger.info(
                    f"local window: waiting for the copier to make volumes available in {self.layout.root} "
                    f"({now - waiting_since:.0f} s)"
                )
                said = now
            time.sleep(min(1.0, self._refresh))

    def _read(self):
        """{chunk: serial number of its stay} of the chunks of the window that hold volumes of this dataset."""
        if self._copier is not None and self._copier.poll() not in (None, 0):
            raise RuntimeError(f"local window copier failed for {self.layout.root}; see the copier log")
        window = read_window(self.layout)
        if window is None:
            return {}
        if window.get("sources") != self.index.fingerprint:
            self._complain(f"{self.layout.root} is filled for another list of volumes: waiting for its copier")
            return {}
        if not self._checked:
            self.layout.check()
            self._checked = True
        try:
            age = time.time() - os.path.getmtime(os.path.join(self.layout.root, "window.json"))
        except OSError:
            age = 0.0
        if age > self.stale_after:
            self._complain(f"{self.layout.root} has not changed for {age:.0f} s: is the copier running?")
        chunks = {int(chunk): serial for chunk, serial in window["chunks"].items()}
        return {chunk: serial for chunk, serial in chunks.items() if len(self.index.members(chunk))}

    def _complain(self, message):
        if time.monotonic() >= self._next_complaint:
            logger.warning(f"local window: {message}")
            self._next_complaint = time.monotonic() + self.stale_after

    def _report(self, window):
        """Reports volume draws and crop sets produced during each chunk's current stay."""
        if time.monotonic() < self._next_report:
            return
        self._next_report = time.monotonic() + self.report_every
        draws = {f"{chunk}:{serial}": int(self._drawn[chunk]) for chunk, serial in window.items() if self._drawn[chunk]}
        crop_sets = {stay: count * self._samples_per_draw for stay, count in draws.items()}
        try:
            os.makedirs(os.path.dirname(self._usage_file), exist_ok=True)
            # A standalone copier from an older checkout reads "uses" to decide when to evict.
            _write_json(self._usage_file, {"sources": self.index.fingerprint, "uses": draws, "crop_sets": crop_sets})
        except OSError as error:  # the copier then keeps the chunks longer, which is no reason to stop training
            self._complain(f"could not write {self._usage_file}: {error}")


_buffers = threading.local()


def _copy_file(source, target, stopping):
    """
    Copies a file. The copy gets its name when it is complete and written to the disk.

    Returns:
        Size of the file.
    """
    if not hasattr(_buffers, "block"):
        _buffers.block = bytearray(_BLOCK)
    block = memoryview(_buffers.block)
    partial = f"{target}.tmp"
    copied = 0
    try:
        with open(source, "rb", buffering=0) as reader, open(partial, "wb", buffering=0) as writer:
            while True:
                if stopping.is_set():
                    raise InterruptedError("the copier is stopping")
                read = reader.readinto(block)
                if not read:
                    break
                written = 0
                while written < read:
                    written += writer.write(block[written:read])
                copied += read
            os.fsync(writer.fileno())
            size = os.fstat(reader.fileno()).st_size
            try:
                # the copy is what gets read from now on: do not keep the pages of the original in memory as well
                os.posix_fadvise(reader.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            except (AttributeError, OSError):
                pass
        if copied != size:
            raise OSError(f"read {copied} of {size} bytes of {source}")
        os.replace(partial, target)
    except BaseException:
        try:
            os.unlink(partial)
        except OSError:
            pass
        raise
    return copied


class WindowCopier:
    """
    Keeps the window directory filled: copies chunks from the cache and removes the ones training is done with.

    Args:
        layout: Layout of the window directory.
        sources: The cache file of every volume training draws from (cache_sources).
        budget_bytes: Disk space the window may use. 0: what it uses now plus 90% of what is free.
        reuse: A chunk only leaves the window after its volumes were used this often on average.
        threads: Number of files that are copied at the same time.
        grace: Seconds a chunk stays on the disk after it left the window, for the samples of it that data loader
            workers are still loading.
        seed: Seed of the order of the chunks (default: drawn once and kept in the window directory, so that two
            machines do not roll through the cache in the same order).
    Raises:
        WindowInUse: Another copier fills this directory.
    """

    heartbeat = 10.0  # seconds between two signs of life in window.json
    log_every = 60.0

    def __init__(self, layout, sources, *, budget_bytes=0, reuse=1.0, threads=32, grace=120.0, seed=None):
        self.layout = layout
        self.sources = list(sources)
        self.index = WindowIndex(self.sources, layout.n_chunks)
        self.reuse = float(reuse)
        if self.reuse < 0:
            raise ValueError("train.local_window.reuse must be nonnegative")
        self.grace = float(grace)
        self.threads = max(1, int(threads))
        self.stopping = threading.Event()
        for name in ("chunks", "usage"):
            os.makedirs(os.path.join(layout.root, name), exist_ok=True)
        self._lock = self._acquire_lock()
        layout.check(create=True)
        self._pool = ThreadPoolExecutor(self.threads)
        self._chunks = [chunk for chunk in range(layout.n_chunks) if len(self.index.members(chunk))]
        self._active = {}  # chunk: serial number of its stay in the window, oldest first
        self._retired = {}  # chunk: time at which its directory is removed (None until the samplers are told)
        self._bytes = {}  # chunk: size of its directory
        self._unfinished = []  # chunks a previous run left incomplete
        self._sizes = {}  # chunk: {cache file: size}, of the chunks that are copied next
        self._orders = {}  # pass: order of the chunks in it
        self._rate = 0.0  # bytes per second of the last copies
        self._published = self._saved = None
        self._next_heartbeat = 0.0
        self._next_log = time.monotonic() + self.log_every
        self._counts = {"in": 0, "bytes": 0, "seconds": 0.0, "out": 0, "uses": 0.0, "failed": 0}
        self.waiting_for = None  # "room" in the window, "disk" space, "nothing" left to copy, or None
        self._state = self._restore(seed)
        self.budget = int(budget_bytes) or self.used() + int(0.9 * shutil.disk_usage(layout.root).free)
        self._publish()
        logger.info(
            f"local window: {layout.root}, {len(self.sources)} volumes in {len(self._chunks)} chunks, "
            f"{len(self._active)} chunks there, may use {self.budget / _GIB:.1f} GiB"
        )

    def _acquire_lock(self):
        """Claim the window or check whether its running copier serves this datalist."""
        path = os.path.join(self.layout.root, "copier.lock")
        lock = open(path, "a+")
        deadline = time.monotonic() + self.heartbeat
        try:
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    lock.seek(0)
                    # Older standalone copiers only publish their datalist in window.json.
                    owner = lock.read().strip() or (read_window(self.layout) or {}).get("sources")
                    if owner:
                        if owner != self.index.fingerprint:
                            raise ValueError(
                                f"another copier is filling {self.layout.root} for a different datalist; "
                                "stop that copier or select another train.local_window.dir"
                            ) from None
                        raise WindowInUse(f"another copier is filling {self.layout.root}") from None
                    if time.monotonic() >= deadline:
                        raise RuntimeError(f"{path} is held without a published datalist") from None
                    time.sleep(0.1)
            # Identify the owner before the potentially long scan that replaces the previous window manifest.
            lock.truncate(0)
            lock.write(self.index.fingerprint)
            lock.flush()
            return lock
        except BaseException:
            lock.close()
            raise

    def close(self):
        self.stopping.set()
        self._pool.shutdown(wait=True)
        if not self._lock.closed:
            self._lock.truncate(0)
            self._lock.close()

    def used(self):
        """Bytes of the chunk directories."""
        return sum(self._bytes.values())

    def chunks(self):
        """The chunks of the window, oldest first."""
        return list(self._active)

    def _files(self, chunk):
        """{name of the copy: cache file} of the volumes of a chunk."""
        sources = (self.sources[volume] for volume in self.index.members(chunk))
        return {self.layout.place(source)[1]: source for source in sources}

    def _scan(self, chunk):
        """{name: size} of the copies in the directory of a chunk. Removes what an interrupted copy left."""
        present = {}
        with os.scandir(self.layout.chunk_dir(chunk)) as entries:
            for entry in entries:
                if entry.name.endswith(".tmp"):
                    os.unlink(entry.path)
                else:
                    present[entry.name] = entry.stat().st_size
        return present

    def _restore(self, seed):
        """Takes over what a previous copier left: its place in the order of the chunks, and the chunks on disk."""
        state = _read_json(os.path.join(self.layout.root, "copier.json")) or {}
        if seed is not None or "seed" not in state:
            state["seed"] = random.randrange(2**32) if seed is None else seed
        for name in ("pass", "position", "serial"):
            state.setdefault(name, 0)
        # the serial numbers say which samples count for a chunk: they only stay for the same list of volumes
        known = state.get("active", {}) if state.get("sources") == self.index.fingerprint else {}
        state["sources"] = self.index.fingerprint
        found = []
        with os.scandir(os.path.join(self.layout.root, "chunks")) as entries:
            for entry in entries:
                if not (entry.name.isdigit() and entry.is_dir(follow_symlinks=False)):
                    continue
                chunk = int(entry.name)
                if chunk >= self.layout.n_chunks or not len(self.index.members(chunk)):
                    shutil.rmtree(entry.path, ignore_errors=True)  # no volume of this list is in it
                    continue
                present = self._scan(chunk)
                self._bytes[chunk] = sum(present.values())
                complete = all(name in present for name in self._files(chunk))
                found.append((not complete, known.get(str(chunk), float("inf")), entry.stat().st_mtime, chunk))
        for incomplete, serial, _, chunk in sorted(found):
            if incomplete:
                self._unfinished.append(chunk)
            else:
                self._active[chunk] = serial if serial != float("inf") else self._serial(state)
        return state

    @staticmethod
    def _serial(state):
        state["serial"] += 1
        return state["serial"]

    def _upcoming(self):
        """
        The chunks to copy next, in order: first what a previous run left incomplete, then the chunks of this
        pass that are not in the window, then those of the next pass.

        Yields:
            The chunk, and the place in the order of the chunks that follows it (None for a leftover).
        """
        yield from ((chunk, None) for chunk in list(self._unfinished))
        number, position = self._state["pass"], self._state["position"]
        seen = set(self._unfinished)
        for _ in range(2 * len(self._chunks)):
            if position >= len(self._chunks):
                number, position = number + 1, 0
            if number not in self._orders:
                order = random.Random(f"{self._state['seed']}/{number}").sample(self._chunks, len(self._chunks))
                self._orders = {n: o for n, o in self._orders.items() if n == number - 1}
                self._orders[number] = order
            chunk = self._orders[number][position]
            position += 1
            # a chunk that is still in the window from the previous pass stays for this one
            if chunk not in seen and chunk not in self._active:
                seen.add(chunk)
                yield chunk, (number, position)

    def _stat(self, chunks):
        """Looks up the sizes of the cache files of some chunks, all at the same time, unless they are known."""

        def size(source):
            try:
                return os.stat(source).st_size
            except OSError as error:
                return error

        sources = {chunk: list(self._files(chunk).values()) for chunk in chunks if chunk not in self._sizes}
        sizes = self._pool.map(size, [source for chunk in sources for source in sources[chunk]])
        for chunk in sources:
            found = dict(zip(sources[chunk], sizes))
            missing = {source: error for source, error in found.items() if isinstance(error, OSError)}
            for source, error in list(missing.items())[:3]:
                logger.warning(f"local window: cannot copy {source}: {error}")
            self._counts["failed"] += len(missing)
            # {cache file: size} of the files that can be copied
            self._sizes[chunk] = {source: size for source, size in found.items() if source not in missing}

    def _uses(self):
        """{chunk: average number of times its volumes were used during this stay in the window}."""
        drawn = dict.fromkeys(self._active, 0)
        stays = {f"{chunk}:{serial}": chunk for chunk, serial in self._active.items()}
        directory = os.path.join(self.layout.root, "usage")
        for name in os.listdir(directory):
            path = os.path.join(directory, name)
            usage = _read_json(path)
            counted = False
            # Older reports only recorded crop sets, which cannot tell us how many volumes were drawn.
            if usage and usage.get("sources") == self.index.fingerprint and "crop_sets" in usage:
                for stay, samples in usage.get("uses", {}).items():
                    if stay in stays:
                        drawn[stays[stay]] += samples
                        counted = True
            try:
                if not counted and not name.endswith(".tmp") and time.time() - os.path.getmtime(path) > 3600:
                    os.unlink(path)  # of a process that is gone
            except OSError:
                pass
        return {chunk: samples / len(self.index.members(chunk)) for chunk, samples in drawn.items()}

    def step(self, allow_retirement=True):
        """
        One round: removes what is due, makes room, and copies the next chunks that fit (as many as it takes to
        keep every thread busy: one large chunk, or many small ones).

        Returns:
            Whether something was copied or removed. If not, there is nothing to do for the moment.
        """
        now = time.monotonic()
        progressed = False
        for chunk in [chunk for chunk, due in self._retired.items() if due is not None and now >= due]:
            shutil.rmtree(self.layout.chunk_dir(chunk), ignore_errors=True)
            del self._retired[chunk], self._bytes[chunk]
            progressed = True
        self.waiting_for = "nothing"
        candidates, files = [], 0
        for chunk, place in self._upcoming():
            candidates.append((chunk, place))
            files += len(self.index.members(chunk))
            if files >= 4 * self.threads:
                break
        self._stat([chunk for chunk, _ in candidates if chunk not in self._retired])
        active = sum(self._bytes[chunk] for chunk in self._active)
        used, free = self.used(), shutil.disk_usage(self.layout.root).free
        capacity = min(self.budget, max(0, used + free - int(_GIB / 16)))
        group, need, present, uses = [], 0, 0, None
        for chunk, place in candidates:
            if chunk in self._retired:
                # its turn again before it was removed (a window nearly as large as the cache): it just stays
                del self._retired[chunk]
                self._active[chunk] = self._serial(self._state)
                self._state["pass"], self._state["position"] = place
                active += self._bytes[chunk]
                progressed = True
                continue
            more = max(0, sum(self._sizes[chunk].values()) - self._bytes.get(chunk, 0))
            if 2 * more > self.budget:
                raise ValueError(
                    f"chunk {chunk} needs {more / _GIB:.1f} GiB and the window may use {self.budget / _GIB:.1f} GiB, "
                    "which is less than two chunks: raise train.local_window.budget_gb or train.local_window.chunks"
                )
            need, present = need + more, present + self._bytes.get(chunk, 0)
            # A chunk that left the window is removed `grace` seconds later. So look that far ahead: make room
            # for what will be copied in the meantime as well, and for one chunk more, so that the copier does
            # not wait for a removal. At most half of the window is given up for that.
            wanted = max(need, min(need + more + self._rate * self.grace, capacity / 2))
            room = capacity - active - present
            if allow_retirement and room < wanted and need <= capacity:
                uses = self._uses() if uses is None else uses
                active -= self._retire(room, wanted, need, uses)
            if used + need > capacity:
                self.waiting_for = "disk" if capacity < self.budget else "room"
                break
            self.waiting_for = None
            group.append((chunk, place))
        if group:
            self._publish()  # the samplers have to know which chunks left before the copies take their time
            progressed = self._copy(group) or progressed
        self._publish()
        self._log()
        return progressed

    def _retire(self, room, wanted, need, uses):
        """
        Takes the oldest chunks whose volumes were used often enough out of the window, until `wanted` bytes of
        the budget are not taken by chunks of the window. The last chunk only goes if `need` asks for it.

        Returns:
            The bytes of the chunks that left.
        """
        freed = 0
        for chunk in list(self._active):
            if room + freed >= wanted or (len(self._active) == 1 and room + freed >= need):
                break
            if uses[chunk] >= self.reuse:
                del self._active[chunk]
                self._retired[chunk] = None  # the time of its removal is set when the samplers are told
                freed += self._bytes[chunk]
                self._counts["out"] += 1
                self._counts["uses"] += uses[chunk]
        return freed

    def _copy(self, group):
        """Copies the files of some chunks that are not in their directories, and adds the chunks to the window."""
        jobs = []
        for chunk, _ in group:
            directory = self.layout.chunk_dir(chunk)
            os.makedirs(directory, exist_ok=True)
            present = self._scan(chunk)
            jobs += [
                (source, os.path.join(directory, name))
                for name, source in self._files(chunk).items()
                if name not in present and source in self._sizes[chunk]
            ]
        started = time.monotonic()
        copied = 0
        for size, failed in self._pool.map(lambda job: self._copy_or_give_up(*job), jobs):
            copied += size
            self._counts["failed"] += failed
        if self.stopping.is_set():
            return False
        added = 0
        for chunk, place in group:
            present = self._scan(chunk)
            self._bytes[chunk] = sum(present.values())
            if present.keys() & self._files(chunk).keys():
                self._active[chunk] = self._serial(self._state)
                added += 1
            del self._sizes[chunk]
            if place is None:
                self._unfinished.remove(chunk)
            else:
                self._state["pass"], self._state["position"] = place
        seconds = max(time.monotonic() - started, 1e-6)
        if copied:
            self._rate = copied / seconds if not self._rate else 0.5 * self._rate + 0.5 * copied / seconds
        if not self._active and not self._retired:
            raise RuntimeError("no source cache files could be copied; populate the source cache before training")
        self._counts["in"] += added
        self._counts["bytes"] += copied
        self._counts["seconds"] += seconds
        return added > 0

    def _copy_or_give_up(self, source, target):
        """Copies a file with up to two retries. Returns the byte count and the number of failures."""
        for pause in (1.0, 5.0, None):
            if self.stopping.is_set():
                return 0, 0
            try:
                return _copy_file(source, target, self.stopping), 0
            except OSError as error:
                if self.stopping.is_set():
                    return 0, 0
                if pause is None:
                    # training reads this volume from the cache, and fails there if the file is really gone
                    logger.warning(f"local window: could not copy {source}: {error}")
                    return 0, 1
                self.stopping.wait(pause)

    def _publish(self):
        """Tells the samplers which chunks are in the window, and keeps the place in the order of the chunks."""
        chunks = {str(chunk): serial for chunk, serial in self._active.items()}
        window = {"version": 1, "sources": self.index.fingerprint, "chunks": chunks}
        path = os.path.join(self.layout.root, "window.json")
        if window != self._published:
            _write_json(path, window)
            self._published = window
            self._next_heartbeat = time.monotonic() + self.heartbeat
        elif time.monotonic() >= self._next_heartbeat:
            try:
                os.utime(path)
            except FileNotFoundError:
                _write_json(path, window)
            self._next_heartbeat = time.monotonic() + self.heartbeat
        for chunk, due in self._retired.items():
            if due is None:
                self._retired[chunk] = time.monotonic() + self.grace
        state = dict(self._state, active=chunks)
        if state != self._saved:
            _write_json(os.path.join(self.layout.root, "copier.json"), state)
            self._saved = dict(state)

    def _log(self):
        if time.monotonic() < self._next_log:
            return
        counts = self._counts
        message = (
            f"local window: {len(self._active)} chunks, {self.used() / _GIB:.1f} of {self.budget / _GIB:.1f} GiB, "
            f"pass {self._state['pass'] + 1} at chunk {self._state['position']} of {len(self._chunks)}"
        )
        if counts["in"]:
            message += (
                f"; {counts['in']} chunks in ({counts['bytes'] / _GIB:.1f} GiB at "
                f"{counts['bytes'] / _GIB / max(counts['seconds'], 1e-6):.2f} GiB/s)"
            )
        if counts["out"]:
            message += f"; {counts['out']} out after {counts['uses'] / counts['out']:.1f} draws per volume"
        if counts["failed"]:
            message += f"; {counts['failed']} files could not be copied"
        if self.waiting_for == "room" and not counts["in"]:
            message += f"; full, waiting for training to use the volumes {self.reuse:g} time(s)"
        if self.waiting_for == "disk" and not counts["in"]:
            message += "; waiting for space on the local disk"
        logger.info(message)
        self._counts = dict.fromkeys(counts, 0)
        self._next_log = time.monotonic() + self.log_every

    def run(self, exit_when_full=False, pause=1.0, should_stop=None):
        """
        Copies and removes chunks until it is told to stop.

        Args:
            exit_when_full: Return when nothing more fits, or when the whole cache is in the window.
            pause: Seconds to wait when there is nothing to do.
            should_stop: Optional parent check, polled during copying and retry waits.
        """
        finished = threading.Event()

        def watch_parent():
            while not finished.is_set():
                if should_stop():
                    self.stopping.set()
                    return
                finished.wait(0.25)

        watcher = None
        if should_stop is not None:
            watcher = threading.Thread(target=watch_parent, daemon=True)
            watcher.start()
        try:
            while not self.stopping.is_set():
                if self.step(allow_retirement=not exit_when_full):
                    continue
                if exit_when_full and not self._retired:
                    break
                self.stopping.wait(pause)
        finally:
            finished.set()
            if watcher is not None:
                watcher.join()
        self._next_log = 0.0
        self._log()


def start_copier(cfg):
    """
    Starts the copier of the local window of a training config, as a process of its own that ends with this one.

    Returns:
        The process. If a copier is filling the window already (started by hand, or by another training process),
        the new one ends at once and that one goes on.
    """
    root = os.path.abspath(cfg.train.local_window.dir)
    os.makedirs(root, exist_ok=True)
    repository = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(filter(None, [repository, environment.get("PYTHONPATH")]))
    command = [sys.executable, os.path.abspath(__file__), "--config-file", "-", "--parent", str(os.getpid())]
    # Concurrent launches for different datalists must each read their own configuration.
    with tempfile.TemporaryFile(mode="w+") as config_file:
        OmegaConf.save(config=cfg, f=config_file)
        config_file.seek(0)
        process = subprocess.Popen(command, stdin=config_file, env=environment)
    atexit.register(process.terminate)
    return process


def get_args_parser():
    parser = argparse.ArgumentParser("3DINO local cache window", description=__doc__.split("\n\n")[0])
    parser.add_argument("--config-file", required=True, metavar="FILE", help="path to the training config file")
    parser.add_argument("--cache-dir", default=None, type=str, help="cache directory of training")
    parser.add_argument(
        "--exit-when-full",
        action="store_true",
        help="end when nothing more fits in the window (default: keep going, as next to a training job)",
    )
    parser.add_argument("--parent", default=None, type=int, help=argparse.SUPPRESS)  # end when this process is gone
    parser.add_argument(
        "opts",
        help='config overrides as "path.key=value" pairs, as for train3d.py',
        default=None,
        nargs=argparse.REMAINDER,
    )
    return parser


def main(args):
    # the modules below import this one
    from dinov2.configs import dinov2_default_config_3d
    from dinov2.data.pretrain import local_window_layout, make_pretrain_dataset

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout)
    cfg = OmegaConf.merge(
        OmegaConf.create(dinov2_default_config_3d),
        OmegaConf.load(sys.stdin if args.config_file == "-" else args.config_file),
        OmegaConf.from_cli(args.opts or []),
    )
    if args.cache_dir is not None:
        cfg.train.cache_dir = args.cache_dir
    elif "cache_dir" not in cfg.train:
        cfg.train.cache_dir = None
    layout = local_window_layout(cfg)
    if layout is None:
        print("no window directory: set train.local_window.dir", file=sys.stderr)
        return 2
    window = cfg.train.local_window
    dataset = make_pretrain_dataset(cfg, augment=False)
    try:
        copier = WindowCopier(
            layout,
            cache_sources(dataset),
            budget_bytes=int(float(window.get("budget_gb", 0)) * _GIB),
            reuse=window.get("reuse", 1),
            threads=window.get("threads", 32),
        )
    except WindowInUse as error:
        logger.info(f"local window: {error}, nothing to do here")
        return 0
    except ValueError as error:
        logger.error("local window: %s", error)
        return 2
    # stop between two files, and leave nothing half-written behind
    handlers = {number: signal.signal(number, lambda *_: copier.stopping.set()) for number in _STOP_SIGNALS}
    try:
        copier.run(
            exit_when_full=args.exit_when_full,
            should_stop=(lambda: os.getppid() != args.parent) if args.parent is not None else None,
        )
    finally:
        copier.close()
        for number, handler in handlers.items():
            signal.signal(number, handler)
    return 0


if __name__ == "__main__":
    # training imports this file as dinov2.data.local_window: run that module, not a second copy of it
    from dinov2.data.local_window import get_args_parser, main  # noqa: F811

    sys.exit(main(get_args_parser().parse_args()))
