# This code is licensed under the CC BY-NC-ND 4.0 license
# found in the LICENSE file in the root directory of this source tree.

"""
Build the pretraining cache ahead of training, one volume per task, on all CPU cores.

The first time training touches a volume it is loaded, intensity-scaled, foreground-cropped and written to the
cache directory. Inside the training job that work runs in the data loader workers while the GPUs wait. This
script does the same work up front with the same transforms and the same cache keys, so that training starts
with every volume already cached. No GPU is needed.

Example:
    PYTHONPATH=. python dinov2/data/precache3d.py \
        --config-file dinov2/configs/ssl3d_default_config.yaml \
        --cache-dir path/to/cache_dir \
        --num-workers 32

It can be stopped and re-run: volumes that are already cached are skipped. Datalist entries that repeat an
earlier entry share its cache file. To split the work over several machines or jobs that share the cache
directory, give each one a different --shard-index out of --num-shards: the shards divide the cache files, so no
file belongs to two of them.

The largest volumes are processed first, and every worker gets the next one as soon as it is free. A cache file
is written in a staging directory inside the cache directory (.precache-*) and gets its name, as a hard link,
when it is complete, so that training never sees a partial file. This script never replaces or removes what has
the name of a cache file. Several runs can therefore fill one cache directory at the same time, also while
training uses it: the file that is there first stays. (On a file system without hard links the file is renamed
instead, if nothing has its name. Only there can two runs that complete the same file at the same instant
replace one complete file by another.) If what has the name is not a complete cache file, an empty or truncated
file for example, the volume is reported as failed and the file is left alone: delete it and run again.

A volume that cannot be processed is reported (and listed in --failures-file) and does not stop the others, also
when it kills its worker process, by using too much memory for example: the volumes that were in progress at
that moment are tried again one at a time, which tells which of them it was. The exit status is 1 if a volume
failed.

Of a 4D volume one frame is cached, chosen at random. With --seed the choice is reproducible and does not depend
on the number of workers or shards.

Ctrl-C stops the run at once. If the run is killed instead, its workers end with it, but its staging directory
stays behind: it holds no cache files and can be deleted.
"""

import argparse
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from copy import deepcopy
import json
import multiprocessing
import os
from pathlib import Path
import random
import signal
import sys
import tempfile
import threading
import time
import zipfile

from monai.data import CacheNTransDataset
from monai.data.utils import SUPPORTED_PICKLE_MOD
from monai.utils import look_up_option
import numpy as np
from omegaconf import OmegaConf
import torch

from dinov2.configs import dinov2_default_config_3d
from dinov2.data.pretrain import make_pretrain_dataset


def get_args_parser():
    parser = argparse.ArgumentParser("3DINO cache pre-building", description=__doc__.split("\n\n")[0])
    parser.add_argument("--config-file", required=True, metavar="FILE", help="path to the training config file")
    parser.add_argument("--cache-dir", required=True, type=str, help="cache directory that training will use")
    parser.add_argument(
        "--num-workers",
        default=os.cpu_count(),
        type=int,
        help="number of worker processes (default: all cores); 0 processes the volumes in this process",
    )
    parser.add_argument("--shard-index", default=0, type=int, help="which shard of the cache files to process")
    parser.add_argument("--num-shards", default=1, type=int, help="number of shards the cache files are split into")
    parser.add_argument("--log-every", default=30.0, type=float, help="seconds between progress lines")
    parser.add_argument("--failures-file", default=None, type=str, help="write the volumes that failed here (JSON)")
    parser.add_argument(
        "--seed",
        default=None,
        type=int,
        help="seed for the frame that is cached of a 4D volume (default: drawn for this run and printed)",
    )
    parser.add_argument(
        "--start-method",
        default=None,
        choices=multiprocessing.get_all_start_methods(),
        help="how the worker processes are started (default: what multiprocessing uses on this platform)",
    )
    parser.add_argument(
        "opts",
        help='config overrides as "path.key=value" pairs, as for train3d.py',
        default=None,
        nargs=argparse.REMAINDER,
    )
    return parser


def cache_file_name(dataset, index):
    """File name MONAI uses in the cache directory for the item at this index."""
    return f"{dataset.hash_func(dataset.data[index]).decode('utf-8')}{dataset.transform_hash}.pt"


_ZIP_SIGNATURE = b"PK\x03\x04"  # the first bytes of the zip archive torch.save writes


def is_cached(target):
    """
    Whether a cache file is there: a regular file that is not empty and, if it starts as the zip archive
    torch.save writes, also ends as one (a copy that was cut short does not).

    Raises:
        ValueError: Something else has the name of the cache file. Nothing here replaces or removes what has
            the name of a cache file, so it stays until somebody deletes it.
    """
    if not os.path.lexists(target):
        return False
    try:
        if os.path.isfile(target):
            with open(target, "rb") as f:
                start = f.read(len(_ZIP_SIGNATURE))
                if len(start) == len(_ZIP_SIGNATURE) and (start != _ZIP_SIGNATURE or zipfile.is_zipfile(f)):
                    return True
    except OSError:
        pass
    raise ValueError(f"{target} is not a complete, readable cache file: delete it and run again")


def write_cache_file(dataset, index, staging, overwrite=False):
    """
    Computes the cached preprocessing of one volume and publishes its cache file.

    The file is what MONAI would write the first time training reads the volume. It is written in the staging
    directory and normally gets its name as a hard link once it is complete. The name never shows a partial file, and
    a concurrent publisher keeps its file unless the caller explicitly requests a rebuild.

    Args:
        dataset: Dataset whose cached transforms are the preprocessing.
        index: Index of the volume in the dataset.
        staging: A directory of this run on the file system of the cache directory.
        overwrite: Replace even an existing cache file after the new one is complete.
    Returns:
        True if the cache file was written, False if it was there before this one was complete.
    """
    target = dataset.cache_dir / cache_file_name(dataset, index)
    if not overwrite and is_cached(target):
        return False
    result = dataset._pre_transform(deepcopy(dataset.data[index]))
    staged = Path(staging) / target.name
    try:
        torch.save(
            obj=result,
            f=staged,
            pickle_module=look_up_option(dataset.pickle_module, SUPPORTED_PICKLE_MOD),
            pickle_protocol=dataset.pickle_protocol,
        )
        if overwrite:
            os.replace(staged, target)
            return True
        try:
            os.link(staged, target)
        except FileExistsError:
            if not is_cached(target):  # gone again: neither that file nor this one is published
                raise
            return False
        except OSError:  # no hard links here. A rename replaces what has the name, so only if nothing has it
            if is_cached(target):
                return False
            os.replace(staged, target)
        return True
    finally:
        staged.unlink(missing_ok=True)


def _cache_volume(dataset, staging, base_seed, overwrite, index, name):
    """
    Writes the cache file of one volume.

    Args:
        dataset: Dataset of the process that does the work.
        staging: Staging directory of the run.
        base_seed: Seed of the run.
        overwrite: Whether the caller requested replacement of existing cache files.
        index: Index of the volume in the dataset.
        name: The cache file name the run expects for this index.
    Returns:
        Whether the file was written (False if it was there already), and an error description or None.
    """
    try:
        if index >= len(dataset) or cache_file_name(dataset, index) != name:
            raise RuntimeError("the datalist changed while the cache was being built: run again")
        # the frame cached of a 4D volume is drawn from python's generator. Seeded for each volume, the choice
        # does not depend on which worker gets the volume, or on what that worker processed before
        random.seed(base_seed + index)
        return write_cache_file(dataset, index, staging, overwrite), None
    except Exception as e:  # one unreadable volume must not stop the others
        while e.__cause__ is not None:  # MONAI wraps the original error; report the original
            e = e.__cause__
        return False, f"{type(e).__name__}: {e}"


_worker = None  # in a worker process: its dataset, the staging directory and the seed of the run


def _end_with_parent():
    """
    Ends a worker process when its parent is gone. Otherwise the workers of a run that was killed would finish
    their volume and then wait for the next one forever.
    """
    multiprocessing.parent_process().join()
    os._exit(1)


def _init_worker(config, staging, base_seed, overwrite):
    """
    Runs once in every worker process. The dataset is built here from the plain config instead of coming from
    the parent: its transforms hold lambdas, which cannot be pickled for a worker that is spawned, not forked.
    """
    global _worker
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl-C is for the parent, which then stops its workers
    threading.Thread(target=_end_with_parent, daemon=True).start()
    # one volume per core. It also keeps a forked worker away from the threads PyTorch may have started in the
    # parent, which do not exist in the worker: it would wait for them forever
    torch.set_num_threads(1)
    _worker = make_pretrain_dataset(OmegaConf.create(config), augment=False), staging, base_seed, overwrite


def _cache_volume_in_worker(index, name):
    """The task of a worker process: _cache_volume with what _init_worker prepared."""
    return _cache_volume(*_worker, index, name)


@contextmanager
def _worker_pool(num_workers, start_method, initargs):
    """
    A pool of worker processes that were seen to start, each with its own dataset (see _init_worker).

    Raises:
        RuntimeError: The worker processes do not start.
    """
    pool = ProcessPoolExecutor(
        max_workers=num_workers,
        mp_context=multiprocessing.get_context(start_method),
        initializer=_init_worker,
        initargs=initargs,
    )
    try:
        try:
            pool.submit(os.getpid).result()  # workers that cannot start would fail every volume, one by one
        except BrokenProcessPool as e:
            raise RuntimeError("the worker processes do not start: their error is printed above") from e
        yield pool
    except BaseException:
        # Ctrl-C or an error. The executor would wait for the volumes in progress and has no way to stop its
        # workers (before Python 3.14), so they are killed here: a cache file only has its name once complete
        for process in list((getattr(pool, "_processes", None) or {}).values()):
            process.kill()
        raise
    finally:
        pool.shutdown()


def _dispatch(pool, num_workers, queue, record):
    """
    Hands the volumes of the queue to the pool and records each result as it arrives. The next volume is handed
    over when one is finished, so that at most num_workers are outstanding.

    When a worker process dies the executor gives up the pool and fails everything that is outstanding: those
    volumes are returned (none if no worker died), and the rest of the queue is left for another pool.
    """
    outstanding, unfinished = {}, []
    while outstanding or (queue and not unfinished):
        while queue and not unfinished and len(outstanding) < num_workers:
            volume = queue.popleft()
            try:
                outstanding[pool.submit(_cache_volume_in_worker, *volume)] = volume
            except BrokenProcessPool:
                unfinished.append(volume)
        for future in wait(outstanding, return_when=FIRST_COMPLETED).done:
            volume = outstanding.pop(future)
            try:
                written, error = future.result()
            except BrokenProcessPool:
                unfinished.append(volume)
            else:
                record(volume[0], written, error)
    return unfinished


def _run_in_workers(todo, num_workers, start_method, initargs, record):
    """
    Processes the volumes in worker processes and records what became of each of them.

    A worker process can die: killed for using too much memory, or crashed in a library. Nothing tells which of
    the volumes in progress it was working on, so each of them is tried again on its own: the one whose worker
    dies again is recorded as failed, the others complete, and the remaining volumes go on in a new pool. (A
    volume whose file was published just before the pool was lost is found there, and recorded as such.)
    """
    queue = deque(todo)
    while queue:
        with _worker_pool(min(num_workers, len(queue)), start_method, initargs) as pool:
            unfinished = _dispatch(pool, num_workers, queue, record)
        if unfinished:
            print(f"a worker process died: trying {len(unfinished):,d} volumes again, one at a time", flush=True)
        for volume in unfinished:
            with _worker_pool(1, start_method, initargs) as pool:
                if _dispatch(pool, 1, deque([volume]), record):
                    record(
                        volume[0],
                        False,
                        "the worker process died while processing this volume "
                        "(for example killed for using too much memory)",
                    )


def _run_in_this_process(dataset, staging, base_seed, overwrite, todo, record):
    """Processes the volumes in the calling process and records what became of each of them."""
    random_state = random.getstate()  # every volume seeds the generator; the caller gets its state back
    try:
        for index, name in todo:
            record(index, *_cache_volume(dataset, staging, base_seed, overwrite, index, name))
    finally:
        random.setstate(random_state)


def _voxels(item):
    """Number of voxels of a datalist entry according to its shape: the amount of work it stands for."""
    try:
        return float(np.prod(item["shape"], dtype=np.float64))
    except Exception:
        return 0.0


def build_cache(
    cfg, num_workers, shard_index=0, num_shards=1, log_every=30.0, seed=None, start_method=None, overwrite=False
):
    """
    Writes the cache file of every volume in the given shard that does not have one yet.

    Args:
        cfg: Training config with cfg.train.cache_dir set.
        num_workers: Number of worker processes (0 runs in this process).
        shard_index: Which shard to process.
        num_shards: Number of shards the cache files are split into.
        log_every: Seconds between progress lines.
        seed: Seed for the frame that is cached of a 4D volume: python's generator is seeded with it plus the
            index of the volume in the dataset. Drawn for this run if None.
        start_method: How multiprocessing starts the worker processes: "fork", "spawn" or "forkserver". Its
            default on this platform if None.
        overwrite: Rebuild and atomically replace existing files when explicitly requested.
    Returns:
        Number of cache files written, number that were already there or were published by another process in
        the meantime, and a list of {"index", "image", "error"} for failures.
    Raises:
        RuntimeError: The worker processes do not start.
    """
    if not cfg.train.cache_dir:
        raise ValueError("a cache directory is required")
    if not 0 <= shard_index < num_shards:
        raise ValueError(f"shard index {shard_index} is not in [0, {num_shards})")
    if seed is None:
        seed = random.SystemRandom().randrange(2**32)

    dataset = make_pretrain_dataset(cfg, augment=False)
    if not isinstance(dataset, CacheNTransDataset):
        # a manifest written by tools/precache_3d.py: its volumes are read from .npy files, not from this cache
        raise ValueError(f"{cfg.train.dataset_path} lists volumes that are already preprocessed: nothing to build")
    # an entry that repeats an earlier entry of the datalist has the same cache file. The shards divide the
    # files, not the entries, so that no file belongs to two shards
    first_index = {}
    for index in range(len(dataset)):
        first_index.setdefault(cache_file_name(dataset, index), index)
    shard = list(first_index.items())[shard_index::num_shards]

    failures = []

    def fail(index, error):
        image = dataset.data[index].get("image")
        failures.append({"index": index, "image": image, "error": error})
        print(f"FAILED {image}: {error}", flush=True)

    n_cached, todo = 0, []
    for name, index in shard:
        try:
            if not overwrite and is_cached(dataset.cache_dir / name):
                n_cached += 1
            else:
                todo.append((index, name))
        except ValueError as e:
            fail(index, f"{type(e).__name__}: {e}")
    # largest first: the big volumes are spread over the workers instead of one of them finishing alone
    work = {index: _voxels(dataset.data[index]) for index, _ in todo}
    todo.sort(key=lambda volume: -work[volume[0]])
    print(
        f"{len(dataset):,d} volumes with {len(first_index):,d} cache files, {len(shard):,d} of them in shard "
        f"{shard_index}/{num_shards}: {n_cached:,d} already cached, {len(todo):,d} to do "
        f"with {num_workers} workers (seed {seed})",
        flush=True,
    )

    n_written = n_done = 0
    total_work, done_work = sum(work.values()), 0.0
    start = last_log = time.time()

    def record(index, written, error):
        """Takes what became of one volume of todo and prints a progress line when it is time for one."""
        nonlocal n_written, n_cached, n_done, done_work, last_log
        n_done += 1
        done_work += work[index]
        if error is not None:
            fail(index, error)
        elif written:
            n_written += 1
        else:  # published by another process since the look above
            n_cached += 1
        now = time.time()
        if now - last_log >= log_every or n_done == len(todo):
            elapsed = max(now - start, 1e-9)
            if done_work > 0:  # the remaining time follows the voxels, not the number of volumes
                eta_min = (total_work - done_work) / (done_work / elapsed) / 60
            else:
                eta_min = (len(todo) - n_done) / (n_done / elapsed) / 60
            print(
                f"{n_done:,d}/{len(todo):,d} done, {len(failures):,d} failed, "
                f"{n_done / elapsed * 60:.1f} volumes/min, about {eta_min:.0f} min left",
                flush=True,
            )
            last_log = now

    if todo:
        # inside the cache directory, so on its file system: a hard link gives a finished file its name
        with tempfile.TemporaryDirectory(dir=dataset.cache_dir, prefix=".precache-") as staging:
            if num_workers > 0:
                initargs = (OmegaConf.to_container(cfg), staging, seed, overwrite)
                _run_in_workers(todo, num_workers, start_method, initargs, record)
            else:
                _run_in_this_process(dataset, staging, seed, overwrite, todo, record)
    failures.sort(key=lambda failure: failure["index"])
    return n_written, n_cached, failures


def main(args):
    # before anything is computed: PyTorch must not start OpenMP threads in this process, because worker
    # processes that are forked from a process with such threads can deadlock
    torch.set_num_threads(1)
    cfg = OmegaConf.merge(
        OmegaConf.create(dinov2_default_config_3d),
        OmegaConf.load(args.config_file),
        OmegaConf.from_cli(args.opts or []),
    )
    cfg.train.cache_dir = args.cache_dir

    n_written, n_cached, failures = build_cache(
        cfg,
        num_workers=args.num_workers,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
        log_every=args.log_every,
        seed=args.seed,
        start_method=args.start_method,
    )
    print(f"wrote {n_written:,d} cache files, {n_cached:,d} were already there, {len(failures):,d} failed")
    if args.failures_file is not None:
        with open(args.failures_file, "w") as f:
            json.dump(failures, f, indent=1)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(get_args_parser().parse_args()))
