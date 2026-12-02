# This code is licensed under the CC BY-NC-ND 4.0 license
# found in the LICENSE file in the root directory of this source tree.

"""
Measure how many bytes per second a storage system delivers, and how that scales with parallel readers.

Pretraining reads one cached volume per sample, a file of tens to hundreds of MB. When the cache is on slow
storage, the network mount of a bucket for example, the data loader workers wait for the storage and the GPUs
wait for the workers. This script reads files the way the workers do, each from its first byte to its last, with
1, 4, 16 and 64 files being read at the same time, and reports the rate of each of these measurements. That takes
a minute or two, no GPU and nothing but the standard library.

Example:
    python tools/benchmark_read_throughput.py path/to/cache_dir
    python tools/benchmark_read_throughput.py path/to/precached_datalist.json --streams 8 32 --seconds 30

PATH is a directory, of which the files in it and below it are read, or the JSON datalist of training, of which
the cached_image of every entry is read, or its image if it has none. No more than --max-files are looked up.
From the files of a datalist, the size of all its entries and the time of one pass over them are estimated.

The files are read in a random order and none of them twice, because the kernel keeps what was read in memory: a
second read would measure the memory, not the storage. For the same reason files that an earlier run of this
script, or training, has read can look faster than the storage is. With --cold the kernel is asked to drop each
file from memory before it is read; another --seed starts with other files.

A measurement ends after --seconds: the bytes of the files that are being read at that moment count, the files
do not. When no file is left before that, the measurement ends early and says so, and the remaining ones are
skipped. A file that cannot be read is counted as a failure and does not stop the measurement.
"""

import argparse
from collections import deque
from contextlib import suppress
import json
import math
import os
import random
import statistics
import sys
import threading
import time


def get_args_parser():
    parser = argparse.ArgumentParser("3DINO read throughput benchmark", description=__doc__.split("\n\n")[0])
    parser.add_argument("path", metavar="PATH", help="a directory with the files to read, or a JSON datalist")
    parser.add_argument("--streams", default=[1, 4, 16, 64], type=int, nargs="+", help="numbers of parallel readers")
    parser.add_argument("--seconds", default=20.0, type=float, help="duration of each measurement")
    parser.add_argument("--block-mb", default=8, type=int, help="size of each read call in MiB")
    parser.add_argument("--max-files", default=20000, type=int, help="use at most this many files or datalist entries")
    parser.add_argument("--seed", default=0, type=int, help="seed for the choice and the order of the files")
    parser.add_argument("--cold", action="store_true", help="drop each file from the page cache before it is read")
    return parser


def _files_below(root, max_files, recurse=True):
    """
    Regular files in a directory and, if recurse is set, in the directories below it, except those whose name
    starts with a dot. Symbolic links to directories are not followed. The walk stops once max_files are found:
    listing millions of files on a network mount takes far longer than the measurement.
    """
    files, pending = [], [root]
    while pending and len(files) < max_files:
        try:
            # the directory found last is listed first: with nested shard directories that soon reaches files
            with os.scandir(pending.pop()) as entries:
                for entry in entries:
                    if entry.name.startswith("."):
                        continue
                    if recurse and entry.is_dir(follow_symlinks=False):
                        pending.append(entry.path)
                    elif entry.is_file():
                        files.append(entry.path)
                        if len(files) >= max_files:
                            break
        except OSError:  # a directory that cannot be listed, lost+found for example, has nothing to read
            pass
    return files


def candidate_files(path, max_files, seed):
    """
    Chooses the files to read and puts them in a random order that depends on the seed only: of a directory the
    first max_files that are found, of a JSON datalist (a list of entries, or a dict of such lists, which are all
    used) the files of at most max_files entries, which are chosen at random.

    Returns:
        The files, the number of entries of the datalist (None for a directory), and the mean number of files of
        an entry: 1, unless entries are directories with the slices of a DICOM series.
    """
    rng = random.Random(seed)
    if os.path.isdir(path):
        files, total_entries, files_per_entry = _files_below(path, max_files), None, 1.0
    else:
        with open(path) as f:
            datalist = json.load(f)
        lists = datalist.values() if isinstance(datalist, dict) else [datalist]
        entries = [entry for part in lists if isinstance(part, list) for entry in part if isinstance(entry, dict)]
        files, n_used = [], 0
        for n_used, entry in enumerate(rng.sample(entries, min(max_files, len(entries))), 1):
            cached = "cached_image" in entry
            image = entry["cached_image" if cached else "image"]
            # a cached image is a file: not asking whether it is a directory saves a request to the storage
            if not cached and os.path.isdir(image):
                files.extend(_files_below(image, max_files, recurse=False))
            else:
                files.append(image)
            if len(files) >= max_files:
                break
        total_entries, files_per_entry = len(entries), len(files) / max(n_used, 1)
    # no file twice, for the entries of a datalist can repeat, and no trace of the order of a directory listing
    files = sorted(set(files))
    rng.shuffle(files)
    return files, total_entries, files_per_entry


def _read_files(files_queue, deadline, block_bytes, cold, records, ran_out):
    """
    One stream: takes files from the queue and reads each to its end, until the deadline has passed or the queue
    is empty, which sets ran_out. Every file gets a record: its path, the bytes read, whether its end was reached,
    the milliseconds until its first block was read and the error, if there was one.
    """
    block = bytearray(block_bytes)
    while time.perf_counter() < deadline:
        try:
            path = files_queue.popleft()
        except IndexError:
            ran_out.set()
            return
        record = {"path": path, "bytes": 0, "complete": False}
        records.append(record)
        start = time.perf_counter()
        try:
            with open(path, "rb", buffering=0) as f:
                if cold:  # a request that the kernel may ignore and that not every platform has
                    with suppress(OSError, AttributeError):
                        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                while not record["complete"]:
                    n = f.readinto(block)
                    now = time.perf_counter()
                    record.setdefault("first_block_ms", 1000 * (now - start))
                    record["bytes"] += n
                    record["complete"] = n == 0
                    if now >= deadline:
                        break
        except OSError as e:  # one unreadable file must not stop the measurement
            record["error"] = f"{path}: {e.strerror or e}"


def measure(files_queue, streams, seconds, block_bytes, cold=False):
    """
    Reads files with a number of streams at the same time, each in its own thread (reading releases the GIL), for
    a number of seconds or until the queue is empty. The files that are read leave the queue, a deque: measurements
    that share it never read the same file. With cold, a file is dropped from the page cache before it is read.

    Returns:
        A dict with the numbers of the measurement. The times to the first block count from before the open and
        are nan if no file got that far. Completed files were read to their end. failures has a message for every
        file that could not be read, paths the files that were taken from the queue.
    """
    records, ran_out = [], threading.Event()
    start = time.perf_counter()
    args = (files_queue, start + seconds, block_bytes, cold, records, ran_out)
    # daemon threads: Ctrl-C ends the script at once, not when the files in progress are read
    threads = [threading.Thread(target=_read_files, args=args, daemon=True) for _ in range(streams)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    elapsed = max(time.perf_counter() - start, 1e-9)

    n_bytes = sum(record["bytes"] for record in records)
    completed = [record["bytes"] for record in records if record["complete"]]
    first_block_ms = sorted(record["first_block_ms"] for record in records if "first_block_ms" in record) or [math.nan]
    return {
        "streams": streams,
        "elapsed_s": elapsed,
        "ran_out_of_files": ran_out.is_set(),
        "bytes": n_bytes,
        "gib_per_s": n_bytes / elapsed / 2**30,
        "mib_per_s_per_stream": n_bytes / elapsed / 2**20 / streams,
        "completed_files": len(completed),
        "completed_bytes": sum(completed),
        "files_per_s": len(completed) / elapsed,
        "first_block_ms_median": statistics.median(first_block_ms),
        "first_block_ms_p95": first_block_ms[math.ceil(0.95 * len(first_block_ms)) - 1],  # nearest rank
        "failures": [record["error"] for record in records if "error" in record],
        "paths": [record["path"] for record in records],
    }


TABLE_HEADER = " streams   GiB/s   MiB/s per stream   files/s   first block ms (median / 95%)   failures"


def table_row(result):
    """The line of the table for one measurement. The columns are as wide as their names in TABLE_HEADER."""
    first_block = f"{result['first_block_ms_median']:.1f} / {result['first_block_ms_p95']:.1f}"
    return (
        f"{result['streams']:8d}{result['gib_per_s']:8.2f}{result['mib_per_s_per_stream']:19.1f}"
        f"{result['files_per_s']:10.1f}{first_block:>32}{len(result['failures']):11d}"
    )


def format_summary(results, total_entries=None, files_per_entry=1.0):
    """
    The text below the table: the fastest of the results of measure(), the mean size of a file and what they mean
    for training, and for the whole datalist if candidate_files() gave its total_entries and files_per_entry.
    """
    best = max(results, key=lambda result: result["gib_per_s"])
    rate = f"{best['gib_per_s']:.2f} GiB/s"
    lines = [f"fastest: {best['streams']} stream{'' if best['streams'] == 1 else 's'} at {rate}"]
    failures = [failure for result in results for failure in result["failures"]]
    if failures:
        lines.append(f"files that could not be read: {len(failures):,d} (the first: {failures[0]})")
    completed_bytes = sum(result["completed_bytes"] for result in results)
    if completed_bytes:
        file_bytes = completed_bytes / sum(result["completed_files"] for result in results)
        lines.append(f"mean size of the files that were read completely: {file_bytes / 2**20:.1f} MiB")
        bytes_per_s, sample_bytes = best["gib_per_s"] * 2**30, file_bytes * files_per_entry
        if total_entries is not None:
            total_bytes = sample_bytes * total_entries
            each = f" of {files_per_entry:.1f} files each" if files_per_entry > 1 else ""
            lines.append(
                f"the {total_entries:,d} entries of the datalist{each} are about {total_bytes / 1e12:.2f} TB: "
                f"one pass over them takes {total_bytes / bytes_per_s / 3600:.1f} hours at {rate}"
            )
        lines.append(
            f"{rate} is {bytes_per_s / file_bytes:.1f} such files per second: a training run that reads every "
            f"sample from this storage cannot exceed {bytes_per_s / sample_bytes:.1f} samples per second"
        )
    else:
        lines.append("no file was read completely: the size of a file is not known, try a longer --seconds")
    lines.append(
        "files that were read before, by an earlier run of this script or by training, may have come from memory: "
        "--cold, or files that were not read yet (another --seed), give the rate of the cold storage"
    )
    return "\n".join(lines)


def main(args):
    if any(streams <= 0 for streams in args.streams):
        print("--streams requires positive reader counts", file=sys.stderr)
        return 2
    if args.block_mb <= 0:
        print("--block-mb must be positive", file=sys.stderr)
        return 2
    if not (math.isfinite(args.seconds) and args.seconds > 0):
        print("--seconds must be finite and positive", file=sys.stderr)
        return 2
    files, total_entries, files_per_entry = candidate_files(args.path, args.max_files, args.seed)
    if not files:
        print(f"no file to read in {args.path}", file=sys.stderr)
        return 1
    of_datalist = "" if total_entries is None else f" (the datalist has {total_entries:,d} entries)"
    print(f"{args.path}: {len(files):,d} candidate files{of_datalist}\n{TABLE_HEADER}", flush=True)

    files_queue, results = deque(files), []
    for n_measured, streams in enumerate(args.streams, 1):
        results.append(measure(files_queue, streams, args.seconds, args.block_mb * 2**20, args.cold))
        print(table_row(results[-1]), flush=True)
        skipped = ", ".join(map(str, args.streams[n_measured:]))
        if results[-1]["ran_out_of_files"] or (skipped and not files_queue):
            not_measured = f": not measured with {skipped} streams" if skipped else ""
            print(f"ran out of files after {results[-1]['elapsed_s']:.1f} s{not_measured}")
            break
    print(format_summary(results, total_entries, files_per_entry))
    return 0


if __name__ == "__main__":
    sys.exit(main(get_args_parser().parse_args()))
