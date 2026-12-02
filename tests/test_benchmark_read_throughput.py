"""Tests for tools/benchmark_read_throughput.py, the measurement of how fast a storage system delivers files."""

from collections import deque
from contextlib import nullcontext
import errno
import io
import json
import math
import os
import re
import subprocess
import sys
import threading
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import pytest  # noqa: E402

import tools.benchmark_read_throughput as benchmark  # noqa: E402


def _write_files(directory, sizes, suffix=".npy"):
    """
    Creates the directory and in it one file per size, and returns their paths. The files are holes without data on
    the disk, which read as zeros: the tool counts the bytes it reads and does not look at them.
    """
    directory.mkdir(parents=True, exist_ok=True)
    paths = [str(directory / f"volume{index:03d}{suffix}") for index in range(len(sizes))]
    for path, size in zip(paths, sizes):
        with open(path, "wb") as f:
            f.truncate(size)
    return paths


def _write_datalist(path, datalist):
    path.write_text(json.dumps(datalist))
    return str(path)


class _Storage:
    """
    Storage of a known speed, so that what a test measures does not depend on the speed of this machine. The tool
    gets a clock that stands still, except that opening a file takes open_s seconds (a number for all files, or a
    dict with the seconds of each file) and reading a block takes read_s seconds.
    """

    def __init__(self, monkeypatch, open_s=0.0, read_s=0.0):
        self.now, self.lock = 0.0, threading.Lock()
        storage = self

        class File(io.FileIO):
            def __init__(self, path, mode, buffering):
                assert (mode, buffering) == ("rb", 0)  # the bytes as the storage hands them over, no buffer between
                storage.spend(open_s[path] if isinstance(open_s, dict) else open_s)
                super().__init__(path, mode)

            def readinto(self, block):
                storage.spend(read_s)
                return super().readinto(block)

        monkeypatch.setattr(benchmark, "open", File, raising=False)
        monkeypatch.setattr(benchmark, "time", self)

    def perf_counter(self):
        return self.now

    def spend(self, seconds):
        with self.lock:
            self.now += seconds


def _run(capsys, *arguments):
    """Runs the tool in this process. Returns its exit status and what it wrote to stdout and to stderr."""
    status = benchmark.main(benchmark.get_args_parser().parse_args([str(argument) for argument in arguments]))
    captured = capsys.readouterr()
    return status, captured.out, captured.err


def _result(streams, gib_per_s, completed_files=0, file_mib=0.0, failures=()):
    """What measure() returns, as far as the table and the summary use it."""
    return {
        "streams": streams,
        "gib_per_s": gib_per_s,
        "mib_per_s_per_stream": 1024 * gib_per_s / streams,
        "completed_files": completed_files,
        "completed_bytes": int(completed_files * file_mib * 2**20),
        "files_per_s": 3.1,
        "first_block_ms_median": 12.4,
        "first_block_ms_p95": 31.0,
        "failures": list(failures),
    }


def test_directory_candidates_are_the_regular_files_below_it(tmp_path):
    root = tmp_path / "cache"
    kept = _write_files(root, [10]) + _write_files(root / "ab" / "cd", [20, 30]) + _write_files(root / "ef", [40])
    (root / ".hidden.npy").write_bytes(b"not a volume")
    _write_files(root / ".precache-staging", [50])
    os.mkfifo(root / "pipe")  # reading it would wait forever
    os.symlink(root / "ab", root / "link_to_directory")  # following it would find the files of ab a second time
    elsewhere = _write_files(tmp_path / "elsewhere", [60])
    os.symlink(elsewhere[0], root / "link_to_file.npy")  # a link to a file is read like the file

    files, total_entries, files_per_entry = benchmark.candidate_files(str(root), 100, seed=0)
    assert sorted(files) == sorted(kept + [str(root / "link_to_file.npy")])
    assert (total_entries, files_per_entry) == (None, 1.0)


def test_directory_walk_stops_at_max_files(tmp_path, monkeypatch):
    root = tmp_path / "cache"
    for shard in range(10):
        _write_files(root / f"{shard:02d}", [1] * 5)
    listed, scandir = [], os.scandir
    monkeypatch.setattr(os, "scandir", lambda directory: listed.append(directory) or scandir(directory))

    files, _, _ = benchmark.candidate_files(str(root), 7, seed=0)
    assert len(set(files)) == 7 and all(os.path.isfile(path) for path in files)
    assert len(listed) == 3  # the root and two of its ten directories: the other eight were not listed


def test_order_of_the_candidates_depends_on_the_seed_only(tmp_path, monkeypatch):
    paths = _write_files(tmp_path / "cache", [1] * 30)

    files, _, _ = benchmark.candidate_files(str(tmp_path / "cache"), 100, seed=0)
    other_order, _, _ = benchmark.candidate_files(str(tmp_path / "cache"), 100, seed=1)
    assert sorted(files) == sorted(other_order) == paths
    assert files != other_order and files != paths

    # not on the order in which the file system lists the files
    scandir = os.scandir
    for backwards in (False, True):

        def list_by_name(directory, backwards=backwards):
            return nullcontext(sorted(scandir(directory), key=lambda entry: entry.name, reverse=backwards))

        monkeypatch.setattr(os, "scandir", list_by_name)
        assert benchmark.candidate_files(str(tmp_path / "cache"), 100, seed=0)[0] == files


def test_datalist_candidates_are_the_cached_images_or_else_the_images(tmp_path, monkeypatch):
    images = _write_files(tmp_path / "images", [10] * 6, suffix=".nii.gz")
    cached = _write_files(tmp_path / "cache", [20] * 3)
    entries = [{"image": image, "shape": [40, 44, 32], "spacing": [1.0, 1.0, 2.0]} for image in images]
    for entry, path in zip(entries, cached):
        entry["cached_image"] = path
    datalist = _write_datalist(tmp_path / "datalist.json", entries)
    asked, isdir = [], os.path.isdir
    monkeypatch.setattr(os.path, "isdir", lambda path: asked.append(path) or isdir(path))

    files, total_entries, files_per_entry = benchmark.candidate_files(datalist, 100, seed=0)
    assert sorted(files) == sorted(cached + images[3:])
    assert (total_entries, files_per_entry) == (6, 1.0)
    # a cached image is a file: the storage is not asked whether it is a directory
    assert sorted(asked) == sorted([datalist] + images[3:])


def test_datalist_with_several_lists_contributes_all_of_them(tmp_path):
    images = _write_files(tmp_path / "images", [10] * 7, suffix=".nii.gz")
    datalist = {
        "name": "BraTS",
        "numTraining": 4,
        "labels": ["background", "tumour"],
        "training": [{"image": image, "label": 0} for image in images[:4]],
        "validation": [{"image": image, "label": 1} for image in images[4:6]],
        "test": [{"image": images[6], "label": 0}],
    }

    files, total_entries, _ = benchmark.candidate_files(_write_datalist(tmp_path / "datalist.json", datalist), 100, 0)
    assert sorted(files) == images and total_entries == 7


def test_datalist_entry_that_is_a_directory_contributes_the_files_in_it(tmp_path):
    slices = _write_files(tmp_path / "series", [10] * 5, suffix=".dcm")
    (tmp_path / "series" / ".DS_Store").write_bytes(b"not a slice")
    _write_files(tmp_path / "series" / "thumbnails", [10])  # not directly in the directory of the series
    volume = _write_files(tmp_path / "images", [10], suffix=".nii.gz")
    datalist = _write_datalist(tmp_path / "datalist.json", [{"image": str(tmp_path / "series")}, {"image": volume[0]}])

    files, total_entries, files_per_entry = benchmark.candidate_files(datalist, 100, seed=0)
    assert sorted(files) == sorted(slices + volume)
    assert (total_entries, files_per_entry) == (2, 3.0)


def test_datalist_of_directories_is_not_listed_beyond_max_files(tmp_path):
    series = [tmp_path / f"series{index}" for index in range(6)]
    for directory in series:
        _write_files(directory, [10] * 5, suffix=".dcm")
    datalist = _write_datalist(tmp_path / "datalist.json", [{"image": str(directory)} for directory in series])

    files, total_entries, files_per_entry = benchmark.candidate_files(datalist, 12, seed=0)
    assert len(files) == 15 and len({os.path.dirname(path) for path in files}) == 3
    assert (total_entries, files_per_entry) == (6, 5.0)


def test_datalist_larger_than_max_files_contributes_a_random_choice_of_entries(tmp_path):
    cached = _write_files(tmp_path / "cache", [1] * 40)
    datalist = _write_datalist(tmp_path / "datalist.json", [{"cached_image": path} for path in cached])

    files, total_entries, files_per_entry = benchmark.candidate_files(datalist, 10, seed=0)
    assert len(set(files)) == 10 and set(files) < set(cached)
    assert (total_entries, files_per_entry) == (40, 1.0)
    assert files == benchmark.candidate_files(datalist, 10, seed=0)[0]
    assert set(files) != set(benchmark.candidate_files(datalist, 10, seed=1)[0])


def test_file_of_repeated_datalist_entries_is_a_candidate_once(tmp_path):
    cached = _write_files(tmp_path / "cache", [1] * 3)
    datalist = _write_datalist(tmp_path / "datalist.json", [{"cached_image": path} for path in cached + cached[:2]])

    files, total_entries, files_per_entry = benchmark.candidate_files(datalist, 100, seed=0)
    assert sorted(files) == cached
    assert (total_entries, files_per_entry) == (5, 1.0)


def test_measurement_reads_every_file_to_its_end(tmp_path):
    sizes = [0, 1, 4096, 4097, 10_000, 3 * 4096, 50_000, 123_456]
    paths = _write_files(tmp_path, sizes)
    queue = deque(paths)

    result = benchmark.measure(queue, streams=3, seconds=60, block_bytes=4096)
    assert result["streams"] == 3
    assert result["bytes"] == result["completed_bytes"] == sum(sizes)
    assert result["completed_files"] == len(paths)
    assert sorted(result["paths"]) == paths and not queue
    assert result["failures"] == []
    # nothing was left to read, so the measurement did not last its 60 seconds
    assert result["ran_out_of_files"] and result["elapsed_s"] < 30
    assert result["gib_per_s"] == pytest.approx(sum(sizes) / result["elapsed_s"] / 2**30)
    assert result["mib_per_s_per_stream"] == pytest.approx(sum(sizes) / result["elapsed_s"] / 2**20 / 3)
    assert result["files_per_s"] == pytest.approx(len(paths) / result["elapsed_s"])
    assert 0 < result["first_block_ms_median"] <= result["first_block_ms_p95"] < 30_000


def test_measurement_reports_the_rates_and_times_of_storage_of_a_known_speed(tmp_path, monkeypatch):
    paths = _write_files(tmp_path, [2**20] * 20)
    # the first file is open at once and each of the next 18 takes 0.25 seconds longer than the one before it,
    # 42.75 seconds together. The last one hangs for 100 seconds
    open_s = {path: 0.25 * index for index, path in enumerate(paths)}
    open_s[paths[-1]] = 100
    _Storage(monkeypatch, open_s=open_s)

    result = benchmark.measure(deque(paths), streams=1, seconds=1000, block_bytes=2**20)
    assert (result["elapsed_s"], result["bytes"], result["completed_files"]) == (142.75, 20 * 2**20, 20)
    assert result["gib_per_s"] == pytest.approx(20 / 1024 / 142.75)
    assert result["mib_per_s_per_stream"] == pytest.approx(20 / 142.75)
    assert result["files_per_s"] == pytest.approx(20 / 142.75)
    # from before the open: 0, 250, ... 4500 and 100000 ms. 19 of these 20 times, 95%, are 4500 ms or less
    assert (result["first_block_ms_median"], result["first_block_ms_p95"]) == (2375.0, 4500.0)

    # several streams share the bytes and the time
    result = benchmark.measure(deque(paths), streams=4, seconds=1000, block_bytes=2**20)
    assert (result["elapsed_s"], result["bytes"]) == (142.75, 20 * 2**20)
    assert result["mib_per_s_per_stream"] == pytest.approx(20 / 142.75 / 4)


def test_measurements_that_share_a_queue_read_different_files(tmp_path, monkeypatch):
    sizes = [1000 + index for index in range(40)]
    paths = _write_files(tmp_path, sizes)
    _Storage(monkeypatch, open_s=0.25)
    queue = deque(paths)

    # the 2 seconds are over when 8 files are open, and by then the other stream may have taken one more
    first = benchmark.measure(queue, streams=2, seconds=2, block_bytes=4096)
    taken = len(first["paths"])
    assert taken in (8, 9) and not first["ran_out_of_files"]
    assert list(queue) == paths[taken:]
    second = benchmark.measure(queue, streams=3, seconds=60, block_bytes=4096)
    assert second["ran_out_of_files"] and not queue
    assert not set(first["paths"]) & set(second["paths"])
    assert sorted(first["paths"] + second["paths"]) == paths
    assert first["bytes"] + second["bytes"] == sum(sizes)


def test_time_limit_ends_a_measurement_while_files_are_left(tmp_path, monkeypatch):
    paths = _write_files(tmp_path, [1000] * 60)
    _Storage(monkeypatch, open_s=0.25)
    queue = deque(paths)

    result = benchmark.measure(queue, streams=1, seconds=1, block_bytes=4096)
    assert result["elapsed_s"] == 1 and not result["ran_out_of_files"]
    assert result["paths"] == paths[:4] and list(queue) == paths[4:]
    # the fourth file was open when the second was over: its bytes count, the file does not
    assert (result["bytes"], result["completed_files"], result["completed_bytes"]) == (4000, 3, 3000)
    assert result["files_per_s"] == 3


def test_time_limit_stops_in_the_middle_of_a_file(tmp_path, monkeypatch):
    (path,) = _write_files(tmp_path, [100 * 1024])
    _Storage(monkeypatch, read_s=0.25)

    result = benchmark.measure(deque([path]), streams=1, seconds=1, block_bytes=1024)
    assert result["elapsed_s"] == 1 and not result["ran_out_of_files"]
    assert (result["paths"], result["bytes"]) == ([path], 4 * 1024)
    assert (result["completed_files"], result["completed_bytes"], result["files_per_s"]) == (0, 0, 0)
    assert result["gib_per_s"] == 4 * 1024 / 2**30
    assert (result["first_block_ms_median"], result["first_block_ms_p95"]) == (250, 250)


def test_time_limit_holds_on_the_clock_of_this_machine(tmp_path, monkeypatch):
    paths = _write_files(tmp_path, [1000] * 200)

    class SlowFile(io.FileIO):
        def __init__(self, path, mode, buffering):
            time.sleep(0.05)
            super().__init__(path, mode)

    monkeypatch.setattr(benchmark, "open", SlowFile, raising=False)
    queue = deque(paths)

    result = benchmark.measure(queue, streams=2, seconds=0.1, block_bytes=4096)
    # the two streams would need 5 seconds for all files, and get to 6 of them at most in 0.1 seconds
    assert 0.1 <= result["elapsed_s"] < 2.5
    assert not result["ran_out_of_files"] and len(queue) >= 194


def test_files_that_cannot_be_read_are_failures_and_do_not_stop_the_others(tmp_path):
    good = _write_files(tmp_path / "good", [1000, 2000, 3000])
    missing, directory = str(tmp_path / "missing.npy"), str(tmp_path / "good")
    queue = deque([good[0], missing, good[1], directory, good[2]])

    result = benchmark.measure(queue, streams=1, seconds=60, block_bytes=4096)
    assert result["paths"] == [good[0], missing, good[1], directory, good[2]]
    assert (result["completed_files"], result["bytes"]) == (3, 6000)
    assert result["failures"] == [
        f"{missing}: {os.strerror(errno.ENOENT)}",
        f"{directory}: {os.strerror(errno.EISDIR)}",
    ]


def test_read_error_in_the_middle_of_a_file_is_a_failure(tmp_path, monkeypatch):
    broken, good = _write_files(tmp_path, [3 * 4096, 1000])

    class FileOnABadDisk(io.FileIO):
        def __init__(self, path, mode, buffering):
            super().__init__(path, mode)

        def readinto(self, block):
            if self.name == broken and self.tell() > 0:
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            return super().readinto(block)

    monkeypatch.setattr(benchmark, "open", FileOnABadDisk, raising=False)

    result = benchmark.measure(deque([broken, good]), streams=1, seconds=60, block_bytes=4096)
    assert result["failures"] == [f"{broken}: {os.strerror(errno.EIO)}"]
    # the block that was read before the error counts
    assert (result["bytes"], result["completed_files"], result["completed_bytes"]) == (4096 + 1000, 1, 1000)


def test_measurement_without_a_file_has_no_rates_and_no_times(monkeypatch):
    _Storage(monkeypatch)  # with a clock that stands still, the measurement takes no time at all

    result = benchmark.measure(deque(), streams=2, seconds=60, block_bytes=4096)
    assert result["ran_out_of_files"] and result["paths"] == []
    assert (result["bytes"], result["gib_per_s"], result["mib_per_s_per_stream"], result["files_per_s"]) == (0, 0, 0, 0)
    assert math.isnan(result["first_block_ms_median"]) and math.isnan(result["first_block_ms_p95"])
    assert "nan / nan" in benchmark.table_row(result)


def test_cold_drops_every_file_from_the_page_cache_before_it_is_read(tmp_path, monkeypatch):
    paths = _write_files(tmp_path, [1000] * 4)
    dropped = []
    monkeypatch.setattr(os, "POSIX_FADV_DONTNEED", 4, raising=False)
    monkeypatch.setattr(
        os, "posix_fadvise", lambda fd, *advice: dropped.append((os.lseek(fd, 0, os.SEEK_CUR), *advice)), raising=False
    )

    assert benchmark.measure(deque(paths), streams=2, seconds=60, block_bytes=4096)["bytes"] == 4000
    assert dropped == []
    result = benchmark.measure(deque(paths), streams=2, seconds=60, block_bytes=4096, cold=True)
    assert (result["completed_files"], result["bytes"], result["failures"]) == (4, 4000, [])
    assert dropped == [(0, 0, 0, 4)] * 4  # the whole file, when nothing of it was read yet


@pytest.mark.parametrize("support", ["refused", "missing"])
def test_cold_is_harmless_where_the_page_cache_cannot_be_dropped(tmp_path, monkeypatch, support):
    paths = _write_files(tmp_path, [1000] * 4)

    def refuse(fd, offset, length, advice):
        raise OSError(errno.EINVAL, os.strerror(errno.EINVAL))

    if support == "refused":
        monkeypatch.setattr(os, "posix_fadvise", refuse, raising=False)
    else:
        monkeypatch.delattr(os, "posix_fadvise", raising=False)

    result = benchmark.measure(deque(paths), streams=2, seconds=60, block_bytes=4096, cold=True)
    assert (result["completed_files"], result["bytes"], result["failures"]) == (4, 4000, [])


def test_table_row_lines_up_with_the_header():
    header = " streams   GiB/s   MiB/s per stream   files/s   first block ms (median / 95%)   failures"
    assert benchmark.TABLE_HEADER == header
    assert benchmark.table_row(_result(1, 0.21)) == (
        "       1    0.21              215.0       3.1                     12.4 / 31.0          0"
    )
    wide = benchmark.table_row(_result(64, 12.34, failures=["a file: an error"] * 1234))
    for row in (benchmark.table_row(_result(1, 0.21)), wide):
        # columns are two or more spaces apart, and each cell ends where the name of its column ends
        ends = [[match.end() for match in re.finditer(r"\S+( \S+)*", line)] for line in (header, row)]
        assert ends[0] == ends[1]


def test_summary_projects_one_pass_over_the_datalist_at_the_fastest_rate():
    results = [_result(1, 0.5, 10, 100), _result(16, 2.0, 30, 200), _result(64, 1.5)]

    summary = benchmark.format_summary(results, total_entries=1_000_000).splitlines()
    # 10 files of 100 MiB and 30 of 200 MiB: 1,000,000 files of 175 MiB are 183.50 TB, and 2 GiB/s are 11.70 of them
    assert summary[:-1] == [
        "fastest: 16 streams at 2.00 GiB/s",
        "mean size of the files that were read completely: 175.0 MiB",
        "the 1,000,000 entries of the datalist are about 183.50 TB: one pass over them takes 23.7 hours at 2.00 GiB/s",
        "2.00 GiB/s is 11.7 such files per second: a training run that reads every sample from this storage cannot "
        "exceed 11.7 samples per second",
    ]
    assert "--cold" in summary[-1] and "memory" in summary[-1]

    # the files of a directory: how many there are is not known
    summary = benchmark.format_summary(results[:1]).splitlines()
    assert summary[0] == "fastest: 1 stream at 0.50 GiB/s"
    assert len(summary) == 4 and summary[2].startswith("0.50 GiB/s is 5.1 such files per second")


def test_summary_counts_the_files_of_a_dicom_series_as_one_sample():
    results = [_result(4, 2.0, 600, 0.5)]

    summary = benchmark.format_summary(results, total_entries=1000, files_per_entry=300.0).splitlines()
    # an entry is 300 files of 0.5 MiB: 1000 of them are 0.16 TB, and 2 GiB/s are 13.65 of them per second
    assert summary[2] == (
        "the 1,000 entries of the datalist of 300.0 files each are about 0.16 TB: "
        "one pass over them takes 0.0 hours at 2.00 GiB/s"
    )
    assert summary[3].startswith("2.00 GiB/s is 4096.0 such files per second")
    assert summary[3].endswith("cannot exceed 13.7 samples per second")


def test_summary_reports_failures_and_does_not_project_without_a_completed_file():
    results = [_result(1, 0.0, failures=["a.npy: No such file or directory"]), _result(4, 0.25, failures=["b", "c"])]

    summary = benchmark.format_summary(results, total_entries=1000).splitlines()
    assert summary[:3] == [
        "fastest: 4 streams at 0.25 GiB/s",
        "files that could not be read: 3 (the first: a.npy: No such file or directory)",
        "no file was read completely: the size of a file is not known, try a longer --seconds",
    ]
    assert len(summary) == 4 and "TB" not in "\n".join(summary)


def test_defaults_of_the_command_line():
    assert vars(benchmark.get_args_parser().parse_args(["path/to/cache_dir"])) == {
        "path": "path/to/cache_dir",
        "streams": [1, 4, 16, 64],
        "seconds": 20.0,
        "block_mb": 8,
        "max_files": 20000,
        "seed": 0,
        "cold": False,
    }


@pytest.mark.parametrize("option,value", [
    ("--streams", "0"), ("--streams", "-1"), ("--block-mb", "0"), ("--block-mb", "-2"),
    ("--seconds", "0"), ("--seconds", "-1"), ("--seconds", "nan"),
])
def test_invalid_measurement_arguments_are_rejected_before_reading(tmp_path, capsys, option, value):
    status, out, err = _run(capsys, tmp_path / "missing", option, value)
    assert status == 2
    assert not out
    assert option in err


def test_main_on_a_directory(tmp_path, capsys):
    _write_files(tmp_path / "cache" / "ab", [2**20] * 6)

    status, out, err = _run(capsys, tmp_path / "cache", "--streams", 2, "--seconds", 60, "--cold")
    lines = out.splitlines()
    assert (status, err) == (0, "")
    assert lines[:2] == [f"{tmp_path / 'cache'}: 6 candidate files", benchmark.TABLE_HEADER]
    assert lines[2].split()[0] == "2" and lines[2].split()[-1] == "0"
    assert re.fullmatch(r"ran out of files after \d+\.\d s", lines[3])
    assert re.fullmatch(r"fastest: 2 streams at \d+\.\d\d GiB/s", lines[4])
    assert lines[5] == "mean size of the files that were read completely: 1.0 MiB"
    assert re.search(r"cannot exceed \d+\.\d samples per second$", lines[6])
    assert "--cold" in lines[7] and len(lines) == 8


def test_main_on_a_datalist(tmp_path, capsys):
    cached = _write_files(tmp_path / "cache", [2**20] * 8)
    entries = [{"image": "not/there.nii.gz", "cached_image": path} for path in cached]
    datalist = _write_datalist(tmp_path / "datalist.json", entries + [{"image": str(tmp_path / "missing.nii.gz")}])

    status, out, err = _run(capsys, datalist, "--streams", 1, "--seconds", 60)
    lines = out.splitlines()
    assert (status, err) == (0, "")
    assert lines[0] == f"{datalist}: 9 candidate files (the datalist has 9 entries)"
    assert lines[2].split()[0] == "1" and lines[2].split()[-1] == "1"
    assert re.fullmatch(r"fastest: 1 stream at \d+\.\d\d GiB/s", lines[4])
    assert lines[5] == (
        f"files that could not be read: 1 (the first: {tmp_path / 'missing.nii.gz'}: {os.strerror(errno.ENOENT)})"
    )
    assert lines[6] == "mean size of the files that were read completely: 1.0 MiB"
    assert re.fullmatch(
        r"the 9 entries of the datalist are about 0\.00 TB: one pass over them takes 0\.0 hours at \d+\.\d\d GiB/s",
        lines[7],
    )
    assert re.search(r"cannot exceed \d+\.\d samples per second$", lines[8])

    # of a larger datalist, --max-files entries are read and all of them are projected
    status, out, _ = _run(capsys, datalist, "--streams", 1, "--seconds", 60, "--max-files", 4, "--seed", 3)
    assert status == 0 and out.startswith(f"{datalist}: 4 candidate files (the datalist has 9 entries)\n")
    assert "the 9 entries of the datalist are about" in out


def test_main_skips_the_measurements_for_which_no_file_is_left(tmp_path, capsys):
    _write_files(tmp_path, [1000] * 5)

    status, out, _ = _run(capsys, tmp_path, "--streams", 1, 2, 4, "--seconds", 60)
    lines = out.splitlines()
    assert status == 0
    assert lines[2].split()[0] == "1"
    assert re.fullmatch(r"ran out of files after \d+\.\d s: not measured with 2, 4 streams", lines[3])
    assert lines[4].startswith("fastest: 1 stream at")


def test_main_measures_every_number_of_streams_while_files_are_left(tmp_path, capsys, monkeypatch):
    _write_files(tmp_path, [2**20] * 12)
    _Storage(monkeypatch, open_s=0.25)

    status, out, _ = _run(capsys, tmp_path, "--streams", 1, 2, "--seconds", 1)
    lines = out.splitlines()
    assert status == 0 and "ran out of files" not in out
    # one stream opens 4 files of 1 MiB in its second and reads 3 of them to their end
    assert lines[2] == "       1    0.00                4.0       3.0                   250.0 / 250.0          0"
    assert lines[3].split()[0] == "2"
    assert re.fullmatch(r"fastest: (1 stream|2 streams) at 0\.0\d GiB/s", lines[4])


def test_main_does_not_start_a_measurement_without_files(tmp_path, capsys, monkeypatch):
    _write_files(tmp_path, [2**20] * 4)
    _Storage(monkeypatch, open_s=0.25)

    # the fourth and last file is open when the second is over: the measurement did not find the queue empty
    status, out, _ = _run(capsys, tmp_path, "--streams", 1, 2, "--seconds", 1)
    lines = out.splitlines()
    assert status == 0
    assert lines[2].split()[0] == "1"
    assert lines[3] == "ran out of files after 1.0 s: not measured with 2 streams"
    assert lines[4] == "fastest: 1 stream at 0.00 GiB/s"

    # that all files were read by the end of the last measurement is nothing to report
    status, out, _ = _run(capsys, tmp_path, "--streams", 1, "--seconds", 1)
    assert status == 0 and "ran out of files" not in out


def test_main_passes_the_options_on(tmp_path, capsys, monkeypatch):
    _write_files(tmp_path, [1000] * 4)
    measurements, measure = [], benchmark.measure
    monkeypatch.setattr(benchmark, "measure", lambda *args: measurements.append(args[1:]) or measure(*args))

    assert _run(capsys, tmp_path, "--streams", 3, "--seconds", 60)[0] == 0
    assert _run(capsys, tmp_path, "--streams", 5, "--seconds", 0.5, "--block-mb", 2, "--cold")[0] == 0
    assert measurements == [(3, 60.0, 8 * 2**20, False), (5, 0.5, 2 * 2**20, True)]


def test_main_without_a_file_to_read_exits_with_1(tmp_path, capsys):
    _write_files(tmp_path / "empty" / ".hidden", [1000])
    for path in (tmp_path / "empty", _write_datalist(tmp_path / "datalist.json", [])):
        status, out, err = _run(capsys, path)
        assert (status, out) == (1, "")
        assert err == f"no file to read in {path}\n"


def test_command_line_needs_nothing_but_the_standard_library(tmp_path):
    _write_files(tmp_path / "cache", [2**20] * 4)

    # -I and -S keep the installed packages away from the script
    command = [sys.executable, "-I", "-S", benchmark.__file__, str(tmp_path / "cache"), "--streams", "2", "4"]
    run = subprocess.run(command, capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    assert "ran out of files" in run.stdout and "fastest: 2 streams at" in run.stdout
