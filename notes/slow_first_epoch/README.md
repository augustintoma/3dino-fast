# Notes: why the first epoch of pretraining was slow

Working notes on the slow start of pretraining: what we saw, how we measured it, what the profile said, what
was changed, and how the change was checked. They are written so that someone new to the code base can repeat
every step. None of it needs a GPU.

The two scripts next to this file produce the measurements quoted below. Both run on the original code; in a
checkout that contains the change they also measure the new code, so the before and after numbers come from
the same commands.

## 1. The symptom

Start a pretraining run on a new dataset and for a long time nothing seems to happen: no iteration is logged,
`nvidia-smi` shows the GPUs idle, and `top` shows the data loader workers at 100% CPU. Later epochs are fine.

That pattern already tells you a lot:

- the GPUs are waiting for data, so the problem is in the data pipeline and not in the model;
- the workers are busy, not blocked, so they are computing something and not waiting for a disk;
- only the first epoch is slow, so it is work that is done once per volume.

In this code base the once-per-volume work is the *cached preprocessing*. The first time a volume is used, it
is loaded, intensity-scaled and cropped, and the result is written to `cache-dir`. From then on training only
reads that file. A data loader worker prepares a whole batch before the first iteration can run, so with a
batch of 128 volumes the first iteration waits for 128 volumes to be preprocessed by one worker.

## 2. Measure before you guess

Do not start by reading code and guessing. Measure, from the outside in.

**First, the whole thing.** `time_first_epoch.py` runs a datalist through the pretraining data pipeline twice,
starting with an empty cache:

```shell
PYTHONPATH=. python notes/slow_first_epoch/time_first_epoch.py datalist.json --num-workers 4
```

On a test set of 48 volumes (CT and MRI, from 240x240x155 to 512x512x300 voxels) this printed:

```
48 volumes, 4 workers, batches of 8, original transforms
   first pass, empty cache:   77.1 s, first batch after  72.0 s
   second pass, cache filled:    4.2 s, first batch after   2.9 s
```

The first pass costs almost twenty times more than the second, and nearly all of it is spent before the first
batch arrives. So the augmentation (which runs in both passes) is not the problem; building the cache is.

**Then one volume, outside of training.** Take the loader, the workers and the GPU out of the picture and time
the preprocessing of a single file. `profile_cached_preprocessing.py` does that:

```shell
PYTHONPATH=. python notes/slow_first_epoch/profile_cached_preprocessing.py ct.nii.gz --spacing 0.8 0.8 1.5
```

For a 512x512x300 CT stored as 16-bit integers:

```
ct.nii.gz: 70.7 MB on disk, shape (512, 512, 300), 78.6 million voxels
as float32 one copy of the volume is 315 MB

1. the five original transforms
     1.870 s   36%  LoadImaged                       load the file as float32, channel first
     0.000 s    0%  Lambdad                          keep one random frame of 4D data
     0.774 s   15%  Lambdad                          replace NaNs by the mean
     2.058 s   40%  ScaleIntensityRangePercentilesd  rescale the percentile range to [-1, 1]
     0.491 s    9%  CropForegroundSwapSliceDims      move in-plane axes first, crop to foreground
     5.192 s  total

2. the 12 functions that take the most time in them (own time, without what they call)
     1.190 s      30 calls  <built-in method numpy.asanyarray>
     0.998 s       2 calls  <method 'partition' of 'numpy.ndarray' objects>
     0.685 s    8630 calls  <method 'decompress' of 'zlib.Decompress' objects>
     0.617 s       2 calls  <built-in method torch.nanmean>
     0.305 s       2 calls  <built-in method torch.nan_to_num>
     0.257 s      12 calls  <built-in method torch.any>
     0.226 s       5 calls  <method 'flatten' of 'numpy.ndarray' objects>
     0.181 s       4 calls  <method 'gt' of 'torch._C._TensorBase' objects>
     0.136 s       4 calls  <method 'sub' of 'torch._C._TensorBase' objects>
     0.130 s       7 calls  <method 'add' of 'torch._C._TensorBase' objects>
     0.130 s       1 calls  <method 'div' of 'torch._C._TensorBase' objects>
     0.127 s       2 calls  <built-in method torch.clamp>
```

Five seconds for one volume, on one core. A dataset of 100,000 volumes is 140 core-hours before training starts.

The script uses nothing special: it times each transform with `time.perf_counter()` and runs the chain once
under `cProfile`, which comes with Python. You can do the same in a notebook.

## 3. Reading the profile

The useful question is not "which line is slow" but "is this amount of work necessary?". A quick estimate
helps. One float32 copy of this volume is 315 MB. A modern machine reads or writes memory at several gigabytes
per second, so *one pass over the volume should cost somewhere between 0.03 and 0.1 seconds*. Five seconds is
the price of fifty to a hundred passes. The task (scale the intensities, crop) does not sound like fifty passes,
so most of this time must be avoidable. Now look at what the time is spent on:

| what the profile shows | time | what is going on |
|---|---|---|
| `numpy.asanyarray` | 1.19 s | nibabel reads the voxels and turns them into the layout numpy wants. The file stores the first axis fastest, numpy wants the last axis fastest, so this is a transposing copy that jumps through memory. |
| `partition`, 2 calls | 1.00 s | The intensity scaling needs two numbers, the 0.05th and the 99.95th percentile. Each call copies the whole volume (`flatten`) and partially sorts 78 million values to get one number. |
| `zlib` `decompress` | 0.69 s | Unzipping the `.nii.gz`. Necessary, but there are faster libraries than zlib. |
| `nanmean`, `nan_to_num` | 0.92 s | Two more passes to replace NaNs. A file of 16-bit integers cannot contain a NaN. |
| `any`, 12 calls; `gt`, 4 calls | 0.44 s | Building a foreground mask of the whole volume and reducing it along each axis to find the bounding box. |
| `sub`, `div`, `add`, `clamp`, ... | 0.5 s | The scaling itself, written as `(x - a) / (b - a) * 2 - 1` and clip: every operation is its own pass and allocates a new 315 MB array. |

None of these is a bug. Each transform does something reasonable on its own. The cost comes from chaining
five general-purpose transforms: each one walks the whole volume, often more than once, and hands a fresh copy
to the next. Counting them, the volume is traversed more than a dozen times, sorted twice, and copied several
times.

## 4. The observation that makes it fast

Look at what the five steps compute for one voxel:

```
result = clip((value - low) / (high - low) * 2 - 1, -1, 1)
```

where `low` and `high` are the two percentiles. The result of a voxel depends only on **its own stored value**
and on **two numbers for the whole volume**. Everything else follows from that:

1. **Find the two percentiles without sorting.** The 0.05th percentile is decided by the smallest 0.05% of the
   voxels, the 99.95th by the largest 0.05%. One pass over the volume records the minimum and maximum of every
   row of voxels. Only rows whose minimum is very low (or whose maximum is very high) can contain those few
   voxels, and only those rows are looked at closely. The 78 million values are never sorted.
2. **Find the crop box from the same row statistics.** Foreground means "brighter than `low`". A row contains
   foreground exactly if its maximum is brighter than `low`, and we already have every row's maximum. No mask of
   the whole volume is needed.
3. **Convert only what is kept.** The voxels outside the crop box are never converted to float at all.
4. **For 16-bit files, look the answer up.** There are only 65,536 possible stored values. Compute the result
   for each of them once, then replace every voxel by its table entry. The arithmetic runs on 65,536 numbers
   instead of 78 million.
5. **Write the result in cache-sized pieces.** The transposing copy from section 3 is slow because it strides
   through hundreds of megabytes. Done slab by slab, where one slab is a few hundred kilobytes, the same
   reordering happens inside the processor's cache.
6. **Unzip with a faster library** (`isal`, optional) and in one call.

With the change checked out, the profile script adds a third part to its output. On the same file:

```
3. the single-pass transform
     0.653 s  8.0 times faster, result identical
```

## 5. What was changed

Four pull requests, in this order, each usable without the next:

1. **Move the pretraining data pipeline into `dinov2/data/pretrain.py`** (moved code, no change in behaviour).
   The training script used to build the data pipeline inline. It now lives in a module that can be imported
   without the training script, which is what makes it possible to test the pipeline and to build the cache
   from a separate tool.
2. **Compute the cached preprocessing of NIfTI volumes in one pass**: `dinov2/data/fast_preprocess.py`. The
   single-pass transform described above, `LoadScaleCropForeground3d`. Training uses it in place of the five
   transforms. The five transforms are still there (`make_legacy_cached_preprocessing()`): they are the
   definition of the correct result, and anything the new transform does not handle exactly (other file
   formats, unreadable files, NaNs, constant volumes) is handed to them unchanged.
3. **Add `precache3d.py` to build the pretraining cache ahead of training**: `dinov2/data/precache3d.py`. A
   command line tool that builds the cache before training, on all CPU cores, so that no GPU waits for it.
   The main README describes it under "Pre-building the cache".
4. **Leave damaged and unusual files to the original transforms**: a follow-up to the second one. Files that
   are truncated while they are read, headers that lie about their size and similar oddities go through the
   original transforms instead of being handled by the new one.

## 6. How we know the result is the same

A faster preprocessing that changes the data, even slightly, would silently change every experiment. So the
rule for this work was: **the cached tensor must be bit-for-bit what the original transforms produce**, with
the same metadata, and this must be checked by a machine, not by eye.

- The tests in `tests/test_fast_preprocess.py` run both paths on the same files and compare the results with
  `torch.equal`: every data type, header scaling, byte order, axis order, 3D and 4D, compressed and not, small
  and large volumes, damaged files (both must fail the same way).
- The new transform checks itself when it is created (it takes about 0.15 s): it compares its percentile
  arithmetic with numpy's and MONAI's, and its whole result with the original transforms on two small files.
  If anything differs, for example because a newer library version rounds differently, it switches itself off
  and every volume goes through the original transforms. Slow, but never wrong.

## 7. Results

Measured on a 4-core virtual machine that was also running other jobs, so treat the numbers as indicative.

One volume, one core:

| volume | original | single pass | |
|---|---|---|---|
| CT 512x512x300, 16-bit | 5.19 s | 0.65 s | 8.0x |
| CT 512x512x200, float32 | 4.31 s | 0.85 s | 5.0x |
| MRI 256x256x160, 16-bit | 0.66 s | 0.11 s | 6.2x |
| small volume 96x96x90, 16-bit | 0.085 s | 0.008 s | 10x |

(Each line is the output of `profile_cached_preprocessing.py` for that file.)

The first epoch of section 2, same machine, same 48 volumes, same command with the change checked out:

```
48 volumes, 4 workers, batches of 8, single-pass transform
   first pass, empty cache:   14.5 s, first batch after  12.9 s
   second pass, cache filled:    6.2 s, first batch after   4.6 s
```

77 s became 14.5 s. The second pass does the same work as before (it reads the cache and augments); the
difference between 4.2 s and 6.2 s is the other jobs on the machine.

**What is left.** Profile the new transform and two things dominate: unzipping the input and writing the
cache file. Both are about as fast as they can be, and neither would be helped by a GPU. If the cache build
ever needs to be faster still, the answer is more CPU cores (`precache3d.py` uses all of them and can be split
over machines), or input files that are not gzip-compressed.

## 8. Three mistakes worth remembering

The first version of this change passed thousands of randomized comparisons and still contained three real
errors, all found in review. They are the most instructive part of the story.

1. **"Mathematically the same" is not "the same" in floating point.** numpy computes the position of a
   percentile as `(n - 1) * q`. The first version used `n * q + (1 - q) - 1`, which is the same number on
   paper. In floating point the two differ in the last digit for some volume sizes, and when the percentile
   lies between two voxels that are far apart, that last digit changes the scaling of the whole volume. The
   fix was to read numpy's source instead of remembering it. The test that should have caught it compared
   against the wrong numpy helper, so it confirmed the mistake.
2. **Files you write yourself are not like files in the wild.** NIfTI headers have a scale factor. nibabel
   always writes 1 for "no scaling"; many other tools write 0. Every test file had been written with nibabel,
   so the code had never seen a 0, and crashed on it. The tests now patch the raw header bytes.
3. **Random tests rarely hit the case that matters.** The percentile error only shows for particular volume
   sizes and particular voxel values. Random volumes almost never have both. What works is to *construct* the
   input that would expose a given mistake, and then to prove the test is sharp: put the mistake back in and
   watch the test fail. A test you have never seen fail is not evidence of much.

A fourth point is less a mistake than a habit: keep the old code path as the reference and the fallback. It
is what every comparison is made against, and it is what runs whenever the new code is not sure.

## 9. Repeating the measurements

```shell
# where does the time go for one volume?
PYTHONPATH=. python notes/slow_first_epoch/profile_cached_preprocessing.py path/to/volume.nii.gz --spacing 0.8 0.8 1.5

# how long is the first epoch?
PYTHONPATH=. python notes/slow_first_epoch/time_first_epoch.py path/to/datalist.json --num-workers 4
```

With the change checked out, `time_first_epoch.py` uses the single-pass transform, as training does;
`--original` makes it use the five original transforms again, for a comparison on the same machine. Also there:

```shell
# build the cache before training (CPU only); see the README for all options
PYTHONPATH=. python dinov2/data/precache3d.py \
    --config-file dinov2/configs/ssl3d_default_config.yaml \
    --cache-dir path/to/cache_dir --num-workers 32

# the tests (about two minutes)
python -m pytest tests
```

Training itself needs no new option: it uses the new transform automatically, reads caches that were written
before the change, and reads what `precache3d.py` wrote.

## 10. Where to look in the code

| file | what is in it |
|---|---|
| `dinov2/train/train3d.py` | the original data pipeline, built inline in `do_train` (before the change) |
| `dinov2/data/pretrain.py` | how the pretraining data pipeline is put together; the five original transforms |
| `dinov2/data/fast_preprocess.py` | the single-pass transform; start with the module docstring and `_convert` |
| `dinov2/data/precache3d.py` | the cache building tool; start with the module docstring and `build_cache` |
| `tests/test_fast_preprocess.py` | every comparison with the original transforms |
| `tests/test_precache.py` | the cache building tool, including killed workers and concurrent runs |
