"""Regression tests for the data side of fine-tuning.

Covered: preprocessing caches scoped by their settings, runs without a cache directory, small and empty training
splits, the frame vis_pca takes from a 4D volume, augmentation randomness per data loader worker, the number of
workers of the evaluation loaders, and the foreground/background indices cached for the segmentation crops.

The fine-tuning scripts need a GPU for the model but not for the data. The tests therefore run ``main`` of
``segmentation3d`` and ``linear3d`` with the model setup replaced, and stop them once the data loaders exist.
"""

import argparse
import contextlib
import gc
import itertools
import json
import os
import signal
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import monai.transforms.croppad.array as monai_croppad
import nibabel as nib
import numpy as np
import pytest
import torch
from monai.data import PersistentDataset
from monai.data.utils import list_data_collate
from monai.transforms import Compose, FgBgToIndicesd, RandCropByPosNegLabeld, ScaleIntensityRangePercentiles

from dinov2.data import make_data_loader, make_dataset_3d
from dinov2.data.samplers import InfiniteSampler, ShardedInfiniteSampler
from dinov2.eval import segmentation3d, vis_pca
from dinov2.eval.segmentation_3d.augmentations import make_transforms
from dinov2.eval.setup import get_args_parser
from dinov2.utils.config import get_cfg_from_args_3d

CONFIG_FILE = os.path.join(REPO_ROOT, "dinov2", "configs", "train", "vit3d_highres.yaml")
N_VALIDATION, N_TEST = 2, 1


def _save_nifti(path, array):
    nib.save(nib.Nifti1Image(array, np.eye(4)), str(path))
    return str(path)


def _write_datalist(data_dir, file_name, make_case, n_train):
    data_dir.mkdir()
    counts = {"training": n_train, "validation": N_VALIDATION, "test": N_TEST}
    datalist = {split: [make_case(f"{split}_{i}") for i in range(count)] for split, count in counts.items()}
    with open(data_dir / file_name, "w") as f:
        json.dump(datalist, f)
    return data_dir


def _write_segmentation_data(data_dir, n_train=3):
    """Small TDSC-ABUS volumes (24^3 voxels of 1 mm) with a cube of foreground."""
    rng = np.random.default_rng(0)
    label = np.zeros((24, 24, 24), dtype=np.uint8)
    label[6:14, 6:14, 6:14] = 1

    def make_case(name):
        image = rng.uniform(0, 255, label.shape).astype(np.float32)
        return {
            "image": _save_nifti(data_dir / f"{name}.nii.gz", image),
            "label": _save_nifti(data_dir / f"{name}_label.nii.gz", label),
        }

    return _write_datalist(data_dir, "TDSC-ABUS_100_datalist.json", make_case, n_train)


def _write_classification_data(data_dir, n_train=3):
    """Small COVID-CT-MD volumes."""
    rng = np.random.default_rng(0)

    def make_case(name):
        image = rng.integers(-500, 500, (20, 20, 20)).astype(np.int16)
        return {"image": _save_nifti(data_dir / f"{name}.nii.gz", image), "label": "COVID-19"}

    return _write_datalist(data_dir, "COVID-CT-MD_cls_datalist.json", make_case, n_train)


class _ClassTokens(torch.nn.Module):
    """Stands in for the ViT of linear3d: (patch tokens, class token) pairs made of the first voxels."""

    def get_intermediate_layers(self, images, n, return_class_token=True):
        tokens = images.flatten(1)[:, :8]
        return tuple((tokens[:, None], tokens) for _ in range(n))


class _DataReady(Exception):
    """Raised in place of the first step a fine-tuning script takes once its data loaders exist."""


def _stop(*args, **kwargs):
    raise _DataReady


def _segmentation_script():
    parser = segmentation3d.add_seg_args(get_args_parser())
    defaults = {"dataset_name": "TDSC-ABUS", "segmentation_head": "UNETR", "image_size": 16, "resize_scale": 1.0}
    return segmentation3d, parser, "UNETRHead", defaults


def _classification_script():
    # linear3d imports torchmetrics, whose pinned release only imports where setuptools still ships pkg_resources
    pytest.importorskip("torchmetrics")
    from dinov2.eval import linear3d

    defaults = {"dataset_name": "COVID-CT-MD", "image_size": 16, "learning_rates": 0.001}
    return linear3d, linear3d.get_args_parser(), "eval_linear", defaults


SCRIPTS = {"segmentation3d": _segmentation_script, "linear3d": _classification_script}
WRITE_DATA = {"segmentation3d": _write_segmentation_data, "linear3d": _write_classification_data}
both_scripts = pytest.mark.parametrize("script_name", list(SCRIPTS))


@pytest.fixture
def run_data_setup(monkeypatch, tmp_path):
    """Run ``main`` of a fine-tuning script until its data loaders exist; return them: train, validation, test."""
    # The scripts always run inside a process group (dinov2.distributed.enable); the evaluation samplers need it
    torch.distributed.init_process_group(
        "gloo", init_method=f"file://{tmp_path}/process_group", rank=0, world_size=1
    )
    # do_finetune switches TF32 on for the whole process
    tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    # The data setup is the same on any device: let the few .cuda() calls on the way be no-ops
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self, *args, **kwargs: self)

    def run(script_name, **options):
        script, parser, step_after_data, defaults = SCRIPTS[script_name]()
        options = {**defaults, "batch_size": 2, "num_workers": 0, "output_dir": tmp_path, **options}
        argv = [arg for key, value in options.items() for arg in ("--" + key.replace("_", "-"), str(value))]
        args = parser.parse_args(argv)
        loaders = []

        def record(**kwargs):
            loaders.append(make_data_loader(**kwargs))
            return loaders[-1]

        monkeypatch.setattr(script, "setup_and_build_model_3d", lambda args: (_ClassTokens(), torch.half))
        monkeypatch.setattr(script, "make_data_loader", record)
        monkeypatch.setattr(script, step_after_data, _stop)
        with pytest.raises(_DataReady):
            script.main(args)
        # MONAI's LoadImage keeps the frames it was built from, and with them the loaders, in a reference cycle (the
        # import errors of its optional readers). Collect it before any worker starts: a loader that only the
        # garbage collector frees cannot tell its workers to stop, they are killed after a timeout instead.
        gc.collect()
        return loaders

    yield run
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
    torch.distributed.destroy_process_group()


@contextlib.contextmanager
def _time_limit(seconds):
    """Fail instead of hanging: a sampler that never ends and has nothing to yield spins forever."""

    def on_alarm(signum, frame):
        raise TimeoutError(f"no result within {seconds} s")

    previous = signal.signal(signal.SIGALRM, on_alarm)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def _validation_shape(loaders):
    return tuple(next(iter(loaders[1]))["image"].shape[2:])


def _cache_dir(loaders):
    (cache_dir,) = {loader.dataset.cache_dir for loader in loaders}  # one directory for the three splits of a run
    return cache_dir


@pytest.mark.parametrize(
    "script_name, settings, shapes",
    [
        (
            "segmentation3d",
            [{"image_size": 16, "resize_scale": 1.0}, {"image_size": 32}, {"image_size": 16, "resize_scale": 0.5}],
            # 24^3 voxels of 1 mm: left as they are, padded to 32^3, resampled to 2 mm and padded to 16^3
            [(24, 24, 24), (32, 32, 32), (16, 16, 16)],
        ),
        ("linear3d", [{"image_size": 16}, {"image_size": 24}], [(16, 16, 16), (24, 24, 24)]),
    ],
    ids=["segmentation3d", "linear3d"],
)
def test_runs_with_different_preprocessing_do_not_share_cache_files(
    run_data_setup, tmp_path, script_name, settings, shapes
):
    data_dir = WRITE_DATA[script_name](tmp_path / "data")
    cache_root = tmp_path / "cache"

    def run(**options):
        return run_data_setup(script_name, base_data_dir=data_dir, cache_dir=cache_root, **options)

    runs = [run(**options) for options in settings]
    # Each run reads its validation case from the cache root the runs before it have written to
    assert [_validation_shape(loaders) for loaders in runs] == shapes
    cache_dirs = {_cache_dir(loaders) for loaders in runs}
    assert len(cache_dirs) == len(settings) and all(path.parent == cache_root for path in cache_dirs)

    # The percentage only selects cases, and a file holds one preprocessed case: such runs share the files
    subset = run(dataset_percent=50, **settings[0])
    cache_dir = _cache_dir(runs[0])
    files = sorted(os.listdir(cache_dir))
    assert _cache_dir(subset) == cache_dir and _validation_shape(subset) == shapes[0]
    assert sorted(os.listdir(cache_dir)) == files


@both_scripts
@pytest.mark.parametrize("cache_option", [{}, {"cache_dir": "None"}], ids=["omitted", "None"])
def test_run_without_cache_directory_caches_nothing(run_data_setup, tmp_path, monkeypatch, script_name, cache_option):
    data_dir = WRITE_DATA[script_name](tmp_path / "data")
    workdir = tmp_path / "workdir"  # where a relative cache directory, such as one named None, would appear
    workdir.mkdir()
    monkeypatch.chdir(workdir)

    for loader in run_data_setup(script_name, base_data_dir=data_dir, **cache_option):
        assert loader.dataset.cache_dir is None
        next(iter(loader))
    assert os.listdir(workdir) == []


@pytest.mark.parametrize("none_from", ["omitted flag", "flag", "saved config"])
def test_config_without_cache_directory_means_no_cache(tmp_path, monkeypatch, none_from):
    config_file = CONFIG_FILE
    if none_from == "saved config":
        # write_config stored the string None for a run without --cache-dir before the flag could be omitted
        config_file = tmp_path / "config.yaml"
        config_file.write_text("train:\n  cache_dir: None\n")
    cache_dir = "None" if none_from == "flag" else None
    args = argparse.Namespace(config_file=config_file, output_dir=str(tmp_path), cache_dir=cache_dir, opts=[])
    cfg = get_cfg_from_args_3d(args)
    assert cfg.train.cache_dir is None

    # Pretraining hands this setting to MONAI, which creates whatever directory it is given
    (tmp_path / "datalist.json").write_text("[]")
    monkeypatch.chdir(tmp_path)
    make_dataset_3d(
        dataset_path="datalist.json", cache_path=cfg.train.cache_dir, data_min_axis_size=0, transform=Compose([])
    )
    assert not os.path.exists("None")


@both_scripts
def test_training_split_smaller_than_batch_fills_the_batch(run_data_setup, tmp_path, script_name):
    data_dir = WRITE_DATA[script_name](tmp_path / "data", n_train=3)
    train_loader, _, _ = run_data_setup(script_name, base_data_dir=data_dir, batch_size=4)
    with _time_limit(30):
        batch = next(iter(train_loader))
    crops_per_case = 4 if script_name == "segmentation3d" else 1
    assert len(batch["image"]) == len(batch["label"]) == 4 * crops_per_case


@both_scripts
def test_empty_training_split_is_reported(run_data_setup, tmp_path, script_name):
    data_dir = WRITE_DATA[script_name](tmp_path / "data", n_train=4)
    with pytest.raises(ValueError, match="no training samples"):
        run_data_setup(script_name, base_data_dir=data_dir, dataset_percent=10)  # 10% of 4 cases rounds to none


@pytest.mark.parametrize("sampler", [InfiniteSampler, ShardedInfiniteSampler])
@pytest.mark.parametrize("sample_count, processes", [(0, 1), (3, 4)])
def test_infinite_sampler_needs_a_sample_per_process(sampler, sample_count, processes):
    # Iterating such a sampler never returned: constructing it has to fail
    with pytest.raises(ValueError, match="process"):
        sampler(sample_count=sample_count, shuffle=True, start=0, step=processes)


class _PatchVoxels:
    """Stands in for the ViT of vis_pca: the features of a 16^3 patch are its first voxels."""

    def get_intermediate_layers(self, x, reshape=True):
        patches = x.unfold(2, 16, 16).unfold(3, 16, 16).unfold(4, 16, 16).flatten(5)
        return (patches[:, 0, ..., :12].permute(0, 4, 1, 2, 3),)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"))],
)
def test_vis_pca_shows_one_whole_frame_of_a_4d_volume(tmp_path, monkeypatch, device):
    n_frames = 3
    frames = np.random.default_rng(0).uniform(0, 100, (32, 32, 32, n_frames)).astype(np.float32)
    image_path = _save_nifti(tmp_path / "frames.nii.gz", frames)
    scale = ScaleIntensityRangePercentiles(lower=0.05, upper=99.95, b_min=-1, b_max=1, clip=True)
    expected = [scale(torch.from_numpy(frames[None, ..., t]))[0].numpy() for t in range(n_frames)]

    monkeypatch.setattr(vis_pca, "setup_and_build_model_3d", lambda args: (_PatchVoxels(), torch.half))
    if device == "cpu":
        monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)

    shown = set()
    for seed in range(32):
        torch.manual_seed(seed)
        output_dir = tmp_path / f"seed_{seed}"
        args = vis_pca.get_args_parser().parse_args(["--image-path", image_path, "--output-dir", str(output_dir)])
        vis_pca.visualize(args)
        saved = nib.load(output_dir / "orig.nii.gz").get_fdata(dtype=np.float32)
        matches = [t for t in range(n_frames) if np.allclose(saved, expected[t], atol=1e-5)]
        assert len(matches) == 1
        shown.update(matches)
        if len(shown) == n_frames:
            break
    assert shown == set(range(n_frames))  # every frame can be drawn, the last one included


@both_scripts
def test_training_workers_draw_their_own_augmentations(run_data_setup, tmp_path, script_name):
    # With a single training case every batch holds the same volume: batches only differ by their augmentation
    data_dir = WRITE_DATA[script_name](tmp_path / "data", n_train=1)

    def first_batches(seed):
        torch.manual_seed(seed)  # as the scripts do; the loader derives its worker seeds from it
        train_loader, _, _ = run_data_setup(script_name, base_data_dir=data_dir, num_workers=2)
        return [batch["image"].clone() for batch in itertools.islice(train_loader, 4)]

    batches = first_batches(seed=0)
    # Workers that replay the same random stream return the same batch one after the other
    assert not any(torch.equal(a, b) for a, b in itertools.combinations(batches, 2))
    assert all(torch.equal(a, b) for a, b in zip(batches, first_batches(seed=0)))


@both_scripts
def test_evaluation_loaders_use_the_configured_workers(run_data_setup, tmp_path, script_name):
    data_dir = WRITE_DATA[script_name](tmp_path / "data")

    def evaluation_cases(num_workers):
        _, *evaluation_loaders = run_data_setup(script_name, base_data_dir=data_dir, num_workers=num_workers)
        assert [loader.num_workers for loader in evaluation_loaders] == [num_workers, num_workers]
        return [torch.cat([batch["image"] for batch in loader]) for loader in evaluation_loaders]

    in_workers, in_main_process = evaluation_cases(2), evaluation_cases(0)
    assert [len(cases) for cases in in_workers] == [N_VALIDATION, N_TEST]  # every case once
    assert all(torch.equal(a, b) for a, b in zip(in_workers, in_main_process))


def _transforms_scanning_for_indices(dataset_name):
    """The training transforms as they were before the indices were cached: every random crop scans the volume."""
    transforms, _ = make_transforms(dataset_name, image_size=16, resize_scale=1.0, min_int=-1.0)
    scanning = [t for t in transforms.transforms if not isinstance(t, FgBgToIndicesd)]
    for transform in scanning:
        if isinstance(transform, RandCropByPosNegLabeld):
            transform.fg_indices_key = transform.bg_indices_key = None
    return Compose(scanning)


@pytest.mark.parametrize("dataset_name, foreground", [("BTCV", 3), ("LA-SEG", 255), ("TDSC-ABUS", 1)])
def test_cached_foreground_background_indices_give_the_same_crops(tmp_path, monkeypatch, dataset_name, foreground):
    rng = np.random.default_rng(0)
    label = np.zeros((40, 40, 40), dtype=np.uint8)
    label[8:20, 10:22, 12:24] = foreground
    case = {
        "image": _save_nifti(tmp_path / "image.nii.gz", rng.uniform(-300, 400, label.shape).astype(np.float32)),
        "label": _save_nifti(tmp_path / "label.nii.gz", label),
    }
    transforms, _ = make_transforms(dataset_name, image_size=16, resize_scale=1.0, min_int=-1.0)
    reference_transforms = _transforms_scanning_for_indices(dataset_name)
    dataset = PersistentDataset([case], transform=transforms, cache_dir=tmp_path / "cache")
    reference = PersistentDataset([case], transform=reference_transforms, cache_dir=None)

    scans = []
    map_binary_to_indices = monai_croppad.map_binary_to_indices

    def count_scans(*args, **kwargs):
        scans.append(1)
        return map_binary_to_indices(*args, **kwargs)

    monkeypatch.setattr(monai_croppad, "map_binary_to_indices", count_scans)

    for draw in range(3):  # the first draw writes the cache file, the next ones read it
        transforms.set_random_state(seed=draw)
        reference_transforms.set_random_state(seed=draw)
        scans.clear()
        crops = dataset[0]
        assert not scans  # the random crop takes the indices from the cached sample
        expected = reference[0]
        assert scans
        assert len(crops) == len(expected) == 4
        for crop, expected_crop in zip(crops, expected):
            assert crop.keys() == expected_crop.keys()  # the indices themselves are not handed on
            assert torch.equal(crop["image"], expected_crop["image"])
            assert torch.equal(crop["label"], expected_crop["label"])
    assert list_data_collate([crops])["image"].shape == (4, 1, 16, 16, 16)
