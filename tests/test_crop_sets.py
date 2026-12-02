"""Tests of train.crop_sets_per_volume: several training samples from every loaded volume (dinov2/data/crop_sets.py)."""

import collections
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from dinov2.configs import dinov2_default_config_3d  # noqa: E402
from dinov2.data import fast_cache, pretrain  # noqa: E402
from dinov2.data.crop_sets import OneBatchAtATime, RepeatedAugmentation, collate_crop_sets  # noqa: E402
from dinov2.data.pretrain import (  # noqa: E402
    crop_sets_per_volume,
    make_local_window_sampler,
    make_pretrain_data_loader,
    make_pretrain_dataset,
)

VOLUMES = 12


@pytest.fixture
def config_with(tmp_path):
    """
    Returns a function that makes a training config for a precached manifest of 12 volumes. Volume i is filled
    with the value i / 16, so every crop of it holds that value and says which volume it was cut from.
    """
    items = []
    for i in range(VOLUMES):
        path = str(tmp_path / f"volume_{i:03d}.npy")
        np.save(path, np.full((1, 40, 44, 32), i / 16, dtype=np.float16))
        items.append({"cached_image": path, "shape": [40, 44, 32], "spacing": [1, 1, 2]})
    (tmp_path / "manifest.json").write_text(json.dumps(items))

    def make(**train):
        settings = {
            "train": {
                "dataset_path": str(tmp_path / "manifest.json"),
                "cache_dir": None,
                "batch_size_per_gpu": 4,
                "num_workers": 0,
                "gpu_augmentations": True,  # the workers only crop, which leaves the values as they are
                **train,
            },
            "crops": {"global_crops_size": 32, "local_crops_size": 16},
        }
        return OmegaConf.merge(OmegaConf.create(dinov2_default_config_3d), OmegaConf.create(settings))

    return make


@pytest.fixture
def loads(monkeypatch):
    """Counts how often a cached volume is read from disk."""
    count = collections.Counter()
    load = np.load

    def counting_load(path, *arguments, **options):
        count[os.path.basename(str(path))] += 1
        return load(path, *arguments, **options)

    monkeypatch.setattr(fast_cache.np, "load", counting_load)
    return count


def volumes_of(batch):
    """Which volume every sample of a batch was cut from (the crops of volume i hold the value i / 16)."""
    crops = batch["collated_global_crops"].float()
    assert bool((crops.flatten(1) == crops.flatten(1)[:, :1]).all())
    first_crops = crops[: len(crops) // 2]  # the batch is all first global crops, then all second ones
    return [round(float(value) * 16) for value in first_crops[:, 0, 0, 0, 0]]


def test_one_crop_set_per_volume_is_the_default_and_changes_nothing(config_with, loads):
    cfg = config_with()
    assert crop_sets_per_volume(cfg) == 1 and cfg.train.crop_sets_per_volume == 1
    loader = make_pretrain_data_loader(cfg, inputs_dtype=torch.half, seed=0)
    assert isinstance(loader, torch.utils.data.DataLoader)
    batch = next(iter(loader))
    assert batch["collated_global_crops"].shape == (8, 1, 32, 32, 32)
    assert sum(loads.values()) == 4

    del cfg.train["crop_sets_per_volume"]  # a config saved before the setting existed
    assert crop_sets_per_volume(cfg) == 1
    with pytest.raises(ValueError, match="must be 1 or more"):
        crop_sets_per_volume(config_with(crop_sets_per_volume=0))


def test_dataset_makes_independent_crop_sets_from_one_read_of_the_volume(config_with, loads, tmp_path):
    # a volume that is not constant, to tell different crops apart
    noise = np.random.default_rng(0).uniform(-1, 1, (1, 40, 44, 32)).astype(np.float16)
    np.save(str(tmp_path / "volume_003.npy"), noise)
    dataset = make_pretrain_dataset(config_with(crop_sets_per_volume=3))
    loads.clear()
    samples = dataset[3]

    assert loads == {"volume_003.npy": 1}
    assert len(samples) == 3
    for crops, label in samples:  # each is what the dataset returns for one sample without the setting
        assert label is None and len(crops["global_crops"]) == 2 and len(crops["local_crops"]) == 8
        assert crops["global_crops"][0].shape == (1, 32, 32, 32) and crops["local_crops"][0].shape == (1, 16, 16, 16)
    firsts = [crops["global_crops"][0] for crops, _ in samples]
    assert not torch.equal(firsts[0], firsts[1]) and not torch.equal(firsts[1], firsts[2])
    # without the augmentation the dataset returns the cached volume, as before
    volume = make_pretrain_dataset(config_with(crop_sets_per_volume=3), augment=False)[3]
    assert tuple(volume.shape) == (1, 40, 44, 32)


def test_every_batch_holds_as_many_volumes_as_before_and_the_volumes_are_read_once(config_with, loads):
    loader = make_pretrain_data_loader(config_with(crop_sets_per_volume=3), inputs_dtype=torch.half, seed=0)
    assert isinstance(loader, OneBatchAtATime)
    batches = [volumes_of(batch) for batch in itertools.islice(loader, 12)]

    # a batch is still four different volumes ...
    assert all(len(set(batch)) == 4 for batch in batches)
    # ... and the three batches a worker made from the same four volumes are not handed out in a row
    uses = collections.Counter(frozenset(batch) for batch in batches)
    assert max(uses.values()) == 3 and len(uses) >= 4
    in_a_row = [frozenset(a) == frozenset(b) == frozenset(c) for a, b, c in zip(batches, batches[1:], batches[2:])]
    assert not all(in_a_row[::3])
    # 12 batches were handed out and 3 more are kept back: 5 loads of 4 volumes, instead of 15
    assert sum(loads.values()) == 20


def test_batches_of_crop_sets_have_the_layout_training_expects(config_with):
    cfg = config_with(crop_sets_per_volume=2, gpu_augmentations=False, num_workers=2)
    loader = make_pretrain_data_loader(cfg, inputs_dtype=torch.half, seed=0)
    batch = next(iter(loader))

    assert batch["collated_global_crops"].shape == (8, 1, 32, 32, 32)
    assert batch["collated_local_crops"].shape == (32, 1, 16, 16, 16)
    assert batch["collated_global_crops"].dtype == torch.half
    assert batch["collated_masks"].shape == (8, 8) and batch["collated_masks"].dtype == torch.bool
    assert batch["n_masked_patches"].item() == batch["mask_indices_list"].numel()


def test_collate_makes_batch_j_from_sample_j_of_every_volume():
    augmentation = RepeatedAugmentation(lambda volume: (volume, len(seen.append(volume) or seen)), 3)
    seen = []
    samples_list = [augmentation("a"), augmentation("b")]
    assert samples_list == [[("a", 1), ("a", 2), ("a", 3)], [("b", 4), ("b", 5), ("b", 6)]]
    assert collate_crop_sets(samples_list, collate=list, count=3) == [
        [("a", 1), ("b", 4)],
        [("a", 2), ("b", 5)],
        [("a", 3), ("b", 6)],
    ]


def test_batches_that_arrive_together_are_mixed_with_the_ones_before_and_after():
    arrived = []

    def loader():
        for group in "abcdef":
            arrived.append(group)
            yield [f"{group}{j}" for j in range(3)]

    order = []
    for batch in OneBatchAtATime(loader(), seed=0):
        order.append((batch, len(arrived)))

    batches = [batch for batch, _ in order]
    assert sorted(batches) == [f"{group}{j}" for group in "abcdef" for j in range(3)]  # each exactly once
    assert order[0][1] == 2  # nothing is handed out before there is something to mix it with
    # as many batches as arrive at a time are kept back, so never more than two arrivals are waiting
    assert all(3 * count - handed_out <= 6 for handed_out, (_, count) in enumerate(order))
    assert [batch[0] for batch in batches] != sorted(batch[0] for batch in batches)
    assert [batch for batch in OneBatchAtATime(loader(), seed=0)] == batches
    assert [batch for batch in OneBatchAtATime(loader(), seed=1)] != batches


def test_local_window_knows_how_many_crop_sets_each_volume_produces(config_with, tmp_path, monkeypatch):
    monkeypatch.setattr(pretrain, "start_copier", lambda cfg: None)
    cfg = config_with(crop_sets_per_volume=3, local_window={"dir": str(tmp_path / "window"), "chunks": 4})
    sampler = make_local_window_sampler(cfg, make_pretrain_dataset(cfg), seed=0)
    assert sampler._samples_per_draw == 3
