# This code is licensed under the CC BY-NC-ND 4.0 license
# found in the LICENSE file in the root directory of this source tree.

"""
Make several training samples from every volume that is loaded (train.crop_sets_per_volume).

A training sample is a set of random crops of one volume: two global crops and the local ones. To make it, a data
loader worker reads the whole cached volume and converts it to float32, and then cuts out and resizes the crops.
For a large volume the first part takes several times longer than the second, and it is the same work for every
sample of that volume.

With train.crop_sets_per_volume = k, a worker draws k independent crop sets from each volume it loads. It still
loads a batch of volumes, and makes k batches from it: batch j holds crop set j of every volume, so every batch
holds as many different volumes as before. The batches are then handed to training one at a time, mixed with the
batches made from other volumes, so that the k uses of a volume are spread over a few iterations.

Per sample, the worker then reads and converts 1/k of a volume. What changes for training is that a volume is
used k times within a short time, instead of once per pass over the data.
"""

import random


class RepeatedAugmentation:
    """
    Applies an augmentation several times to the same input.

    Args:
        augmentation: The random augmentation of one sample.
        count: Number of samples to make.
    Returns (when called):
        The list of the `count` results.
    """

    def __init__(self, augmentation, count):
        self.augmentation = augmentation
        self.count = count

    def __call__(self, image):
        return [self.augmentation(image) for _ in range(self.count)]


def collate_crop_sets(samples_list, collate, count):
    """
    Collates what a data loader worker made of a batch of volumes with RepeatedAugmentation.

    Args:
        samples_list: For every volume, the list of its `count` samples.
        collate: Collate function of one batch.
        count: Number of samples per volume.
    Returns:
        A list of `count` batches. Batch j is made of sample j of every volume.
    """
    return [collate([samples[j] for samples in samples_list]) for j in range(count)]


class OneBatchAtATime:
    """
    Iterates over the batches of a data loader that returns several batches at a time, in mixed order.

    The batches that arrive together are made from the same volumes. As many batches as arrive at a time are kept
    back, and every batch that is handed out is drawn at random from all that are there, so batches of the same
    volumes are mixed with those of the volumes before and after them.

    Args:
        loader: Data loader whose items are lists of batches (collate_crop_sets).
        seed: Seed of the order.
    """

    def __init__(self, loader, seed=0):
        self.loader = loader
        self.seed = seed

    def __iter__(self):
        generator = random.Random(self.seed)
        waiting = []
        for batches in self.loader:
            waiting.extend(batches)
            while len(waiting) > len(batches):
                yield waiting.pop(generator.randrange(len(waiting)))
        while waiting:
            yield waiting.pop(generator.randrange(len(waiting)))
