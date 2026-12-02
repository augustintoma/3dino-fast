# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

from typing import Any, Dict, Tuple

from torch.utils.data import Dataset


class DictDatasetWithIndex(Dataset):
    """Adds the index of each sample to its data dict, so that results can be matched to
    samples after a distributed sampler has split, padded and reordered the dataset."""

    def __init__(self, dataset):
        self._dataset = dataset

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return {**self._dataset[index], "index": index}

    def __len__(self) -> int:
        return len(self._dataset)

    def __getattr__(self, name: str) -> Any:
        # everything else (transform, cache_dir, ...) is the wrapped dataset's
        if name == "_dataset":  # not set yet, as while a worker process unpickles this object
            raise AttributeError(name)
        return getattr(self._dataset, name)


class DictDatasetWithEnumeratedTargets(Dataset):
    def __init__(self, dataset):
        self._dataset = dataset

    def __getitem__(self, index: int) -> Tuple[Any, Tuple[Any, int]]:
        data_dict = self._dataset[index]
        image = data_dict["image"]
        target = data_dict.get("label", None)
        target = index if target is None else target
        return image, (index, target)

    def __len__(self) -> int:
        return len(self._dataset)
