"""Per-worker random state seeding for MONAI transforms in a PyTorch DataLoader.

Each MONAI Randomizable transform keeps its own ``numpy.random.RandomState``.
Those generators are constructed in the parent process, so forked workers inherit
identical RNG states (PyTorch only reseeds ``random``, ``torch``, and global numpy).
Without reseeding each transform per worker, every DataLoader worker replays the
exact same sequence of crops, flips, and intensity augmentations.
"""

from __future__ import annotations

import types
from typing import Any, List, Set

import numpy as np
import torch
from torch.utils.data import Dataset


_LEAF_TYPES = (
    str,
    bytes,
    int,
    float,
    complex,
    type(None),
    type,
    types.ModuleType,
    np.ndarray,
    np.generic,
    np.random.RandomState,
    torch.Tensor,
    torch.nn.Module,
    Dataset,
)


def _collect_randomizables(obj: Any, found: List[Any], seen: Set[int]) -> None:
    """Post-order walk collecting every object exposing ``set_random_state``."""
    if isinstance(obj, _LEAF_TYPES) or id(obj) in seen:
        return
    seen.add(id(obj))

    if isinstance(obj, dict):
        children = list(obj.values())
    elif isinstance(obj, (list, tuple, set, frozenset)):
        children = list(obj)
    else:
        attrs = getattr(obj, "__dict__", None)
        children = list(attrs.values()) if isinstance(attrs, dict) else []

    for child in children:
        _collect_randomizables(child, found, seen)

    if callable(getattr(obj, "set_random_state", None)):
        found.append(obj)


def seed_transforms(root: Any, seed: int) -> int:
    """Assign each reachable randomizable transform a distinct state derived from ``seed``.

    Walks plain objects, lists, tuples, dicts, and torchvision ``Compose`` containers
    that MONAI's own ``Compose.set_random_state`` does not descend into.

    Returns:
        Number of reseeded transform objects.
    """
    found: List[Any] = []
    _collect_randomizables(root, found, set())
    if not found:
        return 0

    seeds = np.random.default_rng(seed).choice(2**32, size=len(found), replace=False)
    # Seed parents before children: MONAI Compose.set_random_state overwrites its
    # direct children's states, so visiting children afterward keeps every leaf distinct.
    for obj, obj_seed in zip(reversed(found), seeds):
        obj.set_random_state(seed=int(obj_seed))
    return len(found)


def _extract_transform_roots(dataset: Any) -> List[Any]:
    """Return transform roots from ``dataset`` and any dataset wrappers without scanning samples."""
    roots: List[Any] = []
    pending = [dataset]
    seen: Set[int] = set()
    while pending:
        cur = pending.pop()
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        roots.append(getattr(cur, "transform", None))
        wrapped = [getattr(cur, "_dataset", None), getattr(cur, "dataset", None)]
        concat_list = getattr(cur, "datasets", None)
        if isinstance(concat_list, (list, tuple)):
            wrapped.extend(concat_list)
        pending.extend(d for d in wrapped if isinstance(d, Dataset))
    return roots


def seed_worker_transforms(worker_id: int) -> None:
    """Reseed all MONAI transforms owned by the current DataLoader worker's dataset."""
    info = torch.utils.data.get_worker_info()
    if info is None:
        return
    seed_transforms(_extract_transform_roots(info.dataset), info.seed)
