"""Designer-level k-fold splits (docs/PRD.md section 6).

Each fold holds out a group of test designers; from the rest, ``n_val`` designers are
held out for validation. A designer never appears in two splits of the same fold.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Fold:
    """Designer ids per split for one fold."""

    index: int
    train: tuple[str, ...]
    val: tuple[str, ...]
    test: tuple[str, ...]

    def split_of(self, designer_id: str) -> str:
        """Return "train", "val" or "test" for a designer in this fold."""
        for name in ("train", "val", "test"):
            if designer_id in getattr(self, name):
                return name
        raise KeyError(designer_id)


def check_disjoint(fold: Fold) -> None:
    """Assert no designer is in two splits; this guards against test leakage."""
    tr, va, te = set(fold.train), set(fold.val), set(fold.test)
    assert not (tr & va or tr & te or va & te), f"fold {fold.index}: designer in two splits"


def make_folds(
    designer_ids: Sequence[str], n_folds: int = 5, n_val: int = 3, seed: int = 0
) -> list[Fold]:
    """Split designers into ``n_folds`` disjoint test groups, each with its own val set.

    With 20 designers and the defaults: 4 test, 3 val, 13 train per fold.

    Raises:
        ValueError: if a fold would have no training designers.
    """
    ids = np.array(sorted(set(designer_ids)))
    if len(ids) < n_folds:
        raise ValueError(f"{len(ids)} designers is fewer than {n_folds} folds")
    rng = np.random.default_rng(seed)
    test_groups = np.array_split(rng.permutation(ids), n_folds)
    folds = []
    for i, test in enumerate(test_groups):
        rest = rng.permutation(np.setdiff1d(ids, test))
        val, train = rest[:n_val], rest[n_val:]
        if len(train) == 0:
            raise ValueError(f"fold {i}: no training designers left (n_val={n_val})")
        fold = Fold(i, tuple(sorted(train)), tuple(sorted(val)), tuple(sorted(test)))
        check_disjoint(fold)
        folds.append(fold)
    return folds


def assign_split(designers: pd.DataFrame, fold: Fold) -> pd.DataFrame:
    """Return a copy of the designers table with ``split`` set for this fold."""
    out = designers.copy()
    out["split"] = out["designer_id"].map(fold.split_of)
    return out
