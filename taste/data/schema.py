"""Normalised data schema (docs/PRD.md section 6), validation and strength weights.

Every source (DesignPref, own study, synthetic) is converted into these three tables.
Downstream code reads only these tables, never a raw release.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

SCREEN_COLUMNS = ["screen_id", "image_path", "prompt", "source"]
JUDGMENT_COLUMNS = [
    "judgment_id",
    "designer_id",
    "pair_id",
    "screen_a",
    "screen_b",
    "choice",
    "strength",
    "rationale",
]
OPTIONAL_JUDGMENT_COLUMNS = ["timestamp"]
DESIGNER_COLUMNS = ["designer_id", "split", "n_judgments"]
SPLITS = {"train", "val", "test", "unassigned"}

DEFAULT_STRENGTH_WEIGHTS: dict[int, float] = {1: 0.25, 2: 0.5, 3: 0.75, 4: 1.0}


class SchemaError(ValueError):
    """Raised when tables do not match the normalised schema."""


@dataclass(frozen=True)
class Dataset:
    """The three normalised tables."""

    screens: pd.DataFrame
    judgments: pd.DataFrame
    designers: pd.DataFrame


def strength_to_weight(
    strength: pd.Series | np.ndarray, mapping: Mapping[int, float] | None = None
) -> np.ndarray:
    """Map preference strength levels to confidence weights.

    Args:
        strength: (n,) integer strength levels.
        mapping: level -> weight; defaults to 1→0.25, 2→0.5, 3→0.75, 4→1.0.

    Returns:
        (n,) float32 weights.

    Raises:
        SchemaError: if a level has no weight in ``mapping``.
    """
    mapping = DEFAULT_STRENGTH_WEIGHTS if mapping is None else mapping
    levels = np.asarray(strength).astype(int)
    unknown = set(np.unique(levels)) - set(mapping)
    if unknown:
        raise SchemaError(f"strength levels without a weight: {sorted(unknown)}")
    return np.array([mapping[s] for s in levels], dtype=np.float32)


def make_pair_id(screen_a: pd.Series, screen_b: pd.Series) -> pd.Series:
    """Order-independent pair id, so (a, b) and (b, a) share one id."""
    lo = np.where(screen_a < screen_b, screen_a, screen_b)
    hi = np.where(screen_a < screen_b, screen_b, screen_a)
    return pd.Series(lo, index=screen_a.index) + "__" + pd.Series(hi, index=screen_a.index)


def _require_columns(df: pd.DataFrame, cols: list[str], name: str) -> list[str]:
    missing = [c for c in cols if c not in df.columns]
    return [f"{name}: missing columns {missing}"] if missing else []


def _judgment_errors(j: pd.DataFrame, screen_ids: set[str]) -> list[str]:
    errors = []
    if not j["judgment_id"].is_unique:
        errors.append("judgments: judgment_id not unique")
    bad_refs = ~j["screen_a"].isin(screen_ids) | ~j["screen_b"].isin(screen_ids)
    if bad_refs.any():
        errors.append(f"judgments: {int(bad_refs.sum())} rows reference unknown screens")
    if (j["screen_a"] == j["screen_b"]).any():
        errors.append("judgments: rows comparing a screen with itself")
    if not j["choice"].isin([0, 1]).all():
        errors.append("judgments: choice must be 0 or 1")
    if not j["strength"].between(1, 4).all():
        errors.append("judgments: strength must be in 1..4")
    if j["rationale"].isna().any():
        errors.append("judgments: rationale must be a string (use '' when empty)")
    return errors


def validate(data: Dataset) -> None:
    """Check the three tables against the schema.

    Raises:
        SchemaError: listing every problem found.
    """
    errors = (
        _require_columns(data.screens, SCREEN_COLUMNS, "screens")
        + _require_columns(data.judgments, JUDGMENT_COLUMNS, "judgments")
        + _require_columns(data.designers, DESIGNER_COLUMNS, "designers")
    )
    if errors:
        raise SchemaError("; ".join(errors))
    if not data.screens["screen_id"].is_unique:
        errors.append("screens: screen_id not unique")
    errors += _judgment_errors(data.judgments, set(data.screens["screen_id"]))
    if not data.designers["split"].isin(SPLITS).all():
        errors.append(f"designers: split must be one of {sorted(SPLITS)}")
    if set(data.designers["designer_id"]) != set(data.judgments["designer_id"]):
        errors.append("designers: ids do not match judgments.designer_id")
    if errors:
        raise SchemaError("; ".join(errors))
