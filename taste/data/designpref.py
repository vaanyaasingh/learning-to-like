"""Adapter from a raw DesignPref-style release to the normalised schema.

The real release format is not known yet (see docs/data_notes.md). The adapter takes
raw tables plus a ``RawFormat`` describing column names and how the choice is encoded,
so a format change is a config change here and never touches downstream code.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel

from taste.data.schema import (
    DESIGNER_COLUMNS,
    JUDGMENT_COLUMNS,
    OPTIONAL_JUDGMENT_COLUMNS,
    SCREEN_COLUMNS,
    Dataset,
    make_pair_id,
    validate,
)

log = logging.getLogger(__name__)

TABLES = ("screens", "judgments", "designers")


class RawFormat(BaseModel):
    """How a raw release names and encodes things.

    ``screen_columns`` / ``judgment_columns`` map raw column name -> schema name.
    ``choice_values`` maps raw choice values (lower-cased if strings) -> 1 (A), 0 (B)
    or None (tie, dropped).
    """

    screen_columns: dict[str, str] = {}
    judgment_columns: dict[str, str] = {}
    choice_values: dict[str, int | None] = {
        "a": 1, "b": 0, "1": 1, "0": 0, "tie": None, "equal": None, "none": None,
    }  # fmt: skip
    default_strength: int = 4  # used when the release has no strength (weight 1.0)
    source: str = "designpref"


@dataclass(frozen=True)
class NormaliseReport:
    """Counts of what the adapter changed or dropped, for docs/data_notes.md."""

    n_raw: int
    n_ties: int
    n_self_pairs: int
    n_missing_screens: int
    n_unknown_choice: int
    n_flipped: int
    n_kept: int
    has_strength: bool
    has_rationale: bool


def encode_choice(raw: pd.Series, values: dict[str, int | None]) -> pd.Series:
    """Map raw choice values to 1 / 0 / NaN (tie); unknown values become -1."""
    keys = raw.astype(str).str.strip().str.lower()
    mapped = keys.map(lambda k: values.get(k, -1))
    return mapped.astype("float")


def randomise_ab(judgments: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, int]:
    """Swap A/B on a random half of rows and flip ``choice``, so position carries no signal.

    The preferred screen stays the same on every row.
    """
    j = judgments.copy()
    flip = rng.random(len(j)) < 0.5
    j.loc[flip, ["screen_a", "screen_b"]] = j.loc[flip, ["screen_b", "screen_a"]].to_numpy()
    j.loc[flip, "choice"] = 1 - j.loc[flip, "choice"]
    return j, int(flip.sum())


def build_designers(judgments: pd.DataFrame) -> pd.DataFrame:
    """One row per designer with judgment counts; splits are assigned later per fold."""
    counts = judgments.groupby("designer_id").size().rename("n_judgments").reset_index()
    return counts.assign(split="unassigned")[DESIGNER_COLUMNS]


def normalise_screens(raw: pd.DataFrame, fmt: RawFormat) -> pd.DataFrame:
    """Rename screen columns and fill optional ones."""
    s = raw.rename(columns=fmt.screen_columns).copy()
    s["screen_id"] = s["screen_id"].astype(str)
    for col, default in (("image_path", ""), ("prompt", "")):
        s[col] = s[col].fillna(default).astype(str) if col in s else default
    s["source"] = fmt.source
    return s[SCREEN_COLUMNS].reset_index(drop=True)


def _fill_judgment_fields(j: pd.DataFrame, fmt: RawFormat) -> tuple[pd.DataFrame, bool, bool]:
    has_strength = "strength" in j and j["strength"].notna().any()
    if has_strength:
        j["strength"] = j["strength"].fillna(fmt.default_strength)
    else:
        j["strength"] = fmt.default_strength
    j["strength"] = j["strength"].astype(int)
    rationale = j["rationale"] if "rationale" in j else pd.Series("", index=j.index)
    j["rationale"] = rationale.fillna("").astype(str).str.strip()
    has_rationale = j["rationale"].ne("").any()
    if "judgment_id" not in j:
        j["judgment_id"] = [f"j{i:06d}" for i in range(len(j))]
    if "pair_id" not in j:
        j["pair_id"] = make_pair_id(j["screen_a"], j["screen_b"])
    return j, bool(has_strength), bool(has_rationale)


def normalise_judgments(
    raw: pd.DataFrame, screen_ids: set[str], fmt: RawFormat, rng: np.random.Generator
) -> tuple[pd.DataFrame, NormaliseReport]:
    """Rename, encode choice, drop invalid rows (counted), fill optional fields, randomise A/B."""
    j = raw.rename(columns=fmt.judgment_columns).copy()
    for col in ("designer_id", "screen_a", "screen_b"):
        j[col] = j[col].astype(str)
    j["choice"] = encode_choice(j["choice"], fmt.choice_values)
    # Drop reasons are checked in this order; each row is counted under its first reason.
    ties = j["choice"].isna()
    unknown = j["choice"].eq(-1)
    self_pair = (j["screen_a"] == j["screen_b"]) & ~(ties | unknown)
    missing = ~j["screen_a"].isin(screen_ids) | ~j["screen_b"].isin(screen_ids)
    missing &= ~(ties | unknown | self_pair)
    keep = ~(ties | unknown | self_pair | missing)
    j = j[keep].copy()
    j["choice"] = j["choice"].astype(int)
    j, has_strength, has_rationale = _fill_judgment_fields(j, fmt)
    j, n_flipped = randomise_ab(j, rng)
    cols = JUDGMENT_COLUMNS + [c for c in OPTIONAL_JUDGMENT_COLUMNS if c in j]
    report = NormaliseReport(
        n_raw=len(raw), n_ties=int(ties.sum()), n_self_pairs=int(self_pair.sum()),
        n_missing_screens=int(missing.sum()),
        n_unknown_choice=int(unknown.sum()), n_flipped=n_flipped, n_kept=len(j),
        has_strength=has_strength, has_rationale=has_rationale,
    )  # fmt: skip
    return j[cols].reset_index(drop=True), report


def normalise(
    screens_raw: pd.DataFrame,
    judgments_raw: pd.DataFrame,
    fmt: RawFormat | None = None,
    seed: int = 0,
) -> tuple[Dataset, NormaliseReport]:
    """Convert raw screens + judgments into a validated ``Dataset``.

    Every dropped row is counted in the report and logged; nothing is dropped silently.
    """
    fmt = fmt or RawFormat()
    rng = np.random.default_rng(seed)
    screens = normalise_screens(screens_raw, fmt)
    judgments, report = normalise_judgments(judgments_raw, set(screens["screen_id"]), fmt, rng)
    data = Dataset(screens, judgments, build_designers(judgments))
    validate(data)
    log.info("normalised %s", report)
    if report.n_unknown_choice:
        log.warning("%d judgments had unknown choice values", report.n_unknown_choice)
    return data, report


def save(data: Dataset, out_dir: Path) -> None:
    """Write the three tables as Parquet into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in TABLES:
        getattr(data, name).to_parquet(out_dir / f"{name}.parquet", index=False)


def load(in_dir: Path) -> Dataset:
    """Read and validate the three Parquet tables from ``in_dir``."""
    data = Dataset(*(pd.read_parquet(in_dir / f"{name}.parquet") for name in TABLES))
    validate(data)
    return data
