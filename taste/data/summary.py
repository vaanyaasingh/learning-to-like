"""Print a summary of a normalised dataset.

Usage:
    python -m taste.data.summary --synthetic          # synthetic data through the adapter
    python -m taste.data.summary --processed DIR      # Parquet tables written by the adapter
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

from taste.data.designpref import load, normalise
from taste.data.schema import Dataset


def summarise(data: Dataset) -> str:
    """Designers, pairs, per-designer counts, strength histogram and rationale coverage."""
    j = data.judgments
    per_designer = j.groupby("designer_id").size()
    strength = j["strength"].value_counts().sort_index()
    lines = [
        f"designers:        {j['designer_id'].nunique()}",
        f"screens:          {len(data.screens)}",
        f"judgments:        {len(j)}  (distinct pairs: {j['pair_id'].nunique()})",
        f"per designer:     min {per_designer.min()}  median {int(per_designer.median())}  "
        f"max {per_designer.max()}",
        f"choice=A share:   {j['choice'].mean():.3f}",
        "strength:         " + "  ".join(f"{lvl}: {n}" for lvl, n in strength.items()),
        f"rationales:       {(j['rationale'] != '').mean():.1%} of judgments have one",
    ]
    return "\n".join(lines)


def _synthetic_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Synthetic data in raw form (dev only: needs the repo root on sys.path)."""
    try:
        from tests.fixtures import make_synthetic
    except ImportError as err:  # pragma: no cover
        raise SystemExit("--synthetic must be run from the repo root") from err
    s = make_synthetic()
    return s.screens, s.judgments.drop(columns=["judgment_id"])


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--synthetic", action="store_true", help="use synthetic fixtures")
    src.add_argument("--processed", type=Path, help="directory of normalised Parquet tables")
    args = parser.parse_args(argv)

    if args.synthetic:
        data, report = normalise(*_synthetic_raw())
        print(f"source: synthetic\nadapter report: {report}\n")
    else:
        path = args.processed or Path(os.getenv("DATA_DIR", "data")) / "processed"
        if not path.exists():
            sys.exit(f"{path} not found; run the adapter first, or pass --synthetic")
        data = load(path)
        print(f"source: {path}\n")
    print(summarise(data))


if __name__ == "__main__":
    main()
