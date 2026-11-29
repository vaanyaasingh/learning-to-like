from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from taste.data.designpref import RawFormat, load, normalise, randomise_ab, save
from tests.fixtures import SyntheticData


def messy_raw(synthetic: SyntheticData) -> tuple[pd.DataFrame, pd.DataFrame, RawFormat]:
    """A raw release built from synthetic data: renamed columns, A/B letters, bad rows."""
    screens = synthetic.screens.rename(columns={"screen_id": "img"})[["img", "image_path"]]
    j = synthetic.judgments.drop(columns=["judgment_id", "pair_id"]).copy()
    j["choice"] = j["choice"].map({1: "A", 0: "B"})
    j.loc[0, "choice"] = "tie"
    j.loc[1, "choice"] = "maybe"
    j.loc[2, "screen_b"] = j.loc[2, "screen_a"]
    j.loc[3, "screen_b"] = "missing_screen"
    j.loc[4, "rationale"] = None
    j = j.rename(columns={"designer_id": "annotator", "screen_a": "left", "screen_b": "right"})
    fmt = RawFormat(
        screen_columns={"img": "screen_id"},
        judgment_columns={
            "annotator": "designer_id",
            "left": "screen_a",
            "right": "screen_b",
        },
    )
    return screens, j, fmt


def test_adapter_drops_and_counts_bad_rows(synthetic: SyntheticData):
    data, report = normalise(*messy_raw(synthetic))
    assert report.n_raw == len(synthetic.judgments)
    assert (report.n_ties, report.n_unknown_choice) == (1, 1)
    assert (report.n_self_pairs, report.n_missing_screens) == (1, 1)
    assert report.n_kept == report.n_raw - 4 == len(data.judgments)
    assert report.has_strength and report.has_rationale
    assert set(data.designers["split"]) == {"unassigned"}


def test_adapter_fills_missing_strength_and_rationale(synthetic: SyntheticData):
    screens, j, fmt = messy_raw(synthetic)
    data, report = normalise(screens, j.drop(columns=["strength", "rationale"]), fmt)
    assert not report.has_strength and not report.has_rationale
    assert (data.judgments["strength"] == fmt.default_strength).all()
    assert (data.judgments["rationale"] == "").all()


def test_ab_flip_keeps_the_preferred_screen(synthetic: SyntheticData):
    j = synthetic.judgments
    flipped, n = randomise_ab(j, np.random.default_rng(0))
    winner = lambda df: np.where(df["choice"] == 1, df["screen_a"], df["screen_b"])  # noqa: E731
    np.testing.assert_array_equal(winner(j), winner(flipped))
    assert 0.35 < n / len(j) < 0.65


def test_adapter_balances_position(synthetic: SyntheticData):
    raw = synthetic.judgments.copy()
    raw["choice"] = 1  # every raw label says "A"
    data, _ = normalise(synthetic.screens, raw)
    assert 0.4 < data.judgments["choice"].mean() < 0.6


def test_save_load_roundtrip(tmp_path: Path, synthetic: SyntheticData):
    data, _ = normalise(synthetic.screens, synthetic.judgments)
    save(data, tmp_path)
    loaded = load(tmp_path)
    pd.testing.assert_frame_equal(loaded.judgments, data.judgments)


def test_adapter_rejects_unmapped_columns(synthetic: SyntheticData):
    screens, j, _ = messy_raw(synthetic)
    with pytest.raises(KeyError):
        normalise(screens, j)  # default RawFormat does not know "annotator"/"img"
