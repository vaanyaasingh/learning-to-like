import numpy as np
import pandas as pd

from tests.fixtures import SyntheticData, make_synthetic

SCREEN_COLS = ["screen_id", "image_path", "prompt", "source"]
JUDGMENT_COLS = [
    "judgment_id",
    "designer_id",
    "pair_id",
    "screen_a",
    "screen_b",
    "choice",
    "strength",
    "rationale",
]
DESIGNER_COLS = ["designer_id", "split", "n_judgments"]


def test_schema_matches_prd(synthetic: SyntheticData):
    assert list(synthetic.screens.columns) == SCREEN_COLS
    assert list(synthetic.judgments.columns) == JUDGMENT_COLS
    assert list(synthetic.designers.columns) == DESIGNER_COLS


def test_sizes(synthetic: SyntheticData):
    assert len(synthetic.designers) == 6
    assert len(synthetic.screens) == 50
    assert synthetic.embeddings.shape == (50, 32)
    assert synthetic.tastes.shape == (6, 32)
    assert synthetic.designers["n_judgments"].sum() == len(synthetic.judgments)


def test_references_and_values_valid(synthetic: SyntheticData):
    j = synthetic.judgments
    ids = set(synthetic.screens["screen_id"])
    assert j["screen_a"].isin(ids).all() and j["screen_b"].isin(ids).all()
    assert (j["screen_a"] != j["screen_b"]).all()
    assert set(j["choice"].unique()) <= {0, 1}
    assert j["strength"].between(1, 4).all()
    assert j["judgment_id"].is_unique


def test_embeddings_normalised(synthetic: SyntheticData):
    np.testing.assert_allclose(np.linalg.norm(synthetic.embeddings, axis=1), 1.0, atol=1e-5)


def test_labels_follow_hidden_taste(synthetic: SyntheticData):
    """The noiseless hidden-taste prediction should agree with most labels."""
    idx = {s: i for i, s in enumerate(synthetic.screens["screen_id"])}
    j = synthetic.judgments
    d = j["designer_id"].str[1:].astype(int).to_numpy()
    a = j["screen_a"].map(idx).to_numpy()
    b = j["screen_b"].map(idx).to_numpy()
    e = synthetic.embeddings
    gap = ((e[a] - e[b]) * synthetic.tastes[d]).sum(axis=1)
    agreement = ((gap > 0).astype(int) == j["choice"].to_numpy()).mean()
    assert agreement > 0.75


def test_designers_differ(synthetic: SyntheticData):
    """Tastes are not identical, so per-user models have something to learn."""
    t = synthetic.tastes / np.linalg.norm(synthetic.tastes, axis=1, keepdims=True)
    cos = t @ t.T
    assert cos[~np.eye(len(cos), dtype=bool)].max() < 0.95


def test_deterministic_by_seed():
    a, b = make_synthetic(seed=3), make_synthetic(seed=3)
    pd.testing.assert_frame_equal(a.judgments, b.judgments)
    np.testing.assert_array_equal(a.embeddings, b.embeddings)
    assert not make_synthetic(seed=4).judgments.equals(a.judgments)
