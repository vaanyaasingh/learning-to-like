"""Synthetic DesignPref-shaped dataset for testing logic without real data.

Each designer j has a hidden linear taste w_j (shape (dim,)) built from a shared
component plus an individual one, so designers partly agree (meta-learning has
something to transfer) and partly differ (per-user models should beat a global one).
A judgment on screens (a, b) has utility gap  g = (e_a - e_b) @ w_j + logistic noise,
choice = 1 if g > 0, and strength (1-4) from quartiles of |g|.

Output follows the normalised schema in docs/PRD.md section 6. Run
``python -m tests.fixtures`` for a summary.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

RATIONALE_TEMPLATES = (
    "cleaner use of feature {k}",
    "I like how it handles feature {k}",
    "the other one overdoes feature {k}",
)


@dataclass(frozen=True)
class SyntheticData:
    """A synthetic dataset in the normalised schema plus its ground truth.

    Attributes:
        screens: one row per screen; row i matches ``embeddings[i]``.
        judgments: one row per pairwise judgment.
        designers: one row per designer; ``split`` is "unassigned" (splits.py assigns folds).
        embeddings: (n_screens, dim) float32, L2-normalised.
        tastes: (n_designers, dim) float32, the hidden per-designer taste w_j.
    """

    screens: pd.DataFrame
    judgments: pd.DataFrame
    designers: pd.DataFrame
    embeddings: np.ndarray
    tastes: np.ndarray


def make_embeddings(rng: np.random.Generator, n_screens: int, dim: int) -> np.ndarray:
    """Sample random L2-normalised screen embeddings, shape (n_screens, dim)."""
    e = rng.standard_normal((n_screens, dim)).astype(np.float32)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def make_tastes(
    rng: np.random.Generator, n_designers: int, dim: int, shared_weight: float, scale: float
) -> np.ndarray:
    """Hidden tastes w_j = scale * unit(sqrt(s) * shared + sqrt(1 - s) * individual_j).

    Returns:
        (n_designers, dim) float32; every row has norm ``scale``.
    """
    shared = rng.standard_normal(dim)
    individual = rng.standard_normal((n_designers, dim))
    w = np.sqrt(shared_weight) * shared + np.sqrt(1.0 - shared_weight) * individual
    w = scale * w / np.linalg.norm(w, axis=1, keepdims=True)
    return w.astype(np.float32)


def sample_pairs(rng: np.random.Generator, n_screens: int, n_pairs: int) -> np.ndarray:
    """Sample distinct screen index pairs (a != b), shape (n_pairs, 2)."""
    a = rng.integers(0, n_screens, size=n_pairs)
    b = (a + rng.integers(1, n_screens, size=n_pairs)) % n_screens
    return np.stack([a, b], axis=1)


def label_pairs(
    rng: np.random.Generator, emb: np.ndarray, w: np.ndarray, pairs: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Label pairs for one designer.

    Args:
        emb: (n_screens, dim) embeddings.
        w: (dim,) hidden taste.
        pairs: (n, 2) screen indices.

    Returns:
        choice (n,) int (1 if A preferred), strength (n,) int in 1..4,
        top_feature (n,) int, the dimension contributing most to the gap.
    """
    contrib = (emb[pairs[:, 0]] - emb[pairs[:, 1]]) * w  # (n, dim)
    gap = contrib.sum(axis=1) + rng.logistic(size=len(pairs))
    choice = (gap > 0).astype(int)
    edges = np.quantile(np.abs(gap), [0.25, 0.5, 0.75])
    strength = 1 + np.searchsorted(edges, np.abs(gap))
    top_feature = np.abs(contrib).argmax(axis=1)
    return choice, strength.astype(int), top_feature


def make_rationales(
    rng: np.random.Generator, top_feature: np.ndarray, coverage: float
) -> list[str]:
    """Template rationales naming the top feature; empty for a (1 - coverage) share."""
    out = []
    for k in top_feature:
        if rng.random() < coverage:
            out.append(RATIONALE_TEMPLATES[rng.integers(len(RATIONALE_TEMPLATES))].format(k=k))
        else:
            out.append("")
    return out


def make_synthetic(
    n_designers: int = 6,
    n_screens: int = 50,
    dim: int = 32,
    pairs_per_designer: int = 120,
    shared_weight: float = 0.3,
    taste_scale: float = 8.0,
    rationale_coverage: float = 0.7,
    seed: int = 0,
) -> SyntheticData:
    """Build a full synthetic dataset; same seed gives identical output."""
    rng = np.random.default_rng(seed)
    emb = make_embeddings(rng, n_screens, dim)
    tastes = make_tastes(rng, n_designers, dim, shared_weight, taste_scale)
    screen_ids = [f"s{i:03d}" for i in range(n_screens)]

    rows = []
    for j in range(n_designers):
        pairs = sample_pairs(rng, n_screens, pairs_per_designer)
        choice, strength, top = label_pairs(rng, emb, tastes[j], pairs)
        rationales = make_rationales(rng, top, rationale_coverage)
        for i, (a, b) in enumerate(pairs):
            lo, hi = sorted((a, b))
            rows.append(
                {
                    "judgment_id": f"d{j}_j{i:04d}",
                    "designer_id": f"d{j}",
                    "pair_id": f"p{lo:03d}_{hi:03d}",
                    "screen_a": screen_ids[a],
                    "screen_b": screen_ids[b],
                    "choice": int(choice[i]),
                    "strength": int(strength[i]),
                    "rationale": rationales[i],
                }
            )
    judgments = pd.DataFrame(rows)
    screens = pd.DataFrame(
        {
            "screen_id": screen_ids,
            "image_path": [f"synthetic/{s}.png" for s in screen_ids],
            "prompt": [f"synthetic screen {i}" for i in range(n_screens)],
            "source": "synthetic",
        }
    )
    designers = (
        judgments.groupby("designer_id").size().rename("n_judgments").reset_index()
    ).assign(split="unassigned")[["designer_id", "split", "n_judgments"]]
    return SyntheticData(screens, judgments, designers, emb, tastes)


def summarise(data: SyntheticData) -> str:
    """Human-readable summary: counts, choice balance, strength histogram, rationale coverage."""
    j = data.judgments
    strength = j["strength"].value_counts().sort_index().to_dict()
    cos = data.tastes @ data.tastes.T
    norms = np.linalg.norm(data.tastes, axis=1)
    cos = cos / np.outer(norms, norms)
    off_diag = cos[~np.eye(len(cos), dtype=bool)]
    return "\n".join(
        [
            f"designers: {len(data.designers)}  screens: {len(data.screens)}  "
            f"judgments: {len(j)}  embedding dim: {data.embeddings.shape[1]}",
            f"choice=A share: {j['choice'].mean():.3f}",
            f"strength histogram: {strength}",
            f"rationale coverage: {(j['rationale'] != '').mean():.3f}",
            f"taste cosine between designers: mean {off_diag.mean():.3f}, "
            f"min {off_diag.min():.3f}, max {off_diag.max():.3f}",
        ]
    )


if __name__ == "__main__":
    print(summarise(make_synthetic()))
