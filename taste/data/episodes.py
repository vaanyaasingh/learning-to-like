"""Support/query episodes for few-shot adaptation and evaluation (docs/PRD.md sections 6, 8, 9).

An episode for one designer: ``k`` support pairs to adapt on, query pairs to score.
Support and query are split by ``pair_id``, so a pair judged twice by the same
designer can never sit in both.
"""

from __future__ import annotations

import zlib
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Episode:
    """One designer's support and query judgments."""

    designer_id: str
    k: int
    support: pd.DataFrame
    query: pd.DataFrame


def episode_rng(seed: int, designer_id: str, k: int, draw: int) -> np.random.Generator:
    """Deterministic RNG per (seed, designer, k, draw), stable across processes."""
    return np.random.default_rng([seed, zlib.crc32(designer_id.encode()), k, draw])


def sample_episode(
    judgments: pd.DataFrame,
    designer_id: str,
    k: int,
    rng: np.random.Generator,
    max_query: int | None = None,
) -> Episode:
    """Sample k support pairs for a designer; the rest (optionally capped) form the query.

    Args:
        judgments: the full judgments table (filtered to ``designer_id`` here).
        designer_id: whose episode to build.
        k: number of support pairs; 0 gives an empty support set.
        rng: source of randomness, e.g. from ``episode_rng``.
        max_query: cap on query size (e.g. 64 in Reptile training); None keeps all.

    Raises:
        ValueError: if the designer has no more than k distinct pairs.
    """
    own = judgments[judgments["designer_id"] == designer_id]
    pair_ids = own["pair_id"].unique()
    if k >= len(pair_ids):
        raise ValueError(f"{designer_id}: k={k} but only {len(pair_ids)} distinct pairs")
    support_pairs = rng.choice(pair_ids, size=k, replace=False)
    in_support = own["pair_id"].isin(support_pairs)
    support = own[in_support]
    query = own[~in_support]
    if max_query is not None and len(query) > max_query:
        query = query.iloc[rng.choice(len(query), size=max_query, replace=False)]
    return Episode(designer_id, k, support.reset_index(drop=True), query.reset_index(drop=True))


def eval_episodes(
    judgments: pd.DataFrame,
    designer_ids: list[str] | tuple[str, ...],
    ks: tuple[int, ...] = (0, 2, 4, 8, 16),
    n_draws: int = 10,
    seed: int = 0,
) -> Iterator[tuple[int, Episode]]:
    """Yield (draw, episode) for every designer × k × draw, per the evaluation protocol."""
    for designer_id in designer_ids:
        for k in ks:
            for draw in range(n_draws):
                rng = episode_rng(seed, designer_id, k, draw)
                yield draw, sample_episode(judgments, designer_id, k, rng)
