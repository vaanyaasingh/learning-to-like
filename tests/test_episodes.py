import numpy as np
import pytest

from taste.data.episodes import episode_rng, eval_episodes, sample_episode
from tests.fixtures import SyntheticData


@pytest.mark.parametrize("k", [0, 2, 4, 8, 16])
def test_support_and_query_never_share_a_pair(synthetic: SyntheticData, k: int):
    ep = sample_episode(synthetic.judgments, "d0", k, np.random.default_rng(0))
    assert ep.support["pair_id"].nunique() == k
    assert not set(ep.support["pair_id"]) & set(ep.query["pair_id"])
    own = synthetic.judgments["designer_id"] == "d0"
    assert len(ep.support) + len(ep.query) == own.sum()
    assert set(ep.support["designer_id"]) <= {"d0"} and set(ep.query["designer_id"]) == {"d0"}


def test_query_cap(synthetic: SyntheticData):
    ep = sample_episode(synthetic.judgments, "d1", 4, np.random.default_rng(0), max_query=64)
    assert len(ep.query) == 64


def test_k_too_large_raises(synthetic: SyntheticData):
    with pytest.raises(ValueError):
        sample_episode(synthetic.judgments, "d0", 10_000, np.random.default_rng(0))


def test_episode_rng_is_deterministic_and_distinct():
    a = episode_rng(0, "d3", 8, 1).random(3)
    np.testing.assert_array_equal(a, episode_rng(0, "d3", 8, 1).random(3))
    assert not np.array_equal(a, episode_rng(0, "d3", 8, 2).random(3))


def test_eval_protocol_counts(synthetic: SyntheticData):
    eps = list(eval_episodes(synthetic.judgments, ["d0", "d1"], ks=(0, 8), n_draws=3))
    assert len(eps) == 2 * 2 * 3
    draws_k8 = [tuple(sorted(ep.support["pair_id"])) for _, ep in eps if ep.k == 8]
    assert len(set(draws_k8)) == len(draws_k8)  # different draws give different supports
