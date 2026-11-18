"""Notebook 05: stylised blackjack bet sizing."""

import numpy as np
import pytest

from kelly_ergodicity.blackjack import (
    HAND_VARIANCE,
    edge,
    growth_per_round,
    kelly_bet,
    simulate_bankroll,
    simulate_true_counts,
)


@pytest.fixture(scope="module")
def counts():
    return simulate_true_counts(n_shoes=2_000, seed=1)


def test_true_count_is_centred(counts):
    # A full shoe has a running count of 0, so the true count is centred around 0
    assert abs(counts.mean()) < 0.05
    assert abs(np.median(counts)) < 0.01


def test_rounds_per_shoe(counts):
    # 6 decks, 75% penetration, ~5 cards per round -> ~47 rounds per shoe
    assert len(counts) / 2_000 == pytest.approx(234 / 5, rel=0.05)


def test_kelly_bet_is_edge_over_variance():
    assert kelly_bet(3) == pytest.approx(0.01 / HAND_VARIANCE)
    assert kelly_bet(-2) == 0.0
    assert edge(1) == pytest.approx(0.0)


def test_unconstrained_bets_reach_the_benchmark(counts):
    # With a very large bankroll and wonging, bets equal Kelly at every positive count
    benchmark = np.mean(kelly_bet(counts) * edge(counts) - 0.5 * kelly_bet(counts) ** 2 * HAND_VARIANCE)
    assert growth_per_round(counts, 1e7, wong_out=True)["growth"] == pytest.approx(benchmark, rel=1e-6)


def test_bankroll_simulation_matches_growth(counts):
    rounds = counts[:30_000]
    g = growth_per_round(rounds, 1_000)
    log_w = simulate_bankroll(rounds, 1_000, n_paths=2_000, seed=2)
    se = np.sqrt(g["variance"] * len(rounds) / 2_000)
    assert np.median(log_w) == pytest.approx(g["growth"] * len(rounds), abs=4 * se)
