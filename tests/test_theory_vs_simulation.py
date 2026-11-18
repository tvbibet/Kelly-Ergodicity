"""Closed-form results checked against each other and against simulation."""

import numpy as np
import pytest

from kelly_ergodicity import (
    approx_kelly_fraction,
    breakeven_fraction,
    ensemble_factor,
    ensemble_log_mean,
    growth_rate,
    kelly_fraction,
    prob_ahead,
    share_ahead,
    simulate_log_wealth,
    time_average_factor,
)

GAME = dict(gain=0.5, loss=0.4, p=0.5)


# --- Closed form: the +50% / -40% coin ---

def test_ensemble_and_time_average():
    assert ensemble_factor(**GAME) == pytest.approx(1.05)
    assert time_average_factor(**GAME) == pytest.approx(np.sqrt(0.9))


def test_kelly_fraction_and_breakeven():
    assert kelly_fraction(**GAME) == pytest.approx(0.25)
    assert breakeven_fraction(**GAME) == pytest.approx(0.5)


def test_kelly_is_the_maximum():
    grid = np.linspace(0.0, 2.4, 24_001)
    g = growth_rate(grid, **GAME)
    assert grid[np.argmax(g)] == pytest.approx(kelly_fraction(**GAME), abs=1e-4)


def test_classic_betting_formula():
    # Lose the whole stake (loss = 1) at odds b: f* = p - q / b
    p, b = 0.6, 1.0
    assert kelly_fraction(gain=b, loss=1.0, p=p) == pytest.approx(p - (1 - p) / b)


def test_no_edge_means_no_bet():
    assert kelly_fraction(gain=0.5, loss=0.5, p=0.5) == pytest.approx(0.0)
    assert breakeven_fraction(gain=0.5, loss=0.5, p=0.5) is None


def test_quadratic_approximation_is_close():
    assert approx_kelly_fraction(**GAME) == pytest.approx(kelly_fraction(**GAME), abs=0.01)


# --- Simulation vs. theory ---

@pytest.fixture(scope="module")
def paths():
    return simulate_log_wealth(n_players=20_000, n_rounds=200, seed=1, **GAME)


def test_median_growth_matches_time_average(paths):
    n_rounds = paths.shape[0] - 1
    per_round = np.median(paths[-1]) / n_rounds
    assert per_round == pytest.approx(float(growth_rate(1.0, **GAME)), abs=0.005)


def test_share_ahead_matches_binomial(paths):
    rounds = np.array([10, 50, 100, 200])
    simulated = share_ahead(paths)[rounds]
    exact = prob_ahead(rounds, **GAME)
    np.testing.assert_allclose(simulated, exact, atol=0.015)


def test_ensemble_mean_matches_over_short_horizon(paths):
    # Over few rounds the sample mean still tracks 1.05^t
    t = 10
    assert ensemble_log_mean(paths)[t] == pytest.approx(t * np.log(1.05), abs=0.05)


def test_fractional_stake_simulation():
    paths = simulate_log_wealth(n_players=20_000, n_rounds=400, fraction=0.25, seed=2, **GAME)
    per_round = np.median(paths[-1]) / 400
    assert per_round == pytest.approx(float(growth_rate(0.25, **GAME)), abs=0.002)


def test_ties_at_breakeven_count_as_not_ahead():
    # f = 0.5: one win and one loss give 1.25 * 0.8 = 1 exactly, so only WW is ahead
    assert prob_ahead(2, fraction=0.5, **GAME) == pytest.approx(0.25)
    paths = simulate_log_wealth(n_players=40_000, n_rounds=2, fraction=0.5, seed=3, **GAME)
    assert share_ahead(paths)[2] == pytest.approx(0.25, abs=0.01)


def test_invalid_fraction_raises():
    with pytest.raises(ValueError):
        simulate_log_wealth(10, 10, fraction=2.5, **GAME)
