"""Notebooks 03-04: continuous-time Kelly and Kelly with an estimated edge."""

import numpy as np
import pytest

from kelly_ergodicity import (
    breakeven_years,
    estimate_mu,
    expected_growth_estimated,
    fractional_kelly,
    growth_rate_continuous,
    growth_share_misestimated,
    kelly_leverage,
    optimal_shrinkage,
    prob_below_within,
    prob_ever_below,
    realised_growth,
    simulate_leveraged,
)

MU, SIGMA = 0.05, 0.20
SR = MU / SIGMA


# --- Closed form ---

def test_kelly_leverage_and_max_growth():
    f_star = kelly_leverage(MU, SIGMA)
    assert f_star == pytest.approx(1.25)
    assert growth_rate_continuous(f_star, MU, SIGMA) == pytest.approx(SR**2 / 2)
    assert growth_rate_continuous(2 * f_star, MU, SIGMA) == pytest.approx(0.0)


def test_fractional_kelly():
    half = fractional_kelly(0.5, SR)
    assert half["growth_share"] == pytest.approx(0.75)
    assert half["volatility"] == pytest.approx(SR / 2)
    assert half["growth"] == pytest.approx(growth_rate_continuous(0.5 * 1.25, MU, SIGMA))


def test_drawdown_probabilities():
    assert prob_ever_below(0.5, 1.0) == pytest.approx(0.5)
    assert prob_ever_below(0.5, 0.5) == pytest.approx(0.125)
    # Finite horizon converges to the infinite-horizon value
    assert prob_below_within(0.5, 1.0, SR, 1e6) == pytest.approx(0.5, abs=1e-6)


def test_misestimation_share():
    assert growth_share_misestimated(0.2) == pytest.approx(0.96)
    assert growth_share_misestimated(-0.5) == pytest.approx(0.75)
    assert growth_share_misestimated(1.0) == pytest.approx(0.0)


def test_estimation_formulas():
    assert breakeven_years(SR) == pytest.approx(16)
    assert expected_growth_estimated(1.0, SR, 16) == pytest.approx(0.0)
    assert optimal_shrinkage(SR, 16) == pytest.approx(0.5)
    # c* maximises expected growth
    grid = np.linspace(0, 1.5, 15_001)
    best = grid[np.argmax(expected_growth_estimated(grid, SR, 10))]
    assert best == pytest.approx(optimal_shrinkage(SR, 10), abs=1e-4)


# --- Simulation vs. theory ---

def test_daily_rebalancing_matches_continuous_growth():
    final, _ = simulate_leveraged(1.25, MU, SIGMA, years=30, n_paths=10_000, seed=1)
    assert np.median(final) / 30 == pytest.approx(SR**2 / 2, abs=0.003)


def test_drawdown_probability_by_simulation():
    _, running_min = simulate_leveraged(1.25, MU, SIGMA, years=30, n_paths=10_000, seed=2)
    simulated = (running_min <= np.log(0.5)).mean()
    # Daily monitoring misses some crossings, so allow a small downward bias
    assert simulated == pytest.approx(float(prob_below_within(0.5, 1.0, SR, 30)), abs=0.02)


def test_estimated_kelly_growth_by_simulation():
    years = 10
    mu_hat = estimate_mu(MU, SIGMA, years, n_samples=20_000, seed=3)
    assert mu_hat.std() == pytest.approx(SIGMA / np.sqrt(years), rel=0.03)
    for c in [1.0, 0.5, float(optimal_shrinkage(SR, years))]:
        simulated = realised_growth(mu_hat, MU, SIGMA, c).mean()
        assert simulated == pytest.approx(float(expected_growth_estimated(c, SR, years)), abs=0.0015)
