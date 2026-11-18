"""Kelly sizing for a continuously rebalanced position in a stock following geometric Brownian motion.

Notation (used in notebooks 03 and 04):
    mu      expected excess return of the stock over cash, per year
    sigma   volatility of the stock, per year
    f       leverage: fraction of wealth held in the stock (f > 1 = borrowing)
    sharpe  mu / sigma
    c       fractional Kelly multiplier, f = c * f*
All growth rates are given per year and in excess of the cash rate.
"""

from __future__ import annotations
import numpy as np
from scipy.stats import norm


def growth_rate_continuous(f, mu: float, sigma: float):
    """Long-run growth rate g(f) = f mu - f^2 sigma^2 / 2."""
    f = np.asarray(f, dtype=float)
    return f * mu - 0.5 * f**2 * sigma**2


def kelly_leverage(mu: float, sigma: float) -> float:
    """Growth-optimal leverage f* = mu / sigma^2."""
    return mu / sigma**2


def fractional_kelly(c, sharpe: float) -> dict:
    """Growth, the share of maximum growth and volatility when holding c times the Kelly leverage."""
    c = np.asarray(c, dtype=float)
    return {
        "growth": (c - 0.5 * c**2) * sharpe**2,
        "growth_share": c * (2 - c),
        "volatility": c * sharpe,
    }


def prob_ever_below(x, c):
    """Probability that wealth ever falls to x times its current value (infinite horizon), x^(2/c - 1)."""
    x = np.asarray(x, dtype=float)
    c = np.asarray(c, dtype=float)
    return np.where(c < 2, x ** (2 / c - 1), 1.0)


def prob_below_within(x, c, sharpe: float, years):
    """Probability that wealth falls to x times its starting value within "years" (first passage of a drifted BM)."""
    x, c, years = (np.asarray(v, dtype=float) for v in (x, c, years))
    m = (c - 0.5 * c**2) * sharpe**2       # drift of log wealth
    s = c * sharpe                         # volatility of log wealth
    a = -np.log(x)                         # distance to the barrier in log terms
    root = s * np.sqrt(years)             
    return norm.cdf((-a - m * years) / root) + np.exp(-2 * m * a / s**2) * norm.cdf((-a + m * years) / root)


def simulate_leveraged(
    f: float,
    mu: float,
    sigma: float,
    years: int,
    n_paths: int,
    steps_per_year: int = 252,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a position rebalanced to leverage f at every step.

    The stock follows exact GBM steps and the portfolio is rebalanced daily (discrete,
    not continuous). Returns the final and minimum log wealth along each path,
    both relative to a start of 1.
    """
    rng = np.random.default_rng(seed)
    dt = 1.0 / steps_per_year
    log_w = np.zeros(n_paths)
    running_min = np.zeros(n_paths)

    # One year per block keeps memory at (steps_per_year, n_paths)
    for _ in range(years):
        z = rng.standard_normal((steps_per_year, n_paths))
        stock_ret = np.expm1((mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z)
        path = log_w + np.cumsum(np.log1p(f * stock_ret), axis=0)
        np.minimum(running_min, path.min(axis=0), out=running_min)
        log_w = path[-1]
    return log_w, running_min
