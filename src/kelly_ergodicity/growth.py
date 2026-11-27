"""
Closed-form results for the repeated binary bet.

Notation (used everywhere):
    p        probability of a win
    gain     relative gain of the stake on a win  (e.g. 0.5 for +50%)
    loss     relative loss of the stake on a loss (e.g. 0.4 for -40%)
    fraction share of current wealth put at stake each round (f)
"""

from __future__ import annotations
import numpy as np
from scipy.optimize import brentq
from scipy.stats import binom


def ensemble_factor(gain: float, loss: float, p: float, fraction: float = 1.0) -> float:
    """Expected wealth multiplier per round, E[W_{t+1} / W_t]."""
    return 1.0 + fraction * (p * gain - (1 - p) * loss)


def growth_rate(fraction, gain: float, loss: float, p: float):
    """Expected log growth per round, g(f) = p ln(1 + f gain) + (1 - p) ln(1 - f loss)."""
    f = np.asarray(fraction, dtype=float)
    return p * np.log1p(f * gain) + (1 - p) * np.log1p(-f * loss)


def time_average_factor(gain: float, loss: float, p: float, fraction: float = 1.0) -> float:
    """Multiplier per round experienced by a typical player over a long horizon, exp(g(f))."""
    return float(np.exp(growth_rate(fraction, gain, loss, p)))


def kelly_fraction(gain: float, loss: float, p: float) -> float:
    """Growth-optimal stake f* = p / loss - (1 - p) / gain (from g'(f) = 0)."""
    return p / loss - (1 - p) / gain


def breakeven_fraction(gain: float, loss: float, p: float) -> float | None:
    """Stake above which long-run growth turns negative (second root of g). None if f* <= 0."""
    f_star = kelly_fraction(gain, loss, p)
    if f_star <= 0:
        return None
    upper = (1 - 1e-12) / loss
    return float(brentq(lambda f: growth_rate(f, gain, loss, p), f_star, upper))


def approx_growth_rate(fraction, gain: float, loss: float, p: float):
    """Second-order Taylor approximation g(f) ~ f mu - f^2 m2 / 2 (mu, m2: first/second moment of the return)."""
    f = np.asarray(fraction, dtype=float)
    mu = p * gain - (1 - p) * loss
    m2 = p * gain**2 + (1 - p) * loss**2
    return f * mu - 0.5 * f**2 * m2


def approx_kelly_fraction(gain: float, loss: float, p: float) -> float:
    """Maximiser of the quadratic approximation, mu / m2. Preview of f* = mu / sigma^2."""
    mu = p * gain - (1 - p) * loss
    m2 = p * gain**2 + (1 - p) * loss**2
    return mu / m2


def prob_ahead(n_rounds, gain: float, loss: float, p: float, fraction: float = 1.0):
    """
    Exact probability that wealth after n rounds exceeds the starting value.

    With k wins out of n, log wealth is k a + (n - k) b with a = ln(1 + f gain),b = ln(1 - f loss).
    It is positive if k > n (-b) / (a - b), a binomial tail.
    """
    n = np.asarray(n_rounds)
    a = np.log1p(fraction * gain)
    b = np.log1p(-fraction * loss)
    # Tolerance: if g(f) = 0 exactly, k = n/2 leaves wealth at exactly 1 (counted as not ahead)
    k_min = np.floor(n * (-b) / (a - b) + 1e-9) + 1
    return binom.sf(k_min - 1, n, p)
