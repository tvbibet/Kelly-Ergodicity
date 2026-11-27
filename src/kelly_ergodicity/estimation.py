"""
Kelly sizing when the expected return is estimated from a finite sample.

Setting: the true excess return mu is unknown and estimated from T years of data,
mu_hat ~ N(mu, sigma^2 / T); sigma is treated as known. 
The investor holds f = c * mu_hat / sigma^2 and earns the true growth rate g(f) = f mu - f^2 sigma^2 / 2.
"""

from __future__ import annotations
import numpy as np

from .continuous import growth_rate_continuous


def growth_share_misestimated(rel_error):
    """Share of the maximum growth kept when leverage is (1 + rel_error) times f*: 1 - e^2."""
    e = np.asarray(rel_error, dtype=float)
    return 1 - e**2


def expected_growth_estimated(c, sharpe, years_data):
    """E[g] = c SR^2 - c^2 (SR^2 + 1/T) / 2 for f = c * mu_hat / sigma^2."""
    c, sharpe, t = (np.asarray(v, dtype=float) for v in (c, sharpe, years_data))
    return c * sharpe**2 - 0.5 * c**2 * (sharpe**2 + 1 / t)


def optimal_shrinkage(sharpe, years_data):
    """Multiplier c* = T SR^2 / (T SR^2 + 1), this maximises E[g]."""
    k = np.asarray(years_data, dtype=float) * np.asarray(sharpe, dtype=float) ** 2
    return k / (k + 1)


def breakeven_years(sharpe):
    """Years of data needed before naive (c = 1) Kelly has positive expected growth: 1 / SR^2."""
    return 1 / np.asarray(sharpe, dtype=float) ** 2


def estimate_mu(
    mu: float,
    sigma: float,
    years_data: int,
    n_samples: int,
    steps_per_year: int = 252,
    seed: int | None = None,
) -> np.ndarray:
    """Draw `n_samples` estimates of mu, each the annualised mean of daily simple returns over `years_data` years."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / steps_per_year
    total = np.zeros(n_samples)

    # Accumulate year by year to keep memory small
    for _ in range(years_data):
        z = rng.standard_normal((steps_per_year, n_samples))
        total += np.expm1((mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z).sum(axis=0)
    return total / (years_data * steps_per_year) * steps_per_year


def realised_growth(mu_hat, mu: float, sigma: float, c=1.0):
    """True long-run growth earned with leverage f = c * mu_hat / sigma^2."""
    f = np.asarray(c) * np.asarray(mu_hat) / sigma**2
    return growth_rate_continuous(f, mu, sigma)
