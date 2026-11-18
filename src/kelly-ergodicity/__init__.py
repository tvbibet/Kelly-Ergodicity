"""Kelly criterion and ergodicity: simulations and closed-form results."""

from .continuous import (
    fractional_kelly,
    growth_rate_continuous,
    kelly_leverage,
    prob_below_within,
    prob_ever_below,
    simulate_leveraged,
)
from .estimation import (
    breakeven_years,
    estimate_mu,
    expected_growth_estimated,
    growth_share_misestimated,
    optimal_shrinkage,
    realised_growth,
)
from .games import (
    ensemble_log_mean,
    share_ahead,
    simulate_log_wealth,
    top_share,
)
from .growth import (
    approx_growth_rate,
    approx_kelly_fraction,
    breakeven_fraction,
    ensemble_factor,
    growth_rate,
    kelly_fraction,
    prob_ahead,
    time_average_factor,
)

__all__ = [
    # 01-02: discrete coin game
    "simulate_log_wealth",
    "ensemble_log_mean",
    "share_ahead",
    "top_share",
    "ensemble_factor",
    "growth_rate",
    "time_average_factor",
    "kelly_fraction",
    "breakeven_fraction",
    "approx_growth_rate",
    "approx_kelly_fraction",
    "prob_ahead",
    # 03: continuous time
    "growth_rate_continuous",
    "kelly_leverage",
    "fractional_kelly",
    "prob_ever_below",
    "prob_below_within",
    "simulate_leveraged",
    # 04: estimated edge
    "growth_share_misestimated",
    "expected_growth_estimated",
    "optimal_shrinkage",
    "breakeven_years",
    "estimate_mu",
    "realised_growth",
]
