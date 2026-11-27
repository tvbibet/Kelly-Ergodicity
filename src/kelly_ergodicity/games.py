"""
Monte Carlo simulation of a repeated multiplicative bet.

Each round a player stakes "fraction" of current wealth. 
With probability p the stake grows by "gain", otherwise it shrinks by "loss" (both as positive fractions). 
Default game: +50% / -40% on a fair coin.

Everything is computed in log space. 
After 1,000 rounds, the wealth spans dozens of orders of magnitude across players,
which makes it impossible to interpret in levels.
"""

from __future__ import annotations
import numpy as np
from scipy.special import logsumexp


def simulate_log_wealth(
    n_players: int,
    n_rounds: int,
    gain: float = 0.5,
    loss: float = 0.4,
    p: float = 0.5,
    fraction: float = 1.0,
    seed: int | None = None,
) -> np.ndarray:
    """Return log-wealth paths, shape (n_rounds + 1, n_players), starting at 0 (= wealth 1)."""
    if not 0 <= fraction * loss < 1:
        raise ValueError("fraction * loss must lie in [0, 1), otherwise a loss wipes the player out")

    rng = np.random.default_rng(seed)
    wins = rng.random((n_rounds, n_players)) < p

    # Log step per round, then take the cumulative sum over the rounds
    step_win = np.log1p(fraction * gain)
    step_loss = np.log1p(-fraction * loss)
    steps = np.where(wins, step_win, step_loss)

    log_wealth = np.zeros((n_rounds + 1, n_players))
    np.cumsum(steps, axis=0, out=log_wealth[1:])
    return log_wealth


def ensemble_log_mean(log_wealth: np.ndarray) -> np.ndarray:
    """Log of the cross-sectional mean wealth per round."""
    n_players = log_wealth.shape[1]
    return logsumexp(log_wealth, axis=1) - np.log(n_players)


def share_ahead(log_wealth: np.ndarray) -> np.ndarray:
    """Share of players strictly above the starting value, per round (ties count as not ahead)."""
    return (log_wealth > 1e-9).mean(axis=1)


def top_share(log_wealth: np.ndarray, top: float = 0.01) -> np.ndarray:
    """Share of total wealth held by the richest "top" fraction of players, per round."""
    n_players = log_wealth.shape[1]
    k = max(1, int(round(top * n_players)))

    # Rescale each round by its maximum before exponentiating
    scaled = np.exp(log_wealth - log_wealth.max(axis=1, keepdims=True))
    richest = np.sort(scaled, axis=1)[:, -k:]
    return richest.sum(axis=1) / scaled.sum(axis=1)
