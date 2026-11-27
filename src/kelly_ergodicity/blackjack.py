"""
Stylised Kelly betting for blackjack card counting.

Only the card counting is simulated (Hi-Lo true count of a shuffled shoe). 
Playing decisions are not simulated; instead the player's edge is modelled with the common rule of thumb:
edge = base_edge + edge_per_count * true_count. 
Defaults are typical values for a six-deck game and are parameters, not facts about a specific casino.

More information and statistics on blackjack, card counting and the Hi-Lo system can be found in the references below.
https://wizardofodds.com/games/blackjack/card-counting/introduction/
"""

from __future__ import annotations
import numpy as np


# Hi-Lo tags per rank: 2-6 -> +1, 7-9 -> 0, 10/J/Q/K/A -> -1
HI_LO_DECK = np.array([+1] * 20 + [0] * 12 + [-1] * 20)

# Stylised game parameters
BASE_EDGE = -0.005       # player edge at true count 0
EDGE_PER_COUNT = 0.005   # edge gained per +1 true count
HAND_VARIANCE = 1.3      # variance of one hand's result, in units of the initial bet


def simulate_true_counts(
    n_shoes: int,
    decks: int = 6,
    penetration: float = 0.75,
    cards_per_round: tuple[int, int] = (4, 6),
    seed: int | None = None,
) -> np.ndarray:
    """
    Hi-Lo true count before each round, for consecutive shoes (one long sequence).

    Each round uses a random number of cards in `cards_per_round` (inclusive), with roughly one player against the dealer. 
    A shoe is reshuffled once the `penetration` of it is has been reached.
    """
    rng = np.random.default_rng(seed)
    shoe = np.tile(HI_LO_DECK, decks)
    n_cards = shoe.size
    cut = int(penetration * n_cards)
    lo, hi = cards_per_round

    counts = []
    for _ in range(n_shoes):
        tags = rng.permutation(shoe)
        running = np.concatenate([[0], np.cumsum(tags)])

        # Cards dealt before each round
        sizes = rng.integers(lo, hi + 1, size=cut // lo + 1)
        starts = np.concatenate([[0], np.cumsum(sizes)])
        starts = starts[starts < cut]

        decks_left = (n_cards - starts) / 52
        counts.append(running[starts] / decks_left)
    return np.concatenate(counts)


def edge(true_count, base_edge: float = BASE_EDGE, edge_per_count: float = EDGE_PER_COUNT):
    """Player edge per unit bet as a function of the true count."""
    return base_edge + edge_per_count * np.asarray(true_count, dtype=float)


def kelly_bet(true_count, variance: float = HAND_VARIANCE, **edge_kwargs):
    """Kelly fraction of bankroll per hand, max(edge, 0) / variance."""
    return np.maximum(edge(true_count, **edge_kwargs), 0) / variance


def bets_in_units(true_count, bankroll_units, max_spread=None, wong_out: bool = False, variance: float = HAND_VARIANCE):
    """
    Bet the minimum number of units per round under the Kelly rule, subject to casino constraints.

    Play all hands: bet max(1, Kelly) units, capped at `max_spread` units.
    Wong out: skip rounds where the Kelly bet is below the table minimum (bet 0).
    """
    units = kelly_bet(true_count, variance) * bankroll_units
    if wong_out:
        units = np.where(units >= 1, units, 0.0)
    else:
        units = np.maximum(units, 1.0)
    if max_spread is not None:
        units = np.minimum(units, max_spread)
    return units


def growth_per_round(true_counts, bankroll_units, variance: float = HAND_VARIANCE, **bet_kwargs) -> dict:
    """Expected log growth and log-variance per round (second-order approximation, b = bet / bankroll)."""
    b = bets_in_units(true_counts, bankroll_units, variance=variance, **bet_kwargs) / bankroll_units
    e = edge(true_counts)
    return {
        "growth": np.mean(b * e - 0.5 * b**2 * variance),
        "variance": np.mean(b**2 * variance),
        "share_played": np.mean(b > 0),
        "mean_bet_units": np.mean(b[b > 0]) * bankroll_units if np.any(b > 0) else 0.0,
    }


def simulate_bankroll(
    true_counts: np.ndarray,
    bankroll_units: float,
    n_paths: int,
    variance: float = HAND_VARIANCE,
    seed: int | None = None,
    **bet_kwargs,
) -> np.ndarray:
    """
    Simulate the evolution of a bankroll over multiple rounds of blackjack.

    Hand results are drawn from a normal distribution with the modelled edge and variance, clipped to [-4, 4] bets. 
    With bets of about 1% of bankroll, it is only the first two moments that matter for growth.
    A path is ruined once the bankroll is no longer sufficient to cover the table minimum.
    Returns final log wealth per path (-inf for ruined paths).
    """
    rng = np.random.default_rng(seed)
    log_w = np.zeros(n_paths)
    alive = np.ones(n_paths, dtype=bool)
    edges = edge(true_counts)

    for tc, e in zip(true_counts, edges):
        bankroll = bankroll_units * np.exp(log_w)
        alive &= bankroll >= 1
        units = bets_in_units(tc, bankroll, variance=variance, **bet_kwargs)
        b = np.where(alive, np.minimum(units, bankroll) / bankroll, 0.0)
        result = np.clip(e + np.sqrt(variance) * rng.standard_normal(n_paths), -4, 4)
        log_w += np.log(np.maximum(1 + b * result, 1e-12))
    return np.where(alive, log_w, -np.inf)
