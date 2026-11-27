"""Interactive companion to the Notebooks: run with `streamlit run app/streamlit_app.py`."""

from __future__ import annotations
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

# Make the package importable without installation (Streamlit Community Cloud)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kelly_ergodicity import (  # noqa: E402
    breakeven_fraction,
    breakeven_years,
    ensemble_factor,
    ensemble_log_mean,
    expected_growth_estimated,
    growth_rate,
    growth_rate_continuous,
    kelly_fraction,
    kelly_leverage,
    optimal_shrinkage,
    prob_below_within,
    prob_ever_below,
    share_ahead,
    simulate_log_wealth,
    time_average_factor,
    top_share,
)
from kelly_ergodicity.blackjack import growth_per_round, simulate_true_counts  # noqa: E402
from kelly_ergodicity.plotting import COLORS, INK, INK_MUTED, INK_SECONDARY, set_style  # noqa: E402

REPO_URL = "https://github.com/tvbibet/kelly-ergodicity"

set_style()
plt.rcParams.update({"figure.figsize": (8, 4.2), "figure.dpi": 100})


# ---------------------------------------------------------------- helpers

def pct(x: float, digits: int = 2, sign: bool = True) -> str:
    """Format a fraction as a percentage string."""
    return f"{x:+.{digits}%}" if sign else f"{x:.{digits}%}"


def show(fig: plt.Figure) -> None:
    """Render a matplotlib figure and free its memory."""
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


def mark(ax, x, y, text, xytext, color=COLORS["blue"]):
    """Highlighted point with a short label."""
    ax.plot(x, y, "o", ms=8, color=color, mec="white", mew=2, zorder=4)
    ax.annotate(text, (x, y), xytext=xytext, textcoords="offset points", fontsize=9, color=INK_SECONDARY)


@st.cache_data(show_spinner=False)
def simulate_game(gain, loss, p, fraction, n_players, n_rounds, seed=42):
    """Summary statistics of the coin game; full paths are not cached to save memory."""
    log_w = simulate_log_wealth(n_players, n_rounds, gain, loss, p, fraction=fraction, seed=seed)
    return {
        "mean": ensemble_log_mean(log_w),
        "median": np.median(log_w, axis=1),
        "ahead": share_ahead(log_w),
        "top1": top_share(log_w, 0.01),
        "sample": log_w[:, :30],
    }


@st.cache_data(show_spinner=False)
def expected_best_of(n: int, samples: int = 5_000, seed: int = 0) -> float:
    """E[max of n standard normals] by Monte Carlo."""
    rng = np.random.default_rng(seed)
    return float(rng.standard_normal((samples, n)).max(axis=1).mean())


@st.cache_data(show_spinner=False)
def true_counts(n_shoes: int = 4_000, seed: int = 5):
    return simulate_true_counts(n_shoes, seed=seed)


# ---------------------------------------------------------------- page

st.set_page_config(page_title="Kelly & Ergodicity", page_icon="🎲", layout="wide")
st.title("Kelly & Ergodicity")
st.markdown(
    "Why a bet with a positive expected value can still ruin almost everyone who plays it, "
    "how much you should stake instead, and why you should stake even less when your edge is only estimated. "
    f"You will find derivations and simulation checks in the [Notebooks]({https://github.com/tvbibet/Kelly-Ergodicity})."
)

# Coin game parameters shared by tabs 1 and 2 (defaults: +50% / -40% on a fair coin, full stake)
with st.sidebar:
    st.header("The coin game")
    st.caption("Used in tabs 1 and 2. Each round, a share of your wealth is at stake.")
    gain = st.slider("Gain on a win", 10, 100, 50, 5, format="+%d%%") / 100
    loss = st.slider("Loss on a loss", 10, 90, 40, 5, format="-%d%%") / 100
    p = st.slider("Probability of a win", 30, 70, 50, 1, format="%d%%") / 100
    fraction = st.slider("Share of wealth at stake", 5, 100, 100, 5, format="%d%%") / 100

tabs = st.tabs(["1 · Paradox", "2 · Kelly stake", "3 · Leverage & drawdowns", "4 · Estimated edge", "5 · Blackjack"])


# ---------------------------------------------------------------- 1 · paradox

with tabs[0]:
    st.subheader("Expected value vs. the typical player")
    c1, c2 = st.columns(2)
    n_rounds = c1.select_slider("Rounds", [100, 200, 500, 1_000], value=1_000)
    n_players = c2.select_slider("Players", [1_000, 2_000, 5_000, 10_000], value=10_000)

    ens = ensemble_factor(gain, loss, p, fraction)
    typ = time_average_factor(gain, loss, p, fraction)
    res = simulate_game(gain, loss, p, fraction, n_players, n_rounds)

    m = st.columns(4)
    m[0].metric("Expected return per round", pct(ens - 1))
    m[1].metric("Typical player per round", pct(typ - 1), help="Time-average growth exp(g): what a single player experiences over many rounds.")
    m[2].metric(f"Players ahead after {n_rounds:,} rounds", pct(res["ahead"][-1], 1, sign=False))
    m[3].metric("Wealth held by the richest 1%", pct(res["top1"][-1], 1, sign=False))

    t = np.arange(n_rounds + 1)
    fig, ax = plt.subplots()
    ax.plot(t, np.exp(res["sample"]), color=INK_MUTED, lw=0.5, alpha=0.35)
    ax.plot([], [], color=INK_MUTED, lw=0.8, label="Individual players (30 shown)")
    ax.plot(t, ens**t, color=COLORS["orange"], ls="--", lw=1.2, label="Expected value")
    ax.plot(t, np.exp(res["mean"]), color=COLORS["orange"], label="Average simulated player")
    ax.plot(t, typ**t, color=COLORS["blue"], ls="--", lw=1.2, label="Time average")
    ax.plot(t, np.exp(res["median"]), color=COLORS["blue"], label="Median simulated player")
    ax.axhline(1, color=INK, lw=0.8)

    # Keep the plot readable when wealth spans hundreds of orders of magnitude
    lo = min(np.exp(res["median"][-1]), typ**n_rounds, 0.1)
    hi = max(np.exp(res["mean"].max()), ens**n_rounds, 10)
    ax.set_yscale("log")
    ax.set_ylim(max(lo / 100, 1e-300), min(hi * 100, 1e300))
    ax.set_xlim(0, n_rounds)
    ax.set_xlabel("Round")
    ax.set_ylabel("Wealth (start = 1, log scale)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=8)
    show(fig)

    if ens > 1 and typ < 1:
        st.markdown(
            f"The game has a **positive expected value** ({pct(ens - 1)} per round), "
            f"but the typical player **loses** {pct(1 - typ, sign=False)} per round. "
            "The expected value is carried by a handful of extremely lucky players. "
            "Lower the stake in the sidebar to see the paradox disappear."
        )
    elif ens > 1:
        st.markdown("At this stake the typical player also grows: the expected value and the time average have the same sign.")
    else:
        st.markdown("This game has no positive expected value, so neither the average nor the typical player gains.")


# ---------------------------------------------------------------- 2 · kelly stake

with tabs[1]:
    st.subheader("Which stake maximises long-run growth?")
    st.latex(r"g(f) = p\,\ln(1 + f u) + (1 - p)\,\ln(1 - f d), \qquad f^* = \frac{p}{d} - \frac{1 - p}{u}")
    st.caption("u = gain on a win, d = loss on a loss, f = share of wealth at stake. g is the expected log growth per round.")

    f_star = kelly_fraction(gain, loss, p)
    g_now = float(growth_rate(fraction, gain, loss, p))

    if f_star <= 0:
        st.info("This game has no edge (expected return ≤ 0). According to the Kelly criterion, you should not bet.")
    f_kelly = min(max(f_star, 0.0), 1.0)
    g_star = float(growth_rate(f_kelly, gain, loss, p))
    f_zero = breakeven_fraction(gain, loss, p)

    m = st.columns(4)
    m[0].metric("Kelly stake f*", pct(f_star, 1, sign=False) if f_star > 0 else "0%")
    m[1].metric("Growth at Kelly stake", pct(g_star, 3), help="Per round, for the typical player.")
    if g_star > 0 and g_now >= 0:
        delta = f"{g_now / g_star:.0%} of Kelly growth"
    elif g_now < 0:
        delta = "-typical player loses"
    else:
        delta = None
    m[2].metric("Growth at your stake", pct(g_now, 3), delta=delta)
    m[3].metric("Zero-growth stake", pct(f_zero, 1, sign=False) if f_zero is not None and f_zero <= 1 else "above 100%")

    f_grid = np.linspace(0, 1, 501)
    g_grid = growth_rate(f_grid, gain, loss, p) * 100
    fig, ax = plt.subplots()
    ax.fill_between(f_grid, g_grid, 0, where=g_grid > 0, color=COLORS["blue"], alpha=0.12, lw=0)
    ax.fill_between(f_grid, g_grid, 0, where=g_grid < 0, color=COLORS["orange"], alpha=0.10, lw=0)
    ax.plot(f_grid, g_grid, color=COLORS["blue"])
    ax.axhline(0, color=INK, lw=0.8)
    if 0 < f_star <= 1:
        mark(ax, f_star, g_star * 100, f"Kelly {f_star:.0%}", (6, 8))
    offset = (-95, -4) if fraction > 0.75 else (6, -16)
    mark(ax, fraction, g_now * 100, f"Your stake {fraction:.0%}", offset, color=COLORS["orange"])
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:+.1f}%"))
    ax.set_xlabel("Share of wealth at stake each round")
    ax.set_ylabel("Long-run growth per round")
    show(fig)

    if f_star > 1:
        st.caption("Kelly would stake more than 100% of wealth here, i.e. borrow. The chart stops at 100%.")
    st.markdown(
        "Near the optimum, the curve is flat, so betting slightly less than Kelly costs little. "
        "However, betting more than Kelly quickly destroys growth: in the default game, twice the Kelly stake results in zero growth."
    )


# ---------------------------------------------------------------- 3 · leverage & drawdowns

with tabs[2]:
    st.subheader("Kelly leverage for a stock and the risk of large drawdowns")
    c1, c2, c3, c4 = st.columns(4)
    mu = c1.slider("Expected excess return p.a.", 0.5, 15.0, 5.0, 0.5, format="%.1f%%") / 100
    sigma = c2.slider("Volatility p.a.", 5, 60, 20, 1, format="%d%%") / 100
    c_mult = c3.slider("Multiple of Kelly, c", 0.1, 2.0, 1.0, 0.05, help="0.5 = half-Kelly")
    dd = c4.slider("Loss threshold", 10, 90, 50, 5, format="%d%%") / 100

    sr = mu / sigma
    f_star = kelly_leverage(mu, sigma)
    lev = c_mult * f_star
    g = float(growth_rate_continuous(lev, mu, sigma))

    m = st.columns(5)
    m[0].metric("Sharpe ratio", f"{sr:.2f}")
    m[1].metric("Kelly leverage f*", f"{f_star:.2f}×")
    m[2].metric("Your leverage", f"{lev:.2f}×", delta=f"{c_mult * (2 - c_mult):.0%} of max growth")
    m[3].metric("Growth p.a. above cash", pct(g))
    m[4].metric(f"P(ever losing {dd:.0%})", pct(float(prob_ever_below(1 - dd, c_mult)), 1, sign=False),
                help="Infinite horizon, from any point in time. Depends only on c, not on the Sharpe ratio.")

    left, right = st.columns(2)
    with left:
        f_grid = np.linspace(0, max(2.6 * f_star, lev * 1.1), 400)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(f_grid, growth_rate_continuous(f_grid, mu, sigma) * 100, color=COLORS["blue"])
        ax.axhline(0, color=INK, lw=0.8)
        mark(ax, f_star, sr**2 / 2 * 100, "Kelly", (6, 6))
        mark(ax, lev, g * 100, "You", (6, -14), color=COLORS["orange"])
        ax.set_ylim(min(-sr**2 * 100, g * 100 - 0.5), sr**2 / 2 * 100 * 1.4 + 0.1)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.1f}×"))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:+.1f}%"))
        ax.set_xlabel("Leverage")
        ax.set_ylabel("Growth p.a. above cash")
        ax.set_title("Growth vs. leverage", fontsize=11)
        show(fig)
    with right:
        x = np.linspace(0.01, 0.99, 197)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(1 - x, prob_ever_below(x, 1.0), color=INK_MUTED, lw=1, ls="--", label="Full Kelly")
        ax.plot(1 - x, prob_ever_below(x, 0.5), color=INK_MUTED, lw=1, ls=":", label="Half-Kelly")
        ax.plot(1 - x, prob_ever_below(x, c_mult), color=COLORS["orange"], label=f"Your c = {c_mult:.2f}")
        mark(ax, dd, float(prob_ever_below(1 - dd, c_mult)), "", (0, 0), color=COLORS["orange"])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.set_xlabel("Loss from current wealth")
        ax.set_ylabel("Probability of ever suffering it")
        ax.set_title("Drawdown risk: x^(2/c − 1)", fontsize=11)
        ax.legend(loc="upper right", fontsize=8)
        show(fig)

    p10 = float(prob_below_within(1 - dd, c_mult, sr, 10))
    st.markdown(
        f"Within the next **10 years** the probability of falling {dd:.0%} below today's wealth is **{p10:.1%}**. "
        "This assumes normal returns, constant parameters, continuous rebalancing and free borrowing. "
        "Real markets with fat tails are riskier."
    )


# ---------------------------------------------------------------- 4 · estimated edge

with tabs[3]:
    st.subheader("Kelly, when the edge is estimated from T years of data")
    st.latex(r"E[g] = c\,SR^2 - \frac{c^2}{2}\Big(SR^2 + \frac{1}{T}\Big), \qquad c^* = \frac{T\,SR^2}{T\,SR^2 + 1}")
    c1, c2, c3 = st.columns(3)
    sr_true = c1.slider("True Sharpe ratio", 0.05, 1.0, 0.25, 0.05)
    years = c2.slider("Years of data, T", 1, 100, 10, 1)
    c_user = c3.slider("Your fraction of estimated Kelly, c", 0.0, 1.5, 0.5, 0.05)

    c_opt = float(optimal_shrinkage(sr_true, years))
    g_user = float(expected_growth_estimated(c_user, sr_true, years))
    g_opt = float(expected_growth_estimated(c_opt, sr_true, years))
    g_naive = float(expected_growth_estimated(1.0, sr_true, years))

    m = st.columns(5)
    m[0].metric("Known-edge growth SR²/2", pct(sr_true**2 / 2))
    m[1].metric("Naive Kelly (c = 1)", pct(g_naive))
    m[2].metric("Optimal c*", f"{c_opt:.2f}", delta=pct(g_opt), delta_color="off")
    m[3].metric(f"Your c = {c_user:.2f}", pct(g_user))
    m[4].metric("Data needed for naive Kelly", f"{float(breakeven_years(sr_true)):.1f} years")

    left, right = st.columns(2)
    with left:
        c_grid = np.linspace(0, 1.5, 301)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(c_grid, expected_growth_estimated(c_grid, sr_true, years) * 100, color=COLORS["blue"])
        ax.axhline(sr_true**2 / 2 * 100, color=INK, ls="--", lw=0.9)
        ax.axhline(0, color=INK, lw=0.8)
        mark(ax, c_opt, g_opt * 100, "c*", (6, -14))
        mark(ax, c_user, g_user * 100, "You", (-28, -4) if c_user > 1.2 else (6, -14), color=COLORS["orange"])
        lo = min(g_naive * 100, g_user * 100, -sr_true**2 * 100)
        hi = sr_true**2 / 2 * 100
        pad = 0.12 * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:+.1f}%"))
        ax.set_xlabel("Fraction of estimated Kelly, c")
        ax.set_ylabel("Expected growth p.a.")
        ax.set_title(f"T = {years} year{'s' if years != 1 else ''}", fontsize=11)
        show(fig)
    with right:
        t_grid = np.linspace(1, 100, 500)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.axhline(sr_true**2 / 2 * 100, color=INK, ls="--", lw=0.9, label="Known edge")
        ax.plot(t_grid, expected_growth_estimated(1.0, sr_true, t_grid) * 100, color=COLORS["orange"], label="Naive, c = 1")
        ax.plot(t_grid, expected_growth_estimated(optimal_shrinkage(sr_true, t_grid), sr_true, t_grid) * 100,
                color=COLORS["blue"], label="Optimal c*")
        ax.plot(t_grid, expected_growth_estimated(c_user, sr_true, t_grid) * 100, color=COLORS["aqua"],
                label=f"Your c = {c_user:.2f}")
        ax.axvline(years, color=INK_MUTED, lw=0.8)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xlim(1, 100)
        ax.set_ylim(-sr_true**2 * 100 - 0.5, sr_true**2 / 2 * 100 * 1.3 + 0.2)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:+.1f}%"))
        ax.set_xlabel("Years of data, T")
        ax.set_ylabel("Expected growth p.a.")
        ax.set_title("More data, less shrinkage needed", fontsize=11)
        ax.legend(loc="lower right", fontsize=8)
        show(fig)

    with st.expander("Selection bias: Kelly on the best of N backtests"):
        st.markdown(
            "Suppose you test N strategies, each with **zero** edge, over T years and size the winner using the "
            "Kelly criterion. The estimated Sharpe ratio of the winner is the maximum of N noisy estimates, and you lose "
            "at the rate you expected to gain: g = −(c · SR̂)² / 2."
        )
        n_tests = st.select_slider("Number of strategies tested, N", [1, 2, 5, 10, 20, 50, 100, 200, 500, 1_000], value=100)
        sr_best = expected_best_of(n_tests) / np.sqrt(years)
        m = st.columns(3)
        m[0].metric("Expected best estimated SR", f"{sr_best:.2f}")
        m[1].metric("Growth with naive Kelly", pct(-sr_best**2 / 2, 1))
        m[2].metric(f"Growth with your c = {c_user:.2f}", pct(-(c_user * sr_best) ** 2 / 2, 1))
        st.caption("Although shrinkage reduces the damage, it cannot remove selection bias. This requires a correction for the number of tests.")


# ---------------------------------------------------------------- 5 · blackjack

with tabs[4]:
    st.subheader("Kelly bet sizing for a card counter")
    st.caption(
        "Hi-Lo true counts are simulated from a shuffled six-deck shoe (75% penetration). "
        "The following is assumed: edge = −0.5% + 0.5% per true count and variance per hand = 1.3. "
        "The Kelly bet = edge / variance and is never below the table minimum when playing."
    )
    c1, c2, c3 = st.columns(3)
    bankroll = c1.select_slider("Bankroll in table minimums",
                                [50, 100, 200, 300, 500, 750, 1_000, 1_500, 2_000, 3_000, 5_000, 10_000], value=1_000)
    spread = c2.select_slider("Maximum bet (table minimums)", [4, 8, 12, 16, 24, 50, 100], value=12)
    pace = c3.slider("Rounds per hour", 40, 200, 100, 10)

    counts = true_counts()
    strategies = {
        "Play all rounds": dict(),
        f"Play all, max {spread}": dict(max_spread=spread),
        "Wong in and out": dict(wong_out=True),
    }
    cols = st.columns(3)
    for col, (name, kw) in zip(cols, strategies.items()):
        r = growth_per_round(counts, bankroll, **kw)
        col.markdown(f"**{name}**")
        col.metric("Log growth per 100 rounds", pct(r["growth"] * 100, 3))
        if r["growth"] > 0:
            ratio = 2 * r["growth"] / r["variance"]
            col.metric("Hours to double (median)", f"{np.log(2) / r['growth'] / pace:,.0f}")
            col.metric("Effective Kelly multiple", f"{2 / (ratio + 1):.2f}", help="Above 1 means riskier than full Kelly.")
            col.metric("P(ever losing half)", pct(0.5**ratio, 0, sign=False))
        else:
            col.metric("Hours to double (median)", "never")
            col.metric("Effective Kelly multiple", "—")
            col.metric("P(ever losing half)", "100%")

    b_grid = np.geomspace(30, 30_000, 50)
    fig, ax = plt.subplots()
    for (name, kw), color in zip(strategies.items(), [COLORS["orange"], COLORS["yellow"], COLORS["blue"]]):
        ax.plot(b_grid, [growth_per_round(counts, b, **kw)["growth"] * 1e4 for b in b_grid], color=color, label=name)
    ax.axvline(bankroll, color=INK_MUTED, lw=0.8)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xscale("log")
    ax.set_xlim(30, 30_000)
    ax.set_ylim(-0.3, 0.2)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:+.2f}%"))
    ax.set_xlabel("Bankroll in table minimums (log scale)")
    ax.set_ylabel("Log growth per 100 rounds")
    ax.legend(loc="lower right", fontsize=8)
    show(fig)
    st.markdown(
        "Playing every round requires minimum bets at negative counts. With a small bankroll, these bets account for a large "
        "share of it, resulting in negative growth. The only way to avoid this is to only join favourable counts (wonging)."
    )

st.divider()
st.caption("This illustration of the Kelly criterion is for educational purposes only and should not be taken as investment or gambling advice.")
