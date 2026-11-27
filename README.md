# Kelly & Ergodicity

**Why can a bet with a positive expected value still ruin almost everyone who plays it? Find out how much you should bet, and why you should bet even less when your edge is only estimated.**

A fair coin decides each round: heads multiplies your wealth by 1.5, tails by 0.6. The expected return is **+5% per round**. However, if you stake everything each round, the average player loses 5% per round and is wiped out:

![10,000 simulated players: the expected value grows, the median player goes broke](figures/01_wealth_paths.png)

If you stake only a fraction of your wealth, the same game becomes profitable for the average player. The growth-optimal fraction is the **Kelly criterion**, here 25%:

![Long-run growth rate as a function of the stake](figures/02_growth_curve.png)

In practice the edge is estimated rather than known. Plugging an estimate into the Kelly formula is costly: for a Sharpe ratio of 0.25 you would need **16 years of data** before naive Kelly even beats holding cash. Scaling the position down by the factor $c^* = T\,SR^2/(T\,SR^2+1)$ is optimal and always keeps expected growth positive:

![Expected growth of naive and optimally scaled Kelly as a function of the length of the data](figures/04_growth_vs_data.png)

**[Try the interactive app]([https://kelly-ergodicity.streamlit.app])**: change the game, the leverage, the length of the data or the blackjack bankroll and watch the results update.

## Key results

| Chapter | Result |
|---|---|
| 01 · Ergodicity | Ensemble average +5% per round, time average −5.3%. After 1,000 rounds no simulated player is ahead, and the richest 1% hold almost all the wealth. |
| 02 · Kelly criterion | $f^* = p/d - (1-p)/u = 0.25%$. At this stake 95.9% of players are ahead after 1,000 rounds. Half-Kelly keeps 75% of the growth, twice Kelly keeps none. |
| 03 · Continuous time | $f^* = \mu/\sigma^2$, maximum growth $SR^2/2$. The probability of ever falling to $x$ times current wealth is $x^{2/c-1}$, independent of the edge: full Kelly means a 50% chance of halving at some point. |
| 04 · Estimated edge|  Naive Kelly earns $SR^2/2 - 1/(2T)$ in expectation. The optimal fraction $c^* $ equals exactly ½ at the naive break-even $T = 1/SR^2$ and coincides with Bayesian shrinkage. Estimating $c^*$ from the same data does not work, and shrinkage cannot fix selection bias from testing many strategies. |
| 05 · Blackjack | Card counting gives a positive edge in about 27% of rounds and ≈0.15% log growth per 100 rounds. Playing every round needs a bankroll of ≈560 table minimums just to grow, because forced minimum bets act like over-betting. |

Every closed-form result is checked against Monte Carlo simulation, both in the notebooks and in the test suite.

## Notebooks

| # | Notebook | Question |
|---|---|---|
| 01 | [The ergodicity paradox](notebooks/01_ergodicity_paradox.ipynb) | Why does a +5% game ruin the typical player? |
| 02 | [The Kelly criterion](notebooks/02_kelly_criterion.ipynb) | Which stake maximises long-run growth? |
| 03 | [Kelly in continuous time](notebooks/03_continuous_kelly.ipynb) | How much leverage on a stock, and how likely are large drawdowns? |
| 04 | [Kelly with an estimated edge](notebooks/04_estimated_edge.ipynb) | What if $\mu$ is estimated from data, and how far should you scale down? |
| 05 | [Kelly at the blackjack table](notebooks/05_blackjack.ipynb) | How do card counters size bets, and what do casino rules change? |

Notebook 04 contains the main original contribution: a self-contained derivation of Kelly sizing under estimation error, its Bayesian interpretation, and simulation checks.

## Run it yourself

```bash
git clone https://github.com/tvbibet/kelly-ergodicity.git
cd kelly-ergodicity
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                 # theory vs. simulation checks 
jupyter lab            # open notebooks/
```

All simulations use fixed seeds, so results are reproducible. 

### Interactive app

```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

The app has one tab per chapter: the paradox with your own coin game, the Kelly curve, leverage and drawdown risk for a stock, Kelly with an estimated edge (including selection bias from testing many strategies), and bankroll sizing for a card counter.

To host it for free on [Streamlit Community Cloud](https://streamlit.io/cloud): push the repository to GitHub, choose *Create app*, select the repository, set the main file path to `app/streamlit_app.py` and deploy. The app installs its dependencies from `app/requirements.txt`.

## Structure

```
src/kelly_ergodicity/
    games.py        Monte Carlo simulation of repeated multiplicative bets (01-02)
    growth.py       Closed-form results for the binary bet: growth rate, Kelly fraction, exact probabilities (01-02)
    continuous.py   Continuous-time Kelly, fractional Kelly, drawdown probabilities, leveraged simulation (03)
    estimation.py   Kelly with an estimated edge: expected growth, optimal shrinkage (04)
    blackjack.py    Hi-Lo true count simulation and stylised bet sizing (05)
    plotting.py     Shared figure style
notebooks/          One notebook per chapter, each with a single key message
tests/              Closed-form results checked against simulation
figures/            Figures used in this README (generated by the notebooks)
```

## Assumptions and limitations

- Chapters 03 and 04 assume normal i.i.d. returns, constant parameters, a known volatility and frictionless borrowing. Fat tails, volatility clustering and borrowing costs all argue for smaller positions than the formulas suggest.
- Chapter 05 simulates the card count but not the playing decisions. The player's edge per true count and the variance per hand are common rules of thumb, which are set as parameters in `blackjack.py`.

## References

- Kelly, J. L. (1956). A New Interpretation of Information Rate. *Bell System Technical Journal*, 35, 917–926.
- Samuelson, P. A. (1979). Why we should not make mean log of wealth big though years to act are long. *Journal of Banking & Finance*, 3, 305–307.
- Merton, R. C. (1980). On estimating the expected return on the market. *Journal of Financial Economics*, 8, 323–361.
- Thorp, E. O. (2006). The Kelly Criterion in Blackjack, Sports Betting and the Stock Market. Chapter 9 in *Handbook of Asset and Liability Management*, Vol. 1. Elsevier.
- Kan, R., & Zhou, G. (2007). Optimal portfolio choice with parameter uncertainty. *Journal of Financial and Quantitative Analysis*, 42, 621–656.
- Peters, O. (2019). The ergodicity problem in economics. *Nature Physics*
- Doctor, J. N., Wakker, P. P., & Wang, T. V. (2020). Economists' views on the ergodicity problem. *Nature Physics*
- MacLean, L. C., Thorp, E. O., & Ziemba, W. T. (Eds.) (2011). *The Kelly Capital Growth Investment Criterion*. World Scientific.
- Thorp, E. O. (1962). *Beat the Dealer*. 

## License

MIT
