# Pairs trading research

A Python toolkit for testing whether two stocks have a relationship you could actually trade. I'm building it in stages, starting with cointegration tests and working toward a full walk-forward backtest. It's a research project and nothing in it is a recommendation to trade.

## The idea

Pairs trading is meant to be market-neutral. You find two stocks whose prices move together, wait until the gap between them gets unusually wide, then buy the one that fell behind and short the one that ran ahead. If the relationship holds, the gap closes and you make money whether the market as a whole went up or down.

The hard part is deciding what "move together" means. Two lines that look alike on a chart don't settle that, so I wanted a formal test.

## Correlation isn't enough

Coca-Cola and Pepsi get pitched on social media as the textbook pair. With daily prices from January 2, 2019 to October 12, 2026 (1,955 trading days), they don't hold up:

| Pair (Y / X) | Correlation | Coint. p-value | p, order reversed | Half-life (days) | Verdict |
|---|---:|---:|---:|---:|---|
| KO / PEP | 0.60 | 1.000 | 0.864 | ∞ | Not cointegrated |
| V / MA | 0.99 | 0.050 | 0.031 | 45.8 | Borderline |
| HD / LOW | 0.97 | 0.073 | 0.094 | 62.5 | Not cointegrated |
| XOM / CVX | 0.98 | 0.045 | 0.027 | 73.8 | Cointegrated, barely |

Engle-Granger gives a different answer depending on which stock goes on the left, so I ran every pair both ways. XOM/CVX passes either way. V/MA passes only with MA on the left, which is why I call it borderline. For KO/PEP the fitted spread doesn't revert at all (the half-life is infinite), and even reversed the p-value is 0.86. I also wouldn't read much into XOM/CVX squeaking under 5%: with four pairs tested, the chance that at least one passes by luck is about 19% if the tests were independent.

![KO vs PEP](docs/images/KO_PEP.png)

From 2025 on, KO and PEP drifted far apart (top panel), so anyone betting on the gap closing would have kept losing. Yet the rolling z-score in the middle panel still swings neatly around zero, because its moving average follows the drift along with the prices. A rolling z-score will look mean-reverting on almost any pair you feed it. That's the reason the cointegration test has to come first, and why the usual advice to "trade it when it hits 2σ" is risky by itself.

V and MA make the same point from the other direction. Their prices correlate at 0.99, and the evidence that their spread reverts is still only borderline. The correlation column is computed on price levels, and any two stocks that both trended up over seven years will look highly correlated that way. So it says very little about whether the gap between them comes back.

## Method

The hedge ratio comes from an OLS regression of one price on the other; β is the number of shares of X to short for each share of Y. The spread is the residual of that regression, `Y − (α + βX)`. To check whether the spread is stationary I run an Engle-Granger test and call a pair cointegrated only if p < 0.05. The script also prints a plain ADF test on the spread, but I don't use it for the verdict. Because β was estimated from the same data, the ordinary ADF p-value comes out too low (for V/MA it's 0.014 while Engle-Granger, which corrects for this, gives 0.050).

I also fit an Ornstein-Uhlenbeck model to the spread to estimate its half-life, meaning how many days a deviation takes to close halfway. A long half-life ties up capital and leaves more time for the relationship to break. Entry and exit signals use a rolling z-score of the spread. The rolling window only looks at past values, but the spread itself is built with a hedge ratio fitted on the whole sample, so the signal still has some look-ahead in it until v4.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python scripts/analyze_pair.py KO PEP
python scripts/analyze_pair.py XOM CVX --start 2015-01-01 --window 90

pytest
```

Charts are saved to `docs/images/`. By default the script downloads prices up to today, so a rerun won't match the table above exactly, and with V/MA and XOM/CVX sitting right at 0.05 the verdicts can flip. Use `--end` to fix the window.

## Project structure

```
src/pairs/
  data.py     price download + CSV cache (yfinance)
  stats.py    hedge ratio, spread, cointegration, half-life, z-score
  plots.py    pair charts
scripts/
  analyze_pair.py   command-line analysis of one pair
tests/
  test_stats.py     tests on synthetic data with known answers
```

## Roadmap

- [x] v1, single-pair analysis (cointegration, hedge ratio, half-life, z-score)
- [ ] v2, backtest entry and exit rules with transaction costs; Sharpe, drawdown, win rate
- [ ] v3, scan and rank pairs across a sector
- [ ] v4, walk-forward validation (fit on one window, trade the next)
- [ ] v5, Kalman filter for a hedge ratio that changes over time

## Limitations

The full-sample hedge ratio and cointegration test use the whole period, which is look-ahead bias; v4 is meant to fix that with walk-forward fitting. The ordering problem above could be handled with a Johansen test, which doesn't make you pick a Y. Once v3 starts scanning a whole sector, testing at 5% will throw up false positives, so I'll need a multiple-comparisons correction. And at that point survivorship bias starts to matter too, because a sector list pulled today from free Yahoo Finance data leaves out the companies that were delisted along the way.
