# Pairs trading research

A Python toolkit for testing whether two stocks have a relationship you could actually trade. I'm building it in stages, starting with cointegration tests and working toward a full walk-forward backtest. It's a research project and nothing in it is a recommendation to trade.

## The idea

Pairs trading is market-neutral. You find two stocks whose prices move together, wait until the gap between them gets unusually wide, then buy the one that fell behind and short the one that ran ahead. If the relationship holds, the gap closes and you make money whether the market as a whole went up or down.

Everything depends on what "move together" means, and that's the part I wanted to test properly instead of eyeballing two lines on a chart.

## Correlation isn't enough

Coca-Cola and Pepsi get pitched on social media as the textbook pair. With data from 2019 to 2026, they don't hold up:

| Pair | Correlation | Coint. p-value | Half-life (days) | Verdict |
|---|---:|---:|---:|---|
| KO / PEP | 0.60 | 1.000 | ∞ | Not cointegrated |
| V / MA | 0.99 | 0.050 | 45.8 | Borderline |
| HD / LOW | 0.97 | 0.073 | 62.5 | Not cointegrated |
| XOM / CVX | 0.98 | 0.045 | 73.8 | Cointegrated |

![KO vs PEP](docs/images/KO_PEP.png)

From 2025 on, KO and PEP drifted far apart (top panel), so anyone betting on the gap closing would have kept losing. Yet the rolling z-score in the middle panel still swings neatly around zero, because its moving average follows the drift along with the prices. A rolling z-score will look mean-reverting on almost any pair you feed it. That's the reason the cointegration test has to come first, and why the usual advice to "trade it when it hits 2σ" is risky by itself.

V and MA make the same point from the other direction. Their prices correlate at 0.99, and the evidence that their spread reverts is still only borderline.

## Method

The hedge ratio comes from an OLS regression of one price on the other; β is the number of shares of X to short for each share of Y. The spread is the residual of that regression, `Y − (α + βX)`. To check whether the spread is stationary I run an Engle-Granger test (p < 0.05) together with an ADF test on the spread itself.

For pairs that pass, I fit an Ornstein-Uhlenbeck model to the spread to estimate its half-life, meaning how many days a deviation takes to close halfway. A long half-life ties up capital and leaves more time for the relationship to break. Entry and exit signals use a rolling z-score of the spread computed from past data only, so there's no look-ahead in the signal.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python scripts/analyze_pair.py KO PEP
python scripts/analyze_pair.py XOM CVX --start 2015-01-01 --window 90

pytest
```

Charts are saved to `docs/images/`.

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

The full-sample hedge ratio and cointegration test use the whole period, which is look-ahead bias; v4 is meant to fix that with walk-forward fitting. Engle-Granger results also change depending on which stock you call Y and which you call X. Once v3 starts scanning many pairs, testing at 5% significance will throw up false positives, so I'll need a multiple-comparisons correction. And the data is free Yahoo Finance data, which isn't free of survivorship bias.
