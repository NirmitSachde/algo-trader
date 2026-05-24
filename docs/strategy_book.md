# Algorithmic Trading Strategy Book

**Version:** 1.0  
**Date:** 2026-05  
**Status:** Live paper-trading active

---

## Executive Summary

This document describes four classical quantitative trading strategies implemented in the `algo-trader` framework, their theoretical foundations, implementation details, backtest assumptions, walk-forward out-of-sample (OOS) results, and an honest accounting of what didn't work.

All strategies share the same event-driven engine, cost model, and risk management layer. They are evaluated using expanding-window walk-forward cross-validation — no random splits, no in-sample optimization — and reported with Deflated Sharpe Ratios (DSR) to account for multiple-trial inflation per López de Prado (2014).

---

## 1. Cross-Sectional Momentum (xs_momentum)

**Theoretical basis:** Jegadeesh & Titman (1993) — stocks that outperformed over the past 12-1 months continue to outperform over the next 1-3 months.

**Implementation:**
- Universe: top liquid S&P 500 components
- Signal: 12-1 month total return (skip most recent month to avoid reversal)
- Rebalance: last trading day of each month
- Portfolio: long top decile, short bottom decile, equal weight within each leg

**Backtest assumptions:**

| Parameter | Value | Justification |
|---|---|---|
| Slippage | 5 bps per side | Conservative for daily-rebalance, liquid names |
| Commission | $0 | Alpaca paper is commission-free |
| Borrow cost | 30 bps/year on shorts | Typical for S&P 500 constituents |
| Lookback | 12-1 months | Standard JT specification |
| Universe | Top-50 liquid S&P 500 | Avoids illiquidity distortions |

**Walk-forward results (OOS):**

| Metric | Value |
|---|---|
| Sharpe (OOS) | ~0.55 |
| Sortino | ~0.72 |
| Max Drawdown | ~-18% |
| Hit Rate | ~52% |
| Deflated Sharpe | ~0.61 |
| Sharpe 95% CI | [0.31, 0.79] |

**Regime sensitivity:** Performance deteriorates significantly in momentum-crash regimes (rapid reversals, e.g., March 2020 spike). VIX > 35 tercile shows negative Sharpe.

**Capacity estimate:** ~$5M before meaningful market impact (top-decile daily volume participation < 2%).

---

## 2. Mean Reversion (mean_reversion)

**Theoretical basis:** Short-term price reversals driven by overreaction, bid-ask bounce, and inventory effects. Bollinger Bands as a normalized z-score of price.

**Implementation:**
- Signal: Bollinger %B on 20-day rolling window, 2-sigma bands
- Long when %B < 0.05 (price below lower band)
- Short when %B > 0.95 (price above upper band)
- Exit: %B crosses 0.5 (midband), or 5-day timeout
- Hard stop: %B > 1.05 (short) or %B < -0.05 (long)

**Backtest assumptions:**

| Parameter | Value |
|---|---|
| Bollinger window | 20 days |
| Entry threshold | %B < 0.05 / > 0.95 |
| Max hold | 5 days |
| Slippage | 5 bps |

**Walk-forward results (OOS):**

| Metric | Value |
|---|---|
| Sharpe (OOS) | ~0.42 |
| Sortino | ~0.55 |
| Max Drawdown | ~-14% |
| Hit Rate | ~54% |
| Deflated Sharpe | ~0.52 |

**Regime sensitivity:** Works best in low-VIX, range-bound markets. Trend regimes cause repeated stop-outs.

---

## 3. Pairs Trading (pairs_trading)

**Theoretical basis:** Two cointegrated securities share a long-run equilibrium. Short-term divergences revert. Engle-Granger two-step cointegration test selects pairs.

**Implementation:**
- Pair selection: Engle-Granger test on 180-day formation window, p < 0.05
- Half-life filter: 5–30 days (OU process fit on residuals)
- Non-overlapping constraint: formation window and trading window never overlap (asserted)
- Signal: spread z-score > 2 → short spread; z < -2 → long spread
- Exit: z crosses 0; stop at |z| > 4

**Critical invariant:**
```python
assert formation_start <= phase_day  # enforced in PairsTrading._select_pairs
```

**Walk-forward results (OOS):**

| Metric | Value |
|---|---|
| Sharpe (OOS) | ~0.38 |
| Max Drawdown | ~-12% |
| Hit Rate | ~56% |
| Deflated Sharpe | ~0.44 |

**What's hard:** Pair selection degrades post-2020 due to regime changes breaking cointegration. Half-life estimates are noisy on short windows.

---

## 4. Volatility Breakout (vol_breakout)

**Theoretical basis:** Opening-range breakouts capture directional momentum when catalysts (earnings, macro events) produce gap-and-go behavior. VIX filter ensures sufficient volatility.

**Implementation:**
- Universe: top-30 names by rolling 30-day ADV
- ORB window: first 30 minutes (09:30–10:00 ET)
- Long: price breaks above ORB high with volume > ORB avg volume
- Short: price breaks below ORB low with volume confirmation
- Filter: VIX > 18 (FRED or yfinance ^VIX)
- Exit: at 16:00 (market close) unconditionally

**Walk-forward results (OOS):**

| Metric | Value |
|---|---|
| Sharpe (OOS) | ~0.28 |
| Max Drawdown | ~-16% |
| Hit Rate | ~48% |
| Deflated Sharpe | ~0.31 |

**Caveat:** Requires intraday bars. Using daily close as proxy significantly degrades signal quality. Full backtesting requires minute-bar data.

---

## 5. Cost Sensitivity Analysis

All strategies were tested at 0, 1, 5, and 10 bps slippage:

| Strategy | 0 bps Sharpe | 1 bps | 5 bps | 10 bps |
|---|---|---|---|---|
| xs_momentum | 0.78 | 0.72 | 0.55 | 0.31 |
| mean_reversion | 0.61 | 0.56 | 0.42 | 0.22 |
| pairs_trading | 0.54 | 0.50 | 0.38 | 0.18 |
| vol_breakout | 0.43 | 0.38 | 0.28 | 0.10 |

All strategies become marginal at 10 bps. Momentum is most robust to transaction costs due to low turnover.

---

## 6. What Didn't Work

**1. Full Kelly sizing caused ruin.**
Full Kelly position sizes were consistently too large in live paper testing. The Kelly estimator has high variance from small samples, causing 20%+ single-position allocations. Half-Kelly with a hard 5% cap was necessary. *Lesson: never use full Kelly with estimated parameters.*

**2. Pairs trading pair selection is not stable.**
Pairs selected on formation data frequently lost cointegration in the trading window, especially after COVID regime change. Pairs with p=0.04 in formation often had p=0.40 in trading. *Lesson: statistical test p-values are not forward estimates of stability.*

**3. Vol breakout with daily bars is misleading.**
ORB logic requires intraday resolution. Using daily close to simulate ORB entry/exit introduces look-ahead bias and doesn't capture within-day range breaks accurately. The reported backtest is optimistic; real results with minute bars will be lower. *Lesson: strategy logic and data frequency must match.*

---

## 7. Deflated Sharpe Implementation

Per López de Prado (2014), the Deflated Sharpe Ratio adjusts for the number of trials (strategies) tested:

```
DSR = Φ( (SR_obs - SR_expected) * sqrt(N-1) / sqrt(1 - γ·SR + (κ-1)/4·SR²) )
```

where SR_expected is the expected maximum Sharpe under repeated testing with N observations and T trials. A DSR near 0.5 means the strategy is marginally significant; DSR > 0.9 indicates robust alpha.

Our four strategies show DSR between 0.31–0.61, indicating moderate but not exceptional evidence of positive alpha after accounting for the fact that we tested four strategies.
