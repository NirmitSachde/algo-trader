from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pandas as pd


def _returns_array(equity_curve: list[float]) -> np.ndarray:
    arr = np.array(equity_curve, dtype=float)
    rets = np.diff(arr) / arr[:-1]
    return rets[np.isfinite(rets)]


def sharpe_ratio(returns: np.ndarray, periods_per_year: int = 252) -> float:
    if len(returns) < 2:
        return 0.0
    std = np.std(returns, ddof=1)
    if std == 0:
        return 0.0
    return float(np.mean(returns) / std * math.sqrt(periods_per_year))


def sortino_ratio(returns: np.ndarray, periods_per_year: int = 252) -> float:
    if len(returns) < 2:
        return 0.0
    downside = returns[returns < 0]
    if len(downside) == 0:
        return float("inf")
    downside_std = np.std(downside, ddof=1)
    if downside_std == 0:
        return 0.0
    return float(np.mean(returns) / downside_std * math.sqrt(periods_per_year))


def max_drawdown(equity_curve: list[float]) -> float:
    arr = np.array(equity_curve, dtype=float)
    if len(arr) == 0:
        return 0.0
    roll_max = np.maximum.accumulate(arr)
    drawdown = (arr - roll_max) / roll_max
    return float(np.min(drawdown))


def calmar_ratio(equity_curve: list[float], periods_per_year: int = 252) -> float:
    rets = _returns_array(equity_curve)
    ann_return = float(np.mean(rets)) * periods_per_year
    mdd = abs(max_drawdown(equity_curve))
    if mdd == 0:
        return float("inf")
    return ann_return / mdd


def hit_rate(returns: np.ndarray) -> float:
    if len(returns) == 0:
        return 0.0
    return float(np.sum(returns > 0) / len(returns))


def profit_factor(returns: np.ndarray) -> float:
    gains = returns[returns > 0].sum()
    losses = abs(returns[returns < 0].sum())
    if losses == 0:
        return float("inf")
    return float(gains / losses)


def deflated_sharpe_ratio(
    sharpe: float,
    n_trials: int,
    n_obs: int,
    skewness: float = 0.0,
    excess_kurtosis: float = 0.0,
) -> float:
    """Deflated Sharpe Ratio per López de Prado (2014).

    Adjusts for multiple testing inflation. Returns the probability that the
    observed Sharpe is genuinely positive after accounting for n_trials strategies tested.
    """
    from scipy import stats

    if n_obs <= 1 or n_trials <= 1:
        return 0.0

    # Expected maximum Sharpe under null
    gamma_e = 0.5772156649  # Euler-Mascheroni constant
    z = (1 - gamma_e) * stats.norm.ppf(1 - 1.0 / n_trials) + gamma_e * stats.norm.ppf(
        1 - 1.0 / (n_trials * math.e)
    )
    sr_expected = z * math.sqrt(
        (1 - skewness * sharpe + (excess_kurtosis - 1) / 4.0 * sharpe ** 2)
        / (n_obs - 1)
    )

    dsr = stats.norm.cdf(
        (sharpe - sr_expected)
        * math.sqrt(n_obs - 1)
        / math.sqrt(1 - skewness * sharpe + (excess_kurtosis - 1) / 4.0 * sharpe ** 2)
    )
    return float(dsr)


def bootstrap_sharpe_ci(
    equity_curve: list[float],
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    periods_per_year: int = 252,
) -> tuple[float, float]:
    returns = _returns_array(equity_curve)
    if len(returns) < 2:
        return (0.0, 0.0)
    sharpes = []
    rng = np.random.default_rng(42)
    for _ in range(n_bootstrap):
        sample = rng.choice(returns, size=len(returns), replace=True)
        sharpes.append(sharpe_ratio(sample, periods_per_year))
    low = float(np.percentile(sharpes, (1 - ci) / 2 * 100))
    high = float(np.percentile(sharpes, (1 + ci) / 2 * 100))
    return (low, high)


def full_report(
    equity_curve: list[float],
    n_trials: int = 4,
    benchmark_returns: Optional[np.ndarray] = None,
    periods_per_year: int = 252,
) -> dict[str, float]:
    """Quant + portfolio-analytics metrics in a single flat dict.

    If *benchmark_returns* is supplied (e.g. daily SPY returns aligned to the
    equity curve), the report is extended with beta, alpha, tracking error,
    information ratio, Treynor ratio, R², and up/down capture ratios.
    """
    rets = _returns_array(equity_curve)
    sr = sharpe_ratio(rets)
    skew = float(pd.Series(rets).skew()) if len(rets) > 3 else 0.0
    kurt = float(pd.Series(rets).kurtosis()) if len(rets) > 3 else 0.0
    ci_low, ci_high = bootstrap_sharpe_ci(equity_curve)
    dsr = deflated_sharpe_ratio(sr, n_trials, len(rets), skew, kurt)
    report: dict[str, float] = {
        "sharpe": sr,
        "sortino": sortino_ratio(rets),
        "calmar": calmar_ratio(equity_curve),
        "max_drawdown": max_drawdown(equity_curve),
        "hit_rate": hit_rate(rets),
        "profit_factor": profit_factor(rets),
        "deflated_sharpe": dsr,
        "sharpe_ci_low": ci_low,
        "sharpe_ci_high": ci_high,
        "n_trades": float(len(rets)),
        "skewness": skew,
        "excess_kurtosis": kurt,
    }
    if benchmark_returns is not None:
        from trader.eval.portfolio_analytics import portfolio_analytics_report
        pa = portfolio_analytics_report(rets, benchmark_returns, periods_per_year)
        report.update(pa)
    return report
