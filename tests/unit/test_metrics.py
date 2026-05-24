from __future__ import annotations

import math

import pytest

from trader.eval.metrics import (
    bootstrap_sharpe_ci,
    calmar_ratio,
    deflated_sharpe_ratio,
    full_report,
    hit_rate,
    max_drawdown,
    profit_factor,
    sharpe_ratio,
    sortino_ratio,
)
import numpy as np


def _equity(n: int = 252, drift: float = 0.001) -> list[float]:
    eq = [100_000.0]
    rng = np.random.default_rng(42)
    for _ in range(n):
        r = rng.normal(drift, 0.01)
        eq.append(eq[-1] * (1 + r))
    return eq


def test_sharpe_positive_drift() -> None:
    rets = np.array([0.001] * 252)
    sr = sharpe_ratio(rets)
    assert sr > 0


def test_sharpe_zero_std() -> None:
    rets = np.array([0.0] * 10)
    assert sharpe_ratio(rets) == 0.0


def test_sortino_ratio() -> None:
    rets = np.array([0.002, -0.001, 0.003, -0.0005, 0.001])
    sr = sortino_ratio(rets)
    assert sr > 0


def test_max_drawdown_negative() -> None:
    equity = [100, 110, 90, 95, 105]
    dd = max_drawdown(equity)
    assert dd < 0
    assert abs(dd - (-18.18 / 100)) < 0.01  # roughly -18.18%


def test_max_drawdown_monotone() -> None:
    equity = [100, 110, 120, 130]
    assert max_drawdown(equity) == 0.0


def test_calmar_ratio() -> None:
    eq = _equity(252, 0.001)
    c = calmar_ratio(eq)
    assert c > 0


def test_hit_rate() -> None:
    rets = np.array([1, -1, 1, 1, -1], dtype=float)
    assert hit_rate(rets) == 0.6


def test_profit_factor() -> None:
    rets = np.array([2, -1, 2, -1], dtype=float)
    assert abs(profit_factor(rets) - 2.0) < 0.01


def test_deflated_sharpe_ratio_range() -> None:
    dsr = deflated_sharpe_ratio(sharpe=0.5, n_trials=4, n_obs=252)
    assert 0.0 <= dsr <= 1.0


def test_bootstrap_ci_shape() -> None:
    eq = _equity(252)
    low, high = bootstrap_sharpe_ci(eq, n_bootstrap=100)
    assert low <= high


def test_full_report_keys() -> None:
    eq = _equity(252, 0.001)
    report = full_report(eq)
    expected = ["sharpe", "sortino", "calmar", "max_drawdown", "hit_rate",
                "profit_factor", "deflated_sharpe"]
    for k in expected:
        assert k in report
