"""Portfolio analytics — the language of institutional portfolio management.

Complements the quant-oriented metrics in metrics.py with the vocabulary a PM,
allocator, or analyst recognises immediately:

  - Beta / Alpha / R²         (CAPM regression vs a benchmark)
  - Tracking Error             (annualised vol of active returns)
  - Information Ratio          (active return per unit of active risk)
  - Treynor Ratio              (excess return per unit of systematic risk)
  - Sector exposure series     (how sector weights evolved over time)
  - Brinson-Hood-Beebower      (attribution: allocation + selection + interaction)

All functions accept plain Python lists or numpy arrays; nothing in here requires
a live connection or Alpaca credentials.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd


# ── CAPM regression helpers ───────────────────────────────────────────────────

def _align(
    portfolio_returns: np.ndarray,
    benchmark_returns: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Trim both series to the same length and drop NaN pairs."""
    n = min(len(portfolio_returns), len(benchmark_returns))
    p = np.asarray(portfolio_returns[:n], dtype=float)
    b = np.asarray(benchmark_returns[:n], dtype=float)
    mask = np.isfinite(p) & np.isfinite(b)
    return p[mask], b[mask]


def beta(
    portfolio_returns: np.ndarray | list[float],
    benchmark_returns: np.ndarray | list[float],
) -> float:
    """Market beta via OLS: Cov(Rp, Rm) / Var(Rm).

    A beta of 1.0 means the portfolio moves in lockstep with the benchmark.
    Beta > 1 → amplifies market swings; beta < 1 → defensive; beta < 0 → inverse.
    """
    p, b = _align(np.asarray(portfolio_returns), np.asarray(benchmark_returns))
    if len(p) < 2:
        return float("nan")
    var_b = float(np.var(b, ddof=1))
    if var_b == 0:
        return float("nan")
    return float(np.cov(p, b, ddof=1)[0, 1] / var_b)


def alpha_and_beta(
    portfolio_returns: np.ndarray | list[float],
    benchmark_returns: np.ndarray | list[float],
    periods_per_year: int = 252,
    risk_free_rate: float = 0.0,
) -> dict[str, float]:
    """Full CAPM regression: Rp - Rf = α + β(Rm - Rf) + ε.

    Returns Jensen's alpha (annualised), beta, R², and residual volatility.

    Jensen's alpha is the intercept — the return not explained by market exposure.
    A positive alpha means the strategy earns above what CAPM predicts for its
    level of systematic risk.
    """
    p, b = _align(np.asarray(portfolio_returns), np.asarray(benchmark_returns))
    if len(p) < 3:
        return {"alpha": float("nan"), "beta": float("nan"), "r_squared": float("nan"),
                "residual_vol": float("nan")}

    rf_daily = risk_free_rate / periods_per_year
    excess_p = p - rf_daily
    excess_b = b - rf_daily

    # OLS: excess_p = alpha_daily + beta * excess_b
    X = np.column_stack([np.ones(len(excess_b)), excess_b])
    coeffs, residuals, rank, _ = np.linalg.lstsq(X, excess_p, rcond=None)
    alpha_daily, beta_val = float(coeffs[0]), float(coeffs[1])

    fitted = X @ coeffs
    ss_res = float(np.sum((excess_p - fitted) ** 2))
    ss_tot = float(np.sum((excess_p - np.mean(excess_p)) ** 2))
    r_sq = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    eps = excess_p - fitted
    residual_vol = float(np.std(eps, ddof=2) * math.sqrt(periods_per_year))

    return {
        "alpha": alpha_daily * periods_per_year,   # annualised
        "beta": beta_val,
        "r_squared": r_sq,
        "residual_vol": residual_vol,
    }


def tracking_error(
    portfolio_returns: np.ndarray | list[float],
    benchmark_returns: np.ndarray | list[float],
    periods_per_year: int = 252,
) -> float:
    """Annualised standard deviation of active returns (portfolio − benchmark).

    Tracking error measures how closely a portfolio follows its benchmark.
    An index fund has TE ≈ 0; a high-conviction active fund might have TE > 10%.
    """
    p, b = _align(np.asarray(portfolio_returns), np.asarray(benchmark_returns))
    if len(p) < 2:
        return float("nan")
    active = p - b
    return float(np.std(active, ddof=1) * math.sqrt(periods_per_year))


def information_ratio(
    portfolio_returns: np.ndarray | list[float],
    benchmark_returns: np.ndarray | list[float],
    periods_per_year: int = 252,
) -> float:
    """Annualised active return divided by tracking error.

    The IR answers: "how much excess return are you generating per unit of
    active risk taken?"  IR > 0.5 is considered good; > 1.0 is exceptional.
    Contrast with Sharpe, which measures return per unit of *total* risk.
    """
    p, b = _align(np.asarray(portfolio_returns), np.asarray(benchmark_returns))
    if len(p) < 2:
        return float("nan")
    active = p - b
    te = float(np.std(active, ddof=1))
    if te == 0:
        return float("nan")
    return float(np.mean(active) / te * math.sqrt(periods_per_year))


def treynor_ratio(
    portfolio_returns: np.ndarray | list[float],
    benchmark_returns: np.ndarray | list[float],
    periods_per_year: int = 252,
    risk_free_rate: float = 0.0,
) -> float:
    """Excess return per unit of systematic risk (beta).

    Unlike Sharpe (which penalises all volatility), Treynor only penalises
    market-correlated risk — useful when comparing a strategy that is part of a
    diversified portfolio where idiosyncratic risk can be diversified away.
    """
    p, b = _align(np.asarray(portfolio_returns), np.asarray(benchmark_returns))
    if len(p) < 2:
        return float("nan")
    b_val = beta(p, b)
    if not math.isfinite(b_val) or b_val == 0:
        return float("nan")
    rf_daily = risk_free_rate / periods_per_year
    ann_excess_return = (float(np.mean(p)) - rf_daily) * periods_per_year
    return ann_excess_return / b_val


def benchmark_returns_from_equity(
    portfolio_equity: list[float],
    benchmark_equity: list[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Convert two equity curves to return series of equal length."""
    def _to_rets(eq: list[float]) -> np.ndarray:
        arr = np.array(eq, dtype=float)
        rets = np.diff(arr) / arr[:-1]
        return rets[np.isfinite(rets)]
    return _to_rets(portfolio_equity), _to_rets(benchmark_equity)


# ── Sector exposure ───────────────────────────────────────────────────────────

@dataclass
class SectorSnapshot:
    """Portfolio sector weights at a single point in time."""
    date: str
    weights: dict[str, float]   # {sector_name: fraction of portfolio NAV}
    gross_exposure: float       # sum of absolute weights


def compute_sector_exposure(
    position_snapshots: list[tuple[str, dict[str, float]]],
    sector_map: dict[str, str],
    unknown_sector: str = "Other",
) -> list[SectorSnapshot]:
    """Convert a sequence of (date, {symbol: dollar_value}) snapshots to sector weights.

    Args:
        position_snapshots: list of (date_str, {symbol: dollar_market_value})
        sector_map: {symbol: GICS_sector_name}
        unknown_sector: label for symbols not in sector_map

    Returns:
        List of SectorSnapshot — one per date — with fractional sector weights.

    Usage:
        snapshots = [("2024-01-02", {"AAPL": 5000, "JPM": 3000, "XOM": 2000}), ...]
        sector_map = {"AAPL": "Technology", "JPM": "Financials", "XOM": "Energy"}
        exposure = compute_sector_exposure(snapshots, sector_map)
    """
    result: list[SectorSnapshot] = []
    for date_str, positions in position_snapshots:
        sector_values: dict[str, float] = {}
        total_gross = sum(abs(v) for v in positions.values())
        for symbol, value in positions.items():
            sector = sector_map.get(symbol, unknown_sector)
            sector_values[sector] = sector_values.get(sector, 0.0) + abs(value)
        if total_gross > 0:
            weights = {s: v / total_gross for s, v in sector_values.items()}
        else:
            weights = {}
        result.append(SectorSnapshot(date=date_str, weights=weights, gross_exposure=total_gross))
    return result


def sector_exposure_summary(
    snapshots: list[SectorSnapshot],
) -> dict[str, dict[str, float]]:
    """Aggregate sector exposure statistics across all snapshots.

    Returns {sector: {"mean": ..., "max": ..., "min": ..., "std": ...}}.
    """
    all_sectors: set[str] = set()
    for s in snapshots:
        all_sectors.update(s.weights.keys())

    summary: dict[str, dict[str, float]] = {}
    for sector in sorted(all_sectors):
        series = [s.weights.get(sector, 0.0) for s in snapshots]
        arr = np.array(series)
        summary[sector] = {
            "mean": float(np.mean(arr)),
            "max": float(np.max(arr)),
            "min": float(np.min(arr)),
            "std": float(np.std(arr, ddof=1) if len(arr) > 1 else 0.0),
        }
    return summary


# ── Brinson-Hood-Beebower attribution ─────────────────────────────────────────

@dataclass
class BrinsonSectorResult:
    """Per-sector Brinson attribution for a single period."""
    sector: str
    portfolio_weight: float      # wp_i
    benchmark_weight: float      # wb_i
    portfolio_return: float      # rp_i  (portfolio's return within this sector)
    benchmark_sector_return: float  # rb_i (benchmark's return within this sector)
    benchmark_total_return: float   # rb   (total benchmark return, same for all sectors)

    # The three BHB effects
    allocation_effect: float = field(init=False)
    selection_effect: float = field(init=False)
    interaction_effect: float = field(init=False)
    total_contribution: float = field(init=False)

    def __post_init__(self) -> None:
        wp = self.portfolio_weight
        wb = self.benchmark_weight
        rp_i = self.portfolio_return
        rb_i = self.benchmark_sector_return
        rb = self.benchmark_total_return

        # Allocation: did we overweight sectors that beat the total benchmark?
        self.allocation_effect = (wp - wb) * (rb_i - rb)

        # Selection: within each sector, did we pick stocks that beat the sector?
        self.selection_effect = wb * (rp_i - rb_i)

        # Interaction: combined effect of tilting and picking in the same sectors
        self.interaction_effect = (wp - wb) * (rp_i - rb_i)

        self.total_contribution = (
            self.allocation_effect + self.selection_effect + self.interaction_effect
        )


@dataclass
class BrinsonAttribution:
    """Full Brinson-Hood-Beebower attribution for a single measurement period."""
    sectors: list[BrinsonSectorResult]

    # Totals across all sectors
    total_allocation: float = field(init=False)
    total_selection: float = field(init=False)
    total_interaction: float = field(init=False)
    total_active_return: float = field(init=False)

    # Benchmark total return (rb) and portfolio total return (rp)
    benchmark_return: float = field(init=False)
    portfolio_return: float = field(init=False)

    def __post_init__(self) -> None:
        self.total_allocation = sum(s.allocation_effect for s in self.sectors)
        self.total_selection = sum(s.selection_effect for s in self.sectors)
        self.total_interaction = sum(s.interaction_effect for s in self.sectors)
        self.total_active_return = (
            self.total_allocation + self.total_selection + self.total_interaction
        )
        if self.sectors:
            rb = self.sectors[0].benchmark_total_return
            self.benchmark_return = rb
            self.portfolio_return = rb + self.total_active_return
        else:
            self.benchmark_return = 0.0
            self.portfolio_return = 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "total_active_return": self.total_active_return,
            "total_allocation_effect": self.total_allocation,
            "total_selection_effect": self.total_selection,
            "total_interaction_effect": self.total_interaction,
            "benchmark_return": self.benchmark_return,
            "portfolio_return": self.portfolio_return,
            "sectors": [
                {
                    "sector": s.sector,
                    "portfolio_weight": s.portfolio_weight,
                    "benchmark_weight": s.benchmark_weight,
                    "allocation_effect": s.allocation_effect,
                    "selection_effect": s.selection_effect,
                    "interaction_effect": s.interaction_effect,
                    "total_contribution": s.total_contribution,
                }
                for s in self.sectors
            ],
        }


def brinson_attribution(
    portfolio_sector_weights: dict[str, float],
    benchmark_sector_weights: dict[str, float],
    portfolio_sector_returns: dict[str, float],
    benchmark_sector_returns: dict[str, float],
) -> BrinsonAttribution:
    """Compute Brinson-Hood-Beebower attribution for a single period.

    Args:
        portfolio_sector_weights:  {sector: fraction of portfolio NAV},  sums to ≈ 1
        benchmark_sector_weights:  {sector: fraction of benchmark NAV}, sums to ≈ 1
        portfolio_sector_returns:  {sector: portfolio's return within that sector}
        benchmark_sector_returns:  {sector: benchmark's return within that sector}

    Returns:
        BrinsonAttribution with per-sector allocation/selection/interaction effects
        and aggregate totals.

    Example (monthly rebalance, Technology tilt):
        portfolio_sector_weights  = {"Technology": 0.35, "Financials": 0.25, "Healthcare": 0.40}
        benchmark_sector_weights  = {"Technology": 0.28, "Financials": 0.13, "Healthcare": 0.13}
        portfolio_sector_returns  = {"Technology": 0.04, "Financials": 0.01, "Healthcare": 0.02}
        benchmark_sector_returns  = {"Technology": 0.03, "Financials": 0.01, "Healthcare": 0.015}
        result = brinson_attribution(...)
        # allocation_effect["Technology"] = (0.35-0.28)*(0.03-rb)
        # selection_effect["Technology"]  = 0.28*(0.04-0.03)
    """
    # Total benchmark return: weighted sum of sector benchmark returns
    all_sectors = sorted(set(portfolio_sector_weights) | set(benchmark_sector_weights))
    rb = sum(
        benchmark_sector_weights.get(s, 0.0) * benchmark_sector_returns.get(s, 0.0)
        for s in all_sectors
    )

    sector_results: list[BrinsonSectorResult] = []
    for sector in all_sectors:
        wp = portfolio_sector_weights.get(sector, 0.0)
        wb = benchmark_sector_weights.get(sector, 0.0)
        rp_i = portfolio_sector_returns.get(sector, 0.0)
        rb_i = benchmark_sector_returns.get(sector, 0.0)
        sector_results.append(BrinsonSectorResult(
            sector=sector,
            portfolio_weight=wp,
            benchmark_weight=wb,
            portfolio_return=rp_i,
            benchmark_sector_return=rb_i,
            benchmark_total_return=rb,
        ))

    return BrinsonAttribution(sectors=sector_results)


def brinson_multi_period(
    periods: list[dict[str, dict[str, float]]],
) -> dict[str, object]:
    """Aggregate Brinson attribution across multiple periods.

    Each period dict must have keys:
        "portfolio_weights", "benchmark_weights",
        "portfolio_returns", "benchmark_returns"
    (each a {sector: float} mapping).

    Returns cumulative allocation, selection, interaction effects and a
    per-period breakdown.
    """
    per_period: list[dict[str, object]] = []
    cum_allocation = 0.0
    cum_selection = 0.0
    cum_interaction = 0.0

    for period in periods:
        result = brinson_attribution(
            period["portfolio_weights"],
            period["benchmark_weights"],
            period["portfolio_returns"],
            period["benchmark_returns"],
        )
        d = result.to_dict()
        per_period.append(d)
        cum_allocation += float(d["total_allocation_effect"])
        cum_selection += float(d["total_selection_effect"])
        cum_interaction += float(d["total_interaction_effect"])

    return {
        "cumulative_allocation_effect": cum_allocation,
        "cumulative_selection_effect": cum_selection,
        "cumulative_interaction_effect": cum_interaction,
        "cumulative_active_return": cum_allocation + cum_selection + cum_interaction,
        "n_periods": len(periods),
        "per_period": per_period,
    }


# ── Combined portfolio analytics report ───────────────────────────────────────

def portfolio_analytics_report(
    portfolio_returns: np.ndarray | list[float],
    benchmark_returns: np.ndarray | list[float],
    periods_per_year: int = 252,
    risk_free_rate: float = 0.0,
) -> dict[str, float]:
    """One-call summary of all benchmark-relative analytics.

    Returns a flat dict suitable for printing or JSON serialisation.
    All return figures are annualised.
    """
    p = np.asarray(portfolio_returns, dtype=float)
    b = np.asarray(benchmark_returns, dtype=float)

    capm = alpha_and_beta(p, b, periods_per_year, risk_free_rate)
    te = tracking_error(p, b, periods_per_year)
    ir = information_ratio(p, b, periods_per_year)
    tr = treynor_ratio(p, b, periods_per_year, risk_free_rate)

    # Up/down capture ratios
    p_a, b_a = _align(p, b)
    up_mask = b_a > 0
    down_mask = b_a < 0
    up_capture = (
        float(np.mean(p_a[up_mask])) / float(np.mean(b_a[up_mask]))
        if up_mask.any() and float(np.mean(b_a[up_mask])) != 0
        else float("nan")
    )
    down_capture = (
        float(np.mean(p_a[down_mask])) / float(np.mean(b_a[down_mask]))
        if down_mask.any() and float(np.mean(b_a[down_mask])) != 0
        else float("nan")
    )

    return {
        "alpha_annualised": capm["alpha"],
        "beta": capm["beta"],
        "r_squared": capm["r_squared"],
        "residual_vol_annualised": capm["residual_vol"],
        "tracking_error_annualised": te,
        "information_ratio": ir,
        "treynor_ratio": tr,
        "up_capture_ratio": up_capture,
        "down_capture_ratio": down_capture,
    }
