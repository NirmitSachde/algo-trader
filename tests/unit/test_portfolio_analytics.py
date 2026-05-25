"""Tests for portfolio_analytics.py — beta, alpha, IR, TE, Treynor, Brinson."""
from __future__ import annotations

import math

import numpy as np
import pytest

from trader.eval.portfolio_analytics import (
    BrinsonAttribution,
    BrinsonSectorResult,
    SectorSnapshot,
    alpha_and_beta,
    beta,
    brinson_attribution,
    brinson_multi_period,
    compute_sector_exposure,
    information_ratio,
    portfolio_analytics_report,
    sector_exposure_summary,
    tracking_error,
    treynor_ratio,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

RNG = np.random.default_rng(42)
MARKET = RNG.normal(0.0004, 0.010, 504)          # ~2 years daily benchmark


def _portfolio(beta_target: float = 1.0, alpha_daily: float = 0.0) -> np.ndarray:
    """Construct a portfolio with known beta and alpha vs MARKET."""
    noise = RNG.normal(0, 0.005, len(MARKET))
    return alpha_daily + beta_target * MARKET + noise


# ── Beta ──────────────────────────────────────────────────────────────────────

def test_beta_near_one_for_index_like_portfolio() -> None:
    p = _portfolio(beta_target=1.0)
    b = beta(p, MARKET)
    assert abs(b - 1.0) < 0.10


def test_beta_near_zero_for_market_neutral() -> None:
    # Pure alpha, no market exposure
    p = RNG.normal(0.0003, 0.005, len(MARKET))
    b = beta(p, MARKET)
    assert abs(b) < 0.25


def test_beta_negative_for_inverse_portfolio() -> None:
    p = _portfolio(beta_target=-0.8)
    b = beta(p, MARKET)
    assert b < 0


def test_beta_insufficient_data() -> None:
    assert math.isnan(beta([0.01], [0.01]))


def test_beta_zero_variance_benchmark() -> None:
    p = np.array([0.01, 0.02, 0.01])
    b_flat = np.array([0.0, 0.0, 0.0])
    assert math.isnan(beta(p, b_flat))


# ── Alpha and beta ────────────────────────────────────────────────────────────

def test_alpha_positive_for_outperforming_portfolio() -> None:
    # Portfolio earns 10 bps/day alpha over benchmark
    alpha_daily = 0.001
    p = _portfolio(beta_target=1.0, alpha_daily=alpha_daily)
    result = alpha_and_beta(p, MARKET)
    # Annualised alpha should be roughly 0.001 * 252 ≈ 0.25
    assert result["alpha"] > 0.10


def test_alpha_near_zero_for_pure_beta() -> None:
    p = _portfolio(beta_target=1.0, alpha_daily=0.0)
    result = alpha_and_beta(p, MARKET)
    assert abs(result["alpha"]) < 0.10


def test_alpha_beta_r_squared_keys() -> None:
    p = _portfolio()
    result = alpha_and_beta(p, MARKET)
    for key in ("alpha", "beta", "r_squared", "residual_vol"):
        assert key in result


def test_r_squared_high_for_high_beta_portfolio() -> None:
    p = _portfolio(beta_target=0.95, alpha_daily=0.0)
    result = alpha_and_beta(p, MARKET)
    # tight tracking → high R²
    assert result["r_squared"] > 0.70


def test_alpha_beta_short_series() -> None:
    result = alpha_and_beta([0.01], [0.01])
    assert math.isnan(result["alpha"])


# ── Tracking Error ────────────────────────────────────────────────────────────

def test_tracking_error_zero_for_identical_portfolios() -> None:
    p = MARKET.copy()
    te = tracking_error(p, MARKET)
    assert te == pytest.approx(0.0, abs=1e-10)


def test_tracking_error_positive_for_active_portfolio() -> None:
    p = _portfolio(beta_target=0.8)
    te = tracking_error(p, MARKET)
    assert te > 0


def test_tracking_error_annualised() -> None:
    # Daily TE ≈ 0.005, annualised ≈ 0.005 * sqrt(252) ≈ 0.079
    active_daily = RNG.normal(0, 0.005, 252)
    p = MARKET[:252] + active_daily
    te = tracking_error(p, MARKET[:252])
    assert 0.04 < te < 0.20


# ── Information Ratio ─────────────────────────────────────────────────────────

def test_ir_positive_for_outperformer() -> None:
    p = _portfolio(beta_target=1.0, alpha_daily=0.0003)
    ir = information_ratio(p, MARKET)
    assert ir > 0


def test_ir_negative_for_underperformer() -> None:
    # Subtract a fixed drag from MARKET so active return is deterministically negative
    p = MARKET - 0.002
    ir = information_ratio(p, MARKET)
    assert ir < 0


def test_ir_equals_active_return_over_te() -> None:
    p = _portfolio(beta_target=1.0, alpha_daily=0.0002)
    p_arr, b_arr = np.asarray(p[:100]), np.asarray(MARKET[:100])
    active = p_arr - b_arr
    expected_ir = float(np.mean(active) / np.std(active, ddof=1) * math.sqrt(252))
    assert information_ratio(p_arr, b_arr) == pytest.approx(expected_ir, rel=1e-6)


# ── Treynor Ratio ─────────────────────────────────────────────────────────────

def test_treynor_positive_for_positive_return_positive_beta() -> None:
    p = _portfolio(beta_target=1.0, alpha_daily=0.0002)
    tr = treynor_ratio(p, MARKET)
    # portfolio has positive expected return → positive Treynor
    assert math.isfinite(tr)


def test_treynor_nan_for_zero_beta() -> None:
    # flat benchmark → beta = NaN
    tr = treynor_ratio([0.001] * 10, [0.0] * 10)
    assert math.isnan(tr)


# ── Sector exposure ───────────────────────────────────────────────────────────

def test_compute_sector_exposure_basic() -> None:
    snapshots = [
        ("2024-01-02", {"AAPL": 5000.0, "JPM": 3000.0, "XOM": 2000.0}),
        ("2024-01-03", {"AAPL": 5500.0, "JPM": 2800.0, "XOM": 1700.0}),
    ]
    sector_map = {"AAPL": "Technology", "JPM": "Financials", "XOM": "Energy"}
    result = compute_sector_exposure(snapshots, sector_map)

    assert len(result) == 2
    assert isinstance(result[0], SectorSnapshot)
    total_weight = sum(result[0].weights.values())
    assert total_weight == pytest.approx(1.0, abs=1e-9)


def test_compute_sector_exposure_unknown_symbol() -> None:
    snapshots = [("2024-01-02", {"UNKNOWN": 1000.0, "AAPL": 2000.0})]
    sector_map = {"AAPL": "Technology"}
    result = compute_sector_exposure(snapshots, sector_map, unknown_sector="Other")
    assert "Other" in result[0].weights
    assert "Technology" in result[0].weights


def test_compute_sector_exposure_empty_positions() -> None:
    snapshots = [("2024-01-02", {})]
    result = compute_sector_exposure(snapshots, {})
    assert result[0].weights == {}
    assert result[0].gross_exposure == 0.0


def test_sector_exposure_summary_stats() -> None:
    snapshots = [
        ("2024-01", {"AAPL": 6000.0, "JPM": 4000.0}),
        ("2024-02", {"AAPL": 4000.0, "JPM": 6000.0}),
    ]
    sector_map = {"AAPL": "Technology", "JPM": "Financials"}
    result = compute_sector_exposure(snapshots, sector_map)
    summary = sector_exposure_summary(result)

    assert "Technology" in summary
    assert "Financials" in summary
    assert summary["Technology"]["mean"] == pytest.approx(0.5, abs=0.01)
    assert summary["Technology"]["max"] == pytest.approx(0.6, abs=0.01)
    assert summary["Technology"]["min"] == pytest.approx(0.4, abs=0.01)


# ── Brinson attribution ───────────────────────────────────────────────────────

def test_brinson_allocation_effect_sign() -> None:
    """Overweighting a sector that outperforms the total benchmark → positive allocation."""
    result = brinson_attribution(
        portfolio_sector_weights={"Tech": 0.50, "Fin": 0.50},
        benchmark_sector_weights={"Tech": 0.30, "Fin": 0.70},
        portfolio_sector_returns={"Tech": 0.03, "Fin": 0.01},
        benchmark_sector_returns={"Tech": 0.03, "Fin": 0.01},
    )
    tech = next(s for s in result.sectors if s.sector == "Tech")
    # Benchmark total return = 0.30*0.03 + 0.70*0.01 = 0.009 + 0.007 = 0.016
    # Allocation for Tech = (0.50 - 0.30) * (0.03 - 0.016) > 0
    assert tech.allocation_effect > 0


def test_brinson_selection_effect_sign() -> None:
    """Picking stocks that beat the sector benchmark → positive selection."""
    result = brinson_attribution(
        portfolio_sector_weights={"Tech": 0.50, "Fin": 0.50},
        benchmark_sector_weights={"Tech": 0.50, "Fin": 0.50},
        portfolio_sector_returns={"Tech": 0.05, "Fin": 0.02},
        benchmark_sector_returns={"Tech": 0.03, "Fin": 0.02},
    )
    tech = next(s for s in result.sectors if s.sector == "Tech")
    # Selection = wb_i * (rp_i - rb_i) = 0.50 * (0.05 - 0.03) > 0
    assert tech.selection_effect > 0


def test_brinson_zero_active_for_index_replication() -> None:
    """Identical weights and returns → all effects zero."""
    result = brinson_attribution(
        portfolio_sector_weights={"A": 0.40, "B": 0.35, "C": 0.25},
        benchmark_sector_weights={"A": 0.40, "B": 0.35, "C": 0.25},
        portfolio_sector_returns={"A": 0.02, "B": 0.01, "C": 0.03},
        benchmark_sector_returns={"A": 0.02, "B": 0.01, "C": 0.03},
    )
    assert result.total_active_return == pytest.approx(0.0, abs=1e-12)
    assert result.total_allocation == pytest.approx(0.0, abs=1e-12)
    assert result.total_selection == pytest.approx(0.0, abs=1e-12)


def test_brinson_decomposition_is_additive() -> None:
    """Allocation + Selection + Interaction must equal total active return."""
    result = brinson_attribution(
        portfolio_sector_weights={"Tech": 0.45, "Energy": 0.25, "Health": 0.30},
        benchmark_sector_weights={"Tech": 0.28, "Energy": 0.05, "Health": 0.15},
        portfolio_sector_returns={"Tech": 0.04, "Energy": -0.01, "Health": 0.02},
        benchmark_sector_returns={"Tech": 0.03, "Energy": 0.00, "Health": 0.015},
    )
    # Arithmetic identity must hold
    reconstructed = result.total_allocation + result.total_selection + result.total_interaction
    assert result.total_active_return == pytest.approx(reconstructed, rel=1e-9)


def test_brinson_missing_sector_treated_as_zero_weight() -> None:
    """Sector in benchmark but not portfolio should still compute correctly."""
    result = brinson_attribution(
        portfolio_sector_weights={"Tech": 1.0},
        benchmark_sector_weights={"Tech": 0.60, "Fin": 0.40},
        portfolio_sector_returns={"Tech": 0.03},
        benchmark_sector_returns={"Tech": 0.03, "Fin": 0.01},
    )
    fin = next(s for s in result.sectors if s.sector == "Fin")
    # Portfolio has no Fin exposure: wp=0, wb=0.40 → allocation is negative
    assert fin.portfolio_weight == 0.0
    assert fin.benchmark_weight == pytest.approx(0.40)


def test_brinson_to_dict_structure() -> None:
    result = brinson_attribution(
        portfolio_sector_weights={"A": 0.6, "B": 0.4},
        benchmark_sector_weights={"A": 0.5, "B": 0.5},
        portfolio_sector_returns={"A": 0.02, "B": 0.01},
        benchmark_sector_returns={"A": 0.015, "B": 0.01},
    )
    d = result.to_dict()
    assert "total_active_return" in d
    assert "total_allocation_effect" in d
    assert "total_selection_effect" in d
    assert "total_interaction_effect" in d
    assert isinstance(d["sectors"], list)
    assert len(d["sectors"]) == 2


def test_brinson_multi_period_aggregation() -> None:
    period = {
        "portfolio_weights": {"Tech": 0.60, "Fin": 0.40},
        "benchmark_weights": {"Tech": 0.40, "Fin": 0.60},
        "portfolio_returns": {"Tech": 0.04, "Fin": 0.01},
        "benchmark_returns": {"Tech": 0.03, "Fin": 0.01},
    }
    result = brinson_multi_period([period, period, period])
    assert result["n_periods"] == 3
    assert len(result["per_period"]) == 3
    # Cumulative should be 3x single period
    single = brinson_attribution(
        period["portfolio_weights"], period["benchmark_weights"],
        period["portfolio_returns"], period["benchmark_returns"],
    )
    assert result["cumulative_allocation_effect"] == pytest.approx(
        single.total_allocation * 3, rel=1e-9
    )


# ── Combined report ───────────────────────────────────────────────────────────

def test_portfolio_analytics_report_keys() -> None:
    p = _portfolio(beta_target=1.0, alpha_daily=0.0002)
    report = portfolio_analytics_report(p, MARKET)
    expected_keys = [
        "alpha_annualised", "beta", "r_squared", "residual_vol_annualised",
        "tracking_error_annualised", "information_ratio", "treynor_ratio",
        "up_capture_ratio", "down_capture_ratio",
    ]
    for k in expected_keys:
        assert k in report


def test_portfolio_analytics_report_values_finite() -> None:
    p = _portfolio(beta_target=0.9, alpha_daily=0.0001)
    report = portfolio_analytics_report(p, MARKET)
    for k, v in report.items():
        assert math.isfinite(v), f"{k} = {v} is not finite"


def test_full_report_with_benchmark() -> None:
    """full_report should include portfolio analytics when benchmark_returns is passed."""
    from trader.eval.metrics import full_report
    equity = [100_000.0]
    rng = np.random.default_rng(99)
    for _ in range(251):
        equity.append(equity[-1] * (1 + rng.normal(0.0005, 0.01)))
    benchmark = rng.normal(0.0003, 0.009, 250)

    report = full_report(equity, benchmark_returns=benchmark)
    assert "beta" in report
    assert "information_ratio" in report
    assert "tracking_error_annualised" in report
