from __future__ import annotations

from datetime import datetime, timedelta

from trader.events.types import Bar, Direction, MarketEvent
from trader.strategies.base import Strategy
from trader.strategies.mean_reversion import MeanReversionBollinger
from trader.strategies.pairs_trading import PairsTrading, _half_life
from trader.strategies.vol_breakout import VolatilityBreakout
from trader.strategies.xs_momentum import CrossSectionalMomentum

import numpy as np


# ── Strategy Protocol ─────────────────────────────────────────────────────────

def test_mean_reversion_is_strategy() -> None:
    strat = MeanReversionBollinger()
    assert isinstance(strat, Strategy)


def test_xs_momentum_is_strategy() -> None:
    strat = CrossSectionalMomentum()
    assert isinstance(strat, Strategy)


# ── Pairs Trading ─────────────────────────────────────────────────────────────

def test_half_life_positive() -> None:
    rng = np.random.default_rng(0)
    spread = np.cumsum(rng.normal(0, 0.1, 200)) * 0.2
    # OU process with fast mean-reversion
    for i in range(1, len(spread)):
        spread[i] = spread[i - 1] * 0.9 + rng.normal(0, 0.1)
    hl = _half_life(spread)
    assert hl > 0


def test_pairs_trading_warmup() -> None:
    strat = PairsTrading(formation_days=30, trading_days=10)
    assert strat.warmup_days() >= 40


def test_pairs_trading_reset() -> None:
    strat = PairsTrading(formation_days=5, trading_days=5)
    dt = datetime(2024, 1, 2)
    for sym in ["A", "B"]:
        for i in range(10):
            bar = Bar(open=100, high=101, low=99, close=100 + i * 0.1, volume=1e6)
            strat.on_market_event(MarketEvent(symbol=sym, timestamp=dt + timedelta(days=i), bar=bar))
    strat.reset()
    assert strat._prices == {}
    assert strat._phase_day == 0


def test_pairs_trading_runs_without_error() -> None:
    strat = PairsTrading(formation_days=10, trading_days=5)
    dt = datetime(2024, 1, 2)
    signals = []
    for sym in ["AAA", "BBB"]:
        for i in range(20):
            close = 100.0 + (i * 0.5 if sym == "AAA" else i * 0.4)
            bar = Bar(open=close * 0.99, high=close * 1.01, low=close * 0.98, close=close, volume=1e6)
            sigs = strat.on_market_event(MarketEvent(symbol=sym, timestamp=dt + timedelta(days=i), bar=bar))
            signals.extend(sigs)
    # just verify no exception and signals have correct types
    assert all(s.direction in (Direction.LONG, Direction.SHORT, Direction.FLAT) for s in signals)


# ── Vol Breakout ──────────────────────────────────────────────────────────────

def test_vol_breakout_warmup() -> None:
    strat = VolatilityBreakout()
    assert strat.warmup_days() >= 1


def test_vol_breakout_reset() -> None:
    strat = VolatilityBreakout()
    strat._current_date = "2024-01-02"
    strat._open_trades["AAPL"] = "long"
    strat.reset()
    assert strat._open_trades == {}
    assert strat._current_date is None


def test_vol_breakout_builds_orb_range() -> None:
    strat = VolatilityBreakout(orb_minutes=30, vix_threshold=0.0)  # vix threshold=0 so it always fires
    dt = datetime(2024, 1, 2, 9, 30)  # 9:30 AM
    # feed bars during ORB window
    for m in range(30):
        bar = Bar(open=100, high=100 + m * 0.1, low=99, close=100, volume=1e6)
        strat.on_market_event(MarketEvent(symbol="AAPL", timestamp=dt + timedelta(minutes=m), bar=bar))

    assert "AAPL" in strat._daily_ranges
    assert float(strat._daily_ranges["AAPL"]["high"]) > 100.0


def test_vol_breakout_eod_closes_trade() -> None:
    strat = VolatilityBreakout(vix_threshold=0.0)
    strat._current_date = "2024-01-02"
    strat._open_trades["AAPL"] = "long"
    dt = datetime(2024, 1, 2, 16, 0)
    bar = Bar(open=100, high=101, low=99, close=100, volume=1e6)
    signals = strat.on_market_event(MarketEvent(symbol="AAPL", timestamp=dt, bar=bar))
    assert any(s.direction == Direction.FLAT for s in signals)
    assert "AAPL" not in strat._open_trades


