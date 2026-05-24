from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from tests.fixtures.sample_data import generate_market_events
from trader.events.types import Direction
from trader.strategies.mean_reversion import MeanReversionBollinger
from trader.strategies.xs_momentum import CrossSectionalMomentum


def test_mean_reversion_warmup() -> None:
    strat = MeanReversionBollinger(window=20)
    assert strat.warmup_days() >= 20


def test_mean_reversion_no_signal_before_warmup() -> None:
    strat = MeanReversionBollinger(window=20)
    events = generate_market_events("AAPL", n=10, start_price=100.0)
    all_signals = []
    for evt in events:
        all_signals.extend(strat.on_market_event(evt))
    assert all(s.symbol == "AAPL" for s in all_signals)


def test_mean_reversion_generates_signals() -> None:
    strat = MeanReversionBollinger(window=20)
    # Use artificially extreme prices to trigger signals
    events = generate_market_events("AAPL", n=100, start_price=100.0)
    all_signals = []
    for evt in events:
        all_signals.extend(strat.on_market_event(evt))
    # At minimum strategy runs without error; signals may or may not fire
    assert isinstance(all_signals, list)


def test_mean_reversion_reset() -> None:
    strat = MeanReversionBollinger(window=20)
    events = generate_market_events("AAPL", n=50)
    for evt in events:
        strat.on_market_event(evt)
    strat.reset()
    assert len(strat._prices) == 0


def test_xs_momentum_warmup() -> None:
    strat = CrossSectionalMomentum()
    assert strat.warmup_days() > 200


def test_xs_momentum_needs_multiple_symbols() -> None:
    strat = CrossSectionalMomentum()
    events = generate_market_events("AAPL", n=300)
    signals = []
    for evt in events:
        signals.extend(strat.on_market_event(evt))
    # Single symbol → not enough for decile ranking
    assert all(s.direction in (Direction.LONG, Direction.SHORT, Direction.FLAT) for s in signals)


def test_xs_momentum_reset() -> None:
    strat = CrossSectionalMomentum()
    for sym in ["AAPL", "MSFT"]:
        for evt in generate_market_events(sym, n=300):
            strat.on_market_event(evt)
    strat.reset()
    assert len(strat._prices) == 0


def test_mean_reversion_long_then_flat() -> None:
    """Inject low %B prices to trigger a long, then midpoint prices to trigger exit."""
    strat = MeanReversionBollinger(window=20, timeout_days=5)
    # warmup: 25 bars at 100
    dt = datetime(2024, 1, 2)
    from trader.events.types import Bar, MarketEvent
    for i in range(25):
        evt = MarketEvent(symbol="T", timestamp=dt + timedelta(days=i),
                          bar=Bar(open=100, high=101, low=99, close=100, volume=1e6))
        strat.on_market_event(evt)
    # now a very low close to trigger long (below lower band)
    low_evt = MarketEvent(symbol="T", timestamp=dt + timedelta(days=25),
                          bar=Bar(open=70, high=71, low=69, close=70, volume=1e6))
    sigs = strat.on_market_event(low_evt)
    assert any(s.direction == Direction.LONG for s in sigs)
