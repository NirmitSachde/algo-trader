from __future__ import annotations

from datetime import datetime

from trader.events.types import Direction, SignalEvent
from trader.portfolio.portfolio import Portfolio


def test_same_signal_same_client_order_id() -> None:
    """Identical signal must always produce identical client_order_id."""
    portfolio = Portfolio(initial_capital=100_000)
    sig = SignalEvent(
        strategy_id="test_strat",
        signal_uuid="fixed-uuid-1234",
        symbol="AAPL",
        direction=Direction.LONG,
        strength=0.5,
        timestamp=datetime(2024, 6, 1, 16, 0),
    )
    order1 = portfolio.signal_to_order(sig, current_price=150.0, equity=100_000.0)
    order2 = portfolio.signal_to_order(sig, current_price=150.0, equity=100_000.0)
    assert order1 is not None
    assert order2 is not None
    assert order1.client_order_id == order2.client_order_id


def test_different_signals_different_order_ids() -> None:
    portfolio = Portfolio(initial_capital=100_000)
    sig_a = SignalEvent(
        strategy_id="strat", signal_uuid="uuid-A", symbol="AAPL",
        direction=Direction.LONG, strength=0.5, timestamp=datetime(2024, 6, 1),
    )
    sig_b = SignalEvent(
        strategy_id="strat", signal_uuid="uuid-B", symbol="AAPL",
        direction=Direction.LONG, strength=0.5, timestamp=datetime(2024, 6, 1),
    )
    o1 = portfolio.signal_to_order(sig_a, 150.0, 100_000.0)
    o2 = portfolio.signal_to_order(sig_b, 150.0, 100_000.0)
    assert o1 is not None and o2 is not None
    assert o1.client_order_id != o2.client_order_id
