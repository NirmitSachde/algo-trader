from __future__ import annotations

from datetime import datetime

import pytest
from pydantic import ValidationError

from trader.events.types import (
    Bar, Direction, FillEvent, MarketEvent, OrderEvent, OrderSide,
    OrderType, RiskEvent, RiskSeverity, SignalEvent, TimeInForce,
)


def test_bar_model() -> None:
    bar = Bar(open=100, high=105, low=98, close=102, volume=1_000_000)
    assert bar.close == 102
    assert bar.vwap is None


def test_market_event() -> None:
    bar = Bar(open=100, high=105, low=98, close=102, volume=1_000_000)
    evt = MarketEvent(symbol="AAPL", timestamp=datetime(2024, 1, 2), bar=bar)
    assert evt.symbol == "AAPL"
    assert evt.event_type == "market"


def test_signal_event_uuid_auto() -> None:
    sig = SignalEvent(
        strategy_id="test", symbol="AAPL", direction=Direction.LONG,
        strength=0.5, timestamp=datetime(2024, 1, 2)
    )
    assert sig.signal_uuid != ""
    assert 0.0 <= sig.strength <= 1.0


def test_signal_strength_bounds() -> None:
    with pytest.raises(ValidationError):
        SignalEvent(
            strategy_id="test", symbol="AAPL", direction=Direction.LONG,
            strength=1.5, timestamp=datetime(2024, 1, 2)
        )


def test_order_event() -> None:
    order = OrderEvent(
        client_order_id="abc123", strategy_id="test", signal_uuid="sig1",
        symbol="AAPL", qty=10, side=OrderSide.BUY, timestamp=datetime(2024, 1, 2),
    )
    assert order.order_type == OrderType.MARKET
    assert order.time_in_force == TimeInForce.DAY


def test_fill_event() -> None:
    fill = FillEvent(
        client_order_id="abc123", fill_id="fill1", symbol="AAPL",
        qty=10, price=150.0, side=OrderSide.BUY, timestamp=datetime(2024, 1, 2),
    )
    assert fill.fees == 0.0


def test_risk_event() -> None:
    evt = RiskEvent(
        reason="exposure_limit", symbol_or_portfolio="AAPL",
        timestamp=datetime(2024, 1, 2), severity=RiskSeverity.WARNING,
    )
    assert evt.severity == RiskSeverity.WARNING
