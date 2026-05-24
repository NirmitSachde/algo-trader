from __future__ import annotations

from datetime import datetime

import pytest

from trader.events.types import Direction, FillEvent, OrderSide, SignalEvent
from trader.portfolio.portfolio import Portfolio, Position


def _fill(symbol: str = "AAPL", qty: float = 10, price: float = 100, side: OrderSide = OrderSide.BUY) -> FillEvent:
    return FillEvent(
        client_order_id="c1", fill_id="f1", symbol=symbol,
        qty=qty, price=price, side=side, timestamp=datetime(2024, 1, 2), fees=0.5
    )


def test_portfolio_initial_state() -> None:
    p = Portfolio(initial_capital=100_000)
    assert p.cash == 100_000
    assert p.positions == {}


def test_portfolio_buy_fill() -> None:
    p = Portfolio(initial_capital=100_000)
    p.on_fill(_fill())
    assert "AAPL" in p.positions
    pos = p.positions["AAPL"]
    assert pos.qty == 10
    assert abs(pos.avg_price - 100) < 0.01
    assert abs(p.cash - (100_000 - 10 * 100 - 0.5)) < 0.01


def test_portfolio_sell_closes_position() -> None:
    p = Portfolio(initial_capital=100_000)
    p.on_fill(_fill(qty=10, price=100, side=OrderSide.BUY))
    p.on_fill(_fill(qty=10, price=110, side=OrderSide.SELL))
    assert "AAPL" not in p.positions
    # realized PnL = (110-100)*10 = 100, fees = 1.0
    assert abs(p.cash - (100_000 + (110 - 100) * 10 - 1.0)) < 0.1


def test_mark_to_market() -> None:
    p = Portfolio(initial_capital=100_000)
    p.on_fill(_fill(qty=10, price=100, side=OrderSide.BUY))
    equity = p.mark_to_market({"AAPL": 120.0})
    # cash = 100_000 - 1000 - 0.5 = 98999.5, pos = 10 * 120 = 1200
    assert abs(equity - (98999.5 + 1200)) < 1.0


def test_signal_to_order_long() -> None:
    p = Portfolio(initial_capital=100_000)
    sig = SignalEvent(
        strategy_id="test", symbol="AAPL", direction=Direction.LONG,
        strength=0.5, timestamp=datetime(2024, 1, 2)
    )
    order = p.signal_to_order(sig, current_price=100.0, equity=100_000)
    assert order is not None
    assert order.side.value == "buy"
    assert order.qty > 0


def test_signal_to_order_flat_no_position() -> None:
    p = Portfolio(initial_capital=100_000)
    sig = SignalEvent(
        strategy_id="test", symbol="AAPL", direction=Direction.FLAT,
        strength=1.0, timestamp=datetime(2024, 1, 2)
    )
    order = p.signal_to_order(sig, current_price=100.0, equity=100_000)
    assert order is None
