from __future__ import annotations

from datetime import datetime

from trader.events.types import FillEvent, OrderSide
from trader.portfolio.portfolio import Portfolio


def test_local_portfolio_matches_fills() -> None:
    """After processing fills, local state should match expected positions."""
    portfolio = Portfolio(initial_capital=100_000)

    fills = [
        FillEvent(client_order_id="c1", fill_id="f1", symbol="AAPL",
                  qty=100, price=150.0, side=OrderSide.BUY, timestamp=datetime(2024, 6, 1)),
        FillEvent(client_order_id="c2", fill_id="f2", symbol="MSFT",
                  qty=50, price=400.0, side=OrderSide.BUY, timestamp=datetime(2024, 6, 1)),
    ]
    for f in fills:
        portfolio.on_fill(f)

    assert "AAPL" in portfolio.positions
    assert portfolio.positions["AAPL"].qty == 100
    assert "MSFT" in portfolio.positions
    assert portfolio.positions["MSFT"].qty == 50


def test_sell_reduces_position() -> None:
    portfolio = Portfolio(initial_capital=100_000)
    portfolio.on_fill(FillEvent(
        client_order_id="c1", fill_id="f1", symbol="AAPL",
        qty=100, price=150.0, side=OrderSide.BUY, timestamp=datetime(2024, 6, 1)
    ))
    portfolio.on_fill(FillEvent(
        client_order_id="c2", fill_id="f2", symbol="AAPL",
        qty=40, price=160.0, side=OrderSide.SELL, timestamp=datetime(2024, 6, 2)
    ))
    assert portfolio.positions["AAPL"].qty == 60


def test_full_sell_removes_position() -> None:
    portfolio = Portfolio(initial_capital=100_000)
    portfolio.on_fill(FillEvent(
        client_order_id="c1", fill_id="f1", symbol="AAPL",
        qty=100, price=150.0, side=OrderSide.BUY, timestamp=datetime(2024, 6, 1)
    ))
    portfolio.on_fill(FillEvent(
        client_order_id="c2", fill_id="f2", symbol="AAPL",
        qty=100, price=160.0, side=OrderSide.SELL, timestamp=datetime(2024, 6, 2)
    ))
    assert "AAPL" not in portfolio.positions
