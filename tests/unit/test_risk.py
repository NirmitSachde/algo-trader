from __future__ import annotations

from datetime import datetime

import pytest

from trader.events.types import OrderEvent, OrderSide, OrderType, TimeInForce
from trader.portfolio.portfolio import Portfolio
from trader.risk.manager import RiskManager
from trader.risk.limits import RiskLimits


def _order(symbol: str = "AAPL", qty: float = 10, side: OrderSide = OrderSide.BUY) -> OrderEvent:
    return OrderEvent(
        client_order_id="c1", strategy_id="test", signal_uuid="s1",
        symbol=symbol, qty=qty, side=side,
        order_type=OrderType.MARKET, time_in_force=TimeInForce.DAY,
        timestamp=datetime(2024, 1, 2),
    )


def test_risk_allows_normal_order() -> None:
    portfolio = Portfolio(initial_capital=100_000)
    risk = RiskManager(portfolio=portfolio)
    allowed, evt = risk.check_order(_order(qty=10), current_prices={"AAPL": 100.0})
    assert allowed is True
    assert evt is None


def test_risk_blocks_oversized_order() -> None:
    portfolio = Portfolio(initial_capital=100_000)
    limits = RiskLimits(max_single_name_pct=0.05)
    risk = RiskManager(portfolio=portfolio, limits=limits)
    # 600 shares * $100 = $60,000 = 60% of equity → blocked
    allowed, evt = risk.check_order(_order(qty=600), current_prices={"AAPL": 100.0})
    assert allowed is False
    assert evt is not None


def test_risk_blocks_gross_exposure() -> None:
    portfolio = Portfolio(initial_capital=100_000)
    limits = RiskLimits(max_gross_exposure_pct=2.0)
    risk = RiskManager(portfolio=portfolio, limits=limits)
    # 210 shares * $100 = $21,000 per order but 10 orders = 210% → block
    # single order 210 * 100 = 21,000 / 100,000 = 21% > 5% single name
    # let's test gross via many small positions by manipulating portfolio
    from trader.events.types import FillEvent
    from datetime import datetime
    fills = [
        FillEvent(client_order_id=f"c{i}", fill_id=f"f{i}", symbol=f"SYM{i}",
                  qty=400, price=50.0, side=OrderSide.BUY, timestamp=datetime(2024, 1, 2))
        for i in range(10)
    ]
    for f in fills:
        portfolio.on_fill(f)
    # gross = 10 * 400 * 50 = 200,000 = 200% → new order would push to 205%
    allowed, evt = risk.check_order(
        OrderEvent(client_order_id="cx", strategy_id="t", signal_uuid="s",
                   symbol="NEW", qty=10, side=OrderSide.BUY,
                   order_type=OrderType.MARKET, time_in_force=TimeInForce.DAY,
                   timestamp=datetime(2024, 1, 2)),
        current_prices={f"SYM{i}": 50.0 for i in range(10)} | {"NEW": 50.0},
    )
    assert allowed is False


def test_drawdown_circuit_breaker() -> None:
    portfolio = Portfolio(initial_capital=100_000)
    risk = RiskManager(portfolio=portfolio)
    risk.update_equity(100_000, 1)
    risk.update_equity(89_000, 10)  # 11% drawdown
    assert risk._exposure_halved is True
