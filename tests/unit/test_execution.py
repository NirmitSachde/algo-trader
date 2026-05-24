from __future__ import annotations

from datetime import datetime

from trader.events.types import OrderEvent, OrderSide, OrderType, TimeInForce
from trader.execution.simulated import SimulatedExecutionHandler


def _order(qty: float = 100, side: OrderSide = OrderSide.BUY) -> OrderEvent:
    return OrderEvent(
        client_order_id="c1", strategy_id="test", signal_uuid="s1",
        symbol="AAPL", qty=qty, side=side,
        order_type=OrderType.MARKET, time_in_force=TimeInForce.DAY,
        timestamp=datetime(2024, 1, 2),
    )


def test_simulated_buy_fill() -> None:
    executor = SimulatedExecutionHandler(slippage_bps=5.0)
    executor.update_prices({"AAPL": 100.0})
    executor.update_adv({"AAPL": 1_000_000.0})
    fill = executor.execute_order(_order(qty=100, side=OrderSide.BUY))
    assert fill is not None
    assert fill.symbol == "AAPL"
    assert fill.qty == 100
    # slippage pushes price up for buys
    assert fill.price >= 100.0


def test_simulated_sell_fill() -> None:
    executor = SimulatedExecutionHandler(slippage_bps=5.0)
    executor.update_prices({"AAPL": 100.0})
    executor.update_adv({"AAPL": 1_000_000.0})
    fill = executor.execute_order(_order(qty=100, side=OrderSide.SELL))
    assert fill is not None
    assert fill.price <= 100.0


def test_no_fill_missing_price() -> None:
    executor = SimulatedExecutionHandler()
    fill = executor.execute_order(_order())
    assert fill is None


def test_deterministic_client_order_id() -> None:
    from trader.events.types import SignalEvent, Direction
    from trader.portfolio.portfolio import Portfolio
    sig = SignalEvent(
        strategy_id="test", signal_uuid="fixed-uuid", symbol="AAPL",
        direction=Direction.LONG, strength=0.5, timestamp=datetime(2024, 1, 2)
    )
    p = Portfolio()
    o1 = p.signal_to_order(sig, 100.0, 100_000.0)
    o2 = p.signal_to_order(sig, 100.0, 100_000.0)
    assert o1 is not None and o2 is not None
    assert o1.client_order_id == o2.client_order_id
