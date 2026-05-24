from __future__ import annotations

from datetime import datetime, timedelta
from typing import Generator

from trader.events.types import Bar, FillEvent, MarketEvent, OrderEvent, OrderSide, OrderType, SignalEvent, Direction, TimeInForce


def make_bar(close: float = 100.0, volume: float = 1_000_000) -> Bar:
    return Bar(open=close * 0.99, high=close * 1.01, low=close * 0.98, close=close, volume=volume)


def make_market_event(symbol: str = "AAPL", close: float = 100.0, dt: datetime | None = None) -> MarketEvent:
    return MarketEvent(
        symbol=symbol,
        timestamp=dt or datetime(2024, 1, 2, 16, 0, 0),
        bar=make_bar(close),
    )


def make_signal(symbol: str = "AAPL", direction: Direction = Direction.LONG) -> SignalEvent:
    return SignalEvent(
        strategy_id="test_strategy",
        symbol=symbol,
        direction=direction,
        strength=0.5,
        timestamp=datetime(2024, 1, 2, 16, 0, 0),
    )


def make_order(symbol: str = "AAPL", qty: float = 10.0, side: OrderSide = OrderSide.BUY) -> OrderEvent:
    return OrderEvent(
        client_order_id="test_order_001",
        strategy_id="test_strategy",
        signal_uuid="test-signal-uuid",
        symbol=symbol,
        qty=qty,
        side=side,
        order_type=OrderType.MARKET,
        time_in_force=TimeInForce.DAY,
        timestamp=datetime(2024, 1, 2, 16, 0, 0),
    )


def make_fill(symbol: str = "AAPL", qty: float = 10.0, price: float = 100.0) -> FillEvent:
    return FillEvent(
        client_order_id="test_order_001",
        fill_id="fill_001",
        symbol=symbol,
        qty=qty,
        price=price,
        side=OrderSide.BUY,
        timestamp=datetime(2024, 1, 2, 16, 0, 0),
        fees=0.0,
        strategy_id="test_strategy",
    )


def generate_price_series(
    n: int = 252,
    start_price: float = 100.0,
    seed: int = 42,
) -> list[float]:
    import random
    rng = random.Random(seed)
    prices = [start_price]
    for _ in range(n - 1):
        ret = rng.gauss(0.0003, 0.015)
        prices.append(max(1.0, prices[-1] * (1 + ret)))
    return prices


def generate_market_events(
    symbol: str = "AAPL",
    n: int = 252,
    start_price: float = 100.0,
    start_date: datetime | None = None,
) -> list[MarketEvent]:
    prices = generate_price_series(n, start_price)
    dt = start_date or datetime(2023, 1, 2)
    events = []
    for i, price in enumerate(prices):
        events.append(MarketEvent(
            symbol=symbol,
            timestamp=dt + timedelta(days=i),
            bar=make_bar(price, volume=float(1_000_000 + i * 100)),
        ))
    return events
