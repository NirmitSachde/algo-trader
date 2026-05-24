from __future__ import annotations

import uuid
from datetime import datetime
from typing import Optional

from trader.events.types import FillEvent, OrderEvent, OrderSide
from trader.execution.base import ExecutionHandler


class SimulatedExecutionHandler(ExecutionHandler):
    """Backtest execution with slippage and commission model."""

    def __init__(
        self,
        slippage_bps: float = 5.0,
        commission_per_share: float = 0.0,
        current_prices: Optional[dict[str, float]] = None,
        adv: Optional[dict[str, float]] = None,
    ) -> None:
        self._slippage_bps = slippage_bps
        self._commission_per_share = commission_per_share
        self._current_prices = current_prices or {}
        self._adv = adv or {}

    def update_prices(self, prices: dict[str, float]) -> None:
        self._current_prices.update(prices)

    def update_adv(self, adv: dict[str, float]) -> None:
        self._adv.update(adv)

    def execute_order(self, order: OrderEvent) -> FillEvent | None:
        price = self._current_prices.get(order.symbol)
        if price is None or price <= 0:
            return None

        adv = self._adv.get(order.symbol, order.qty * 100)
        participation = min(order.qty / adv, 0.10) if adv > 0 else 0.0
        sign = 1 if order.side == OrderSide.BUY else -1
        slippage = price * (self._slippage_bps / 10_000) * sign * participation
        fill_price = price + slippage

        commission = order.qty * self._commission_per_share
        borrow_cost = 0.0
        if order.side == OrderSide.SELL:
            # short borrow: rough proxy
            borrow_cost = fill_price * order.qty * 0.001

        return FillEvent(
            client_order_id=order.client_order_id,
            fill_id=str(uuid.uuid4()),
            symbol=order.symbol,
            qty=order.qty,
            price=round(fill_price, 4),
            side=order.side,
            timestamp=order.timestamp,
            fees=round(commission + borrow_cost, 4),
            strategy_id=order.strategy_id,
        )
