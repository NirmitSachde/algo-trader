from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import structlog

from trader.events.types import (
    Direction,
    FillEvent,
    OrderEvent,
    OrderSide,
    OrderType,
    SignalEvent,
    TimeInForce,
)
from trader.portfolio.sizing import size_order

log = structlog.get_logger()


@dataclass
class Position:
    symbol: str
    qty: float = 0.0
    avg_price: float = 0.0
    realized_pnl: float = 0.0
    side: str = "long"

    @property
    def market_value(self) -> float:
        sign = 1 if self.side == "long" else -1
        return sign * self.qty * self.avg_price

    def update_fill(self, fill: FillEvent) -> None:
        if fill.side == OrderSide.BUY:
            if self.side == "long":
                total_cost = self.qty * self.avg_price + fill.qty * fill.price
                self.qty += fill.qty
                self.avg_price = total_cost / self.qty if self.qty > 0 else 0
            else:
                # covering a short
                pnl = (self.avg_price - fill.price) * fill.qty
                self.realized_pnl += pnl
                self.qty -= fill.qty
                if self.qty <= 0:
                    self.qty = 0
                    self.avg_price = 0
        else:  # SELL
            if self.side == "long":
                pnl = (fill.price - self.avg_price) * fill.qty
                self.realized_pnl += pnl
                self.qty -= fill.qty
                if self.qty <= 0:
                    self.qty = 0
                    self.avg_price = 0
            else:
                # adding to short
                total_cost = self.qty * self.avg_price + fill.qty * fill.price
                self.qty += fill.qty
                self.avg_price = total_cost / self.qty if self.qty > 0 else 0


class Portfolio:
    def __init__(self, initial_capital: float = 100_000.0) -> None:
        self._initial_capital = initial_capital
        self._cash = initial_capital
        self._positions: dict[str, Position] = {}
        self._equity_history: list[tuple[datetime, float]] = []
        self._trade_history: list[FillEvent] = []

    @property
    def cash(self) -> float:
        return self._cash

    @property
    def positions(self) -> dict[str, Position]:
        return self._positions

    def mark_to_market(self, prices: dict[str, float]) -> float:
        pos_value = 0.0
        for sym, pos in self._positions.items():
            price = prices.get(sym, pos.avg_price)
            if pos.side == "long":
                pos_value += pos.qty * price
            else:
                pos_value -= pos.qty * price
        return self._cash + pos_value

    def on_fill(self, fill: FillEvent) -> None:
        sym = fill.symbol
        if sym not in self._positions:
            side = "long" if fill.side == OrderSide.BUY else "short"
            self._positions[sym] = Position(symbol=sym, side=side)

        pos = self._positions[sym]
        pos.update_fill(fill)

        # update cash
        if fill.side == OrderSide.BUY:
            self._cash -= fill.qty * fill.price + fill.fees
        else:
            self._cash += fill.qty * fill.price - fill.fees

        if pos.qty == 0:
            del self._positions[sym]

        self._trade_history.append(fill)
        log.info("fill processed", symbol=sym, qty=fill.qty, price=fill.price, cash=self._cash)

    def signal_to_order(
        self,
        signal: SignalEvent,
        current_price: float,
        equity: float,
        win_rate: Optional[float] = None,
        avg_win: Optional[float] = None,
        avg_loss: Optional[float] = None,
    ) -> Optional[OrderEvent]:
        import hashlib

        sym = signal.symbol
        if signal.direction == Direction.FLAT:
            pos = self._positions.get(sym)
            if pos is None:
                return None
            side = OrderSide.SELL if pos.side == "long" else OrderSide.BUY
            qty = pos.qty
        elif signal.direction == Direction.LONG:
            side = OrderSide.BUY
            qty = float(size_order(equity, current_price, signal.strength, win_rate, avg_win, avg_loss))
        else:  # SHORT
            side = OrderSide.SELL
            qty = float(size_order(equity, current_price, signal.strength, win_rate, avg_win, avg_loss))

        if qty <= 0:
            return None

        raw_id = f"{signal.strategy_id}:{signal.signal_uuid}:0"
        client_order_id = hashlib.sha256(raw_id.encode()).hexdigest()[:32]

        return OrderEvent(
            client_order_id=client_order_id,
            strategy_id=signal.strategy_id,
            signal_uuid=signal.signal_uuid,
            symbol=sym,
            qty=qty,
            side=side,
            order_type=OrderType.MARKET,
            time_in_force=TimeInForce.DAY,
            timestamp=signal.timestamp,
        )

    @property
    def equity_history(self) -> list[tuple[datetime, float]]:
        return self._equity_history

    @property
    def trade_history(self) -> list[FillEvent]:
        return self._trade_history
