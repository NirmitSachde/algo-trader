from __future__ import annotations

from datetime import datetime
from typing import Optional

import structlog

from trader.alerts.ntfy_publisher import NtfyPublisher
from trader.events.types import OrderEvent, RiskEvent, RiskSeverity
from trader.portfolio.portfolio import Portfolio
from trader.risk.limits import RiskLimits

log = structlog.get_logger()


class RiskManager:
    def __init__(
        self,
        portfolio: Portfolio,
        limits: Optional[RiskLimits] = None,
        ntfy: Optional[NtfyPublisher] = None,
    ) -> None:
        self._portfolio = portfolio
        self._limits = limits or RiskLimits()
        self._ntfy = ntfy
        self._equity_high: float = portfolio.cash
        self._drawdown_breach_day: Optional[int] = None
        self._day_count: int = 0
        self._exposure_halved: bool = False

    def check_order(
        self, order: OrderEvent, current_prices: dict[str, float]
    ) -> tuple[bool, Optional[RiskEvent]]:
        equity = self._portfolio.mark_to_market(current_prices)
        if equity <= 0:
            return False, self._risk_event("equity_zero", order.symbol, "CRITICAL")

        price = current_prices.get(order.symbol, 0)
        order_value = order.qty * price

        # single-name limit
        existing_value = 0.0
        pos = self._portfolio.positions.get(order.symbol)
        if pos:
            existing_value = abs(pos.qty * price)
        total_single = existing_value + order_value
        if total_single / equity > self._limits.max_single_name_pct:
            return False, self._risk_event(
                f"single_name_limit ({total_single/equity:.1%} > {self._limits.max_single_name_pct:.1%})",
                order.symbol, "WARNING",
            )

        # gross exposure
        gross = sum(abs(p.qty * current_prices.get(s, p.avg_price))
                    for s, p in self._portfolio.positions.items())
        gross += order_value
        if gross / equity > self._limits.max_gross_exposure_pct:
            return False, self._risk_event(
                f"gross_exposure_limit ({gross/equity:.1%})", order.symbol, "WARNING"
            )

        # net exposure
        net = sum(
            (p.qty if p.side == "long" else -p.qty) * current_prices.get(s, p.avg_price)
            for s, p in self._portfolio.positions.items()
        )
        from trader.events.types import OrderSide
        net_delta = order_value if order.side == OrderSide.BUY else -order_value
        if abs(net + net_delta) / equity > self._limits.max_net_exposure_pct:
            return False, self._risk_event(
                f"net_exposure_limit ({abs(net+net_delta)/equity:.1%})", order.symbol, "WARNING"
            )

        # exposure halving due to drawdown
        if self._exposure_halved:
            if order_value / equity > self._limits.max_single_name_pct * 0.5:
                return False, self._risk_event(
                    "drawdown_circuit_breaker_active", order.symbol, "WARNING"
                )

        return True, None

    def update_equity(self, equity: float, day: int) -> None:
        self._day_count = day
        self._equity_high = max(self._equity_high, equity)
        drawdown = (self._equity_high - equity) / self._equity_high if self._equity_high > 0 else 0

        if drawdown >= self._limits.drawdown_circuit_breaker_pct and not self._exposure_halved:
            self._exposure_halved = True
            self._drawdown_breach_day = day
            log.warning("drawdown circuit breaker triggered", drawdown=f"{drawdown:.1%}")
            if self._ntfy:
                self._ntfy.send(
                    f"DRAWDOWN CIRCUIT BREAKER: {drawdown:.1%} drawdown. Halving gross exposure.",
                    priority="high",
                )

        if self._exposure_halved and self._drawdown_breach_day is not None:
            days_since_breach = day - self._drawdown_breach_day
            if days_since_breach >= self._limits.drawdown_halving_days:
                self._exposure_halved = False
                log.info("drawdown circuit breaker cleared")

    def _risk_event(self, reason: str, symbol: str, severity: str) -> RiskEvent:
        event = RiskEvent(
            reason=reason,
            symbol_or_portfolio=symbol,
            timestamp=datetime.utcnow(),
            severity=RiskSeverity(severity.lower()),
        )
        if self._ntfy:
            self._ntfy.send(f"RISK: {reason} on {symbol}", priority="default")
        log.warning("risk event", reason=reason, symbol=symbol, severity=severity)
        return event
