from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Optional

import polars as pl
import structlog

from trader.events.types import Direction, MarketEvent, SignalEvent

log = structlog.get_logger()


class CrossSectionalMomentum:
    """Jegadeesh-Titman 12-1 month momentum, monthly rebalance.
    Long top decile, short bottom decile, equal weight within each leg.
    """

    strategy_id = "xs_momentum"

    def __init__(self, lookback_months: int = 12, skip_months: int = 1, top_pct: float = 0.10) -> None:
        self._lookback_months = lookback_months
        self._skip_months = skip_months
        self._top_pct = top_pct
        self._prices: dict[str, list[tuple[datetime, float]]] = defaultdict(list)
        self._last_rebalance_month: Optional[int] = None

    def warmup_days(self) -> int:
        return (self._lookback_months + 1) * 22

    def reset(self) -> None:
        self._prices.clear()
        self._last_rebalance_month = None

    def on_market_event(self, event: MarketEvent) -> list[SignalEvent]:
        self._prices[event.symbol].append((event.timestamp, event.bar.close))

        # only rebalance on last trading day of month
        month = event.timestamp.month
        if self._last_rebalance_month == month:
            return []

        # check all symbols have enough history
        required_bars = (self._lookback_months + 1) * 21
        if not all(len(v) >= required_bars for v in self._prices.values()):
            return []

        self._last_rebalance_month = month
        return self._generate_signals(event.timestamp)

    def _generate_signals(self, ts: datetime) -> list[SignalEvent]:
        returns: dict[str, float] = {}
        for sym, prices in self._prices.items():
            if len(prices) < (self._lookback_months + 1) * 21:
                continue
            # 12-1 month: return from -lookback to -skip
            lookback_idx = -(self._lookback_months * 21)
            skip_idx = -(self._skip_months * 21)
            p_start = prices[lookback_idx][1]
            p_end = prices[skip_idx][1]
            if p_start > 0:
                returns[sym] = (p_end - p_start) / p_start

        if len(returns) < 10:
            return []

        sorted_syms = sorted(returns, key=lambda s: returns[s])
        n = len(sorted_syms)
        top_n = max(1, int(n * self._top_pct))

        signals: list[SignalEvent] = []
        # short bottom decile
        for sym in sorted_syms[:top_n]:
            signals.append(SignalEvent(
                strategy_id=self.strategy_id,
                symbol=sym,
                direction=Direction.SHORT,
                strength=1.0 / top_n,
                timestamp=ts,
                metadata={"momentum_return": returns[sym]},
            ))
        # long top decile
        for sym in sorted_syms[-top_n:]:
            signals.append(SignalEvent(
                strategy_id=self.strategy_id,
                symbol=sym,
                direction=Direction.LONG,
                strength=1.0 / top_n,
                timestamp=ts,
                metadata={"momentum_return": returns[sym]},
            ))
        log.info("momentum signals", longs=top_n, shorts=top_n, ts=str(ts))
        return signals
