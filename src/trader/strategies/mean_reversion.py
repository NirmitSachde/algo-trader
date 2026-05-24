from __future__ import annotations

from collections import defaultdict, deque
from datetime import datetime
from typing import Optional

import structlog

from trader.events.types import Direction, MarketEvent, SignalEvent

log = structlog.get_logger()


class MeanReversionBollinger:
    """Bollinger %B mean reversion.
    Short when %B > 0.95, Long when %B < 0.05.
    Exit at %B = 0.5 or 5-day timeout. Hard stop at %B > 1.05 (short) or < -0.05 (long).
    """

    strategy_id = "mean_reversion"

    def __init__(self, window: int = 20, timeout_days: int = 5) -> None:
        self._window = window
        self._timeout_days = timeout_days
        self._prices: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=window))
        self._positions: dict[str, dict[str, object]] = {}  # symbol -> {direction, entry_day}
        self._day_counts: dict[str, int] = defaultdict(int)

    def warmup_days(self) -> int:
        return self._window + 5

    def reset(self) -> None:
        self._prices.clear()
        self._positions.clear()
        self._day_counts.clear()

    def _percent_b(self, symbol: str) -> Optional[float]:
        prices = list(self._prices[symbol])
        if len(prices) < self._window:
            return None
        import statistics
        ma = statistics.mean(prices)
        std = statistics.stdev(prices)
        if std == 0:
            return None
        upper = ma + 2 * std
        lower = ma - 2 * std
        close = prices[-1]
        band = upper - lower
        if band == 0:
            return None
        return (close - lower) / band

    def on_market_event(self, event: MarketEvent) -> list[SignalEvent]:
        sym = event.symbol
        self._prices[sym].append(event.bar.close)
        self._day_counts[sym] += 1

        pct_b = self._percent_b(sym)
        if pct_b is None:
            return []

        signals: list[SignalEvent] = []
        pos = self._positions.get(sym)

        if pos is not None:
            days_held = self._day_counts[sym] - int(pos["entry_day"])
            direction = pos["direction"]
            should_exit = False

            if direction == Direction.LONG:
                if pct_b >= 0.5 or days_held >= self._timeout_days or pct_b < -0.05:
                    should_exit = True
            elif direction == Direction.SHORT:
                if pct_b <= 0.5 or days_held >= self._timeout_days or pct_b > 1.05:
                    should_exit = True

            if should_exit:
                signals.append(SignalEvent(
                    strategy_id=self.strategy_id,
                    symbol=sym,
                    direction=Direction.FLAT,
                    strength=1.0,
                    timestamp=event.timestamp,
                    metadata={"pct_b": pct_b, "reason": "exit"},
                ))
                del self._positions[sym]
            return signals

        # entry logic
        if pct_b < 0.05:
            self._positions[sym] = {"direction": Direction.LONG, "entry_day": self._day_counts[sym]}
            signals.append(SignalEvent(
                strategy_id=self.strategy_id,
                symbol=sym,
                direction=Direction.LONG,
                strength=min(1.0, (0.05 - pct_b) * 10),
                timestamp=event.timestamp,
                metadata={"pct_b": pct_b},
            ))
        elif pct_b > 0.95:
            self._positions[sym] = {"direction": Direction.SHORT, "entry_day": self._day_counts[sym]}
            signals.append(SignalEvent(
                strategy_id=self.strategy_id,
                symbol=sym,
                direction=Direction.SHORT,
                strength=min(1.0, (pct_b - 0.95) * 10),
                timestamp=event.timestamp,
                metadata={"pct_b": pct_b},
            ))

        return signals
