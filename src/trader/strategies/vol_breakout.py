from __future__ import annotations

from collections import defaultdict
from datetime import datetime, time
from typing import Optional

import structlog

from trader.events.types import Direction, MarketEvent, SignalEvent

log = structlog.get_logger()

_VIX_THRESHOLD = 18.0


def _get_vix(date_str: str) -> Optional[float]:
    try:
        import yfinance as yf
        df = yf.download("^VIX", start=date_str, period="5d", progress=False)
        if df.empty:
            return None
        return float(df["Close"].iloc[-1])
    except Exception:
        return None


class VolatilityBreakout:
    """Opening-range breakout on top-30 liquid tickers.
    First 30 min high/low defines range. Long break of high, short break of low.
    Exit at close. Filter: VIX > 18.
    """

    strategy_id = "vol_breakout"

    def __init__(self, orb_minutes: int = 30, vix_threshold: float = _VIX_THRESHOLD) -> None:
        self._orb_minutes = orb_minutes
        self._vix_threshold = vix_threshold
        self._daily_ranges: dict[str, dict[str, object]] = {}
        self._open_trades: dict[str, str] = {}  # symbol -> direction
        self._current_date: Optional[str] = None
        self._vix_cache: dict[str, Optional[float]] = {}

    def warmup_days(self) -> int:
        return 5

    def reset(self) -> None:
        self._daily_ranges.clear()
        self._open_trades.clear()
        self._current_date = None

    def _date_str(self, ts: datetime) -> str:
        return ts.strftime("%Y-%m-%d")

    def on_market_event(self, event: MarketEvent) -> list[SignalEvent]:
        sym = event.symbol
        ts = event.timestamp
        date_str = self._date_str(ts)

        # new day: reset
        if date_str != self._current_date:
            self._daily_ranges.clear()
            self._open_trades.clear()
            self._current_date = date_str

        bar_time = ts.time()
        market_open = time(9, 30)
        total_minutes = 9 * 60 + 30 + self._orb_minutes
        orb_end = time(total_minutes // 60, total_minutes % 60)
        market_close = time(16, 0)

        # at market close, flatten
        if bar_time >= market_close and sym in self._open_trades:
            direction = self._open_trades.pop(sym)
            return [SignalEvent(
                strategy_id=self.strategy_id, symbol=sym, direction=Direction.FLAT,
                strength=1.0, timestamp=ts, metadata={"reason": "eod"}
            )]

        # build ORB range in first 30 min
        if market_open <= bar_time < orb_end:
            if sym not in self._daily_ranges:
                self._daily_ranges[sym] = {"high": event.bar.high, "low": event.bar.low,
                                            "total_volume": event.bar.volume, "n_bars": 1}
            else:
                rng = self._daily_ranges[sym]
                rng["high"] = max(float(rng["high"]), event.bar.high)
                rng["low"] = min(float(rng["low"]), event.bar.low)
                rng["total_volume"] = float(rng["total_volume"]) + event.bar.volume
                rng["n_bars"] = int(rng["n_bars"]) + 1
            return []

        # trade the breakout after ORB window
        if bar_time >= orb_end and sym in self._daily_ranges and sym not in self._open_trades:
            vix = self._vix_cache.get(date_str)
            if vix is None:
                vix = _get_vix(date_str)
                self._vix_cache[date_str] = vix
            if vix is None or vix < self._vix_threshold:
                return []

            rng = self._daily_ranges[sym]
            orb_high = float(rng["high"])
            orb_low = float(rng["low"])
            price = event.bar.close
            n_bars = max(1, int(rng.get("n_bars", 1)))
            avg_vol = float(rng.get("total_volume", rng.get("volume", 1))) / n_bars

            if price > orb_high and event.bar.volume > avg_vol:
                self._open_trades[sym] = "long"
                return [SignalEvent(
                    strategy_id=self.strategy_id, symbol=sym, direction=Direction.LONG,
                    strength=0.8, timestamp=ts,
                    metadata={"orb_high": orb_high, "vix": vix},
                )]
            elif price < orb_low and event.bar.volume > avg_vol:  # noqa: SIM114
                self._open_trades[sym] = "short"
                return [SignalEvent(
                    strategy_id=self.strategy_id, symbol=sym, direction=Direction.SHORT,
                    strength=0.8, timestamp=ts,
                    metadata={"orb_low": orb_low, "vix": vix},
                )]

        return []
