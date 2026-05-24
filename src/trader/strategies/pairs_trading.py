from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Optional

import numpy as np
import structlog
from statsmodels.tsa.stattools import coint, adfuller
from statsmodels.regression.linear_model import OLS
import statsmodels.api as sm

from trader.events.types import Direction, MarketEvent, SignalEvent

log = structlog.get_logger()


def _half_life(spread: np.ndarray) -> float:
    lag = spread[:-1]
    delta = np.diff(spread)
    lag_c = sm.add_constant(lag)
    res = OLS(delta, lag_c).fit()
    lam = res.params[1]
    if lam >= 0:
        return float("inf")
    return -np.log(2) / lam


class PairsTrading:
    """Engle-Granger cointegration pairs trading.
    Formation window: 180 days. Trading window: 90 days. Non-overlapping.
    Enter on |z| > 2, exit on z crosses 0, stop at |z| > 4.
    """

    strategy_id = "pairs_trading"

    def __init__(
        self,
        formation_days: int = 180,
        trading_days: int = 90,
        entry_z: float = 2.0,
        exit_z: float = 0.0,
        stop_z: float = 4.0,
        min_half_life: float = 5.0,
        max_half_life: float = 30.0,
        coint_pvalue: float = 0.05,
    ) -> None:
        self._formation_days = formation_days
        self._trading_days = trading_days
        self._entry_z = entry_z
        self._exit_z = exit_z
        self._stop_z = stop_z
        self._min_half_life = min_half_life
        self._max_half_life = max_half_life
        self._coint_pvalue = coint_pvalue

        self._prices: dict[str, list[tuple[datetime, float]]] = defaultdict(list)
        self._active_pairs: list[dict[str, object]] = []
        self._open_trades: dict[tuple[str, str], dict[str, object]] = {}
        self._phase_day: int = 0
        self._current_phase: str = "formation"  # "formation" or "trading"
        self._last_phase_change: int = 0

    def warmup_days(self) -> int:
        return self._formation_days + self._trading_days

    def reset(self) -> None:
        self._prices.clear()
        self._active_pairs.clear()
        self._open_trades.clear()
        self._phase_day = 0
        self._current_phase = "formation"

    def on_market_event(self, event: MarketEvent) -> list[SignalEvent]:
        sym = event.symbol
        self._prices[sym].append((event.timestamp, event.bar.close))
        self._phase_day += 1

        signals: list[SignalEvent] = []

        if self._current_phase == "formation":
            days_in_phase = self._phase_day - self._last_phase_change
            if days_in_phase >= self._formation_days:
                self._select_pairs()
                self._current_phase = "trading"
                self._last_phase_change = self._phase_day

        elif self._current_phase == "trading":
            days_in_phase = self._phase_day - self._last_phase_change
            signals = self._trade_signals(event.timestamp)
            if days_in_phase >= self._trading_days:
                # close all open trades, start new formation
                for pair in list(self._open_trades.keys()):
                    sym_a, sym_b = pair
                    trade = self._open_trades.pop(pair)
                    signals.extend(self._close_pair(sym_a, sym_b, trade, event.timestamp, "window_end"))
                self._active_pairs.clear()
                self._current_phase = "formation"
                self._last_phase_change = self._phase_day

        return signals

    def _select_pairs(self) -> None:
        # Ensure formation and trading windows are non-overlapping
        formation_start = self._last_phase_change
        assert formation_start <= self._phase_day, "formation window overlap detected"

        symbols = list(self._prices.keys())
        selected: list[dict[str, object]] = []

        for i in range(len(symbols)):
            for j in range(i + 1, len(symbols)):
                sym_a, sym_b = symbols[i], symbols[j]
                prices_a = [p for _, p in self._prices[sym_a][-self._formation_days:]]
                prices_b = [p for _, p in self._prices[sym_b][-self._formation_days:]]
                if len(prices_a) < self._formation_days or len(prices_b) < self._formation_days:
                    continue
                arr_a = np.array(prices_a)
                arr_b = np.array(prices_b)
                try:
                    _, pvalue, _ = coint(arr_a, arr_b)
                    if pvalue > self._coint_pvalue:
                        continue
                    # fit hedge ratio
                    arr_b_c = sm.add_constant(arr_b)
                    res = OLS(arr_a, arr_b_c).fit()
                    hedge_ratio = float(res.params[1])
                    spread = arr_a - hedge_ratio * arr_b
                    hl = _half_life(spread)
                    if not (self._min_half_life <= hl <= self._max_half_life):
                        continue
                    selected.append({
                        "sym_a": sym_a,
                        "sym_b": sym_b,
                        "hedge_ratio": hedge_ratio,
                        "spread_mean": float(np.mean(spread)),
                        "spread_std": float(np.std(spread)),
                        "pvalue": pvalue,
                        "half_life": hl,
                    })
                except Exception:
                    continue

        self._active_pairs = selected
        log.info("pair selection", pairs=len(selected))

    def _trade_signals(self, ts: datetime) -> list[SignalEvent]:
        signals: list[SignalEvent] = []
        for pair_info in self._active_pairs:
            sym_a = str(pair_info["sym_a"])
            sym_b = str(pair_info["sym_b"])
            if not self._prices[sym_a] or not self._prices[sym_b]:
                continue
            price_a = self._prices[sym_a][-1][1]
            price_b = self._prices[sym_b][-1][1]
            hedge_ratio = float(pair_info["hedge_ratio"])
            spread_mean = float(pair_info["spread_mean"])
            spread_std = float(pair_info["spread_std"])
            if spread_std == 0:
                continue
            spread = price_a - hedge_ratio * price_b
            z = (spread - spread_mean) / spread_std
            pair_key = (sym_a, sym_b)
            trade = self._open_trades.get(pair_key)

            if trade is not None:
                direction = trade["direction"]
                should_exit = False
                if direction == "long_spread":
                    if z >= self._exit_z or z < -self._stop_z:
                        should_exit = True
                elif direction == "short_spread":
                    if z <= self._exit_z or z > self._stop_z:
                        should_exit = True
                if should_exit:
                    signals.extend(self._close_pair(sym_a, sym_b, trade, ts, "signal"))
                    del self._open_trades[pair_key]
            else:
                if z < -self._entry_z:
                    # long spread: long A, short B
                    self._open_trades[pair_key] = {"direction": "long_spread", "z_entry": z}
                    signals.extend([
                        SignalEvent(strategy_id=self.strategy_id, symbol=sym_a, direction=Direction.LONG,
                                    strength=0.5, timestamp=ts, metadata={"z": z, "role": "leg_a"}),
                        SignalEvent(strategy_id=self.strategy_id, symbol=sym_b, direction=Direction.SHORT,
                                    strength=0.5, timestamp=ts, metadata={"z": z, "role": "leg_b"}),
                    ])
                elif z > self._entry_z:
                    self._open_trades[pair_key] = {"direction": "short_spread", "z_entry": z}
                    signals.extend([
                        SignalEvent(strategy_id=self.strategy_id, symbol=sym_a, direction=Direction.SHORT,
                                    strength=0.5, timestamp=ts, metadata={"z": z, "role": "leg_a"}),
                        SignalEvent(strategy_id=self.strategy_id, symbol=sym_b, direction=Direction.LONG,
                                    strength=0.5, timestamp=ts, metadata={"z": z, "role": "leg_b"}),
                    ])
        return signals

    def _close_pair(
        self, sym_a: str, sym_b: str, trade: dict[str, object], ts: datetime, reason: str
    ) -> list[SignalEvent]:
        direction = trade["direction"]
        if direction == "long_spread":
            return [
                SignalEvent(strategy_id=self.strategy_id, symbol=sym_a, direction=Direction.FLAT,
                            strength=1.0, timestamp=ts, metadata={"reason": reason}),
                SignalEvent(strategy_id=self.strategy_id, symbol=sym_b, direction=Direction.FLAT,
                            strength=1.0, timestamp=ts, metadata={"reason": reason}),
            ]
        return [
            SignalEvent(strategy_id=self.strategy_id, symbol=sym_a, direction=Direction.FLAT,
                        strength=1.0, timestamp=ts, metadata={"reason": reason}),
            SignalEvent(strategy_id=self.strategy_id, symbol=sym_b, direction=Direction.FLAT,
                        strength=1.0, timestamp=ts, metadata={"reason": reason}),
        ]
