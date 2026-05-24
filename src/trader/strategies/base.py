from __future__ import annotations

from typing import Protocol, runtime_checkable

from trader.events.types import MarketEvent, SignalEvent


@runtime_checkable
class Strategy(Protocol):
    strategy_id: str

    def on_market_event(self, event: MarketEvent) -> list[SignalEvent]:
        ...

    def warmup_days(self) -> int:
        ...

    def reset(self) -> None:
        ...
