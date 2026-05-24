from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Generator

from trader.events.types import MarketEvent


class DataHandler(ABC):
    @abstractmethod
    def stream_events(self) -> Generator[MarketEvent, None, None]:
        ...

    @abstractmethod
    def get_latest_bar(self, symbol: str) -> MarketEvent | None:
        ...
