from __future__ import annotations

from abc import ABC, abstractmethod

from trader.events.types import FillEvent, OrderEvent


class ExecutionHandler(ABC):
    @abstractmethod
    def execute_order(self, order: OrderEvent) -> FillEvent | None:
        ...
