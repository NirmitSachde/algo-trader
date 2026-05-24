from __future__ import annotations

import asyncio
from collections import deque
from typing import Optional

from trader.events.types import AnyEvent


class EventQueue:
    def __init__(self) -> None:
        self._queue: deque[AnyEvent] = deque()
        self._event = asyncio.Event()

    def put(self, event: AnyEvent) -> None:
        self._queue.append(event)
        self._event.set()

    def get(self) -> Optional[AnyEvent]:
        if self._queue:
            return self._queue.popleft()
        return None

    def empty(self) -> bool:
        return len(self._queue) == 0

    def size(self) -> int:
        return len(self._queue)

    async def wait_for_event(self) -> None:
        await self._event.wait()
        self._event.clear()
