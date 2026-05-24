from __future__ import annotations

import asyncio
import signal
import structlog
from typing import Callable, Optional

from trader.engine.journal import Journal
from trader.events.queue import EventQueue
from trader.events.types import (
    AnyEvent,
    FillEvent,
    MarketEvent,
    OrderEvent,
    RiskEvent,
    SignalEvent,
)

log = structlog.get_logger()

HandlerFn = Callable[[AnyEvent], None]


class EventRunner:
    def __init__(self, journal: Journal, queue: EventQueue) -> None:
        self._journal = journal
        self._queue = queue
        self._handlers: dict[str, list[HandlerFn]] = {
            "market": [],
            "signal": [],
            "order": [],
            "fill": [],
            "risk": [],
        }
        self._running = False
        self._last_seq: int = 0

    def subscribe(self, event_type: str, handler: HandlerFn) -> None:
        self._handlers[event_type].append(handler)

    def publish(self, event: AnyEvent) -> None:
        seq = self._journal.append(event)
        self._queue.put(event)
        log.debug("published", event_type=event.event_type, seq=seq)

    def _dispatch(self, event: AnyEvent) -> None:
        for handler in self._handlers.get(event.event_type, []):
            try:
                handler(event)
            except Exception:
                log.exception("handler error", event_type=event.event_type)

    def recover_from_journal(self) -> int:
        count = 0
        for seq, event in self._journal.replay():
            self._dispatch(event)
            self._journal.mark_processed(seq)
            self._last_seq = seq
            count += 1
        if count:
            log.info("recovered events from journal", count=count)
        return count

    async def run(self) -> None:
        self._running = True
        loop = asyncio.get_event_loop()

        def _stop() -> None:
            log.info("shutdown signal received")
            self._running = False

        loop.add_signal_handler(signal.SIGTERM, _stop)
        loop.add_signal_handler(signal.SIGINT, _stop)

        log.info("event runner started")
        while self._running:
            event = self._queue.get()
            if event is None:
                await asyncio.sleep(0.01)
                continue
            self._dispatch(event)

        self._journal.save_checkpoint(self._last_seq)
        log.info("event runner stopped, checkpoint saved", seq=self._last_seq)

    def stop(self) -> None:
        self._running = False
