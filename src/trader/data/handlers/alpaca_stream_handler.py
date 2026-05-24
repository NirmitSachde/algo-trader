from __future__ import annotations

import asyncio
import structlog
from datetime import datetime
from typing import Callable

from alpaca.data.live import StockDataStream
from alpaca.data.models import Bar as AlpacaBar

from trader.config import settings
from trader.events.types import Bar, MarketEvent

log = structlog.get_logger()

MarketCallback = Callable[[MarketEvent], None]


class AlpacaStreamHandler:
    def __init__(self, symbols: list[str], on_bar: MarketCallback) -> None:
        self._symbols = symbols
        self._on_bar = on_bar
        self._stream: StockDataStream | None = None
        self._reconnect_delay = 1.0

    async def start(self) -> None:
        while True:
            try:
                log.info("connecting to alpaca stream", symbols=self._symbols)
                self._stream = StockDataStream(
                    api_key=settings.alpaca_api_key,
                    secret_key=settings.alpaca_secret,
                    feed="iex",
                )
                self._stream.subscribe_bars(self._handle_bar, *self._symbols)
                await self._stream._run_forever()
                self._reconnect_delay = 1.0
            except Exception as exc:
                log.warning(
                    "stream disconnected, reconnecting",
                    error=str(exc),
                    delay=self._reconnect_delay,
                )
                await asyncio.sleep(self._reconnect_delay)
                self._reconnect_delay = min(self._reconnect_delay * 2, 60.0)

    async def _handle_bar(self, bar: AlpacaBar) -> None:
        event = MarketEvent(
            symbol=bar.symbol,
            timestamp=bar.timestamp if isinstance(bar.timestamp, datetime) else datetime.utcnow(),
            bar=Bar(
                open=float(bar.open),
                high=float(bar.high),
                low=float(bar.low),
                close=float(bar.close),
                volume=float(bar.volume),
                vwap=float(bar.vwap) if hasattr(bar, "vwap") and bar.vwap else None,
            ),
        )
        self._on_bar(event)
