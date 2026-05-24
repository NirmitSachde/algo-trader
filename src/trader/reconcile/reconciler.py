from __future__ import annotations

import asyncio
import structlog
from datetime import datetime
from typing import Optional

from alpaca.trading.client import TradingClient

from trader.alerts.ntfy_publisher import NtfyPublisher
from trader.config import settings
from trader.portfolio.portfolio import Portfolio

log = structlog.get_logger()


class Reconciler:
    def __init__(
        self,
        portfolio: Portfolio,
        ntfy: Optional[NtfyPublisher] = None,
        interval_seconds: int = 300,
    ) -> None:
        self._portfolio = portfolio
        self._ntfy = ntfy
        self._interval = interval_seconds
        self._halted = False
        self._client = TradingClient(
            api_key=settings.alpaca_api_key,
            secret_key=settings.alpaca_secret,
            paper=True,
        )

    async def run(self) -> None:
        while True:
            await asyncio.sleep(self._interval)
            await self._reconcile()

    async def _reconcile(self) -> None:
        try:
            broker_positions = self._client.get_all_positions()
        except Exception as exc:
            log.error("failed to fetch broker positions", error=str(exc))
            return

        broker_dict: dict[str, float] = {
            p.symbol: float(p.qty) for p in broker_positions
        }
        local_dict: dict[str, float] = {
            sym: pos.qty for sym, pos in self._portfolio.positions.items()
        }

        drift: dict[str, object] = {}
        all_syms = set(broker_dict.keys()) | set(local_dict.keys())
        for sym in all_syms:
            b = broker_dict.get(sym, 0.0)
            l = local_dict.get(sym, 0.0)
            if abs(b - l) > 0.01:
                drift[sym] = {"broker": b, "local": l, "diff": b - l}

        if drift:
            log.critical("POSITION DRIFT DETECTED", drift=drift)
            self._halted = True
            if self._ntfy:
                self._ntfy.reconciliation_alert(drift)
        else:
            log.info("reconciliation OK", ts=str(datetime.utcnow()))
            self._halted = False

    @property
    def is_halted(self) -> bool:
        return self._halted
