from __future__ import annotations

import hashlib
import time
import uuid
from datetime import datetime
from typing import Optional

import structlog
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide as AlpacaOrderSide, TimeInForce as AlpacaTIF

from trader.config import settings
from trader.events.types import FillEvent, OrderEvent, OrderSide
from trader.execution.base import ExecutionHandler

log = structlog.get_logger()


class AlpacaExecutionHandler(ExecutionHandler):
    def __init__(self) -> None:
        # Paper-only assertion
        assert "paper" in settings.alpaca_base_url, "Live execution prohibited"
        self._client = TradingClient(
            api_key=settings.alpaca_api_key,
            secret_key=settings.alpaca_secret,
            paper=True,
        )

    def _make_client_order_id(self, order: OrderEvent, attempt: int = 0) -> str:
        raw = f"{order.strategy_id}:{order.signal_uuid}:{attempt}"
        return hashlib.sha256(raw.encode()).hexdigest()[:32]

    def execute_order(self, order: OrderEvent) -> FillEvent | None:
        client_order_id = self._make_client_order_id(order)
        alpaca_side = AlpacaOrderSide.BUY if order.side == OrderSide.BUY else AlpacaOrderSide.SELL

        try:
            req = MarketOrderRequest(
                symbol=order.symbol,
                qty=order.qty,
                side=alpaca_side,
                time_in_force=AlpacaTIF.DAY,
                client_order_id=client_order_id,
            )
            alpaca_order = self._client.submit_order(req)
            log.info("order submitted", symbol=order.symbol, id=client_order_id)
        except Exception as exc:
            err_str = str(exc)
            if "409" in err_str or "already exists" in err_str.lower():
                log.info("duplicate order detected, fetching existing", client_order_id=client_order_id)
                alpaca_order = self._client.get_order_by_client_id(client_order_id)
            else:
                log.error("order submission failed", error=err_str)
                return None

        # poll for fill
        for _ in range(30):
            time.sleep(1)
            try:
                filled = self._client.get_order_by_id(str(alpaca_order.id))
                if filled.status.value in ("filled", "partially_filled"):
                    fill_price = float(filled.filled_avg_price or 0)
                    qty = float(filled.filled_qty or order.qty)
                    return FillEvent(
                        client_order_id=client_order_id,
                        fill_id=str(filled.id),
                        symbol=order.symbol,
                        qty=qty,
                        price=fill_price,
                        side=order.side,
                        timestamp=datetime.utcnow(),
                        fees=0.0,
                        strategy_id=order.strategy_id,
                    )
            except Exception:
                continue

        log.warning("order not filled within timeout", client_order_id=client_order_id)
        return None
