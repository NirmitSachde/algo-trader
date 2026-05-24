from __future__ import annotations

import structlog
import requests

from trader.config import settings

log = structlog.get_logger()

_PRIORITY_MAP = {"low": "2", "default": "3", "high": "4", "urgent": "5"}


class NtfyPublisher:
    def __init__(self, topic: str | None = None, base_url: str | None = None) -> None:
        self._topic = topic or settings.ntfy_topic
        self._base_url = base_url or settings.ntfy_base_url

    def send(
        self,
        message: str,
        title: str = "Algo Trader",
        priority: str = "default",
        tags: list[str] | None = None,
    ) -> bool:
        url = f"{self._base_url}/{self._topic}"
        headers = {
            "Title": title,
            "Priority": _PRIORITY_MAP.get(priority, "3"),
        }
        if tags:
            headers["Tags"] = ",".join(tags)
        try:
            resp = requests.post(url, data=message.encode(), headers=headers, timeout=5)
            return resp.status_code == 200
        except Exception as exc:
            log.warning("ntfy send failed", error=str(exc))
            return False

    def fill_alert(self, symbol: str, qty: float, price: float, side: str) -> None:
        self.send(
            f"{side.upper()} {qty:.0f} {symbol} @ ${price:.2f}",
            title="Fill",
            priority="default",
            tags=["chart_with_upwards_trend"],
        )

    def risk_alert(self, reason: str, symbol: str) -> None:
        self.send(
            f"Risk limit: {reason} on {symbol}",
            title="Risk Alert",
            priority="high",
            tags=["warning"],
        )

    def reconciliation_alert(self, diff: dict[str, object]) -> None:
        self.send(
            f"Position drift detected: {diff}",
            title="Reconciliation Alert",
            priority="urgent",
            tags=["rotating_light"],
        )

    def daily_summary(self, pnl: float, n_trades: int, equity: float) -> None:
        self.send(
            f"Daily P&L: ${pnl:+.2f} | Trades: {n_trades} | Equity: ${equity:,.0f}",
            title="Daily Summary",
            priority="default",
            tags=["calendar"],
        )
