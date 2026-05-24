from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class Direction(str, Enum):
    LONG = "long"
    SHORT = "short"
    FLAT = "flat"


class OrderSide(str, Enum):
    BUY = "buy"
    SELL = "sell"


class OrderType(str, Enum):
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    STOP_LIMIT = "stop_limit"


class TimeInForce(str, Enum):
    DAY = "day"
    GTC = "gtc"
    IOC = "ioc"
    FOK = "fok"


class RiskSeverity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class Bar(BaseModel):
    open: float
    high: float
    low: float
    close: float
    volume: float
    vwap: Optional[float] = None


class MarketEvent(BaseModel):
    event_type: str = "market"
    symbol: str
    timestamp: datetime
    bar: Bar


class SignalEvent(BaseModel):
    event_type: str = "signal"
    strategy_id: str
    signal_uuid: str = Field(default_factory=lambda: str(uuid.uuid4()))
    symbol: str
    direction: Direction
    strength: float = Field(ge=0.0, le=1.0)
    timestamp: datetime
    metadata: dict[str, object] = Field(default_factory=dict)


class OrderEvent(BaseModel):
    event_type: str = "order"
    client_order_id: str
    strategy_id: str
    signal_uuid: str
    symbol: str
    qty: float
    side: OrderSide
    order_type: OrderType = OrderType.MARKET
    time_in_force: TimeInForce = TimeInForce.DAY
    limit_price: Optional[float] = None
    timestamp: datetime


class FillEvent(BaseModel):
    event_type: str = "fill"
    client_order_id: str
    fill_id: str
    symbol: str
    qty: float
    price: float
    side: OrderSide
    timestamp: datetime
    fees: float = 0.0
    strategy_id: str = ""


class RiskEvent(BaseModel):
    event_type: str = "risk"
    reason: str
    symbol_or_portfolio: str
    timestamp: datetime
    severity: RiskSeverity = RiskSeverity.WARNING
    details: dict[str, object] = Field(default_factory=dict)


AnyEvent = MarketEvent | SignalEvent | OrderEvent | FillEvent | RiskEvent
