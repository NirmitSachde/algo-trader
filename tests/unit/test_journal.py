from __future__ import annotations

from datetime import datetime

import pytest

from trader.engine.journal import Journal
from trader.events.types import Bar, FillEvent, MarketEvent, OrderSide, SignalEvent, Direction


def _journal() -> Journal:
    return Journal(db_path=":memory:")


def test_append_and_replay() -> None:
    j = _journal()
    bar = Bar(open=100, high=105, low=98, close=102, volume=1e6)
    evt = MarketEvent(symbol="AAPL", timestamp=datetime(2024, 1, 2), bar=bar)
    seq = j.append(evt)
    assert seq >= 1
    replayed = list(j.replay(since_seq=0))
    assert len(replayed) == 1
    seq2, event2 = replayed[0]
    assert seq2 == seq
    assert isinstance(event2, MarketEvent)
    assert event2.symbol == "AAPL"


def test_mark_processed() -> None:
    j = _journal()
    bar = Bar(open=100, high=105, low=98, close=102, volume=1e6)
    evt = MarketEvent(symbol="AAPL", timestamp=datetime(2024, 1, 2), bar=bar)
    seq = j.append(evt)
    j.mark_processed(seq)
    replayed = list(j.replay(since_seq=0))
    assert len(replayed) == 0


def test_checkpoint() -> None:
    j = _journal()
    assert j.last_checkpoint() == 0
    j.save_checkpoint(42)
    assert j.last_checkpoint() == 42


def test_multiple_event_types() -> None:
    j = _journal()
    bar = Bar(open=100, high=105, low=98, close=102, volume=1e6)
    events = [
        MarketEvent(symbol="AAPL", timestamp=datetime(2024, 1, 2), bar=bar),
        SignalEvent(strategy_id="s", symbol="AAPL", direction=Direction.LONG,
                    strength=0.5, timestamp=datetime(2024, 1, 2)),
        FillEvent(client_order_id="c1", fill_id="f1", symbol="AAPL",
                  qty=10, price=102, side=OrderSide.BUY, timestamp=datetime(2024, 1, 2)),
    ]
    for evt in events:
        j.append(evt)
    replayed = list(j.replay(since_seq=0))
    assert len(replayed) == 3
