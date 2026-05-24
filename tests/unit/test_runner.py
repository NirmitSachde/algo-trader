from __future__ import annotations

from datetime import datetime

from trader.engine.journal import Journal
from trader.engine.replay import build_runner_from_journal
from trader.engine.runner import EventRunner
from trader.events.queue import EventQueue
from trader.events.types import Bar, MarketEvent, SignalEvent, Direction


def _journal() -> Journal:
    return Journal(db_path=":memory:")


def _market_event(symbol: str = "AAPL") -> MarketEvent:
    bar = Bar(open=100, high=105, low=98, close=102, volume=1e6)
    return MarketEvent(symbol=symbol, timestamp=datetime(2024, 1, 2), bar=bar)


def test_runner_subscribe_and_dispatch() -> None:
    journal = _journal()
    queue = EventQueue()
    runner = EventRunner(journal=journal, queue=queue)

    received: list[str] = []

    def handler(evt: object) -> None:
        if isinstance(evt, MarketEvent):
            received.append(evt.symbol)

    runner.subscribe("market", handler)
    evt = _market_event("TSLA")
    runner.publish(evt)

    # manually dispatch via queue
    queued = queue.get()
    assert queued is not None
    runner._dispatch(queued)
    assert received == ["TSLA"]


def test_runner_publish_writes_journal() -> None:
    journal = _journal()
    queue = EventQueue()
    runner = EventRunner(journal=journal, queue=queue)

    runner.publish(_market_event())
    rows = journal.get_fills(limit=100)
    # no fills, but event was written — check via replay
    replayed = list(journal.replay(since_seq=0))
    assert len(replayed) == 1


def test_runner_multiple_subscribers() -> None:
    journal = _journal()
    queue = EventQueue()
    runner = EventRunner(journal=journal, queue=queue)

    log1: list[str] = []
    log2: list[str] = []
    runner.subscribe("market", lambda e: log1.append("1"))
    runner.subscribe("market", lambda e: log2.append("2"))

    runner._dispatch(_market_event())
    assert log1 == ["1"]
    assert log2 == ["2"]


def test_runner_recover_from_journal() -> None:
    journal = _journal()
    queue = EventQueue()
    runner = EventRunner(journal=journal, queue=queue)

    events = [_market_event(f"SYM{i}") for i in range(5)]
    for evt in events:
        journal.append(evt)

    recovered: list[str] = []
    runner.subscribe("market", lambda e: recovered.append(getattr(e, "symbol", "")))
    count = runner.recover_from_journal()
    assert count == 5
    assert len(recovered) == 5


def test_runner_stop() -> None:
    journal = _journal()
    queue = EventQueue()
    runner = EventRunner(journal=journal, queue=queue)
    runner.stop()
    assert runner._running is False


def test_build_runner_from_journal() -> None:
    journal = _journal()
    events = [_market_event(f"X{i}") for i in range(3)]
    for evt in events:
        journal.append(evt)
        journal.mark_processed(list(journal.replay(since_seq=0))[-1][0] if list(journal.replay(since_seq=0)) else 1)

    # write fresh unprocessed events
    fresh_journal = _journal()
    for evt in events:
        fresh_journal.append(evt)

    runner2, queue2 = build_runner_from_journal(":memory:")
    assert runner2 is not None
    assert queue2 is not None
