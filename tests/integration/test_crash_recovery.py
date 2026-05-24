from __future__ import annotations

from datetime import datetime

from trader.engine.journal import Journal
from trader.engine.runner import EventRunner
from trader.events.queue import EventQueue
from trader.events.types import Bar, MarketEvent, SignalEvent, Direction


def _make_events(n: int) -> list[MarketEvent]:
    bar = Bar(open=100, high=105, low=98, close=102, volume=1e6)
    return [
        MarketEvent(symbol="AAPL", timestamp=datetime(2024, 1, i % 28 + 1), bar=bar)
        for i in range(n)
    ]


def test_all_events_processed_after_restart() -> None:
    """Write N events, process half, simulate crash, restart, verify all processed exactly once."""
    journal = Journal(db_path=":memory:")
    queue = EventQueue()
    runner = EventRunner(journal=journal, queue=queue)

    events = _make_events(20)
    seqs = [journal.append(evt) for evt in events]

    processed: list[int] = []

    def handler(evt: object) -> None:
        if isinstance(evt, MarketEvent):
            processed.append(1)

    runner.subscribe("market", handler)

    # process first 10 via replay
    count = 0
    for seq, evt in journal.replay(since_seq=0):
        runner._dispatch(evt)
        journal.mark_processed(seq)
        runner._last_seq = seq
        count += 1
        if count == 10:
            # simulate crash here — stop
            journal.save_checkpoint(seq)
            break

    assert len(processed) == 10

    # restart: new runner, replay unprocessed
    journal2 = journal  # same in-memory DB
    queue2 = EventQueue()
    runner2 = EventRunner(journal=journal2, queue=queue2)
    processed2: list[int] = []

    def handler2(evt: object) -> None:
        if isinstance(evt, MarketEvent):
            processed2.append(1)

    runner2.subscribe("market", handler2)
    recovered = runner2.recover_from_journal()
    assert recovered == 10  # remaining 10 events
    assert len(processed2) == 10


def test_no_duplicate_on_clean_restart() -> None:
    journal = Journal(db_path=":memory:")
    queue = EventQueue()
    runner = EventRunner(journal=journal, queue=queue)

    events = _make_events(5)
    for evt in events:
        journal.append(evt)

    processed: list[int] = []

    def handler(evt: object) -> None:
        if isinstance(evt, MarketEvent):
            processed.append(1)

    runner.subscribe("market", handler)
    runner.recover_from_journal()

    # second recovery should process nothing
    runner.recover_from_journal()
    assert len(processed) == 5
