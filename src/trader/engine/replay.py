from __future__ import annotations

from trader.engine.journal import Journal
from trader.engine.runner import EventRunner
from trader.events.queue import EventQueue


def build_runner_from_journal(db_path: str) -> tuple[EventRunner, EventQueue]:
    journal = Journal(db_path=db_path)
    queue = EventQueue()
    runner = EventRunner(journal=journal, queue=queue)
    runner.recover_from_journal()
    return runner, queue
