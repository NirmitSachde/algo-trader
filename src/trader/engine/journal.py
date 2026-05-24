from __future__ import annotations

import json
from datetime import datetime
from typing import Generator, Optional

import duckdb

from trader.events.types import (
    AnyEvent,
    FillEvent,
    MarketEvent,
    OrderEvent,
    RiskEvent,
    SignalEvent,
)


def _serialize(event: AnyEvent) -> str:
    return event.model_dump_json()


def _deserialize(kind: str, payload: str) -> AnyEvent:
    dispatch: dict[str, type[AnyEvent]] = {
        "market": MarketEvent,
        "signal": SignalEvent,
        "order": OrderEvent,
        "fill": FillEvent,
        "risk": RiskEvent,
    }
    cls = dispatch[kind]
    return cls.model_validate_json(payload)  # type: ignore[return-value]


class Journal:
    def __init__(self, db_path: str = "data/journal.duckdb") -> None:
        self._db_path = db_path
        self._conn = duckdb.connect(db_path)
        self._setup()

    def _setup(self) -> None:
        self._conn.execute("""
            CREATE SEQUENCE IF NOT EXISTS events_seq START 1;
            CREATE TABLE IF NOT EXISTS events (
                seq     BIGINT PRIMARY KEY DEFAULT nextval('events_seq'),
                kind    VARCHAR NOT NULL,
                payload JSON    NOT NULL,
                ts      TIMESTAMP NOT NULL,
                processed BOOLEAN DEFAULT FALSE
            );
            CREATE TABLE IF NOT EXISTS checkpoints (
                id          INTEGER PRIMARY KEY DEFAULT 1,
                last_seq    BIGINT NOT NULL DEFAULT 0,
                updated_at  TIMESTAMP NOT NULL
            );
        """)

    def append(self, event: AnyEvent) -> int:
        kind = event.event_type
        payload = _serialize(event)
        ts: datetime = getattr(event, "timestamp", datetime.utcnow())
        result = self._conn.execute(
            "INSERT INTO events (kind, payload, ts) VALUES (?, ?, ?) RETURNING seq",
            [kind, payload, ts],
        ).fetchone()
        assert result is not None
        return int(result[0])

    def mark_processed(self, seq: int) -> None:
        self._conn.execute("UPDATE events SET processed = TRUE WHERE seq = ?", [seq])

    def save_checkpoint(self, seq: int) -> None:
        self._conn.execute("""
            INSERT INTO checkpoints (id, last_seq, updated_at)
            VALUES (1, ?, ?)
            ON CONFLICT (id) DO UPDATE SET last_seq = excluded.last_seq, updated_at = excluded.updated_at
        """, [seq, datetime.utcnow()])

    def last_checkpoint(self) -> int:
        row = self._conn.execute(
            "SELECT last_seq FROM checkpoints WHERE id = 1"
        ).fetchone()
        return int(row[0]) if row else 0

    def replay(self, since_seq: Optional[int] = None) -> Generator[tuple[int, AnyEvent], None, None]:
        start = since_seq if since_seq is not None else self.last_checkpoint()
        rows = self._conn.execute(
            "SELECT seq, kind, payload FROM events WHERE seq > ? AND processed = FALSE ORDER BY seq",
            [start],
        ).fetchall()
        for seq, kind, payload in rows:
            yield int(seq), _deserialize(kind, payload)

    def close(self) -> None:
        self._conn.close()

    # --- query helpers for dashboard ---

    def get_fills(self, limit: int = 1000) -> list[dict[str, object]]:
        rows = self._conn.execute(
            "SELECT seq, payload, ts FROM events WHERE kind = 'fill' ORDER BY seq DESC LIMIT ?",
            [limit],
        ).fetchall()
        result = []
        for seq, payload, ts in rows:
            data = json.loads(payload)
            data["seq"] = seq
            data["db_ts"] = str(ts)
            result.append(data)
        return result

    def get_equity_curve(self) -> list[dict[str, object]]:
        rows = self._conn.execute(
            "SELECT payload, ts FROM events WHERE kind = 'fill' ORDER BY seq"
        ).fetchall()
        return [{"payload": json.loads(p), "ts": str(t)} for p, t in rows]
