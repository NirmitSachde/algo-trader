from __future__ import annotations

import os
from datetime import date, datetime
from pathlib import Path
from typing import Generator, Optional

import polars as pl
import yfinance as yf
import structlog

from trader.events.types import Bar, MarketEvent
from trader.data.handlers.base import DataHandler

log = structlog.get_logger()


def download_bars(
    symbols: list[str],
    start: str,
    end: str,
    data_dir: str = "data/historical",
) -> None:
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    for sym in symbols:
        path = Path(data_dir) / f"{sym}.parquet"
        if path.exists():
            continue
        log.info("downloading", symbol=sym, start=start, end=end)
        df = yf.download(sym, start=start, end=end, auto_adjust=True, progress=False)
        if df.empty:
            log.warning("no data returned", symbol=sym)
            continue
        df = df.reset_index()
        df.columns = [c.lower() if isinstance(c, str) else c[0].lower() for c in df.columns]
        pl.from_pandas(df).write_parquet(str(path))
        log.info("saved", symbol=sym, rows=len(df))


class HistoricalDataHandler(DataHandler):
    def __init__(
        self,
        symbols: list[str],
        data_dir: str = "data/historical",
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> None:
        self._symbols = symbols
        self._data_dir = data_dir
        self._start = start
        self._end = end
        self._frames: dict[str, pl.DataFrame] = {}
        self._latest: dict[str, MarketEvent] = {}
        self._load()

    def _load(self) -> None:
        for sym in self._symbols:
            path = Path(self._data_dir) / f"{sym}.parquet"
            if not path.exists():
                log.warning("parquet not found, skipping", symbol=sym, path=str(path))
                continue
            df = pl.read_parquet(str(path))
            # Normalise the date column — yfinance reset_index() names it "index" or "Date"
            for candidate in ("index", "Date", "Datetime"):
                if candidate in df.columns:
                    df = df.rename({candidate: "date"})
                    break
            # Cast to Date type if it's a datetime
            if df["date"].dtype == pl.Datetime or str(df["date"].dtype).startswith("Datetime"):
                df = df.with_columns(pl.col("date").cast(pl.Date))
            if self._start:
                df = df.filter(pl.col("date") >= pl.lit(self._start).str.to_date())
            if self._end:
                df = df.filter(pl.col("date") <= pl.lit(self._end).str.to_date())
            self._frames[sym] = df

    def stream_events(self) -> Generator[MarketEvent, None, None]:
        # merge all symbols, sort by date
        dfs = []
        for sym, df in self._frames.items():
            dfs.append(df.with_columns(pl.lit(sym).alias("symbol")))
        if not dfs:
            return
        combined = pl.concat(dfs).sort("date")
        for row in combined.iter_rows(named=True):
            dt = row["date"]
            if isinstance(dt, date) and not isinstance(dt, datetime):
                dt = datetime(dt.year, dt.month, dt.day, 16, 0, 0)
            bar = Bar(
                open=float(row.get("open", 0)),
                high=float(row.get("high", 0)),
                low=float(row.get("low", 0)),
                close=float(row.get("close", 0)),
                volume=float(row.get("volume", 0)),
                vwap=row.get("vwap"),
            )
            event = MarketEvent(symbol=row["symbol"], timestamp=dt, bar=bar)
            self._latest[row["symbol"]] = event
            yield event

    def get_latest_bar(self, symbol: str) -> MarketEvent | None:
        return self._latest.get(symbol)

    def get_bars(self, symbol: str) -> pl.DataFrame:
        return self._frames.get(symbol, pl.DataFrame())
