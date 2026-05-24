from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pandas as pd
import structlog
import yfinance as yf

log = structlog.get_logger()

_CACHE_FILE = Path("data/universe_cache.json")


def _fetch_sp500_tickers() -> list[str]:
    table = pd.read_html("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies")
    return list(table[0]["Symbol"].str.replace(".", "-", regex=False).tolist())


def load_universe(
    refresh: bool = False,
    min_avg_dollar_volume: float = 20e6,
    lookback_days: int = 60,
) -> list[str]:
    if _CACHE_FILE.exists() and not refresh:
        with open(_CACHE_FILE) as f:
            return json.load(f)["tickers"]

    log.info("fetching S&P 500 universe")
    tickers = _fetch_sp500_tickers()

    log.info("filtering by liquidity", n=len(tickers))
    liquid: list[str] = []
    for sym in tickers:
        try:
            df = yf.download(sym, period=f"{lookback_days}d", auto_adjust=True, progress=False)
            if df.empty:
                continue
            avg_dollar_vol = (df["Close"] * df["Volume"]).mean()
            if avg_dollar_vol >= min_avg_dollar_volume:
                liquid.append(sym)
        except Exception:
            continue

    _CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(_CACHE_FILE, "w") as f:
        json.dump({"tickers": liquid}, f)

    log.info("universe loaded", count=len(liquid))
    return liquid
