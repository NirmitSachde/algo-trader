#!/usr/bin/env python3
"""Download historical bars for the trading universe."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from trader.data.handlers.historical_handler import download_bars

DEFAULT_SYMBOLS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA", "JPM", "JNJ",
    "V", "PG", "UNH", "MA", "HD", "CVX", "MRK", "LLY", "ABBV", "PEP", "KO",
    "BAC", "WMT", "AVGO", "TMO", "COST", "DHR", "ACN", "MCD", "CSCO", "ABT",
    "XOM", "WFC", "NEE", "DIS", "PM", "TXN", "BMY", "AMGN", "RTX", "ORCL",
    "QCOM", "HON", "INTU", "SPGI", "LOW", "IBM", "GS", "CAT", "GE", "AXP",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Download historical bars")
    parser.add_argument("--start", default="2010-01-01")
    parser.add_argument("--end", default="2025-01-01")
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--symbols", nargs="*", default=DEFAULT_SYMBOLS)
    args = parser.parse_args()

    Path(args.data_dir).mkdir(parents=True, exist_ok=True)
    print(f"Downloading {len(args.symbols)} symbols from {args.start} to {args.end}")
    download_bars(args.symbols, args.start, args.end, args.data_dir)
    print("Done.")


if __name__ == "__main__":
    main()
