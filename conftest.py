"""Pytest configuration — set environment variables before any imports."""
import os

os.environ.setdefault("ALPACA_API_KEY", "test_paper_key")
os.environ.setdefault("ALPACA_SECRET", "test_paper_secret")
os.environ.setdefault("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")
os.environ.setdefault("DB_PATH", ":memory:")
