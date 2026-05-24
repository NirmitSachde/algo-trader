.PHONY: install dev up down test lint typecheck backtest clean

install:
	uv sync

dev:
	uv sync --all-extras

up:
	docker compose up -d live-runner dashboard

down:
	docker compose down

test:
	uv run pytest

lint:
	uv run ruff check src/ tests/
	uv run ruff format --check src/ tests/

format:
	uv run ruff format src/ tests/
	uv run ruff check --fix src/ tests/

typecheck:
	uv run mypy src/

backtest:
	uv run python -m trader.cli backtest --strategy mean_reversion

backfill:
	uv run python scripts/backfill.py

dashboard:
	uv run streamlit run src/trader/app/streamlit_app.py

ci: lint typecheck test
