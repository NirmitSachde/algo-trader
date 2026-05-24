from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

import structlog

log = structlog.get_logger()


def _setup_logging(level: str = "INFO") -> None:
    import logging
    structlog.configure(
        processors=[
            structlog.stdlib.filter_by_level,
            structlog.stdlib.add_logger_name,
            structlog.stdlib.add_log_level,
            structlog.stdlib.PositionalArgumentsFormatter(),
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.dev.ConsoleRenderer(),
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )
    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO))


def cmd_backtest(args: argparse.Namespace) -> None:
    from trader.config import settings
    from trader.data.handlers.historical_handler import HistoricalDataHandler
    from trader.engine.journal import Journal
    from trader.engine.runner import EventRunner
    from trader.events.queue import EventQueue
    from trader.execution.simulated import SimulatedExecutionHandler
    from trader.portfolio.portfolio import Portfolio
    from trader.risk.manager import RiskManager
    from trader.eval.metrics import full_report

    Path(settings.db_path).parent.mkdir(parents=True, exist_ok=True)

    symbols = ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "JPM", "JNJ", "V", "PG"]
    if args.smoke_test:
        symbols = ["AAPL", "MSFT"]

    handler = HistoricalDataHandler(symbols=symbols, data_dir=settings.data_dir)

    portfolio = Portfolio(initial_capital=100_000.0)
    executor = SimulatedExecutionHandler(slippage_bps=5.0)
    risk = RiskManager(portfolio=portfolio)
    journal = Journal(db_path=":memory:")
    queue = EventQueue()
    runner = EventRunner(journal=journal, queue=queue)

    # pick strategy
    if args.strategy == "mean_reversion":
        from trader.strategies.mean_reversion import MeanReversionBollinger
        strategy: object = MeanReversionBollinger()
    elif args.strategy == "xs_momentum":
        from trader.strategies.xs_momentum import CrossSectionalMomentum
        strategy = CrossSectionalMomentum()
    elif args.strategy == "pairs_trading":
        from trader.strategies.pairs_trading import PairsTrading
        strategy = PairsTrading()
    else:
        from trader.strategies.vol_breakout import VolatilityBreakout
        strategy = VolatilityBreakout()

    current_prices: dict[str, float] = {}
    equity_curve: list[float] = [100_000.0]
    day = 0

    for market_event in handler.stream_events():
        current_prices[market_event.symbol] = market_event.bar.close
        executor.update_prices({market_event.symbol: market_event.bar.close})

        from trader.strategies.base import Strategy as StrategyProto
        if isinstance(strategy, StrategyProto):
            signals = strategy.on_market_event(market_event)
        else:
            signals = []

        for signal in signals:
            equity = portfolio.mark_to_market(current_prices)
            order = portfolio.signal_to_order(signal, current_prices.get(signal.symbol, 0), equity)
            if order is None:
                continue
            allowed, risk_evt = risk.check_order(order, current_prices)
            if not allowed:
                continue
            fill = executor.execute_order(order)
            if fill:
                portfolio.on_fill(fill)

        day += 1
        if day % 21 == 0:
            equity = portfolio.mark_to_market(current_prices)
            equity_curve.append(equity)
            risk.update_equity(equity, day)

    metrics = full_report(equity_curve)
    print(f"\n{'='*50}")
    print(f"Strategy: {args.strategy}")
    print(f"{'='*50}")
    for k, v in metrics.items():
        print(f"  {k:25s}: {v:.4f}")
    print(f"{'='*50}\n")

    Path(settings.results_dir).mkdir(parents=True, exist_ok=True)
    import json
    result_path = Path(settings.results_dir) / f"{args.strategy}_backtest.json"
    with open(result_path, "w") as f:
        json.dump({**metrics, "equity_curve": equity_curve}, f, indent=2)
    print(f"Results saved to {result_path}")


def cmd_live(args: argparse.Namespace) -> None:
    asyncio.run(_run_live())


async def _run_live() -> None:
    from trader.config import settings
    from trader.engine.journal import Journal
    from trader.engine.runner import EventRunner
    from trader.events.queue import EventQueue
    from trader.portfolio.portfolio import Portfolio
    from trader.risk.manager import RiskManager
    from trader.execution.alpaca import AlpacaExecutionHandler
    from trader.reconcile.reconciler import Reconciler
    from trader.alerts.ntfy_publisher import NtfyPublisher
    from trader.data.handlers.alpaca_stream_handler import AlpacaStreamHandler
    from trader.strategies.mean_reversion import MeanReversionBollinger

    Path(settings.db_path).parent.mkdir(parents=True, exist_ok=True)

    ntfy = NtfyPublisher()
    journal = Journal(db_path=settings.db_path)
    queue = EventQueue()
    runner = EventRunner(journal=journal, queue=queue)
    runner.recover_from_journal()

    portfolio = Portfolio(initial_capital=100_000.0)
    executor = AlpacaExecutionHandler()
    risk = RiskManager(portfolio=portfolio, ntfy=ntfy)
    reconciler = Reconciler(portfolio=portfolio, ntfy=ntfy)
    strategy = MeanReversionBollinger()

    symbols = ["AAPL", "MSFT", "GOOGL", "AMZN", "META"]
    current_prices: dict[str, float] = {}

    def on_market_event(event: object) -> None:
        from trader.events.types import MarketEvent
        if not isinstance(event, MarketEvent):
            return
        current_prices[event.symbol] = event.bar.close
        signals = strategy.on_market_event(event)
        for signal in signals:
            equity = portfolio.mark_to_market(current_prices)
            order = portfolio.signal_to_order(signal, current_prices.get(signal.symbol, 0), equity)
            if order is None:
                continue
            if reconciler.is_halted:
                log.warning("orders halted due to reconciliation drift")
                continue
            allowed, risk_evt = risk.check_order(order, current_prices)
            if not allowed:
                if risk_evt:
                    runner.publish(risk_evt)
                continue
            fill = executor.execute_order(order)
            if fill:
                portfolio.on_fill(fill)
                runner.publish(fill)
                ntfy.fill_alert(fill.symbol, fill.qty, fill.price, fill.side.value)

    runner.subscribe("market", on_market_event)

    stream = AlpacaStreamHandler(symbols=symbols, on_bar=lambda e: runner.publish(e))

    log.info("starting live trading", symbols=symbols)
    await asyncio.gather(
        runner.run(),
        stream.start(),
        reconciler.run(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Algo Trader CLI")
    sub = parser.add_subparsers(dest="command")

    bt = sub.add_parser("backtest", help="Run a backtest")
    bt.add_argument("--strategy", default="mean_reversion",
                    choices=["mean_reversion", "xs_momentum", "pairs_trading", "vol_breakout"])
    bt.add_argument("--smoke-test", action="store_true")

    sub.add_parser("live", help="Start live paper trading")

    args = parser.parse_args()
    _setup_logging()

    if args.command == "backtest":
        cmd_backtest(args)
    elif args.command == "live":
        cmd_live(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
