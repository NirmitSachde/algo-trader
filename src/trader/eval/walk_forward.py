from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np
import structlog

from trader.eval.metrics import full_report

log = structlog.get_logger()


@dataclass
class WalkForwardFold:
    fold_id: int
    train_start: int
    train_end: int
    test_start: int
    test_end: int
    train_equity: list[float] = field(default_factory=list)
    test_equity: list[float] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)


class BacktestFn(Protocol):
    def __call__(self, data: list[object], params: dict[str, object]) -> list[float]:
        ...


def expanding_walk_forward(
    equity_curve_fn: Callable[[int, int], list[float]],
    total_days: int,
    min_train_days: int = 252,
    test_days: int = 63,
    n_trials: int = 4,
) -> dict[str, object]:
    """Expanding-window walk-forward. Non-overlapping train/test.
    Returns stitched OOS equity + per-fold metrics.
    """
    folds: list[WalkForwardFold] = []
    oos_returns: list[float] = []

    train_end = min_train_days
    fold_id = 0

    while train_end + test_days <= total_days:
        test_start = train_end
        test_end = test_start + test_days

        fold = WalkForwardFold(
            fold_id=fold_id,
            train_start=0,
            train_end=train_end,
            test_start=test_start,
            test_end=test_end,
        )

        # evaluate on test window
        fold.test_equity = equity_curve_fn(test_start, test_end)
        if len(fold.test_equity) > 1:
            fold.metrics = full_report(fold.test_equity, n_trials=n_trials)
            rets_arr = np.diff(fold.test_equity) / np.array(fold.test_equity[:-1])
            oos_returns.extend(rets_arr.tolist())

        folds.append(fold)
        train_end += test_days
        fold_id += 1

        log.info(
            "fold complete",
            fold=fold_id,
            test_start=test_start,
            test_end=test_end,
            sharpe=fold.metrics.get("sharpe", 0),
        )

    # stitch OOS equity
    oos_equity = [100_000.0]
    for r in oos_returns:
        oos_equity.append(oos_equity[-1] * (1 + r))

    oos_metrics = full_report(oos_equity, n_trials=n_trials) if len(oos_equity) > 2 else {}

    return {
        "folds": folds,
        "oos_equity": oos_equity,
        "oos_metrics": oos_metrics,
        "n_folds": len(folds),
    }
