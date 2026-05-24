from __future__ import annotations

import math
from typing import Optional


def kelly_fraction(
    win_rate: float,
    avg_win: float,
    avg_loss: float,
    max_fraction: float = 0.10,
    kelly_multiplier: float = 0.5,
) -> float:
    """Half-Kelly position sizing. Returns fraction of equity to allocate."""
    if avg_loss <= 0 or win_rate <= 0 or win_rate >= 1:
        return 0.0
    odds = avg_win / avg_loss
    kelly = win_rate - (1 - win_rate) / odds
    fraction = kelly * kelly_multiplier
    return max(0.0, min(fraction, max_fraction))


def fixed_fractional(equity: float, fraction: float, price: float) -> int:
    """Return integer number of shares for fixed-fractional sizing."""
    if price <= 0:
        return 0
    dollar_amount = equity * fraction
    return max(0, int(dollar_amount / price))


def size_order(
    equity: float,
    price: float,
    signal_strength: float,
    win_rate: Optional[float] = None,
    avg_win: Optional[float] = None,
    avg_loss: Optional[float] = None,
    max_position_pct: float = 0.05,
    kelly_multiplier: float = 0.5,
) -> int:
    if price <= 0 or equity <= 0:
        return 0

    if win_rate is not None and avg_win is not None and avg_loss is not None:
        fraction = kelly_fraction(win_rate, avg_win, avg_loss, max_position_pct, kelly_multiplier)
    else:
        fraction = max_position_pct

    fraction *= signal_strength
    dollar_amount = equity * fraction
    return max(1, int(dollar_amount / price))
