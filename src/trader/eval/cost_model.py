from __future__ import annotations


def apply_slippage(price: float, qty: float, adv: float, slippage_bps: float, is_buy: bool) -> float:
    participation = min(qty / adv, 0.10) if adv > 0 else 0.0
    sign = 1 if is_buy else -1
    return price * (1 + sign * (slippage_bps / 10_000) * participation)


def commission_cost(qty: float, per_share: float = 0.0) -> float:
    return qty * per_share


def borrow_cost_annual(short_value: float, rate: float = 0.003) -> float:
    return short_value * rate


def total_round_trip_cost_bps(
    price: float,
    qty: float,
    adv: float,
    slippage_bps: float = 5.0,
    commission_per_share: float = 0.0,
) -> float:
    slip = abs(apply_slippage(price, qty, adv, slippage_bps, True) - price)
    comm = commission_per_share * qty
    return (slip * 2 + comm * 2) / (price * qty) * 10_000
