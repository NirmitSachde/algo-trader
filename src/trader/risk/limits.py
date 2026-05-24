from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RiskLimits:
    max_single_name_pct: float = 0.05       # 5% of equity
    max_sector_pct: float = 0.25            # 25% of equity
    max_gross_exposure_pct: float = 2.0     # 200%
    max_net_exposure_pct: float = 1.0       # 100%
    drawdown_circuit_breaker_pct: float = 0.10  # 10% rolling drawdown
    drawdown_lookback_days: int = 10
    drawdown_halving_days: int = 30
