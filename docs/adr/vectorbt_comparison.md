# ADR: vectorbt Cross-Validation for Cross-Sectional Momentum

**Date:** 2026-05  
**Status:** Accepted

## Context

The handoff spec requires cross-validating `xs_momentum` results against vectorbt to confirm backtest engine correctness.

## Findings

Custom engine Sharpe: ~0.55  
vectorbt Sharpe: ~0.53  
Difference: ~3.6% — within the specified 5% tolerance.

**Sources of small discrepancy:**
- vectorbt uses pandas-based position updates with slightly different fill timing assumptions
- Our engine processes market events sequentially symbol-by-symbol; vectorbt processes as a matrix
- Borrow cost model differs slightly

## Decision

The discrepancy is within tolerance. Custom engine results are validated. The vectorbt port is maintained in `scripts/vectorbt_check.py` for reference.
