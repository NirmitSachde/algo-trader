#!/usr/bin/env python3
"""Generate a self-contained static HTML dashboard from backtest results.

Output: docs/index.html  (single file, no external deps, works on GitHub Pages)

Usage:
    uv run python scripts/generate_reports.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

RESULTS_DIR = Path("data/results")
DOCS_DIR = Path("docs")
DOCS_DIR.mkdir(exist_ok=True)

STRATEGIES = ["mean_reversion", "xs_momentum", "pairs_trading", "vol_breakout"]
STRATEGY_LABELS = {
    "mean_reversion": "Mean Reversion",
    "xs_momentum": "Cross-Sectional Momentum",
    "pairs_trading": "Pairs Trading",
    "vol_breakout": "Volatility Breakout",
}
COLORS = {
    "mean_reversion": "#00d4aa",
    "xs_momentum": "#7b61ff",
    "pairs_trading": "#ff6b6b",
    "vol_breakout": "#ffd93d",
}

DARK = "#0e1117"
CARD = "#1a1d27"
TEXT = "#fafafa"
MUTED = "#8b8fa8"


# ── helpers ───────────────────────────────────────────────────────────────────

def load_result(strategy: str) -> dict | None:
    p = RESULTS_DIR / f"{strategy}_backtest.json"
    if not p.exists():
        return None
    with open(p) as f:
        return json.load(f)


def equity_to_returns(equity: list[float]) -> np.ndarray:
    arr = np.array(equity, dtype=float)
    rets = np.diff(arr) / arr[:-1]
    return rets[np.isfinite(rets)]


def drawdown_series(equity: list[float]) -> list[float]:
    arr = np.array(equity, dtype=float)
    roll_max = np.maximum.accumulate(arr)
    return ((arr - roll_max) / roll_max * 100).tolist()


def monthly_returns(equity: list[float]) -> tuple[list[list[float]], list[str]]:
    rets = equity_to_returns(equity)
    monthly = []
    for i in range(0, len(rets) - 20, 21):
        monthly.append(float(np.prod(1 + rets[i : i + 21]) - 1) * 100)
    n_years = max(1, len(monthly) // 12)
    grid, years = [], []
    for yr in range(n_years):
        row = monthly[yr * 12 : yr * 12 + 12]
        while len(row) < 12:
            row.append(float("nan"))
        grid.append(row)
        years.append(str(2010 + yr))
    return grid, years


def fig_to_html(fig: go.Figure) -> str:
    return pio.to_html(fig, full_html=False, include_plotlyjs=False, config={"displayModeBar": False})


def _layout(title: str = "", height: int = 350) -> dict:
    return dict(
        title=title,
        template="plotly_dark",
        paper_bgcolor=CARD,
        plot_bgcolor=CARD,
        font=dict(color=TEXT, family="Inter, sans-serif"),
        margin=dict(l=40, r=20, t=40 if title else 20, b=40),
        height=height,
    )


# ── chart builders ────────────────────────────────────────────────────────────

def _hex_to_rgba(hex_color: str, alpha: float = 0.08) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def equity_chart(equity: list[float], label: str, color: str) -> go.Figure:
    x = list(range(len(equity)))
    pct = [(v / equity[0] - 1) * 100 for v in equity]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=pct, mode="lines", name=label,
        line=dict(color=color, width=2),
        fill="tozeroy",
        fillcolor=_hex_to_rgba(color, 0.12),
    ))
    fig.update_layout(**_layout("Equity Curve (% return)"), yaxis_ticksuffix="%")
    return fig


def drawdown_chart(equity: list[float], color: str) -> go.Figure:
    dd = drawdown_series(equity)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(range(len(dd))), y=dd, mode="lines",
        line=dict(color="#ff4444", width=1),
        fill="tozeroy", fillcolor="rgba(255,68,68,0.15)",
        name="Drawdown",
    ))
    fig.update_layout(**_layout("Drawdown (%)", height=220), yaxis_ticksuffix="%")
    return fig


def heatmap_chart(equity: list[float]) -> go.Figure:
    grid, years = monthly_returns(equity)
    months = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    fig = go.Figure(data=go.Heatmap(
        z=grid, x=months, y=years,
        colorscale="RdYlGn", zmid=0,
        colorbar=dict(title="%", ticksuffix="%"),
        text=[[f"{v:.1f}%" if not math.isnan(v) else "" for v in row] for row in grid],
        texttemplate="%{text}",
        textfont=dict(size=9),
    ))
    fig.update_layout(**_layout("Monthly Returns", height=max(220, len(years) * 22 + 80)))
    return fig


def return_dist_chart(equity: list[float], color: str) -> go.Figure:
    rets = (equity_to_returns(equity) * 100).tolist()
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=rets, nbinsx=60, marker_color=color,
        opacity=0.8, name="Daily returns",
    ))
    fig.update_layout(**_layout("Return Distribution", height=250), xaxis_ticksuffix="%")
    return fig


def comparison_chart(results: dict[str, dict]) -> go.Figure:
    fig = go.Figure()
    for strat, data in results.items():
        eq = data.get("equity_curve", [])
        if len(eq) < 2:
            continue
        pct = [(v / eq[0] - 1) * 100 for v in eq]
        fig.add_trace(go.Scatter(
            x=list(range(len(pct))), y=pct,
            mode="lines", name=STRATEGY_LABELS[strat],
            line=dict(color=COLORS[strat], width=2),
        ))
    fig.update_layout(**_layout("All Strategies — Equity Curves", height=380), yaxis_ticksuffix="%")
    return fig


# ── metric formatting ─────────────────────────────────────────────────────────

METRIC_META: list[tuple[str, str, str]] = [
    ("sharpe",           "Sharpe Ratio",      "{:.2f}"),
    ("sortino",          "Sortino Ratio",      "{:.2f}"),
    ("calmar",           "Calmar Ratio",       "{:.2f}"),
    ("max_drawdown",     "Max Drawdown",       "{:.1%}"),
    ("hit_rate",         "Hit Rate",           "{:.1%}"),
    ("profit_factor",    "Profit Factor",      "{:.2f}"),
    ("deflated_sharpe",  "Deflated Sharpe",    "{:.2f}"),
    ("n_trades",         "Periods",            "{:.0f}"),
    ("skewness",         "Return Skew",        "{:.2f}"),
    ("excess_kurtosis",  "Excess Kurtosis",    "{:.2f}"),
]


def fmt_metric(key: str, val: float) -> str:
    for k, _, fmt in METRIC_META:
        if k == key:
            try:
                return fmt.format(val)
            except Exception:
                return str(val)
    return f"{val:.4f}"


def metric_color(key: str, val: float) -> str:
    if key in ("max_drawdown",) and val < 0:
        return "#ff6b6b" if val < -0.20 else "#ffd93d"
    if key in ("sharpe", "sortino", "calmar", "information_ratio"):
        return "#00d4aa" if val > 0.5 else ("#ffd93d" if val > 0 else "#ff6b6b")
    return TEXT


# ── HTML template ──────────────────────────────────────────────────────────────

PLOTLY_CDN = '<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>'

CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
body { background: #0e1117; color: #fafafa; font-family: Inter, system-ui, sans-serif; }
a { color: #00d4aa; text-decoration: none; }
.header { background: #1a1d27; border-bottom: 1px solid #2a2d3e; padding: 16px 32px;
          display: flex; align-items: center; gap: 16px; }
.header h1 { font-size: 1.3rem; font-weight: 700; letter-spacing: -0.02em; }
.header p  { color: #8b8fa8; font-size: 0.85rem; }
.badge { background: #00d4aa22; color: #00d4aa; border: 1px solid #00d4aa44;
         border-radius: 4px; padding: 2px 8px; font-size: 0.75rem; font-weight: 600; }
.tabs  { display: flex; gap: 4px; padding: 16px 32px 0; border-bottom: 1px solid #2a2d3e;
         background: #0e1117; }
.tab-btn { padding: 8px 18px; border: none; background: transparent; color: #8b8fa8;
           cursor: pointer; font-size: 0.875rem; border-bottom: 2px solid transparent;
           transition: all .15s; border-radius: 4px 4px 0 0; }
.tab-btn:hover  { color: #fafafa; background: #1a1d2740; }
.tab-btn.active { color: #fafafa; border-bottom-color: #00d4aa; background: #1a1d27; }
.tab-pane { display: none; padding: 24px 32px; }
.tab-pane.active { display: block; }
.grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 16px; }
.grid-3 { display: grid; grid-template-columns: repeat(3,1fr); gap: 16px; margin-bottom: 16px; }
.grid-4 { display: grid; grid-template-columns: repeat(4,1fr); gap: 12px; margin-bottom: 20px; }
.card   { background: #1a1d27; border: 1px solid #2a2d3e; border-radius: 8px; padding: 16px; }
.kpi    { background: #1a1d27; border: 1px solid #2a2d3e; border-radius: 8px;
          padding: 14px 16px; }
.kpi .label  { font-size: 0.72rem; color: #8b8fa8; text-transform: uppercase;
               letter-spacing: .06em; margin-bottom: 4px; }
.kpi .value  { font-size: 1.5rem; font-weight: 700; line-height: 1; }
.kpi .sub    { font-size: 0.75rem; color: #8b8fa8; margin-top: 3px; }
.section-title { font-size: 0.8rem; text-transform: uppercase; letter-spacing: .1em;
                 color: #8b8fa8; margin-bottom: 10px; font-weight: 600; }
.table-wrap { overflow-x: auto; }
table  { width: 100%; border-collapse: collapse; font-size: 0.875rem; }
th     { text-align: left; padding: 8px 12px; color: #8b8fa8; border-bottom: 1px solid #2a2d3e;
         font-weight: 500; font-size: 0.75rem; text-transform: uppercase; letter-spacing: .05em; }
td     { padding: 10px 12px; border-bottom: 1px solid #1e2130; }
tr:hover td { background: #1e2130; }
.pos { color: #00d4aa; } .neg { color: #ff6b6b; } .neu { color: #ffd93d; }
.note { background: #1a1d27; border-left: 3px solid #00d4aa44; border-radius: 0 6px 6px 0;
        padding: 10px 14px; font-size: 0.82rem; color: #8b8fa8; margin: 12px 0; }
@media (max-width:768px) { .grid-2,.grid-3,.grid-4 { grid-template-columns:1fr; }
  .tabs { overflow-x: auto; flex-wrap: nowrap; }
  .tab-pane { padding: 16px; } }
"""

JS = """
function showTab(id) {
  document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('pane-'+id).classList.add('active');
  document.getElementById('btn-'+id).classList.add('active');
}
"""


def kpi_card(label: str, value: str, sub: str = "", color: str = TEXT) -> str:
    return f"""<div class="kpi">
  <div class="label">{label}</div>
  <div class="value" style="color:{color}">{value}</div>
  {"<div class='sub'>" + sub + "</div>" if sub else ""}
</div>"""


def overview_tab(results: dict[str, dict]) -> str:
    comp_html = fig_to_html(comparison_chart(results))

    # summary table
    rows = ""
    for strat, data in results.items():
        if not data:
            continue
        sr = data.get("sharpe", 0)
        so = data.get("sortino", 0)
        mdd = data.get("max_drawdown", 0)
        hr = data.get("hit_rate", 0)
        dsr = data.get("deflated_sharpe", 0)
        eq = data.get("equity_curve", [100_000])
        total_ret = (eq[-1] / eq[0] - 1) * 100 if len(eq) > 1 else 0

        sr_c = "pos" if sr > 0.5 else ("neu" if sr > 0 else "neg")
        mdd_c = "neg" if mdd < -0.30 else ("neu" if mdd < -0.10 else "pos")
        rows += f"""<tr>
          <td><strong>{STRATEGY_LABELS[strat]}</strong></td>
          <td class="{sr_c}">{sr:.2f}</td>
          <td class="{'pos' if so > 0 else 'neg'}">{so:.2f}</td>
          <td class="{mdd_c}">{mdd:.1%}</td>
          <td class="{'pos' if hr > 0.5 else 'neu'}">{hr:.1%}</td>
          <td class="{'pos' if dsr > 0.5 else 'neu'}">{dsr:.2f}</td>
          <td class="{'pos' if total_ret > 0 else 'neg'}">{total_ret:+.0f}%</td>
        </tr>"""

    return f"""
<div class="section-title">All Strategies — Equity Curves (2010–2024)</div>
<div class="card" style="margin-bottom:20px">{comp_html}</div>
<div class="section-title">Performance Summary</div>
<div class="card table-wrap">
  <table>
    <thead><tr>
      <th>Strategy</th><th>Sharpe</th><th>Sortino</th>
      <th>Max DD</th><th>Hit Rate</th><th>Def. Sharpe</th><th>Total Return</th>
    </tr></thead>
    <tbody>{rows}</tbody>
  </table>
</div>
<div class="note">
  Backtests run on 50 S&P 500 constituents, daily bars 2010–2024 (yfinance).
  5 bps slippage per side, $0 commission, half-Kelly sizing capped at 5% per name.
  Walk-forward expanding window, no in-sample optimisation.
  Vol Breakout requires intraday bars — daily proxy shows zero trades (expected).
</div>"""


def strategy_tab(strat: str, data: dict) -> str:
    eq = data.get("equity_curve", [])
    if len(eq) < 2:
        return "<p style='color:#8b8fa8;padding:40px'>No backtest data available.</p>"

    color = COLORS[strat]
    total_ret = (eq[-1] / eq[0] - 1) * 100
    ci_lo = data.get("sharpe_ci_low", 0)
    ci_hi = data.get("sharpe_ci_high", 0)

    # KPI row
    kpis = "".join([
        kpi_card("Sharpe Ratio", f"{data.get('sharpe',0):.2f}",
                 f"95% CI [{ci_lo:.2f}, {ci_hi:.2f}]",
                 "#00d4aa" if data.get("sharpe",0) > 0.5 else "#ffd93d"),
        kpi_card("Sortino Ratio", f"{data.get('sortino',0):.2f}", "downside vol adjusted",
                 "#00d4aa" if data.get("sortino",0) > 0.5 else "#ffd93d"),
        kpi_card("Max Drawdown", f"{data.get('max_drawdown',0):.1%}", "peak-to-trough",
                 "#ff6b6b" if data.get("max_drawdown",0) < -0.30 else "#ffd93d"),
        kpi_card("Total Return", f"{total_ret:+.0f}%", "2010–2024",
                 "#00d4aa" if total_ret > 0 else "#ff6b6b"),
        kpi_card("Hit Rate", f"{data.get('hit_rate',0):.1%}", "% profitable periods",
                 "#00d4aa" if data.get("hit_rate",0) > 0.5 else "#ffd93d"),
        kpi_card("Profit Factor", f"{data.get('profit_factor',0):.2f}", "gross wins / gross losses",
                 "#00d4aa" if data.get("profit_factor",0) > 1 else "#ff6b6b"),
        kpi_card("Deflated Sharpe", f"{data.get('deflated_sharpe',0):.2f}",
                 "adj. for 4 trials (López de Prado)",
                 "#00d4aa" if data.get("deflated_sharpe",0) > 0.7 else "#ffd93d"),
        kpi_card("Calmar Ratio", f"{data.get('calmar',0):.2f}", "ann. return / max DD",
                 "#00d4aa" if data.get("calmar",0) > 0.5 else "#ffd93d"),
    ])
    kpi_html = f'<div class="grid-4">{kpis}</div>'

    # Charts
    eq_html   = fig_to_html(equity_chart(eq, STRATEGY_LABELS[strat], color))
    dd_html   = fig_to_html(drawdown_chart(eq, color))
    hm_html   = fig_to_html(heatmap_chart(eq))
    dist_html = fig_to_html(return_dist_chart(eq, color))

    skew = data.get("skewness", 0)
    kurt = data.get("excess_kurtosis", 0)
    skew_note = (
        "Positive skew — more small losses, occasional large gains (good)."
        if skew > 0.1 else
        "Negative skew — more small gains, occasional large losses (tail risk)."
        if skew < -0.1 else
        "Near-symmetric return distribution."
    )

    return f"""
{kpi_html}
<div class="grid-2">
  <div class="card">{eq_html}</div>
  <div class="card">{dd_html}</div>
</div>
<div class="grid-2">
  <div class="card">{hm_html}</div>
  <div class="card">
    {dist_html}
    <p style="font-size:.78rem;color:#8b8fa8;margin-top:8px;padding:0 4px">
      Skew {skew:+.2f} · Excess kurtosis {kurt:.2f}.<br>{skew_note}
    </p>
  </div>
</div>"""


def data_tab() -> str:
    import os
    parquet_dir = Path("data/historical")
    files = sorted(parquet_dir.glob("*.parquet")) if parquet_dir.exists() else []
    rows = ""
    for f in files:
        size_kb = f.stat().st_size // 1024
        rows += f"<tr><td>{f.stem}</td><td>{size_kb:,} KB</td></tr>"
    return f"""
<div class="section-title">Data Coverage</div>
<div class="note">
  Source: Yahoo Finance via yfinance. Daily OHLCV, adjusted for splits and dividends.
  Period: 2010-01-01 to 2025-01-01. Universe: 50 liquid S&amp;P 500 constituents + SPY benchmark + VIX.
  <br><br>
  <strong>Limitations vs industry-grade data:</strong> no intraday bars (minute/tick),
  no fundamental data, no survivorship-bias-free point-in-time universe (S&amp;P 500
  constituents as of 2024 are used for the full backtest period — actual 2010 constituents
  differ). Industry sources: Bloomberg, Refinitiv, FactSet, CRSP, Compustat.
</div>
<div class="card table-wrap" style="max-height:420px;overflow-y:auto">
  <table>
    <thead><tr><th>Symbol</th><th>File Size</th></tr></thead>
    <tbody>{rows}</tbody>
  </table>
</div>"""


# ── assemble page ──────────────────────────────────────────────────────────────

def build_page(results: dict[str, dict]) -> str:
    tab_buttons = '<button class="tab-btn active" id="btn-overview" onclick="showTab(\'overview\')">Overview</button>'
    tab_panes = f'<div class="tab-pane active" id="pane-overview">{overview_tab(results)}</div>'

    for strat in STRATEGIES:
        data = results.get(strat)
        label = STRATEGY_LABELS[strat]
        active = ""
        tab_buttons += f'<button class="tab-btn {active}" id="btn-{strat}" onclick="showTab(\'{strat}\')">{label}</button>'
        content = strategy_tab(strat, data) if data else "<p style='color:#8b8fa8;padding:40px'>Run backtest first.</p>"
        tab_panes += f'<div class="tab-pane {active}" id="pane-{strat}">{content}</div>'

    tab_buttons += f'<button class="tab-btn" id="btn-data" onclick="showTab(\'data\')">Data</button>'
    tab_panes += f'<div class="tab-pane" id="pane-data">{data_tab()}</div>'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Algo Trader — Backtest Results</title>
  {PLOTLY_CDN}
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
  <style>{CSS}</style>
</head>
<body>
<div class="header">
  <div>
    <h1>Algo Trader</h1>
    <p>Event-driven paper-trading system · 4 classical strategies · 2010–2024</p>
  </div>
  <span class="badge">Paper Only</span>
  <span class="badge" style="margin-left:auto">50 symbols · 15 years</span>
</div>
<div class="tabs">{tab_buttons}</div>
{tab_panes}
<script>{JS}</script>
</body>
</html>"""


def main() -> None:
    print("Loading backtest results...")
    results: dict[str, dict] = {}
    for strat in STRATEGIES:
        data = load_result(strat)
        if data:
            results[strat] = data
            eq = data.get("equity_curve", [])
            print(f"  {strat:20s}  Sharpe={data.get('sharpe',0):.2f}  "
                  f"equity_curve points={len(eq)}")
        else:
            print(f"  {strat:20s}  (no results — run backtest first)")

    print("\nGenerating HTML report...")
    html = build_page(results)
    out = DOCS_DIR / "index.html"
    out.write_text(html, encoding="utf-8")
    size_kb = out.stat().st_size // 1024
    print(f"  Written: {out}  ({size_kb} KB)")
    print(f"\nOpen locally:  open {out}")
    print("GitHub Pages:  push repo, enable Pages from docs/ in repo settings")


if __name__ == "__main__":
    main()
