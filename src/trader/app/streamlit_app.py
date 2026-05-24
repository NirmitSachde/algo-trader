from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Algo Trader Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── helpers ──────────────────────────────────────────────────────────────────

@st.cache_resource
def _get_journal() -> object:
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent / "src"))
    try:
        from trader.config import settings
        from trader.engine.journal import Journal
        return Journal(db_path=settings.db_path)
    except Exception:
        return None


def _load_fills(journal: object) -> pd.DataFrame:
    try:
        from trader.engine.journal import Journal
        assert isinstance(journal, Journal)
        fills = journal.get_fills(limit=5000)
        if not fills:
            return pd.DataFrame()
        return pd.DataFrame(fills)
    except Exception:
        return pd.DataFrame()


def _load_results(strategy: str) -> dict[str, object] | None:
    p = Path("data/results") / f"{strategy}_backtest.json"
    if not p.exists():
        return None
    with open(p) as f:
        return json.load(f)


def _equity_fig(equity: list[float], title: str) -> go.Figure:
    x = list(range(len(equity)))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=equity, mode="lines", name="Equity",
                              line=dict(color="#00d4aa", width=2)))
    fig.update_layout(
        title=title, xaxis_title="Period", yaxis_title="Equity ($)",
        template="plotly_dark", height=350, margin=dict(l=20, r=20, t=40, b=20)
    )
    return fig


def _drawdown_fig(equity: list[float]) -> go.Figure:
    import numpy as np
    arr = np.array(equity, dtype=float)
    roll_max = np.maximum.accumulate(arr)
    dd = (arr - roll_max) / roll_max * 100
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(range(len(dd))), y=dd.tolist(), fill="tozeroy",
                              mode="lines", name="Drawdown",
                              line=dict(color="#ff4444", width=1)))
    fig.update_layout(
        title="Drawdown (%)", xaxis_title="Period", yaxis_title="Drawdown %",
        template="plotly_dark", height=250, margin=dict(l=20, r=20, t=40, b=20)
    )
    return fig


def _monthly_heatmap(equity: list[float]) -> go.Figure:
    import numpy as np
    if len(equity) < 22:
        return go.Figure()
    rets = np.diff(equity) / np.array(equity[:-1])
    # group into months (~21 trading days)
    monthly = [float(np.prod(1 + rets[i:i+21]) - 1) for i in range(0, len(rets) - 20, 21)]
    n_years = max(1, len(monthly) // 12)
    data = []
    for yr in range(n_years):
        row = monthly[yr * 12: yr * 12 + 12]
        while len(row) < 12:
            row.append(float("nan"))
        data.append(row)
    months = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    years = [str(2010 + i) for i in range(n_years)]
    fig = go.Figure(data=go.Heatmap(
        z=[[v * 100 for v in row] for row in data],
        x=months, y=years,
        colorscale="RdYlGn",
        zmid=0,
        colorbar=dict(title="Return %"),
    ))
    fig.update_layout(title="Monthly Returns Heatmap", template="plotly_dark",
                      height=300, margin=dict(l=20, r=20, t=40, b=20))
    return fig


# ── sidebar ───────────────────────────────────────────────────────────────────

st.sidebar.title("Algo Trader")
st.sidebar.markdown("**Paper trading only**")

page = st.sidebar.selectbox(
    "Page",
    ["Live P&L", "Strategy Performance", "Trade Ledger", "System Health"],
)

st.sidebar.markdown("---")
st.sidebar.caption(f"Last refresh: {datetime.utcnow().strftime('%H:%M:%S UTC')}")

journal = _get_journal()

# ── Live P&L ──────────────────────────────────────────────────────────────────

if page == "Live P&L":
    st.title("Live P&L")

    if journal is None:
        st.warning("Journal not connected. Set ALPACA_API_KEY / DB_PATH in .env")
        st.stop()

    fills_df = _load_fills(journal)

    if fills_df.empty:
        st.info("No fills yet. Start the live runner or run a backtest.")
    else:
        # summary metrics
        total_trades = len(fills_df)
        total_fees = fills_df.get("fees", pd.Series(dtype=float)).sum() if "fees" in fills_df.columns else 0.0

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Trades", f"{total_trades:,}")
        col2.metric("Total Fees", f"${total_fees:.2f}")

        if "price" in fills_df.columns and "qty" in fills_df.columns:
            notional = (fills_df["price"] * fills_df["qty"]).sum()
            col3.metric("Total Notional", f"${notional:,.0f}")

        # recent fills table
        st.subheader("Recent Fills")
        display_cols = [c for c in ["db_ts", "symbol", "side", "qty", "price", "fees", "strategy_id"]
                        if c in fills_df.columns]
        st.dataframe(fills_df[display_cols].head(50), use_container_width=True)

    # equity curve from backtest results
    results = _load_results("mean_reversion")
    if results and "equity_curve" in results:
        equity = results["equity_curve"]
        st.plotly_chart(_equity_fig(equity, "Mean Reversion Equity Curve"), use_container_width=True)


# ── Strategy Performance ──────────────────────────────────────────────────────

elif page == "Strategy Performance":
    st.title("Strategy Performance")

    strategy_name = st.selectbox(
        "Strategy",
        ["mean_reversion", "xs_momentum", "pairs_trading", "vol_breakout"],
    )

    results = _load_results(strategy_name)
    if results is None:
        st.warning(f"No backtest results found for **{strategy_name}**. Run: `make backtest`")
        st.stop()

    equity = results.get("equity_curve", [])

    # metrics row
    metric_keys = ["sharpe", "sortino", "calmar", "max_drawdown", "hit_rate",
                   "profit_factor", "deflated_sharpe"]
    cols = st.columns(len(metric_keys))
    for col, key in zip(cols, metric_keys):
        val = results.get(key, 0.0)
        if isinstance(val, float):
            col.metric(key.replace("_", " ").title(), f"{val:.3f}")

    # bootstrap CI
    ci_low = results.get("sharpe_ci_low", 0.0)
    ci_high = results.get("sharpe_ci_high", 0.0)
    st.caption(f"Sharpe 95% Bootstrap CI: [{ci_low:.3f}, {ci_high:.3f}]")

    if equity:
        st.plotly_chart(_equity_fig(equity, f"{strategy_name} Equity Curve"), use_container_width=True)
        st.plotly_chart(_drawdown_fig(equity), use_container_width=True)
        hm = _monthly_heatmap(equity)
        if hm.data:
            st.plotly_chart(hm, use_container_width=True)

    # trade return distribution
    if len(equity) > 2:
        import numpy as np
        rets = (np.diff(equity) / np.array(equity[:-1]) * 100).tolist()
        fig = go.Figure(data=go.Histogram(x=rets, nbinsx=50, marker_color="#00d4aa"))
        fig.update_layout(title="Return Distribution (%)", template="plotly_dark",
                          height=300, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig, use_container_width=True)


# ── Trade Ledger ──────────────────────────────────────────────────────────────

elif page == "Trade Ledger":
    st.title("Trade Ledger")

    if journal is None:
        st.warning("Journal not connected.")
        st.stop()

    fills_df = _load_fills(journal)
    if fills_df.empty:
        st.info("No trades recorded yet.")
        st.stop()

    # search
    search = st.text_input("Search symbol")
    if search:
        mask = fills_df.get("symbol", pd.Series(dtype=str)).str.contains(search.upper(), na=False)
        fills_df = fills_df[mask]

    display_cols = [c for c in ["seq", "db_ts", "symbol", "side", "qty", "price",
                                 "fees", "strategy_id", "fill_id"] if c in fills_df.columns]
    st.dataframe(fills_df[display_cols], use_container_width=True, height=600)
    st.caption(f"Showing {len(fills_df):,} trades")


# ── System Health ─────────────────────────────────────────────────────────────

elif page == "System Health":
    st.title("System Health")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Journal Status")
        if journal is None:
            st.error("Journal: NOT CONNECTED")
        else:
            from trader.engine.journal import Journal
            if isinstance(journal, Journal):
                checkpoint = journal.last_checkpoint()
                fills = journal.get_fills(limit=1)
                last_fill_ts = fills[0].get("db_ts", "N/A") if fills else "No fills"
                st.success("Journal: CONNECTED")
                st.metric("Last Checkpoint Seq", checkpoint)
                st.metric("Last Fill", str(last_fill_ts)[:19])

    with col2:
        st.subheader("Configuration")
        try:
            from trader.config import settings
            st.json({
                "alpaca_base_url": settings.alpaca_base_url,
                "ntfy_topic": settings.ntfy_topic,
                "db_path": settings.db_path,
                "data_dir": settings.data_dir,
                "log_level": settings.log_level,
            })
        except Exception as exc:
            st.error(f"Config error: {exc}")

    st.subheader("Data Files")
    data_dir = Path("data/historical")
    if data_dir.exists():
        parquet_files = list(data_dir.glob("*.parquet"))
        st.metric("Parquet Files", len(parquet_files))
        if parquet_files:
            names = [p.stem for p in sorted(parquet_files)[:20]]
            st.write("Symbols: " + ", ".join(names))
    else:
        st.warning("No historical data found. Run `make backfill`.")

    st.subheader("Backtest Results")
    results_dir = Path("data/results")
    if results_dir.exists():
        result_files = list(results_dir.glob("*.json"))
        for rf in result_files:
            with open(rf) as f:
                data = json.load(f)
            with st.expander(rf.stem):
                metric_keys = ["sharpe", "sortino", "max_drawdown", "deflated_sharpe", "n_trades"]
                for k in metric_keys:
                    if k in data:
                        st.metric(k, f"{data[k]:.4f}")
    else:
        st.info("No backtest results. Run `make backtest`.")

    # auto-refresh
    st.markdown("---")
    if st.button("Refresh"):
        st.cache_resource.clear()
        st.rerun()
    st.caption("Auto-refresh every 30s via fragment polling. Click Refresh for immediate update.")
