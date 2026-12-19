import sys
from pathlib import Path

ROOT_DIR = str(Path(__file__).resolve().parent)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from config import INITIAL_CAPITAL, STRATEGIES
from db import init_db, load_df
from engine import get_top_20_usdt_pairs, run_scan

st.set_page_config(page_title="Crypto Swing Lab", layout="wide")
init_db()


def compute_metrics(trades: pd.DataFrame, strategy: str):
    t = trades[trades["strategy"] == strategy].copy() if not trades.empty else pd.DataFrame()
    total_pnl = float(t["pnl"].sum()) if not t.empty else 0.0
    equity = INITIAL_CAPITAL + total_pnl
    n = len(t)

    if n == 0:
        return {
            "Strategy": strategy,
            "Equity ($)": round(equity, 2),
            "Gross PnL ($)": 0.0,
            "Platform Fees ($)": 0.0,
            "TDS 1% ($)": 0.0,
            "Net PnL (Fees + TDS) ($)": 0.0,
            "Trades": 0,
            "Win Rate (%)": 0.0,
            "Profit Factor": 0.0,
            "Sharpe": 0.0,
            "CAGR (%)": 0.0,
            "Max DD (%)": 0.0,
            "Avg R": 0.0,
            "Avg MFE (%)": 0.0,
            "Avg MAE (%)": 0.0,
        }

    wins = t[t["pnl"] > 0]["pnl"]
    losses = t[t["pnl"] <= 0]["pnl"]
    win_rate = len(wins) / n * 100.0
    pf = float(wins.sum() / abs(losses.sum())) if losses.sum() != 0 else float("inf")

    eq_series = INITIAL_CAPITAL + t["pnl"].cumsum()
    peak = eq_series.cummax()
    dd = (eq_series - peak) / peak * 100.0
    max_dd = float(dd.min())

    rets = t["pnl"] / INITIAL_CAPITAL
    sharpe = float(rets.mean() / rets.std() * np.sqrt(365 / max(1, n))) if rets.std() > 0 else 0.0

    days = max(1, (pd.to_datetime(t["exit_time"].max()) - pd.to_datetime(t["entry_time"].min())).days)
    cagr = float(((equity / INITIAL_CAPITAL) ** (365 / days) - 1) * 100.0) if equity > 0 else -100.0

    total_fees = float(t["platform_fee"].sum()) if "platform_fee" in t.columns else 0.0
    total_tds = float(t["tds_1pct"].sum()) if "tds_1pct" in t.columns else 0.0
    net_after_frictions = (
        float(t["net_pnl_after_frictions"].sum())
        if "net_pnl_after_frictions" in t.columns
        else total_pnl - total_fees - total_tds
    )

    return {
        "Strategy": strategy,
        "Equity ($)": round(equity, 2),
        "Gross PnL ($)": round(total_pnl, 2),
        "Platform Fees ($)": round(total_fees, 2),
        "TDS 1% ($)": round(total_tds, 2),
        "Net PnL (Fees + TDS) ($)": round(net_after_frictions, 2),
        "Trades": n,
        "Win Rate (%)": round(win_rate, 1),
        "Profit Factor": round(pf, 2) if np.isfinite(pf) else "inf",
        "Sharpe": round(sharpe, 2),
        "CAGR (%)": round(cagr, 1),
        "Max DD (%)": round(max_dd, 2),
        "Avg R": round(float(t["r_multiple"].mean()), 2),
        "Avg MFE (%)": round(float(t["mfe_pct"].mean()), 2),
        "Avg MAE (%)": round(float(t["mae_pct"].mean()), 2),
    }


@st.fragment(run_every=5)
def render_overview():
    positions = load_df("positions")
    trades = load_df("trades")
    eq_df = load_df("equity_curve")

    rows = [compute_metrics(trades, s) for s in STRATEGIES]
    summary_df = pd.DataFrame(rows)

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Total Allocated", f"${INITIAL_CAPITAL * len(STRATEGIES):,.0f}")
    c2.metric("Combined Equity", f"${summary_df['Equity ($)'].sum():,.2f}")
    c3.metric("Total Fees", f"${summary_df['Platform Fees ($)'].sum():,.2f}")
    c4.metric("Total 1% TDS", f"${summary_df['TDS 1% ($)'].sum():,.2f}")
    c5.metric("Net PnL (Fees+TDS)", f"${summary_df['Net PnL (Fees + TDS) ($)'].sum():,.2f}")
    c6.metric("Open Positions", len(positions))

    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    if not eq_df.empty:
        eq_df["ts"] = pd.to_datetime(eq_df["ts"])
        fig = px.line(eq_df, x="ts", y="equity", color="strategy", title="Strategy Equity Curves ($)")
        st.plotly_chart(fig, use_container_width=True)


@st.fragment(run_every=2)
def render_live_positions():
    pos = load_df("positions")
    if pos.empty:
        st.info("No open positions right now. Run live_ws.py or click 'Scan Top 20 & Update Positions'.")
        return

    dir_s = np.where(pos["side"] == "LONG", 1, -1)
    pos["Unrealized PnL ($)"] = ((pos["current_price"] - pos["entry_price"]) * pos["qty"] * dir_s).round(2)
    pos["Trail Active"] = pos["trail_active"].map({1: "YES", 0: "NO"})

    st.dataframe(
        pos[[
            "strategy",
            "symbol",
            "side",
            "entry_price",
            "current_price",
            "initial_sl",
            "current_sl",
            "tp",
            "high_seen",
            "low_seen",
            "Trail Active",
            "Unrealized PnL ($)",
        ]],
        use_container_width=True,
        hide_index=True,
    )


st.title("Crypto Swing Trading Lab — Binance Top 20")

with st.sidebar:
    st.header("Scanner Controls")
    if st.button("Scan Top 20 & Update Positions", use_container_width=True):
        with st.spinner("Scanning Binance live prices..."):
            pairs = run_scan()
        st.success(f"Scanned {len(pairs)} pairs!")
    st.caption("Allocation: $1,000 / strategy | Max 1 trade/strategy | R:R 1:2 | Trail @ 50% TP")
    st.caption("Deductions tracked: Platform Fees + 1% TDS on exit")
    st.caption("Keep live_ws.py running in a second terminal for tick-level updates.")

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Overview & Metrics",
    "⚡ Live Positions",
    "📒 Trade Journal & MFE/MAE",
    "🔎 Top 20 Scanner",
])

with tab1:
    render_overview()

with tab2:
    render_live_positions()

with tab3:
    trades = load_df("trades")
    if trades.empty:
        st.info("No closed trades logged yet.")
    else:
        sel = st.selectbox("Filter Strategy", ["ALL"] + STRATEGIES)
        t_view = trades if sel == "ALL" else trades[trades["strategy"] == sel]
        st.dataframe(t_view.sort_values("exit_time", ascending=False), use_container_width=True, hide_index=True)

        col_a, col_b = st.columns(2)
        with col_a:
            st.plotly_chart(
                px.scatter(
                    t_view,
                    x="mae_r",
                    y="mfe_r",
                    color="strategy",
                    symbol="exit_reason",
                    title="MFE vs MAE (in R-Multiples)",
                ),
                use_container_width=True,
            )
        with col_b:
            st.plotly_chart(
                px.histogram(
                    t_view,
                    x="r_multiple",
                    color="strategy",
                    nbins=20,
                    title="R-Multiple Distribution",
                ),
                use_container_width=True,
            )

with tab4:
    try:
        top20, last_p = get_top_20_usdt_pairs()
        st.dataframe(
            pd.DataFrame([
                {"Rank": i + 1, "Pair": p, "Last Price (USDT)": last_p.get(p)}
                for i, p in enumerate(top20)
            ]),
            use_container_width=True,
            hide_index=True,
        )
    except Exception as e:
        st.error(f"Could not fetch Binance top 20: {e}")