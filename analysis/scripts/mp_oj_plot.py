"""Cumulative P&L: MorningPulse, OJ (XGB), and both summed (single lot / overlapping lots) -> analysis/reports/mp_oj_pnl.html.

1 lot each, real bid/ask, exact fees, walk-forward (MP monthly OOF; OJ monthly XGB, |pred| >= 15, entry at the 23:10-23:20
quote, exit 09:30). Window starts 2025-11-01, the first OJ out-of-sample month.
  Single lot  : OJ only on nights MP is flat (never more than 1 lot open)
  Overlapping : OJ as an extra lot whenever it fires (up to 2 lots open)

  uv run --with plotly python -m analysis.scripts.mp_oj_plot
"""

from __future__ import annotations

import datetime as dt

import plotly.graph_objects as go
import polars as pl

from analysis.scripts.oj_stack import oj_panel, oj_trades, walk_forward
from prod.quant.backtest import run_backtest
from prod.quant.execution_strategy import MorningPulseConfig, MorningPulseStrategy
from prod.tech.config import IEX_DIR, MCX_CACHE_DIR, TICK_DIR
from prod.tech.data_feeds import compute_monthly_ddr_map, load_iex_bundle, load_mcx_rank1_panel

START, OJ_THR = dt.date(2025, 11, 1), 15.0
OUT = "analysis/reports/mp_oj_pnl.html"


def main() -> None:
    iex = load_iex_bundle(IEX_DIR)
    mcx = load_mcx_rank1_panel(TICK_DIR, entry_window=(540, 570))
    oof = pl.read_parquet(MCX_CACHE_DIR / "oof_predictions_monthly.parquet").select("date", "mu", "sd", "p_win")
    r = run_backtest(mcx, oof, MorningPulseStrategy(MorningPulseConfig()), ddr_map=compute_monthly_ddr_map(iex["dam_daily"]))
    mp = (pl.DataFrame(r["trades"])
          .select(pl.col("entry_date").cast(pl.Date), pl.col("exit_date").cast(pl.Date).alias("d"), pl.col("pnl_rs").alias("pnl"))
          .filter(pl.col("entry_date") >= START))

    mcx_oj = load_mcx_rank1_panel(TICK_DIR, entry_window=(540, 570), close_window=(23 * 60 + 10, 23 * 60 + 20))
    P, cols = oj_panel(iex, mcx_oj)
    oj = oj_trades(walk_forward(P, cols, START), OJ_THR, False).select("p", pl.col("date").alias("d"), "pnl")
    held = set()  # nights MP carries a position over (from its entry day up to the day before its exit)
    for e, x in zip(mp["entry_date"].to_list(), mp["d"].to_list()):
        held.update(e + dt.timedelta(days=k) for k in range((x - e).days))
    oj_flat = oj.filter(~pl.col("p").is_in(list(held)))

    series = [
        ("MorningPulse (1 lot)", mp.select("d", "pnl"), "#2563eb", "solid", 2),
        (f"OJ XGB (1 lot, |forecast| ≥ ₹{OJ_THR:.0f})", oj.select("d", "pnl"), "#d97706", "solid", 2),
        ("MP + OJ, single lot (OJ only when MP is flat)", pl.concat([mp.select("d", "pnl"), oj_flat.select("d", "pnl")]), "#059669", "solid", 2.6),
        ("MP + OJ, overlapping lots (up to 2)", pl.concat([mp.select("d", "pnl"), oj.select("d", "pnl")]), "#7c3aed", "dash", 2.6),
    ]
    fig, rows = go.Figure(), []
    for name, df, col, dash, w in series:
        g = df.group_by("d").agg(pl.col("pnl").sum()).sort("d")
        g = pl.concat([pl.DataFrame({"d": [START], "pnl": [0.0]}), g]).with_columns(pl.col("pnl").cum_sum().alias("cum"))
        eq = g["cum"]
        rows.append((name, df.height, float(eq[-1]), float((eq - eq.cum_max()).min())))
        fig.add_trace(go.Scatter(x=g["d"].to_list(), y=eq.to_list(), mode="lines", name=f"{name}: ₹{eq[-1] / 1e5:.2f} L",
                                 line=dict(color=col, dash=dash, width=w, shape="hv"),
                                 hovertemplate="₹%{y:,.0f}<extra>" + name + "</extra>"))
    fig.update_layout(
        title=dict(text=f"Cumulative net P&L after fees, {START:%b %Y} to {mcx['date'].max():%d %b %Y} (walk-forward, real bid/ask)", x=0.01),
        yaxis=dict(title="₹ after fees", tickformat=",.0f", gridcolor="#eee", zeroline=True, zerolinecolor="#bbb"),
        xaxis=dict(gridcolor="#f3f3f3"), plot_bgcolor="white", hovermode="x unified", height=560,
        legend=dict(orientation="h", y=-0.15), margin=dict(l=70, r=30, t=60, b=40))
    table = "".join(f"<tr><td>{n}</td><td>{k}</td><td>₹{v:,.0f}</td><td>₹{d:,.0f}</td></tr>" for n, k, v, d in rows)
    with open(OUT, "w") as fh:
        fh.write(f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>MorningPulse + OJ P&L</title>
<style>body{{font-family:-apple-system,Segoe UI,sans-serif;margin:24px;color:#222}}table{{border-collapse:collapse;margin-top:12px}}
td,th{{padding:6px 14px;border-bottom:1px solid #eee;text-align:right}}td:first-child,th:first-child{{text-align:left}}
p{{color:#555;font-size:14px;max-width:900px}}</style></head><body>
{fig.to_html(include_plotlyjs="cdn", full_html=False)}
<table><tr><th>Strategy</th><th>Trades</th><th>Net</th><th>Max drawdown</th></tr>{table}</table>
<p>1 lot = 50 MWh. MorningPulse: monthly walk-forward model, |μ|·P ≥ 190, 09:30 entry, exit at the next trading day's close.
OJ: XGBoost retrained each month on earlier nights only; trade when |forecast| ≥ ₹{OJ_THR:.0f}; enter at the 23:20 quote, exit at 09:30.
Single lot skips OJ on nights MorningPulse already holds; overlapping lots trades both (up to 2 lots).</p></body></html>""")
    for n, k, v, d in rows:
        print(f"{n:50s} trades {k:3d}  net ₹{v:>9,.0f}  maxDD ₹{d:>9,.0f}")
    print(OUT)


if __name__ == "__main__":
    main()
