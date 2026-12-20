#!/usr/bin/env python3
"""Generate a self-contained HTML backtest tearsheet (strictly 1 lot = 50 MWh, max 1 open position).

Uses Polars + NumPy only (no pandas) and real L1 Bid/Ask fills from TickData/.
Applies exact MCX RT statutory+brokerage fee formula at each trade's actual price:
  Brokerage: ₹40 RT | MCX: ₹2.10/lakh RT | SEBI: ₹10/cr RT | GST: 18% on (Brok+MCX+SEBI)
  CTT: 0.01% sell notional | Stamp: 0.002% buy notional
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest_momentum_and_combo as bm

ROOT = Path(__file__).resolve().parent.parent
OUT_HTML = ROOT / "reports" / "backtest_tearsheet.html"
LOT_MWH = 50.0


def exact_rt_fee_rs(buy_px: float, sell_px: float) -> float:
    buy_n = buy_px * LOT_MWH
    sell_n = sell_px * LOT_MWH
    tot_n = buy_n + sell_n
    brok = 40.0  # ₹20 buy + ₹20 sell (flat cap binds above ₹1,333/MWh)
    mcx = tot_n * 2.10e-5
    sebi = tot_n * 1e-6
    gst = 0.18 * (brok + mcx + sebi)
    ctt = sell_n * 1e-4
    stamp = buy_n * 2e-5
    return brok + mcx + sebi + gst + ctt + stamp


def simulate_single_lot(
    df: pl.DataFrame,
    sig_col: str,
    exit_b_col: str,
    exit_a_col: str,
    entry_b_col: str,
    entry_a_col: str,
    entry_hour: int,
    exit_hour: int,
    hold_days_offset: int,
    mode: str = "taker",
) -> dict:
    """Strictly max 1 lot open at any moment: skips any signal while previous trade is still open."""
    sub = df.sort("date")
    trades: list[dict] = []
    last_exit_key = (-1, -1, -1, -1)  # (y, m, d, hour)

    for row in sub.iter_rows(named=True):
        ed = row["date"]
        ekey = (ed.year, ed.month, ed.day, entry_hour)
        if ekey < last_exit_key:
            continue
        xd = row["exit_date"]
        if xd is None:
            continue
        eb, ea = row[entry_b_col], row[entry_a_col]
        xb, xa = row[exit_b_col], row[exit_a_col]
        sig = row[sig_col]
        if not all(np.isfinite([eb, ea, xb, xa, sig])) or sig == 0:
            continue

        side = 1 if sig > 0 else -1
        if mode == "taker":
            entry_px = ea if side > 0 else eb
            exit_px = xb if side > 0 else xa
        else:  # maker (mid proxy, 0 spread crossed)
            entry_px = 0.5 * (eb + ea)
            exit_px = 0.5 * (xb + xa)

        buy_px = entry_px if side > 0 else exit_px
        sell_px = exit_px if side > 0 else entry_px
        gross_mwh = side * (exit_px - entry_px)
        gross_rs = gross_mwh * LOT_MWH
        fee_rs = exact_rt_fee_rs(buy_px, sell_px)
        mid_mwh = side * (0.5 * (xb + xa) - 0.5 * (eb + ea))
        sprd_rs = (mid_mwh - gross_mwh) * LOT_MWH
        net_rs = gross_rs - fee_rs

        last_exit_key = (xd.year, xd.month, xd.day, exit_hour)
        trades.append(
            {
                "entry_date": ed.isoformat(),
                "exit_date": xd.isoformat(),
                "ym": xd.strftime("%Y-%m"),
                "ticker": row["ticker"],
                "side": "LONG" if side > 0 else "SHORT",
                "signal": round(float(sig), 1),
                "dam_1d": round(float(row["dam_chg_1d"]), 1) if row["dam_chg_1d"] is not None else None,
                "ret_prev": round(float(row["ret_prev_day"]), 1) if row["ret_prev_day"] is not None else None,
                "entry_px": round(entry_px, 2),
                "exit_px": round(exit_px, 2),
                "gross_rs": round(gross_rs, 2),
                "spread_rs": round(sprd_rs, 2),
                "fee_rs": round(fee_rs, 2),
                "net_rs": round(net_rs, 2),
            }
        )

    if not trades:
        return {"trades": [], "stats": {}, "monthly": []}

    net_arr = np.array([t["net_rs"] for t in trades], dtype=np.float64)
    cum = np.cumsum(net_arr)
    peak = np.maximum.accumulate(np.maximum(0.0, cum))
    dd = cum - peak  # <= 0

    for t, c, d in zip(trades, cum, dd):
        t["cum_rs"] = round(float(c), 2)
        t["dd_rs"] = round(float(d), 2)

    # Monthly aggregation
    monthly_map: dict[str, float] = {}
    for t in trades:
        monthly_map[t["ym"]] = monthly_map.get(t["ym"], 0.0) + t["net_rs"]
    monthly = [{"ym": k, "pnl_rs": round(v, 2)} for k, v in sorted(monthly_map.items())]

    # Stats
    wins = net_arr[net_arr > 0]
    losses = net_arr[net_arr <= 0]
    span_yrs = max(
        (
            np.datetime64(trades[-1]["exit_date"]) - np.datetime64(trades[0]["entry_date"])
        ).astype("timedelta64[D]").astype(float)
        / 365.25,
        0.25,
    )
    ann_pnl = float(cum[-1]) / span_yrs
    max_dd = float(dd.min())  # negative
    # Trade-level Sharpe annualized by trades/yr
    t_per_yr = len(net_arr) / span_yrs
    sharpe = float(net_arr.mean() / (net_arr.std(ddof=1) + 1e-9) * np.sqrt(t_per_yr)) if len(net_arr) > 2 else 0.0
    tstat = float(net_arr.mean() / (net_arr.std(ddof=1) / np.sqrt(len(net_arr)) + 1e-9)) if len(net_arr) > 2 else 0.0
    pf = float(wins.sum() / (abs(losses.sum()) + 1e-9)) if len(losses) else 999.0
    avg_cap = 0.20 * float(np.mean([t["entry_px"] * LOT_MWH for t in trades]))  # ~20% SPAN+ELM est
    return {
        "trades": trades,
        "monthly": monthly,
        "stats": {
            "n_trades": len(trades),
            "total_net_rs": round(float(cum[-1]), 0),
            "total_gross_rs": round(float(sum(t["gross_rs"] for t in trades)), 0),
            "total_fees_rs": round(float(sum(t["fee_rs"] for t in trades)), 0),
            "total_spread_rs": round(float(sum(t["spread_rs"] for t in trades)), 0),
            "avg_net_rs": round(float(net_arr.mean()), 0),
            "avg_net_mwh": round(float(net_arr.mean() / LOT_MWH), 2),
            "win_rate_pct": round(float(len(wins) / len(net_arr) * 100.0), 1),
            "avg_win_rs": round(float(wins.mean()), 0) if len(wins) else 0,
            "avg_loss_rs": round(float(losses.mean()), 0) if len(losses) else 0,
            "profit_factor": round(pf, 2),
            "max_dd_rs": round(max_dd, 0),
            "max_dd_mwh": round(max_dd / LOT_MWH, 1),
            "calmar": round(ann_pnl / (abs(max_dd) + 1e-9), 2),
            "sharpe": round(sharpe, 2),
            "t_stat": round(tstat, 2),
            "est_margin_rs": round(avg_cap, 0),
            "ann_roc_pct": round(ann_pnl / (avg_cap + 1e-9) * 100.0, 1),
            "span_yrs": round(span_yrs, 2),
        },
    }


def render_html(payload: dict) -> str:
    data_json = json.dumps(payload)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>MCX ELECDMBL — 1-Lot Backtest Tearsheet</title>
<style>
  :root {{
    --bg: #0d1117;
    --panel: #161b22;
    --border: #262c36;
    --text: #e6edf3;
    --muted: #8b949e;
    --green: #3fb950;
    --red: #f85149;
    --blue: #58a6ff;
    --amber: #d29922;
    --purple: #bc8cff;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px 28px 60px;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
    line-height: 1.45;
  }}
  h1 {{ font-size: 22px; margin: 0 0 4px; font-weight: 600; }}
  .sub {{ color: var(--muted); font-size: 13px; margin-bottom: 20px; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 18px; }}
  .tab {{
    background: var(--panel); border: 1px solid var(--border); color: var(--muted);
    padding: 8px 14px; border-radius: 8px; cursor: pointer; font-size: 13px; font-weight: 500;
    transition: all .15s;
  }}
  .tab:hover {{ border-color: var(--blue); color: var(--text); }}
  .tab.active {{ background: #1f2a38; border-color: var(--blue); color: var(--text); }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(155px, 1fr));
    gap: 10px; margin-bottom: 18px;
  }}
  .kpi {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 12px 14px;
  }}
  .kpi .lbl {{ font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; }}
  .kpi .val {{ font-size: 20px; font-weight: 600; margin-top: 4px; font-variant-numeric: tabular-nums; }}
  .kpi .hint {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}
  .pos {{ color: var(--green); }}
  .neg {{ color: var(--red); }}
  .card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 16px 18px; margin-bottom: 16px; position: relative;
  }}
  .card h2 {{ font-size: 14px; margin: 0 0 10px; font-weight: 600; display: flex; justify-content: space-between; align-items: center; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; color: var(--muted); }}
  .legend span {{ display: inline-flex; align-items: center; gap: 6px; }}
  .dot {{ width: 10px; height: 3px; border-radius: 2px; display: inline-block; }}
  svg {{ width: 100%; height: auto; display: block; }}
  .tooltip {{
    position: fixed; pointer-events: none; background: #0d1117ee; border: 1px solid var(--border);
    padding: 8px 10px; border-radius: 6px; font-size: 12px; color: var(--text);
    box-shadow: 0 8px 24px #0008; display: none; z-index: 20; font-variant-numeric: tabular-nums;
  }}
  .table-wrap {{ max-height: 400px; overflow: auto; border: 1px solid var(--border); border-radius: 8px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; }}
  thead th {{
    position: sticky; top: 0; background: #1c222b; color: var(--muted); font-weight: 600;
    text-align: right; padding: 8px 10px; border-bottom: 1px solid var(--border); white-space: nowrap;
  }}
  thead th:first-child, thead th:nth-child(2), thead th:nth-child(3), thead th:nth-child(4),
  tbody td:first-child, tbody td:nth-child(2), tbody td:nth-child(3), tbody td:nth-child(4) {{ text-align: left; }}
  tbody td {{ padding: 6px 10px; border-bottom: 1px solid #1e242c; text-align: right; white-space: nowrap; }}
  tbody tr:hover {{ background: #1c232d; }}
  .note {{
    font-size: 12px; color: var(--muted); background: #12171e; border-left: 3px solid var(--amber);
    padding: 10px 14px; border-radius: 4px; margin-top: 12px;
  }}
</style>
</head>
<body>
  <h1>MCX Electricity Futures (<code>ELECDMBL</code>) — 1-Lot Backtest Tearsheet</h1>
  <div class="sub">
    Strictly <strong>1 lot (50 MWh)</strong>, max <strong>1 open position at a time</strong> (no overlapping trades) ·
    Real L1 bid/ask quotes from 373 <code>TickData/</code> zips (2025-07-10 → 2026-12-18) ·
    Exact MCX fees (₹20/order brok, ₹2.10/lakh MCX, SEBI, 18% GST, 0.01% CTT sell, 0.002% stamp buy)
  </div>

  <div class="controls" id="tabs"></div>
  <div class="kpi-grid" id="kpis"></div>

  <div class="card">
    <h2>
      <span>Cumulative Net PnL (₹, 1 Lot = 50 MWh) — All Strategies Overlay</span>
      <span class="legend" id="cum-legend"></span>
    </h2>
    <svg id="chart-cum" viewBox="0 0 1000 320"></svg>
  </div>

  <div class="card">
    <h2>
      <span id="dd-title">Underwater / Drawdown Curve (₹)</span>
      <span class="legend" id="dd-legend"></span>
    </h2>
    <svg id="chart-dd" viewBox="0 0 1000 220"></svg>
  </div>

  <div class="card">
    <h2><span id="mo-title">Monthly Net PnL (₹)</span></h2>
    <svg id="chart-mo" viewBox="0 0 1000 210"></svg>
  </div>

  <div class="card">
    <h2><span id="tbl-title">Trade Ledger</span></h2>
    <div class="table-wrap"><table id="tbl"></table></div>
    <div class="note">
      <strong>Quant Caveats:</strong> Strictly zero look-ahead (signal uses only D-1 DAM published ~13:00–14:00 IST on <code>t</code>
      and prior-day futures close <code>close[t-1] - close[t-2]</code>). Maker curves assume mid-price fill (0 spread crossed);
      Taker curves cross the actual recorded L1 Bid/Ask at entry and exit. Modest sample (<code>n ≈ 40–100</code> trades) —
      paper-trade and track forward performance before committing size. Annualized ROC assumes ~20% effective margin (SPAN+ELM).
    </div>
  </div>

  <div class="tooltip" id="tip"></div>

<script>
const DATA = {data_json};
const STRATS = [
  {{ key: "combo_taker", label: "Combo Taker (DAM+Prev1d)", color: "#3fb950" }},
  {{ key: "combo_maker", label: "Combo Maker (DAM+Prev1d)", color: "#58a6ff" }},
  {{ key: "dam_taker",   label: "DAM |Δ1d|≥300 Taker",      color: "#d29922" }},
  {{ key: "mom3_taker",  label: "3d Momentum Taker",         color: "#bc8cff" }},
];
let activeKey = "combo_taker";
const tip = document.getElementById("tip");
const fmtRs = v => (v < 0 ? "-₹" : "₹") + Math.abs(Math.round(v)).toLocaleString("en-IN");
const fmtSignRs = v => (v > 0 ? "+₹" : (v < 0 ? "-₹" : "₹")) + Math.abs(Math.round(v)).toLocaleString("en-IN");

function renderTabs() {{
  const el = document.getElementById("tabs");
  el.innerHTML = STRATS.map(s =>
    `<button class="tab ${{s.key===activeKey?"active":""}}" data-k="${{s.key}}">
      <span class="dot" style="background:${{s.color}};margin-right:6px"></span>${{s.label}}
    </button>`
  ).join("");
  el.querySelectorAll(".tab").forEach(b => b.onclick = () => {{ activeKey = b.dataset.k; renderAll(); }});
}}

function renderKPIs() {{
  const st = DATA[activeKey].stats;
  const cls = v => v >= 0 ? "pos" : "neg";
  const items = [
    ["Total Net PnL", fmtSignRs(st.total_net_rs), `${{st.span_yrs}} yrs · 1 lot`, cls(st.total_net_rs)],
    ["Max Drawdown", fmtRs(st.max_dd_rs), `${{st.max_dd_mwh}} ₹/MWh`, "neg"],
    ["Sharpe (Trade Ann.)", st.sharpe.toFixed(2), `t-stat = ${{st.t_stat>=0?"+":""}}${{st.t_stat}}`, cls(st.sharpe)],
    ["Calmar Ratio", st.calmar.toFixed(2), `Ann PnL / |MaxDD|`, cls(st.calmar)],
    ["Trades", st.n_trades, `Win rate ${{st.win_rate_pct}}%`, ""],
    ["Avg Net / Trade", fmtSignRs(st.avg_net_rs), `${{st.avg_net_mwh>=0?"+":""}}${{st.avg_net_mwh}} ₹/MWh`, cls(st.avg_net_rs)],
    ["Profit Factor", st.profit_factor.toFixed(2), `W ${{fmtRs(st.avg_win_rs)}} / L ${{fmtRs(st.avg_loss_rs)}}`, st.profit_factor>=1?"pos":"neg"],
    ["Est. Ann. ROC", `${{st.ann_roc_pct}}%`, `~${{fmtRs(st.est_margin_rs)}} margin`, cls(st.ann_roc_pct)],
    ["Costs Paid (RT)", fmtRs(st.total_fees_rs + st.total_spread_rs), `Fees ${{fmtRs(st.total_fees_rs)}} · Sprd ${{fmtRs(st.total_spread_rs)}}`, ""],
  ];
  document.getElementById("kpis").innerHTML = items.map(([l,v,h,c]) =>
    `<div class="kpi"><div class="lbl">${{l}}</div><div class="val ${{c}}">${{v}}</div><div class="hint">${{h}}</div></div>`
  ).join("");
}}

function mk(tag, attrs, parent) {{
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k,v] of Object.entries(attrs||{{}})) el.setAttribute(k, v);
  if (parent) parent.appendChild(el);
  return el;
}}

function renderCumChart() {{
  const svg = document.getElementById("chart-cum");
  svg.innerHTML = "";
  const W=1000, H=320, pad={{l:72, r:20, t:16, b:32}};
  const iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;

  // Date axis spanning all trades
  let allDates = [];
  let minY = 0, maxY = 0;
  STRATS.forEach(s => {{
    DATA[s.key].trades.forEach(t => {{
      allDates.push(t.exit_date);
      minY = Math.min(minY, t.cum_rs);
      maxY = Math.max(maxY, t.cum_rs);
    }});
  }});
  allDates = [...new Set(allDates)].sort();
  const t0 = Date.parse(allDates[0]), t1 = Date.parse(allDates[allDates.length-1]);
  const padY = Math.max((maxY - minY) * 0.08, 5000);
  minY -= padY; maxY += padY;
  const xOf = d => pad.l + ((Date.parse(d) - t0) / Math.max(t1 - t0, 1)) * iw;
  const yOf = v => pad.t + (1 - (v - minY) / Math.max(maxY - minY, 1)) * ih;

  // Grid lines
  for (let i=0; i<=5; i++) {{
    const val = minY + (maxY - minY) * i / 5;
    const y = yOf(val);
    mk("line", {{x1:pad.l, x2:W-pad.r, y1:y, y2:y, stroke:"#21262d", "stroke-width":1}}, svg);
    const tx = mk("text", {{x:pad.l-8, y:y+4, fill:"#8b949e", "font-size":11, "text-anchor":"end"}}, svg);
    tx.textContent = fmtRs(val);
  }}
  // Zero line
  if (minY < 0 && maxY > 0) {{
    mk("line", {{x1:pad.l, x2:W-pad.r, y1:yOf(0), y2:yOf(0), stroke:"#484f58", "stroke-dasharray":"4 4"}}, svg);
  }}
  // X ticks
  const step = Math.max(1, Math.floor(allDates.length / 7));
  for (let i=0; i<allDates.length; i+=step) {{
    const tx = mk("text", {{x:xOf(allDates[i]), y:H-10, fill:"#8b949e", "font-size":11, "text-anchor":"middle"}}, svg);
    tx.textContent = allDates[i].slice(0,7);
  }}

  // Draw curves (active last & thicker)
  const ordered = [...STRATS].sort((a,b) => (a.key===activeKey?1:0)-(b.key===activeKey?1:0));
  ordered.forEach(s => {{
    const tr = DATA[s.key].trades;
    if (!tr.length) return;
    let d = `M${{xOf(tr[0].entry_date)}},${{yOf(0)}}`;
    tr.forEach(t => {{ d += ` L${{xOf(t.exit_date)}},${{yOf(t.cum_rs)}}`; }});
    const isAct = s.key === activeKey;
    mk("path", {{
      d, fill:"none", stroke:s.color,
      "stroke-width": isAct ? 2.8 : 1.5,
      opacity: isAct ? 1 : 0.45,
    }}, svg);
    if (isAct) {{
      tr.forEach(t => {{
        const c = mk("circle", {{cx:xOf(t.exit_date), cy:yOf(t.cum_rs), r:3, fill:t.net_rs>=0?"#3fb950":"#f85149", opacity:0.85}}, svg);
        c.addEventListener("mousemove", e => {{
          tip.style.display = "block";
          tip.style.left = (e.clientX + 12) + "px";
          tip.style.top = (e.clientY - 10) + "px";
          tip.innerHTML = `<strong>${{t.entry_date}} → ${{t.exit_date}}</strong><br>${{t.side}} ${{t.ticker}}<br>Trade: <b class="${{t.net_rs>=0?"pos":"neg"}}">${{fmtSignRs(t.net_rs)}}</b><br>Cum: <b>${{fmtSignRs(t.cum_rs)}}</b> · DD: <b class="neg">${{fmtRs(t.dd_rs)}}</b>`;
        }});
        c.addEventListener("mouseleave", () => tip.style.display = "none");
      }});
    }}
  }});

  document.getElementById("cum-legend").innerHTML = STRATS.map(s =>
    `<span><i class="dot" style="background:${{s.color}};opacity:${{s.key===activeKey?1:0.5}}"></i>${{s.label}} (${{fmtSignRs(DATA[s.key].stats.total_net_rs)}})</span>`
  ).join("");
}}

function renderDDChart() {{
  const svg = document.getElementById("chart-dd");
  svg.innerHTML = "";
  const s = STRATS.find(x => x.key === activeKey);
  const tr = DATA[activeKey].trades;
  document.getElementById("dd-title").textContent = `Underwater / Drawdown Curve (₹) — ${{s.label}}`;
  document.getElementById("dd-legend").innerHTML = `<span class="neg">Max Drawdown: <b>${{fmtRs(DATA[activeKey].stats.max_dd_rs)}}</b></span>`;
  if (!tr.length) return;
  const W=1000, H=220, pad={{l:72, r:20, t:14, b:30}};
  const iw=W-pad.l-pad.r, ih=H-pad.t-pad.b;
  const t0 = Date.parse(tr[0].entry_date), t1 = Date.parse(tr[tr.length-1].exit_date);
  const minY = Math.min(-1000, Math.min(...tr.map(t => t.dd_rs)) * 1.12);
  const xOf = d => pad.l + ((Date.parse(d) - t0) / Math.max(t1 - t0, 1)) * iw;
  const yOf = v => pad.t + (1 - (v - minY) / (0 - minY)) * ih;

  for (let i=0; i<=4; i++) {{
    const val = minY * (1 - i/4);
    const y = yOf(val);
    mk("line", {{x1:pad.l, x2:W-pad.r, y1:y, y2:y, stroke:"#21262d"}}, svg);
    const tx = mk("text", {{x:pad.l-8, y:y+4, fill:"#8b949e", "font-size":11, "text-anchor":"end"}}, svg);
    tx.textContent = fmtRs(val);
  }}
  let line = `M${{xOf(tr[0].entry_date)}},${{yOf(0)}}`;
  tr.forEach(t => {{ line += ` L${{xOf(t.exit_date)}},${{yOf(t.dd_rs)}}`; }});
  const area = line + ` L${{xOf(tr[tr.length-1].exit_date)}},${{yOf(0)}} Z`;
  mk("path", {{d:area, fill:"#f8514928"}}, svg);
  mk("path", {{d:line, fill:"none", stroke:"#f85149", "stroke-width":2}}, svg);
  // Mark max DD point
  let worst = tr[0];
  tr.forEach(t => {{ if (t.dd_rs < worst.dd_rs) worst = t; }});
  mk("circle", {{cx:xOf(worst.exit_date), cy:yOf(worst.dd_rs), r:4.5, fill:"#f85149", stroke:"#0d1117", "stroke-width":1.5}}, svg);
  const wt = mk("text", {{x:Math.min(xOf(worst.exit_date)+8, W-140), y:Math.min(yOf(worst.dd_rs)+4, H-34), fill:"#f85149", "font-size":11, "font-weight":600}}, svg);
  wt.textContent = `Max DD ${{fmtRs(worst.dd_rs)}} (${{worst.exit_date}})`;
  const step = Math.max(1, Math.floor(tr.length / 7));
  for (let i=0; i<tr.length; i+=step) {{
    const tx = mk("text", {{x:xOf(tr[i].exit_date), y:H-8, fill:"#8b949e", "font-size":11, "text-anchor":"middle"}}, svg);
    tx.textContent = tr[i].exit_date.slice(0,7);
  }}
}}

function renderMonthly() {{
  const svg = document.getElementById("chart-mo");
  svg.innerHTML = "";
  const s = STRATS.find(x => x.key === activeKey);
  const mo = DATA[activeKey].monthly;
  document.getElementById("mo-title").textContent = `Monthly Net PnL (₹) — ${{s.label}}`;
  if (!mo.length) return;
  const W=1000, H=210, pad={{l:72, r:20, t:14, b:34}};
  const iw=W-pad.l-pad.r, ih=H-pad.t-pad.b;
  const maxAbs = Math.max(5000, ...mo.map(m => Math.abs(m.pnl_rs))) * 1.15;
  const yOf = v => pad.t + (1 - (v + maxAbs) / (2 * maxAbs)) * ih;
  const y0 = yOf(0);
  mk("line", {{x1:pad.l, x2:W-pad.r, y1:y0, y2:y0, stroke:"#484f58"}}, svg);
  [-maxAbs, -maxAbs/2, maxAbs/2, maxAbs].forEach(v => {{
    const y = yOf(v);
    mk("line", {{x1:pad.l, x2:W-pad.r, y1:y, y2:y, stroke:"#21262d"}}, svg);
    const tx = mk("text", {{x:pad.l-8, y:y+4, fill:"#8b949e", "font-size":10, "text-anchor":"end"}}, svg);
    tx.textContent = fmtRs(v);
  }});
  const bw = Math.max(8, (iw / mo.length) * 0.68);
  mo.forEach((m, i) => {{
    const cx = pad.l + (i + 0.5) * (iw / mo.length);
    const y = yOf(m.pnl_rs);
    const h = Math.max(1, Math.abs(y - y0));
    const r = mk("rect", {{
      x: cx - bw/2, y: m.pnl_rs >= 0 ? y : y0, width: bw, height: h,
      rx: 3, fill: m.pnl_rs >= 0 ? "#3fb950" : "#f85149", opacity: 0.9
    }}, svg);
    r.addEventListener("mousemove", e => {{
      tip.style.display = "block";
      tip.style.left = (e.clientX + 12) + "px";
      tip.style.top = (e.clientY - 10) + "px";
      tip.innerHTML = `<strong>${{m.ym}}</strong>: <b class="${{m.pnl_rs>=0?"pos":"neg"}}">${{fmtSignRs(m.pnl_rs)}}</b>`;
    }});
    r.addEventListener("mouseleave", () => tip.style.display = "none");
    const tx = mk("text", {{x:cx, y:H-10, fill:"#8b949e", "font-size":10, "text-anchor":"middle"}}, svg);
    tx.textContent = m.ym.slice(2);
  }});
}}

function renderTable() {{
  const s = STRATS.find(x => x.key === activeKey);
  const tr = DATA[activeKey].trades;
  document.getElementById("tbl-title").textContent = `Trade Ledger (${{tr.length}} trades) — ${{s.label}}`;
  const hdr = `<thead><tr>
    <th>Entry</th><th>Exit</th><th>Contract</th><th>Side</th>
    <th>Signal</th><th>Entry Px</th><th>Exit Px</th>
    <th>Gross ₹</th><th>Spread ₹</th><th>Fee ₹</th><th>Net ₹</th><th>Cum ₹</th><th>DD ₹</th>
  </tr></thead>`;
  const body = `<tbody>` + tr.map(t => `<tr>
    <td>${{t.entry_date}}</td><td>${{t.exit_date}}</td><td>${{t.ticker.replace("FUT.MCX","")}}</td>
    <td class="${{t.side==="LONG"?"pos":"neg"}}">${{t.side}}</td>
    <td>${{t.signal}}</td><td>${{t.entry_px.toFixed(1)}}</td><td>${{t.exit_px.toFixed(1)}}</td>
    <td>${{fmtSignRs(t.gross_rs)}}</td><td>${{fmtRs(t.spread_rs)}}</td><td>${{fmtRs(t.fee_rs)}}</td>
    <td class="${{t.net_rs>=0?"pos":"neg"}}"><b>${{fmtSignRs(t.net_rs)}}</b></td>
    <td class="${{t.cum_rs>=0?"pos":"neg"}}">${{fmtSignRs(t.cum_rs)}}</td>
    <td class="neg">${{fmtRs(t.dd_rs)}}</td>
  </tr>`).join("") + `</tbody>`;
  document.getElementById("tbl").innerHTML = hdr + body;
}}

function renderAll() {{ renderTabs(); renderKPIs(); renderCumChart(); renderDDChart(); renderMonthly(); renderTable(); }}
renderAll();
</script>
</body>
</html>"""


def main() -> int:
    panel = bm.load_intraday_panel().with_columns(
        (0.5 * (pl.col("open_b") + pl.col("open_a"))).alias("open_mid"),
        (0.5 * (pl.col("close_b") + pl.col("close_a"))).alias("close_mid"),
    )
    dam = (
        pl.read_parquet(bm.IEX_DAILY)
        .sort("date")
        .with_columns((pl.col("mcp_rs_mwh") - pl.col("mcp_rs_mwh").shift(1)).alias("dam_chg_1d"))
        .select((pl.col("date") - pl.duration(days=1)).alias("date"), "dam_chg_1d")
    )
    p = (
        panel.join(dam, on="date", how="left")
        .filter(pl.col("rank") == 1)
        .sort(["ticker", "date"])
        .with_columns(
            (pl.col("close_mid").shift(1) - pl.col("close_mid").shift(2)).over("ticker").alias("ret_prev_day"),
            (pl.col("close_mid").shift(1) - pl.col("close_mid").shift(4)).over("ticker").alias("ret_3d_causal"),
            pl.col("date").shift(-1).over("ticker").alias("nxt_date"),
            pl.col("date").shift(-3).over("ticker").alias("f3_date"),
            pl.col("open_b").shift(-1).over("ticker").alias("nxt_open_b"),
            pl.col("open_a").shift(-1).over("ticker").alias("nxt_open_a"),
            pl.col("close_b").shift(-1).over("ticker").alias("nxt_close_b"),
            pl.col("close_a").shift(-1).over("ticker").alias("nxt_close_a"),
            pl.col("close_b").shift(-3).over("ticker").alias("f3_close_b"),
            pl.col("close_a").shift(-3).over("ticker").alias("f3_close_a"),
        )
    )

    # 1. Combo: |Δ1d| >= 300 AND agree with prior-day futures return (14:00(t) -> Close(t+1))
    combo_df = (
        p.filter(
            pl.col("in_deliv")
            & pl.col("dam_chg_1d").is_finite()
            & pl.col("ret_prev_day").is_finite()
            & (pl.col("dam_chg_1d").abs() >= 300)
            & (pl.col("dam_chg_1d") * pl.col("ret_prev_day") > 0)
        )
        .with_columns(pl.col("nxt_date").alias("exit_date"))
    )

    # 2. DAM |Δ1d| >= 300 alone (14:00(t) -> Close(t+1))
    dam_df = (
        p.filter(pl.col("in_deliv") & pl.col("dam_chg_1d").is_finite() & (pl.col("dam_chg_1d").abs() >= 300))
        .with_columns(pl.col("nxt_date").alias("exit_date"))
    )

    # 3. Standalone 3d momentum (Open(t+1) -> Close(t+3), strictly 1 lot at a time!)
    mom3_df = (
        p.filter(pl.col("ret_3d_causal").is_finite() & pl.col("f3_date").is_not_null())
        .with_columns(pl.col("f3_date").alias("exit_date"))
    )

    results = {
        "combo_taker": simulate_single_lot(combo_df, "dam_chg_1d", "nxt_close_b", "nxt_close_a", "b14", "a14", 14, 23, 1, "taker"),
        "combo_maker": simulate_single_lot(combo_df, "dam_chg_1d", "nxt_close_b", "nxt_close_a", "b14", "a14", 14, 23, 1, "maker"),
        "dam_taker": simulate_single_lot(dam_df, "dam_chg_1d", "nxt_close_b", "nxt_close_a", "b14", "a14", 14, 23, 1, "taker"),
        "mom3_taker": simulate_single_lot(mom3_df, "ret_3d_causal", "f3_close_b", "f3_close_a", "nxt_open_b", "nxt_open_a", 9, 23, 3, "taker"),
    }

    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(render_html(results), encoding="utf-8")
    print(f"Wrote {OUT_HTML} ({OUT_HTML.stat().st_size / 1024:.1f} KB)")
    for k, v in results.items():
        s = v["stats"]
        print(
            f"  {k:12s}: n={s['n_trades']:2d} | net=₹{s['total_net_rs']:+9,.0f} | "
            f"maxDD=₹{s['max_dd_rs']:8,.0f} | Sh={s['sharpe']:+4.2f} | Calmar={s['calmar']:+4.2f} | "
            f"WR={s['win_rate_pct']:4.1f}% | PF={s['profit_factor']:4.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
