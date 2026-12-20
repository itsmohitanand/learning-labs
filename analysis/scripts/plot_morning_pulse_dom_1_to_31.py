#!/usr/bin/env python3
"""Plot MorningPulse profits by exact Day of Month (1 -> 31).

Uses `prod.quant.backtest.run_backtest` (with exact expiry-day DDR settlement)
on `data/mcx/stage2b_mixture_oof.parquet`, showing both:
  1. By Entry Day of Month (1..31): total net ₹, trade count n, avg ₹, WR%
  2. By Daily-MTM Day of Month (1..31): mark-to-market ₹ realized on calendar day d

Saves: analysis/reports/morning_pulse_dom_1_to_31.html (offline pure-SVG, zero CDN deps).
"""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from prod.quant.backtest import run_backtest
from prod.quant.strategy import MorningPulseConfig, MorningPulseStrategy
from prod.tech.config import CONTRACT, IEX_DIR, MCX_CACHE_DIR, TICK_DIR
from prod.tech.costs import exact_leg_fees_rs
from prod.tech.data_feeds import compute_monthly_ddr_map, load_mcx_rank1_panel

OOF_PATH = MCX_CACHE_DIR / "stage2b_mixture_oof.parquet"
OUT_HTML = ROOT / "analysis" / "reports" / "morning_pulse_dom_1_to_31.html"


def build_dom_stats(res: dict, mcx_panel: pl.DataFrame) -> dict:
    trades = res["trades"]
    # 1. Entry Day of Month (1..31)
    entry_by_day = {d: [] for d in range(1, 32)}
    for tr in trades:
        entry_by_day[tr["entry_date"].day].append(float(tr["pnl_rs"]))

    entry_rows = []
    for d in range(1, 32):
        arr = np.array(entry_by_day[d], dtype=np.float64)
        entry_rows.append({
            "day": d,
            "n": int(len(arr)),
            "total": round(float(arr.sum()), 0) if len(arr) else 0.0,
            "avg": round(float(arr.mean()), 0) if len(arr) else 0.0,
            "wr": round(float((arr > 0).mean() * 100.0), 1) if len(arr) else 0.0,
            "best": round(float(arr.max()), 0) if len(arr) else 0.0,
            "worst": round(float(arr.min()), 0) if len(arr) else 0.0,
        })

    # 2. Daily-MTM Day of Month (1..31) + Drawdown profile on each calendar day
    close_mid_map = {
        (r["ticker"], r["date"]): float(r["close_mid"])
        for r in mcx_panel.iter_rows(named=True)
        if r["close_mid"] is not None and np.isfinite(r["close_mid"])
    }
    trading_dates = sorted(mcx_panel["date"].unique().to_list())
    lot_mwh = CONTRACT.lot_mwh
    mtm_by_day = {d: [] for d in range(1, 32)}
    daily_map: dict[dt.date, float] = {}
    for tr in trades:
        ed, xd, tkr, side = tr["entry_date"], tr["exit_date"], tr["ticker"], tr["side"]
        e_px, x_px = tr["entry_px"], tr["exit_px"]
        e_fee, x_fee = exact_leg_fees_rs(e_px, x_px, side, lots=1)
        mk = close_mid_map.get((tkr, ed), e_px)
        if not np.isfinite(mk):
            mk = e_px
        p_ed = side * (mk - e_px) * lot_mwh - e_fee
        p_xd = side * (x_px - mk) * lot_mwh - x_fee
        mtm_by_day[ed.day].append(p_ed)
        mtm_by_day[xd.day].append(p_xd)
        daily_map[ed] = daily_map.get(ed, 0.0) + p_ed
        daily_map[xd] = daily_map.get(xd, 0.0) + p_xd

    daily_vals = np.array([daily_map.get(d, 0.0) for d in trading_dates], dtype=np.float64)
    cum_vals = np.cumsum(daily_vals)
    dd_vals = cum_vals - np.maximum.accumulate(np.maximum(0.0, cum_vals))
    dd_by_day = {d: [] for d in range(1, 32)}
    for td, ddv in zip(trading_dates, dd_vals):
        dd_by_day[td.day].append(float(ddv))

    mtm_rows = []
    for d in range(1, 32):
        arr = np.array(mtm_by_day[d], dtype=np.float64)
        dd_arr = np.array(dd_by_day[d], dtype=np.float64)
        mtm_rows.append({
            "day": d,
            "n": int(len(arr)),
            "total": round(float(arr.sum()), 0) if len(arr) else 0.0,
            "avg": round(float(arr.mean()), 0) if len(arr) else 0.0,
            "wr": round(float((arr > 0).mean() * 100.0), 1) if len(arr) else 0.0,
            "worst_day": round(float(arr.min()), 0) if len(arr) else 0.0,
            "avg_dd": round(float(dd_arr.mean()), 0) if len(dd_arr) else 0.0,
            "worst_dd": round(float(dd_arr.min()), 0) if len(dd_arr) else 0.0,
        })

    return {
        "stats": {k: v for k, v in res.items() if k != "trades"},
        "entry_dom": entry_rows,
        "mtm_dom": mtm_rows,
    }


def render_html(payload: dict) -> str:
    data_json = json.dumps(payload, separators=(",", ":"))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MorningPulse — Profit by Day of Month (1 to 31)</title>
<style>
  :root {{ --bg:#0b0f14; --panel:#121821; --panel2:#171f2b; --border:#253041; --text:#e6edf3; --muted:#8b9ab0; --green:#2ee59d; --red:#ff5d6c; --blue:#58a6ff; --amber:#f5b942; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); line-height:1.45; }}
  .wrap {{ max-width:1360px; margin:0 auto; padding:24px 20px 56px; }}
  h1 {{ margin:0; font-size:22px; }}
  .sub {{ color:var(--muted); font-size:12.5px; margin:4px 0 16px; }}
  .pills {{ display:flex; flex-wrap:wrap; gap:8px; margin-bottom:14px; }}
  .pill {{ background:var(--panel); border:1px solid var(--border); color:var(--muted); padding:6px 12px; border-radius:8px; font-size:12px; cursor:pointer; }}
  .pill.active {{ color:var(--text); border-color:var(--green); background:rgba(46,229,157,.12); }}
  .card {{ background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:16px 18px; margin-bottom:16px; }}
  .card h2 {{ margin:0 0 4px; font-size:15px; }}
  .desc {{ color:var(--muted); font-size:11.8px; margin-bottom:10px; }}
  svg {{ display:block; width:100%; height:auto; }}
  table {{ width:100%; border-collapse:collapse; font-size:12px; font-variant-numeric:tabular-nums; }}
  th, td {{ padding:5px 8px; border-bottom:1px solid #1d2633; text-align:right; white-space:nowrap; }}
  th:first-child, td:first-child {{ text-align:left; }}
  th {{ color:var(--muted); font-size:10.5px; text-transform:uppercase; background:#0f151d; position:sticky; top:0; }}
  .scroll {{ max-height:380px; overflow:auto; border:1px solid #1d2633; border-radius:8px; }}
  .pos {{ color:var(--green); }} .neg {{ color:var(--red); }} .muted {{ color:var(--muted); }}
  .tip {{ position:fixed; pointer-events:none; background:#0b0f14f2; border:1px solid #35455c; padding:8px 11px; border-radius:7px; font-size:11.5px; color:var(--text); display:none; z-index:99; }}
</style></head>
<body><div class="wrap">
  <h1>MorningPulse — Profit by Exact Day of Month (<code>Day 1 → 31</code>)</h1>
  <div class="sub"><code>DeltaDAMModel</code> (50/50 Mixture) · 1 lot = 50 MWh · Real L1 Bid/Ask + Expiry DDR settlement · <code>2025-Q3 → 2026-Q4</code> · Generated {payload["generated_at"]}</div>
  <div class="pills" id="pills"></div>
  <div class="card">
    <h2>By Entry Day of Month (<code>1..31</code>) — Total Net PnL (₹)</h2>
    <div class="desc" id="entryDesc"></div>
    <svg id="entrySvg" viewBox="0 0 1280 280"></svg>
  </div>
  <div class="card">
    <h2>By Daily-MTM Calendar Day (<code>1..31</code>) — Mark-to-Market PnL Realized on Day <code>d</code> (₹)</h2>
    <div class="desc">Shows which calendar days of the month experience the actual daily mark-to-market gains and losses.</div>
    <svg id="mtmSvg" viewBox="0 0 1280 250"></svg>
  </div>
  <div class="card">
    <h2>Drawdown Profile by Day of Month (<code>1..31</code>) — Worst Equity Drawdown &amp; Worst Single Loss (₹)</h2>
    <div class="desc">Dark red = worst cumulative equity drawdown observed on calendar day <code>d</code>; amber = average drawdown on day <code>d</code>. Hover for worst single-day MTM loss.</div>
    <svg id="ddSvg" viewBox="0 0 1280 230"></svg>
  </div>
  <div class="card">
    <h2>Exact Day-by-Day Table (Entry Day <code>1..31</code>)</h2>
    <div class="scroll"><table id="tbl"></table></div>
  </div>
</div><div class="tip" id="tip"></div>
<script>
const D = {data_json};
const fmtRs = v => (v<0?'−₹':(v>0?'+₹':'₹')) + Math.round(Math.abs(v)).toLocaleString('en-IN');
const fmtK = v => (v<0?'−₹':(v>0?'+₹':'₹')) + (Math.abs(v)/1000).toFixed(0) + 'k';
const tip = document.getElementById('tip');
const showTip = (e,h) => {{ tip.innerHTML=h; tip.style.display='block'; tip.style.left=Math.min(e.clientX+14, window.innerWidth-260)+'px'; tip.style.top=(e.clientY+12)+'px'; }};
const hideTip = () => tip.style.display='none';

const keys = Object.keys(D.rules); let cur = keys[0];
const pills = document.getElementById('pills');
keys.forEach((k,i) => {{
  const b = document.createElement('button'); b.className='pill'+(i===0?' active':''); b.textContent=k;
  b.onclick=()=>{{ cur=k; [...pills.children].forEach(c=>c.classList.remove('active')); b.classList.add('active'); render(); }};
  pills.appendChild(b);
}});

function drawBars(id, rows, H, isEntry) {{
  const W=1280, pl=64, pr=18, pt=24, pb=34;
  const vals = rows.map(r=>r.total);
  const mn = Math.min(-2000, ...vals)*1.18, mx = Math.max(5000, ...vals)*1.18;
  const bw = (W-pl-pr)/rows.length, y = v => pt + (1-(v-mn)/(mx-mn))*(H-pt-pb);
  let g = '';
  for (let k=0;k<=4;k++) {{
    const gv = mn + k*(mx-mn)/4;
    g += `<line x1="${{pl}}" y1="${{y(gv)}}" x2="${{W-pr}}" y2="${{y(gv)}}" stroke="#1c2634"/><text x="${{pl-8}}" y="${{y(gv)+3}}" fill="#8b9ab0" font-size="10" text-anchor="end">${{fmtK(gv)}}</text>`;
  }}
  g += `<line x1="${{pl}}" y1="${{y(0)}}" x2="${{W-pr}}" y2="${{y(0)}}" stroke="#3a4a60"/>`;
  rows.forEach((r,i) => {{
    const bx = pl+i*bw+bw*0.14, w = bw*0.72, bh = r.n===0 ? 0 : Math.max(2, Math.abs(y(r.total)-y(0)));
    const by = r.total>=0 ? y(r.total) : y(0), col = r.total>=0 ? '#2ee59d' : '#ff5d6c';
    const extra = isEntry ? `<br>Best: ${{fmtRs(r.best)}} · Worst: ${{fmtRs(r.worst)}}` : '';
    if (r.n > 0) {{
      g += `<rect x="${{bx.toFixed(1)}}" y="${{by.toFixed(1)}}" width="${{w.toFixed(1)}}" height="${{bh.toFixed(1)}}" rx="2.5" fill="${{col}}" fill-opacity="0.85" onmousemove="showTip(event,'<b>Day ${{r.day}}</b> (n=${{r.n}})<br>Total: <b>${{fmtRs(r.total)}}</b><br>Avg: ${{fmtRs(r.avg)}} · WR: ${{r.wr}}%${{extra}}')" onmouseleave="hideTip()"/>`;
      if (Math.abs(r.total) >= 12000) g += `<text x="${{(bx+w/2).toFixed(1)}}" y="${{r.total>=0?by-5:by+bh+11}}" fill="#e6edf3" font-size="8.8" text-anchor="middle">${{fmtK(r.total)}}</text>`;
    }} else {{
      g += `<circle cx="${{(bx+w/2).toFixed(1)}}" cy="${{y(0).toFixed(1)}}" r="2" fill="#2d394b" onmousemove="showTip(event,'<b>Day ${{r.day}}</b><br>No trades')" onmouseleave="hideTip()"/>`;
    }}
    g += `<text x="${{(bx+w/2).toFixed(1)}}" y="${{H-12}}" fill="${{r.n>0?'#8b9ab0':'#445266'}}" font-size="10" text-anchor="middle">${{r.day}}</text>`;
  }});
  document.getElementById(id).innerHTML = g;
}}

function drawDdBars(id, rows, H) {{
  const W=1280, pl=64, pr=18, pt=20, pb=34;
  const vals = rows.map(r=>r.worst_dd);
  const mn = Math.min(-5000, ...vals)*1.15, mx = 0;
  const bw = (W-pl-pr)/rows.length, y = v => pt + (1-(v-mn)/(mx-mn))*(H-pt-pb);
  let g = `<line x1="${{pl}}" y1="${{y(0)}}" x2="${{W-pr}}" y2="${{y(0)}}" stroke="#3a4a60"/>`;
  for (let k=0;k<=4;k++) {{
    const gv = mn + k*(mx-mn)/4;
    g += `<line x1="${{pl}}" y1="${{y(gv)}}" x2="${{W-pr}}" y2="${{y(gv)}}" stroke="#1c2634"/><text x="${{pl-8}}" y="${{y(gv)+3}}" fill="#8b9ab0" font-size="10" text-anchor="end">${{fmtK(gv)}}</text>`;
  }}
  rows.forEach((r,i) => {{
    const bx = pl+i*bw+bw*0.14, w = bw*0.72;
    const bhW = Math.max(1.5, Math.abs(y(r.worst_dd)-y(0)));
    const bhA = Math.max(1.0, Math.abs(y(r.avg_dd)-y(0)));
    g += `<rect x="${{bx.toFixed(1)}}" y="${{y(0).toFixed(1)}}" width="${{w.toFixed(1)}}" height="${{bhW.toFixed(1)}}" rx="2.5" fill="#ff5d6c" fill-opacity="0.45" onmousemove="showTip(event,'<b>Day ${{r.day}}</b><br>Worst Equity DD: <b class=neg>${{fmtRs(r.worst_dd)}}</b><br>Avg Equity DD: ${{fmtRs(r.avg_dd)}}<br>Worst Single MTM Day: <b class=neg>${{fmtRs(r.worst_day)}}</b>')" onmouseleave="hideTip()"/>`;
    g += `<rect x="${{(bx+w*0.2).toFixed(1)}}" y="${{y(0).toFixed(1)}}" width="${{(w*0.6).toFixed(1)}}" height="${{bhA.toFixed(1)}}" rx="1.5" fill="#f5b942" fill-opacity="0.85" onmousemove="showTip(event,'<b>Day ${{r.day}}</b><br>Worst Equity DD: <b class=neg>${{fmtRs(r.worst_dd)}}</b><br>Avg Equity DD: ${{fmtRs(r.avg_dd)}}<br>Worst Single MTM Day: <b class=neg>${{fmtRs(r.worst_day)}}</b>')" onmouseleave="hideTip()"/>`;
    if (r.worst_dd <= -20000) g += `<text x="${{(bx+w/2).toFixed(1)}}" y="${{(y(0)+bhW+11).toFixed(1)}}" fill="#ff5d6c" font-size="8.5" text-anchor="middle">${{fmtK(r.worst_dd)}}</text>`;
    g += `<text x="${{(bx+w/2).toFixed(1)}}" y="${{H-12}}" fill="#8b9ab0" font-size="10" text-anchor="middle">${{r.day}}</text>`;
  }});
  document.getElementById(id).innerHTML = g;
}}

function render() {{
  const b = D.rules[cur], s = b.stats;
  document.getElementById('entryDesc').innerHTML = `Total: <b class="pos">${{fmtRs(s.net_rs)}}</b> across <b>${{s.n_trades}}</b> trades (Daily Sharpe <b>+${{s.daily_sharpe.toFixed(2)}}</b>, MaxDD <b class="neg">${{fmtRs(s.max_dd_mtm_rs)}}</b>, ${{s.pos_q}}/6 Q). Hover any day bar for trade count, win rate, and best/worst trade.`;
  drawBars('entrySvg', b.entry_dom, 280, true);
  drawBars('mtmSvg', b.mtm_dom, 250, false);
  drawDdBars('ddSvg', b.mtm_dom, 230);
  let h = '<thead><tr><th>Day</th><th>Entries (n)</th><th>Total Net ₹</th><th>Avg ₹</th><th>WR%</th><th>Best ₹</th><th>Worst Trade ₹</th><th>MTM Total ₹</th><th>Worst Equity DD ₹</th></tr></thead><tbody>';
  for (let i=0;i<31;i++) {{
    const e = b.entry_dom[i], m = b.mtm_dom[i];
    h += `<tr><td><b>Day ${{e.day}}</b></td><td>${{e.n}}</td><td class="${{e.total>0?'pos':(e.total<0?'neg':'muted')}}"><b>${{e.n?fmtRs(e.total):'—'}}</b></td><td class="${{e.avg>=0?'pos':'neg'}}">${{e.n?fmtRs(e.avg):'—'}}</td><td>${{e.n?e.wr.toFixed(1)+'%':'—'}}</td><td class="pos">${{e.n?fmtRs(e.best):'—'}}</td><td class="neg">${{e.n?fmtRs(e.worst):'—'}}</td><td class="${{m.total>0?'pos':(m.total<0?'neg':'muted')}}">${{m.n?fmtRs(m.total):'—'}}</td><td class="neg">${{fmtRs(m.worst_dd)}}</td></tr>`;
  }}
  document.getElementById('tbl').innerHTML = h + '</tbody>';
}}
render();
</script></body></html>
"""


def main() -> int:
    oof = pl.read_parquet(OOF_PATH).sort("date")
    panel = load_mcx_rank1_panel(TICK_DIR)
    dam_d = pl.read_parquet(IEX_DIR / "dam_daily.parquet").sort("date")
    ddr_map = compute_monthly_ddr_map(dam_d)

    rules = {}
    for lbl, mode, thr, min_mu in [
        ("|μ|·P(win) ≥ 190", "mu_times_p", 190.0, 0.0),
        ("|μ|/√σ ≥ 11.5", "sqrt_sigma", 11.5, 0.0),
        ("P≥0.70 (|μ|≥250)", "p_floor", 0.70, 250.0),
    ]:
        strat = MorningPulseStrategy(MorningPulseConfig(rule_mode=mode, threshold=thr, min_abs_mu=min_mu))
        res = run_backtest(panel, oof.select("date", "mu", "sd", "p_win"), strat, ddr_map=ddr_map)
        rules[lbl] = build_dom_stats(res, panel)
        s = rules[lbl]["stats"]
        print(f"{lbl:20s} | n={s['n_trades']} Net=+₹{s['net_rs']:,.0f} DSh={s['daily_sharpe']:+.2f} DD=₹{s['max_dd_mtm_rs']:,.0f}")

    payload = {
        "generated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M IST"),
        "rules": rules,
    }
    OUT_HTML.write_text(render_html(payload), encoding="utf-8")
    print(f"Saved {OUT_HTML}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
