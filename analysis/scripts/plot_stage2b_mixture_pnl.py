#!/usr/bin/env python3
"""Promote & plot Stage 2B Production Champion:
   50/50 Predictive Mixture = Raw 2B + Rank-Gauss PIT-CFM (2,560 pooled samples/day)

   Architecture (strictly zero-leakage expanding 3m walk-forward, 2024-Q1 -> 2026-Q4):
     - Stage 1 (53f + Lean4 prevruns):
         Branch A (Raw ΔDAM):        XGB + 10-seed JAX MLP  -> y_raw_xgb, y_raw_nn, y_raw_xn
         Branch B (Rank-Gauss):      XGB + 10-seed JAX MLP on g = Phi^-1(F_tr(y)) * sd_tr
     - Stage 2B (10-seed Residual CFM, Student-t df=5, z = [y1, y2, |y1-y2|, vol14, d15_cap_frac]):
         Branch A: 1,280 samples in ₹/MWh directly
         Branch B: 1,280 samples in g-space, inverted sample-by-sample via F_tr^-1(Phi(g / sd_tr))
         Mixture:  pool all 2,560 samples/day (equal 50/50 weight, zero post-hoc tuning!)

   Uses cached Stage-1 OOF `data/mcx/quantile_s1_oof.parquet` when present (~2 min runtime).
   Saves:
     - data/mcx/stage2b_mixture_oof.parquet
     - data/mcx/stage2b_mixture_daily_mtm.json
     - reports/stage2b_mixture_pnl_curve.html (offline pure-SVG dashboard, zero CDN deps)
"""

from __future__ import annotations

import datetime as dt
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import iterate_stage2b as i2b
import plot_stage2b_10seed_pnl as p2b
import stat_compare_raw_vs_rankgauss as scr
import strategy_02_flow_matching as sfm
import test_quantile_target as tqt
import walkforward_3m_all as wf3

S1_CACHE = ROOT / "data" / "mcx" / "quantile_s1_oof.parquet"
OUT_PARQUET = ROOT / "data" / "mcx" / "stage2b_mixture_oof.parquet"
OUT_JSON = ROOT / "data" / "mcx" / "stage2b_mixture_daily_mtm.json"
OUT_HTML = ROOT / "reports" / "stage2b_mixture_pnl_curve.html"


def render_html(payload: dict) -> str:
    data_json = json.dumps(payload, separators=(",", ":"))
    fm = payload["forecast"]
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MCX ELECDMBL — Stage 2B 50/50 Mixture (Raw + Rank-Gauss) Daily PnL Curve</title>
<style>
  :root {{
    --bg:#0b0f14; --panel:#121821; --panel2:#171f2b; --border:#253041;
    --text:#e6edf3; --muted:#8b9ab0; --green:#2ee59d; --red:#ff5d6c;
    --blue:#58a6ff; --amber:#f5b942; --cyan:#39d0d8;
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); line-height:1.45; }}
  .wrap {{ max-width:1380px; margin:0 auto; padding:24px 20px 60px; }}
  h1 {{ margin:0; font-size:22px; letter-spacing:-0.01em; }}
  .sub {{ color:var(--muted); font-size:12.5px; margin:5px 0 14px; }}
  .pills {{ display:flex; flex-wrap:wrap; gap:8px; margin-bottom:16px; }}
  .pill {{ background:var(--panel); border:1px solid var(--border); color:var(--muted); padding:7px 13px; border-radius:8px; font-size:12px; cursor:pointer; font-weight:500; }}
  .pill.active {{ color:var(--text); border-color:var(--green); background:rgba(46,229,157,.12); }}
  .kpis {{ display:grid; grid-template-columns:repeat(6,1fr); gap:10px; margin-bottom:16px; }}
  @media(max-width:1050px) {{ .kpis {{ grid-template-columns:repeat(3,1fr); }} }}
  @media(max-width:600px) {{ .kpis {{ grid-template-columns:repeat(2,1fr); }} }}
  .kpi {{ background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:12px 14px; }}
  .kpi .lbl {{ color:var(--muted); font-size:10.5px; text-transform:uppercase; letter-spacing:0.04em; }}
  .kpi .val {{ font-size:19px; font-weight:700; margin-top:3px; font-variant-numeric:tabular-nums; }}
  .kpi .hint {{ color:var(--muted); font-size:11px; margin-top:2px; font-variant-numeric:tabular-nums; }}
  .card {{ background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:16px 18px; margin-bottom:16px; }}
  .card h2 {{ margin:0 0 3px; font-size:14.5px; }}
  .desc {{ color:var(--muted); font-size:11.5px; margin-bottom:10px; }}
  .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; }}
  @media(max-width:980px) {{ .grid2 {{ grid-template-columns:1fr; }} }}
  svg {{ display:block; width:100%; height:auto; }}
  table {{ width:100%; border-collapse:collapse; font-size:12px; font-variant-numeric:tabular-nums; }}
  th, td {{ padding:6px 8px; border-bottom:1px solid #1d2633; text-align:right; white-space:nowrap; }}
  th:first-child, td:first-child {{ text-align:left; }}
  th {{ color:var(--muted); font-size:10.5px; text-transform:uppercase; background:#0f151d; position:sticky; top:0; }}
  .scroll-tbl {{ max-height:360px; overflow:auto; border:1px solid #1d2633; border-radius:8px; }}
  .pos {{ color:var(--green); }} .neg {{ color:var(--red); }} .muted {{ color:var(--muted); }}
  .tip {{ position:fixed; pointer-events:none; background:#0b0f14f2; border:1px solid #35455c; padding:8px 11px; border-radius:7px; font-size:11.5px; color:var(--text); display:none; z-index:99; max-width:340px; box-shadow:0 8px 24px rgba(0,0,0,.45); }}
  .badge {{ display:inline-block; padding:2px 7px; border-radius:4px; font-size:10.5px; font-weight:600; }}
  .b-long {{ background:rgba(46,229,157,.14); color:var(--green); }}
  .b-short {{ background:rgba(255,93,108,.14); color:var(--red); }}
  .meta {{ font-size:11.8px; color:var(--muted); display:flex; flex-wrap:wrap; gap:12px; margin-bottom:14px; background:var(--panel); border:1px solid var(--border); padding:9px 14px; border-radius:9px; }}
  .meta b {{ color:var(--text); }}
  .stat-row {{ display:grid; grid-template-columns:1fr; gap:10px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Stage 2B Production Champion — 50/50 Mixture (<code>Raw + Rank-Gauss PIT-CFM</code>)</h1>
  <div class="sub">
    <code>2,560</code> pooled samples/day (<code>1,280 Raw</code> + <code>1,280 Rank-Gauss Φ⁻¹(F(y)) → F⁻¹</code>) &middot; <code>53f</code> (+ Lean4 <code>prevruns</code>) &middot; Entry <code>10:00 IST</code> &rarr; Exit <code>Close(t+1)</code> &middot; Real L1 Bid/Ask &amp; exact MCX fees &middot; 1 lot = 50 MWh &middot; Generated {payload["generated_at"]}
  </div>
  <div class="meta">
    <span>12Q OOS (<code>2024-Q1→2026-Q4</code>, <code>n=1,084</code>): <b>R²={fm["r2"]:+.3f}</b></span>
    <span>ex-cal <code>res_R²</code>: <b>{fm["r2_res"]:+.3f}</b></span>
    <span>2026 <code>res_R²</code>: <b>{fm["r2_26"]:+.3f}</b></span>
    <span>MAE/RMSE: <b>₹{fm["mae"]:.1f} / ₹{fm["rmse"]:.1f}</b></span>
    <span>IC/Dir: <b>{fm["ic"]:+.3f} / {fm["dir"]:.1f}%</b></span>
    <span><b>CRPS: ₹{fm["crps"]:.1f}</b></span>
    <span>NLL: <b>{fm["nll"]:.3f}</b></span>
    <span>Brier/LL: <b>{fm["brier"]:.4f} / {fm["logloss"]:.4f}</b></span>
    <span>Cov 50/80/90/95: <b>{fm["c50"]:.1f}/{fm["c80"]:.1f}/{fm["c90"]:.1f}/{fm["c95"]:.1f}%</b></span>
    <span>PIT KS: <b>{fm["ks_stat"]:.3f} (p={fm["ks_p"]:.3f})</b></span>
    <span>ρ(σ,|e|): <b>{fm["rho"]:+.3f}</b></span>
  </div>

  <div class="pills" id="pills"></div>
  <div class="kpis" id="kpis"></div>

  <div class="card">
    <h2>Cumulative Daily-MTM Equity Curve &amp; Drawdown (₹, 1 Lot)</h2>
    <div class="desc">Exact overnight mark-to-market at each day&rsquo;s Rank 1 <code>Close mid</code> minus entry/exit statutory fees. Shaded zones mark Last 6 Months (L6M) &amp; Last 3 Months (L3M). Hover any trading day for trade details.</div>
    <svg id="eqSvg" viewBox="0 0 1280 340"></svg>
    <div style="height:8px"></div>
    <svg id="ddSvg" viewBox="0 0 1280 140"></svg>
  </div>

  <div class="card">
    <h2>Daily MTM PnL Bars (₹)</h2>
    <div class="desc">Each bar is one MCX trading day&rsquo;s mark-to-market change across all 373 MCX trading days (<code>2025-07-10 → 2026-12-18</code>).</div>
    <svg id="barSvg" viewBox="0 0 1280 165"></svg>
  </div>

  <div class="grid2">
    <div class="card">
      <h2>Monthly Daily-MTM PnL (₹)</h2>
      <div class="desc">Every calendar month from <code>2025-07</code> through live <code>2026-12</code>.</div>
      <svg id="monSvg" viewBox="0 0 620 245"></svg>
    </div>
    <div class="card">
      <h2>Quarterly MTM PnL &amp; Rolling 63-Day Sharpe</h2>
      <div class="desc">All 6 untouched 3-month walk-forward quarters (<code>2025-Q3 → 2026-Q4</code>) + rolling ~3-month annualized Sharpe.</div>
      <svg id="qtrSvg" viewBox="0 0 620 115"></svg>
      <svg id="rshSvg" viewBox="0 0 620 130"></svg>
    </div>
  </div>

  <div class="card">
    <h2>Branch Proper-Scoring Comparison (<code>n=1,084</code>, Strictly Zero-Leakage)</h2>
    <div class="desc">Selected by proper scoring rules (<code>CRPS</code>, <code>NLL</code>, <code>Brier</code>, <code>R²</code>, <code>PIT uniformity</code>) — NOT MCX PnL.</div>
    <div style="overflow-x:auto"><table id="cmpTbl"></table></div>
  </div>

  <div class="card">
    <h2>Trade-by-Trade Log (Real Bid/Ask Fills, 1 Lot = 50 MWh)</h2>
    <div class="scroll-tbl"><table id="trTbl"></table></div>
  </div>
</div>
<div class="tip" id="tip"></div>
<script>
const D = {data_json};
const fmtRs = v => (v<0?'−₹':(v>0?'+₹':'₹')) + Math.round(Math.abs(v)).toLocaleString('en-IN');
const fmtK = v => (v<0?'−₹':(v>0?'+₹':'₹')) + (Math.abs(v)/1000).toFixed(0) + 'k';
const tip = document.getElementById('tip');
const showTip = (e, html) => {{
  tip.innerHTML = html; tip.style.display = 'block';
  const tw = tip.offsetWidth || 220, th = tip.offsetHeight || 80;
  let x = e.clientX + 14, y = e.clientY + 12;
  if (x + tw > window.innerWidth - 10) x = e.clientX - tw - 14;
  if (y + th > window.innerHeight - 10) y = e.clientY - th - 12;
  tip.style.left = x + 'px'; tip.style.top = y + 'px';
}};
const hideTip = () => tip.style.display = 'none';

// Proper-scoring table
(() => {{
  let h = '<thead><tr><th>Model</th><th>R²</th><th>res_R²</th><th>26rR²</th><th>RMSE</th><th>MAE</th><th>IC</th><th>Dir%</th><th>CRPS</th><th>NLL</th><th>Brier</th><th>LogLoss</th><th>50/80% Cov</th><th>PIT KS (p)</th></tr></thead><tbody>';
  D.comparison.forEach(c => {{
    const hi = c.name.includes('Mixture') ? ' style="background:rgba(46,229,157,.07);font-weight:600"' : '';
    h += `<tr${{hi}}><td>${{c.name}}</td><td>+${{c.r2.toFixed(3)}}</td><td>+${{c.r2_res.toFixed(3)}}</td><td>+${{c.r2_26.toFixed(3)}}</td><td>${{c.rmse.toFixed(1)}}</td><td>${{c.mae.toFixed(1)}}</td><td>+${{c.ic.toFixed(3)}}</td><td>${{c.dir.toFixed(1)}}%</td><td><b>${{c.crps.toFixed(1)}}</b></td><td>${{c.nll.toFixed(3)}}</td><td>${{c.brier.toFixed(4)}}</td><td>${{c.logloss.toFixed(4)}}</td><td>${{c.c50.toFixed(1)}}/${{c.c80.toFixed(1)}}%</td><td>${{c.ks_stat.toFixed(3)}} (${{c.ks_p.toFixed(3)}})</td></tr>`;
  }});
  document.getElementById('cmpTbl').innerHTML = h + '</tbody>';
}})();

const rules = Object.keys(D.rules);
let cur = rules[0];
const pills = document.getElementById('pills');
rules.forEach((k,i) => {{
  const b = document.createElement('button');
  b.className = 'pill' + (i===0?' active':'');
  b.textContent = k;
  b.onclick = () => {{ cur = k; [...pills.children].forEach(c=>c.classList.remove('active')); b.classList.add('active'); render(); }};
  pills.appendChild(b);
}});

function renderKpis(s) {{
  const items = [
    ['Total Net PnL', fmtRs(s.net_rs), s.net_rs>=0?'pos':'neg', `${{s.n_trades}} trades · ${{s.active_days}}/${{s.n_days}} days active`],
    ['Daily Sharpe', (s.daily_sharpe>=0?'+':'')+s.daily_sharpe.toFixed(2), s.daily_sharpe>=0?'pos':'neg', `t=${{s.t_stat>=0?'+':''}}${{s.t_stat.toFixed(2)}} · p=${{s.p_sign<0.0001?'<0.0001':s.p_sign.toFixed(4)}}`],
    ['Max Daily-MTM DD', fmtRs(s.max_dd_mtm_rs), 'neg', `Calmar ${{s.calmar.toFixed(2)}}`],
    ['Win Rate / PF', `${{s.wr_pct.toFixed(1)}}% / ${{s.pf.toFixed(2)}}`, 'pos', `Avg ${{fmtRs(s.avg_trade_rs)}} / trade`],
    ['L6M / L3M MTM', `${{fmtK(s.l6m_mtm_rs)}} / ${{fmtK(s.l3m_mtm_rs)}}`, s.l3m_mtm_rs>=0?'pos':'neg', `${{s.pos_q}}/6 positive quarters`],
    ['Best / Worst Day', `${{fmtK(s.best_day_rs)}} / ${{fmtK(s.worst_day_rs)}}`, 'muted', `1 lot = 50 MWh · real L1`],
  ];
  document.getElementById('kpis').innerHTML = items.map(([l,v,c,h]) =>
    `<div class="kpi"><div class="lbl">${{l}}</div><div class="val ${{c}}">${{v}}</div><div class="hint">${{h}}</div></div>`
  ).join('');
}}

function drawEquityAndDD(ser) {{
  const W=1280, H=340, pl=70, pr=22, pt=22, pb=30;
  const n=ser.length, cum=ser.map(x=>x.cum);
  const mn=Math.min(0,...cum)*1.08, mx=Math.max(10000,...cum)*1.10;
  const x = i => pl + (i/(n-1))*(W-pl-pr);
  const y = v => pt + (1-(v-mn)/(mx-mn))*(H-pt-pb);
  const i6 = ser.findIndex(r => r.d >= D.l6m_start);
  const i3 = ser.findIndex(r => r.d >= D.l3m_start);
  let g = '';
  if (i6 >= 0) g += `<rect x="${{x(i6)}}" y="${{pt}}" width="${{W-pr-x(i6)}}" height="${{H-pt-pb}}" fill="#58a6ff" fill-opacity="0.06"/><text x="${{x(i6)+6}}" y="${{pt+13}}" fill="#58a6ff" font-size="10.5">Last 6M</text>`;
  if (i3 >= 0) g += `<rect x="${{x(i3)}}" y="${{pt}}" width="${{W-pr-x(i3)}}" height="${{H-pt-pb}}" fill="#2ee59d" fill-opacity="0.07"/><text x="${{x(i3)+6}}" y="${{pt+13}}" fill="#2ee59d" font-size="10.5">Last 3M</text>`;
  for (let k=0;k<=5;k++) {{
    const gv = mn + k*(mx-mn)/5;
    g += `<line x1="${{pl}}" y1="${{y(gv)}}" x2="${{W-pr}}" y2="${{y(gv)}}" stroke="#1c2634"/><text x="${{pl-8}}" y="${{y(gv)+3}}" fill="#8b9ab0" font-size="10.5" text-anchor="end">${{fmtK(gv)}}</text>`;
  }}
  g += `<line x1="${{pl}}" y1="${{y(0)}}" x2="${{W-pr}}" y2="${{y(0)}}" stroke="#3a4a60" stroke-dasharray="3,3"/>`;
  let lastM = '';
  ser.forEach((r,i) => {{
    const mk = r.d.slice(0,7);
    if (mk !== lastM) {{
      lastM = mk;
      if (mk.endsWith('01') || mk.endsWith('03') || mk.endsWith('05') || mk.endsWith('07') || mk.endsWith('09') || mk.endsWith('11') || i===0) {{
        g += `<line x1="${{x(i)}}" y1="${{pt}}" x2="${{x(i)}}" y2="${{H-pb}}" stroke="#151d29"/><text x="${{x(i)}}" y="${{H-10}}" fill="#8b9ab0" font-size="10" text-anchor="middle">${{mk}}</text>`;
      }}
    }}
  }});
  const pts = ser.map((r,i) => `${{x(i).toFixed(1)}},${{y(r.cum).toFixed(1)}}`).join(' ');
  const area = `${{x(0).toFixed(1)}},${{y(0).toFixed(1)}} ${{pts}} ${{x(n-1).toFixed(1)}},${{y(0).toFixed(1)}}`;
  g += `<defs><linearGradient id="eqGrad" x1="0" x2="0" y1="0" y2="1"><stop offset="0%" stop-color="#2ee59d" stop-opacity="0.28"/><stop offset="100%" stop-color="#2ee59d" stop-opacity="0.01"/></linearGradient></defs>`;
  g += `<polygon points="${{area}}" fill="url(#eqGrad)"/><polyline fill="none" stroke="#2ee59d" stroke-width="2.2" points="${{pts}}"/>`;
  ser.forEach((r,i) => {{
    if (r.ev && r.ev.includes('OUT ')) {{
      g += `<circle cx="${{x(i).toFixed(1)}}" cy="${{y(r.cum).toFixed(1)}}" r="2.6" fill="${{r.pnl>=0?'#2ee59d':'#ff5d6c'}}" stroke="#0b0f14" stroke-width="0.8"/>`;
    }}
  }});
  const last = ser[n-1];
  g += `<circle cx="${{x(n-1)}}" cy="${{y(last.cum)}}" r="4" fill="#2ee59d"/><text x="${{W-pr-2}}" y="${{y(last.cum)-10}}" fill="#2ee59d" font-size="11.5" font-weight="700" text-anchor="end">${{fmtRs(last.cum)}}</text>`;
  g += `<line id="eqLine" x1="0" y1="${{pt}}" x2="0" y2="${{H-pb}}" stroke="#8b9ab0" stroke-dasharray="3,3" style="display:none"/><rect id="eqHit" x="${{pl}}" y="${{pt}}" width="${{W-pl-pr}}" height="${{H-pt-pb}}" fill="transparent"/>`;
  const eqSvg = document.getElementById('eqSvg');
  eqSvg.innerHTML = g;

  const DH=140, dpt=14, dpb=26, dds=ser.map(r=>r.dd), dmin=Math.min(-5000,...dds)*1.12;
  const dy = v => dpt + (1-(v-dmin)/(0-dmin))*(DH-dpt-dpb);
  let dg = '';
  for (let k=0;k<=3;k++) {{
    const gv = dmin + k*(0-dmin)/3;
    dg += `<line x1="${{pl}}" y1="${{dy(gv)}}" x2="${{W-pr}}" y2="${{dy(gv)}}" stroke="#1c2634"/><text x="${{pl-8}}" y="${{dy(gv)+3}}" fill="#8b9ab0" font-size="10" text-anchor="end">${{fmtK(gv)}}</text>`;
  }}
  const dpts = ser.map((r,i) => `${{x(i).toFixed(1)}},${{dy(r.dd).toFixed(1)}}`).join(' ');
  dg += `<polygon points="${{x(0).toFixed(1)}},${{dy(0).toFixed(1)}} ${{dpts}} ${{x(n-1).toFixed(1)}},${{dy(0).toFixed(1)}}" fill="#ff5d6c" fill-opacity="0.22"/><polyline fill="none" stroke="#ff5d6c" stroke-width="1.6" points="${{dpts}}"/><text x="${{pl+6}}" y="${{dpt+11}}" fill="#ff5d6c" font-size="10.5">Drawdown (Max: ${{fmtRs(Math.min(...dds))}})</text>`;
  dg += `<line id="ddLine" x1="0" y1="${{dpt}}" x2="0" y2="${{DH-dpb}}" stroke="#8b9ab0" stroke-dasharray="3,3" style="display:none"/><rect id="ddHit" x="${{pl}}" y="${{dpt}}" width="${{W-pl-pr}}" height="${{DH-dpt-dpb}}" fill="transparent"/>`;
  const ddSvg = document.getElementById('ddSvg');
  ddSvg.innerHTML = dg;

  const wireHover = (svg, hitId) => {{
    const hit = svg.querySelector('#'+hitId), l1 = eqSvg.querySelector('#eqLine'), l2 = ddSvg.querySelector('#ddLine');
    hit.onmousemove = e => {{
      const rect = svg.getBoundingClientRect();
      const idx = Math.max(0, Math.min(n-1, Math.round(((e.clientX-rect.left)/rect.width*W - pl)/(W-pl-pr)*(n-1))));
      const r = ser[idx], cx = x(idx);
      l1.setAttribute('x1', cx); l1.setAttribute('x2', cx); l1.style.display='block';
      l2.setAttribute('x1', cx); l2.setAttribute('x2', cx); l2.style.display='block';
      showTip(e, `<b>${{r.d}}</b><br>Cum MTM: <b class="${{r.cum>=0?'pos':'neg'}}">${{fmtRs(r.cum)}}</b><br>Day PnL: <b class="${{r.pnl>0?'pos':(r.pnl<0?'neg':'')}}">${{fmtRs(r.pnl)}}</b><br>Drawdown: <span class="neg">${{fmtRs(r.dd)}}</span>${{r.rsh!==null?` · Roll63d Sh: <b>${{r.rsh.toFixed(2)}}</b>`:''}}${{r.ev?`<br><span style="color:#f5b942">${{r.ev}}</span>`:''}}`);
    }};
    hit.onmouseleave = () => {{ l1.style.display='none'; l2.style.display='none'; hideTip(); }};
  }};
  wireHover(eqSvg, 'eqHit'); wireHover(ddSvg, 'ddHit');
}}

function drawDailyBars(ser) {{
  const W=1280, H=165, pl=70, pr=22, pt=16, pb=26, n=ser.length, vals=ser.map(r=>r.pnl);
  const mn=Math.min(-1000,...vals)*1.12, mx=Math.max(1000,...vals)*1.12, bw=(W-pl-pr)/n;
  const y = v => pt + (1-(v-mn)/(mx-mn))*(H-pt-pb);
  let g='';
  for (let k=0;k<=4;k++) {{
    const gv = mn + k*(mx-mn)/4;
    g += `<line x1="${{pl}}" y1="${{y(gv)}}" x2="${{W-pr}}" y2="${{y(gv)}}" stroke="#1c2634"/><text x="${{pl-8}}" y="${{y(gv)+3}}" fill="#8b9ab0" font-size="10" text-anchor="end">${{fmtK(gv)}}</text>`;
  }}
  g += `<line x1="${{pl}}" y1="${{y(0)}}" x2="${{W-pr}}" y2="${{y(0)}}" stroke="#3a4a60"/>`;
  ser.forEach((r,i) => {{
    if (Math.abs(r.pnl) < 0.5) return;
    g += `<rect x="${{(pl+i*bw).toFixed(1)}}" y="${{(r.pnl>=0?y(r.pnl):y(0)).toFixed(1)}}" width="${{Math.max(1.8,bw*0.82).toFixed(1)}}" height="${{Math.max(1.5,Math.abs(y(r.pnl)-y(0))).toFixed(1)}}" fill="${{r.pnl>=0?'#2ee59d':'#ff5d6c'}}" fill-opacity="0.85" onmousemove="showTip(event,'<b>${{r.d}}</b><br>Day MTM: <b class=${{r.pnl>=0?'pos':'neg'}}>${{fmtRs(r.pnl)}}</b><br>${{r.ev||''}}')" onmouseleave="hideTip()"/>`;
  }});
  document.getElementById('barSvg').innerHTML = g;
}}

function drawSmallBars(id, rows, keyLbl, H, showN) {{
  const W=620, pl=52, pr=12, pt=22, pb=34, vals=rows.map(r=>r.pnl);
  const mn=Math.min(0,...vals)*1.22, mx=Math.max(5000,...vals)*1.22, bw=(W-pl-pr)/rows.length;
  const y = v => pt + (1-(v-mn)/(mx-mn))*(H-pt-pb);
  let g = `<line x1="${{pl}}" y1="${{y(0)}}" x2="${{W-pr}}" y2="${{y(0)}}" stroke="#3a4a60"/>`;
  for (let k=0;k<=3;k++) {{
    const gv = mn + k*(mx-mn)/3;
    g += `<line x1="${{pl}}" y1="${{y(gv)}}" x2="${{W-pr}}" y2="${{y(gv)}}" stroke="#1c2634"/><text x="${{pl-6}}" y="${{y(gv)+3}}" fill="#8b9ab0" font-size="9.5" text-anchor="end">${{fmtK(gv)}}</text>`;
  }}
  rows.forEach((r,i) => {{
    const bx=pl+i*bw+bw*0.14, w=bw*0.72, bh=Math.max(2,Math.abs(y(r.pnl)-y(0))), by=r.pnl>=0?y(r.pnl):y(0), lbl=r[keyLbl];
    g += `<rect x="${{bx}}" y="${{by}}" width="${{w}}" height="${{bh}}" rx="2.5" fill="${{r.pnl>=0?'#2ee59d':'#ff5d6c'}}" fill-opacity="0.82" onmousemove="showTip(event,'<b>${{lbl}}</b><br>PnL: <b>${{fmtRs(r.pnl)}}</b>${{showN?` · ${{r.n}} trades`:''}}')" onmouseleave="hideTip()"/>`;
    if (rows.length <= 10 || Math.abs(r.pnl) >= 15000) g += `<text x="${{bx+w/2}}" y="${{r.pnl>=0?by-5:by+bh+11}}" fill="#e6edf3" font-size="9" text-anchor="middle">${{fmtK(r.pnl)}}</text>`;
    g += `<text x="${{bx+w/2}}" y="${{H-12}}" fill="#8b9ab0" font-size="8.8" text-anchor="middle" transform="${{rows.length>12?`rotate(-35 ${{bx+w/2}} ${{H-12}})`:''}}">${{lbl.length===7?lbl.slice(2):lbl}}</text>`;
  }});
  document.getElementById(id).innerHTML = g;
}}

function drawRollSh(ser) {{
  const W=620, H=130, pl=52, pr=12, pt=16, pb=24, valid=ser.map((r,i)=>({{i,v:r.rsh}})).filter(x=>x.v!==null);
  if (!valid.length) return;
  const vals=valid.map(x=>x.v), mn=Math.min(-1,...vals)*1.1, mx=Math.max(2,...vals)*1.1;
  const x = i => pl+(i/(ser.length-1))*(W-pl-pr), y = v => pt+(1-(v-mn)/(mx-mn))*(H-pt-pb);
  let g = `<line x1="${{pl}}" y1="${{y(0)}}" x2="${{W-pr}}" y2="${{y(0)}}" stroke="#3a4a60" stroke-dasharray="3,3"/>`;
  [0,2,4].forEach(gv => {{ if (gv>=mn && gv<=mx) g += `<text x="${{pl-6}}" y="${{y(gv)+3}}" fill="#8b9ab0" font-size="9.5" text-anchor="end">${{gv}}</text>`; }});
  g += `<polyline fill="none" stroke="#58a6ff" stroke-width="1.8" points="${{valid.map(p=>`${{x(p.i).toFixed(1)}},${{y(p.v).toFixed(1)}}`).join(' ')}}"/>`;
  g += `<text x="${{pl+6}}" y="${{pt+10}}" fill="#58a6ff" font-size="10">Rolling 63d Sharpe (latest: ${{valid[valid.length-1].v.toFixed(2)}})</text>`;
  document.getElementById('rshSvg').innerHTML = g;
}}

function renderTrades(trades) {{
  let h = '<thead><tr><th>#</th><th>Entry</th><th>Exit</th><th>Contract</th><th>Side</th><th>Entry ₹</th><th>Exit ₹</th><th>Net PnL ₹</th><th>μ / σ</th><th>P(win)</th><th>|μ|·P</th></tr></thead><tbody>';
  trades.slice().reverse().forEach((t, idx) => {{
    const no = trades.length - idx, bc = t.side==='LONG' ? 'b-long' : 'b-short';
    h += `<tr><td>${{no}}</td><td>${{t.ed}}</td><td>${{t.xd}}</td><td><code>${{t.tkr}}</code></td><td><span class="badge ${{bc}}">${{t.side}}</span></td><td>${{t.ep.toFixed(0)}}</td><td>${{t.xp.toFixed(0)}}</td><td class="${{t.pnl>=0?'pos':'neg'}}"><b>${{fmtRs(t.pnl)}}</b></td><td class="muted">${{t.mu>=0?'+':''}}${{t.mu.toFixed(0)}} / ${{t.sd.toFixed(0)}}</td><td>${{(t.p_win*100).toFixed(1)}}%</td><td>₹${{(Math.abs(t.mu)*t.p_win).toFixed(0)}}</td></tr>`;
  }});
  document.getElementById('trTbl').innerHTML = h + '</tbody>';
}}

function render() {{
  const r = D.rules[cur];
  renderKpis(r.stats); drawEquityAndDD(r.series); drawDailyBars(r.series);
  drawSmallBars('monSvg', r.monthly, 'm', 245, true); drawSmallBars('qtrSvg', r.quarterly, 'q', 115, false);
  drawRollSh(r.series); renderTrades(r.trades);
}}
render();
</script>
</body>
</html>
"""


def summary_dict(name: str, S: np.ndarray, yt: np.ndarray, yc: np.ndarray, m26: np.ndarray) -> dict:
    mu = S.mean(axis=1)
    sd = S.std(axis=1)
    crps_v = scr.per_day_crps(S, yt)
    se_v = (yt - mu) ** 2
    ae_v = np.abs(yt - mu)
    r2 = 1.0 - float(se_v.sum()) / (float(np.sum((yt - yt.mean()) ** 2)) + 1e-9)
    ry, rp = yt - yc, mu - yc
    r2_res = 1.0 - float(np.sum((ry - rp) ** 2)) / (float(np.sum((ry - ry.mean()) ** 2)) + 1e-9)
    r2_26 = 1.0 - float(np.sum((ry[m26] - rp[m26]) ** 2)) / (float(np.sum((ry[m26] - ry[m26].mean()) ** 2)) + 1e-9)
    p_pos = np.clip((S > 0.0).mean(axis=1), 1e-4, 1.0 - 1e-4)
    y_bin = (yt > 0.0).astype(np.float64)
    brier = float(np.mean((p_pos - y_bin) ** 2))
    logloss = float(-np.mean(y_bin * np.log(p_pos) + (1.0 - y_bin) * np.log(1.0 - p_pos)))
    q025, q05, q10, q25, q75, q90, q95, q975 = np.percentile(S, [2.5, 5, 10, 25, 75, 90, 95, 97.5], axis=1)
    pit = (S <= yt[:, None]).mean(axis=1)
    ks_stat, ks_p = stats.kstest(pit, "uniform")
    h = np.maximum(1.06 * sd * (S.shape[1] ** -0.2), 15.0)
    nll_l = []
    for i in range(len(yt)):
        z = (yt[i] - S[i]) / h[i]
        mv = float(np.max(-0.5 * z * z))
        nll_l.append(-(mv + np.log(np.mean(np.exp(-0.5 * z * z - mv)) + 1e-300) - np.log(h[i] * np.sqrt(2.0 * np.pi))))
    return {
        "name": name, "r2": round(r2, 3), "r2_res": round(r2_res, 3), "r2_26": round(r2_26, 3),
        "rmse": round(float(np.sqrt(se_v.mean())), 1), "mae": round(float(ae_v.mean()), 1),
        "ic": round(float(stats.spearmanr(yt, mu).statistic), 3),
        "dir": round(float(np.mean(np.sign(yt) == np.sign(mu)) * 100.0), 1),
        "crps": round(float(crps_v.mean()), 1), "nll": round(float(np.mean(nll_l)), 3),
        "brier": round(brier, 4), "logloss": round(logloss, 4),
        "c50": round(float(np.mean((yt >= q25) & (yt <= q75)) * 100.0), 1),
        "c80": round(float(np.mean((yt >= q10) & (yt <= q90)) * 100.0), 1),
        "c90": round(float(np.mean((yt >= q05) & (yt <= q95)) * 100.0), 1),
        "c95": round(float(np.mean((yt >= q025) & (yt <= q975)) * 100.0), 1),
        "ks_stat": round(float(ks_stat), 3), "ks_p": round(float(ks_p), 3),
        "rho": round(float(stats.spearmanr(sd, ae_v).statistic), 3),
    }


def main() -> int:
    t0 = time.time()
    if not S1_CACHE.exists():
        raise FileNotFoundError(f"Missing {S1_CACHE}; run scripts/test_quantile_target.py first.")
    s1 = pl.read_parquet(S1_CACHE).sort("date")
    d_list = s1["date"].to_list()
    q_arr = s1["qtr"].to_numpy()
    do_arr = np.array([d.toordinal() for d in d_list], dtype=np.float64)
    yt_all = s1["y_true"].to_numpy()
    yc_all = s1["y_cal"].to_numpy()
    vol_all = s1["vol14"].to_numpy()
    cap_all = s1["d15_cap_frac"].to_numpy()
    test_qtrs = sorted(set(q for q in q_arr if q >= "2024-Q1"))

    cfm_step, cfm_val = sfm.make_train_step(wd=3e-3, x_noise=0.03)
    Z_raw = np.column_stack([s1["raw_xgb"].to_numpy(), s1["raw_nn"].to_numpy(), s1["raw_dis"].to_numpy(), vol_all, cap_all])
    yb_raw = s1["raw_xn"].to_numpy()
    Z_g = np.column_stack([s1["g_xgb"].to_numpy(), s1["g_nn"].to_numpy(), s1["g_dis"].to_numpy(), vol_all, cap_all])
    yb_g = s1["g_blend"].to_numpy()

    S_raw_l, S_g_l, yt_l, yc_l, dt_l, q_l = [], [], [], [], [], []
    print("Training 50/50 Mixture (Raw + Rank-Gauss PIT-CFM, 10 seeds each)...", flush=True)
    for qi, q in enumerate(test_qtrs):
        qs, _ = wf3.qtr_bounds(q)
        tr = do_arr < qs.toordinal()
        te = q_arr == q
        age = do_arr[tr].max() - do_arr[tr]
        w_ew = np.exp(-np.log(2.0) * age / 365.0)

        rs_r = i2b.fit_predict_rcfm_variant(Z_raw[tr], yt_all[tr] - yb_raw[tr], w_ew, Z_raw[te], cfm_step, cfm_val, seed=501 + qi, heavy_df=5.0)
        ys_r = yb_raw[te][:, None] + rs_r

        ys_u, u_u = tqt.fit_ecdf(yt_all[tr], w_tr=None)
        y_sd_tr = float(np.std(yt_all[tr]))
        g_tr_t = stats.norm.ppf(tqt.fwd_ecdf(yt_all[tr], ys_u, u_u)) * y_sd_tr
        rs_g = i2b.fit_predict_rcfm_variant(Z_g[tr], g_tr_t - yb_g[tr], w_ew, Z_g[te], cfm_step, cfm_val, seed=501 + qi, heavy_df=5.0)
        ys_g = tqt.inv_ecdf(np.clip(stats.norm.cdf((yb_g[te][:, None] + rs_g) / y_sd_tr), 1e-4, 1.0 - 1e-4), ys_u, u_u)

        S_raw_l.append(ys_r)
        S_g_l.append(ys_g)
        yt_l.extend(yt_all[te].tolist())
        yc_l.extend(yc_all[te].tolist())
        dt_l.extend([d_list[i] for i in np.nonzero(te)[0]])
        q_l.extend([q] * int(te.sum()))

    S_raw = np.concatenate(S_raw_l, axis=0)
    S_g = np.concatenate(S_g_l, axis=0)
    S_mix = np.concatenate([S_raw, S_g], axis=1)
    yt = np.array(yt_l)
    yc = np.array(yc_l)
    m26 = np.array([d.year == 2026 for d in dt_l])

    cmp_rows = [
        summary_dict("Raw 2B (1,280s)", S_raw, yt, yc, m26),
        summary_dict("Rank-Gauss PIT (1,280s)", S_g, yt, yc, m26),
        summary_dict("50/50 Mixture (2,560s)", S_mix, yt, yc, m26),
    ]
    for r in cmp_rows:
        print(" ", r, flush=True)

    # Cache full 12Q Mixture OOF parquet
    mu_m = S_mix.mean(axis=1)
    sd_m = S_mix.std(axis=1)
    p_pos_m = (S_mix > 0.0).mean(axis=1)
    p10, p25, p75, p90 = np.percentile(S_mix, [10, 25, 75, 90], axis=1)
    pit_m = (S_mix <= yt[:, None]).mean(axis=1)
    oof_df = pl.DataFrame({
        "date": dt_l, "qtr": q_l, "y_true": yt, "y_cal": yc,
        "mu": mu_m, "sd": sd_m, "p_pos": p_pos_m,
        "p_win": np.maximum(p_pos_m, 1.0 - p_pos_m),
        "z": mu_m / (sd_m + 1e-6),
        "p10": p10, "p25": p25, "p75": p75, "p90": p90,
        "pit": pit_m,
        "mu_raw": S_raw.mean(axis=1), "sd_raw": S_raw.std(axis=1),
        "mu_rg": S_g.mean(axis=1), "sd_rg": S_g.std(axis=1),
    }).sort("date")
    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    oof_df.write_parquet(OUT_PARQUET)

    # Daily-MTM MCX evaluation
    mj_base = sfm.load_mcx_1000_panel()
    mj = mj_base.join(oof_df.select(["date", "mu", "sd", "p_pos", "p_win", "z"]), on="date", how="inner").sort("date")
    cmm = {(r["ticker"], r["date"]): float(r["close_mid"]) for r in mj_base.iter_rows(named=True) if r["close_mid"] is not None and np.isfinite(r["close_mid"])}
    tds = sorted(mj_base["date"].unique().to_list())
    sgn = lambda v: 1 if (v is not None and np.isfinite(v) and v > 0) else (-1 if (v is not None and np.isfinite(v) and v < 0) else 0)

    rule_specs = [
        ("|μ|·P(win) ≥ 190", lambda r: sgn(r["mu"]) if abs(r["mu"]) * r["p_win"] >= 190 else 0),
        ("P≥0.70 (|μ|≥250)", lambda r: sgn(r["mu"]) if r["p_win"] >= 0.70 and abs(r["mu"]) >= 250 else 0),
        ("|μ|/√σ ≥ 11.5", lambda r: sgn(r["mu"]) if r["sd"] > 0 and abs(r["mu"]) / np.sqrt(r["sd"]) >= 11.5 else 0),
        ("P≥0.75 (|μ|≥250)", lambda r: sgn(r["mu"]) if r["p_win"] >= 0.75 and abs(r["mu"]) >= 250 else 0),
        ("|μ/σ|≥0.7 (|μ|≥250)", lambda r: sgn(r["mu"]) if abs(r["z"]) >= 0.7 and abs(r["mu"]) >= 250 else 0),
        ("P≥0.85 (|μ|≥250)", lambda r: sgn(r["mu"]) if r["p_win"] >= 0.85 and abs(r["mu"]) >= 250 else 0),
    ]
    rules_out = {}
    for lbl, fn in rule_specs:
        tr = p2b.extract_trades(mj, fn)
        rules_out[lbl] = p2b.build_daily_series(tr, cmm, tds)
        s = rules_out[lbl]["stats"]
        print(
            f"  {lbl:22s} | n={s['n_trades']:2d} Net={s['net_rs']:+9,.0f} DSh={s['daily_sharpe']:+.2f} "
            f"DD={s['max_dd_mtm_rs']:+8,.0f} WR={s['wr_pct']:4.1f}% PF={s['pf']:.2f} "
            f"t={s['t_stat']:+.2f} Q={s['pos_q']}/6 L6M={s['l6m_mtm_rs']:+8,.0f} L3M={s['l3m_mtm_rs']:+7,.0f} p={s['p_sign']:.4f}",
            flush=True,
        )

    last_d = tds[-1]
    payload = {
        "generated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M IST"),
        "forecast": cmp_rows[2],
        "comparison": cmp_rows,
        "l6m_start": (last_d - dt.timedelta(days=182)).isoformat(),
        "l3m_start": (last_d - dt.timedelta(days=91)).isoformat(),
        "rules": rules_out,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    OUT_HTML.write_text(render_html(payload), encoding="utf-8")
    print(f"\nSaved {OUT_PARQUET}, {OUT_JSON}, {OUT_HTML} ({time.time()-t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
