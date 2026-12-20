#!/usr/bin/env python3
"""Generate exact daily-MTM PnL curve & interactive HTML dashboard for:
   Stage 2B Champion — XGB + 10-seed JAX MLP -> 10-seed Student-t(df=5) Residual CFM
   (53f + Lean4 prevruns, z = [y_xgb, y_nn, dis, vol14, d15_cap_frac], 10:00 IST -> Close(t+1)).

Saves:
  - data/mcx/stage2b_10s_oof.parquet (cached OOF predictions + quantiles, incl. real y_cal)
  - data/mcx/stage2b_10s_daily_mtm.json (exact daily-MTM series + trade logs)
  - reports/stage2b_10seed_pnl_curve.html (interactive pure-SVG dashboard, zero external deps)

Polars + NumPy + JAX + XGBoost + SciPy ONLY (NO pandas).
"""

from __future__ import annotations

import datetime as dt
import json
import sys
import time
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import polars as pl
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import intraday_regime_research as irr
import iterate_stage2b as i2b
import strategy_02_flow_matching as sfm
import strategy_02_residual_cfm as src
import strategy_02_xgb_nn_then_cfm as s2b
import stress_test_s2v2_and_3m as st
import test_full_prevruns_weather as tfw
import walkforward_3m_all as wf3

IEX_DIR = ROOT / "data" / "iex"
OUT_PARQUET = ROOT / "data" / "mcx" / "stage2b_10s_oof.parquet"
OUT_JSON = ROOT / "data" / "mcx" / "stage2b_10s_daily_mtm.json"
OUT_HTML = ROOT / "reports" / "stage2b_10seed_pnl_curve.html"
LOT_MWH = 50.0


def extract_trades(mj: pl.DataFrame, mask_fn) -> list[dict]:
    trades: list[dict] = []
    lx = dt.date(1900, 1, 1)
    for r in mj.sort("date").iter_rows(named=True):
        if not r["in_deliv"] or r["date"] <= lx or r["d_p1"] is None:
            continue
        side = mask_fn(r)
        if side == 0:
            continue
        vals = [r["b10"], r["a10"], r["p1_cb"], r["p1_ca"]]
        if not all(v is not None and np.isfinite(v) for v in vals):
            continue
        ep = float(r["a10"] if side > 0 else r["b10"])
        xp = float(r["p1_cb"] if side > 0 else r["p1_ca"])
        fee = float(st.spr.exact_rt_fee_rs(ep if side > 0 else xp, xp if side > 0 else ep))
        pnl = side * (xp - ep) * LOT_MWH - fee
        trades.append({
            "entry_date": r["date"],
            "exit_date": r["d_p1"],
            "ticker": r["ticker"],
            "side": int(side),
            "entry_px": ep,
            "exit_px": xp,
            "fee": round(fee, 2),
            "pnl": round(pnl, 2),
            "mu": round(float(r["mu"]), 1),
            "sd": round(float(r["sd"]), 1),
            "p_win": round(float(r["p_win"]), 4),
            "z": round(float(r["z"]), 3),
            "qtr": wf3.qtr_label(r["date"]),
        })
        lx = r["d_p1"]
    return trades


def build_daily_series(
    trades: list[dict],
    close_mid_map: dict[tuple[str, dt.date], float],
    trading_dates: list[dt.date],
) -> dict:
    dmap = wf3.trades_to_daily_mtm_any(trades, close_mid_map, trading_dates)
    daily_vals = np.array([float(dmap.get(d, 0.0)) for d in trading_dates], dtype=np.float64)
    cum_vals = np.cumsum(daily_vals)
    peaks = np.maximum.accumulate(np.maximum(0.0, cum_vals))
    dd_vals = cum_vals - peaks

    # Annotate dates with trade entry/exit tags for hover tooltip
    ev_map: dict[dt.date, list[str]] = {}
    for tr in trades:
        dir_lbl = "LONG" if tr["side"] > 0 else "SHORT"
        ev_map.setdefault(tr["entry_date"], []).append(
            f"IN {dir_lbl} @ ₹{tr['entry_px']:.0f} (μ={tr['mu']:+.0f}, P={tr['p_win']*100:.0f}%)"
        )
        ev_map.setdefault(tr["exit_date"], []).append(
            f"OUT {dir_lbl} @ ₹{tr['exit_px']:.0f} (trade {'+' if tr['pnl']>=0 else ''}₹{tr['pnl']:,.0f})"
        )

    pnls = np.array([tr["pnl"] for tr in trades], dtype=np.float64)
    wins = pnls[pnls > 0]
    losses = -pnls[pnls <= 0]
    d_sd = float(np.std(daily_vals, ddof=1)) if len(daily_vals) > 1 else 0.0
    d_sh = float(np.mean(daily_vals) / d_sd * np.sqrt(252.0)) if d_sd > 0 else 0.0
    t_sd = float(np.std(pnls, ddof=1)) if len(pnls) > 1 else 0.0
    t_stat = float(np.mean(pnls) / (t_sd / np.sqrt(len(pnls)))) if t_sd > 0 else 0.0

    # Monthly PnL breakdown (daily MTM)
    m_totals: dict[str, float] = {}
    m_counts: dict[str, int] = {}
    for d, v in zip(trading_dates, daily_vals):
        mk = f"{d.year}-{d.month:02d}"
        m_totals[mk] = m_totals.get(mk, 0.0) + float(v)
    for tr in trades:
        mk = f"{tr['entry_date'].year}-{tr['entry_date'].month:02d}"
        m_counts[mk] = m_counts.get(mk, 0) + 1

    # Quarterly realized trade PnL
    qtrs = ["2025-Q3", "2025-Q4", "2026-Q1", "2026-Q2", "2026-Q3", "2026-Q4"]
    q_mtm = {q: 0.0 for q in qtrs}
    for d, v in zip(trading_dates, daily_vals):
        ql = wf3.qtr_label(d)
        if ql in q_mtm:
            q_mtm[ql] += float(v)

    last_d = trading_dates[-1]
    d_l6m = last_d - dt.timedelta(days=182)
    d_l3m = last_d - dt.timedelta(days=91)
    l6m_mtm = float(sum(v for d, v in zip(trading_dates, daily_vals) if d > d_l6m))
    l3m_mtm = float(sum(v for d, v in zip(trading_dates, daily_vals) if d > d_l3m))
    active_days = int(np.sum(np.abs(daily_vals) > 0))
    calmar = float(cum_vals[-1] / abs(dd_vals.min())) if dd_vals.min() < 0 else 0.0

    # Rolling 63-trading-day (~3m) Sharpe
    roll_sh: list[float | None] = []
    win = 63
    for i in range(len(daily_vals)):
        if i + 1 < win:
            roll_sh.append(None)
        else:
            sl = daily_vals[i + 1 - win : i + 1]
            sd_w = float(np.std(sl, ddof=1))
            roll_sh.append(round(float(np.mean(sl) / sd_w * np.sqrt(252.0)), 2) if sd_w > 1e-9 else 0.0)

    return {
        "stats": {
            "n_trades": int(len(trades)),
            "n_days": int(len(trading_dates)),
            "active_days": active_days,
            "net_rs": round(float(cum_vals[-1]), 0),
            "avg_trade_rs": round(float(np.mean(pnls)), 0) if len(pnls) else 0.0,
            "wr_pct": round(float(np.mean(pnls > 0) * 100.0), 1) if len(pnls) else 0.0,
            "pf": round(float(wins.sum() / (losses.sum() + 1e-9)), 2) if len(losses) else 99.0,
            "t_stat": round(t_stat, 2),
            "daily_sharpe": round(d_sh, 2),
            "max_dd_mtm_rs": round(float(dd_vals.min()), 0),
            "calmar": round(calmar, 2),
            "pos_q": int(sum(1 for q in qtrs if q_mtm[q] > 0)),
            "l6m_mtm_rs": round(l6m_mtm, 0),
            "l3m_mtm_rs": round(l3m_mtm, 0),
            "best_day_rs": round(float(daily_vals.max()), 0),
            "worst_day_rs": round(float(daily_vals.min()), 0),
            "p_sign": float(src.jax_perm_p(pnls)),
        },
        "series": [
            {
                "d": d.isoformat(),
                "pnl": round(float(v), 0),
                "cum": round(float(c), 0),
                "dd": round(float(dd), 0),
                "rsh": rs,
                "ev": " | ".join(ev_map.get(d, [])),
            }
            for d, v, c, dd, rs in zip(trading_dates, daily_vals, cum_vals, dd_vals, roll_sh)
        ],
        "monthly": [
            {"m": mk, "pnl": round(m_totals[mk], 0), "n": m_counts.get(mk, 0)}
            for mk in sorted(m_totals.keys())
        ],
        "quarterly": [{"q": q, "pnl": round(q_mtm[q], 0)} for q in qtrs],
        "trades": [
            {
                "ed": tr["entry_date"].isoformat(),
                "xd": tr["exit_date"].isoformat(),
                "tkr": tr["ticker"],
                "side": "LONG" if tr["side"] > 0 else "SHORT",
                "ep": tr["entry_px"],
                "xp": tr["exit_px"],
                "pnl": tr["pnl"],
                "mu": tr["mu"],
                "sd": tr["sd"],
                "p_win": tr["p_win"],
                "z": tr["z"],
            }
            for tr in trades
        ],
    }


def render_html(payload: dict) -> str:
    data_json = json.dumps(payload, separators=(",", ":"))
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MCX ELECDMBL — Stage 2B (10s-MLP + 10s-CFM Student-t) Daily PnL Curve</title>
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
  .sub {{ color:var(--muted); font-size:12.5px; margin:5px 0 18px; }}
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
  .meta {{ font-size:12px; color:var(--muted); display:flex; flex-wrap:wrap; gap:14px; margin-bottom:14px; }}
  .meta b {{ color:var(--text); }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Stage 2B Champion — Daily Mark-to-Market PnL Curve (<code>ELECDMBL</code>)</h1>
  <div class="sub">
    <code>XGB + 10-seed JAX MLP</code> &rarr; <code>10-seed Student-t(df=5) Residual CFM</code> &middot; <code>53f</code> (+ Lean4 <code>prevruns</code>) &middot; Entry <code>10:00 IST</code> &rarr; Exit <code>Close(t+1)</code> &middot; Real L1 Bid/Ask &amp; exact MCX fees &middot; 1 lot = 50 MWh &middot; Generated {payload["generated_at"]}
  </div>
  <div class="meta" id="meta"></div>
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
    <div class="desc">Each bar is one MCX trading day&rsquo;s mark-to-market change (best/worst day highlighted in KPI cards).</div>
    <svg id="barSvg" viewBox="0 0 1280 165"></svg>
  </div>

  <div class="grid2">
    <div class="card">
      <h2>Monthly Daily-MTM PnL (₹)</h2>
      <div class="desc">Includes every calendar month from <code>2025-07</code> through live <code>2026-12</code> (to <code>2026-12-18</code>).</div>
      <svg id="monSvg" viewBox="0 0 620 245"></svg>
    </div>
    <div class="card">
      <h2>Quarterly MTM PnL &amp; Rolling 63-Day Sharpe</h2>
      <div class="desc">Consistency across all 6 quarters (<code>2025-Q3 &rarr; 2026-Q4</code>) + rolling ~3-month annualized Sharpe.</div>
      <svg id="qtrSvg" viewBox="0 0 620 115"></svg>
      <svg id="rshSvg" viewBox="0 0 620 130"></svg>
    </div>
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

const fm = D.forecast;
document.getElementById('meta').innerHTML =
  `<span>12Q Walk-Forward (<code>2024-Q1→2026-Q4</code>): <b>R²=${{fm.r2>=0?'+':''}}${{fm.r2.toFixed(3)}}</b></span>` +
  `<span>MAE: <b>₹${{fm.mae.toFixed(1)}}</b></span>` +
  `<span>Dir Acc: <b>${{fm.dir.toFixed(1)}}%</b></span>` +
  `<span>2026 ex-cal <code>res_R²</code>: <b>+${{fm.r2_26.toFixed(3)}}</b></span>` +
  `<span>Stage-1 <code>XGB+NN</code> 26rR²: <b>+${{D.stage1.xgb_nn_r2_26.toFixed(3)}}</b></span>` +
  `<span>CRPS: <b>₹${{fm.crps.toFixed(1)}}</b></span>` +
  `<span>80%/50% cov: <b>${{fm.c80.toFixed(1)}}% / ${{fm.c50.toFixed(1)}}%</b></span>` +
  `<span>ρ(σ,|e|): <b>+${{fm.rho.toFixed(3)}}</b></span>`;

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

  // Shaded L6M / L3M zones
  const i6 = ser.findIndex(r => r.d >= D.l6m_start);
  const i3 = ser.findIndex(r => r.d >= D.l3m_start);
  let g = '';
  if (i6 >= 0) g += `<rect x="${{x(i6)}}" y="${{pt}}" width="${{W-pr-x(i6)}}" height="${{H-pt-pb}}" fill="#58a6ff" fill-opacity="0.06"/>` +
                    `<text x="${{x(i6)+6}}" y="${{pt+13}}" fill="#58a6ff" font-size="10.5">Last 6M</text>`;
  if (i3 >= 0) g += `<rect x="${{x(i3)}}" y="${{pt}}" width="${{W-pr-x(i3)}}" height="${{H-pt-pb}}" fill="#2ee59d" fill-opacity="0.07"/>` +
                    `<text x="${{x(i3)+6}}" y="${{pt+13}}" fill="#2ee59d" font-size="10.5">Last 3M</text>`;

  // Grid Y
  for (let k=0;k<=5;k++) {{
    const gv = mn + k*(mx-mn)/5;
    g += `<line x1="${{pl}}" y1="${{y(gv)}}" x2="${{W-pr}}" y2="${{y(gv)}}" stroke="#1c2634"/>`;
    g += `<text x="${{pl-8}}" y="${{y(gv)+3}}" fill="#8b9ab0" font-size="10.5" text-anchor="end">${{fmtK(gv)}}</text>`;
  }}
  g += `<line x1="${{pl}}" y1="${{y(0)}}" x2="${{W-pr}}" y2="${{y(0)}}" stroke="#3a4a60" stroke-dasharray="3,3"/>`;

  // X ticks (every ~2 months / month starts)
  let lastM = '';
  ser.forEach((r,i) => {{
    const mk = r.d.slice(0,7);
    if (mk !== lastM) {{
      lastM = mk;
      if (i % 1 === 0 && (mk.endsWith('01') || mk.endsWith('03') || mk.endsWith('05') || mk.endsWith('07') || mk.endsWith('09') || mk.endsWith('11') || i===0)) {{
        g += `<line x1="${{x(i)}}" y1="${{pt}}" x2="${{x(i)}}" y2="${{H-pb}}" stroke="#151d29"/>`;
        g += `<text x="${{x(i)}}" y="${{H-10}}" fill="#8b9ab0" font-size="10" text-anchor="middle">${{mk}}</text>`;
      }}
    }}
  }});

  // Area + Line
  const pts = ser.map((r,i) => `${{x(i).toFixed(1)}},${{y(r.cum).toFixed(1)}}`).join(' ');
  const area = `${{x(0).toFixed(1)}},${{y(0).toFixed(1)}} ${{pts}} ${{x(n-1).toFixed(1)}},${{y(0).toFixed(1)}}`;
  g += `<defs><linearGradient id="eqGrad" x1="0" x2="0" y1="0" y2="1"><stop offset="0%" stop-color="#2ee59d" stop-opacity="0.28"/><stop offset="100%" stop-color="#2ee59d" stop-opacity="0.01"/></linearGradient></defs>`;
  g += `<polygon points="${{area}}" fill="url(#eqGrad)"/>`;
  g += `<polyline fill="none" stroke="#2ee59d" stroke-width="2.2" points="${{pts}}"/>`;

  // Mark trade entry points subtly
  ser.forEach((r,i) => {{
    if (r.ev && r.ev.includes('OUT ')) {{
      const col = r.pnl >= 0 ? '#2ee59d' : '#ff5d6c';
      g += `<circle cx="${{x(i).toFixed(1)}}" cy="${{y(r.cum).toFixed(1)}}" r="2.6" fill="${{col}}" stroke="#0b0f14" stroke-width="0.8"/>`;
    }}
  }});

  // End label
  const last = ser[n-1];
  g += `<circle cx="${{x(n-1)}}" cy="${{y(last.cum)}}" r="4" fill="#2ee59d"/>`;
  g += `<text x="${{W-pr-2}}" y="${{y(last.cum)-10}}" fill="#2ee59d" font-size="11.5" font-weight="700" text-anchor="end">${{fmtRs(last.cum)}}</text>`;

  // Hover crosshair overlay
  g += `<line id="eqLine" x1="0" y1="${{pt}}" x2="0" y2="${{H-pb}}" stroke="#8b9ab0" stroke-dasharray="3,3" style="display:none"/>`;
  g += `<rect id="eqHit" x="${{pl}}" y="${{pt}}" width="${{W-pl-pr}}" height="${{H-pt-pb}}" fill="transparent"/>`;
  const eqSvg = document.getElementById('eqSvg');
  eqSvg.innerHTML = g;

  // Drawdown panel
  const DH=140, dpt=14, dpb=26;
  const dds = ser.map(r=>r.dd);
  const dmin = Math.min(-5000, ...dds)*1.12;
  const dy = v => dpt + (1-(v-dmin)/(0-dmin))*(DH-dpt-dpb);
  let dg = '';
  for (let k=0;k<=3;k++) {{
    const gv = dmin + k*(0-dmin)/3;
    dg += `<line x1="${{pl}}" y1="${{dy(gv)}}" x2="${{W-pr}}" y2="${{dy(gv)}}" stroke="#1c2634"/>`;
    dg += `<text x="${{pl-8}}" y="${{dy(gv)+3}}" fill="#8b9ab0" font-size="10" text-anchor="end">${{fmtK(gv)}}</text>`;
  }}
  const dpts = ser.map((r,i) => `${{x(i).toFixed(1)}},${{dy(r.dd).toFixed(1)}}`).join(' ');
  const darea = `${{x(0).toFixed(1)}},${{dy(0).toFixed(1)}} ${{dpts}} ${{x(n-1).toFixed(1)}},${{dy(0).toFixed(1)}}`;
  dg += `<polygon points="${{darea}}" fill="#ff5d6c" fill-opacity="0.22"/>`;
  dg += `<polyline fill="none" stroke="#ff5d6c" stroke-width="1.6" points="${{dpts}}"/>`;
  dg += `<text x="${{pl+6}}" y="${{dpt+11}}" fill="#ff5d6c" font-size="10.5">Drawdown (Max: ${{fmtRs(Math.min(...dds))}})</text>`;
  dg += `<line id="ddLine" x1="0" y1="${{dpt}}" x2="0" y2="${{DH-dpb}}" stroke="#8b9ab0" stroke-dasharray="3,3" style="display:none"/>`;
  dg += `<rect id="ddHit" x="${{pl}}" y="${{dpt}}" width="${{W-pl-pr}}" height="${{DH-dpt-dpb}}" fill="transparent"/>`;
  const ddSvg = document.getElementById('ddSvg');
  ddSvg.innerHTML = dg;

  const wireHover = (svg, hitId) => {{
    const hit = svg.querySelector('#'+hitId);
    const l1 = eqSvg.querySelector('#eqLine'), l2 = ddSvg.querySelector('#ddLine');
    hit.onmousemove = e => {{
      const rect = svg.getBoundingClientRect();
      const sx = (e.clientX - rect.left) / rect.width * W;
      let idx = Math.round((sx - pl) / (W-pl-pr) * (n-1));
      idx = Math.max(0, Math.min(n-1, idx));
      const r = ser[idx];
      const cx = x(idx);
      l1.setAttribute('x1', cx); l1.setAttribute('x2', cx); l1.style.display='block';
      l2.setAttribute('x1', cx); l2.setAttribute('x2', cx); l2.style.display='block';
      const evHtml = r.ev ? `<br><span style="color:#f5b942">${{r.ev}}</span>` : '';
      showTip(e, `<b>${{r.d}}</b><br>Cum MTM: <b class="${{r.cum>=0?'pos':'neg'}}">${{fmtRs(r.cum)}}</b><br>Day PnL: <b class="${{r.pnl>0?'pos':(r.pnl<0?'neg':'')}}">${{fmtRs(r.pnl)}}</b><br>Drawdown: <span class="neg">${{fmtRs(r.dd)}}</span>${{r.rsh!==null?` · Roll63d Sh: <b>${{r.rsh.toFixed(2)}}</b>`:''}}${{evHtml}}`);
    }};
    hit.onmouseleave = () => {{ l1.style.display='none'; l2.style.display='none'; hideTip(); }};
  }};
  wireHover(eqSvg, 'eqHit');
  wireHover(ddSvg, 'ddHit');
}}

function drawDailyBars(ser) {{
  const W=1280, H=165, pl=70, pr=22, pt=16, pb=26;
  const n=ser.length, vals=ser.map(r=>r.pnl);
  const mn=Math.min(-1000,...vals)*1.12, mx=Math.max(1000,...vals)*1.12;
  const bw=(W-pl-pr)/n, y = v => pt + (1-(v-mn)/(mx-mn))*(H-pt-pb);
  let g='';
  for (let k=0;k<=4;k++) {{
    const gv = mn + k*(mx-mn)/4;
    g += `<line x1="${{pl}}" y1="${{y(gv)}}" x2="${{W-pr}}" y2="${{y(gv)}}" stroke="#1c2634"/>`;
    g += `<text x="${{pl-8}}" y="${{y(gv)+3}}" fill="#8b9ab0" font-size="10" text-anchor="end">${{fmtK(gv)}}</text>`;
  }}
  g += `<line x1="${{pl}}" y1="${{y(0)}}" x2="${{W-pr}}" y2="${{y(0)}}" stroke="#3a4a60"/>`;
  ser.forEach((r,i) => {{
    if (Math.abs(r.pnl) < 0.5) return;
    const bx = pl + i*bw, bh = Math.max(1.5, Math.abs(y(r.pnl)-y(0)));
    const by = r.pnl >= 0 ? y(r.pnl) : y(0);
    const col = r.pnl >= 0 ? '#2ee59d' : '#ff5d6c';
    g += `<rect x="${{bx.toFixed(1)}}" y="${{by.toFixed(1)}}" width="${{Math.max(1.8, bw*0.82).toFixed(1)}}" height="${{bh.toFixed(1)}}" fill="${{col}}" fill-opacity="0.85" onmousemove="showTip(event,'<b>${{r.d}}</b><br>Day MTM: <b class=${{r.pnl>=0?'pos':'neg'}}>${{fmtRs(r.pnl)}}</b><br>${{r.ev||''}}')" onmouseleave="hideTip()"/>`;
  }});
  document.getElementById('barSvg').innerHTML = g;
}}

function drawSmallBars(id, rows, keyLbl, H, showN) {{
  const W=620, pl=52, pr=12, pt=22, pb=34;
  const vals = rows.map(r=>r.pnl);
  const mn = Math.min(0,...vals)*1.22, mx = Math.max(5000,...vals)*1.22;
  const bw = (W-pl-pr)/rows.length, y = v => pt + (1-(v-mn)/(mx-mn))*(H-pt-pb);
  let g = `<line x1="${{pl}}" y1="${{y(0)}}" x2="${{W-pr}}" y2="${{y(0)}}" stroke="#3a4a60"/>`;
  for (let k=0;k<=3;k++) {{
    const gv = mn + k*(mx-mn)/3;
    g += `<line x1="${{pl}}" y1="${{y(gv)}}" x2="${{W-pr}}" y2="${{y(gv)}}" stroke="#1c2634"/>`;
    g += `<text x="${{pl-6}}" y="${{y(gv)+3}}" fill="#8b9ab0" font-size="9.5" text-anchor="end">${{fmtK(gv)}}</text>`;
  }}
  rows.forEach((r,i) => {{
    const bx = pl+i*bw+bw*0.14, w = bw*0.72, bh = Math.max(2, Math.abs(y(r.pnl)-y(0)));
    const by = r.pnl>=0 ? y(r.pnl) : y(0), col = r.pnl>=0 ? '#2ee59d' : '#ff5d6c';
    const lbl = r[keyLbl];
    const shortLbl = lbl.length===7 ? lbl.slice(2) : lbl;
    g += `<rect x="${{bx}}" y="${{by}}" width="${{w}}" height="${{bh}}" rx="2.5" fill="${{col}}" fill-opacity="0.82" onmousemove="showTip(event,'<b>${{lbl}}</b><br>PnL: <b>${{fmtRs(r.pnl)}}</b>${{showN?` · ${{r.n}} trades`:''}}')" onmouseleave="hideTip()"/>`;
    if (rows.length <= 10 || Math.abs(r.pnl) >= 15000) {{
      g += `<text x="${{bx+w/2}}" y="${{r.pnl>=0?by-5:by+bh+11}}" fill="#e6edf3" font-size="9" text-anchor="middle">${{fmtK(r.pnl)}}</text>`;
    }}
    g += `<text x="${{bx+w/2}}" y="${{H-12}}" fill="#8b9ab0" font-size="8.8" text-anchor="middle" transform="${{rows.length>12?`rotate(-35 ${{bx+w/2}} ${{H-12}})`:''}}">${{shortLbl}}</text>`;
  }});
  document.getElementById(id).innerHTML = g;
}}

function drawRollSh(ser) {{
  const W=620, H=130, pl=52, pr=12, pt=16, pb=24;
  const valid = ser.map((r,i)=>({{i, v:r.rsh, d:r.d}})).filter(x=>x.v!==null);
  if (!valid.length) return;
  const vals = valid.map(x=>x.v), mn=Math.min(-1,...vals)*1.1, mx=Math.max(2,...vals)*1.1;
  const x = i => pl + (i/(ser.length-1))*(W-pl-pr);
  const y = v => pt + (1-(v-mn)/(mx-mn))*(H-pt-pb);
  let g = `<line x1="${{pl}}" y1="${{y(0)}}" x2="${{W-pr}}" y2="${{y(0)}}" stroke="#3a4a60" stroke-dasharray="3,3"/>`;
  [0,2,4].forEach(gv => {{ if (gv>=mn && gv<=mx) g += `<text x="${{pl-6}}" y="${{y(gv)+3}}" fill="#8b9ab0" font-size="9.5" text-anchor="end">${{gv}}</text>`; }});
  const pts = valid.map(p=>`${{x(p.i).toFixed(1)}},${{y(p.v).toFixed(1)}}`).join(' ');
  g += `<polyline fill="none" stroke="#58a6ff" stroke-width="1.8" points="${{pts}}"/>`;
  g += `<text x="${{pl+6}}" y="${{pt+10}}" fill="#58a6ff" font-size="10">Rolling 63d Sharpe (latest: ${{valid[valid.length-1].v.toFixed(2)}})</text>`;
  document.getElementById('rshSvg').innerHTML = g;
}}

function renderTrades(trades) {{
  let h = '<thead><tr><th>#</th><th>Entry</th><th>Exit</th><th>Contract</th><th>Side</th><th>Entry ₹</th><th>Exit ₹</th><th>Net PnL ₹</th><th>μ / σ</th><th>P(win)</th><th>μ/σ</th></tr></thead><tbody>';
  trades.slice().reverse().forEach((t, idx) => {{
    const no = trades.length - idx;
    const bc = t.side==='LONG' ? 'b-long' : 'b-short';
    h += `<tr><td>${{no}}</td><td>${{t.ed}}</td><td>${{t.xd}}</td><td><code>${{t.tkr}}</code></td>` +
         `<td><span class="badge ${{bc}}">${{t.side}}</span></td>` +
         `<td>${{t.ep.toFixed(0)}}</td><td>${{t.xp.toFixed(0)}}</td>` +
         `<td class="${{t.pnl>=0?'pos':'neg'}}"><b>${{fmtRs(t.pnl)}}</b></td>` +
         `<td class="muted">${{t.mu>=0?'+':''}}${{t.mu.toFixed(0)}} / ${{t.sd.toFixed(0)}}</td>` +
         `<td>${{(t.p_win*100).toFixed(1)}}%</td><td>${{t.z>=0?'+':''}}${{t.z.toFixed(2)}}</td></tr>`;
  }});
  document.getElementById('trTbl').innerHTML = h + '</tbody>';
}}

function render() {{
  const r = D.rules[cur];
  renderKpis(r.stats);
  drawEquityAndDD(r.series);
  drawDailyBars(r.series);
  drawSmallBars('monSvg', r.monthly, 'm', 245, true);
  drawSmallBars('qtrSvg', r.quarterly, 'q', 115, false);
  drawRollSh(r.series);
  renderTrades(r.trades);
}}
render();
</script>
</body>
</html>
"""


def main() -> int:
    t0 = time.time()
    print("Building Stage-1 OOF (XGB + 10-seed JAX MLP, real y_cal)...", flush=True)
    wx = tfw.load_psp_weighted_wx()
    dam15 = irr.normalize_15min(pl.read_parquet(IEX_DIR / "dam_15min.parquet"))
    rtm15 = irr.normalize_15min(pl.read_parquet(IEX_DIR / "rtm_15min.parquet"))
    dam_d = pl.read_parquet(IEX_DIR / "dam_daily.parquet").sort("date")
    rtm_d = pl.read_parquet(IEX_DIR / "rtm_daily.parquet").sort("date")
    gdam_d = pl.read_parquet(IEX_DIR / "gdam_daily.parquet").sort("date")
    df_s2, groups, _ = irr.build_subday_feature_table(dam15, rtm15, dam_d, rtm_d, gdam_d)
    rc = rtm15.filter(pl.col("block_idx") <= 35).group_by("date").agg(
        pl.col("is_cong").sum().cast(pl.Float64).alias("rtm_t_cong_00_09")
    )
    df_j = df_s2.join(rc, on="date", how="left").join(wx, on="date", how="left").sort("date").with_columns(
        pl.col("dam_chg_1d").rolling_std(window_size=14, min_samples=5).fill_null(500.0).alias("vol14_ddam"),
    )
    cols = groups["F3+RTMprev_eve_late"] + [
        "rtm_t_spd_00_09", "rtm_t_night_spd", "rtm_t_morn_spd", "rtm_t_cong_00_09",
        "df_cdd24_d1", "df_hdd18_d1", "df_wind_d1", "wx_t2m_rev17",
    ]
    cal_cols = groups["F0_cal"]
    for c in cols + ["d15_cap_frac"]:
        df_j = df_j.with_columns(pl.col(c).fill_null(0.0).fill_nan(0.0))

    X_all = df_j.select(cols).to_numpy().astype(np.float64)
    X_cal = df_j.select(cal_cols).to_numpy().astype(np.float64)
    y_all = df_j["target_delta_dam"].to_numpy().astype(np.float64)
    dates = df_j["date"].to_list()
    qtrs = np.array([wf3.qtr_label(d) for d in dates])
    d_ord = np.array([d.toordinal() for d in dates], dtype=np.float64)
    reg_step, reg_val = s2b.make_reg_step(wd=1e-2, x_noise=0.08)

    s1_rows = []
    for qi, q in enumerate(sorted(set(q for q in qtrs if q >= "2023-Q1"))):
        qs, _ = wf3.qtr_bounds(q)
        tr = d_ord < qs.toordinal()
        te = qtrs == q
        if tr.sum() < 180 or te.sum() == 0:
            continue
        age = d_ord[tr].max() - d_ord[tr]
        w_ew = np.exp(-np.log(2.0) * age / 365.0)
        pc = np.asarray(irr.ridge_ew_predict(jnp.asarray(X_cal[tr]), jnp.asarray(y_all[tr]), jnp.asarray(w_ew), jnp.asarray(X_cal[te]), 30.0))
        px = st.fit_predict_xgb(X_all[tr].astype(np.float32), y_all[tr].astype(np.float32), w_ew.astype(np.float32), X_all[te].astype(np.float32))
        pn = s2b.fit_predict_nn_reg(X_all[tr], y_all[tr], w_ew, X_all[te], reg_step, reg_val, seed=31 + qi, n_ens=10, n_steps=500)
        for j, i in enumerate(np.nonzero(te)[0]):
            s1_rows.append({
                "date": dates[i], "qtr": q, "y_true": float(y_all[i]),
                "y_cal": float(pc[j]), "y_xgb": float(px[j]), "y_nn": float(pn[j]),
                "y_xn": 0.5 * (float(px[j]) + float(pn[j])),
                "dis": abs(float(px[j]) - float(pn[j])),
                "vol14": float(df_j["vol14_ddam"][int(i)]),
                "d15_cap_frac": float(df_j["d15_cap_frac"][int(i)]),
            })
    s1 = pl.DataFrame(s1_rows).sort("date")

    sub = s1.filter(pl.col("qtr") >= "2024-Q1")
    yt_s, yc_s = sub["y_true"].to_numpy(), sub["y_cal"].to_numpy()
    m26 = np.array([d.year == 2026 for d in sub["date"].to_list()])

    def r2_fn(yp, mask=None):
        a, b = (yt_s[mask], yp[mask]) if mask is not None else (yt_s, yp)
        return float(1.0 - np.sum((a - b) ** 2) / (np.sum((a - a.mean()) ** 2) + 1e-9))

    def rr2_fn(yp, mask=None):
        ry, rp = yt_s - yc_s, yp - yc_s
        if mask is not None:
            ry, rp = ry[mask], rp[mask]
        return float(1.0 - np.sum((ry - rp) ** 2) / (np.sum((ry - ry.mean()) ** 2) + 1e-9))

    s1_metrics = {
        "xgb_r2": round(r2_fn(sub["y_xgb"].to_numpy()), 3),
        "nn_r2": round(r2_fn(sub["y_nn"].to_numpy()), 3),
        "xgb_nn_r2": round(r2_fn(sub["y_xn"].to_numpy()), 3),
        "xgb_r2_26": round(rr2_fn(sub["y_xgb"].to_numpy(), m26), 3),
        "nn_r2_26": round(rr2_fn(sub["y_nn"].to_numpy(), m26), 3),
        "xgb_nn_r2_26": round(rr2_fn(sub["y_xn"].to_numpy(), m26), 3),
    }
    print(f"Stage 1 (10s-MLP): {s1_metrics} [{time.time()-t0:.1f}s]", flush=True)

    cfm_step, cfm_val = sfm.make_train_step(wd=3e-3, x_noise=0.03)
    mj_base = sfm.load_mcx_1000_panel()
    fm, _, mj = i2b.eval_variant(
        "2B 10s-MLP + 10s-CFM Student-t(df=5)",
        s1,
        ["y_xgb", "y_nn", "dis", "vol14", "d15_cap_frac"],
        mj_base,
        cfm_step,
        cfm_val,
        seed_off=501,
        heavy_df=5.0,
    )
    print(f"Stage 2B (10s-MLP + 10s-CFM Student-t df=5): {fm}", flush=True)

    # Save cached OOF predictions joined with Stage 1
    oof_save = s1.join(
        mj.select(["date", "mu", "sd", "p_pos", "p_win", "p10", "p25", "p75", "p90", "z"]),
        on="date",
        how="left",
    )
    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    oof_save.write_parquet(OUT_PARQUET)

    # Build close_mid_map & full MCX trading calendar
    close_mid_map: dict[tuple[str, dt.date], float] = {}
    for r in mj_base.iter_rows(named=True):
        cm = r["close_mid"]
        if cm is not None and np.isfinite(cm):
            close_mid_map[(r["ticker"], r["date"])] = float(cm)
    trading_dates = sorted(mj_base["date"].unique().to_list())

    sgn = lambda v: 1 if (v is not None and np.isfinite(v) and v > 0) else (-1 if (v is not None and np.isfinite(v) and v < 0) else 0)
    rule_specs = [
        ("P≥0.70 (|μ|≥250)", lambda r: sgn(r["mu"]) if r["p_win"] >= 0.70 and abs(r["mu"]) >= 250 else 0),
        ("P≥0.75 (|μ|≥250)", lambda r: sgn(r["mu"]) if r["p_win"] >= 0.75 and abs(r["mu"]) >= 250 else 0),
        ("|μ/σ|≥0.7 (|μ|≥250)", lambda r: sgn(r["mu"]) if abs(r["z"]) >= 0.7 and abs(r["mu"]) >= 250 else 0),
        ("P≥0.85 (|μ|≥250)", lambda r: sgn(r["mu"]) if r["p_win"] >= 0.85 and abs(r["mu"]) >= 250 else 0),
        ("|μ/σ|≥0.8 (|μ|≥250)", lambda r: sgn(r["mu"]) if abs(r["z"]) >= 0.8 and abs(r["mu"]) >= 250 else 0),
    ]
    rules_out = {}
    for lbl, fn in rule_specs:
        tr = extract_trades(mj, fn)
        rules_out[lbl] = build_daily_series(tr, close_mid_map, trading_dates)
        s = rules_out[lbl]["stats"]
        print(
            f"  {lbl:22s} | n={s['n_trades']:2d} Net={s['net_rs']:+9,.0f} D-Sh={s['daily_sharpe']:+.2f} "
            f"DD={s['max_dd_mtm_rs']:+8,.0f} WR={s['wr_pct']:4.1f}% PF={s['pf']:.2f} "
            f"t={s['t_stat']:+.2f} L6M={s['l6m_mtm_rs']:+8,.0f} L3M={s['l3m_mtm_rs']:+7,.0f} p={s['p_sign']:.4f}",
            flush=True,
        )

    last_d = trading_dates[-1]
    payload = {
        "generated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M IST"),
        "stage1": s1_metrics,
        "forecast": fm,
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
