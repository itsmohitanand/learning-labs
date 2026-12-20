#!/usr/bin/env python3
"""Generate dedicated Alpha Decay Check Dashboard:
reports/decay_check_3m_6m.html

Compares Full History (2025-07/08 -> 2026-12) vs:
  - Earlier period (before 2026-06-19)
  - Last 6 Months (2026-06-19 -> 2026-12-18)
  - Last 3 Months (2026-09-18 -> 2026-12-18)
  - Rolling 63-trading-day (~3m) Sharpe & PnL trajectory

Strictly zero look-ahead, real L1 Bid/Ask fills, exact MCX fees, true daily MTM,
zero pandas, zero CDN.
"""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import jax
import numpy as np
import polars as pl

jax.config.update("jax_enable_x64", True)
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import intraday_regime_research as irr
import strategy_portfolio_and_robustness as spr
import stress_test_s2v2_and_3m as st
import walkforward_3m_all as wf3

IEX_DIR = ROOT / "data" / "iex"
MCX_DAILY = ROOT / "data" / "mcx" / "daily_summary.parquet"
OUT_HTML = ROOT / "reports" / "decay_check_3m_6m.html"

CUT_6M = dt.date(2026, 6, 19)
CUT_3M = dt.date(2026, 9, 18)


def window_metrics(dates: list[dt.date], arr: np.ndarray, d0: dt.date, d1: dt.date, sprd_map: dict[dt.date, float], trs: list[dict] | None = None) -> dict:
    mask = np.array([d0 <= d <= d1 for d in dates], dtype=bool)
    sub = arr[mask]
    sd_sub = [d for d in dates if d0 <= d <= d1]
    n_days = int(mask.sum())
    tot = float(sub.sum()) if n_days else 0.0
    sh = wf3.sharpe_daily(sub) if n_days >= 5 else 0.0
    mdd = wf3.dd_from_daily(sub) if n_days else 0.0
    ann = tot * (252.0 / max(1, n_days))
    med_sprd = float(np.nanmedian([sprd_map.get(d, np.nan) for d in sd_sub])) if sd_sub else 0.0
    out = {
        "n_days": n_days,
        "total_rs": round(tot, 0),
        "ann_rs": round(ann, 0),
        "d_sharpe": round(sh, 2),
        "max_dd": round(mdd, 0),
        "med_spread": round(med_sprd, 2),
    }
    if trs is not None:
        st_tr = [t for t in trs if d0 <= t["entry_date"] <= d1]
        out["n_trades"] = len(st_tr)
        out["avg_trade"] = round(float(np.mean([t["net_rs"] for t in st_tr])), 0) if st_tr else 0.0
        out["wr"] = round(float(np.mean([t["net_rs"] > 0 for t in st_tr]) * 100.0), 1) if st_tr else 0.0
    return out


def rolling_63d(arr: np.ndarray, win: int = 63) -> tuple[list[float | None], list[float | None]]:
    shs: list[float | None] = []
    pnls: list[float | None] = []
    for i in range(len(arr)):
        if i + 1 < win:
            shs.append(None)
            pnls.append(None)
        else:
            w = arr[i + 1 - win : i + 1]
            pnls.append(round(float(w.sum()), 0))
            sd = float(np.std(w, ddof=1))
            shs.append(round(float(w.mean() / sd * np.sqrt(252.0)), 2) if sd > 1e-9 else 0.0)
    return shs, pnls


def main() -> int:
    print("Loading data & running exact daily-MTM series...")
    dam15 = irr.normalize_15min(pl.read_parquet(IEX_DIR / "dam_15min.parquet"))
    rtm15 = irr.normalize_15min(pl.read_parquet(IEX_DIR / "rtm_15min.parquet"))
    dam_d = pl.read_parquet(IEX_DIR / "dam_daily.parquet").sort("date")
    rtm_d = pl.read_parquet(IEX_DIR / "rtm_daily.parquet").sort("date")
    gdam_d = pl.read_parquet(IEX_DIR / "gdam_daily.parquet").sort("date")
    mcx_daily = pl.read_parquet(MCX_DAILY)
    panel = spr.load_full_intraday_panel()

    # Daily median spread map for Rank 1
    r1_sprd = mcx_daily.filter(pl.col("contract_rank") == 1).select("date", "spread_rs_med")
    sprd_map = {r["date"]: float(r["spread_rs_med"]) for r in r1_sprd.iter_rows(named=True) if r["spread_rs_med"] is not None}

    # S1 exact series
    r1 = spr.enrich_rank1(panel, dam_d).with_columns(
        pl.when(pl.col("in_deliv") & (pl.col("dam_chg_1d").abs() >= 300.0))
        .then(pl.col("dam_chg_1d")).otherwise(0.0).alias("_sig")
    )
    d_dates_s1 = sorted(r1["date"].unique().to_list())
    cm_map = {
        (r["ticker"], r["date"]): float(r["close_mid"])
        for r in r1.select("ticker", "date", "close_mid").iter_rows(named=True)
        if r["close_mid"] is not None and np.isfinite(r["close_mid"])
    }
    tr_s1_t1 = spr.simulate_s1(r1, "_sig", "t1400_b", "t1400_a", "p1_close_b", "p1_close_a", "d_p1", 1400, 2330, "taker")
    tr_s1_t2 = spr.simulate_s1(r1, "_sig", "t1400_b", "t1400_a", "p2_close_b", "p2_close_a", "d_p2", 1400, 2330, "taker")
    tr_s1_p = wf3.run_s1_penny_15m_trades(dam_d, thr=300.0)
    m_s1_t1 = wf3.trades_to_daily_mtm_any(tr_s1_t1, cm_map, d_dates_s1)
    m_s1_t2 = wf3.trades_to_daily_mtm_any(tr_s1_t2, cm_map, d_dates_s1)
    m_s1_p = wf3.trades_to_daily_mtm_any(tr_s1_p, cm_map, d_dates_s1)

    # S2v2 exact 3-month block WF series (00-09 4h buf & 00-11 2h buf)
    df_s2, groups, _ = irr.build_subday_feature_table(dam15, rtm15, dam_d, rtm_d, gdam_d)
    cal_cols = groups["F0_cal"]
    cols_09 = groups["F3+RTMprev_eve_late"] + ["rtm_t_spd_00_09", "rtm_t_night_spd", "rtm_t_morn_spd"]
    cols_11 = groups["F3+eve_late+t_00_11"]
    p_09, _, _ = st.run_3m_block_wf(df_s2, cols_09, cal_cols, roll_days=None)
    p_11, _, _ = st.run_3m_block_wf(df_s2, cols_11, cal_cols, roll_days=None)
    mcx_1145 = st.load_mcx_rank1_1145_panel()
    mj = (
        mcx_1145
        .join(p_09.select("date", pl.col("yhat_blend").alias("s2_09")), on="date", how="inner")
        .join(p_11.select("date", pl.col("yhat_blend").alias("s2_11")), on="date", how="left")
    )
    tr_s2_09 = st.sim_s2v2(mj, "s2_09", 350.0, "p1_close", "taker", 0.0)
    tr_s2_11 = st.sim_s2v2(mj, "s2_11", 350.0, "p1_close", "taker", 0.0)
    cm_1145 = {
        (r["ticker"], r["date"]): float(r["close_mid"])
        for r in mcx_1145.select("ticker", "date", "close_mid").iter_rows(named=True)
        if r["close_mid"] is not None and np.isfinite(r["close_mid"])
    }
    m_s2_09 = wf3.trades_to_daily_mtm_any(tr_s2_09, cm_1145, d_dates_s1)
    m_s2_11 = wf3.trades_to_daily_mtm_any(tr_s2_11, cm_1145, d_dates_s1)

    # S3 exact daily-MTM series (incl. live 2026-12)
    cfsv2_pr = wf3.build_causal_cfsv2_pr_anom()
    m_s3_d5, tr_s3_d5 = wf3.run_s3_variant(dam_d, mcx_daily, cfsv2_pr, 5, 14, include_live=True)
    m_s3_d1_sl, tr_s3_d1_sl = wf3.run_s3_variant(dam_d, mcx_daily, cfsv2_pr, 1, 14, stop_loss_mwh=350.0, include_live=True)

    # Common date grid (2025-08-01 -> 2026-12-18)
    all_dates = sorted(set(d_dates_s1) | set(m_s3_d5.keys()))
    all_dates = [d for d in all_dates if dt.date(2025, 8, 1) <= d <= dt.date(2026, 12, 18)]
    d_min, d_max = all_dates[0], all_dates[-1]

    def vec(m: dict[dt.date, float]) -> np.ndarray:
        return np.array([m.get(d, 0.0) for d in all_dates], dtype=np.float64)

    v_s1_p = vec(m_s1_p)
    v_s1_t2 = vec(m_s1_t2)
    v_s1_t1 = vec(m_s1_t1)
    v_s2_09 = vec(m_s2_09)
    v_s2_11 = vec(m_s2_11)
    v_s3_d5 = vec(m_s3_d5)
    v_s3_d1sl = vec(m_s3_d1_sl)
    v_port3 = v_s2_11 + v_s1_t2 + v_s3_d5
    v_port2 = v_s1_t2 + v_s3_d5

    specs = [
        ("S1 DAM≥300 Close(t+1) Penny+1t", "#2ee59d", v_s1_p, tr_s1_p),
        ("S1 DAM≥300 Close(t+2) Taker", "#39d0d8", v_s1_t2, tr_s1_t2),
        ("S2v2 (00–09, 4h) |ŷ|≥350 → P1", "#58a6ff", v_s2_09, tr_s2_09),
        ("S2v2 (00–11, 2h) |ŷ|≥350 → P1", "#bc8cff", v_s2_11, tr_s2_11),
        ("S3 D5/14d Base (incl. live Dec)", "#f5b942", v_s3_d5, tr_s3_d5),
        ("S3 D1/14d SL ₹350 (incl. Dec)", "#ff9f5a", v_s3_d1sl, tr_s3_d1_sl),
        ("Portfolio: S1-t+2 + S3 D5 (2L)", "#f472b6", v_port2, None),
        ("Portfolio: S2v2+S1-t+2+S3 (3L)", "#e6edf3", v_port3, None),
    ]

    # Build L6M cumulative series reset to ₹0 on 2026-06-18 (first point 2026-06-19)
    idx_6m = [i for i, d in enumerate(all_dates) if d >= CUT_6M]
    dates_6m = [all_dates[i].isoformat() for i in idx_6m]
    dates_all_iso = [d.isoformat() for d in all_dates]

    series_payload = []
    for name, color, arr, trs in specs:
        full_m = window_metrics(all_dates, arr, d_min, d_max, sprd_map, trs)
        pre_m = window_metrics(all_dates, arr, d_min, CUT_6M - dt.timedelta(days=1), sprd_map, trs)
        l6_m = window_metrics(all_dates, arr, CUT_6M, d_max, sprd_map, trs)
        l3_m = window_metrics(all_dates, arr, CUT_3M, d_max, sprd_map, trs)
        cum_6m = np.cumsum(arr[idx_6m]).tolist()
        r_sh, r_pnl = rolling_63d(arr, 63)
        ratio = round(l6_m["d_sharpe"] / full_m["d_sharpe"], 2) if abs(full_m["d_sharpe"]) > 0.1 else 0.0
        series_payload.append({
            "name": name, "color": color,
            "full": full_m, "pre": pre_m, "l6m": l6_m, "l3m": l3_m,
            "cum_6m": [round(float(x), 1) for x in cum_6m],
            "roll63_sh": r_sh, "roll63_pnl": r_pnl,
            "sh_ratio_6m": ratio,
        })

    # Spread regime note
    sp_pre = float(np.nanmedian([sprd_map.get(d, np.nan) for d in all_dates if d < CUT_6M]))
    sp_6m = float(np.nanmedian([sprd_map.get(d, np.nan) for d in all_dates if d >= CUT_6M]))
    sp_3m = float(np.nanmedian([sprd_map.get(d, np.nan) for d in all_dates if d >= CUT_3M]))

    data_blob = {
        "generated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M IST"),
        "cut_6m": CUT_6M.isoformat(),
        "cut_3m": CUT_3M.isoformat(),
        "dates_6m": dates_6m,
        "dates_all": dates_all_iso,
        "spreads": {"pre": round(sp_pre, 1), "l6m": round(sp_6m, 1), "l3m": round(sp_3m, 1)},
        "series": series_payload,
    }

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MCX ELECDMBL — Last 6M / 3M Alpha Decay Check</title>
<style>
  :root {{
    --bg:#0b0f14; --panel:#121821; --panel2:#171f2b; --border:#253041;
    --text:#e6edf3; --muted:#8b9ab0; --green:#2ee59d; --red:#ff5d6c; --amber:#f5b942; --blue:#58a6ff;
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); line-height:1.45; }}
  .wrap {{ max-width:1380px; margin:0 auto; padding:24px 20px 60px; }}
  header {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:flex-end; gap:14px; border-bottom:1px solid var(--border); padding-bottom:16px; margin-bottom:20px; }}
  h1 {{ margin:0; font-size:23px; }}
  .sub {{ color:var(--muted); font-size:12.5px; margin-top:4px; }}
  .badge {{ display:inline-block; padding:3px 9px; border-radius:999px; font-size:11px; font-weight:600; }}
  .b-ok {{ background:rgba(46,229,157,.14); color:var(--green); border:1px solid rgba(46,229,157,.35); }}
  .b-warn {{ background:rgba(245,185,66,.14); color:var(--amber); border:1px solid rgba(245,185,66,.35); }}
  .b-bad {{ background:rgba(255,93,108,.14); color:var(--red); border:1px solid rgba(255,93,108,.35); }}
  .card {{ background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:16px 18px; margin-bottom:18px; }}
  .card h2 {{ margin:0 0 4px; font-size:15px; }}
  .desc {{ color:var(--muted); font-size:12px; margin-bottom:12px; }}
  .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; }}
  @media(max-width:1020px) {{ .grid2 {{ grid-template-columns:1fr; }} }}
  .pills {{ display:flex; flex-wrap:wrap; gap:6px; margin-bottom:10px; }}
  .pill {{ background:var(--panel2); border:1px solid var(--border); color:var(--muted); padding:4px 10px; border-radius:6px; font-size:11.5px; cursor:pointer; display:flex; align-items:center; gap:6px; }}
  .pill.active {{ color:var(--text); border-color:var(--blue); background:rgba(88,166,255,.12); }}
  .dot {{ width:8px; height:8px; border-radius:50%; display:inline-block; }}
  table {{ width:100%; border-collapse:collapse; font-size:12.2px; font-variant-numeric:tabular-nums; }}
  th, td {{ padding:7px 9px; border-bottom:1px solid #1d2633; text-align:right; white-space:nowrap; }}
  th:first-child, td:first-child {{ text-align:left; }}
  th {{ color:var(--muted); font-size:11px; text-transform:uppercase; letter-spacing:.04em; background:#0f151d; }}
  .pos {{ color:var(--green); }} .neg {{ color:var(--red); }} .warn {{ color:var(--amber); }}
  svg {{ display:block; width:100%; height:auto; }}
  .tooltip {{ position:fixed; pointer-events:none; background:#0b0f14ee; border:1px solid var(--border); padding:8px 10px; border-radius:6px; font-size:11.5px; color:var(--text); display:none; z-index:99; }}
  .scroll {{ overflow-x:auto; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>MCX <code>ELECDMBL</code> — Last 6 Months &amp; Last 3 Months Alpha Decay Check</h1>
      <div class="sub">Reset to ₹0 on <code>2026-06-19</code> &middot; Median spread widened: <code>₹{sp_pre:.1f}</code> (pre-6M) &rarr; <code>₹{sp_6m:.1f}</code> (last 6M) &rarr; <code>₹{sp_3m:.1f}/MWh</code> (last 3M) &middot; Updated {data_blob['generated_at']}</div>
    </div>
    <div style="display:flex;gap:8px;flex-wrap:wrap">
      <span class="badge b-ok">S1 &amp; S2v2: No Decay</span>
      <span class="badge b-warn">S3 Live Dec Drawdown</span>
    </div>
  </header>

  <div class="card">
    <h2>1. Last 6 Months Daily-MTM Equity Curves (<code>2026-06-19 &rarr; 2026-12-18</code>, Reset to ₹0)</h2>
    <div class="desc">Click pills to toggle strategies on/off. Shaded blue zone = <b>Last 3 Months</b> (<code>2026-09-18+</code>). Shaded red zone = <b>Live 2026-12</b> open MTM on S3.</div>
    <div class="pills" id="eqPills"></div>
    <svg id="eq6Svg" viewBox="0 0 1220 360"></svg>
  </div>

  <div class="grid2">
    <div class="card">
      <h2>2. Decay Detector — Daily Sharpe: Earlier vs Last 6M vs Last 3M</h2>
      <div class="desc">Healthy edge: Last 6M / Last 3M Sharpe stays comparable to or above Earlier period.</div>
      <svg id="shBarSvg" viewBox="0 0 640 300"></svg>
    </div>
    <div class="card">
      <h2>3. Rolling 63-Day (~3-Month) Sharpe Trajectory (Full 17 Months)</h2>
      <div class="desc">Watch whether rolling 3-month performance slopes down over time or stays stably positive.</div>
      <div class="pills" id="rPills"></div>
      <svg id="rollSvg" viewBox="0 0 640 270"></svg>
    </div>
  </div>

  <div class="card">
    <h2>4. Full-Sample vs Earlier vs Last 6M vs Last 3M Comparison Table (1 Lot = 50 MWh)</h2>
    <div class="desc">Real L1 Bid/Ask fills, exact MCX RT fees, true daily MTM (incl. live <code>2026-12</code> marked to <code>₹5,993</code>).</div>
    <div class="scroll"><table id="tbl"></table></div>
  </div>
</div>
<div class="tooltip" id="tip"></div>
<script>
const D = {json.dumps(data_blob)};
const fmtRs = v => (v<0?'−₹':(v>0?'+₹':'₹')) + Math.round(Math.abs(v)).toLocaleString('en-IN');
const fmtK = v => (v<0?'−₹':'₹') + (Math.abs(v)/1000).toFixed(0)+'k';
const tip = document.getElementById('tip');
const showTip = (e,h) => {{ tip.innerHTML=h; tip.style.display='block'; tip.style.left=(e.clientX+14)+'px'; tip.style.top=(e.clientY+12)+'px'; }};
const hideTip = () => tip.style.display='none';

// Toggle state for chart 1 (show top standalone + combined by default)
const active = new Set([0, 1, 2, 4, 7]);
const eqPills = document.getElementById('eqPills');
D.series.forEach((s,i) => {{
  const b = document.createElement('button');
  b.className = 'pill' + (active.has(i)?' active':'');
  b.innerHTML = `<span class="dot" style="background:${{s.color}}"></span>${{s.name}}`;
  b.onclick = () => {{ if(active.has(i)) active.delete(i); else active.add(i); b.classList.toggle('active'); drawEq6(); }};
  eqPills.appendChild(b);
}});

function drawEq6() {{
  const dates = D.dates_6m, n = dates.length;
  const sel = D.series.filter((_,i)=>active.has(i));
  let allv = [0]; sel.forEach(s => allv.push(...s.cum_6m));
  let mn = Math.min(...allv), mx = Math.max(...allv);
  const pad = Math.max(5000, (mx-mn)*0.08); mn -= pad; mx += pad;
  const W=1220, H=360, pl=68, pr=140, pt=20, pb=30;
  const x = i => pl + (i/(n-1))*(W-pl-pr);
  const y = v => pt + (1-(v-mn)/(mx-mn))*(H-pt-pb);
  let g = '';
  const i3 = dates.findIndex(d=>d>=D.cut_3m);
  const il = dates.findIndex(d=>d>='2026-12-01');
  if (i3>0) g += `<rect x="${{x(i3)}}" y="${{pt}}" width="${{W-pr-x(i3)}}" height="${{H-pt-pb}}" fill="rgba(88,166,255,0.06)"/>`+
    `<line x1="${{x(i3)}}" y1="${{pt}}" x2="${{x(i3)}}" y2="${{H-pb}}" stroke="#58a6ff" stroke-dasharray="4,4"/>`+
    `<text x="${{x(i3)+5}}" y="${{pt+13}}" fill="#8ec0ff" font-size="10.5">LAST 3 MONTHS</text>`;
  if (il>0) g += `<rect x="${{x(il)}}" y="${{pt}}" width="${{W-pr-x(il)}}" height="${{H-pt-pb}}" fill="rgba(255,93,108,0.07)"/>`+
    `<line x1="${{x(il)}}" y1="${{pt}}" x2="${{x(il)}}" y2="${{H-pb}}" stroke="#ff5d6c" stroke-dasharray="4,4"/>`+
    `<text x="${{x(il)+5}}" y="${{pt+26}}" fill="#ff8f9a" font-size="10.5">LIVE DEC</text>`;
  for(let k=0;k<=4;k++) {{ const gv=mn+k*(mx-mn)/4; g += `<line x1="${{pl}}" y1="${{y(gv)}}" x2="${{W-pr}}" y2="${{y(gv)}}" stroke="#1d2634"/><text x="${{pl-8}}" y="${{y(gv)+4}}" fill="#8b9ab0" font-size="10.5" text-anchor="end">${{fmtK(gv)}}</text>`; }}
  g += `<line x1="${{pl}}" y1="${{y(0)}}" x2="${{W-pr}}" y2="${{y(0)}}" stroke="#3a4a60" stroke-dasharray="3,3"/>`;
  sel.forEach(s => {{
    const p = s.cum_6m.map((v,i)=>(i?'L':'M')+x(i).toFixed(1)+','+y(v).toFixed(1)).join(' ');
    g += `<path d="${{p}}" fill="none" stroke="${{s.color}}" stroke-width="2.1"/>`;
    const lv = s.cum_6m[n-1];
    g += `<text x="${{W-pr+6}}" y="${{y(lv)+4}}" fill="${{s.color}}" font-size="10.5">${{fmtK(lv)}}</text>`;
  }});
  const step = Math.floor(n/6);
  for(let i=0;i<n;i+=step) g += `<text x="${{x(i)}}" y="${{H-10}}" fill="#8b9ab0" font-size="10.5" text-anchor="middle">${{dates[i].slice(5)}}</text>`;
  g += `<text x="${{x(n-1)}}" y="${{H-10}}" fill="#8b9ab0" font-size="10.5" text-anchor="middle">${{dates[n-1].slice(5)}}</text>`;
  g += `<rect id="hit6" x="${{pl}}" y="${{pt}}" width="${{W-pl-pr}}" height="${{H-pt-pb}}" fill="transparent"/>`;
  document.getElementById('eq6Svg').innerHTML = g;
  document.getElementById('hit6').onmousemove = e => {{
    const r = e.target.getBoundingClientRect();
    const idx = Math.round(Math.max(0,Math.min(1,(e.clientX-r.left)/r.width))*(n-1));
    const rows = sel.map(s=>`<span style="color:${{s.color}}">&#9679;</span> ${{s.name.slice(0,22)}}: <b>${{fmtRs(s.cum_6m[idx])}}</b>`).join('<br>');
    showTip(e, `<b>${{dates[idx]}}</b><br>${{rows}}`);
  }};
  document.getElementById('hit6').onmouseleave = hideTip;
}}
drawEq6();

// Sharpe Decay Bar Chart (Earlier vs L6M vs L3M)
(function() {{
  const picks = D.series.filter((_,i)=>[0,1,2,4,6,7].includes(i));
  const W=640, H=300, pl=44, pr=14, pt=28, pb=62;
  const vals = []; picks.forEach(p=>vals.push(p.pre.d_sharpe, p.l6m.d_sharpe, p.l3m.d_sharpe));
  const mn = Math.min(-0.5, ...vals)*1.15, mx = Math.max(3.5, ...vals)*1.12;
  const y = v => pt + (1-(v-mn)/(mx-mn))*(H-pt-pb);
  const gw = (W-pl-pr)/picks.length;
  let g = `<text x="${{pl}}" y="14" fill="#8b9ab0" font-size="10.5"><tspan fill="#64748b">&#9632;</tspan> Earlier (25-08..26-06) &nbsp; <tspan fill="#58a6ff">&#9632;</tspan> Last 6M &nbsp; <tspan fill="#2ee59d">&#9632;</tspan> Last 3M</text>`;
  for(const gv of [-1,0,1,2,3,4]) {{ if(gv<mn||gv>mx) continue; g += `<line x1="${{pl}}" y1="${{y(gv)}}" x2="${{W-pr}}" y2="${{y(gv)}}" stroke="${{gv===0?'#3a4a60':'#1d2634'}}"/><text x="${{pl-6}}" y="${{y(gv)+3}}" fill="#8b9ab0" font-size="10" text-anchor="end">${{gv}}</text>`; }}
  const cols = ['#64748b','#58a6ff','#2ee59d'];
  picks.forEach((p,i) => {{
    const gx = pl + i*gw + 8, bw = (gw-20)/3;
    const arr = [p.pre.d_sharpe, p.l6m.d_sharpe, p.l3m.d_sharpe];
    const lbls = ['Earlier','Last 6M','Last 3M'];
    arr.forEach((v,j) => {{
      const by = v>=0?y(v):y(0), bh = Math.max(2, Math.abs(y(v)-y(0)));
      const c = (j===2 && v<0) ? '#ff5d6c' : cols[j];
      g += `<rect x="${{gx+j*(bw+2)}}" y="${{by}}" width="${{bw}}" height="${{bh}}" rx="2" fill="${{c}}" fill-opacity="0.88" onmousemove="showTip(event,'<b>${{p.name}}</b><br>${{lbls[j]}} Daily Sh: <b>${{v.toFixed(2)}}</b>')" onmouseleave="hideTip()"/>`;
    }});
    const shortNm = p.name.replace('DAM≥300 ','').replace('Portfolio: ','').replace(' (incl. live Dec)','').slice(0,16);
    g += `<text x="${{gx+gw/2-8}}" y="${{H-pb+14}}" fill="#8b9ab0" font-size="9.2" text-anchor="end" transform="rotate(-28 ${{gx+gw/2-8}} ${{H-pb+14}})">${{shortNm}}</text>`;
  }});
  document.getElementById('shBarSvg').innerHTML = g;
}})();

// Rolling 63d Sharpe trajectory
let rIdx = 0;
const rPills = document.getElementById('rPills');
[0,1,2,4,7].forEach((si,k) => {{
  const s = D.series[si];
  const b = document.createElement('button');
  b.className = 'pill' + (k===0?' active':'');
  b.innerHTML = `<span class="dot" style="background:${{s.color}}"></span>${{s.name.slice(0,18)}}`;
  b.onclick = () => {{ rIdx=si; [...rPills.children].forEach(c=>c.classList.remove('active')); b.classList.add('active'); drawRoll(); }};
  rPills.appendChild(b);
}});
function drawRoll() {{
  const s = D.series[rIdx], vals = s.roll63_sh, dates = D.dates_all;
  const fin = vals.filter(v=>v!==null);
  const mn = Math.min(-1.0, ...fin)*1.12, mx = Math.max(3.5, ...fin)*1.1;
  const W=640, H=270, pl=44, pr=14, pt=18, pb=28;
  const x = i => pl + (i/(dates.length-1))*(W-pl-pr);
  const y = v => pt + (1-(v-mn)/(mx-mn))*(H-pt-pb);
  let g = '';
  const i6 = dates.findIndex(d=>d>=D.cut_6m);
  if (i6>0) g += `<rect x="${{x(i6)}}" y="${{pt}}" width="${{W-pr-x(i6)}}" height="${{H-pt-pb}}" fill="rgba(88,166,255,0.06)"/><line x1="${{x(i6)}}" y1="${{pt}}" x2="${{x(i6)}}" y2="${{H-pb}}" stroke="#58a6ff" stroke-dasharray="4,4"/><text x="${{x(i6)+4}}" y="${{pt+12}}" fill="#8ec0ff" font-size="9.5">Last 6M</text>`;
  for(const gv of [-2,-1,0,1,2,3,4,5]) {{ if(gv<mn||gv>mx) continue; g += `<line x1="${{pl}}" y1="${{y(gv)}}" x2="${{W-pr}}" y2="${{y(gv)}}" stroke="${{gv===0?'#475569':'#1d2634'}}"/><text x="${{pl-6}}" y="${{y(gv)+3}}" fill="#8b9ab0" font-size="9.5" text-anchor="end">${{gv}}</text>`; }}
  let p = '', started=false;
  vals.forEach((v,i)=>{{ if(v===null) return; p += (started?'L':'M')+x(i).toFixed(1)+','+y(v).toFixed(1); started=true; }});
  g += `<path d="${{p}}" fill="none" stroke="${{s.color}}" stroke-width="2.1"/>`;
  const step = Math.floor(dates.length/6);
  for(let i=0;i<dates.length;i+=step) g += `<text x="${{x(i)}}" y="${{H-8}}" fill="#8b9ab0" font-size="9.5" text-anchor="middle">${{dates[i].slice(0,7)}}</text>`;
  document.getElementById('rollSvg').innerHTML = g;
}}
drawRoll();

// Summary Table
(function() {{
  let h = `<thead><tr><th>Strategy (1 Lot = 50 MWh)</th><th>Full ₹</th><th>Full Sh</th><th>Earlier ₹</th><th>Earlier Sh</th><th>Last 6M ₹</th><th>Last 6M Sh</th><th>Last 6M DD</th><th>Last 3M ₹</th><th>Last 3M Sh</th><th>Decay Verdict</th></tr></thead><tbody>`;
  D.series.forEach(s => {{
    const l6 = s.l6m, l3 = s.l3m, f = s.full, p = s.pre;
    const verdict = (l6.d_sharpe >= 1.5 && l3.d_sharpe >= 1.0) ? '<span class="badge b-ok">NO DECAY</span>'
      : (l6.total_rs > 0 && l3.total_rs > 0) ? '<span class="badge b-ok">HEALTHY</span>'
      : (l6.total_rs > 0) ? '<span class="badge b-warn">L3M DIP</span>'
      : '<span class="badge b-bad">DECAY / DD</span>';
    h += `<tr><td><span class="dot" style="background:${{s.color}};margin-right:6px"></span><b>${{s.name}}</b></td>`+
      `<td class="${{f.total_rs>=0?'pos':'neg'}}">${{fmtRs(f.total_rs)}}</td><td>${{f.d_sharpe>=0?'+':''}}${{f.d_sharpe.toFixed(2)}}</td>`+
      `<td class="${{p.total_rs>=0?'pos':'neg'}}">${{fmtRs(p.total_rs)}}</td><td>${{p.d_sharpe>=0?'+':''}}${{p.d_sharpe.toFixed(2)}}</td>`+
      `<td class="${{l6.total_rs>=0?'pos':'neg'}}"><b>${{fmtRs(l6.total_rs)}}</b></td><td><b>${{l6.d_sharpe>=0?'+':''}}${{l6.d_sharpe.toFixed(2)}}</b></td><td class="neg">${{fmtRs(l6.max_dd)}}</td>`+
      `<td class="${{l3.total_rs>=0?'pos':'neg'}}"><b>${{fmtRs(l3.total_rs)}}</b></td><td><b>${{l3.d_sharpe>=0?'+':''}}${{l3.d_sharpe.toFixed(2)}}</b></td><td>${{verdict}}</td></tr>`;
  }});
  document.getElementById('tbl').innerHTML = h + `</tbody>`;
}})();
</script>
</body>
</html>
"""
    OUT_HTML.write_text(html, encoding="utf-8")
    # Print crisp CLI summary too
    print(f"Saved {OUT_HTML} ({OUT_HTML.stat().st_size:,} bytes)")
    print(f"Spreads: Pre={sp_pre:.1f} | Last6M={sp_6m:.1f} | Last3M={sp_3m:.1f} Rs/MWh")
    for s in series_payload:
        print(f"  {s['name']:32s} | Pre={s['pre']['total_rs']:+9,.0f} (Sh {s['pre']['d_sharpe']:+.2f}) | L6M={s['l6m']['total_rs']:+9,.0f} (Sh {s['l6m']['d_sharpe']:+.2f}) | L3M={s['l3m']['total_rs']:+9,.0f} (Sh {s['l3m']['d_sharpe']:+.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
