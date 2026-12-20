#!/usr/bin/env python3
"""Intra-Month PnL Profile — When During the Month Is Money Actually Made?

Breaks down true daily-MTM PnL & trade-entry PnL across:
  1. Day-of-Month buckets: 1-5, 6-10, 11-15, 16-20, 21-25, 26-31
  2. Calendar Days to Expiry (DTE): 22+, 15-21, 8-14, 4-7, 0-3
  3. Checks 2025 vs 2026 consistency (avoiding single-regime overfitting)

Strategies:
  - S1 DAM>=300 Close(t+1) Penny+1t (by entry day & daily MTM)
  - S1 DAM>=300 Close(t+2) Taker
  - S2v2 (00-09, 4h) |yhat|>=350 -> Close(t+1)
  - S3 D1/14d Base & D5/14d Base (true daily MTM accrued per bucket, incl. live Dec!)
  - Combined 3L Portfolio (S2v2+S1-t+2+S3 D5)

Outputs: reports/intramonth_pnl_profile.html + stdout summary tables.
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
OUT_HTML = ROOT / "reports" / "intramonth_pnl_profile.html"

DOM_BINS = [("D1–5", 1, 5), ("D6–10", 6, 10), ("D11–15", 11, 15), ("D16–20", 16, 20), ("D21–25", 21, 25), ("D26–31", 26, 31)]
DTE_BINS = [("DTE 22+", 22, 99), ("DTE 15–21", 15, 21), ("DTE 8–14", 8, 14), ("DTE 4–7", 4, 7), ("DTE 0–3", 0, 3)]


def bucket_stats_trades(trs: list[dict], dte_map: dict[dt.date, int], bins, mode: str) -> list[dict]:
    out = []
    tot_all = sum(t["net_rs"] for t in trs) or 1.0
    for lbl, lo, hi in bins:
        sub = []
        for t in trs:
            d = t["entry_date"]
            k = d.day if mode == "dom" else dte_map.get(d, -1)
            if lo <= k <= hi:
                sub.append(t)
        arr = np.array([t["net_rs"] for t in sub], dtype=np.float64)
        a25 = np.array([t["net_rs"] for t in sub if t["entry_date"].year == 2025], dtype=np.float64)
        a26 = np.array([t["net_rs"] for t in sub if t["entry_date"].year == 2026], dtype=np.float64)
        tot = float(arr.sum()) if len(arr) else 0.0
        out.append({
            "bin": lbl, "n": len(sub), "total_rs": round(tot, 0),
            "avg_rs": round(float(arr.mean()), 0) if len(arr) else 0.0,
            "wr": round(float((arr > 0).mean() * 100.0), 1) if len(arr) else 0.0,
            "pct_tot": round(tot / tot_all * 100.0, 1),
            "y25": round(float(a25.sum()), 0) if len(a25) else 0.0,
            "y26": round(float(a26.sum()), 0) if len(a26) else 0.0,
        })
    return out


def bucket_stats_daily(dates: list[dt.date], arr: np.ndarray, dte_map: dict[dt.date, int], bins, mode: str) -> list[dict]:
    out = []
    tot_all = float(arr.sum()) or 1.0
    for lbl, lo, hi in bins:
        idxs = [i for i, d in enumerate(dates) if lo <= (d.day if mode == "dom" else dte_map.get(d, -1)) <= hi]
        sub = arr[idxs]
        i25 = [i for i in idxs if dates[i].year == 2025]
        i26 = [i for i in idxs if dates[i].year == 2026]
        tot = float(sub.sum()) if len(sub) else 0.0
        out.append({
            "bin": lbl, "n": len(idxs), "total_rs": round(tot, 0),
            "avg_rs": round(float(sub.mean()), 0) if len(sub) else 0.0,
            "wr": round(float((sub > 0).mean() * 100.0), 1) if len(sub) else 0.0,
            "pct_tot": round(tot / tot_all * 100.0, 1),
            "y25": round(float(arr[i25].sum()), 0) if i25 else 0.0,
            "y26": round(float(arr[i26].sum()), 0) if i26 else 0.0,
        })
    return out


def main() -> int:
    dam15 = irr.normalize_15min(pl.read_parquet(IEX_DIR / "dam_15min.parquet"))
    rtm15 = irr.normalize_15min(pl.read_parquet(IEX_DIR / "rtm_15min.parquet"))
    dam_d = pl.read_parquet(IEX_DIR / "dam_daily.parquet").sort("date")
    rtm_d = pl.read_parquet(IEX_DIR / "rtm_daily.parquet").sort("date")
    gdam_d = pl.read_parquet(IEX_DIR / "gdam_daily.parquet").sort("date")
    mcx_daily = pl.read_parquet(MCX_DAILY)
    panel = spr.load_full_intraday_panel()

    r1 = spr.enrich_rank1(panel, dam_d).with_columns(
        pl.when(pl.col("in_deliv") & (pl.col("dam_chg_1d").abs() >= 300.0))
        .then(pl.col("dam_chg_1d")).otherwise(0.0).alias("_sig")
    )
    dte_map = {r["date"]: int(r["dte"]) for r in r1.select("date", "dte").iter_rows(named=True)}
    d_dates = sorted(r1["date"].unique().to_list())
    cm_map = {(r["ticker"], r["date"]): float(r["close_mid"]) for r in r1.select("ticker", "date", "close_mid").iter_rows(named=True) if r["close_mid"] is not None and np.isfinite(r["close_mid"])}

    # S1
    tr_s1_p = wf3.run_s1_penny_15m_trades(dam_d, thr=300.0)
    tr_s1_t2 = spr.simulate_s1(r1, "_sig", "t1400_b", "t1400_a", "p2_close_b", "p2_close_a", "d_p2", 1400, 2330, "taker")
    m_s1_p = wf3.trades_to_daily_mtm_any(tr_s1_p, cm_map, d_dates)
    m_s1_t2 = wf3.trades_to_daily_mtm_any(tr_s1_t2, cm_map, d_dates)

    # S2v2 (00-09 4h buf)
    df_s2, groups, _ = irr.build_subday_feature_table(dam15, rtm15, dam_d, rtm_d, gdam_d)
    cols_09 = groups["F3+RTMprev_eve_late"] + ["rtm_t_spd_00_09", "rtm_t_night_spd", "rtm_t_morn_spd"]
    p_09, _, _ = st.run_3m_block_wf(df_s2, cols_09, groups["F0_cal"], roll_days=None)
    mcx_1145 = st.load_mcx_rank1_1145_panel().join(p_09.select("date", pl.col("yhat_blend").alias("s2_09")), on="date", how="inner")
    tr_s2 = st.sim_s2v2(mcx_1145, "s2_09", 350.0, "p1_close", "taker", 0.0)
    cm_1145 = {(r["ticker"], r["date"]): float(r["close_mid"]) for r in mcx_1145.select("ticker", "date", "close_mid").iter_rows(named=True) if r["close_mid"] is not None and np.isfinite(r["close_mid"])}
    m_s2 = wf3.trades_to_daily_mtm_any(tr_s2, cm_1145, d_dates)

    # S3 (true daily MTM accrued by day of month, incl. live Dec)
    cfsv2_pr = wf3.build_causal_cfsv2_pr_anom()
    m_s3_d1, _ = wf3.run_s3_variant(dam_d, mcx_daily, cfsv2_pr, 1, 14, include_live=True)
    m_s3_d5, _ = wf3.run_s3_variant(dam_d, mcx_daily, cfsv2_pr, 5, 14, include_live=True)

    # Common grid (for daily MTM accrual)
    all_dates = sorted(set(d_dates) | set(m_s3_d5.keys()))
    all_dates = [d for d in all_dates if dt.date(2025, 8, 1) <= d <= dt.date(2026, 12, 18)]
    # Add month-end settlement DTE=0 for any missing date
    for d in all_dates:
        if d not in dte_map:
            mend = (d.replace(day=28) + dt.timedelta(days=4)).replace(day=1) - dt.timedelta(days=1)
            dte_map[d] = max(0, (mend - d).days)

    def vec(m):
        return np.array([m.get(d, 0.0) for d in all_dates], dtype=np.float64)

    v_port = vec(m_s2) + vec(m_s1_t2) + vec(m_s3_d5)

    # Print exact tables
    print("=== 1. BY DAY-OF-MONTH (TRADE ENTRY PnL FOR S1/S2v2; DAILY-MTM ACCRUAL FOR S3/PORTFOLIO) ===")
    blocks = {
        "S1 Close(t+1) Penny+1t (entry)": (bucket_stats_trades(tr_s1_p, dte_map, DOM_BINS, "dom"), bucket_stats_trades(tr_s1_p, dte_map, DTE_BINS, "dte"), "#2ee59d"),
        "S1 Close(t+2) Taker (entry)": (bucket_stats_trades(tr_s1_t2, dte_map, DOM_BINS, "dom"), bucket_stats_trades(tr_s1_t2, dte_map, DTE_BINS, "dte"), "#39d0d8"),
        "S2v2 (00-09) P1 Close (entry)": (bucket_stats_trades(tr_s2, dte_map, DOM_BINS, "dom"), bucket_stats_trades(tr_s2, dte_map, DTE_BINS, "dte"), "#58a6ff"),
        "S3 D1/14d Base (daily MTM)": (bucket_stats_daily(all_dates, vec(m_s3_d1), dte_map, DOM_BINS, "dom"), bucket_stats_daily(all_dates, vec(m_s3_d1), dte_map, DTE_BINS, "dte"), "#f5b942"),
        "S3 D5/14d Base (daily MTM)": (bucket_stats_daily(all_dates, vec(m_s3_d5), dte_map, DOM_BINS, "dom"), bucket_stats_daily(all_dates, vec(m_s3_d5), dte_map, DTE_BINS, "dte"), "#ff9f5a"),
        "Portfolio S2v2+S1-t2+S3 (MTM)": (bucket_stats_daily(all_dates, v_port, dte_map, DOM_BINS, "dom"), bucket_stats_daily(all_dates, v_port, dte_map, DTE_BINS, "dte"), "#e6edf3"),
    }
    for nm, (dom_b, dte_b, _) in blocks.items():
        print(f"\n[{nm}]")
        print("  DOM : " + " | ".join(f"{r['bin']}: {r['total_rs']:+8,.0f} (n={r['n']:2d}, WR={r['wr']:4.0f}%, 25={r['y25']:+,.0f}/26={r['y26']:+,.0f})" for r in dom_b))
        print("  DTE : " + " | ".join(f"{r['bin']}: {r['total_rs']:+8,.0f} (n={r['n']:2d}, WR={r['wr']:4.0f}%)" for r in dte_b))

    # Build clean interactive HTML plot
    payload = {
        "generated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M IST"),
        "dom_labels": [b[0] for b in DOM_BINS],
        "dte_labels": [b[0] for b in DTE_BINS],
        "blocks": {k: {"dom": v[0], "dte": v[1], "color": v[2]} for k, v in blocks.items()},
    }
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MCX ELECDMBL — Intra-Month PnL Profile</title>
<style>
  :root {{ --bg:#0b0f14; --panel:#121821; --panel2:#171f2b; --border:#253041; --text:#e6edf3; --muted:#8b9ab0; --green:#2ee59d; --red:#ff5d6c; --blue:#58a6ff; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); line-height:1.45; }}
  .wrap {{ max-width:1360px; margin:0 auto; padding:24px 20px 56px; }}
  h1 {{ margin:0; font-size:23px; }} .sub {{ color:var(--muted); font-size:12.5px; margin:4px 0 18px; }}
  .card {{ background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:16px 18px; margin-bottom:18px; }}
  .card h2 {{ margin:0 0 4px; font-size:15px; }} .desc {{ color:var(--muted); font-size:12px; margin-bottom:12px; }}
  .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; }} @media(max-width:980px){{.grid2{{grid-template-columns:1fr;}}}}
  .pills {{ display:flex; flex-wrap:wrap; gap:6px; margin-bottom:10px; }}
  .pill {{ background:var(--panel2); border:1px solid var(--border); color:var(--muted); padding:5px 10px; border-radius:6px; font-size:11.5px; cursor:pointer; }}
  .pill.active {{ color:var(--text); border-color:var(--blue); background:rgba(88,166,255,.15); }}
  table {{ width:100%; border-collapse:collapse; font-size:12px; font-variant-numeric:tabular-nums; }}
  th, td {{ padding:6px 8px; border-bottom:1px solid #1d2633; text-align:right; white-space:nowrap; }}
  th:first-child, td:first-child {{ text-align:left; }}
  th {{ color:var(--muted); font-size:11px; text-transform:uppercase; background:#0f151d; }}
  .pos {{ color:var(--green); }} .neg {{ color:var(--red); }}
  svg {{ display:block; width:100%; height:auto; }}
  .tooltip {{ position:fixed; pointer-events:none; background:#0b0f14ee; border:1px solid var(--border); padding:7px 10px; border-radius:6px; font-size:11.5px; color:var(--text); display:none; z-index:99; }}
</style></head>
<body><div class="wrap">
  <h1>When Throughout the Month Is Money Made? — MCX <code>ELECDMBL</code></h1>
  <div class="sub">Real L1 Bid/Ask fills, exact MCX fees, 1 lot = 50 MWh, incl. live <code>2026-12</code> &middot; Updated {payload['generated_at']}</div>
  <div class="card">
    <h2>Select Strategy</h2>
    <div class="pills" id="pills"></div>
    <div class="grid2">
      <div><h2 style="font-size:13.5px;margin-bottom:6px">By Day of Month (<code>D1–5</code> &rarr; <code>D26–31</code>)</h2><svg id="domSvg" viewBox="0 0 640 270"></svg></div>
      <div><h2 style="font-size:13.5px;margin-bottom:6px">By Days To Expiry (<code>DTE 22+</code> &rarr; <code>DTE 0–3</code>)</h2><svg id="dteSvg" viewBox="0 0 640 270"></svg></div>
    </div>
  </div>
  <div class="card">
    <h2>Exact Day-of-Month Breakdown (Total ₹ · Avg ₹ · WR% · 2025 vs 2026 Consistency)</h2>
    <div style="overflow-x:auto"><table id="tbl"></table></div>
  </div>
</div><div class="tooltip" id="tip"></div>
<script>
const D = {json.dumps(payload)};
const fmtRs = v => (v<0?'−₹':(v>0?'+₹':'₹')) + Math.round(Math.abs(v)).toLocaleString('en-IN');
const fmtK = v => (v<0?'−₹':'₹') + (Math.abs(v)/1000).toFixed(0)+'k';
const tip = document.getElementById('tip');
const showTip = (e,h) => {{ tip.innerHTML=h; tip.style.display='block'; tip.style.left=(e.clientX+14)+'px'; tip.style.top=(e.clientY+12)+'px'; }};
const hideTip = () => tip.style.display='none';

const keys = Object.keys(D.blocks); let cur = keys[0];
const pills = document.getElementById('pills');
keys.forEach((k,i)=>{{ const b=document.createElement('button'); b.className='pill'+(i===0?' active':''); b.textContent=k;
  b.onclick=()=>{{ cur=k; [...pills.children].forEach(c=>c.classList.remove('active')); b.classList.add('active'); render(); }}; pills.appendChild(b); }});

function drawBars(id, rows) {{
  const W=640, H=270, pl=58, pr=16, pt=24, pb=34;
  const vals = rows.map(r=>r.total_rs);
  const mn = Math.min(0,...vals)*1.18, mx = Math.max(1000,...vals)*1.18;
  const y = v => pt + (1-(v-mn)/(mx-mn))*(H-pt-pb);
  const bw = (W-pl-pr)/rows.length;
  let g = `<line x1="${{pl}}" y1="${{y(0)}}" x2="${{W-pr}}" y2="${{y(0)}}" stroke="#3a4a60"/>`;
  for(let k=0;k<=4;k++){{ const gv=mn+k*(mx-mn)/4; g+=`<line x1="${{pl}}" y1="${{y(gv)}}" x2="${{W-pr}}" y2="${{y(gv)}}" stroke="#1d2634"/><text x="${{pl-6}}" y="${{y(gv)+3}}" fill="#8b9ab0" font-size="10" text-anchor="end">${{fmtK(gv)}}</text>`; }}
  rows.forEach((r,i)=>{{
    const bx=pl+i*bw+bw*0.16, w=bw*0.68, by=r.total_rs>=0?y(r.total_rs):y(0), bh=Math.max(2,Math.abs(y(r.total_rs)-y(0)));
    const c = r.total_rs>=0?'#2ee59d':'#ff5d6c';
    g+=`<rect x="${{bx}}" y="${{by}}" width="${{w}}" height="${{bh}}" rx="3" fill="${{c}}" fill-opacity="0.82" onmousemove="showTip(event,'<b>${{r.bin}}</b><br>Total: <b>${{fmtRs(r.total_rs)}}</b> (${{r.pct_tot}}%)<br>Avg: ${{fmtRs(r.avg_rs)}} · n=${{r.n}} · WR=${{r.wr}}%<br>2025: ${{fmtRs(r.y25)}} · 2026: ${{fmtRs(r.y26)}}')" onmouseleave="hideTip()"/>`;
    g+=`<text x="${{bx+w/2}}" y="${{r.total_rs>=0?by-6:by+bh+13}}" fill="#e6edf3" font-size="10.5" text-anchor="middle">${{fmtK(r.total_rs)}}</text>`;
    g+=`<text x="${{bx+w/2}}" y="${{H-12}}" fill="#8b9ab0" font-size="10.5" text-anchor="middle">${{r.bin}}</text>`;
  }});
  document.getElementById(id).innerHTML = g;
}}

function render() {{
  const b = D.blocks[cur];
  drawBars('domSvg', b.dom);
  drawBars('dteSvg', b.dte);
  let h = `<thead><tr><th>Bucket</th><th>n</th><th>Total ₹</th><th>% of Total</th><th>Avg ₹</th><th>WR%</th><th>2025 ₹</th><th>2026 ₹</th></tr></thead><tbody>`;
  b.dom.forEach(r=>{{
    h += `<tr><td><b>${{r.bin}}</b></td><td>${{r.n}}</td><td class="${{r.total_rs>=0?'pos':'neg'}}"><b>${{fmtRs(r.total_rs)}}</b></td><td>${{r.pct_tot.toFixed(1)}}%</td><td class="${{r.avg_rs>=0?'pos':'neg'}}">${{fmtRs(r.avg_rs)}}</td><td>${{r.wr.toFixed(1)}}%</td><td class="${{r.y25>=0?'pos':'neg'}}">${{fmtRs(r.y25)}}</td><td class="${{r.y26>=0?'pos':'neg'}}">${{fmtRs(r.y26)}}</td></tr>`;
  }});
  document.getElementById('tbl').innerHTML = h + `</tbody>`;
}}
render();
</script></body></html>"""
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"\nSaved {OUT_HTML} ({OUT_HTML.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
