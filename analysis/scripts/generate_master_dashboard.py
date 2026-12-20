#!/usr/bin/env python3
"""Generate unified, self-contained dark-mode interactive HTML dashboard:
reports/master_research_dashboard.html

Zero CDN, zero external JS/CSS, zero pandas. Pure Python + JSON data loaded
directly from data/mcx/walkforward_3m_results.json and data/mcx/s2v2_stress_results.json.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WF_JSON = ROOT / "data" / "mcx" / "walkforward_3m_results.json"
S2V2_JSON = ROOT / "data" / "mcx" / "s2v2_stress_results.json"
CFS_COMP_JSON = ROOT / "data" / "weather" / "noaa_cfsv2" / "cfsv2_24h_summary.json"
OUT_HTML = ROOT / "reports" / "master_research_dashboard.html"


def main() -> int:
    wf = json.loads(WF_JSON.read_text(encoding="utf-8"))
    s2v2 = json.loads(S2V2_JSON.read_text(encoding="utf-8"))
    cfs24 = json.loads(CFS_COMP_JSON.read_text(encoding="utf-8")) if CFS_COMP_JSON.exists() else None

    # Compact payload embedded in HTML
    p_s2 = s2v2["portfolios"]
    p_wf = wf["portfolio"]
    eq_series = {
        "S2v2+S1-t2+S3 (3L)": p_s2["S2v2 (1) + S1-t+2 (1) + S3 D5 (1)"],
        "S2v2-t2+S1-t2+S3 (3L)": p_s2["S2v2-t+2 (1) + S1-t+2 (1) + S3 D5 (1)"],
        "S2v2+S1-Penny+S3 (3L)": p_s2["S2v2 (1) + S1-Penny (1) + S3 D5 (1)"],
        "S1-t2+S3 D5 (2L)": p_wf["S1-DAM t+2 (1) + S3 D5/14d (1)"],
        "WF InvVol S1+S3 (2L)": p_wf["WF Causal InvVol (S1+S3=2lots)"],
        "S1-DAM+S3 D5 (2L)": p_wf["S1-DAM (1) + S3 D5/14d (1)"],
        "S2v2+S3 D5 (2L)": p_s2["S2v2 (1) + S3 D5 (1)"],
    }

    # Build unified 3-month scorecard rows (winners + killed)
    s1 = wf["strategy1"]
    s3 = wf["strategy3"]
    s4b = wf["strategy4b"]
    s2m = s2v2["mcx_variants"]
    qtrs = ["2025-Q3", "2025-Q4", "2026-Q1", "2026-Q2", "2026-Q3", "2026-Q4"]

    scorecard = [
        {"group": "Strategy 1 (D-1 DAM)", "name": "DAM≥300 Close(t+2)", "status": "winner", "n": s1["DAM≥300 Close(t+2)"]["n_trades"], "quarters": s1["DAM≥300 Close(t+2)"]["quarters"], "total": s1["DAM≥300 Close(t+2)"]["total_rs"], "pos_q": s1["DAM≥300 Close(t+2)"]["q_summary"]["pos"], "roll3": f"{s1['DAM≥300 Close(t+2)']['roll3m_summary']['pos']}/15", "sh": s1["DAM≥300 Close(t+2)"]["daily_sharpe"], "dd": s1["DAM≥300 Close(t+2)"]["max_dd_rs"]},
        {"group": "Strategy 1 (D-1 DAM)", "name": "DAM≥300 Close(t+1) Penny+1t", "status": "winner", "n": s1["DAM≥300 Close(t+1) Penny+1t"]["n_trades"], "quarters": s1["DAM≥300 Close(t+1) Penny+1t"]["quarters"], "total": s1["DAM≥300 Close(t+1) Penny+1t"]["total_rs"], "pos_q": s1["DAM≥300 Close(t+1) Penny+1t"]["q_summary"]["pos"], "roll3": f"{s1['DAM≥300 Close(t+1) Penny+1t']['roll3m_summary']['pos']}/15", "sh": s1["DAM≥300 Close(t+1) Penny+1t"]["daily_sharpe"], "dd": s1["DAM≥300 Close(t+1) Penny+1t"]["max_dd_rs"]},
        {"group": "Strategy 1 (D-1 DAM)", "name": "DAM≥300 Close(t+1) Taker", "status": "winner", "n": s1["DAM≥300 Close(t+1)"]["n_trades"], "quarters": s1["DAM≥300 Close(t+1)"]["quarters"], "total": s1["DAM≥300 Close(t+1)"]["total_rs"], "pos_q": s1["DAM≥300 Close(t+1)"]["q_summary"]["pos"], "roll3": f"{s1['DAM≥300 Close(t+1)']['roll3m_summary']['pos']}/15", "sh": s1["DAM≥300 Close(t+1)"]["daily_sharpe"], "dd": s1["DAM≥300 Close(t+1)"]["max_dd_rs"]},
        {"group": "Strategy 1 (D-1 DAM)", "name": "WF-Adaptive Combo Close(t+1)", "status": "winner", "n": s1["WF-Adaptive Combo Close(t+1)"]["n_trades"], "quarters": s1["WF-Adaptive Combo Close(t+1)"]["quarters"], "total": s1["WF-Adaptive Combo Close(t+1)"]["total_rs"], "pos_q": s1["WF-Adaptive Combo Close(t+1)"]["q_summary"]["pos"], "roll3": f"{s1['WF-Adaptive Combo Close(t+1)']['roll3m_summary']['pos']}/15", "sh": s1["WF-Adaptive Combo Close(t+1)"]["daily_sharpe"], "dd": s1["WF-Adaptive Combo Close(t+1)"]["max_dd_rs"]},
        {"group": "Strategy 1 (D-1 DAM)", "name": "WF-Adaptive DAM Close(t+1)", "status": "watch", "n": s1["WF-Adaptive DAM Close(t+1)"]["n_trades"], "quarters": s1["WF-Adaptive DAM Close(t+1)"]["quarters"], "total": s1["WF-Adaptive DAM Close(t+1)"]["total_rs"], "pos_q": s1["WF-Adaptive DAM Close(t+1)"]["q_summary"]["pos"], "roll3": f"{s1['WF-Adaptive DAM Close(t+1)']['roll3m_summary']['pos']}/15", "sh": s1["WF-Adaptive DAM Close(t+1)"]["daily_sharpe"], "dd": s1["WF-Adaptive DAM Close(t+1)"]["max_dd_rs"]},
        {"group": "Strategy 2v2 (Morning RTM)", "name": "S2v2 (00-09, 4h buf) |ŷ|≥350", "status": "winner", "n": s2m["S2v2 (00-09, 4h) |ŷ|≥350 → P1 Close"]["n"], "quarters": s2m["S2v2 (00-09, 4h) |ŷ|≥350 → P1 Close"]["quarters"], "total": s2m["S2v2 (00-09, 4h) |ŷ|≥350 → P1 Close"]["total_rs"], "pos_q": s2m["S2v2 (00-09, 4h) |ŷ|≥350 → P1 Close"]["pos_q"], "roll3": f"{s2m['S2v2 (00-09, 4h) |ŷ|≥350 → P1 Close']['roll3m_summary']['pos']}/15", "sh": s2m["S2v2 (00-09, 4h) |ŷ|≥350 → P1 Close"]["daily_sh"], "dd": s2m["S2v2 (00-09, 4h) |ŷ|≥350 → P1 Close"]["max_dd"]},
        {"group": "Strategy 2v2 (Morning RTM)", "name": "S2v2 ALL (57f) |ŷ|≥350 → P1", "status": "winner", "n": s2m["S2v2 ALL (57f) |ŷ|≥350 → Close(t+1)"]["n"], "quarters": s2m["S2v2 ALL (57f) |ŷ|≥350 → Close(t+1)"]["quarters"], "total": s2m["S2v2 ALL (57f) |ŷ|≥350 → Close(t+1)"]["total_rs"], "pos_q": s2m["S2v2 ALL (57f) |ŷ|≥350 → Close(t+1)"]["pos_q"], "roll3": f"{s2m['S2v2 ALL (57f) |ŷ|≥350 → Close(t+1)']['roll3m_summary']['pos']}/15", "sh": s2m["S2v2 ALL (57f) |ŷ|≥350 → Close(t+1)"]["daily_sh"], "dd": s2m["S2v2 ALL (57f) |ŷ|≥350 → Close(t+1)"]["max_dd"]},
        {"group": "Strategy 2v2 (Morning RTM)", "name": "S2v2 (00-11, 2h) |ŷ|≥350 → P1", "status": "winner", "n": s2m["S2v2 (00-11, 2h) |ŷ|≥350 → Close(t+1)"]["n"], "quarters": s2m["S2v2 (00-11, 2h) |ŷ|≥350 → Close(t+1)"]["quarters"], "total": s2m["S2v2 (00-11, 2h) |ŷ|≥350 → Close(t+1)"]["total_rs"], "pos_q": s2m["S2v2 (00-11, 2h) |ŷ|≥350 → Close(t+1)"]["pos_q"], "roll3": f"{s2m['S2v2 (00-11, 2h) |ŷ|≥350 → Close(t+1)']['roll3m_summary']['pos']}/15", "sh": s2m["S2v2 (00-11, 2h) |ŷ|≥350 → Close(t+1)"]["daily_sh"], "dd": s2m["S2v2 (00-11, 2h) |ŷ|≥350 → Close(t+1)"]["max_dd"]},
        {"group": "Strategy 2v2 (Morning RTM)", "name": "S2v2 ALL (57f) |ŷ|≥350 → P2", "status": "winner", "n": s2m["S2v2 ALL (57f) |ŷ|≥350 → Close(t+2)"]["n"], "quarters": s2m["S2v2 ALL (57f) |ŷ|≥350 → Close(t+2)"]["quarters"], "total": s2m["S2v2 ALL (57f) |ŷ|≥350 → Close(t+2)"]["total_rs"], "pos_q": s2m["S2v2 ALL (57f) |ŷ|≥350 → Close(t+2)"]["pos_q"], "roll3": f"{s2m['S2v2 ALL (57f) |ŷ|≥350 → Close(t+2)']['roll3m_summary']['pos']}/15", "sh": s2m["S2v2 ALL (57f) |ŷ|≥350 → Close(t+2)"]["daily_sh"], "dd": s2m["S2v2 ALL (57f) |ŷ|≥350 → Close(t+2)"]["max_dd"]},
        {"group": "Strategy 2 (Old, No RTM)", "name": "Old F3_base |ŷ|≥350 → P1", "status": "killed", "n": s2m["Old F3_base |ŷ|≥350 → P1 Close"]["n"], "quarters": s2m["Old F3_base |ŷ|≥350 → P1 Close"]["quarters"], "total": s2m["Old F3_base |ŷ|≥350 → P1 Close"]["total_rs"], "pos_q": s2m["Old F3_base |ŷ|≥350 → P1 Close"]["pos_q"], "roll3": f"{s2m['Old F3_base |ŷ|≥350 → P1 Close']['roll3m_summary']['pos']}/15", "sh": s2m["Old F3_base |ŷ|≥350 → P1 Close"]["daily_sh"], "dd": s2m["Old F3_base |ŷ|≥350 → P1 Close"]["max_dd"]},
        {"group": "Strategy 3 (BOM Anchor*)", "name": "D1/14d Base (incl. live 26-12)", "status": "winner", "n": 17, "quarters": None, "monthly": s3["D1/14d Base"]["monthly_pnl"], "total": s3["D1/14d Base"]["all17_rs"], "pos_q": 0, "roll3": f"{s3['D1/14d Base']['roll3m_all_summary']['pos']}/15", "sh": s3["D1/14d Base"]["d_sharpe_17"], "dd": s3["D1/14d Base"]["max_dd_17"]},
        {"group": "Strategy 3 (BOM Anchor*)", "name": "D1/14d SL ₹350 (incl. live 26-12)", "status": "winner", "n": 17, "quarters": None, "monthly": s3["D1/14d SL ₹350"]["monthly_pnl"], "total": s3["D1/14d SL ₹350"]["all17_rs"], "pos_q": 0, "roll3": f"{s3['D1/14d SL ₹350']['roll3m_all_summary']['pos']}/15", "sh": s3["D1/14d SL ₹350"]["d_sharpe_17"], "dd": s3["D1/14d SL ₹350"]["max_dd_17"]},
        {"group": "Strategy 3 (BOM Anchor*)", "name": "D5/14d Base (incl. live 26-12)", "status": "winner", "n": 17, "quarters": None, "monthly": s3["D5/14d Base"]["monthly_pnl"], "total": s3["D5/14d Base"]["all17_rs"], "pos_q": 0, "roll3": f"{s3['D5/14d Base']['roll3m_all_summary']['pos']}/15", "sh": s3["D5/14d Base"]["d_sharpe_17"], "dd": s3["D5/14d Base"]["max_dd_17"]},
        {"group": "Strategy 4 (Calendar Sprd)", "name": "Mom z≥1.5 h=3d (76% from Q4!)", "status": "watch", "n": s4b["Mom z≥1.5 h=3d"]["n"], "quarters": s4b["Mom z≥1.5 h=3d"]["quarters"], "total": s4b["Mom z≥1.5 h=3d"]["total_rs"], "pos_q": s4b["Mom z≥1.5 h=3d"]["pos_q"], "roll3": "—", "sh": 0.0, "dd": 0.0},
        {"group": "Strategy 4 (Calendar Sprd)", "name": "MeanRev z≥1.5 h=3d", "status": "killed", "n": s4b["MeanRev z≥1.5 h=3d (ref)"]["n"], "quarters": s4b["MeanRev z≥1.5 h=3d (ref)"]["quarters"], "total": s4b["MeanRev z≥1.5 h=3d (ref)"]["total_rs"], "pos_q": s4b["MeanRev z≥1.5 h=3d (ref)"]["pos_q"], "roll3": "—", "sh": 0.0, "dd": 0.0},
    ]
    # Compute quarterly sums for S3 rows cleanly
    q_map = {"2025-Q3": ["2025-08", "2025-09"], "2025-Q4": ["2025-10", "2025-11", "2025-12"],
             "2026-Q1": ["2026-01", "2026-02", "2026-03"], "2026-Q2": ["2026-04", "2026-05", "2026-06"],
             "2026-Q3": ["2026-07", "2026-08", "2026-09"], "2026-Q4": ["2026-10", "2026-11", "2026-12"]}
    for row in scorecard:
        if row["quarters"] is None and "monthly" in row:
            mp = row.pop("monthly")
            qv = {q: round(sum(mp.get(m, 0.0) for m in ms), 2) for q, ms in q_map.items()}
            row["quarters"] = qv
            row["pos_q"] = sum(1 for q in qtrs if qv[q] > 0)

    data_blob = {
        "generated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M IST"),
        "qtrs": qtrs,
        "eq_series": eq_series,
        "scorecard": scorecard,
        "s2_wf_base": wf["strategy2"]["expanding_quarters"],
        "s2_wf_new": s2v2["wf_quarters_00_11"],
        "corr_matrix": s2v2["corr_matrix"],
        "slippage": s2v2["slippage_torture"],
        "s3_roll_labels": s3["D1/14d Base"]["roll3m_all_labels"],
        "s3_d1_roll": s3["D1/14d Base"]["roll3m_all_values"],
        "s3_d5_roll": s3["D5/14d Base"]["roll3m_all_values"],
        "s1_t2_roll": s1["DAM≥300 Close(t+2)"]["roll3m_values"],
        "s1_roll_labels": s1["DAM≥300 Close(t+2)"]["roll3m_labels"],
        "cfs24": cfs24,
    }

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MCX ELECDMBL Quant Research — Master Dashboard</title>
<style>
  :root {{
    --bg: #0b0f14; --panel: #121821; --panel2: #171f2b; --border: #253041;
    --text: #e6edf3; --muted: #8b9ab0; --green: #2ee59d; --red: #ff5d6c;
    --blue: #58a6ff; --amber: #f5b942; --purple: #bc8cff; --cyan: #39d0d8;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.45; }}
  .wrap {{ max-width: 1420px; margin: 0 auto; padding: 24px 20px 64px; }}
  header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end;
    gap: 16px; border-bottom: 1px solid var(--border); padding-bottom: 18px; margin-bottom: 22px; }}
  h1 {{ margin: 0; font-size: 24px; letter-spacing: -0.02em; }}
  .sub {{ color: var(--muted); font-size: 13px; margin-top: 4px; }}
  .badge {{ display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 11px;
    font-weight: 600; letter-spacing: 0.02em; }}
  .b-win {{ background: rgba(46,229,157,.14); color: var(--green); border: 1px solid rgba(46,229,157,.35); }}
  .b-watch {{ background: rgba(245,185,66,.14); color: var(--amber); border: 1px solid rgba(245,185,66,.35); }}
  .b-kill {{ background: rgba(255,93,108,.14); color: var(--red); border: 1px solid rgba(255,93,108,.35); }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin-bottom: 20px; }}
  .kpi {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
  .kpi .lbl {{ color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: .06em; }}
  .kpi .val {{ font-size: 22px; font-weight: 700; margin-top: 5px; font-variant-numeric: tabular-nums; }}
  .kpi .note {{ color: var(--muted); font-size: 11px; margin-top: 4px; }}
  .grid2 {{ display: grid; grid-template-columns: 1.35fr 1fr; gap: 16px; margin-bottom: 18px; }}
  .grid2eq {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 18px; }}
  @media (max-width: 1050px) {{ .grid2, .grid2eq {{ grid-template-columns: 1fr; }} }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px; margin-bottom: 18px; }}
  .card h2 {{ margin: 0 0 4px; font-size: 15px; font-weight: 600; }}
  .card .desc {{ color: var(--muted); font-size: 12px; margin-bottom: 12px; }}
  .pills {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }}
  .pill {{ background: var(--panel2); border: 1px solid var(--border); color: var(--muted);
    padding: 5px 10px; border-radius: 6px; font-size: 11.5px; cursor: pointer; }}
  .pill.active {{ color: var(--text); border-color: var(--blue); background: rgba(88,166,255,.15); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.2px; font-variant-numeric: tabular-nums; }}
  th, td {{ padding: 7px 9px; border-bottom: 1px solid #1d2633; text-align: right; white-space: nowrap; }}
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; font-size: 11px; text-transform: uppercase; letter-spacing: .04em; background: #0f151d; }}
  tr:hover td {{ background: rgba(255,255,255,.025); }}
  .pos {{ color: var(--green); }} .neg {{ color: var(--red); }} .warn {{ color: var(--amber); }}
  .callout {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 12px; }}
  .cbox {{ background: var(--panel2); border: 1px solid var(--border); border-left: 3px solid var(--amber); border-radius: 8px; padding: 12px 14px; font-size: 12.5px; }}
  .cbox.green {{ border-left-color: var(--green); }} .cbox.red {{ border-left-color: var(--red); }} .cbox.blue {{ border-left-color: var(--blue); }}
  .cbox strong {{ display: block; margin-bottom: 4px; font-size: 12.5px; }}
  .tooltip {{ position: fixed; pointer-events: none; background: #0b0f14ee; border: 1px solid var(--border);
    padding: 8px 10px; border-radius: 6px; font-size: 11.5px; color: var(--text); display: none; z-index: 99; }}
  .scroll {{ overflow-x: auto; }}
  svg {{ display: block; width: 100%; height: auto; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>MCX <code>ELECDMBL</code> Quant Research — Master Dashboard</h1>
      <div class="sub">Zero look-ahead &middot; Strict 3-month block walk-forward &middot; Real L1 Bid/Ask fills (373 zips) &middot; Exact MCX fees &middot; True daily MTM &middot; Updated {data_blob['generated_at']}</div>
    </div>
    <div style="display:flex;gap:8px;flex-wrap:wrap">
      <span class="badge b-win">3 Surviving Edges</span>
      <span class="badge b-watch">Live 2026-12 S3 MTM: −₹29.3k / −₹46.8k</span>
      <span class="badge b-kill">Roll-Jump Bug Fixed</span>
    </div>
  </header>

  <div class="kpis" id="kpiStrip"></div>

  <div class="card">
    <h2>1. Unified Daily-MTM Equity &amp; Drawdown Curves (2025-08 &rarr; 2026-12, Incl. Live Dec!)</h2>
    <div class="desc">Click pills to switch portfolios. Vertical dashed line marks <code>2026-12-01</code> (live open MTM stress test on Strategy 3).</div>
    <div class="pills" id="eqPills"></div>
    <svg id="eqSvg" viewBox="0 0 1200 320"></svg>
    <svg id="ddSvg" viewBox="0 0 1200 130" style="margin-top:6px"></svg>
  </div>

  <div class="grid2eq">
    <div class="card">
      <h2>2. Rolling 3-Month Window PnL (15 Windows, 2025-08..10 &rarr; 2026-10..12)</h2>
      <div class="desc">The live deployment test: profit/loss over every consecutive 3-month stretch.</div>
      <div class="pills" id="r3Pills"></div>
      <svg id="r3Svg" viewBox="0 0 640 260"></svg>
    </div>
    <div class="card">
      <h2>3. Strategy 2v2 Forecast Lift — 12 Untouched 3-Month Blocks (2024-Q1 &rarr; 2026-Q4)</h2>
      <div class="desc">Non-calendar residual <code>res_R²</code> (above weekday/seasonality): Old <code>F3_base</code> vs New <code>S2v2</code> (+Morning RTM 00–11 IST).</div>
      <svg id="s2WfSvg" viewBox="0 0 640 260"></svg>
    </div>
  </div>

  <div class="card">
    <h2>4. Quarter-by-Quarter 3-Month Walk-Forward Scorecard (1 Lot = 50 MWh, Real Bid/Ask)</h2>
    <div class="desc"><code>2026-Q4</code> includes live open MTM mark on <code>2026-12</code> Strategy 3 as of <code>2026-12-18</code> close (<code>₹5,993/MWh</code>).</div>
    <div class="scroll"><table id="scoreTbl"></table></div>
  </div>

  <div class="grid2eq">
    <div class="card">
      <h2>5. Daily-MTM Correlation Matrix (2025-08 &rarr; 2026-12)</h2>
      <div class="desc">S3 (monthly BOM anchor) is virtually orthogonal / slightly negative vs S1 &amp; S2v2 (<code>r = −0.12 to +0.10</code>).</div>
      <div class="scroll"><table id="corrTbl"></table></div>
    </div>
    <div class="card">
      <h2>6. Strategy 2v2 Slippage Torture Test (Extra ₹/MWh per Leg)</h2>
      <div class="desc">On top of real L1 Bid/Ask spreads &amp; exact MCX fees (<code>00–11 IST, |ŷ|≥350 → Close(t+1)</code>, <code>n=54</code>).</div>
      <svg id="slipSvg" viewBox="0 0 640 230"></svg>
    </div>
  </div>

  <div class="card" id="cfsCard" style="display:none">
    <h2>7. NOAA CFSv2 Backfill Upgrade — 00Z Pre-Dawn vs True 24h Mean (2022-04 &rarr; 2026-12)</h2>
    <div class="desc">Unlocking true 24-hour <code>DSWRF</code> (solar) and daily-mean <code>T2m</code> from <code>*.avrg.grib.grb2</code>.</div>
    <div id="cfsBody" style="font-size:12.5px"></div>
  </div>

  <div class="card">
    <h2>Key Research Notes, Live Calls &amp; Audit Catches</h2>
    <div class="callout">
      <div class="cbox green">
        <strong>Winning 3-Edge Architecture</strong>
        <b>S1 (14:00 D-1 DAM)</b>: 6/6 pos Qs, 15/15 rolling 3m (<code>+₹287.3k</code> t+2; Penny+1t saves <code>+₹1.58/MWh</code>).<br>
        <b>S2v2 (11:45 Morning RTM 00–09/11)</b>: 6/6 pos Qs, <code>+₹111.4k</code> (<code>00–09, p=0.0096</code>).<br>
        <b>S3 (BOM Day 1–5 Anchor)</b>: <code>+₹256.4k</code> D1 / <code>+₹180.8k</code> D5 (incl. live Dec loss).<br>
        <b>Combined 3L Portfolio</b>: <b>+₹555.7k (D-Sh +3.08, MaxDD −₹52.6k, 15/15 pos 3m!)</b>.
      </div>
      <div class="cbox blue">
        <strong>Live Forward Signals (as of Dec 20, 2026)</strong>
        <b>Mon 2026-12-21 DAM (Sun=₹6,718):</b> S2v2 predicts <b>+₹625 → ₹7,342/MWh</b> (old F3_base: +₹420 → ₹7,137).<br>
        <b>Dec 2026 ELECDMBL (close ₹5,993):</b> Live S3 SHORT from Day 1 (<code>₹5,064</code>) is <b>−₹46.8k open MTM</b> (Day 5: −₹29.3k; SL ₹350 caps D1 at <b>−₹18.3k</b>).<br>
        <b>WeatherNext 3:</b> Late-Dec cold wave (NRLDC 16.1→12.3°C).
      </div>
      <div class="cbox red">
        <strong>Audit Catches &amp; Killed Ideas</strong>
        <b>Roll-jump bug caught &amp; fixed:</b> Old S2 pre-12 scripts used <code>.shift(-1)</code> without <code>.over("ticker")</code> (inflated PnL by +₹111k on 6 expiry rolls!). Fixed everywhere.<br>
        <b>Killed:</b> Standalone L1 alpha (<code>−₹5 to −₹7/MWh</code>), S4 MeanRev (<code>−₹130k, 0/6 Q</code>), S4b Mom (76% one-quarter Q4 outlier), naive <code>1/rem_days</code> S2 sizing, DoW/overnight/expiry-week rules.
      </div>
    </div>
  </div>
</div>
<div class="tooltip" id="tip"></div>

<script>
const D = {json.dumps(data_blob)};
const fmtRs = v => (v < 0 ? '−₹' : (v > 0 ? '+₹' : '₹')) + Math.round(Math.abs(v)).toLocaleString('en-IN');
const fmtK = v => (v < 0 ? '−₹' : '₹') + (Math.abs(v)/1000).toFixed(0) + 'k';
const tip = document.getElementById('tip');
const showTip = (e, html) => {{ tip.innerHTML = html; tip.style.display = 'block'; tip.style.left = (e.clientX+14)+'px'; tip.style.top = (e.clientY+12)+'px'; }};
const hideTip = () => {{ tip.style.display = 'none'; }};

// KPIs
const bestP = D.eq_series["S2v2+S1-t2+S3 (3L)"];
const kpis = [
  ["Best 3-Edge Portfolio (All 17m)", fmtRs(bestP.all17_rs), "Comp16: " + fmtRs(bestP.comp16_rs) + " (incl. live Dec)", "pos"],
  ["Daily-MTM Sharpe (All17 / Comp16)", "+"+bestP.d_sh_17.toFixed(2)+" / +"+bestP.d_sh_16.toFixed(2), "3 lots total · real Bid/Ask", "pos"],
  ["True Daily-MTM Max DD", fmtRs(bestP.max_dd_17), "Worst 3m: " + fmtRs(bestP.roll3m_summary.min), "warn"],
  ["Rolling 3-Month Positivity", bestP.roll3m_summary.pos+"/"+bestP.roll3m_summary.n+" (100%)", "Median 3m: " + fmtRs(bestP.roll3m_summary.med), "pos"],
  ["S2v2 (00–09, 4h buf) 6/6 Q", fmtRs(111433), "Old F3_base: +₹7,925 (killed)", "pos"],
  ["Live Dec 2026 S3 (D5 / D1)", "−₹29.3k / −₹46.8k", "SL ₹350 cuts D1 to −₹18.3k", "neg"],
];
document.getElementById('kpiStrip').innerHTML = kpis.map(k =>
  `<div class="kpi"><div class="lbl">${{k[0]}}</div><div class="val ${{k[3]}}">${{k[1]}}</div><div class="note">${{k[2]}}</div></div>`
).join('');

// Equity & Drawdown Chart
const eqNames = Object.keys(D.eq_series);
const eqColors = ["#2ee59d", "#39d0d8", "#58a6ff", "#bc8cff", "#f5b942", "#ff9f5a", "#e879f9"];
let activeEq = eqNames[0];
const eqPills = document.getElementById('eqPills');
eqNames.forEach((nm, i) => {{
  const b = document.createElement('button');
  b.className = 'pill' + (i===0?' active':'');
  b.textContent = nm;
  b.onclick = () => {{ activeEq = nm; [...eqPills.children].forEach(c=>c.classList.remove('active')); b.classList.add('active'); drawEq(); }};
  eqPills.appendChild(b);
}});

function drawEq() {{
  const s = D.eq_series[activeEq];
  const dates = s.daily_dates, vals = s.daily_cum_rs;
  const n = vals.length;
  const W=1200, H=320, pl=68, pr=24, pt=18, pb=28;
  let mn = Math.min(0, ...vals), mx = Math.max(1000, ...vals);
  const pad = (mx-mn)*0.08; mn -= pad; mx += pad;
  const x = i => pl + (i/(n-1))*(W-pl-pr);
  const y = v => pt + (1-(v-mn)/(mx-mn))*(H-pt-pb);
  let grid = '';
  for (let k=0;k<=4;k++) {{
    const gv = mn + k*(mx-mn)/4;
    grid += `<line x1="${{pl}}" y1="${{y(gv)}}" x2="${{W-pr}}" y2="${{y(gv)}}" stroke="#1e2836"/>`;
    grid += `<text x="${{pl-8}}" y="${{y(gv)+4}}" fill="#8b9ab0" font-size="11" text-anchor="end">${{fmtK(gv)}}</text>`;
  }}
  // zero line
  grid += `<line x1="${{pl}}" y1="${{y(0)}}" x2="${{W-pr}}" y2="${{y(0)}}" stroke="#3a4a60" stroke-dasharray="3,3"/>`;
  // Live Dec marker
  const liveIdx = dates.findIndex(d => d >= '2026-12-01');
  if (liveIdx > 0) {{
    grid += `<rect x="${{x(liveIdx)}}" y="${{pt}}" width="${{W-pr-x(liveIdx)}}" height="${{H-pt-pb}}" fill="rgba(255,93,108,0.06)"/>`;
    grid += `<line x1="${{x(liveIdx)}}" y1="${{pt}}" x2="${{x(liveIdx)}}" y2="${{H-pb}}" stroke="#ff5d6c" stroke-dasharray="4,4"/>`;
    grid += `<text x="${{x(liveIdx)+6}}" y="${{pt+14}}" fill="#ff8f9a" font-size="11">LIVE 2026-12</text>`;
  }}
  const path = vals.map((v,i)=> (i?'L':'M')+x(i).toFixed(1)+','+y(v).toFixed(1)).join(' ');
  const area = path + ` L${{x(n-1).toFixed(1)}},${{y(0).toFixed(1)}} L${{x(0).toFixed(1)}},${{y(0).toFixed(1)}} Z`;
  // X labels
  let xl = '';
  const step = Math.floor(n/8);
  for (let i=0;i<n;i+=step) xl += `<text x="${{x(i)}}" y="${{H-8}}" fill="#8b9ab0" font-size="10.5" text-anchor="middle">${{dates[i].slice(0,7)}}</text>`;
  const col = eqColors[eqNames.indexOf(activeEq) % eqColors.length];
  document.getElementById('eqSvg').innerHTML = `${{grid}}
    <path d="${{area}}" fill="${{col}}" fill-opacity="0.10"/>
    <path d="${{path}}" fill="none" stroke="${{col}}" stroke-width="2.2"/>
    ${{xl}}
    <rect id="eqHit" x="${{pl}}" y="${{pt}}" width="${{W-pl-pr}}" height="${{H-pt-pb}}" fill="transparent"/>`;
  document.getElementById('eqHit').onmousemove = e => {{
    const rect = e.target.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left)/rect.width));
    const idx = Math.round(frac*(n-1));
    showTip(e, `<b>${{dates[idx]}}</b><br>${{activeEq}}: <b>${{fmtRs(vals[idx])}}</b>`);
  }};
  document.getElementById('eqHit').onmouseleave = hideTip;

  // Drawdown
  let pk = 0; const dds = vals.map(v => {{ if (v>pk) pk=v; return v-pk; }});
  const dmn = Math.min(-5000, ...dds)*1.12;
  const DH=130, dpt=10, dpb=20;
  const dy = v => dpt + (1-(v-dmn)/(0-dmn))*(DH-dpt-dpb);
  let dgrid = `<line x1="${{pl}}" y1="${{dy(0)}}" x2="${{W-pr}}" y2="${{dy(0)}}" stroke="#3a4a60"/>`;
  for (const g of [dmn/2, dmn]) dgrid += `<line x1="${{pl}}" y1="${{dy(g)}}" x2="${{W-pr}}" y2="${{dy(g)}}" stroke="#1e2836"/>`+
    `<text x="${{pl-8}}" y="${{dy(g)+4}}" fill="#8b9ab0" font-size="10.5" text-anchor="end">${{fmtK(g)}}</text>`;
  const dp = dds.map((v,i)=>(i?'L':'M')+x(i).toFixed(1)+','+dy(v).toFixed(1)).join(' ');
  const da = dp + ` L${{x(n-1)}},${{dy(0)}} L${{x(0)}},${{dy(0)}} Z`;
  document.getElementById('ddSvg').innerHTML = `${{dgrid}}<path d="${{da}}" fill="#ff5d6c" fill-opacity="0.22"/><path d="${{dp}}" fill="none" stroke="#ff5d6c" stroke-width="1.6"/>`+
    `<text x="${{pl+6}}" y="${{DH-6}}" fill="#8b9ab0" font-size="10.5">Daily-MTM Drawdown (Max: ${{fmtRs(Math.min(...dds))}})</text>`;
}}
drawEq();

// Rolling 3-Month Bars
const r3Map = {{
  "S2v2+S1-t2+S3 (3L)": {{ lbls: D.eq_series["S2v2+S1-t2+S3 (3L)"].roll3m_labels, vals: D.eq_series["S2v2+S1-t2+S3 (3L)"].roll3m_values }},
  "S1-t2+S3 D5 (2L)": {{ lbls: D.eq_series["S1-t2+S3 D5 (2L)"].roll3m_labels, vals: D.eq_series["S1-t2+S3 D5 (2L)"].roll3m_values }},
  "S1-DAM t+2 (1L)": {{ lbls: D.s1_roll_labels, vals: D.s1_t2_roll }},
  "S3 D1/14d (1L)": {{ lbls: D.s3_roll_labels, vals: D.s3_d1_roll }},
  "S3 D5/14d (1L)": {{ lbls: D.s3_roll_labels, vals: D.s3_d5_roll }},
}};
let activeR3 = "S2v2+S1-t2+S3 (3L)";
const r3Pills = document.getElementById('r3Pills');
Object.keys(r3Map).forEach((nm, i) => {{
  const b = document.createElement('button'); b.className='pill'+(i===0?' active':''); b.textContent=nm;
  b.onclick = () => {{ activeR3=nm; [...r3Pills.children].forEach(c=>c.classList.remove('active')); b.classList.add('active'); drawR3(); }};
  r3Pills.appendChild(b);
}});
function drawR3() {{
  const {{lbls, vals}} = r3Map[activeR3];
  const W=640, H=260, pl=56, pr=14, pt=16, pb=52;
  const mn = Math.min(0, ...vals)*1.12, mx = Math.max(1000, ...vals)*1.12;
  const y = v => pt + (1-(v-mn)/(mx-mn))*(H-pt-pb);
  const bw = (W-pl-pr)/vals.length;
  let s = `<line x1="${{pl}}" y1="${{y(0)}}" x2="${{W-pr}}" y2="${{y(0)}}" stroke="#3a4a60"/>`;
  for (let k=0;k<=4;k++) {{ const gv = mn+k*(mx-mn)/4; s += `<line x1="${{pl}}" y1="${{y(gv)}}" x2="${{W-pr}}" y2="${{y(gv)}}" stroke="#1e2836"/><text x="${{pl-6}}" y="${{y(gv)+3}}" fill="#8b9ab0" font-size="10" text-anchor="end">${{fmtK(gv)}}</text>`; }}
  vals.forEach((v,i) => {{
    const bx = pl + i*bw + bw*0.14, w = bw*0.72;
    const by = v>=0 ? y(v) : y(0), bh = Math.max(2, Math.abs(y(v)-y(0)));
    const col = v>=0 ? '#2ee59d' : '#ff5d6c';
    s += `<rect x="${{bx}}" y="${{by}}" width="${{w}}" height="${{bh}}" rx="2" fill="${{col}}" fill-opacity="0.82" onmousemove="showTip(event,'<b>${{lbls[i]}}</b><br>${{fmtRs(v)}}')" onmouseleave="hideTip()"/>`;
    if (i%2===0 || i===vals.length-1) s += `<text x="${{bx+w/2}}" y="${{H-pb+14}}" fill="#8b9ab0" font-size="9" text-anchor="end" transform="rotate(-38 ${{bx+w/2}} ${{H-pb+14}})">${{lbls[i]}}</text>`;
  }});
  document.getElementById('r3Svg').innerHTML = s;
}}
drawR3();

// Strategy 2v2 Forecast Lift across 12 untouched 3-month blocks
(function() {{
  const b = D.s2_wf_base, n = D.s2_wf_new;
  const W=640, H=260, pl=46, pr=16, pt=22, pb=42;
  const mx = 0.60, mn = 0.0;
  const y = v => pt + (1-(v-mn)/(mx-mn))*(H-pt-pb);
  const bw = (W-pl-pr)/b.length;
  let s = `<text x="${{pl}}" y="13" fill="#8b9ab0" font-size="10.5"><tspan fill="#58a6ff">&#9632;</tspan> Old F3_base &nbsp; <tspan fill="#2ee59d">&#9632;</tspan> New S2v2 (+Morning RTM 00–11 IST)</text>`;
  for (let k=0;k<=3;k++) {{ const gv=k*0.2; s += `<line x1="${{pl}}" y1="${{y(gv)}}" x2="${{W-pr}}" y2="${{y(gv)}}" stroke="#1e2836"/><text x="${{pl-6}}" y="${{y(gv)+3}}" fill="#8b9ab0" font-size="10" text-anchor="end">${{gv.toFixed(1)}}</text>`; }}
  b.forEach((r,i) => {{
    const nr = n[i];
    const gx = pl + i*bw + 4, w = (bw-10)/2;
    s += `<rect x="${{gx}}" y="${{y(Math.max(0,r.res_r2))}}" width="${{w}}" height="${{y(0)-y(Math.max(0,r.res_r2))}}" fill="#58a6ff" fill-opacity="0.72" onmousemove="showTip(event,'<b>${{r.qtr}} Old F3_base</b><br>res_R²: +${{r.res_r2.toFixed(3)}}<br>MAE: ₹${{r.mae_blend}}')" onmouseleave="hideTip()"/>`;
    s += `<rect x="${{gx+w+2}}" y="${{y(Math.max(0,nr.res_r2))}}" width="${{w}}" height="${{y(0)-y(Math.max(0,nr.res_r2))}}" fill="#2ee59d" fill-opacity="0.88" onmousemove="showTip(event,'<b>${{nr.qtr}} New S2v2</b><br>res_R²: +${{nr.res_r2.toFixed(3)}}<br>MAE: ₹${{nr.mae}}')" onmouseleave="hideTip()"/>`;
    s += `<text x="${{gx+w}}" y="${{H-pb+14}}" fill="#8b9ab0" font-size="9.5" text-anchor="middle">${{r.qtr.slice(2)}}</text>`;
  }});
  document.getElementById('s2WfSvg').innerHTML = s;
}})();

// Scorecard Table
(function() {{
  const hdr = `<thead><tr><th>Group</th><th>Strategy / Variant</th><th>Status</th><th>n</th>` +
    D.qtrs.map(q=>`<th>${{q.slice(2)}}</th>`).join('') +
    `<th>Total ₹</th><th>Pos Q</th><th>Roll3m</th><th>D-Sh</th><th>MaxDD</th></tr></thead>`;
  const rows = D.scorecard.map(r => {{
    const badge = r.status==='winner' ? '<span class="badge b-win">WIN</span>' : (r.status==='watch' ? '<span class="badge b-watch">WATCH</span>' : '<span class="badge b-kill">KILL</span>');
    const qcells = D.qtrs.map(q => {{ const v = r.quarters[q]||0; return `<td class="${{v>0?'pos':(v<0?'neg':'')}}">${{fmtRs(v)}}</td>`; }}).join('');
    return `<tr><td>${{r.group}}</td><td><b>${{r.name}}</b></td><td>${{badge}}</td><td>${{r.n}}</td>${{qcells}}` +
      `<td class="${{r.total>=0?'pos':'neg'}}"><b>${{fmtRs(r.total)}}</b></td><td>${{r.pos_q}}/6</td><td>${{r.roll3}}</td>` +
      `<td>${{r.sh ? (r.sh>0?'+':'')+r.sh.toFixed(2) : '—'}}</td><td class="neg">${{r.dd ? fmtRs(r.dd) : '—'}}</td></tr>`;
  }}).join('');
  document.getElementById('scoreTbl').innerHTML = hdr + `<tbody>${{rows}}</tbody>`;
}})();

// Correlation Matrix Heatmap
(function() {{
  const ks = Object.keys(D.corr_matrix);
  const bg = v => {{
    if (v >= 0.99) return 'rgba(139,154,176,.18)';
    if (v > 0) return `rgba(88,166,255,${{(Math.abs(v)*0.65).toFixed(2)}})`;
    return `rgba(46,229,157,${{(Math.abs(v)*0.85+0.08).toFixed(2)}})`;
  }};
  let h = `<thead><tr><th></th>` + ks.map(k=>`<th>${{k}}</th>`).join('') + `</tr></thead><tbody>`;
  ks.forEach(a => {{
    h += `<tr><td><b>${{a}}</b></td>` + ks.map(b => {{
      const v = D.corr_matrix[a][b];
      return `<td style="background:${{bg(v)}};text-align:center">${{v>=0?'+':''}}${{v.toFixed(3)}}</td>`;
    }}).join('') + `</tr>`;
  }});
  document.getElementById('corrTbl').innerHTML = h + `</tbody>`;
}})();

// Slippage Torture Bars
(function() {{
  const sl = D.slippage;
  const W=640, H=230, pl=60, pr=18, pt=18, pb=34;
  const mx = Math.max(...sl.map(x=>x.total_rs))*1.15;
  const y = v => pt + (1-v/mx)*(H-pt-pb);
  const bw = (W-pl-pr)/sl.length;
  let s = `<line x1="${{pl}}" y1="${{y(0)}}" x2="${{W-pr}}" y2="${{y(0)}}" stroke="#3a4a60"/>`;
  sl.forEach((d,i) => {{
    const bx = pl+i*bw+bw*0.18, w = bw*0.64, by = y(d.total_rs), bh = y(0)-by;
    s += `<rect x="${{bx}}" y="${{by}}" width="${{w}}" height="${{bh}}" rx="3" fill="#58a6ff" fill-opacity="0.82"/>`;
    s += `<text x="${{bx+w/2}}" y="${{by-5}}" fill="#e6edf3" font-size="10.5" text-anchor="middle">${{fmtK(d.total_rs)}}</text>`;
    s += `<text x="${{bx+w/2}}" y="${{H-12}}" fill="#8b9ab0" font-size="10.5" text-anchor="middle">+₹${{d.slip_leg}}/leg</text>`;
  }});
  document.getElementById('slipSvg').innerHTML = s;
}})();

// Optional CFSv2 24h comparison card
if (D.cfs24) {{
  document.getElementById('cfsCard').style.display = 'block';
  document.getElementById('cfsBody').innerHTML = D.cfs24.html_summary || JSON.stringify(D.cfs24);
}}
</script>
</body>
</html>
"""
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Saved {OUT_HTML} ({OUT_HTML.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
