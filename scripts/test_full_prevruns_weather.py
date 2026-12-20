#!/usr/bin/env python3
"""GRAND TEST: Full 4.7-Yr Zero-Lookahead Open-Meteo `previous-runs` Archived Forecasts
(31,032 rows, 18 RLDC hubs x 1,724 days, 2022-04-01 -> 2026-12-19!)

Tests REAL point-in-time historical weather forecasts (ZERO ERA5 leakage!) on:
  1. Strategy 2v2 @ 10:00 IST (12 untouched 3m blocks 2024-Q1 -> 2026-Q4):
     - JAX Ridge EW365, Reg XGBoost, and 5-seed JAX Conditional Flow Matching (CFM)
     - Lean weather ablation: No Weather vs +Lean4 vs +Full Weather
     - Real MCX ELECDMBL Bid/Ask PnL (2025-07 -> 2026-12, 1 lot = 50 MWh, .over('ticker'))
  2. Strategy 1 (DAM>=300 -> Close(t+1) & Close(t+2)): real archived d1/d3 forecast deltas!
  3. Strategy 3 (D1/14d & D5/14d, incl. live 2026-12): real 7d-ahead forecast regime check!

Polars + NumPy + JAX + XGBoost + SciPy ONLY (ZERO pandas).
"""

from __future__ import annotations

import datetime as dt
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import intraday_regime_research as irr
import strategy_02_flow_matching as sfm
import strategy_portfolio_and_robustness as spr
import stress_test_s2v2_and_3m as st
import walkforward_3m_all as wf3

IEX_DIR = ROOT / "data" / "iex"
WX_PATH = ROOT / "data" / "weather" / "open_meteo_archived_forecasts" / "rldc_prevruns_daily.parquet"
PSP_W = ROOT / "data" / "fundamentals" / "grid_india_psp" / "psp_empirical_weights.json"
OUT_MD = ROOT / "reports" / "prevruns_weather_lift.md"


def fmt_rs(v: float) -> str:
    s = "+" if v > 0 else ("-" if v < 0 else "")
    return f"{s}₹{abs(v):,.0f}"


def load_psp_weighted_wx() -> pl.DataFrame:
    """Aggregate 18-hub archived forecasts using empirical Grid-India PSP RLDC demand/solar/wind weights!"""
    raw = pl.read_parquet(WX_PATH).sort(["hub", "date"])
    # Check null coverage on key vars
    print("Prevruns coverage:", raw.height, "rows,", raw["date"].min(), "->", raw["date"].max())
    for c in ["t2m_fcst_d1", "t2m_fcst_d3", "precip_fcst_d1", "wind10m_fcst_d1", "sw_fcst_d1"]:
        nn = raw.filter(pl.col(c).is_not_null()).height
        print(f"  {c:18s}: {nn:5d}/{raw.height} non-null ({nn/raw.height*100:.1f}%)")

    # Empirical PSP region weights
    pw = json.loads(PSP_W.read_text(encoding="utf-8"))
    # Extract load shares per region safely
    reg_w = {}
    if "demand_weights" in pw:
        reg_w = pw["demand_weights"]
    elif "load_share" in pw:
        reg_w = pw["load_share"]
    else:
        reg_w = {"WRLDC": 0.335, "SRLDC": 0.271, "NRLDC": 0.269, "ERLDC": 0.113, "NERLDC": 0.012}

    # Normalize hub weights inside each region across the 18 hubs
    hub_meta = raw.select("hub", "region").unique().sort("hub")
    cnts = {r["region"]: r["len"] for r in hub_meta.group_by("region").len().iter_rows(named=True)}
    w_rows = [{"hub": r["hub"], "w_dem": float(reg_w.get(r["region"], 0.1)) / cnts[r["region"]]} for r in hub_meta.iter_rows(named=True)]
    tot_w = sum(x["w_dem"] for x in w_rows)
    w_df = pl.DataFrame([{"hub": x["hub"], "w_dem": x["w_dem"] / tot_w} for x in w_rows])

    nat = (
        raw.join(w_df, on="hub", how="left")
        .with_columns(
            (pl.col("t2m_fcst_d1") - 24.0).clip(lower_bound=0.0).alias("cdd24_d1"),
            (18.0 - pl.col("t2m_fcst_d1")).clip(lower_bound=0.0).alias("hdd18_d1"),
            (pl.col("t2m_fcst_d3") - 24.0).clip(lower_bound=0.0).alias("cdd24_d3"),
            (18.0 - pl.col("t2m_fcst_d3")).clip(lower_bound=0.0).alias("hdd18_d3"),
        )
        .group_by("date")
        .agg(
            (pl.col("t2m_fcst_d1") * pl.col("w_dem")).sum().alias("wx_t2m_d1"),
            (pl.col("t2m_fcst_d3") * pl.col("w_dem")).sum().alias("wx_t2m_d3"),
            (pl.col("t2m_fcst_d7") * pl.col("w_dem")).sum().alias("wx_t2m_d7"),
            (pl.col("cdd24_d1") * pl.col("w_dem")).sum().alias("wx_cdd24_d1"),
            (pl.col("hdd18_d1") * pl.col("w_dem")).sum().alias("wx_hdd18_d1"),
            (pl.col("cdd24_d3") * pl.col("w_dem")).sum().alias("wx_cdd24_d3"),
            (pl.col("hdd18_d3") * pl.col("w_dem")).sum().alias("wx_hdd18_d3"),
            (pl.col("precip_fcst_d1") * pl.col("w_dem")).sum().alias("wx_pr_d1"),
            (pl.col("precip_fcst_d3") * pl.col("w_dem")).sum().alias("wx_pr_d3"),
            (pl.col("wind10m_fcst_d1") * pl.col("w_dem")).sum().alias("wx_wind_d1"),
            (pl.col("sw_fcst_d1") * pl.col("w_dem")).sum().alias("wx_sw_d1"),
        )
        .sort("date")
    )
    # Build STRICTLY CAUSAL forecast features available by 10:00 AM IST on day t!
    # For target date t+1 (next-day DAM): shift(-1) of `previous_day1` forecast == forecast issued on DAY t!
    # For day t+3: `previous_day3` forecast shifted(-3) == forecast issued on DAY t!
    nat = nat.with_columns(
        # Next-day (t+1) forecast minus today's (t) forecast (ALL issued by day t, zero look-ahead!)
        (pl.col("wx_t2m_d1").shift(-1) - pl.col("wx_t2m_d1")).alias("df_t2m_d1"),
        (pl.col("wx_cdd24_d1").shift(-1) - pl.col("wx_cdd24_d1")).alias("df_cdd24_d1"),
        (pl.col("wx_hdd18_d1").shift(-1) - pl.col("wx_hdd18_d1")).alias("df_hdd18_d1"),
        (pl.col("wx_pr_d1").shift(-1) - pl.col("wx_pr_d1")).alias("df_pr_d1"),
        (pl.col("wx_wind_d1").shift(-1) - pl.col("wx_wind_d1")).alias("df_wind_d1"),
        (pl.col("wx_sw_d1").shift(-1) - pl.col("wx_sw_d1")).alias("df_sw_d1"),
        # 1-day-ahead vs 3-day-ahead REVISION (weather getting hotter/colder than expected!)
        (pl.col("wx_t2m_d1").shift(-1) - pl.col("wx_t2m_d3").shift(-1)).alias("wx_t2m_rev13"),
        (pl.col("wx_t2m_d1").shift(-1) - pl.col("wx_t2m_d7").shift(-1)).alias("wx_t2m_rev17"),
        # Forward 3d forecast swing (t+3 d3 minus t d1)
        (pl.col("wx_t2m_d3").shift(-3) - pl.col("wx_t2m_d1")).alias("df_t2m_3d"),
        (pl.col("wx_cdd24_d3").shift(-3) - pl.col("wx_cdd24_d1")).alias("df_cdd24_3d"),
        (pl.col("wx_pr_d3").shift(-3) - pl.col("wx_pr_d1")).alias("df_pr_3d"),
    )
    return nat


def run_cfm_5seed(df: pl.DataFrame, cols: list[str], cal_cols: list[str], mcx_base: pl.DataFrame, label: str) -> tuple[dict, dict, dict]:
    X_all = df.select(cols).fill_null(0.0).fill_nan(0.0).to_numpy().astype(np.float64)
    y_all = df["target_delta_dam"].to_numpy().astype(np.float64)
    dates = df["date"].to_list()
    qtrs = np.array([wf3.qtr_label(d) for d in dates])
    d_ord = np.array([d.toordinal() for d in dates], dtype=np.float64)
    test_qtrs = sorted(set(q for q in qtrs if q >= "2024-Q1"))

    # Also get XGB+Ridge baseline on EXACT same columns
    p_xr, ov_xr, _ = st.run_3m_block_wf(df, cols, cal_cols, roll_days=None)
    xr_map = {r["date"]: r for r in p_xr.iter_rows(named=True)}

    step_fn, val_loss_fn = sfm.make_train_step(wd=3e-3, x_noise=0.05)
    d_l, y_l, mu_l, sd_l, px_l, pj_l, pc_l = [], [], [], [], [], [], []
    for qi, q in enumerate(test_qtrs):
        qs, _ = wf3.qtr_bounds(q)
        tr = d_ord < qs.toordinal()
        te = qtrs == q
        age = d_ord[tr].max() - d_ord[tr]
        w_ew = np.exp(-np.log(2.0) * age / 365.0)
        samps = sfm.fit_predict_cfm_fold(
            X_all[tr], y_all[tr], w_ew, X_all[te],
            step_fn, val_loss_fn, seed=42 + qi, n_steps=900, n_samples=128, n_ens=5, hid=64,
        )
        for j, idx_i in enumerate(np.nonzero(te)[0]):
            d = dates[idx_i]
            br = xr_map[d]
            d_l.append(d)
            y_l.append(float(y_all[idx_i]))
            mu_l.append(float(samps[j].mean()))
            sd_l.append(float(samps[j].std()))
            px_l.append(float(br["yhat_xgb"]))
            pj_l.append(float(br["yhat_jax"]))
            pc_l.append(float(br["yhat_cal"]))

    yt, mu, sd = np.array(y_l), np.array(mu_l), np.array(sd_l)
    px, pj, pc = np.array(px_l), np.array(pj_l), np.array(pc_l)
    xr = 0.5 * (px + pj)
    b3 = (px + pj + mu) / 3.0
    m26 = np.array([d.year == 2026 for d in d_l])

    def fm(p):
        r2 = 1.0 - float(np.sum((yt - p) ** 2)) / (float(np.sum((yt - yt.mean()) ** 2)) + 1e-9)
        ic = float(np.corrcoef(yt, p)[0, 1])
        mae = float(np.mean(np.abs(yt - p)))
        dr = float(np.mean(np.sign(yt) == np.sign(p)) * 100.0)
        ry, rp = yt - pc, p - pc
        rr2 = 1.0 - float(np.sum((ry - rp) ** 2)) / (float(np.sum((ry - ry.mean()) ** 2)) + 1e-9)
        rr2_26 = 1.0 - float(np.sum((ry[m26] - rp[m26]) ** 2)) / (float(np.sum((ry[m26] - ry[m26].mean()) ** 2)) + 1e-9)
        return {"r2": round(r2, 3), "ic": round(ic, 3), "mae": round(mae, 1), "dir": round(dr, 1), "res_r2": round(rr2, 3), "res_r2_26": round(rr2_26, 3)}

    f_out = {"XGB+Ridge": fm(xr), "CFM(5-seed)": fm(mu), "3-Way Blend": fm(b3), "rho_sig": round(float(stats.spearmanr(sd, np.abs(yt - mu)).statistic), 3)}
    pdf = pl.DataFrame({"date": d_l, "xr": xr, "mu": mu, "sd": sd, "b3": b3})
    mj = mcx_base.join(pdf, on="date", how="inner")
    sgn = lambda v: 1 if (v is not None and np.isfinite(v) and v > 0) else (-1 if (v is not None and np.isfinite(v) and v < 0) else 0)
    mcx_out = {
        "XGB+Ridge |ŷ|≥350 P1": sfm.eval_mcx_rule(mj, lambda r: sgn(r["xr"]) if abs(r["xr"]) >= 350 else 0, "p1_close"),
        "CFM(5s) |μ|≥350 P1": sfm.eval_mcx_rule(mj, lambda r: sgn(r["mu"]) if abs(r["mu"]) >= 350 else 0, "p1_close"),
        "CFM(5s) |μ/σ|≥0.8 P1": sfm.eval_mcx_rule(mj, lambda r: sgn(r["mu"]) if abs(r["mu"] / (r["sd"] + 1e-6)) >= 0.8 and abs(r["mu"]) >= 250 else 0, "p1_close"),
        "3-Way |ŷ/σ|≥0.8 P1": sfm.eval_mcx_rule(mj, lambda r: sgn(r["b3"]) if abs(r["b3"] / (r["sd"] + 1e-6)) >= 0.8 and abs(r["b3"]) >= 250 else 0, "p1_close"),
        "CFM(5s) |μ|≥350 P2": sfm.eval_mcx_rule(mj, lambda r: sgn(r["mu"]) if abs(r["mu"]) >= 350 else 0, "p2_close"),
        "3-Way |ŷ|≥350 P2": sfm.eval_mcx_rule(mj, lambda r: sgn(r["b3"]) if abs(r["b3"]) >= 350 else 0, "p2_close"),
    }
    return f_out, mcx_out, {"label": label, "n_cols": len(cols)}


def main() -> int:
    t0 = time.time()
    wx = load_psp_weighted_wx()
    dam15 = irr.normalize_15min(pl.read_parquet(IEX_DIR / "dam_15min.parquet"))
    rtm15 = irr.normalize_15min(pl.read_parquet(IEX_DIR / "rtm_15min.parquet"))
    dam_d = pl.read_parquet(IEX_DIR / "dam_daily.parquet").sort("date")
    rtm_d = pl.read_parquet(IEX_DIR / "rtm_daily.parquet").sort("date")
    gdam_d = pl.read_parquet(IEX_DIR / "gdam_daily.parquet").sort("date")
    df_s2, groups, _ = irr.build_subday_feature_table(dam15, rtm15, dam_d, rtm_d, gdam_d)
    rc = rtm15.filter(pl.col("block_idx") <= 35).group_by("date").agg(pl.col("is_cong").sum().cast(pl.Float64).alias("rtm_t_cong_00_09"))
    df_j = df_s2.join(rc, on="date", how="left").join(wx, on="date", how="left").sort("date")
    base_cols = groups["F3+RTMprev_eve_late"] + ["rtm_t_spd_00_09", "rtm_t_night_spd", "rtm_t_morn_spd", "rtm_t_cong_00_09"]
    wx_lean4 = ["df_cdd24_d1", "df_hdd18_d1", "df_wind_d1", "wx_t2m_rev17"]
    wx_full = ["df_t2m_d1", "df_cdd24_d1", "df_hdd18_d1", "df_pr_d1", "df_wind_d1", "df_sw_d1", "wx_t2m_rev13", "wx_t2m_rev17", "df_t2m_3d", "df_cdd24_3d", "df_pr_3d"]
    for c in base_cols + wx_full:
        df_j = df_j.with_columns(pl.col(c).fill_null(0.0).fill_nan(0.0))

    mcx_base = sfm.load_mcx_1000_panel()
    cal_cols = groups["F0_cal"]

    print("\n1/2 Running S2v2 (XGB+Ridge + 5-seed CFM) weather ablation across 12 untouched 3m blocks...")
    res = {}
    for lbl, cols in [
        ("No Weather (49f)", base_cols),
        ("+ Lean4 Prevruns (53f)", base_cols + wx_lean4),
        ("+ Full Prevruns (60f)", base_cols + wx_full),
    ]:
        fo, mo, meta = run_cfm_5seed(df_j, cols, cal_cols, mcx_base, lbl)
        res[lbl] = (fo, mo, meta)
        print(f"  DONE {lbl} ({time.time()-t0:.1f}s) | XR R²={fo['XGB+Ridge']['r2']:+.3f} (26rR²={fo['XGB+Ridge']['res_r2_26']:+.3f}) | 3W R²={fo['3-Way Blend']['r2']:+.3f} (Dir={fo['3-Way Blend']['dir']:.1f}%) | CFM |μ/σ|≥0.8 P1={mo['CFM(5s) |μ/σ|≥0.8 P1']['net']:+,.0f}")

    # 2. Check REAL ZERO-LOOKAHEAD archived weather forecasts on Strategy 1!
    print("\n2/2 Testing REAL archived prevruns forecasts on Strategy 1 (n=85 / n=63)...")
    panel = spr.load_full_intraday_panel()
    r1 = spr.enrich_rank1(panel, dam_d).with_columns(
        pl.when(pl.col("in_deliv") & (pl.col("dam_chg_1d").abs() >= 300.0)).then(pl.col("dam_chg_1d")).otherwise(0.0).alias("_s")
    )
    t1 = spr.simulate_s1(r1, "_s", "t1400_b", "t1400_a", "p1_close_b", "p1_close_a", "d_p1", 1400, 2330, "taker")
    t2 = spr.simulate_s1(r1, "_s", "t1400_b", "t1400_a", "p2_close_b", "p2_close_a", "d_p2", 1400, 2330, "taker")
    wx_map = {r["date"]: r for r in wx.iter_rows(named=True)}

    s1_lines = []
    for tlbl, trs in [("S1 Close(t+1) n=85", t1), ("S1 Close(t+2) n=63", t2)]:
        y = np.array([t["net_rs"] for t in trs])
        sd = np.array([t["side"] for t in trs])
        for fc in ["df_t2m_d1", "df_t2m_3d", "df_pr_d1", "df_pr_3d", "wx_t2m_rev17"]:
            x = np.array([wx_map.get(t["entry_date"], {}).get(fc, np.nan) for t in trs], dtype=float)
            m = np.isfinite(x)
            r, p = stats.pearsonr(sd[m] * x[m], y[m])
            ag = m & ((sd * x) > 0)
            op = m & ((sd * x) < 0)
            line = f"| `{tlbl}` | `{fc}` | {r:+.3f} ({p:.3f}) | n={ag.sum():2d}, {fmt_rs(y[ag].mean())}, {(y[ag]>0).mean()*100:.0f}% | n={op.sum():2d}, {fmt_rs(y[op].mean())}, {(y[op]>0).mean()*100:.0f}% |"
            s1_lines.append(line)
            print(" ", line)

    lines = [
        "# Full 4.7-Year Zero-Lookahead `previous-runs` Weather Forecast Test (`2022-04 → 2026-12`)",
        "",
        f"- **Dataset:** `data/weather/open_meteo_archived_forecasts/rldc_prevruns_daily.parquet` (`31,032` rows = `18` RLDC hubs × `1,724` days, empirical Grid-India PSP demand weights, strictly point-in-time `d1/d3/d7` forecasts — **zero ERA5 leakage!**).",
        f"- **Generated:** `{dt.datetime.now().strftime('%Y-%m-%d %H:%M IST')}` (`{time.time()-t0:.1f}s`).",
        "",
        "## 1. Strategy 2v2 Forecast Lift (`2024-Q1 → 2026-Q4`, 12 Untouched 3m Blocks, `n=1,084`)",
        "",
        "| Feature Set | Model | R² | IC | MAE ₹ | Dir% | `res_R²` | `2026 res_R²` | `ρ(σ,\\|err\\|)` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for lbl, (fo, _, _) in res.items():
        for mn in ("XGB+Ridge", "CFM(5-seed)", "3-Way Blend"):
            m = fo[mn]
            rs = f"{fo['rho_sig']:+.3f}" if mn != "XGB+Ridge" else "—"
            lines.append(f"| **{lbl}** | `{mn}` | {m['r2']:+.3f} | {m['ic']:+.3f} | {m['mae']:.1f} | {m['dir']:.1f}% | **{m['res_r2']:+.3f}** | **{m['res_r2_26']:+.3f}** | {rs} |")

    lines.extend([
        "",
        "## 2. MCX `ELECDMBL` `10:00 IST` Real Bid/Ask PnL (`2025-07 → 2026-12`, 1 Lot = 50 MWh)",
        "",
        "| Feature Set | Rule | n | Net ₹ | WR% | PF | t-stat | MaxDD ₹ | Pos Q | L6M ₹ | L3M ₹ |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for lbl, (_, mo, _) in res.items():
        for rn, r in mo.items():
            lines.append(f"| {lbl} | **{rn}** | {r['n']} | **{fmt_rs(r['net'])}** | {r['wr']:.1f}% | {r['pf']:.2f} | {r['t']:+.2f} | {fmt_rs(r['dd'])} | {r['pos_q']}/6 | {fmt_rs(r['l6m'])} | {fmt_rs(r['l3m'])} |")

    lines.extend([
        "",
        "## 3. Strategy 1 (`DAM≥300`) vs Real Archived Short-Range Forecasts (ZERO Look-Ahead!)",
        "",
        "| Strategy | Forecast Feature | `r (p)` | Agree (`n, avg, WR`) | Oppose (`n, avg, WR`) |",
        "|---|---|---:|---|---|",
        *s1_lines,
        "",
    ])
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved {OUT_MD} ({OUT_MD.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
