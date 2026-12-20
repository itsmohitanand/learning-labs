#!/usr/bin/env python3
"""Strategy 2 + ZERO-LOOKAHEAD Weather Forecasts (Open-Meteo `previous-runs` API).

Polars + NumPy + JAX + XGBoost ONLY (no pandas).
Automatically reads whatever chunks are cached in:
  data/weather/open_meteo_archived_forecasts/chunks/*.parquet
(strictly point-in-time d+1, d+3, d+5, d+7 forecasts — NO realized ERA5!)

Tests the exact lift of adding `F4_weather_fcst` on top of `F3_rtm_gdam`
for predicting ΔDAM = DAM(t+1) - DAM(t) BEFORE 12:00 IST on day t:
- Demand-weighted weather forecast changes (t+1 minus t):
  `d_cdd24_d1`, `d_hdd18_d1`, `d_t2m_d1`, `d_sw_d1`, `d_wind_d1`, `d_precip_d1`
- Solar-hub & Wind-hub specific forecast changes (Bhadla/Khavda/Fatehgarh/Pavagada/Muppandal!)
- Forecast revisions (surprises arriving since 3 days ago!): `t2m_rev_d1_vs_d3`, `wind_rev`, `sw_rev`, `precip_rev`

Evaluates BOTH JAX Ridge and Regularized XGBoost (strict chronological split — zero leakage!).
"""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl
import xgboost as xgb

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import strategy_02_predict_delta_dam as s2

ROOT = Path(__file__).resolve().parent.parent
CHUNKS_DIR = ROOT / "data" / "weather" / "open_meteo_archived_forecasts" / "chunks"

# Empirical weights calibrated directly from Grid-India Daily PSP (2026-10 -> 2026-12, 81 files)
# RLDC load shares: WR=33.5%, SR=27.1%, NR=26.9%, ER=11.3%, NER=1.2%
DEMAND_W = {
    "mumbai": 0.140, "pune": 0.060, "ahmedabad": 0.135,      # WR = 0.335
    "chennai": 0.105, "bengaluru": 0.085, "hyderabad": 0.081, # SR = 0.271
    "lucknow": 0.115, "delhi": 0.085, "chandigarh": 0.069,    # NR = 0.269
    "kolkata": 0.068, "patna": 0.045,                         # ER = 0.113
    "guwahati": 0.012,                                        # NER = 0.012
}
# RLDC solar shares: WR=36.2%, NR=36.1%, SR=26.8%
SOLAR_W = {"khavda_hybrid": 0.240, "rewa_solar": 0.122, "bhadla_solar": 0.180, "fatehgarh": 0.181, "pavagada_solar": 0.268}
# RLDC wind shares: WR=49.9%, SR=40.2%, NR=9.9%
WIND_W = {"khavda_hybrid": 0.499, "muppandal_wind": 0.402, "fatehgarh": 0.099}


def load_prevruns_features() -> tuple[pl.DataFrame, list[str]]:
    files = sorted(CHUNKS_DIR.glob("*.parquet"))
    if not files:
        raise SystemExit("No prevruns chunks cached yet!")
    raw = (
        pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed")
        .with_columns(pl.col("date").str.to_date("%Y-%m-%d"))
        .unique(subset=["hub", "date"], keep="last")
        .sort(["hub", "date"])
    )
    print(f"Loaded {raw.height} hub-day rows from {len(files)} prevruns chunks ({raw['date'].min()} -> {raw['date'].max()}, hubs={raw['hub'].n_unique()})")

    # Keep only dates with at least 12 hubs present
    good_dates = raw.group_by("date").len().filter(pl.col("len") >= 12).select("date")
    raw = raw.join(good_dates, on="date", how="inner")

    w_df = pl.DataFrame({"hub": list(DEMAND_W.keys()), "w": list(DEMAND_W.values())})
    dem = (
        raw.join(w_df, on="hub", how="inner")
        .with_columns(
            (pl.col("t2m_fcst_d1") - 24.0).clip(lower_bound=0.0).alias("cdd24_d1"),
            (18.0 - pl.col("t2m_fcst_d1")).clip(lower_bound=0.0).alias("hdd18_d1"),
            (pl.col("t2m_fcst_d1") - pl.col("t2m_fcst_d3")).alias("t2m_rev13"),
            (pl.col("t2m_fcst_d1") - pl.col("t2m_fcst_d7")).alias("t2m_rev17"),
            (pl.col("precip_fcst_d1") - pl.col("precip_fcst_d3")).alias("precip_rev13"),
            (pl.col("wind10m_fcst_d1") - pl.col("wind10m_fcst_d3")).alias("wind_rev13"),
            (pl.col("sw_fcst_d1") - pl.col("sw_fcst_d3")).alias("sw_rev13"),
        )
        .group_by("date")
        .agg(
            (pl.col("t2m_fcst_d1") * pl.col("w")).sum().alias("wx_t2m_d1"),
            (pl.col("t2m_max_fcst_d1") * pl.col("w")).sum().alias("wx_tmax_d1"),
            (pl.col("cdd24_d1") * pl.col("w")).sum().alias("wx_cdd24_d1"),
            (pl.col("hdd18_d1") * pl.col("w")).sum().alias("wx_hdd18_d1"),
            (pl.col("precip_fcst_d1") * pl.col("w")).sum().alias("wx_precip_d1"),
            (pl.col("t2m_rev13") * pl.col("w")).sum().alias("wx_t2m_rev13"),
            (pl.col("t2m_rev17") * pl.col("w")).sum().alias("wx_t2m_rev17"),
            (pl.col("precip_rev13") * pl.col("w")).sum().alias("wx_precip_rev13"),
            (pl.col("wind_rev13") * pl.col("w")).sum().alias("wx_wind_rev13"),
            (pl.col("sw_rev13") * pl.col("w")).sum().alias("wx_sw_rev13"),
            pl.col("t2m_fcst_d1").filter(pl.col("region") == "NRLDC").mean().alias("wx_nr_t2m_d1"),
        )
    )
    sw_df = pl.DataFrame({"hub": list(SOLAR_W.keys()), "sw": list(SOLAR_W.values())})
    ww_df = pl.DataFrame({"hub": list(WIND_W.keys()), "ww": list(WIND_W.values())})
    sol = (
        raw.join(sw_df, on="hub", how="inner")
        .group_by("date")
        .agg(((pl.col("sw_fcst_d1") * pl.col("sw")).sum() / pl.col("sw").sum()).alias("wx_solar_hub_sw"))
    )
    wnd = (
        raw.join(ww_df, on="hub", how="inner")
        .group_by("date")
        .agg(((pl.col("wind10m_fcst_d1") * pl.col("ww")).sum() / pl.col("ww").sum()).alias("wx_wind_hub_spd"))
    )

    # IMPORTANT: On trading date t (11:45 IST), forecast for `t+1` (target day!) AND `t` are BOTH known!
    # So align each weather row for target day `t+1` to trading date `t` (shift date by -1 day),
    # and compute STRICT day-over-day FORECAST change = fcst(t+1) - fcst(t)!
    wx_daily = dem.join(sol, on="date", how="left").join(wnd, on="date", how="left").sort("date")
    wx_feat = wx_daily.with_columns(
        (pl.col("wx_t2m_d1") - pl.col("wx_t2m_d1").shift(1)).alias("df_t2m_d1"),
        (pl.col("wx_tmax_d1") - pl.col("wx_tmax_d1").shift(1)).alias("df_tmax_d1"),
        (pl.col("wx_cdd24_d1") - pl.col("wx_cdd24_d1").shift(1)).alias("df_cdd24_d1"),
        (pl.col("wx_hdd18_d1") - pl.col("wx_hdd18_d1").shift(1)).alias("df_hdd18_d1"),
        (pl.col("wx_precip_d1") - pl.col("wx_precip_d1").shift(1)).alias("df_precip_d1"),
        (pl.col("wx_nr_t2m_d1") - pl.col("wx_nr_t2m_d1").shift(1)).alias("df_nr_t2m_d1"),
        (pl.col("wx_solar_hub_sw") - pl.col("wx_solar_hub_sw").shift(1)).alias("df_solar_sw"),
        (pl.col("wx_wind_hub_spd") - pl.col("wx_wind_hub_spd").shift(1)).alias("df_wind_spd"),
    ).select(
        (pl.col("date") - pl.duration(days=1)).alias("date"),  # align target day t+1 -> trade date t!
        "df_t2m_d1", "df_tmax_d1", "df_cdd24_d1", "df_hdd18_d1",
        "df_precip_d1", "df_nr_t2m_d1", "df_solar_sw", "df_wind_spd",
        "wx_t2m_rev13", "wx_t2m_rev17", "wx_precip_rev13", "wx_wind_rev13", "wx_sw_rev13",
    ).filter(pl.col("df_t2m_d1").is_finite())

    f4_cols = [c for c in wx_feat.columns if c != "date"]
    return wx_feat, f4_cols


def eval_expanding_ridge_and_xgb(df: pl.DataFrame, cols: list[str], cal_cols: list[str], min_train: int = 120) -> None:
    X_all = jnp.asarray(df.select(cols).to_numpy(), dtype=jnp.float64)
    X_cal = jnp.asarray(df.select(cal_cols).to_numpy(), dtype=jnp.float64)
    y_all = df["target_delta_dam"].to_numpy().astype(np.float64)
    n = len(y_all)

    # Expanding 30-day step walk-forward (works cleanly even on 1 full year 2024!)
    p_rid, p_cal, p_xgb, trues = [], [], [], []
    xgb_p = {
        "objective": "reg:squarederror", "tree_method": "hist",
        "max_depth": 2, "min_child_weight": 15, "learning_rate": 0.04,
        "subsample": 0.75, "colsample_bytree": 0.65, "reg_lambda": 30.0, "reg_alpha": 10.0, "seed": 42,
    }
    for s in range(min_train, n, 20):
        e = min(s + 20, n)
        p_rid.append(np.asarray(s2.ridge_fit_predict_jax(X_all[:s], jnp.asarray(y_all[:s]), X_all[s:e], 30.0)))
        p_cal.append(np.asarray(s2.ridge_fit_predict_jax(X_cal[:s], jnp.asarray(y_all[:s]), X_cal[s:e], 30.0)))
        bst = xgb.train(xgb_p, xgb.DMatrix(np.asarray(X_all[:s]), label=y_all[:s]), num_boost_round=120, verbose_eval=False)
        p_xgb.append(bst.predict(xgb.DMatrix(np.asarray(X_all[s:e]))))
        trues.append(y_all[s:e])

    yt = np.concatenate(trues)
    pc = np.concatenate(p_cal)
    pr = np.concatenate(p_rid)
    px = np.concatenate(p_xgb)
    pb = 0.5 * pr + 0.5 * px
    yr = yt - pc
    for lbl, yp in [("Ridge", pr), ("XGB(d=2)", px), ("Blend", pb)]:
        r2 = 1.0 - np.mean((yt - yp) ** 2) / np.var(yt)
        ic = np.corrcoef(yt, yp)[0, 1]
        mae = np.mean(np.abs(yt - yp))
        dir_a = np.mean(np.sign(yt) == np.sign(yp)) * 100.0
        res_pred = yp - pc
        res_r2 = 1.0 - np.mean((yr - res_pred) ** 2) / np.var(yr)
        res_ic = np.corrcoef(yr, res_pred)[0, 1]
        print(f"    {lbl:9s}: R2={r2:+.3f} | IC={ic:+.3f} | dir={dir_a:5.1f}% | MAE={mae:5.0f} | res_R2={res_r2:+.3f} | res_IC={res_ic:+.3f} (n={len(yt)})")


def main() -> int:
    base_df, groups = s2.build_feature_table()
    wx_df, f4_cols = load_prevruns_features()
    j = base_df.join(wx_df, on="date", how="inner").sort("date")
    for c in f4_cols:
        j = j.with_columns(pl.col(c).fill_null(0.0).fill_nan(0.0))

    print(f"=== STRICT ZERO-LOOKAHEAD ABLATION ON OVERLAPPING ARCHIVED-FORECAST WINDOW: {j.height} days ({j['date'].min()} -> {j['date'].max()}) ===")
    print(f"  Added weather-forecast features ({len(f4_cols)}): {f4_cols}")

    print("\n  [F0: Calendar only]")
    eval_expanding_ridge_and_xgb(j, groups["F0_calendar"], groups["F0_calendar"])
    print("\n  [F3: Calendar + DAM + 15m + RTM/GDAM (NO Weather)]")
    eval_expanding_ridge_and_xgb(j, groups["F3_rtm_gdam"], groups["F0_calendar"])
    print("\n  [F4: F3 + STRICT ZERO-LOOKAHEAD Weather Forecasts (d+1 Δ & d1-d3/d7 Revisions)]")
    eval_expanding_ridge_and_xgb(j, groups["F3_rtm_gdam"] + f4_cols, groups["F0_calendar"])
    print("\n  [W_only: Calendar + Weather Forecasts ONLY (No RTM/GDAM)]")
    eval_expanding_ridge_and_xgb(j, groups["F0_calendar"] + f4_cols, groups["F0_calendar"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
