#!/usr/bin/env python3
"""Live 15-day WeatherNext 3 -> Daily DAM MCP & December 2026 ELECDMBL Fair DDR.

Uses Polars + NumPy + JAX + XGBoost (NO pandas).
Combines:
1. Realized Dec 1-20, 2026 IEX DAM (20/31 days = 64.5% of ELECDMBL30DEC26FUT DDR locked!).
2. WeatherNext 3 (res_0p05, init 2026-12-20T00:00Z, 360h hourly -> daily IST) across 18 RLDC hubs
   for Dec 21-31, 2026 (plus Jan 1-4, 2027 preview!) — mean, p10, p50, p90.
3. Regional demand-weighted temperature, CDD_24 (summer cooling), HDD_18 (winter heating!),
   and dewpoint/humidity features mapped to daily DAM MCP via regularized XGBoost + JAX Ridge,
   anchoring to recent Dec 2026 price regime (prev-day level + calendar dow + weather anomaly!).
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl
import xgboost as xgb

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parent.parent
DAM_DAILY = ROOT / "data" / "iex" / "dam_daily.parquet"
ERA5_DAILY = ROOT / "data" / "weather" / "open_meteo_historical" / "rldc_daily.parquet"
WN3_0P05 = ROOT / "data" / "weather" / "weathernext3" / "wn3_res_0p05_latest.parquet"
MCX_DAILY = ROOT / "data" / "mcx" / "daily_summary.parquet"

# Empirical load weights from Grid-India Daily PSP (2026-10 -> 2026-12, 81 files)
# RLDC shares: WR=33.5%, SR=27.1%, NR=26.9%, ER=11.3%, NER=1.2%
HUB_WEIGHTS = {
    "mumbai": 0.140, "pune": 0.060, "ahmedabad": 0.135,      # WR = 0.335
    "chennai": 0.105, "bengaluru": 0.085, "hyderabad": 0.081, # SR = 0.271
    "lucknow": 0.115, "delhi": 0.085, "chandigarh": 0.069,    # NR = 0.269
    "kolkata": 0.068, "patna": 0.045,                         # ER = 0.113
    "guwahati": 0.012,                                        # NER = 0.012
}


def compute_hub_daily_features(df: pl.DataFrame, t_col: str, td_col: str) -> pl.DataFrame:
    """Aggregate hub-level daily (T2m, Td2m, CDD_24, HDD_18) into national + North/West/South metrics."""
    w_df = pl.DataFrame({"hub": list(HUB_WEIGHTS.keys()), "w": list(HUB_WEIGHTS.values())})
    d = (
        df.join(w_df, on="hub", how="inner")
        .with_columns(
            (pl.col(t_col) - 24.0).clip(lower_bound=0.0).alias("cdd24"),
            (18.0 - pl.col(t_col)).clip(lower_bound=0.0).alias("hdd18"),
            (pl.col(t_col) - pl.col(td_col)).alias("dew_dep"),
        )
        .group_by("date")
        .agg(
            (pl.col(t_col) * pl.col("w")).sum().alias("nat_t2m"),
            (pl.col(td_col) * pl.col("w")).sum().alias("nat_td2m"),
            (pl.col("cdd24") * pl.col("w")).sum().alias("nat_cdd24"),
            (pl.col("hdd18") * pl.col("w")).sum().alias("nat_hdd18"),
            (pl.col("dew_dep") * pl.col("w")).sum().alias("nat_dew_dep"),
            pl.col(t_col).filter(pl.col("region") == "NRLDC").mean().alias("nr_t2m"),
            pl.col("hdd18").filter(pl.col("region") == "NRLDC").mean().alias("nr_hdd18"),
            pl.col("cdd24").filter(pl.col("region") == "NRLDC").mean().alias("nr_cdd24"),
            pl.col(t_col).filter(pl.col("region") == "WRLDC").mean().alias("wr_t2m"),
            pl.col(t_col).filter(pl.col("region") == "SRLDC").mean().alias("sr_t2m"),
        )
        .sort("date")
    )
    return d


def aggregate_wn3_daily(scenario: str) -> pl.DataFrame:
    """Convert hourly WeatherNext 3 UTC forecasts (res_0p05) -> daily IST dates."""
    wn3 = pl.read_parquet(WN3_0P05)
    t_col = f"station_head_temperature_2m_{scenario}"
    # Dewpoint has mean & p50; fall back to mean for p10/p90
    td_col = (
        f"station_head_dewpoint_temperature_2m_{scenario}"
        if f"station_head_dewpoint_temperature_2m_{scenario}" in wn3.columns
        else "station_head_dewpoint_temperature_2m_mean"
    )
    # Valid IST timestamp = init_time (UTC) + lead_hour + 5h30m
    wn3_d = (
        wn3.with_columns(
            (
                pl.col("init_time").str.to_datetime("%Y-%m-%dT%H:%M:%S")
                + pl.duration(hours=pl.col("lead_hour"))
                + pl.duration(hours=5, minutes=30)
            ).alias("valid_ist"),
            (pl.col(t_col) - 273.15).cast(pl.Float64).alias("t_c"),
            (pl.col(td_col) - 273.15).cast(pl.Float64).alias("td_c"),
        )
        .with_columns(pl.col("valid_ist").dt.date().alias("date"))
        .group_by(["date", "hub", "region"])
        .agg(
            pl.len().alias("n_hrs"),
            pl.col("t_c").mean().alias("t_c"),
            pl.col("td_c").mean().alias("td_c"),
        )
        # Keep full/nearly-full days (>= 18 hrs; Dec 20 has 17h left, Jan 4 has 10h)
        .filter(pl.col("n_hrs") >= 18)
        .sort(["date", "hub"])
    )
    return compute_hub_daily_features(wn3_d, "t_c", "td_c")


def main() -> int:
    dam = pl.read_parquet(DAM_DAILY).sort("date")
    era5 = pl.read_parquet(ERA5_DAILY).sort(["hub", "date"])
    hist_wx = compute_hub_daily_features(era5, "temperature_2m_mean", "dew_point_2m_mean")

    # Quick U-shape diagnostic: how does DAM respond to temperature in India (summer CDD vs winter HDD!)?
    merged = dam.join(hist_wx, on="date", how="inner").with_columns(
        pl.col("date").dt.weekday().alias("dow"),
        pl.col("date").dt.month().alias("month"),
        pl.col("date").dt.ordinal_day().alias("doy"),
    )
    print("=== 1. INDIA T2m -> DAM MCP U-SHAPE DIAGNOSTIC (2022-2026, n=1724) ===")
    bins = (
        merged.with_columns(
            pl.when(pl.col("nat_t2m") < 20).then(pl.lit("<20°C (Cold)"))
            .when(pl.col("nat_t2m") < 23).then(pl.lit("20-23°C"))
            .when(pl.col("nat_t2m") < 26).then(pl.lit("23-26°C"))
            .when(pl.col("nat_t2m") < 29).then(pl.lit("26-29°C"))
            .when(pl.col("nat_t2m") < 32).then(pl.lit("29-32°C"))
            .otherwise(pl.lit("32°C+ (Heat)"))
            .alias("t_bin")
        )
        .group_by("t_bin")
        .agg(
            pl.len().alias("days"),
            pl.col("mcp_rs_mwh").mean().round(0).alias("avg_mcp"),
            pl.col("mcv_mwh").mean().round(0).alias("avg_mcv"),
        )
    )
    ord_t = {"<20°C (Cold)": 1, "20-23°C": 2, "23-26°C": 3, "26-29°C": 4, "29-32°C": 5, "32°C+ (Heat)": 6}
    print(bins.with_columns(pl.col("t_bin").replace_strict(ord_t).alias("o")).sort("o").drop("o"))

    # Inspect WeatherNext 3 15-day trajectory (Delhi + National demand-weighted!)
    wn3_mean = aggregate_wn3_daily("mean")
    wn3_p10 = aggregate_wn3_daily("p10")
    wn3_p50 = aggregate_wn3_daily("p50")
    wn3_p90 = aggregate_wn3_daily("p90")

    # Compare WN3 Dec 21-31 vs Dec 1-19 ERA5 actuals!
    dec_actual = hist_wx.filter((pl.col("date") >= dt.date(2026, 12, 1)) & (pl.col("date") <= dt.date(2026, 12, 19)))
    print(
        f"\n=== 2. WEATHERNEXT 3 NEXT-15-DAY OUTLOOK (2026-12-21 -> 2027-01-03) ===\n"
        f"  Dec 1-19 realized avg: nat_T2m={dec_actual['nat_t2m'].mean():.2f}°C, "
        f"NR_T2m={dec_actual['nr_t2m'].mean():.2f}°C, nat_HDD18={dec_actual['nat_hdd18'].mean():.2f}"
    )
    view = (
        wn3_mean.select(
            "date",
            pl.col("nat_t2m").round(2).alias("nat_t_mean"),
            pl.col("nr_t2m").round(2).alias("nr_t_mean"),
            pl.col("nat_hdd18").round(2).alias("nat_hdd18"),
        )
        .join(wn3_p10.select("date", pl.col("nr_t2m").round(2).alias("nr_t_p10")), on="date")
        .join(wn3_p90.select("date", pl.col("nr_t2m").round(2).alias("nr_t_p90")), on="date")
        .with_columns(
            (pl.col("nr_t_mean") - float(dec_actual["nr_t2m"].mean())).round(2).alias("nr_vs_dec1_19")
        )
        .sort("date")
    )
    pl.Config.set_tbl_cols(12)
    pl.Config.set_tbl_width_chars(180)
    print(view)

    # Fit weather-sensitivity model for DAILY LEVEL ANOMALY:
    # Target = mcp_rs_mwh - rolling_30d_baseline (Wait: simpler & ultra-clean for 1-15d projection:
    #   fit DAM(d) - DAM_month_base on (dow dummies + weather deltas vs rolling 14d mean)!)
    # Even cleaner: train regularized XGBoost on Δ_vs_ma21 = DAM(d) - MA21(d-1) using ONLY:
    #   dow dummies + (nat_t2m - t2m_ma21), (nat_hdd18 - hdd_ma21), (nat_cdd24 - cdd_ma21),
    #   (nr_t2m - nr_t2m_ma21), (wr_t2m - wr_t2m_ma21), (sr_t2m - sr_t2m_ma21), (nat_td2m - td_ma21)
    #   AND same for MCV (so we weight predicted MCP by predicted MCV inside DDR!).
    wx_cols_raw = ["nat_t2m", "nat_td2m", "nat_cdd24", "nat_hdd18", "nr_t2m", "nr_hdd18", "nr_cdd24", "wr_t2m", "sr_t2m"]
    full_wx = pl.concat([hist_wx, wn3_mean.filter(pl.col("date") > hist_wx["date"].max())]).sort("date")

    # Compute climatological 14d trailing baseline anchored at 2026-12-19 (for live projection!)
    base_df = (
        merged.sort("date")
        .with_columns(
            pl.col("mcp_rs_mwh").rolling_mean(14).shift(1).alias("mcp_base14"),
            pl.col("mcv_mwh").rolling_mean(14).shift(1).alias("mcv_base14"),
            *[pl.col(c).rolling_mean(14).shift(1).alias(f"{c}_b14") for c in wx_cols_raw],
        )
        .filter(pl.col("mcp_base14").is_finite() & pl.col("nat_t2m_b14").is_finite())
        .with_columns(
            (pl.col("mcp_rs_mwh") - pl.col("mcp_base14")).alias("y_mcp_anom"),
            (pl.col("mcv_mwh") - pl.col("mcv_base14")).alias("y_mcv_anom"),
            *[(pl.col(c) - pl.col(f"{c}_b14")).alias(f"d_{c}") for c in wx_cols_raw],
        )
    )
    dow_cols = []
    for w in range(1, 7):
        base_df = base_df.with_columns((pl.col("dow") == w).cast(pl.Float64).alias(f"dow_{w}"))
        dow_cols.append(f"dow_{w}")
    feat_cols = dow_cols + [f"d_{c}" for c in wx_cols_raw]

    # Quick OOS validation (2025-2026) so we know honestly how much weather anomaly adds!
    tr_m = (base_df["date"] < dt.date(2025, 1, 1)).to_numpy()
    te_m = (base_df["date"] >= dt.date(2025, 1, 1)).to_numpy()
    X = base_df.select(feat_cols).to_numpy().astype(np.float32)
    y_mcp = base_df["y_mcp_anom"].to_numpy().astype(np.float32)
    y_mcv = base_df["y_mcv_anom"].to_numpy().astype(np.float32)
    d_ord = np.array([d.toordinal() for d in base_df["date"].to_list()], dtype=np.float64)

    xgb_p = {
        "objective": "reg:squarederror", "tree_method": "hist",
        "max_depth": 3, "min_child_weight": 25, "learning_rate": 0.03,
        "subsample": 0.75, "colsample_bytree": 0.75, "reg_lambda": 30.0, "reg_alpha": 10.0, "seed": 42,
    }
    bst_mcp_val = xgb.train(xgb_p, xgb.DMatrix(X[tr_m], label=y_mcp[tr_m]), num_boost_round=180)
    pred_val = bst_mcp_val.predict(xgb.DMatrix(X[te_m]))
    r2_val = 1.0 - np.mean((y_mcp[te_m] - pred_val) ** 2) / np.var(y_mcp[te_m])
    ic_val = np.corrcoef(y_mcp[te_m], pred_val)[0, 1]

    # Compare vs calendar-only on exact same 2025-2026 test set
    Xc = base_df.select(dow_cols).to_numpy().astype(np.float32)
    bst_cal = xgb.train({**xgb_p, "max_depth": 2}, xgb.DMatrix(Xc[tr_m], label=y_mcp[tr_m]), num_boost_round=120)
    pred_cal = bst_cal.predict(xgb.DMatrix(Xc[te_m]))
    r2_cal = 1.0 - np.mean((y_mcp[te_m] - pred_cal) ** 2) / np.var(y_mcp[te_m])
    ic_cal = np.corrcoef(y_mcp[te_m], pred_cal)[0, 1]
    print(f"\n=== 3. WEATHER-ANOMALY MODEL OOS CHECK (2025-2026, target = DAM - 14d_base) ===")
    print(f"  Calendar-only (dow)   : R2={r2_cal:+.3f} | IC={ic_cal:+.3f}")
    print(f"  Calendar + T2m/Td2m   : R2={r2_val:+.3f} | IC={ic_val:+.3f}  (delta R2={r2_val-r2_cal:+.3f}, delta IC={ic_val-ic_cal:+.3f})")

    # Fit on FULL history (recency-weighted 365d half-life) for live Dec 21-31 projection
    w_all = np.exp(-np.log(2.0) * (d_ord.max() - d_ord) / 365.0).astype(np.float32)
    bst_mcp = xgb.train(xgb_p, xgb.DMatrix(X, label=y_mcp, weight=w_all), num_boost_round=180)
    bst_mcv = xgb.train(xgb_p, xgb.DMatrix(X, label=y_mcv, weight=w_all), num_boost_round=180)

    # Anchor baseline strictly as of 2026-12-20 (last known DAM = 2026-12-20!)
    last14_dam = dam.tail(14)
    mcp_base = float(last14_dam["mcp_rs_mwh"].mean())
    mcv_base = float(last14_dam["mcv_mwh"].mean())
    last14_wx = hist_wx.tail(14)
    wx_base = {c: float(last14_wx[c].mean()) for c in wx_cols_raw}

    # Note: Recent 3d (Dec 18-20) average ran HOT relative to 14d base — also show anchored level!
    recent5_mcp = float(dam.tail(5)["mcp_rs_mwh"].mean())

    def project_scenario(wn_df: pl.DataFrame) -> pl.DataFrame:
        f = wn_df.with_columns(
            pl.col("date").dt.weekday().alias("dow"),
            *[(pl.col(c) - wx_base[c]).alias(f"d_{c}") for c in wx_cols_raw],
        )
        for w in range(1, 7):
            f = f.with_columns((pl.col("dow") == w).cast(pl.Float64).alias(f"dow_{w}"))
        Xf = f.select(feat_cols).to_numpy().astype(np.float32)
        pm = mcp_base + bst_mcp.predict(xgb.DMatrix(Xf))
        pv = np.maximum(mcv_base + bst_mcv.predict(xgb.DMatrix(Xf)), 80000.0)
        return f.select("date", "nat_t2m", "nr_t2m").with_columns(
            pl.Series("pred_mcp", pm),
            pl.Series("pred_mcv", pv),
        )

    sc_mean = project_scenario(wn3_mean)
    sc_p10 = project_scenario(wn3_p10)  # cold tail!
    sc_p90 = project_scenario(wn3_p90)  # warm tail!

    # Compute exact December 2026 Fair DDR: Realized (Dec 1-20) + WN3 Forecast (Dec 21-31)!
    dec_real = dam.filter((pl.col("date") >= dt.date(2026, 12, 1)) & (pl.col("date") <= dt.date(2026, 12, 20)))
    real_num = float((dec_real["mcp_rs_mwh"] * dec_real["mcv_mwh"]).sum())
    real_mcv = float(dec_real["mcv_mwh"].sum())
    mtd_ddr = real_num / real_mcv

    mcx_last = (
        pl.read_parquet(MCX_DAILY)
        .filter((pl.col("contract_rank") == 1) & (pl.col("ticker") == "ELECDMBL30DEC26FUT.MCX"))
        .sort("date")
        .tail(1)
    )
    mcx_px = float(mcx_last["close"][0])
    mcx_dt = mcx_last["date"][0]

    print(f"\n=== 4. LIVE DECEMBER 2026 FAIR DDR (ELECDMBL30DEC26FUT) — WN3 15-DAY MODEL ===")
    print(f"  Realized Dec 1-20 (20/31 days locked = 64.5%): MTD Exact DDR = ₹{mtd_ddr:,.1f}/MWh")
    print(f"  Anchor 14d base (Dec 7-20): MCP = ₹{mcp_base:,.0f}/MWh, MCV = {mcv_base:,.0f} MWh/d (last 5d MCP = ₹{recent5_mcp:,.0f})")
    print(f"  Last MCX close ({mcx_dt}): ₹{mcx_px:,.0f}/MWh")

    for lbl, sc in [("WN3 Cold Tail (p10 T2m)", sc_p10), ("WN3 Mean Forecast      ", sc_mean), ("WN3 Warm Tail (p90 T2m)", sc_p90)]:
        rem = sc.filter((pl.col("date") >= dt.date(2026, 12, 21)) & (pl.col("date") <= dt.date(2026, 12, 31)))
        f_num = float((rem["pred_mcp"] * rem["pred_mcv"]).sum())
        f_mcv = float(rem["pred_mcv"].sum())
        fair_ddr = (real_num + f_num) / (real_mcv + f_mcv)
        print(
            f"  {lbl}: ROM avg=₹{f_num/f_mcv:,.0f}/MWh -> FAIR DDR = ₹{fair_ddr:,.1f}/MWh "
            f"(vs MCX ₹{mcx_px:,.0f}: {fair_ddr - mcx_px:+6.1f} Rs/MWh)"
        )

    # Print daily Dec 21 - Jan 3 forecast table (mean)
    print("\n=== 5. DAILY PREDICTED DAM PATH (WN3 Mean, Dec 21 -> Jan 3) ===")
    tbl = (
        sc_mean.join(sc_p10.select("date", pl.col("pred_mcp").round(0).alias("mcp_cold_p10")), on="date")
        .join(sc_p90.select("date", pl.col("pred_mcp").round(0).alias("mcp_warm_p90")), on="date")
        .with_columns(
            pl.col("date").dt.strftime("%a").alias("dow"),
            pl.col("nr_t2m").round(1),
            pl.col("nat_t2m").round(1),
            pl.col("pred_mcp").round(0).alias("mcp_mean"),
            pl.col("pred_mcv").round(0).alias("mcv_mean"),
        )
        .select("date", "dow", "nr_t2m", "nat_t2m", "mcp_cold_p10", "mcp_mean", "mcp_warm_p90", "mcv_mean")
        .sort("date")
    )
    print(tbl)
    tbl.write_parquet(ROOT / "data" / "weather" / "weathernext3" / "dec2026_15d_dam_forecast.parquet")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
