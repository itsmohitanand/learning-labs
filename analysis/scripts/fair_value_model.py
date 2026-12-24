"""Fair-value model v0: forecast VWAP of the remaining days of the front month (target B), then test C.

Walk-forward by calendar month (train on months before M, predict every 14:00 decision day of M) with XGBoost on
y_B = log(VWAP_R / anchor). Fair DDR = (PV_K + VWAP_R_hat * V_R_hat) / (V_K + V_R_hat).

B: MAE of fair DDR vs the futures 14:00 mid as forecasts of the final settlement; a blend shows whether the
   model holds information the market price does not.
C: trade 1 lot when |fair - futures| > k * sd (sd from earlier folds' errors by weeks left), entering at the
   14:00 bid/ask and holding to expiry (cash-settled at DDR).

  uv run python -m analysis.scripts.fair_value_model
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import xgboost as xgb

from analysis.scripts.fair_value_dataset import OUT_PATH as DATASET_PATH
from prod.quant.features import INDIA_HOLIDAYS
from prod.tech.config import IEX_DIR, WEATHER_DIR

EVAL_START = dt.date(2024, 1, 1)
FEE_RS = 90.0       # 1-lot round trip incl. statutory charges (AGENTS.md cost model)
LOT_MWH = 50.0

FEATURES = [
    "n_rem", "frac_rem", "w_k_hat",
    "lk_known", "lk_next", "lk_vwap30", "lk_prev_m", "y_b_lag364",
    "wkend_share_r", "hol_r", "sin_doy_r", "cos_doy_r",
    "rtm_prem7", "vol14",
    "cfs_cdd", "cfs_hdd", "cfs_prate",
]


def add_features(df: pl.DataFrame) -> pl.DataFrame:
    dam = pl.read_parquet(IEX_DIR / "dam_daily.parquet").select("date", pl.col("mcp_rs_mwh").alias("p"), pl.col("mcv_mwh").alias("v")).sort("date")
    rtm = pl.read_parquet(IEX_DIR / "rtm_daily.parquet").select("date", pl.col("mcp_rs_mwh").alias("rtm_p")).sort("date")
    daily = (
        dam.join(rtm, on="date", how="left")
        .with_columns(
            ((pl.col("p") * pl.col("v")).rolling_sum(30) / pl.col("v").rolling_sum(30)).alias("vwap30"),
            pl.col("p").log().diff().rolling_std(14).alias("vol14"),
        )
        .with_columns((pl.col("rtm_p") - pl.col("p")).alias("rtm_spd"))
        .with_columns((pl.col("rtm_spd").rolling_mean(7) / pl.col("p").rolling_mean(7)).alias("rtm_prem7"))
    )
    # values known at 14:00 on t: DAM through t+1 (keyed on t+1), RTM through t-1
    k_next = daily.select((pl.col("date") - pl.duration(days=1)).alias("date"), "vwap30", "vol14")
    k_rtm = daily.select((pl.col("date") + pl.duration(days=1)).alias("date"), "rtm_prem7")
    prev_m = (
        dam.with_columns(pl.col("date").dt.truncate("1mo").alias("m"))
        .group_by("m").agg(((pl.col("p") * pl.col("v")).sum() / pl.col("v").sum()).alias("ddr_prev"))
        .with_columns(pl.col("m").dt.offset_by("1mo"))
    )
    # CFSv2 lead-0 forecast for the delivery month (issued on the 1st), demand-weighted over hubs
    cfs = (
        pl.read_parquet(WEATHER_DIR / "noaa_cfsv2" / "cfsv2_24h_rldc_monthly.parquet")
        .filter(pl.col("lead_months") == 0)
        .group_by("target_month")
        .agg(*[((pl.col(c) * pl.col("demand_weight")).sum() / pl.col("demand_weight").sum()).alias(n)
               for c, n in (("cdd_24", "cfs_cdd"), ("hdd_18", "cfs_hdd"), ("prate_mm_day", "cfs_prate"))])
        .with_columns(pl.col("target_month").str.to_date("%Y-%m").alias("m"))
        .drop("target_month")
    )
    hol = sorted(INDIA_HOLIDAYS)

    def remaining_calendar(t_next: dt.date, m_end: dt.date) -> tuple[float, float, float, float]:
        days = [t_next + dt.timedelta(days=i) for i in range(1, (m_end - t_next).days + 1)]
        mid = days[len(days) // 2].timetuple().tm_yday
        return (sum(d.weekday() >= 5 for d in days) / len(days), float(sum(d in INDIA_HOLIDAYS for d in days)),
                float(np.sin(2 * np.pi * mid / 365.25)), float(np.cos(2 * np.pi * mid / 365.25)))

    cal = [remaining_calendar(a, b) for a, b in df.select("known_through", "m_end").iter_rows()]
    out = (
        df.with_columns(
            pl.Series("wkend_share_r", [c[0] for c in cal]), pl.Series("hol_r", [c[1] for c in cal]),
            pl.Series("sin_doy_r", [c[2] for c in cal]), pl.Series("cos_doy_r", [c[3] for c in cal]),
            (pl.col("n_rem") / pl.col("n_days_m")).alias("frac_rem"),
            (pl.col("vwap_k") / pl.col("anchor")).log().alias("lk_known"),
            (pl.col("dam_next") / pl.col("anchor")).log().alias("lk_next"),
        )
        .join(k_next, on="date", how="left").join(k_rtm, on="date", how="left")
        .join(prev_m, on="m", how="left").join(cfs, on="m", how="left")
        .with_columns(
            (pl.col("vwap30") / pl.col("anchor")).log().alias("lk_vwap30"),
            (pl.col("ddr_prev") / pl.col("anchor")).log().alias("lk_prev_m"),
        )
    )
    # seasonal prior: the realised target for the same window one year earlier (52 weeks back keeps weekdays)
    lag = out.filter(pl.col("month_complete")).select((pl.col("date") + pl.duration(days=364)).alias("date"), pl.col("y_b").alias("y_b_lag364"))
    _ = hol
    return out.join(lag, on="date", how="left").sort("date")


def fair_ddr(df: pl.DataFrame, yhat: np.ndarray) -> np.ndarray:
    vr = df["anchor"].to_numpy() * np.exp(yhat)
    vrh = df["v_r_hat"].to_numpy()
    return (df["pv_k"].to_numpy() + vr * vrh) / (df["v_k"].to_numpy() + vrh)


def walk_forward(df: pl.DataFrame) -> pl.DataFrame:
    train_all = df.filter(pl.col("month_complete") & pl.col("y_b").is_finite())
    months = sorted(m for m in df["m"].unique().to_list() if m >= EVAL_START)
    parts = []
    for m in months:
        tr = train_all.filter(pl.col("m") < m)
        te = df.filter(pl.col("m") == m)
        params = {"max_depth": 3, "eta": 0.03, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 20,
                  "lambda": 5.0, "objective": "reg:pseudohubererror", "seed": 7}
        booster = xgb.train(params, xgb.DMatrix(tr.select(FEATURES).to_numpy(), label=tr["y_b"].to_numpy()), num_boost_round=400)
        yhat = booster.predict(xgb.DMatrix(te.select(FEATURES).to_numpy()))
        parts.append(te.with_columns(pl.Series("y_hat", yhat), pl.Series("fair_ddr", fair_ddr(te, yhat))))
    return pl.concat(parts).sort("date")


def add_bands(oof: pl.DataFrame) -> pl.DataFrame:
    """sd of fair-DDR error per weeks-left bucket, from months strictly before each month (no lookahead)."""
    oof = oof.with_columns((pl.col("n_rem") // 7).clip(0, 3).alias("wk"), (pl.col("fair_ddr") - pl.col("ddr")).alias("err"))
    rows = []
    for m in sorted(oof["m"].unique().to_list()):
        past = oof.filter((pl.col("m") < m) & pl.col("month_complete"))
        cur = oof.filter(pl.col("m") == m)
        sd = {w: float(past.filter(pl.col("wk") == w)["err"].std() or np.nan) for w in range(4)} if past.height > 60 else {}
        rows.append(cur.with_columns(pl.col("wk").replace_strict(sd, default=None, return_dtype=pl.Float64).alias("sd_fair")))
    return pl.concat(rows).sort("date")


def main() -> int:
    df = add_features(pl.read_parquet(DATASET_PATH))
    oof = add_bands(walk_forward(df))
    done = oof.filter(pl.col("month_complete"))
    print(f"Walk-forward OOF: {done.height} decision days in {done['m'].n_unique()} complete months ({done['date'].min()} -> {done['date'].max()})")

    print("\n=== B: forecasting the settlement (all OOF days, 2024+) — MAE ₹/MWh ===")
    t = done.with_columns(
        ((pl.col("pv_k") + pl.col("anchor") * pl.col("v_r_hat")) / (pl.col("v_k") + pl.col("v_r_hat"))).alias("ddr_anchor")
    ).group_by("wk").agg(
        pl.len().alias("n"),
        (pl.col("ddr_anchor") - pl.col("ddr")).abs().mean().round(0).alias("anchor7d"),
        (pl.col("fair_ddr") - pl.col("ddr")).abs().mean().round(0).alias("model"),
    ).sort("wk")
    print(t)

    f = done.filter(pl.col("mid14").is_not_null())
    print(f"\n=== B vs market: {f.height} days with a 14:00 futures quote ===")
    tab = f.group_by("wk").agg(
        pl.len().alias("n"),
        (pl.col("mid14") - pl.col("ddr")).abs().mean().round(0).alias("futures"),
        (pl.col("fair_ddr") - pl.col("ddr")).abs().mean().round(0).alias("model"),
        ((0.5 * pl.col("fair_ddr") + 0.5 * pl.col("mid14")) - pl.col("ddr")).abs().mean().round(0).alias("blend_50_50"),
    ).sort("wk")
    print(tab)
    for name, e in (("futures", f["mid14"]), ("model", f["fair_ddr"]), ("blend 50/50", 0.5 * f["fair_ddr"] + 0.5 * f["mid14"])):
        print(f"  overall MAE {name:<12} {float((e - f['ddr']).abs().mean()):7.1f}")
    gap, mis = (f["fair_ddr"] - f["mid14"]).to_numpy(), (f["ddr"] - f["mid14"]).to_numpy()
    print(f"  corr(model - futures, settlement - futures) = {np.corrcoef(gap, mis)[0, 1]:+.3f}  (>0: model sees mispricing)")

    print("\n=== C: trade 1 lot when |fair - futures| > k*sd, enter 14:00 bid/ask, hold to expiry ===")
    for k in (0.0, 0.5, 1.0, 1.5):
        tr = f.filter(pl.col("sd_fair").is_not_null() & ((pl.col("fair_ddr") - pl.col("mid14")).abs() > k * pl.col("sd_fair")))
        if tr.is_empty():
            continue
        side = np.sign((tr["fair_ddr"] - tr["mid14"]).to_numpy())
        entry = np.where(side > 0, tr["ask14"].to_numpy(), tr["bid14"].to_numpy())
        pnl = side * (tr["ddr"].to_numpy() - entry) * LOT_MWH - FEE_RS
        per_m = tr.with_columns(pl.Series("pnl", pnl)).group_by("m").agg(pl.col("pnl").sum()).sort("m")
        tstat = pnl.mean() / (pnl.std(ddof=1) / np.sqrt(len(pnl))) if len(pnl) > 2 else float("nan")
        print(f"  k={k:<3} trades={len(pnl):>3} win={np.mean(pnl > 0):.0%} total=₹{pnl.sum():>10,.0f} avg=₹{pnl.mean():>7,.0f} "
              f"t(naive)={tstat:+.2f} | months +{int((per_m['pnl'] > 0).sum())}/{per_m.height}")
    oof.write_parquet(DATASET_PATH.with_name("fair_value_oof.parquet"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
