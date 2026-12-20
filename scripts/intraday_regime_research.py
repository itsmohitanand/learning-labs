#!/usr/bin/env python3
"""Deep 15-min DAM/RTM Regime, Cap-Saturation, MCP-MCV Covariance Bias,
Sub-day RTM Signal Sharpening & Two-Part Cap-Aware JAX Modeling.

Dataset: full 4.7-year IEX 15-min DAM (165,600 rows) + RTM (165,564 rows),
2022-04-01 -> 2026-12-20.
Strict rules: Polars + NumPy + JAX + XGBoost ONLY (no pandas), strictly causal
with zero look-ahead on every predictive test.
"""

from __future__ import annotations

import datetime as dt
import io
import zipfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl
import xgboost as xgb

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parent.parent
IEX_DIR = ROOT / "data" / "iex"
TICK_DIR = ROOT / "TickData"
FEE_RT = 1.804
LOT_MWH = 50.0

MONTH_MAP = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}

# Verified statutory IEX price cap transitions (from both DAM & RTM 15-min data):
#   2022-04-01 .. 2022-04-02 : Rs 20,000/MWh (DAM hit 20,000.00 on Apr 1, 15,000.26 on Apr 2; RTM >12k Apr 1-2)
#   2022-04-03 .. 2023-04-03 : Rs 12,000/MWh (RTM hit 12,000.00 on Apr 3; last >10k block 2023-03-29)
#   2023-04-04 .. 2026-12-20 : Rs 10,000/MWh (RTM first hit 10,000.00 on 2023-04-05; DAM on 2023-04-08)
CAP_DATE_12K = dt.date(2022, 4, 3)
CAP_DATE_10K = dt.date(2023, 4, 4)


def cap_expr() -> pl.Expr:
    return (
        pl.when(pl.col("date") < pl.lit(CAP_DATE_12K))
        .then(20000.0)
        .when(pl.col("date") < pl.lit(CAP_DATE_10K))
        .then(12000.0)
        .otherwise(10000.0)
    )


def normalize_15min(df: pl.DataFrame) -> pl.DataFrame:
    """Normalize inconsistent whitespace in time_block and add hr, mn, block_idx, cap, is_cap."""
    tb_clean = pl.col("time_block").str.replace_all(r"\s+", "")
    hr = tb_clean.str.slice(0, 2).cast(pl.Int8)
    mn = tb_clean.str.slice(3, 2).cast(pl.Int8)
    return (
        df.with_columns(
            tb_clean.alias("tb_norm"),
            hr.alias("hr"),
            mn.alias("mn"),
            (hr.cast(pl.Int16) * 4 + (mn.cast(pl.Int16) // 15)).alias("block_idx"),
            cap_expr().alias("stat_cap"),
        )
        .with_columns(
            (pl.col("mcp_rs_mwh") >= pl.col("stat_cap") - 1.0).alias("is_cap"),
            (pl.col("mcp_rs_mwh") >= 9999.0).alias("is_ge10k"),
            (pl.col("mcp_rs_mwh") <= 1000.0).alias("is_le1k"),
            (pl.col("congestion") == "YES").alias("is_cong"),
            pl.col("date").dt.year().alias("year"),
            pl.col("date").dt.quarter().alias("quarter"),
            (
                pl.col("date").dt.year().cast(pl.String)
                + "-Q"
                + pl.col("date").dt.quarter().cast(pl.String)
            ).alias("yq"),
            pl.col("date").dt.strftime("%Y-%m").alias("ym"),
        )
        .sort(["date", "block_idx"])
    )


def corr_safe(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return 0.0
    xs, ys = x[mask], y[mask]
    if np.std(xs) < 1e-12 or np.std(ys) < 1e-12:
        return 0.0
    return float(np.corrcoef(xs, ys)[0, 1])


def spearman_safe(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return 0.0
    xs, ys = x[mask], y[mask]
    rx = np.argsort(np.argsort(xs)).astype(np.float64)
    ry = np.argsort(np.argsort(ys)).astype(np.float64)
    return corr_safe(rx, ry)


def metrics_dict(y: np.ndarray, yhat: np.ndarray, ref_var: float | None = None) -> dict[str, float]:
    mse = float(np.mean((y - yhat) ** 2))
    mae = float(np.mean(np.abs(y - yhat)))
    rmse = float(np.sqrt(mse))
    denom = float(np.var(y)) if ref_var is None else ref_var
    r2 = 1.0 - mse / (denom + 1e-12)
    ic = corr_safe(y, yhat)
    dir_acc = float(np.mean(np.sign(y) == np.sign(yhat)) * 100.0)
    return {"r2": r2, "ic": ic, "dir": dir_acc, "mae": mae, "rmse": rmse}


def fmt_m(m: dict[str, float]) -> str:
    return f"R2={m['r2']:+.3f} | IC={m['ic']:+.3f} | dir={m['dir']:5.1f}% | MAE={m['mae']:5.0f}"


# =====================================================================
# SECTION 0: Data Integrity & Price Cap Transition Audit
# =====================================================================
def section0_audit(dam15: pl.DataFrame, rtm15: pl.DataFrame, dam_d: pl.DataFrame, rtm_d: pl.DataFrame) -> None:
    print("=" * 96)
    print("SECTION 0: DATA INTEGRITY & STATUTORY PRICE-CAP TRANSITION AUDIT")
    print("=" * 96)
    print(f"DAM 15-min rows: {dam15.height:,} | range: {dam15['date'].min()} -> {dam15['date'].max()} | unique days: {dam15['date'].n_unique()}")
    print(f"RTM 15-min rows: {rtm15.height:,} | range: {rtm15['date'].min()} -> {rtm15['date'].max()} | unique days: {rtm15['date'].n_unique()}")

    # Cross-check 15-min simple average MCP vs daily table MCP
    d_chk = (
        dam15.group_by("date")
        .agg(pl.col("mcp_rs_mwh").mean().alias("m15"), pl.len().alias("n"))
        .join(dam_d.select("date", pl.col("mcp_rs_mwh").alias("md")), on="date")
    )
    print(f"DAM 15m vs daily max |MCP diff|: {float((d_chk['m15'] - d_chk['md']).abs().max()):.4f} Rs/MWh | days n!=96: {d_chk.filter(pl.col('n') != 96).height}")

    r_chk = (
        rtm15.group_by("date")
        .agg(pl.col("mcp_rs_mwh").mean().alias("m15"), pl.len().alias("n"))
        .join(rtm_d.select("date", pl.col("mcp_rs_mwh").alias("md")), on="date")
    )
    r_full = r_chk.filter(pl.col("n") == 96)
    r_part = r_chk.filter(pl.col("n") != 96).sort("date")
    print(f"RTM 15m (n=96) vs daily max |MCP diff|: {float((r_full['m15'] - r_full['md']).abs().max()):.4f} Rs/MWh | median: {float((r_full['m15'] - r_full['md']).abs().median()):.4f}")
    print("RTM partial days (n != 96):")
    for row in r_part.iter_rows(named=True):
        sub = rtm15.filter(pl.col("date") == row["date"])
        print(f"  {row['date']}: n={row['n']} blocks, last_block={sub['tb_norm'][-1]}, 15m_mean={row['m15']:.2f}, rtm_daily={row['md']:.2f}")

    # Exact cap transition checks
    for nm, df in [("DAM", dam15), ("RTM", rtm15)]:
        gt12 = df.filter(pl.col("mcp_rs_mwh") > 12000.0)
        gt10 = df.filter(pl.col("mcp_rs_mwh") > 10000.0)
        hit12 = df.filter((pl.col("mcp_rs_mwh") >= 11999.0) & (pl.col("mcp_rs_mwh") <= 12001.0))
        hit10 = df.filter((pl.col("mcp_rs_mwh") >= 9999.0) & (pl.col("mcp_rs_mwh") <= 10001.0) & (pl.col("date") >= pl.lit(CAP_DATE_10K)))
        print(
            f"{nm} cap audit: >12k={gt12.height} ({gt12['date'].min()}..{gt12['date'].max()}, max={gt12['mcp_rs_mwh'].max():.2f}) | "
            f"==12k={hit12.height} ({hit12['date'].min()}..{hit12['date'].max()}) | "
            f">10k={gt10.height} (last={gt10['date'].max()}) | "
            f"==10k post-2023-04-04={hit10.height} (first={hit10['date'].min()})"
        )


# =====================================================================
# SECTION 1: Structural Duck-Curve & Cap-Saturation Evolution
# =====================================================================
def agg_regime_table(df: pl.DataFrame, group_col: str) -> pl.DataFrame:
    return (
        df.group_by(group_col)
        .agg(
            pl.len().alias("n_blocks"),
            pl.col("date").n_unique().alias("n_days"),
            pl.col("mcp_rs_mwh").mean().alias("all_mcp"),
            pl.col("mcp_rs_mwh").filter((pl.col("hr") >= 0) & (pl.col("hr") <= 5)).mean().alias("night_mcp"),
            pl.col("mcp_rs_mwh").filter((pl.col("hr") >= 10) & (pl.col("hr") <= 15)).mean().alias("solar_mcp"),
            pl.col("mcp_rs_mwh").filter((pl.col("hr") >= 18) & (pl.col("hr") <= 21)).mean().alias("eve_18_22_mcp"),
            pl.col("mcp_rs_mwh").filter((pl.col("hr") >= 18) & (pl.col("hr") <= 22)).mean().alias("eve_18_23_mcp"),
            (pl.col("is_cap").mean() * 100.0).alias("cap_pct"),
            (pl.col("is_cap").filter((pl.col("hr") >= 18) & (pl.col("hr") <= 21)).mean() * 100.0).alias("eve_cap_pct"),
            (pl.col("is_cap").filter((pl.col("hr") >= 10) & (pl.col("hr") <= 15)).mean() * 100.0).alias("solar_cap_pct"),
            (pl.col("is_le1k").mean() * 100.0).alias("le1k_pct"),
            (pl.col("is_le1k").filter((pl.col("hr") >= 10) & (pl.col("hr") <= 15)).mean() * 100.0).alias("solar_le1k_pct"),
            (pl.col("is_cong").mean() * 100.0).alias("cong_pct"),
            (pl.col("mcv_mw").sum() / (pl.col("purchase_bid_mw").sum() + 1e-9) * 100.0).alias("clear_pct"),
        )
        .with_columns(
            (pl.col("eve_18_22_mcp") - pl.col("solar_mcp")).alias("duck_gap"),
            (pl.col("eve_18_22_mcp") / (pl.col("solar_mcp") + 1e-9)).alias("eve_solar_ratio"),
            (pl.col("night_mcp") - pl.col("solar_mcp")).alias("night_solar_gap"),
        )
        .sort(group_col)
    )


def print_regime_table(tbl: pl.DataFrame, col: str, title: str) -> None:
    print(f"\n--- {title} ---")
    hdr = (
        f"{col:8s} | {'Days':>4s} | {'All':>6s} | {'Night':>6s} | {'Solar':>6s} | {'Eve18-22':>8s} | "
        f"{'Eve-Sol':>7s} | {'E/S':>4s} | {'Cap%':>5s} | {'EveCap%':>7s} | {'<=1k%':>5s} | {'Sol<=1k%':>8s} | {'Cong%':>5s} | {'Clr%':>5s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in tbl.iter_rows(named=True):
        print(
            f"{str(r[col]):8s} | {r['n_days']:4d} | {r['all_mcp']:6.0f} | {r['night_mcp']:6.0f} | {r['solar_mcp']:6.0f} | "
            f"{r['eve_18_22_mcp']:8.0f} | {r['duck_gap']:+7.0f} | {r['eve_solar_ratio']:4.2f} | "
            f"{r['cap_pct']:5.2f} | {r['eve_cap_pct']:7.2f} | {r['le1k_pct']:5.2f} | {r['solar_le1k_pct']:8.2f} | "
            f"{r['cong_pct']:5.2f} | {r['clear_pct']:5.1f}"
        )


def section1_duck_curve(dam15: pl.DataFrame, rtm15: pl.DataFrame) -> None:
    print("\n" + "=" * 96)
    print("SECTION 1: STRUCTURAL DUCK-CURVE & CAP-SATURATION EVOLUTION (2022 -> 2026)")
    print("Sessions: Night = 00-06 (hr 0..5), Solar = 10-16 (hr 10..15), Eve = 18-22 (hr 18..21)")
    print("Note: Statutory cap = Rs 20k (Apr 1-2, 2022), Rs 12k (Apr 3, 2022-Apr 3, 2023), Rs 10k (Apr 4, 2023+)")
    print("=" * 96)

    rtm_clean = rtm15.filter(pl.col("date") < pl.date(2026, 12, 20))  # exclude partial live day for full-day stats
    print_regime_table(agg_regime_table(dam15, "year"), "year", "DAM ANNUAL REGIME (2022-2026)")
    print_regime_table(agg_regime_table(rtm_clean, "year"), "year", "RTM ANNUAL REGIME (2022-2026, excl partial 2026-12-20)")
    print_regime_table(agg_regime_table(dam15, "yq"), "yq", "DAM QUARTERLY REGIME (2022-Q2 -> 2026-Q4)")
    print_regime_table(agg_regime_table(rtm_clean, "yq"), "yq", "RTM QUARTERLY REGIME (2022-Q2 -> 2026-Q4)")

    # Bonus: solar floor evolution (<= Rs 0, <= Rs 500, <= Rs 1000, <= Rs 2000)
    print("\n--- DAM SOLAR-NOON (10-16 IST) FLOOR TAIL EVOLUTION ---")
    sol = (
        dam15.filter((pl.col("hr") >= 10) & (pl.col("hr") <= 15))
        .group_by("year")
        .agg(
            (pl.col("mcp_rs_mwh") <= 100.0).mean().mul(100.0).alias("le100"),
            (pl.col("mcp_rs_mwh") <= 500.0).mean().mul(100.0).alias("le500"),
            (pl.col("mcp_rs_mwh") <= 1000.0).mean().mul(100.0).alias("le1000"),
            (pl.col("mcp_rs_mwh") <= 2000.0).mean().mul(100.0).alias("le2000"),
            pl.col("mcp_rs_mwh").quantile(0.10).alias("p10"),
            pl.col("mcp_rs_mwh").median().alias("p50"),
            pl.col("mcp_rs_mwh").quantile(0.90).alias("p90"),
        )
        .sort("year")
    )
    for r in sol.iter_rows(named=True):
        print(
            f"  {r['year']}: <=100: {r['le100']:5.2f}% | <=500: {r['le500']:5.2f}% | <=1k: {r['le1000']:5.2f}% | "
            f"<=2k: {r['le2000']:5.2f}% | p10={r['p10']:5.0f}, p50={r['p50']:5.0f}, p90={r['p90']:5.0f}"
        )

    # Check RTM - DAM intraday spread by year & session
    print("\n--- RTM - DAM MEAN SPREAD BY YEAR & SESSION (Rs/MWh, excl partial 2026-12-20) ---")
    j = (
        dam15.select("date", "block_idx", "year", "hr", pl.col("mcp_rs_mwh").alias("dam_mcp"))
        .join(
            rtm_clean.select("date", "block_idx", pl.col("mcp_rs_mwh").alias("rtm_mcp")),
            on=["date", "block_idx"],
            how="inner",
        )
        .with_columns((pl.col("rtm_mcp") - pl.col("dam_mcp")).alias("spd"))
    )
    st = (
        j.group_by("year")
        .agg(
            pl.col("spd").mean().alias("all"),
            pl.col("spd").filter((pl.col("hr") >= 0) & (pl.col("hr") <= 5)).mean().alias("night"),
            pl.col("spd").filter((pl.col("hr") >= 6) & (pl.col("hr") <= 9)).mean().alias("morn"),
            pl.col("spd").filter((pl.col("hr") >= 10) & (pl.col("hr") <= 15)).mean().alias("solar"),
            pl.col("spd").filter((pl.col("hr") >= 16) & (pl.col("hr") <= 17)).mean().alias("ramp"),
            pl.col("spd").filter((pl.col("hr") >= 18) & (pl.col("hr") <= 21)).mean().alias("eve"),
            pl.col("spd").filter((pl.col("hr") >= 22) & (pl.col("hr") <= 23)).mean().alias("late"),
        )
        .sort("year")
    )
    for r in st.iter_rows(named=True):
        print(
            f"  {r['year']}: All={r['all']:+6.1f} | Night={r['night']:+6.1f} | Morn={r['morn']:+6.1f} | "
            f"Solar={r['solar']:+6.1f} | Ramp={r['ramp']:+6.1f} | Eve(18-22)={r['eve']:+6.1f} | Late(22-24)={r['late']:+6.1f}"
        )


# =====================================================================
# SECTION 2: Predicting MCP-MCV Monthly Covariance Bias
# =====================================================================
@jax.jit
def ridge_fit_predict(X_tr: jnp.ndarray, y_tr: jnp.ndarray, X_te: jnp.ndarray, lam: float) -> jnp.ndarray:
    mu = jnp.mean(X_tr, axis=0)
    sd = jnp.std(X_tr, axis=0) + 1e-8
    Xtr = (X_tr - mu) / sd
    Xte = (X_te - mu) / sd
    ym = jnp.mean(y_tr)
    ytr = y_tr - ym
    d = Xtr.shape[1]
    w = jnp.linalg.solve(Xtr.T @ Xtr + lam * jnp.eye(d), Xtr.T @ ytr)
    return Xte @ w + ym


def section2_cov_bias(dam15: pl.DataFrame, rtm15: pl.DataFrame, dam_d: pl.DataFrame, rtm_d: pl.DataFrame) -> None:
    print("\n" + "=" * 96)
    print("SECTION 2: PREDICTING MCP-MCV MONTHLY COVARIANCE BIAS (DDR_exact - SimpleMean)")
    print("=" * 96)

    rtm_clean = rtm15.filter(pl.col("date") < pl.date(2026, 12, 20))
    rtm_d_clean = rtm_d.filter(pl.col("date") < pl.date(2026, 12, 20))

    d_shape = (
        dam15.group_by("ym")
        .agg(
            pl.col("is_cap").mean().alias("cap_frac"),
            pl.col("is_le1k").mean().alias("floor_frac"),
            pl.col("is_cong").mean().alias("cong_frac"),
            (
                pl.col("mcp_rs_mwh").filter((pl.col("hr") >= 18) & (pl.col("hr") <= 21)).mean()
                - pl.col("mcp_rs_mwh").filter((pl.col("hr") >= 10) & (pl.col("hr") <= 15)).mean()
            ).alias("duck_gap"),
            (
                (pl.col("mcp_rs_mwh") * pl.col("mcv_mw")).sum() / pl.col("mcv_mw").sum()
            ).alias("block_vwap"),
        )
    )
    r_m = rtm_d_clean.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym")).group_by("ym").agg(
        pl.col("mcp_rs_mwh").mean().alias("rtm_mcp"),
        pl.col("mcv_mwh").mean().alias("rtm_mcv"),
    )

    m = (
        dam_d.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym"))
        .group_by("ym")
        .agg(
            pl.len().alias("n_days"),
            ((pl.col("mcp_rs_mwh") * pl.col("mcv_mwh")).sum() / pl.col("mcv_mwh").sum()).alias("ddr_exact"),
            pl.col("mcp_rs_mwh").mean().alias("simple_mean"),
            pl.col("mcp_rs_mwh").std(ddof=0).alias("std_mcp"),
            pl.col("mcv_mwh").mean().alias("mean_mcv"),
            pl.col("mcv_mwh").std(ddof=0).alias("std_mcv"),
            pl.corr("mcp_rs_mwh", "mcv_mwh").alias("corr_mcp_mcv"),
            (pl.col("mcv_mwh").sum() / pl.col("purchase_bid_mwh").sum()).alias("clear_ratio"),
            ((pl.col("purchase_bid_mwh").sum() - pl.col("sell_bid_mwh").sum()) / (pl.col("purchase_bid_mwh").sum() + pl.col("sell_bid_mwh").sum())).alias("bid_imb"),
            (pl.col("mcp_rs_mwh") - pl.col("weighted_mcp_rs_mwh")).mean().alias("daily_intra_gap"),
        )
        .join(d_shape, on="ym", how="left")
        .join(r_m, on="ym", how="left")
        .with_columns(
            (pl.col("ddr_exact") - pl.col("simple_mean")).alias("cov_bias"),
            (pl.col("std_mcv") / pl.col("mean_mcv")).alias("cv_mcv"),
            (pl.col("rtm_mcp") - pl.col("simple_mean")).alias("rtm_dam_spread"),
            (pl.col("block_vwap") - pl.col("ddr_exact")).alias("block_vwap_err"),
            pl.col("ym").str.slice(5, 2).cast(pl.Int32).alias("month_num"),
        )
        .with_columns(
            (2.0 * np.pi * pl.col("month_num") / 12.0).sin().alias("sin_m"),
            (2.0 * np.pi * pl.col("month_num") / 12.0).cos().alias("cos_m"),
        )
        .sort("ym")
    )

    # Full-sample summary & notable months
    full_m = m.filter(pl.col("ym") <= "2026-11")
    bias_all = full_m["cov_bias"].to_numpy()
    print(
        f"Full months: {full_m.height} (2022-04 -> 2026-11) | mean={bias_all.mean():+.2f}, std={bias_all.std():.2f}, "
        f"min={bias_all.min():+.2f} ({full_m['ym'][int(np.argmin(bias_all))]}), max={bias_all.max():+.2f} ({full_m['ym'][int(np.argmax(bias_all))]}), "
        f"%neg={(bias_all < 0).mean()*100:.1f}%"
    )
    print("\nExtreme / Reference Months (cov_bias = DDR_exact - SimpleMean):")
    ext_yms = set(["2025-07", "2026-04", "2026-08", "2026-09", "2026-10", "2026-11", "2026-12"])
    top_neg = set(m.sort("cov_bias").head(5)["ym"].to_list())
    top_pos = set(m.sort("cov_bias", descending=True).head(5)["ym"].to_list())
    show = m.filter(pl.col("ym").is_in(list(ext_yms | top_neg | top_pos))).sort("ym")
    print(f"  {'Month':7s} | {'n':>2s} | {'DDR':>6s} | {'Simple':>6s} | {'Bias':>7s} | {'Corr':>6s} | {'sdMCP':>5s} | {'cvMCV':>5s} | {'Clr%':>5s} | {'Cap%':>5s} | {'RTM-DAM':>7s} | {'DuckGap':>7s}")
    for r in show.iter_rows(named=True):
        print(
            f"  {r['ym']:7s} | {r['n_days']:2d} | {r['ddr_exact']:6.1f} | {r['simple_mean']:6.1f} | {r['cov_bias']:+7.2f} | "
            f"{r['corr_mcp_mcv']:+6.3f} | {r['std_mcp']:5.0f} | {r['cv_mcv']:5.3f} | {r['clear_ratio']*100:5.1f} | "
            f"{r['cap_frac']*100:5.2f} | {r['rtm_dam_spread']:+7.1f} | {r['duck_gap']:+7.0f}"
        )

    # Monthly seasonal profile of cov_bias
    print("\nMean cov_bias by calendar month (2022-04 -> 2026-11):")
    seas = full_m.group_by("month_num").agg(
        pl.len().alias("n"),
        pl.col("cov_bias").mean().alias("mean_bias"),
        pl.col("cov_bias").median().alias("med_bias"),
        pl.col("corr_mcp_mcv").mean().alias("mean_corr"),
        (pl.col("cov_bias") < 0).mean().mul(100.0).alias("pct_neg"),
    ).sort("month_num")
    for r in seas.iter_rows(named=True):
        print(f"  M{r['month_num']:02d} (n={r['n']}): mean={r['mean_bias']:+7.2f} | med={r['med_bias']:+7.2f} | mean_corr={r['mean_corr']:+6.3f} | %neg={r['pct_neg']:5.1f}%")

    # Create strictly lagged predictors (prior month m-1 only!)
    lag_cols = [
        "cov_bias", "corr_mcp_mcv", "clear_ratio", "cap_frac", "floor_frac",
        "rtm_dam_spread", "duck_gap", "std_mcp", "cv_mcv", "bid_imb", "simple_mean",
    ]
    m_lag = m.with_columns(
        [pl.col(c).shift(1).alias(f"{c}_prev") for c in lag_cols]
        + [pl.col("cov_bias").shift(12).alias("cov_bias_yoy")]
        + [pl.col("cov_bias").rolling_mean(3).shift(1).alias("cov_bias_ma3")]
    )

    # Univariate causal correlations (2023-01 -> 2026-11, n=47 full months)
    eval_df = m_lag.filter((pl.col("ym") >= "2023-01") & (pl.col("ym") <= "2026-11"))
    y_ev = eval_df["cov_bias"].to_numpy()
    print(f"\nUnivariate Lag-1 Correlations with cov_bias(m) [2023-01 -> 2026-11, n={eval_df.height} full months]:")
    for c in [
        "cov_bias_prev", "corr_mcp_mcv_prev", "clear_ratio_prev", "cap_frac_prev",
        "floor_frac_prev", "rtm_dam_spread_prev", "duck_gap_prev", "std_mcp_prev",
        "cv_mcv_prev", "bid_imb_prev", "simple_mean_prev", "cov_bias_yoy", "cov_bias_ma3",
        "sin_m", "cos_m",
    ]:
        xv = eval_df[c].to_numpy()
        print(f"  {c:22s}: Pearson r={corr_safe(xv, y_ev):+.3f} | Spearman rho={spearman_safe(xv, y_ev):+.3f}")

    # Strictly causal expanding walk-forward (train strictly < ym, test ym in 2023-01..2026-11)
    # Also evaluate including 2026-12 MTD as a separate reported row!
    def eval_monthly_wf(frame: pl.DataFrame, feat_cols: list[str], lam: float, test_end: str = "2026-11") -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
        sub = frame.filter(pl.col("cov_bias_prev").is_finite()).sort("ym")
        yms = sub["ym"].to_list()
        X = jnp.asarray(sub.select(feat_cols).to_numpy(), dtype=jnp.float64)
        y = jnp.asarray(sub["cov_bias"].to_numpy(), dtype=jnp.float64)
        trues, preds, out_yms = [], [], []
        for i, ym in enumerate(yms):
            if ym < "2023-01" or ym > test_end:
                continue
            p = float(ridge_fit_predict(X[:i], y[:i], X[i:i+1], lam)[0])
            trues.append(float(y[i]))
            preds.append(p)
            out_yms.append(ym)
        return np.array(trues), np.array(preds), np.array(out_yms), out_yms

    def report_cb(name: str, yt: np.ndarray, yp: np.ndarray) -> None:
        r2 = 1.0 - np.mean((yt - yp) ** 2) / (np.var(yt) + 1e-12)
        r2_0 = 1.0 - np.mean((yt - yp) ** 2) / (np.mean(yt ** 2) + 1e-12)
        ic = corr_safe(yt, yp)
        rho = spearman_safe(yt, yp)
        sign_acc = float(np.mean(np.sign(yt) == np.sign(yp)) * 100.0) if np.all(np.abs(yp) > 0) else float(np.mean((yt >= 0) == (yp >= 0)) * 100.0)
        hi = np.abs(yt) >= 25.0
        sign_hi = float(np.mean(np.sign(yt[hi]) == np.sign(yp[hi])) * 100.0) if hi.sum() > 0 else 0.0
        mae = float(np.mean(np.abs(yt - yp)))
        rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
        print(
            f"  {name:28s} | R2={r2:+.3f} (vs0:{r2_0:+.3f}) | IC={ic:+.3f} rho={rho:+.3f} | "
            f"sign={sign_acc:5.1f}% (|b|>=25: {sign_hi:5.1f}%) | MAE={mae:5.1f} RMSE={rmse:5.1f}"
        )

    sub_all = m_lag.filter(pl.col("cov_bias_prev").is_finite()).sort("ym")
    yms_all = sub_all["ym"].to_list()
    yt_list, y_expmean, y_lag1, y_ma3, y_yoy = [], [], [], [], []
    y_all_arr = sub_all["cov_bias"].to_numpy()
    for i, ym in enumerate(yms_all):
        if ym < "2023-01" or ym > "2026-11":
            continue
        yt_list.append(y_all_arr[i])
        y_expmean.append(np.mean(y_all_arr[:i]))
        y_lag1.append(y_all_arr[i - 1])
        y_ma3.append(np.mean(y_all_arr[max(0, i - 3):i]))
        y_yoy.append(sub_all["cov_bias_yoy"][i] if sub_all["cov_bias_yoy"][i] is not None and np.isfinite(sub_all["cov_bias_yoy"][i]) else np.mean(y_all_arr[:i]))
    yt_b = np.array(yt_list)

    print(f"\nExpanding Walk-Forward OOS (2023-01 -> 2026-11, n={len(yt_b)} full months, ZERO look-ahead):")
    report_cb("Baseline: Zero", yt_b, np.zeros_like(yt_b))
    report_cb("Baseline: Expanding Mean", yt_b, np.array(y_expmean))
    report_cb("Baseline: Lag-1 (m-1)", yt_b, np.array(y_lag1))
    report_cb("Baseline: Trailing 3m Mean", yt_b, np.array(y_ma3))
    report_cb("Baseline: YoY (m-12)", yt_b, np.array(y_yoy))

    core_feats = ["clear_ratio_prev", "cap_frac_prev", "rtm_dam_spread_prev", "duck_gap_prev", "corr_mcp_mcv_prev"]
    specs = [
        ("Ridge core5 (lam=5)", core_feats, 5.0),
        ("Ridge core5 (lam=15)", core_feats, 15.0),
        ("Ridge core5+lag1 (lam=10)", core_feats + ["cov_bias_prev"], 10.0),
        ("Ridge core5+seas (lam=10)", core_feats + ["sin_m", "cos_m"], 10.0),
        ("Ridge core5+lag1+seas (l=15)", core_feats + ["cov_bias_prev", "sin_m", "cos_m"], 15.0),
        ("Ridge seas only (lam=2)", ["sin_m", "cos_m"], 2.0),
        ("Ridge corr+seas (lam=5)", ["corr_mcp_mcv_prev", "sin_m", "cos_m"], 5.0),
    ]
    for nm, fcols, lam in specs:
        yt, yp, _, _ = eval_monthly_wf(m_lag, fcols, lam, test_end="2026-11")
        report_cb(nm, yt, yp)

    # Check 2026-12 MTD out-of-sample prediction + 48-month check
    yt48, yp48, ym48, _ = eval_monthly_wf(m_lag, core_feats + ["cov_bias_prev", "sin_m", "cos_m"], 15.0, test_end="2026-12")
    print(f"\n  48-month check incl 2026-12 MTD (actual={yt48[-1]:+.2f}, pred={yp48[-1]:+.2f}):")
    report_cb("core5+lag1+seas (n=48)", yt48, yp48)

    # Standardized weights of full model fit on 2022-05 -> 2026-11
    f_fit = core_feats + ["cov_bias_prev", "sin_m", "cos_m"]
    fit_df = m_lag.filter(pl.col("cov_bias_prev").is_finite() & (pl.col("ym") <= "2026-11"))
    Xf = jnp.asarray(fit_df.select(f_fit).to_numpy(), dtype=jnp.float64)
    yf = jnp.asarray(fit_df["cov_bias"].to_numpy(), dtype=jnp.float64)
    Xfs = (Xf - Xf.mean(axis=0)) / (Xf.std(axis=0) + 1e-8)
    wf = np.asarray(jnp.linalg.solve(Xfs.T @ Xfs + 15.0 * jnp.eye(len(f_fit)), Xfs.T @ (yf - yf.mean())))
    print("\n  Standardized Ridge Weights (2022-05 -> 2026-11, lam=15, Rs/MWh per 1-sigma):")
    for c, w in sorted(zip(f_fit, wf), key=lambda kv: abs(kv[1]), reverse=True):
        print(f"    {c:22s}: {w:+6.2f}")


# =====================================================================
# SECTION 3: Sub-day RTM(t-1) & Same-Day Morning RTM(t, 00-11 IST)
# =====================================================================
def agg_legacy_shape(df: pl.DataFrame, prefix: str) -> pl.DataFrame:
    """Exact match to strategy_02_predict_delta_dam.py for apples-to-apples benchmark."""
    return (
        df.group_by("date")
        .agg(
            (pl.col("mcp_rs_mwh") >= 9999.0).mean().alias(f"{prefix}_cap_frac"),
            (pl.col("mcp_rs_mwh") <= 1000.0).mean().alias(f"{prefix}_floor_frac"),
            pl.col("mcp_rs_mwh").filter((pl.col("hr") >= 10) & (pl.col("hr") <= 15)).mean().alias(f"{prefix}_solar_mcp"),
            pl.col("mcp_rs_mwh").filter((pl.col("hr") >= 18) & (pl.col("hr") <= 22)).mean().alias(f"{prefix}_eve_mcp"),
            pl.col("mcp_rs_mwh").filter((pl.col("hr") >= 0) & (pl.col("hr") <= 5)).mean().alias(f"{prefix}_night_mcp"),
            pl.col("mcp_rs_mwh").std().alias(f"{prefix}_intra_std"),
            (pl.col("congestion") == "YES").sum().cast(pl.Float64).alias(f"{prefix}_cong_cnt"),
            pl.col("mcp_rs_mwh").filter(pl.col("hr") == 23).mean().alias(f"{prefix}_h23_mcp"),
            pl.col("mcp_rs_mwh").filter(pl.col("hr") == 0).mean().alias(f"{prefix}_h00_mcp"),
        )
        .with_columns(
            (pl.col(f"{prefix}_eve_mcp") - pl.col(f"{prefix}_solar_mcp")).alias(f"{prefix}_eve_minus_solar"),
            (pl.col(f"{prefix}_h23_mcp") - pl.col(f"{prefix}_h00_mcp")).alias(f"{prefix}_end_minus_start"),
        )
        .sort("date")
    )


def build_subday_feature_table(
    dam15: pl.DataFrame,
    rtm15: pl.DataFrame,
    dam_d: pl.DataFrame,
    rtm_d: pl.DataFrame,
    gdam_d: pl.DataFrame,
) -> tuple[pl.DataFrame, dict[str, list[str]], pl.DataFrame]:
    d15 = agg_legacy_shape(dam15, "d15")
    r15 = agg_legacy_shape(rtm15, "r15")

    # Join DAM(t) and RTM(t) at 15-min block resolution for exact session spreads!
    blk = dam15.select(
        "date", "block_idx", "hr",
        pl.col("mcp_rs_mwh").alias("d_mcp"),
        pl.col("mcv_mw").alias("d_mcv"),
        pl.col("purchase_bid_mw").alias("d_pb"),
        pl.col("is_cap").cast(pl.Float64).alias("d_cap"),
    ).join(
        rtm15.select(
            "date", "block_idx",
            pl.col("mcp_rs_mwh").alias("r_mcp"),
            pl.col("mcv_mw").alias("r_mcv"),
            pl.col("purchase_bid_mw").alias("r_pb"),
            pl.col("is_cap").cast(pl.Float64).alias("r_cap"),
            pl.col("is_cong").cast(pl.Float64).alias("r_cong"),
        ),
        on=["date", "block_idx"],
        how="left",
    ).with_columns(
        (pl.col("r_mcp") - pl.col("d_mcp")).alias("rd_spd"),
    )

    # Full-day sessions (used ONLY shifted by +1 day -> i.e. day t-1!)
    def sess_agg(mask: pl.Expr, name: str) -> list[pl.Expr]:
        return [
            pl.col("r_mcp").filter(mask).mean().alias(f"rtm_s_{name}_mcp"),
            pl.col("rd_spd").filter(mask).mean().alias(f"rtm_s_{name}_spd"),
            pl.col("r_cap").filter(mask).mean().alias(f"rtm_s_{name}_cap"),
            pl.col("r_mcv").filter(mask).mean().alias(f"rtm_s_{name}_mcv"),
        ]

    r_prev_sess = (
        blk.group_by("date")
        .agg(
            sess_agg((pl.col("hr") >= 0) & (pl.col("hr") <= 5), "night")
            + sess_agg((pl.col("hr") >= 6) & (pl.col("hr") <= 9), "morn")
            + sess_agg((pl.col("hr") >= 10) & (pl.col("hr") <= 15), "solar")
            + sess_agg((pl.col("hr") >= 16) & (pl.col("hr") <= 17), "ramp")
            + sess_agg((pl.col("hr") >= 18) & (pl.col("hr") <= 21), "eve")
            + sess_agg((pl.col("hr") >= 22) & (pl.col("hr") <= 23), "late")
        )
        .with_columns((pl.col("date") + pl.duration(days=1)).alias("date"))  # STRICTLY SHIFT t-1 -> t!
        .sort("date")
    )

    # Same-day morning RTM(t) blocks STRICTLY BEFORE 11:00 IST (block_idx <= 43 -> 00:00-11:00,
    # cleared by ~09:45 IST, 2h+ before DAM 12:00 gate close!)
    # Also compute 00-09, 00-10, 00-11:30 for cutoff sensitivity audit!
    r_same_morn = (
        blk.group_by("date")
        .agg(
            pl.col("rd_spd").filter(pl.col("block_idx") <= 35).mean().alias("rtm_t_spd_00_09"),
            pl.col("rd_spd").filter(pl.col("block_idx") <= 39).mean().alias("rtm_t_spd_00_10"),
            pl.col("rd_spd").filter(pl.col("block_idx") <= 43).mean().alias("rtm_t_spd_00_11"),
            pl.col("rd_spd").filter(pl.col("block_idx") <= 45).mean().alias("rtm_t_spd_00_1130"),
            # Sub-windows within 00-11 IST
            pl.col("rd_spd").filter((pl.col("hr") >= 0) & (pl.col("hr") <= 5)).mean().alias("rtm_t_night_spd"),
            pl.col("rd_spd").filter((pl.col("hr") >= 6) & (pl.col("hr") <= 9)).mean().alias("rtm_t_morn_spd"),
            pl.col("rd_spd").filter(pl.col("hr") == 10).mean().alias("rtm_t_h10_spd"),
            pl.col("rd_spd").filter((pl.col("block_idx") >= 32) & (pl.col("block_idx") <= 43)).mean().alias("rtm_t_08_11_spd"),
            pl.col("r_mcp").filter(pl.col("block_idx") <= 43).mean().alias("rtm_t_mcp_00_11"),
            pl.col("r_cap").filter(pl.col("block_idx") <= 43).mean().alias("rtm_t_cap_00_11"),
            pl.col("r_cong").filter(pl.col("block_idx") <= 43).mean().alias("rtm_t_cong_00_11"),
            (pl.col("r_mcv").filter(pl.col("block_idx") <= 43).sum() / (pl.col("r_pb").filter(pl.col("block_idx") <= 43).sum() + 1.0)).alias("rtm_t_clr_00_11"),
            (pl.col("r_mcv").filter(pl.col("block_idx") <= 43).sum() / (pl.col("d_mcv").filter(pl.col("block_idx") <= 43).sum() + 1.0)).alias("rtm_t_volratio_00_11"),
            pl.col("r_mcp").filter(pl.col("block_idx") <= 43).count().alias("rtm_t_nblk_00_11"),
        )
        .with_columns(
            (pl.col("rtm_t_08_11_spd") - pl.col("rtm_t_night_spd")).alias("rtm_t_slope_00_11"),
            (pl.col("rtm_t_morn_spd") - pl.col("rtm_t_night_spd")).alias("rtm_t_morn_minus_night"),
        )
        .sort("date")
    )

    df_raw = (
        dam_d.join(d15, on="date", how="left")
        .join(
            gdam_d.select(
                "date",
                pl.col("mcp_rs_mwh").alias("gdam_mcp"),
                pl.col("total_mcv_mwh").alias("gdam_mcv"),
                pl.col("wind_mcv_mwh").alias("gdam_wind_mcv"),
                pl.col("other_re_mcv_mwh").alias("gdam_re_mcv"),
                pl.col("hydro_mcv_mwh").alias("gdam_hydro_mcv"),
            ),
            on="date",
            how="left",
        )
        .join(
            rtm_d.select(
                (pl.col("date") + pl.duration(days=1)).alias("date"),
                pl.col("mcp_rs_mwh").alias("rtm_mcp_prev"),
                pl.col("mcv_mwh").alias("rtm_mcv_prev"),
            ),
            on="date",
            how="left",
        )
        .join(
            r15.select(
                (pl.col("date") + pl.duration(days=1)).alias("date"),
                pl.col("r15_cap_frac").alias("rtm_cap_prev"),
                pl.col("r15_eve_minus_solar").alias("rtm_es_prev"),
            ),
            on="date",
            how="left",
        )
        .join(r_prev_sess, on="date", how="left")
        .join(r_same_morn, on="date", how="left")
        .sort("date")
    )

    df_raw = df_raw.with_columns(
        pl.col("mcp_rs_mwh").shift(-1).alias("dam_next"),
        (pl.col("mcp_rs_mwh").shift(-1) - pl.col("mcp_rs_mwh")).alias("target_delta_dam"),
        (pl.col("date") + pl.duration(days=1)).dt.weekday().alias("dow_next"),
        pl.col("date").dt.weekday().alias("dow_t"),
        (pl.col("date") + pl.duration(days=1)).dt.ordinal_day().alias("doy_next"),
        (pl.col("mcp_rs_mwh") - pl.col("mcp_rs_mwh").shift(1)).alias("dam_chg_1d"),
        (pl.col("mcp_rs_mwh") - pl.col("mcp_rs_mwh").shift(2)).alias("dam_chg_2d"),
        (pl.col("mcp_rs_mwh") - pl.col("mcp_rs_mwh").shift(7)).alias("dam_chg_7d"),
        (pl.col("mcp_rs_mwh").shift(6) - pl.col("mcp_rs_mwh").shift(7)).alias("dam_wk_lag_diff"),
        (pl.col("mcp_rs_mwh") - pl.col("mcp_rs_mwh").rolling_mean(7)).alias("dam_vs_ma7"),
        (pl.col("mcp_rs_mwh") - pl.col("mcp_rs_mwh").rolling_mean(14)).alias("dam_vs_ma14"),
        (pl.col("mcp_rs_mwh") - pl.col("weighted_mcp_rs_mwh")).alias("duck_gap"),
        (pl.col("mcv_mwh") / (pl.col("purchase_bid_mwh") + 1.0)).alias("clear_ratio"),
        ((pl.col("purchase_bid_mwh") - pl.col("sell_bid_mwh")) / (pl.col("purchase_bid_mwh") + pl.col("sell_bid_mwh") + 1.0)).alias("bid_imbalance"),
        (pl.col("mcv_mwh") / (pl.col("mcv_mwh").rolling_mean(7) + 1.0) - 1.0).alias("mcv_vs_ma7"),
        (pl.col("rtm_mcp_prev") - pl.col("mcp_rs_mwh").shift(1)).alias("rtm_dam_spread_prev"),
        (pl.col("rtm_mcv_prev") / (pl.col("mcv_mwh").shift(1) + 1.0)).alias("rtm_dam_vol_ratio_prev"),
        (pl.col("gdam_mcp") - pl.col("mcp_rs_mwh")).alias("gdam_dam_spread"),
        (pl.col("gdam_wind_mcv") / (pl.col("mcv_mwh") + 1.0)).alias("gdam_wind_share"),
        (pl.col("gdam_re_mcv") / (pl.col("mcv_mwh") + 1.0)).alias("gdam_re_share"),
        (pl.col("gdam_hydro_mcv") / (pl.col("mcv_mwh") + 1.0)).alias("gdam_hydro_share"),
        (pl.col("d15_cap_frac").shift(6) - pl.col("d15_cap_frac").shift(7)).alias("wk_lag_cap_diff"),
        ((pl.col("date") + pl.duration(days=1)).dt.weekday() == 6).cast(pl.Float64).alias("next_is_sat"),
        ((pl.col("date") + pl.duration(days=1)).dt.weekday() == 7).cast(pl.Float64).alias("next_is_sun"),
        (pl.col("date").dt.weekday() == 6).cast(pl.Float64).alias("t_is_sat"),
        (pl.col("date").dt.weekday() == 7).cast(pl.Float64).alias("t_is_sun"),
        # Also delta between same-day morning RTM surprise and prior-day RTM surprise!
        (pl.col("rtm_t_spd_00_11") - (pl.col("rtm_mcp_prev") - pl.col("mcp_rs_mwh").shift(1))).alias("rtm_spd_accel_t_vs_prev"),
        (pl.col("rtm_t_spd_00_11") - pl.col("rtm_s_eve_spd")).alias("rtm_t_morn_minus_prev_eve"),
    )

    dow_cols = []
    for w in range(1, 7):
        c = f"dow_next_{w}"
        df_raw = df_raw.with_columns((pl.col("dow_next") == w).cast(pl.Float64).alias(c))
        dow_cols.append(c)
    df_raw = df_raw.with_columns(
        (2.0 * np.pi * pl.col("doy_next") / 365.25).sin().alias("sin_doy"),
        (2.0 * np.pi * pl.col("doy_next") / 365.25).cos().alias("cos_doy"),
    )

    f0 = dow_cols + ["next_is_sat", "next_is_sun", "t_is_sat", "t_is_sun", "sin_doy", "cos_doy"]
    f1 = f0 + [
        "dam_chg_1d", "dam_chg_2d", "dam_chg_7d", "dam_wk_lag_diff",
        "dam_vs_ma7", "dam_vs_ma14", "mcp_rs_mwh", "duck_gap",
        "clear_ratio", "bid_imbalance", "mcv_vs_ma7",
    ]
    f2 = f1 + [
        "d15_cap_frac", "d15_floor_frac", "d15_solar_mcp", "d15_eve_mcp",
        "d15_night_mcp", "d15_intra_std", "d15_cong_cnt",
        "d15_eve_minus_solar", "d15_end_minus_start", "wk_lag_cap_diff",
    ]
    f3 = f2 + [
        "rtm_dam_spread_prev", "rtm_dam_vol_ratio_prev", "rtm_cap_prev", "rtm_es_prev",
        "gdam_dam_spread", "gdam_wind_share", "gdam_re_share", "gdam_hydro_share",
    ]

    rtm_prev_sess_cols = [
        "rtm_s_night_spd", "rtm_s_morn_spd", "rtm_s_solar_spd", "rtm_s_eve_spd", "rtm_s_late_spd",
        "rtm_s_eve_cap", "rtm_s_late_cap",
    ]
    rtm_prev_evelate = ["rtm_s_eve_spd", "rtm_s_late_spd", "rtm_s_eve_cap", "rtm_s_late_cap"]
    rtm_t_morn_cols = [
        "rtm_t_spd_00_11", "rtm_t_night_spd", "rtm_t_morn_spd", "rtm_t_h10_spd",
        "rtm_t_slope_00_11", "rtm_t_cap_00_11", "rtm_t_clr_00_11", "rtm_t_volratio_00_11",
        "rtm_spd_accel_t_vs_prev",
    ]
    rtm_t_morn_min = ["rtm_t_spd_00_11", "rtm_t_h10_spd", "rtm_t_cap_00_11", "rtm_t_clr_00_11"]

    groups = {
        "F0_cal": f0,
        "F3_base": f3,
        "F3+RTMprev_sess": f3 + rtm_prev_sess_cols,
        "F3+RTMprev_eve_late": f3 + rtm_prev_evelate,
        "F3+RTMt_00_11_min": f3 + rtm_t_morn_min,
        "F3+RTMt_00_11_full": f3 + rtm_t_morn_cols,
        "F3+eve_late+t_00_11": f3 + rtm_prev_evelate + rtm_t_morn_min,
        "F3+ALL_subday": f3 + rtm_prev_sess_cols + rtm_t_morn_cols,
        "F3+RTMt_00_1130": f3 + ["rtm_t_spd_00_1130", "rtm_t_h10_spd", "rtm_t_cap_00_11", "rtm_t_clr_00_11"],
    }

    all_feat_cols = list(dict.fromkeys(c for lst in groups.values() for c in lst))
    keep = df_raw.filter(pl.col("target_delta_dam").is_finite() & pl.col("dam_vs_ma14").is_finite())
    for c in all_feat_cols:
        keep = keep.with_columns(pl.col(c).fill_null(0.0).fill_nan(0.0))
    return keep, groups, df_raw


def ridge_ew_predict(X_tr: jnp.ndarray, y_tr: jnp.ndarray, w_tr: jnp.ndarray, X_te: jnp.ndarray, lam: float) -> jnp.ndarray:
    ws = w_tr / jnp.sum(w_tr)
    mu = jnp.sum(ws[:, None] * X_tr, axis=0)
    sd = jnp.sqrt(jnp.sum(ws[:, None] * (X_tr - mu) ** 2, axis=0)) + 1e-8
    Xtr = (X_tr - mu) / sd
    Xte = (X_te - mu) / sd
    ym = jnp.sum(ws * y_tr)
    ytr = y_tr - ym
    Xw = Xtr * w_tr[:, None]
    beta = jnp.linalg.solve(Xw.T @ Xtr + lam * jnp.eye(Xtr.shape[1]), Xw.T @ ytr)
    return Xte @ beta + ym


def eval_wf_jax(df: pl.DataFrame, cols: list[str], target_col: str = "target_delta_dam", mode: str = "ridge_ew", half_life: float = 365.0, lam: float = 15.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X_all = jnp.asarray(df.select(cols).to_numpy(), dtype=jnp.float64)
    y_all = jnp.asarray(df[target_col].to_numpy(), dtype=jnp.float64)
    dates = df["date"].to_list()
    yms = np.array([d.strftime("%Y-%m") for d in dates])
    d_ord = np.array([d.toordinal() for d in dates], dtype=np.float64)
    test_months = sorted(set(ym for ym in yms if ym >= "2024-01"))
    preds, trues, idxs = [], [], []
    for ym in test_months:
        tr = yms < ym
        te = yms == ym
        if tr.sum() < 200 or te.sum() == 0:
            continue
        if mode == "ridge":
            p = np.asarray(ridge_fit_predict(X_all[tr], y_all[tr], X_all[te], lam))
        else:
            age = d_ord[tr].max() - d_ord[tr]
            w = jnp.asarray(np.exp(-np.log(2.0) * age / half_life), dtype=jnp.float64)
            p = np.asarray(ridge_ew_predict(X_all[tr], y_all[tr], w, X_all[te], lam))
        preds.append(p)
        trues.append(np.asarray(y_all[te]))
        idxs.append(np.nonzero(te)[0])
    return np.concatenate(idxs), np.concatenate(trues), np.concatenate(preds)


def eval_wf_xgb(df: pl.DataFrame, cols: list[str], target_col: str = "target_delta_dam", half_life: float = 365.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    params = {
        "objective": "reg:squarederror",
        "eval_metric": "mae",
        "tree_method": "hist",
        "max_depth": 3,
        "min_child_weight": 20,
        "learning_rate": 0.03,
        "subsample": 0.75,
        "colsample_bytree": 0.65,
        "reg_lambda": 25.0,
        "reg_alpha": 10.0,
        "gamma": 50.0,
        "seed": 42,
        "nthread": 4,
    }
    X_all = df.select(cols).to_numpy().astype(np.float32)
    y_all = df[target_col].to_numpy().astype(np.float32)
    dates = df["date"].to_list()
    yms = np.array([d.strftime("%Y-%m") for d in dates])
    d_ord = np.array([d.toordinal() for d in dates], dtype=np.float64)
    test_months = sorted(set(ym for ym in yms if ym >= "2024-01"))
    preds, trues, idxs = [], [], []
    for ym in test_months:
        tr = yms < ym
        te = yms == ym
        if tr.sum() < 200 or te.sum() == 0:
            continue
        age = d_ord[tr].max() - d_ord[tr]
        w_tr = np.exp(-np.log(2.0) * age / half_life).astype(np.float32)
        Xtr, ytr = X_all[tr], y_all[tr]
        cut = int(len(ytr) * 0.85)
        bst = xgb.train(
            params=params,
            dtrain=xgb.DMatrix(Xtr[:cut], label=ytr[:cut], weight=w_tr[:cut]),
            num_boost_round=800,
            evals=[(xgb.DMatrix(Xtr[cut:], label=ytr[cut:], weight=w_tr[cut:]), "val")],
            early_stopping_rounds=40,
            verbose_eval=False,
        )
        nt = bst.best_iteration + 1
        bst_full = xgb.train(
            params=params,
            dtrain=xgb.DMatrix(Xtr, label=ytr, weight=w_tr),
            num_boost_round=nt,
            verbose_eval=False,
        )
        preds.append(bst_full.predict(xgb.DMatrix(X_all[te])))
        trues.append(y_all[te])
        idxs.append(np.nonzero(te)[0])
    return np.concatenate(idxs), np.concatenate(trues), np.concatenate(preds)


def load_mcx_pre12_quotes() -> pl.DataFrame:
    rows = []
    for zp in sorted(TICK_DIR.rglob("*.zip")):
        with zipfile.ZipFile(zp) as zf:
            names = [n for n in zf.namelist() if n.endswith(".csv")]
            dated = []
            for n in names:
                tkr = Path(n).name.replace(".csv", "")
                s = tkr.replace("ELECDMBL", "").split("FUT")[0]
                dated.append((dt.date(2000 + int(s[5:7]), MONTH_MAP[s[2:5].upper()], int(s[:2])), n, tkr))
            dated.sort()
            exp, fn, tkr = dated[0]
            raw = zf.read(fn)
            if not raw:
                continue
            d = (
                pl.read_csv(
                    io.BytesIO(raw),
                    schema_overrides={"Date": pl.String, "Time": pl.String, "BuyPrice": pl.Float64, "SellPrice": pl.Float64},
                )
                .filter((pl.col("BuyPrice") > 0) & (pl.col("SellPrice") > 0) & (pl.col("SellPrice") >= pl.col("BuyPrice")))
                .with_columns(
                    (pl.col("Time").str.slice(0, 2).cast(pl.Int64) * 3600 + pl.col("Time").str.slice(3, 2).cast(pl.Int64) * 60).alias("sec")
                )
            )
            if d.height < 15:
                continue
            dd, mm, yyyy = d["Date"][0].split("/")
            td = dt.date(int(yyyy), int(mm), int(dd))

            def snap(t0: int, t1: int) -> tuple[float, float]:
                sub = d.filter((pl.col("sec") >= t0) & (pl.col("sec") <= t1))
                if sub.is_empty():
                    return (float("nan"), float("nan"))
                return (float(sub["BuyPrice"][-1]), float(sub["SellPrice"][-1]))

            b11, a11 = snap(11 * 3600, 12 * 3600)
            cb, ca = snap(21 * 3600, 23 * 3600 + 3600)
            rows.append({"date": td, "ticker": tkr, "in_deliv": (td.year, td.month) == (exp.year, exp.month), "b11": b11, "a11": a11, "cb": cb, "ca": ca})

    return (
        pl.DataFrame(rows)
        .sort(["ticker", "date"])
        .with_columns(
            pl.col("date").shift(-1).over("ticker").alias("exit_date"),
            pl.col("cb").shift(-1).over("ticker").alias("ncb"),
            pl.col("ca").shift(-1).over("ticker").alias("nca"),
        )
        .sort("date")
    )


def backtest_1lot(mcx: pl.DataFrame, df_pred: pl.DataFrame, sig_col: str, thr: float) -> dict[str, float]:
    j = mcx.join(df_pred, on="date", how="inner").filter(pl.col("in_deliv")).sort("date")
    tk_pnls, mk_pnls = [], []
    last_exit = dt.date(1900, 1, 1)
    for r in j.iter_rows(named=True):
        if r["date"] <= last_exit or r["exit_date"] is None:
            continue
        sig = r[sig_col]
        if sig is None or not np.isfinite(sig) or abs(sig) < thr:
            continue
        eb, ea, xb, xa = r["b11"], r["a11"], r["ncb"], r["nca"]
        if not all(np.isfinite([eb, ea, xb, xa])):
            continue
        side = 1 if sig > 0 else -1
        ep = ea if side > 0 else eb
        xp = xb if side > 0 else xa
        tk_pnls.append((side * (xp - ep) - FEE_RT) * LOT_MWH)
        mk_pnls.append((side * (0.5 * (xb + xa) - 0.5 * (eb + ea)) - FEE_RT) * LOT_MWH)
        last_exit = r["exit_date"]
    if len(tk_pnls) < 5:
        return {"n": len(tk_pnls)}
    tk = np.array(tk_pnls)
    mk = np.array(mk_pnls)
    cum = np.cumsum(tk)
    dd = float((cum - np.maximum.accumulate(np.maximum(0.0, cum))).min())
    return {
        "n": len(tk),
        "tk_net": float(cum[-1]),
        "tk_dd": dd,
        "tk_t": float(tk.mean() / (tk.std(ddof=1) / np.sqrt(len(tk)) + 1e-9)),
        "tk_wr": float((tk > 0).mean() * 100.0),
        "tk_pf": float(tk[tk > 0].sum() / (abs(tk[tk <= 0].sum()) + 1e-9)),
        "mk_net": float(mk.sum()),
        "mk_t": float(mk.mean() / (mk.std(ddof=1) / np.sqrt(len(mk)) + 1e-9)),
    }


def section3_subday_rtm(df: pl.DataFrame, groups: dict[str, list[str]], df_raw: pl.DataFrame) -> None:
    print("\n" + "=" * 96)
    print("SECTION 3: SUB-DAY RTM(t-1) & SAME-DAY MORNING RTM(t, 00-11 IST) FOR STRATEGY 2 (dDAM)")
    print("=" * 96)

    # 3A: Standalone univariate IC with target_delta_dam AND non-calendar residual
    i0, y, p_cal = eval_wf_jax(df, groups["F0_cal"], mode="ridge", lam=30.0)
    yrs = np.array([df["date"][int(i)].year for i in i0])
    y_res = y - p_cal
    m26 = yrs == 2026

    print("\n--- 3A. STANDALONE SIGNAL CORRELATIONS WITH dDAM & NON-CALENDAR RESIDUAL (2024-2026 OOS) ---")
    uni_cols = [
        ("rtm_dam_spread_prev", "RTM(t-1)-DAM(t-1) full day [old]"),
        ("rtm_s_night_spd", "RTM(t-1)-DAM(t-1) 00-06 night"),
        ("rtm_s_morn_spd", "RTM(t-1)-DAM(t-1) 06-10 morning"),
        ("rtm_s_solar_spd", "RTM(t-1)-DAM(t-1) 10-16 solar"),
        ("rtm_s_ramp_spd", "RTM(t-1)-DAM(t-1) 16-18 ramp"),
        ("rtm_s_eve_spd", "RTM(t-1)-DAM(t-1) 18-22 eve peak"),
        ("rtm_s_late_spd", "RTM(t-1)-DAM(t-1) 22-24 late night"),
        ("rtm_s_eve_cap", "RTM(t-1) 18-22 cap frac"),
        ("rtm_s_late_cap", "RTM(t-1) 22-24 cap frac"),
        ("rtm_t_spd_00_09", "RTM(t)-DAM(t) 00-09 IST [today]"),
        ("rtm_t_spd_00_10", "RTM(t)-DAM(t) 00-10 IST [today]"),
        ("rtm_t_spd_00_11", "RTM(t)-DAM(t) 00-11 IST [today, safe]"),
        ("rtm_t_spd_00_1130", "RTM(t)-DAM(t) 00-11:30 IST [today]"),
        ("rtm_t_night_spd", "RTM(t)-DAM(t) 00-06 night [today]"),
        ("rtm_t_morn_spd", "RTM(t)-DAM(t) 06-10 morn [today]"),
        ("rtm_t_h10_spd", "RTM(t)-DAM(t) 10-11 solar [today]"),
        ("rtm_t_08_11_spd", "RTM(t)-DAM(t) 08-11 late-morn [today]"),
        ("rtm_t_slope_00_11", "RTM(t) slope (08-11) - (00-06)"),
        ("rtm_t_cap_00_11", "RTM(t) 00-11 cap frac [today]"),
        ("rtm_t_clr_00_11", "RTM(t) 00-11 clear ratio [today]"),
        ("rtm_t_volratio_00_11", "RTM(t)/DAM(t) 00-11 vol ratio"),
        ("rtm_spd_accel_t_vs_prev", "Accel: RTMt(00-11) - RTM(t-1)"),
        ("rtm_t_morn_minus_prev_eve", "RTMt(00-11) - RTM(t-1,18-22)"),
    ]
    print(f"  {'Feature':26s} | {'Description':38s} | {'IC_all':>6s} | {'rIC_all':>7s} | {'rIC_26':>6s}")
    print("  " + "-" * 94)
    for col, desc in uni_cols:
        xv = df[col].to_numpy()[i0]
        print(f"  {col:26s} | {desc:38s} | {corr_safe(xv, y):+6.3f} | {corr_safe(xv, y_res):+7.3f} | {corr_safe(xv[m26], y_res[m26]):+6.3f}")

    # 3B: JAX Ridge EW365 Ablation
    print("\n--- 3B. WALK-FORWARD OOS ABLATION: JAX RIDGE EW365 (2024-2026, ZERO look-ahead) ---")
    ew_preds = {}
    for nm, cols in groups.items():
        if nm == "F0_cal":
            print(f"  {nm:20s} ({len(cols):2d}f) | ALL: {fmt_m(metrics_dict(y, p_cal))}")
            continue
        ix, yt, yp = eval_wf_jax(df, cols, mode="ridge_ew", half_life=365.0, lam=15.0)
        assert np.array_equal(ix, i0)
        ew_preds[nm] = yp
        rp = yp - p_cal
        rm_all = metrics_dict(y_res, rp)
        rm_26 = metrics_dict(y_res[m26], rp[m26])
        print(
            f"  {nm:20s} ({len(cols):2d}f) | ALL: {fmt_m(metrics_dict(yt, yp))} | "
            f"res_ALL: R2={rm_all['r2']:+.3f} IC={rm_all['ic']:+.3f} | 2026 res: R2={rm_26['r2']:+.3f} IC={rm_26['ic']:+.3f}"
        )

    # 3C: XGBoost + 50/50 Blend Ablation on key feature sets
    print("\n--- 3C. WALK-FORWARD OOS: XGBOOST & 50/50 BLEND (XGB + JAX EW365, 2024-2026) ---")
    key_sets = [
        "F3_base",
        "F3+RTMprev_eve_late",
        "F3+RTMprev_sess",
        "F3+RTMt_00_11_min",
        "F3+eve_late+t_00_11",
        "F3+ALL_subday",
        "F3+RTMt_00_1130",
    ]
    blend_preds = {}
    xgb_preds = {}
    for nm in key_sets:
        cols = groups[nm]
        ix, yt, yx = eval_wf_xgb(df, cols)
        assert np.array_equal(ix, i0)
        xgb_preds[nm] = yx
        yb = 0.5 * yx + 0.5 * ew_preds[nm]
        blend_preds[nm] = yb
        rx = yx - p_cal
        rb = yb - p_cal
        rx_all, rx_26 = metrics_dict(y_res, rx), metrics_dict(y_res[m26], rx[m26])
        rb_all, rb_26 = metrics_dict(y_res, rb), metrics_dict(y_res[m26], rb[m26])
        m25 = yrs == 2025
        rb_25 = metrics_dict(y_res[m25], rb[m25])
        print(
            f"  XGB   {nm:19s} | ALL: {fmt_m(metrics_dict(yt, yx))} | "
            f"res_ALL: R2={rx_all['r2']:+.3f} IC={rx_all['ic']:+.3f} | 2026 res: R2={rx_26['r2']:+.3f} IC={rx_26['ic']:+.3f}"
        )
        print(
            f"  BLEND {nm:19s} | ALL: {fmt_m(metrics_dict(yt, yb))} | "
            f"2025 rR2={rb_25['r2']:+.3f} rIC={rb_25['ic']:+.3f} | 2026 rR2={rb_26['r2']:+.3f} rIC={rb_26['ic']:+.3f} | ALL rR2={rb_all['r2']:+.3f} rIC={rb_all['ic']:+.3f}"
        )

    # Top standardized coefficients of best JAX EW365 with morning RTM(t)
    best_ew_name = "F3+eve_late+t_00_11"
    bcols = groups[best_ew_name]
    X_full = jnp.asarray(df.select(bcols).to_numpy(), dtype=jnp.float64)
    y_full = jnp.asarray(df["target_delta_dam"].to_numpy(), dtype=jnp.float64)
    d_ord = np.array([d.toordinal() for d in df["date"].to_list()], dtype=np.float64)
    w_full = jnp.asarray(np.exp(-np.log(2.0) * (d_ord.max() - d_ord) / 365.0), dtype=jnp.float64)
    ws = w_full / jnp.sum(w_full)
    mu = jnp.sum(ws[:, None] * X_full, axis=0)
    sd = jnp.sqrt(jnp.sum(ws[:, None] * (X_full - mu) ** 2, axis=0)) + 1e-8
    Xtr = (X_full - mu) / sd
    Xw = Xtr * w_full[:, None]
    beta = np.asarray(jnp.linalg.solve(Xw.T @ Xtr + 15.0 * jnp.eye(len(bcols)), Xw.T @ (y_full - jnp.sum(ws * y_full))))
    print(f"\n--- 3D. TOP 15 STANDARDIZED WEIGHTS (JAX EW365 on {best_ew_name}) ---")
    for c, w in sorted(zip(bcols, beta), key=lambda kv: abs(kv[1]), reverse=True)[:15]:
        print(f"  {c:26s}: {w:+7.1f} Rs/MWh per 1-sigma")

    # 3E: Blind live update for 2026-12-20 -> Monday 2026-12-21 using real morning RTM(t, 00-11 IST)!
    live_row = df_raw.filter(pl.col("date") == dt.date(2026, 12, 20))
    if live_row.height == 1:
        print("\n--- 3E. LIVE 2026-12-20 MORNING RTM(00-11 IST) CHECK FOR MON 2026-12-21 ---")
        r0 = live_row.to_dicts()[0]
        print(
            f"  Sun 2026-12-20 DAM={r0['mcp_rs_mwh']:.2f} | RTM(00-11)={r0['rtm_t_mcp_00_11']:.2f} (n={r0['rtm_t_nblk_00_11']} blks) | "
            f"RTM-DAM(00-11)={r0['rtm_t_spd_00_11']:+.2f} | h10={r0['rtm_t_h10_spd']:+.2f} | cap={r0['rtm_t_cap_00_11']*100:.1f}% | "
            f"prev_eve_spd={r0['rtm_s_eve_spd']:+.2f} | prev_late_spd={r0['rtm_s_late_spd']:+.2f}"
        )
        for nm in ["F3_base", "F3+eve_late+t_00_11", "F3+ALL_subday"]:
            cs = groups[nm]
            X_f = jnp.asarray(df.select(cs).to_numpy(), dtype=jnp.float64)
            y_f = jnp.asarray(df["target_delta_dam"].to_numpy(), dtype=jnp.float64)
            x_l = np.array([[0.0 if (r0[c] is None or not np.isfinite(r0[c])) else float(r0[c]) for c in cs]], dtype=np.float64)
            p_l = float(ridge_ew_predict(X_f, y_f, w_full, jnp.asarray(x_l, dtype=jnp.float64), 15.0)[0])
            print(f"  JAX EW365 {nm:20s}: dDAM={p_l:+7.1f} -> Mon DAM={r0['mcp_rs_mwh'] + p_l:,.0f}")

    # 3F: Real L1 bid/ask 1-lot non-overlapping MCX pre-12:00 IST backtest
    print("\n--- 3F. STRICT 1-LOT NON-OVERLAPPING MCX ELECDMBL PRE-12:00 BACKTEST (11:45 -> Close(t+1)) ---")
    mcx = load_mcx_pre12_quotes()
    base_df_pred = pl.DataFrame({
        "date": [df["date"][int(i)] for i in i0],
        "base_blend": blend_preds["F3_base"],
        "base_surp": blend_preds["F3_base"] - p_cal,
        "new_min_blend": blend_preds["F3+RTMt_00_11_min"],
        "new_min_surp": blend_preds["F3+RTMt_00_11_min"] - p_cal,
        "new_evet_blend": blend_preds["F3+eve_late+t_00_11"],
        "new_evet_surp": blend_preds["F3+eve_late+t_00_11"] - p_cal,
        "new_all_blend": blend_preds["F3+ALL_subday"],
        "new_all_surp": blend_preds["F3+ALL_subday"] - p_cal,
    })
    for sig_c, thr in [
        ("base_blend", 350), ("new_min_blend", 350), ("new_evet_blend", 350), ("new_all_blend", 350),
        ("base_surp", 300), ("new_min_surp", 300), ("new_evet_surp", 300), ("new_all_surp", 300),
        ("base_surp", 400), ("new_min_surp", 400), ("new_evet_surp", 400), ("new_all_surp", 400),
    ]:
        res = backtest_1lot(mcx, base_df_pred, sig_c, thr)
        if res["n"] >= 5:
            print(
                f"  |{sig_c:14s}|>={thr:3d}: n={res['n']:2d} | Taker net=Rs{res['tk_net']:+9,.0f} DD=Rs{res['tk_dd']:8,.0f} "
                f"t={res['tk_t']:+4.2f} WR={res['tk_wr']:4.1f}% PF={res['tk_pf']:4.2f} | Maker net=Rs{res['mk_net']:+9,.0f} t={res['mk_t']:+4.2f}"
            )


# =====================================================================
# SECTION 4: Two-Part Cap-Aware Model (in JAX)
# =====================================================================
@jax.jit
def fit_predict_frac_logit(
    X_tr: jnp.ndarray,
    y_tr: jnp.ndarray,
    w_tr: jnp.ndarray,
    X_te: jnp.ndarray,
    lam: float = 10.0,
) -> jnp.ndarray:
    """Regularized weighted fractional logistic regression via damped Newton-Raphson (IRLS) in JAX."""
    ws = w_tr / (jnp.sum(w_tr) + 1e-12)
    mu = jnp.sum(ws[:, None] * X_tr, axis=0)
    sd = jnp.sqrt(jnp.sum(ws[:, None] * (X_tr - mu) ** 2, axis=0)) + 1e-8
    Xtr = (X_tr - mu) / sd
    Xte = (X_te - mu) / sd
    n, d = Xtr.shape
    # Add unpenalized intercept
    Xtr_b = jnp.concatenate([jnp.ones((n, 1)), Xtr], axis=1)
    Xte_b = jnp.concatenate([jnp.ones((Xte.shape[0], 1)), Xte], axis=1)
    p0 = jnp.clip(jnp.sum(ws * y_tr), 1e-4, 1.0 - 1e-4)
    beta = jnp.zeros(d + 1).at[0].set(jnp.log(p0 / (1.0 - p0)))
    pen = jnp.eye(d + 1).at[0, 0].set(0.0) * lam

    def body(_, b):
        eta = jnp.clip(Xtr_b @ b, -12.0, 12.0)
        p = jax.nn.sigmoid(eta)
        g = Xtr_b.T @ (w_tr * (p - y_tr)) + pen @ b
        v = w_tr * p * (1.0 - p) + 1e-8
        H = Xtr_b.T @ (Xtr_b * v[:, None]) + pen + 1e-6 * jnp.eye(d + 1)
        step = jnp.linalg.solve(H, g)
        # Damped step for guaranteed stability
        return b - 0.8 * step

    beta = jax.lax.fori_loop(0, 14, body, beta)
    return jax.nn.sigmoid(jnp.clip(Xte_b @ beta, -12.0, 12.0))


def build_session_targets(dam15: pl.DataFrame) -> pl.DataFrame:
    """Build daily + 6-session exact cap decomposition targets (shifted -1 -> day t+1)."""
    # Define 6 non-overlapping sessions summing to exactly 96 blocks:
    # night(24), morn(16), solar(24), ramp(8), eve(16), late(8)
    sessions = [
        ("night", (pl.col("hr") >= 0) & (pl.col("hr") <= 5), 24),
        ("morn", (pl.col("hr") >= 6) & (pl.col("hr") <= 9), 16),
        ("solar", (pl.col("hr") >= 10) & (pl.col("hr") <= 15), 24),
        ("ramp", (pl.col("hr") >= 16) & (pl.col("hr") <= 17), 8),
        ("eve", (pl.col("hr") >= 18) & (pl.col("hr") <= 21), 16),
        ("late", (pl.col("hr") >= 22) & (pl.col("hr") <= 23), 8),
    ]
    exprs = [
        pl.col("is_cap").mean().alias("d_fcap"),
        (pl.col("is_cap").sum() > 0).cast(pl.Float64).alias("d_any_cap"),
        pl.col("mcp_rs_mwh").filter(~pl.col("is_cap")).mean().alias("d_noncap_mcp"),
        pl.col("stat_cap").first().alias("d_stat_cap"),
        pl.col("mcp_rs_mwh").mean().alias("d_all_mcp"),
    ]
    for nm, msk, _ in sessions:
        exprs += [
            pl.col("is_cap").filter(msk).mean().alias(f"s_{nm}_fcap"),
            pl.col("mcp_rs_mwh").filter(msk & (~pl.col("is_cap"))).mean().alias(f"s_{nm}_noncap_mcp"),
            pl.col("mcp_rs_mwh").filter(msk).mean().alias(f"s_{nm}_all_mcp"),
        ]
    daily = dam15.group_by("date").agg(exprs).sort("date")
    # Shift all targets to align with row t predicting t+1
    shift_exprs = [pl.col(c).shift(-1).alias(f"nxt_{c}") for c in daily.columns if c != "date"]
    return daily.with_columns(shift_exprs)


def roc_auc_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_true == 1
    neg = y_true == 0
    np_, nn_ = pos.sum(), neg.sum()
    if np_ == 0 or nn_ == 0:
        return 0.5
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1)
    # Average ties
    _, inv, cnt = np.unique(y_score, return_inverse=True, return_counts=True)
    if np.any(cnt > 1):
        s_r = np.bincount(inv, weights=ranks)
        ranks = (s_r / cnt)[inv]
    return float((ranks[pos].sum() - np_ * (np_ + 1) / 2.0) / (np_ * nn_))


def section4_two_part_cap(df: pl.DataFrame, groups: dict[str, list[str]], dam15: pl.DataFrame) -> None:
    print("\n" + "=" * 96)
    print("SECTION 4: TWO-PART CAP-AWARE MODEL IN JAX (P(cap) + E[MCP | non-cap] vs Unconstrained)")
    print("OOS: 2024-01 -> 2026-12 (statutory cap = Rs 10,000 uniformly on every OOS day!)")
    print("=" * 96)

    sess_t = build_session_targets(dam15)
    j = df.join(sess_t, on="date", how="inner").filter(pl.col("nxt_d_all_mcp").is_finite()).sort("date")
    cols = groups["F3+eve_late+t_00_11"]
    f0_cols = groups["F0_cal"]

    dates = j["date"].to_list()
    yms = np.array([d.strftime("%Y-%m") for d in dates])
    d_ord = np.array([d.toordinal() for d in dates], dtype=np.float64)
    test_months = sorted(set(ym for ym in yms if ym >= "2024-01"))

    X_all = jnp.asarray(j.select(cols).to_numpy(), dtype=jnp.float64)
    y_lvl = j["nxt_d_all_mcp"].to_numpy()
    y_ddam = j["target_delta_dam"].to_numpy()
    dam_t = j["mcp_rs_mwh"].to_numpy()
    y_fcap = j["nxt_d_fcap"].to_numpy()
    y_anycap = j["nxt_d_any_cap"].to_numpy()
    y_nc = j["nxt_d_noncap_mcp"].to_numpy()
    stat_cap_tr = j["nxt_d_stat_cap"].to_numpy()  # historical statutory cap on target day (20k/12k/10k)

    # For regime-consistent non-cap price, also compute post-clip at 10,000? Note y_nc is already < C_t!
    # Check if capping historical pre-2023 non-cap blocks > 10k helps
    y_lvl_10k_cap = np.minimum(y_lvl, 10000.0)
    y_nc_fill = np.where(np.isfinite(y_nc), y_nc, stat_cap_tr)
    y_nc_10k = np.minimum(y_nc_fill, 10000.0)

    # Collect walk-forward predictions
    idx_list = []
    p_plain_r, p_plain_r10k, p_ddam_r, p_2part_raw, p_2part_10k = [], [], [], [], []
    p_cap_frac, p_anycap, p_sess_2part, p_sess_2part_10k, p_xgb_lvl = [], [], [], [], []
    p_cal_ddam = []

    sess_meta = [("night", 24.0 / 96.0), ("morn", 16.0 / 96.0), ("solar", 24.0 / 96.0), ("ramp", 8.0 / 96.0), ("eve", 16.0 / 96.0), ("late", 8.0 / 96.0)]
    s_fcap_arr = {nm: j[f"nxt_s_{nm}_fcap"].to_numpy() for nm, _ in sess_meta}
    s_nc_arr = {nm: j[f"nxt_s_{nm}_noncap_mcp"].to_numpy() for nm, _ in sess_meta}
    s_nc_10k_arr = {}
    for nm, _ in sess_meta:
        raw_v = s_nc_arr[nm]
        filled = np.where(np.isfinite(raw_v), raw_v, stat_cap_tr)
        s_nc_10k_arr[nm] = np.minimum(filled, 10000.0)
        s_nc_arr[nm] = filled

    xgb_params = {
        "objective": "reg:squarederror", "eval_metric": "mae", "tree_method": "hist",
        "max_depth": 3, "min_child_weight": 20, "learning_rate": 0.03,
        "subsample": 0.75, "colsample_bytree": 0.65, "reg_lambda": 25.0,
        "reg_alpha": 10.0, "gamma": 50.0, "seed": 42, "nthread": 4,
    }
    X_np32 = j.select(cols).to_numpy().astype(np.float32)
    X_f0 = jnp.asarray(j.select(f0_cols).to_numpy(), dtype=jnp.float64)

    for ym in test_months:
        tr = yms < ym
        te = yms == ym
        if tr.sum() < 200 or te.sum() == 0:
            continue
        age = d_ord[tr].max() - d_ord[tr]
        w_tr = jnp.asarray(np.exp(-np.log(2.0) * age / 365.0), dtype=jnp.float64)
        w_np = np.asarray(w_tr)
        Xtr, Xte = X_all[tr], X_all[te]

        # Calendar baseline for residual evaluation
        p_cal_ddam.append(np.asarray(ridge_fit_predict(X_f0[tr], jnp.asarray(y_ddam[tr]), X_f0[te], 30.0)))

        # 1. Plain unconstrained Ridge on DAM(t+1) level
        p_plain_r.append(np.asarray(ridge_ew_predict(Xtr, jnp.asarray(y_lvl[tr]), w_tr, Xte, 15.0)))
        # 1b. Plain Ridge trained on 10k-capped historical level
        p_plain_r10k.append(np.asarray(ridge_ew_predict(Xtr, jnp.asarray(y_lvl_10k_cap[tr]), w_tr, Xte, 15.0)))
        # 2. Direct dDAM Ridge -> DAM(t) + dDAM_hat
        p_ddam_r.append(dam_t[te] + np.asarray(ridge_ew_predict(Xtr, jnp.asarray(y_ddam[tr]), w_tr, Xte, 15.0)))

        # 3. Daily Two-Part Cap-Aware Model (in JAX)
        #    Part 1: Fractional logit predicting f_cap(t+1) in [0, 1]
        #    Part 2: Weighted Ridge predicting E[MCP(t+1) | non-cap] weighted by (1 - f_cap)
        pf = np.asarray(fit_predict_frac_logit(Xtr, jnp.asarray(y_fcap[tr]), w_tr, Xte, lam=15.0))
        pa = np.asarray(fit_predict_frac_logit(Xtr, jnp.asarray(y_anycap[tr]), w_tr, Xte, lam=15.0))
        w_nc = jnp.asarray(w_np * np.maximum(1.0 - y_fcap[tr], 0.0), dtype=jnp.float64)
        pnc_raw = np.clip(np.asarray(ridge_ew_predict(Xtr, jnp.asarray(y_nc_fill[tr]), w_nc, Xte, 15.0)), 0.0, 10000.0)
        pnc_10k = np.clip(np.asarray(ridge_ew_predict(Xtr, jnp.asarray(y_nc_10k[tr]), w_nc, Xte, 15.0)), 0.0, 10000.0)
        p_cap_frac.append(pf)
        p_anycap.append(pa)
        p_2part_raw.append(pf * 10000.0 + (1.0 - pf) * pnc_raw)
        p_2part_10k.append(pf * 10000.0 + (1.0 - pf) * pnc_10k)

        # 4. Session-Level Two-Part Cap-Aware Model (6 sessions x {frac_logit, non-cap Ridge})
        tot_s_raw = np.zeros(te.sum())
        tot_s_10k = np.zeros(te.sum())
        for nm, wt in sess_meta:
            sf_tr = s_fcap_arr[nm][tr]
            if sf_tr.mean() < 0.002:
                # Rarely hits cap (e.g., solar): use simple fractional mean or low-reg logit
                psf = np.full(te.sum(), float(np.sum(w_np * sf_tr) / np.sum(w_np)))
            else:
                psf = np.asarray(fit_predict_frac_logit(Xtr, jnp.asarray(sf_tr), w_tr, Xte, lam=15.0))
            ws_nc = jnp.asarray(w_np * np.maximum(1.0 - sf_tr, 0.0), dtype=jnp.float64)
            psnc_r = np.clip(np.asarray(ridge_ew_predict(Xtr, jnp.asarray(s_nc_arr[nm][tr]), ws_nc, Xte, 15.0)), 0.0, 10000.0)
            psnc_k = np.clip(np.asarray(ridge_ew_predict(Xtr, jnp.asarray(s_nc_10k_arr[nm][tr]), ws_nc, Xte, 15.0)), 0.0, 10000.0)
            tot_s_raw += wt * (psf * 10000.0 + (1.0 - psf) * psnc_r)
            tot_s_10k += wt * (psf * 10000.0 + (1.0 - psf) * psnc_k)
        p_sess_2part.append(tot_s_raw)
        p_sess_2part_10k.append(tot_s_10k)

        # 5. Plain XGBoost on DAM(t+1) level (EW365)
        w_f32 = w_np.astype(np.float32)
        cut = int(tr.sum() * 0.85)
        bst = xgb.train(
            params=xgb_params,
            dtrain=xgb.DMatrix(X_np32[tr][:cut], label=y_lvl[tr][:cut].astype(np.float32), weight=w_f32[:cut]),
            num_boost_round=800,
            evals=[(xgb.DMatrix(X_np32[tr][cut:], label=y_lvl[tr][cut:].astype(np.float32), weight=w_f32[cut:]), "val")],
            early_stopping_rounds=40,
            verbose_eval=False,
        )
        nt = bst.best_iteration + 1
        bst_f = xgb.train(params=xgb_params, dtrain=xgb.DMatrix(X_np32[tr], label=y_lvl[tr].astype(np.float32), weight=w_f32), num_boost_round=nt, verbose_eval=False)
        p_xgb_lvl.append(bst_f.predict(xgb.DMatrix(X_np32[te])))

        idx_list.append(np.nonzero(te)[0])

    idx = np.concatenate(idx_list)
    yt = y_lvl[idx]
    yd = y_ddam[idx]
    dt_t = dam_t[idx]
    fcap_t = y_fcap[idx]
    any_t = y_anycap[idx]
    yrs = np.array([dates[int(i)].year for i in idx])
    pcal = np.concatenate(p_cal_ddam)
    y_res = yd - pcal

    pf = np.concatenate(p_cap_frac)
    pa = np.concatenate(p_anycap)

    print(f"\n--- 4A. CAP-BLOCK CLASSIFIER / FRACTION PREDICTOR OOS (2024-2026, n={len(idx)}) ---")
    print(f"  Day has >=1 cap block: base_rate={any_t.mean()*100:.1f}% | AUC={roc_auc_np(any_t, pa):.3f} | Brier={np.mean((any_t - pa)**2):.4f} (const={np.var(any_t):.4f}) | IC={corr_safe(any_t, pa):+.3f}")
    print(f"  Continuous f_cap:      mean={fcap_t.mean()*100:.2f}% | R2={1 - np.mean((fcap_t - pf)**2)/(np.var(fcap_t)+1e-12):+.3f} | IC={corr_safe(fcap_t, pf):+.3f} | MAE={np.mean(np.abs(fcap_t-pf))*100:.2f}%")

    # Evaluate all models on: ALL days, CAP days (f_cap > 0), HIGH-CAP days (f_cap >= 0.15), and implied dDAM!
    cands = [
        ("Ridge level (raw)", np.concatenate(p_plain_r)),
        ("Ridge level (raw, clipped)", np.clip(np.concatenate(p_plain_r), 0.0, 10000.0)),
        ("Ridge level (10k-tr, clip)", np.clip(np.concatenate(p_plain_r10k), 0.0, 10000.0)),
        ("Ridge dDAM -> lvl", np.concatenate(p_ddam_r)),
        ("Ridge dDAM -> lvl (clip)", np.clip(np.concatenate(p_ddam_r), 0.0, 10000.0)),
        ("JAX 2-Part daily (raw)", np.concatenate(p_2part_raw)),
        ("JAX 2-Part daily (10k-tr)", np.concatenate(p_2part_10k)),
        ("JAX 2-Part 6-sess (raw)", np.concatenate(p_sess_2part)),
        ("JAX 2-Part 6-sess (10k-tr)", np.concatenate(p_sess_2part_10k)),
        ("XGBoost level (EW365)", np.concatenate(p_xgb_lvl)),
        ("XGBoost level (clipped)", np.clip(np.concatenate(p_xgb_lvl), 0.0, 10000.0)),
    ]
    # Also blend of 6-session 2-part (10k-tr) + XGBoost clipped + Ridge dDAM
    p_s2p = np.concatenate(p_sess_2part_10k)
    p_xc = np.clip(np.concatenate(p_xgb_lvl), 0.0, 10000.0)
    p_dc = np.clip(np.concatenate(p_ddam_r), 0.0, 10000.0)
    cands.append(("Blend(6s-2Part+dDAM)", 0.5 * p_s2p + 0.5 * p_dc))
    cands.append(("Blend(6s-2Part+XGBc)", 0.5 * p_s2p + 0.5 * p_xc))

    cap_m = fcap_t > 0
    hi_m = fcap_t >= 0.15
    m26 = yrs == 2026
    print(f"\n--- 4B. LEVEL & dDAM OOS COMPARISON (cap days n={cap_m.sum()}, high-cap>=15% n={hi_m.sum()}, 2026 n={m26.sum()}) ---")
    hdr = f"  {'Model':27s} | {'MAE':>5s} {'RMSE':>5s} {'R2_lvl':>6s} | {'CapMAE':>6s} {'CapBias':>7s} | {'HiMAE':>5s} | {'dR2':>6s} {'dIC':>6s} | {'26_rR2':>6s} {'26_rIC':>6s}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for nm, yp in cands:
        mae = np.mean(np.abs(yt - yp))
        rmse = np.sqrt(np.mean((yt - yp) ** 2))
        r2l = 1.0 - np.mean((yt - yp) ** 2) / np.var(yt)
        cmae = np.mean(np.abs(yt[cap_m] - yp[cap_m]))
        cbias = np.mean(yp[cap_m] - yt[cap_m])
        hmae = np.mean(np.abs(yt[hi_m] - yp[hi_m]))
        dy = yp - dt_t
        dr2 = 1.0 - np.mean((yd - dy) ** 2) / np.var(yd)
        dic = corr_safe(yd, dy)
        r26 = dy[m26] - pcal[m26]
        rr2_26 = 1.0 - np.mean((y_res[m26] - r26) ** 2) / np.var(y_res[m26])
        ric_26 = corr_safe(y_res[m26], r26)
        print(
            f"  {nm:27s} | {mae:5.0f} {rmse:5.0f} {r2l:+6.3f} | {cmae:6.0f} {cbias:+7.0f} | {hmae:5.0f} | "
            f"{dr2:+6.3f} {dic:+6.3f} | {rr2_26:+6.3f} {ric_26:+6.3f}"
        )


def main() -> int:
    dam15 = normalize_15min(pl.read_parquet(IEX_DIR / "dam_15min.parquet"))
    rtm15 = normalize_15min(pl.read_parquet(IEX_DIR / "rtm_15min.parquet"))
    dam_d = pl.read_parquet(IEX_DIR / "dam_daily.parquet").sort("date")
    rtm_d = pl.read_parquet(IEX_DIR / "rtm_daily.parquet").sort("date")
    gdam_d = pl.read_parquet(IEX_DIR / "gdam_daily.parquet").sort("date")

    section0_audit(dam15, rtm15, dam_d, rtm_d)
    section1_duck_curve(dam15, rtm15)
    section2_cov_bias(dam15, rtm15, dam_d, rtm_d)
    df, groups, df_raw = build_subday_feature_table(dam15, rtm15, dam_d, rtm_d, gdam_d)
    section3_subday_rtm(df, groups, df_raw)
    section4_two_part_cap(df, groups, dam15)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
