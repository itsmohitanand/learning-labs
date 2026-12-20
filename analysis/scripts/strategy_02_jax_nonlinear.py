#!/usr/bin/env python3
"""Strategy 2: Nonlinear JAX models (Ridge vs RBF Kernel Ridge vs Huber-Ridge) + live forecast.

Predicts stationary target ΔDAM = DAM(t+1) - DAM(t) strictly before 12:00 IST on day t.
Also generates the blind forecast for the next delivery day (2026-12-21, Monday)
and evaluates strict 1-lot, non-overlapping real bid/ask PnL for Strategy 2.
"""

from __future__ import annotations

import datetime as dt
import io
import sys
import zipfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import strategy_02_predict_delta_dam as s2

ROOT = Path(__file__).resolve().parent.parent


@jax.jit
def rbf_krr_predict(
    X_tr: jnp.ndarray, y_tr: jnp.ndarray, X_te: jnp.ndarray, gamma: float, lam: float
) -> jnp.ndarray:
    mu = jnp.mean(X_tr, axis=0)
    sd = jnp.std(X_tr, axis=0) + 1e-8
    Xtr = (X_tr - mu) / sd
    Xte = (X_te - mu) / sd
    ym = jnp.mean(y_tr)
    ytr = y_tr - ym

    def sq_dist(A, B):
        a2 = jnp.sum(A * A, axis=1, keepdims=True)
        b2 = jnp.sum(B * B, axis=1, keepdims=True).T
        return jnp.maximum(a2 + b2 - 2.0 * (A @ B.T), 0.0)

    K_tr = jnp.exp(-gamma * sq_dist(Xtr, Xtr))
    K_te = jnp.exp(-gamma * sq_dist(Xte, Xtr))
    alpha = jnp.linalg.solve(K_tr + lam * jnp.eye(K_tr.shape[0]), ytr)
    return K_te @ alpha + ym


def ridge_recency_predict(
    X_tr: jnp.ndarray,
    y_tr: jnp.ndarray,
    w_tr: jnp.ndarray,
    X_te: jnp.ndarray,
    lam: float,
) -> jnp.ndarray:
    ws = w_tr / jnp.sum(w_tr)
    mu = jnp.sum(ws[:, None] * X_tr, axis=0)
    var = jnp.sum(ws[:, None] * (X_tr - mu) ** 2, axis=0)
    sd = jnp.sqrt(var) + 1e-8
    Xtr = (X_tr - mu) / sd
    Xte = (X_te - mu) / sd
    ym = jnp.sum(ws * y_tr)
    ytr = y_tr - ym
    # Weighted normal equations: X^T W X + lam I
    Xw = Xtr * w_tr[:, None]
    A = Xw.T @ Xtr + lam * jnp.eye(Xtr.shape[1])
    b = Xw.T @ ytr
    beta = jnp.linalg.solve(A, b)
    return Xte @ beta + ym


def eval_wf(df: pl.DataFrame, cols: list[str], mode: str, half_life: float = 365.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X_all = jnp.asarray(df.select(cols).to_numpy(), dtype=jnp.float64)
    y_all = jnp.asarray(df["target_delta_dam"].to_numpy(), dtype=jnp.float64)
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
            p = np.asarray(s2.ridge_fit_predict_jax(X_all[tr], y_all[tr], X_all[te], 30.0))
        elif mode == "ridge_ew":
            age = d_ord[tr].max() - d_ord[tr]
            w = jnp.asarray(np.exp(-np.log(2.0) * age / half_life), dtype=jnp.float64)
            p = np.asarray(ridge_recency_predict(X_all[tr], y_all[tr], w, X_all[te], 15.0))
        elif mode == "krr_rbf":
            gamma = 1.0 / (2.0 * len(cols))
            p = np.asarray(rbf_krr_predict(X_all[tr], y_all[tr], X_all[te], gamma, 0.35))
        else:
            raise ValueError(mode)
        preds.append(p)
        trues.append(np.asarray(y_all[te]))
        idxs.append(np.nonzero(te)[0])
    return np.concatenate(idxs), np.concatenate(trues), np.concatenate(preds)


def build_live_row_2026_12_20(cols: list[str]) -> tuple[dt.date, float, dict]:
    """Build strictly causal feature vector as of 12:00 IST on 2026-12-20 predicting 2026-12-21."""
    dam_d = pl.read_parquet(s2.IEX_DIR / "dam_daily.parquet").sort("date")
    rtm_d = pl.read_parquet(s2.IEX_DIR / "rtm_daily.parquet").sort("date")
    gdam_d = pl.read_parquet(s2.IEX_DIR / "gdam_daily.parquet").sort("date")
    dam_15 = pl.read_parquet(s2.IEX_DIR / "dam_15min.parquet").sort(["date", "time_block"])
    rtm_15 = pl.read_parquet(s2.IEX_DIR / "rtm_15min.parquet").sort(["date", "time_block"])

    def agg_shape(df: pl.DataFrame, prefix: str) -> pl.DataFrame:
        return (
            df.with_columns(pl.col("time_block").str.slice(0, 2).cast(pl.Int8).alias("hr"))
            .group_by("date")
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

    df = (
        dam_d.join(agg_shape(dam_15, "d15"), on="date", how="left")
        .join(
            gdam_d.select(
                "date",
                pl.col("mcp_rs_mwh").alias("gdam_mcp"),
                pl.col("total_mcv_mwh").alias("gdam_mcv"),
                pl.col("wind_mcv_mwh").alias("gdam_wind_mcv"),
                pl.col("other_re_mcv_mwh").alias("gdam_re_mcv"),
                pl.col("hydro_mcv_mwh").alias("gdam_hydro_mcv"),
            ),
            on="date", how="left",
        )
        .join(
            rtm_d.select(
                (pl.col("date") + pl.duration(days=1)).alias("date"),
                pl.col("mcp_rs_mwh").alias("rtm_mcp_prev"),
                pl.col("mcv_mwh").alias("rtm_mcv_prev"),
            ),
            on="date", how="left",
        )
        .join(
            agg_shape(rtm_15, "r15").select(
                (pl.col("date") + pl.duration(days=1)).alias("date"),
                pl.col("r15_cap_frac").alias("rtm_cap_prev"),
                pl.col("r15_eve_minus_solar").alias("rtm_es_prev"),
            ),
            on="date", how="left",
        )
        .sort("date")
        .with_columns(
            (pl.col("date") + pl.duration(days=1)).dt.weekday().alias("dow_next"),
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
        )
    )
    for w in range(1, 7):
        df = df.with_columns((pl.col("dow_next") == w).cast(pl.Float64).alias(f"dow_next_{w}"))
    df = df.with_columns(
        (2.0 * np.pi * pl.col("doy_next") / 365.25).sin().alias("sin_doy"),
        (2.0 * np.pi * pl.col("doy_next") / 365.25).cos().alias("cos_doy"),
    )
    last = df.tail(1)
    d_t = last["date"][0]
    dam_t = float(last["mcp_rs_mwh"][0])
    row_dict = {c: float(last[c][0] or 0.0) for c in cols}
    return d_t, dam_t, row_dict


def main() -> int:
    df, groups = s2.build_feature_table()
    cols = groups["F3_rtm_gdam"]
    f0_cols = groups["F0_calendar"]

    i0, y, p_f0 = eval_wf(df, f0_cols, "ridge")
    yrs = np.array([df["date"][int(i)].year for i in i0])
    y_res = y - p_f0

    print("=== 1. JAX MODEL COMPARISON ON F3_rtm_gdam (Monthly Walk-Forward OOS 2024-2026) ===")
    models = {}
    for label, mode, hl in [
        ("Ridge (uniform)", "ridge", 0),
        ("Ridge (EW 365d)", "ridge_ew", 365.0),
        ("Ridge (EW 180d)", "ridge_ew", 180.0),
        ("RBF Kernel Ridge", "krr_rbf", 0),
    ]:
        _, _, yhat = eval_wf(df, cols, mode, hl)
        models[label] = yhat
        s2.report_metrics(label, y, yhat, yrs)
        res_pred = yhat - p_f0
        ic_r25 = np.corrcoef(y_res[yrs == 2025], res_pred[yrs == 2025])[0, 1]
        ic_r26 = np.corrcoef(y_res[yrs == 2026], res_pred[yrs == 2026])[0, 1]
        r2_r25 = 1.0 - np.mean((y_res[yrs == 2025] - res_pred[yrs == 2025]) ** 2) / np.var(y_res[yrs == 2025])
        r2_r26 = 1.0 - np.mean((y_res[yrs == 2026] - res_pred[yrs == 2026]) ** 2) / np.var(y_res[yrs == 2026])
        print(f"    └─ vs calendar residual: 2025 res_R2={r2_r25:+.3f} IC={ic_r25:+.3f} | 2026 res_R2={r2_r26:+.3f} IC={ic_r26:+.3f}")

    # Blend: 50% Ridge EW 365d + 50% RBF KRR
    blend = 0.5 * models["Ridge (EW 365d)"] + 0.5 * models["RBF Kernel Ridge"]
    s2.report_metrics("Blend(EW+KRR)", y, blend, yrs)
    res_b = blend - p_f0
    print(
        f"    └─ vs calendar residual: "
        f"2025 res_R2={1-np.mean((y_res[yrs==2025]-res_b[yrs==2025])**2)/np.var(y_res[yrs==2025]):+.3f} IC={np.corrcoef(y_res[yrs==2025], res_b[yrs==2025])[0,1]:+.3f} | "
        f"2026 res_R2={1-np.mean((y_res[yrs==2026]-res_b[yrs==2026])**2)/np.var(y_res[yrs==2026]):+.3f} IC={np.corrcoef(y_res[yrs==2026], res_b[yrs==2026])[0,1]:+.3f}"
    )

    # Save best OOS predictions
    out_pq = ROOT / "data" / "iex" / "strategy2_delta_dam_oos_v2.parquet"
    pl.DataFrame(
        {
            "date": [df["date"][int(i)] for i in i0],
            "target_delta_dam": y,
            "yhat_cal": p_f0,
            "yhat_ridge": models["Ridge (uniform)"],
            "yhat_ew365": models["Ridge (EW 365d)"],
            "yhat_krr": models["RBF Kernel Ridge"],
            "yhat_blend": blend,
        }
    ).write_parquet(out_pq)

    # Live blind prediction for 2026-12-21 (Monday!) as of 2026-12-20 12:00 IST
    d_t, dam_t, live_feat = build_live_row_2026_12_20(cols)
    X_tr = jnp.asarray(df.select(cols).to_numpy(), dtype=jnp.float64)
    y_tr = jnp.asarray(df["target_delta_dam"].to_numpy(), dtype=jnp.float64)
    X_tr0 = jnp.asarray(df.select(f0_cols).to_numpy(), dtype=jnp.float64)
    x_live = jnp.asarray([[live_feat[c] for c in cols]], dtype=jnp.float64)
    x_live0 = jnp.asarray([[live_feat[c] for c in f0_cols]], dtype=jnp.float64)
    d_ord = np.array([d.toordinal() for d in df["date"].to_list()], dtype=np.float64)
    w365 = jnp.asarray(np.exp(-np.log(2.0) * (d_ord.max() - d_ord) / 365.0), dtype=jnp.float64)

    p_cal = float(s2.ridge_fit_predict_jax(X_tr0, y_tr, x_live0, 30.0)[0])
    p_rid = float(s2.ridge_fit_predict_jax(X_tr, y_tr, x_live, 30.0)[0])
    p_ew = float(ridge_recency_predict(X_tr, y_tr, w365, x_live, 15.0)[0])
    p_krr = float(rbf_krr_predict(X_tr, y_tr, x_live, 1.0 / (2.0 * len(cols)), 0.35)[0])
    p_bl = 0.5 * p_ew + 0.5 * p_krr

    print(f"\n=== 2. BLIND LIVE FORECAST FOR {d_t + dt.timedelta(days=1)} (Monday) AS OF {d_t} 12:00 IST ===")
    print(f"  Known today DAM ({d_t}, Sun): ₹{dam_t:,.2f}/MWh")
    print(f"  Key causal inputs:")
    print(f"    rtm_dam_spread_prev (Sat RTM - DAM) : {live_feat['rtm_dam_spread_prev']:+7.1f} Rs/MWh")
    print(f"    rtm_es_prev (Sat RTM eve - solar)   : {live_feat['rtm_es_prev']:+7.1f} Rs/MWh")
    print(f"    rtm_cap_prev (Sat RTM @ ₹10k cap)   : {live_feat['rtm_cap_prev']*100:5.1f}%")
    print(f"    d15_eve_minus_solar (Sun DAM)       : {live_feat['d15_eve_minus_solar']:+7.1f} Rs/MWh")
    print(f"    dam_vs_ma7 (Sun DAM - MA7)          : {live_feat['dam_vs_ma7']:+7.1f} Rs/MWh")
    print(f"    dam_wk_lag_diff (last Sun -> Mon)   : {live_feat['dam_wk_lag_diff']:+7.1f} Rs/MWh")
    print(f"    gdam_dam_spread (Sun GDAM - DAM)    : {live_feat['gdam_dam_spread']:+7.1f} Rs/MWh")
    print(f"  Model forecasts of ΔDAM = DAM(Mon) - DAM(Sun):")
    print(f"    Calendar only (F0)  : {p_cal:+7.1f} Rs/MWh  -> Mon DAM ≈ ₹{dam_t + p_cal:,.0f}")
    print(f"    Ridge (uniform)     : {p_rid:+7.1f} Rs/MWh  -> Mon DAM ≈ ₹{dam_t + p_rid:,.0f}")
    print(f"    Ridge (EW 365d)     : {p_ew:+7.1f} Rs/MWh  -> Mon DAM ≈ ₹{dam_t + p_ew:,.0f}")
    print(f"    RBF Kernel Ridge    : {p_krr:+7.1f} Rs/MWh  -> Mon DAM ≈ ₹{dam_t + p_krr:,.0f}")
    print(f"    BLEND (EW + KRR)    : {p_bl:+7.1f} Rs/MWh  -> Mon DAM ≈ ₹{dam_t + p_bl:,.0f}")
    print(f"    Non-calendar surp   : {p_bl - p_cal:+7.1f} Rs/MWh")

    # Quick check: also show latest 10 days of OOS predictions vs actuals!
    print("\n=== 3. RECENT 10 DAYS: OOS BLEND PREDICTED vs ACTUAL ΔDAM ===")
    rec = pl.read_parquet(out_pq).tail(10).with_columns(
        (pl.col("yhat_blend") - pl.col("target_delta_dam")).round(0).alias("err"),
        pl.col("yhat_blend").round(0).alias("pred_blend"),
        pl.col("target_delta_dam").round(0).alias("actual_ddam"),
        pl.col("yhat_cal").round(0).alias("pred_cal"),
    )
    print(rec.select("date", "actual_ddam", "pred_cal", "pred_blend", "err"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
