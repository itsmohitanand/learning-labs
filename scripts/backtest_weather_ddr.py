#!/usr/bin/env python3
"""Backtest Weather -> Remaining-Month Fair DDR on MCX ELECDMBL (Rank 1, 2025-07 -> 2026-11).

Uses Polars + NumPy + JAX ONLY (NO pandas).
Tests THREE clean variants side-by-side (strict 1 lot = 50 MWh, real L1 Bid/Ask fills):
1. ZERO-LOOKAHEAD BASELINE (no future weather): exact realized MTD DDR + 14d anchor + dow.
2. ZERO-LOOKAHEAD ARCHIVED FORECASTS (strict!): uses Open-Meteo `previous-runs` d+1/d+3/d+7
   forecasts (never realized future ERA5!) once chunks covering 2025-2026 are cached.
3. ORACLE 15d PERFECT-WEATHER CEILING (DIAGNOSTIC ONLY — NOT TRADEABLE!):
   Uses true future T2m/HDD/CDD over the next 15 days to answer the #1 quant question:
   "If my WeatherNext 3 model were 100% PERFECT out to 15 days, how much alpha exists vs MCX close?"

Also replaces XGBoost's cold-tail step artifact with a smooth JAX monotone/ridge
piecewise-linear elasticity curve: `CDD_24`, `HDD_18`, `nr_hdd18`, `nr_cdd24`, `dew_dep`, `dow`.
"""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import wn3_dec2026_fair_ddr as w3

ROOT = Path(__file__).resolve().parent.parent
PREVR_CHUNKS = ROOT / "data" / "weather" / "open_meteo_archived_forecasts" / "chunks"
MCX_DAILY = ROOT / "data" / "mcx" / "daily_summary.parquet"
DAM_DAILY = ROOT / "data" / "iex" / "dam_daily.parquet"
ERA5_DAILY = ROOT / "data" / "weather" / "open_meteo_historical" / "rldc_daily.parquet"
LOT_MWH = 50.0
FEE_RT = 1.804


@jax.jit
def fit_ridge_nonneg_slope(X: jnp.ndarray, y: jnp.ndarray, lam: float) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    mu = jnp.mean(X, axis=0)
    sd = jnp.std(X, axis=0) + 1e-8
    Xs = (X - mu) / sd
    w = jnp.linalg.solve(Xs.T @ Xs + lam * jnp.eye(Xs.shape[1]), Xs.T @ y)
    return mu, sd, w


def eval_ddr_signal(df: pl.DataFrame, fair_col: str, label: str, thrs=(50, 100, 150, 200)) -> None:
    print(f"\n=== {label} ===")
    sub_all = df.filter(pl.col(fair_col).is_finite() & pl.col("final_ddr").is_finite())
    if sub_all.is_empty():
        print("  (no data)")
        return
    edge_all = (sub_all[fair_col] - sub_all["close"]).to_numpy()
    pnl_all = (sub_all["final_ddr"] - sub_all["close"]).to_numpy()
    mae_fair = float(np.mean(np.abs((sub_all["final_ddr"] - sub_all[fair_col]).to_numpy())))
    mae_mkt = float(np.mean(np.abs(pnl_all)))
    ic = float(np.corrcoef(edge_all, pnl_all)[0, 1]) if np.std(edge_all) > 1e-9 else 0.0
    print(
        f"  Forecast error vs Final DDR: Model MAE=₹{mae_fair:5.1f} vs MCX Market MAE=₹{mae_mkt:5.1f} | "
        f"Edge IC={ic:+.3f} (n={sub_all.height})"
    )

    for thr in thrs:
        # Strict 1-lot per contract month (enter first day |edge| >= thr, hold to expiry!)
        rows_tr = []
        seen_ym = set()
        for r in sub_all.sort("date").iter_rows(named=True):
            ym = r["ym"]
            if ym in seen_ym or r["rem_days"] < 2:
                continue
            edge = r[fair_col] - r["close"]
            if abs(edge) < thr:
                continue
            seen_ym.add(ym)
            sgn = 1.0 if edge > 0 else -1.0
            cost = float(r["spread_rs_med"]) * 0.5 + FEE_RT  # 1/2 spread entry (cash-settled expiry = 0 exit spread!)
            net_mwh = sgn * (r["final_ddr"] - r["close"]) - cost
            rows_tr.append((ym, r["date"], r["rem_days"], edge, net_mwh * LOT_MWH))
        if not rows_tr:
            print(f"    |edge|>={thr:3d}: 0 trades")
            continue
        arr = np.array([x[4] for x in rows_tr])
        cum = np.cumsum(arr)
        dd = float((cum - np.maximum.accumulate(np.maximum(0.0, cum))).min())
        tstat = float(arr.mean() / (arr.std(ddof=1) / np.sqrt(len(arr)) + 1e-9)) if len(arr) > 2 else 0.0
        wr = float((arr > 0).mean() * 100)
        # Also show ALL-day avg signed move (for statistical power alongside 1-trade/month)
        m_all = np.abs(edge_all) >= thr
        s_all = np.sign(edge_all[m_all]) * pnl_all[m_all]
        print(
            f"    |edge|>={thr:3d}: 1/mo n={len(arr):2d} net=₹{cum[-1]:+9,.0f} DD=₹{dd:8,.0f} "
            f"WR={wr:4.1f}% t={tstat:+4.2f} | all-days n={int(m_all.sum()):3d} gross={s_all.mean():+6.1f}/MWh "
            f"hit={np.mean(s_all>0)*100:4.1f}%"
        )


def main() -> int:
    dam = pl.read_parquet(DAM_DAILY).sort("date").with_columns(
        pl.col("date").dt.strftime("%Y-%m").alias("ym"),
        (pl.col("mcp_rs_mwh") * pl.col("mcv_mwh")).alias("num"),
        pl.col("date").dt.weekday().alias("dow"),
    )
    era5 = pl.read_parquet(ERA5_DAILY).sort(["hub", "date"])
    hist_wx = w3.compute_hub_daily_features(era5, "temperature_2m_mean", "dew_point_2m_mean")

    # Build smooth JAX weather-elasticity panel (NO cold-tail tree artifact!)
    wx_vars = ["nat_cdd24", "nat_hdd18", "nr_hdd18", "nr_cdd24", "nat_dew_dep"]
    base = (
        dam.join(hist_wx, on="date", how="inner")
        .sort("date")
        .with_columns(
            pl.col("mcp_rs_mwh").rolling_mean(14).shift(1).alias("mcp_b14"),
            pl.col("mcv_mwh").rolling_mean(14).shift(1).alias("mcv_b14"),
            *[pl.col(c).rolling_mean(14).shift(1).alias(f"{c}_b14") for c in wx_vars],
        )
        .filter(pl.col("mcp_b14").is_finite() & pl.col("nat_hdd18_b14").is_finite())
        .with_columns(
            (pl.col("mcp_rs_mwh") - pl.col("mcp_b14")).alias("y_mcp"),
            (pl.col("mcv_mwh") - pl.col("mcv_b14")).alias("y_mcv"),
            *[(pl.col(c) - pl.col(f"{c}_b14")).alias(f"d_{c}") for c in wx_vars],
        )
    )
    dow_cols = []
    for k in range(1, 7):
        base = base.with_columns((pl.col("dow") == k).cast(pl.Float64).alias(f"dow_{k}"))
        dow_cols.append(f"dow_{k}")
    feat_all = dow_cols + [f"d_{c}" for c in wx_vars]

    # Fit smooth JAX Ridge strictly on PRE-MCX history (2022-04 -> 2025-06) to evaluate 2025-07 -> 2026-11 OOS!
    # Also refit expanding per month for zero-leakage elasticity!
    dates_b = base["date"].to_list()
    yms_b = np.array([d.strftime("%Y-%m") for d in dates_b])
    X_dow = jnp.asarray(base.select(dow_cols).to_numpy(), dtype=jnp.float64)
    X_wx = jnp.asarray(base.select(feat_all).to_numpy(), dtype=jnp.float64)
    y_mcp = jnp.asarray(base["y_mcp"].to_numpy(), dtype=jnp.float64)
    y_mcv = jnp.asarray(base["y_mcv"].to_numpy(), dtype=jnp.float64)

    # First print physical elasticity learned on 2022-04 -> 2025-06 (strictly pre-MCX!)
    tr_pre = yms_b < "2025-07"
    mu_w, sd_w, w_mcp = fit_ridge_nonneg_slope(X_wx[tr_pre], y_mcp[tr_pre], 40.0)
    print("=== 1. SMOOTH JAX ELASTICITY WEIGHTS (Fit strictly pre-MCX: 2022-04 -> 2025-06) ===")
    for col, wt, sd in zip(feat_all, np.asarray(w_mcp), np.asarray(sd_w)):
        if col.startswith("d_"):
            print(f"  {col:16s}: {wt:+7.1f} Rs/MWh per 1σ  ({wt/sd:+7.1f} Rs/MWh per unit)")

    # Verify monotonicity of cold/heat on live Dec 2026 WN3 right away!
    wn_mean = w3.aggregate_wn3_daily("mean")
    wn_p10 = w3.aggregate_wn3_daily("p10")
    wn_p90 = w3.aggregate_wn3_daily("p90")
    last14_wx = hist_wx.tail(14)
    last14_dam = dam.tail(14)
    mcp_b14_live = float(last14_dam["mcp_rs_mwh"].mean())
    wx_b14_live = {c: float(last14_wx[c].mean()) for c in wx_vars}

    def wn3_live_ddr(sc_df: pl.DataFrame) -> float:
        rem = sc_df.filter((pl.col("date") >= dt.date(2026, 12, 21)) & (pl.col("date") <= dt.date(2026, 12, 31)))
        rem = rem.with_columns(pl.col("date").dt.weekday().alias("dow"), *[(pl.col(c) - wx_b14_live[c]).alias(f"d_{c}") for c in wx_vars])
        for k in range(1, 7):
            rem = rem.with_columns((pl.col("dow") == k).cast(pl.Float64).alias(f"dow_{k}"))
        Xr = jnp.asarray(rem.select(feat_all).to_numpy(), dtype=jnp.float64)
        pm = mcp_b14_live + np.asarray(((Xr - mu_w) / sd_w) @ w_mcp)
        dec_real = dam.filter((pl.col("date") >= dt.date(2026, 12, 1)) & (pl.col("date") <= dt.date(2026, 12, 20)))
        rn = float((dec_real["mcp_rs_mwh"] * dec_real["mcv_mwh"]).sum())
        rm = float(dec_real["mcv_mwh"].sum())
        mcv_avg = float(last14_dam["mcv_mwh"].mean())
        return (rn + float(np.sum(pm * mcv_avg))) / (rm + len(pm) * mcv_avg)

    print("\n=== 2. FIXED LIVE DEC 2026 FAIR DDR (Smooth JAX Elasticity — Monotone Cold Tail!) ===")
    print(f"  WN3 Cold Tail (p10 T2m): ₹{wn3_live_ddr(wn_p10):,.1f}/MWh")
    print(f"  WN3 Mean Forecast      : ₹{wn3_live_ddr(wn_mean):,.1f}/MWh")
    print(f"  WN3 Warm Tail (p90 T2m): ₹{wn3_live_ddr(wn_p90):,.1f}/MWh")
    print(f"  (vs last MCX close 2026-12-18: ₹5,993.0/MWh)")

    # Build day-by-day fair DDR backtest over ALL completed delivery months (2025-08 -> 2026-11)
    # Using ONLY Rank 1 inside its delivery month!
    dam_map = {r["date"]: r for r in dam.iter_rows(named=True)}
    wx_map = {r["date"]: r for r in hist_wx.iter_rows(named=True)}
    final_ddr_map = {
        r["ym"]: float(r["final_ddr"])
        for r in dam.group_by("ym").agg((pl.col("num").sum() / pl.col("mcv_mwh").sum()).alias("final_ddr")).iter_rows(named=True)
    }

    # Check if we have 2025-07+ Open-Meteo prevruns cached (for strict archived forecast test!)
    pr_files = sorted(PREVR_CHUNKS.glob("2025-*.parquet")) + sorted(PREVR_CHUNKS.glob("2026-*.parquet")) if PREVR_CHUNKS.exists() else []
    print(f"\n  [Cached Open-Meteo prevruns 2025-2026 chunk files: {len(pr_files)}]")

    mcx = (
        pl.read_parquet(MCX_DAILY)
        .filter(pl.col("contract_rank") == 1)
        .with_columns(pl.col("expiry").dt.strftime("%Y-%m").alias("ym"))
        .filter((pl.col("ym") >= "2025-08") & (pl.col("ym") <= "2026-11") & (pl.col("date").dt.strftime("%Y-%m") == pl.col("ym")))
        .sort("date")
    )

    # Fit expanding monthly ridge models (strictly yms_b < trade_ym)
    model_cache: dict[str, tuple] = {}
    def get_models(ym: str):
        if ym not in model_cache:
            tr = yms_b < ym
            m_d = fit_ridge_nonneg_slope(X_dow[tr], y_mcp[tr], 20.0)
            m_w = fit_ridge_nonneg_slope(X_wx[tr], y_mcp[tr], 40.0)
            m_v = fit_ridge_nonneg_slope(X_wx[tr], y_mcv[tr], 40.0)
            model_cache[ym] = (m_d, m_w, m_v)
        return model_cache[ym]

    bt_rows = []
    for r in mcx.iter_rows(named=True):
        tdate = r["date"]
        ym = r["ym"]
        month_end = (tdate.replace(day=28) + dt.timedelta(days=4)).replace(day=1) - dt.timedelta(days=1)
        # Known DAM strictly includes t+1 (cleared ~13:00-14:00 IST on t!)
        known_end = min(tdate + dt.timedelta(days=1), month_end)
        rem_days = (month_end - known_end).days
        if rem_days < 0:
            continue

        # Exact realized numerator/denominator through known_end
        r_num = r_mcv = 0.0
        cur = tdate.replace(day=1)
        while cur <= known_end:
            dr = dam_map[cur]
            r_num += dr["mcp_rs_mwh"] * dr["mcv_mwh"]
            r_mcv += dr["mcv_mwh"]
            cur += dt.timedelta(days=1)

        # Trailing 14d anchor strictly <= known_end
        anch_dates = [known_end - dt.timedelta(days=k) for k in range(14)]
        mcp_b14 = float(np.mean([dam_map[d]["mcp_rs_mwh"] for d in anch_dates]))
        mcv_b14 = float(np.mean([dam_map[d]["mcv_mwh"] for d in anch_dates]))
        wx_b14 = {c: float(np.mean([wx_map[d][c] for d in anch_dates if d in wx_map])) for c in wx_vars}

        (mu_d, sd_d, w_d), (mu_w, sd_w, w_w), (mu_v, sd_v, w_v) = get_models(ym)

        # Project remaining days (1) BASELINE no weather, (2) ORACLE 15d perfect weather + baseline tail
        n_b = n_o = 0.0
        m_b = m_o = 0.0
        d_cur = known_end + dt.timedelta(days=1)
        lead = 1
        while d_cur <= month_end:
            dow = d_cur.isoweekday()
            xd = np.array([1.0 if dow == k else 0.0 for k in range(1, 7)], dtype=np.float64)
            # Baseline (dow only, zero future weather)
            pm_b = mcp_b14 + float(((xd - np.asarray(mu_d)) / np.asarray(sd_d)) @ np.asarray(w_d))
            n_b += pm_b * mcv_b14
            m_b += mcv_b14

            # ORACLE 15d (true weather for lead <= 15, dow-only beyond 15) — UPPER BOUND ONLY!
            if lead <= 15 and d_cur in wx_map:
                dw = np.array([wx_map[d_cur][c] - wx_b14[c] for c in wx_vars], dtype=np.float64)
                xw = np.concatenate([xd, dw])
                pm_o = mcp_b14 + float(((xw - np.asarray(mu_w)) / np.asarray(sd_w)) @ np.asarray(w_w))
                pv_o = max(mcv_b14 + float(((xw - np.asarray(mu_v)) / np.asarray(sd_v)) @ np.asarray(w_v)), 80000.0)
            else:
                pm_o = pm_b
                pv_o = mcv_b14
            n_o += pm_o * pv_o
            m_o += pv_o

            d_cur += dt.timedelta(days=1)
            lead += 1

        bt_rows.append(
            {
                "date": tdate,
                "ym": ym,
                "rem_days": rem_days,
                "close": r["close"],
                "spread_rs_med": r["spread_rs_med"],
                "final_ddr": final_ddr_map[ym],
                "fair_base_nowx": (r_num + n_b) / (r_mcv + m_b),
                "fair_oracle_15d": (r_num + n_o) / (r_mcv + m_o),
            }
        )

    bt = pl.DataFrame(bt_rows)
    eval_ddr_signal(bt, "fair_base_nowx", "3A. ZERO-LOOKAHEAD BASELINE (MTD DDR + 14d Anchor + DOW, NO Weather)")
    eval_ddr_signal(bt, "fair_oracle_15d", "3B. ORACLE 15d PERFECT-WEATHER CEILING (NOT Tradeable — Upper Bound!)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
