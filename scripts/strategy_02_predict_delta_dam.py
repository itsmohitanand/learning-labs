#!/usr/bin/env python3
"""Strategy 2: Predict next-day ΔDAM = DAM(t+1) - DAM(t) BEFORE 12:00 IST on day t.

Strictly causal, zero look-ahead, Polars + NumPy + JAX only (no pandas).
Evaluates:
1. Stationarity & predictability ablation in JAX (walk-forward expanding Ridge regression).
2. OOS accuracy (R², MAE, RMSE, IC, directional accuracy) vs naive baselines:
   - Zero change baseline: ŷ = 0
   - Weekly lag baseline: ŷ = DAM(t-6) - DAM(t-7)
3. Real L1 Bid/Ask backtest on MCX ELECDMBL Rank 1 (1 lot = 50 MWh, non-overlapping):
   Enter BEFORE 12:00 IST on day t -> Exit at 14:00(t), Close(t), and Close(t+1).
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

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parent.parent
IEX_DIR = ROOT / "data" / "iex"
TICK_DIR = ROOT / "TickData"
LOT_MWH = 50.0
FEE_RT = 1.804

MONTH_MAP = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}


def build_feature_table() -> tuple[pl.DataFrame, dict[str, list[str]]]:
    dam_d = pl.read_parquet(IEX_DIR / "dam_daily.parquet").sort("date")
    rtm_d = pl.read_parquet(IEX_DIR / "rtm_daily.parquet").sort("date")
    gdam_d = pl.read_parquet(IEX_DIR / "gdam_daily.parquet").sort("date")
    dam_15 = pl.read_parquet(IEX_DIR / "dam_15min.parquet").sort(["date", "time_block"])
    rtm_15 = pl.read_parquet(IEX_DIR / "rtm_15min.parquet").sort(["date", "time_block"])

    # Aggregate 15-min intraday shape features per delivery day
    def agg_shape(df: pl.DataFrame, prefix: str) -> pl.DataFrame:
        return (
            df.with_columns(
                pl.col("time_block").str.slice(0, 2).cast(pl.Int8).alias("hr")
            )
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

    d15 = agg_shape(dam_15, "d15")
    r15 = agg_shape(rtm_15, "r15")

    # Join daily tables on delivery date t (ALL known by 12:00 IST on day t EXCEPT RTM(t) which we shift by 1!)
    df = (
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
            # RTM(t-1) is completed by 24:00 IST on t-1 -> strictly known before 12:00 IST on t!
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
        .sort("date")
    )

    # Construct strictly causal features + stationary target y = DAM(t+1) - DAM(t)
    df = df.with_columns(
        pl.col("mcp_rs_mwh").shift(-1).alias("dam_next"),
        (pl.col("mcp_rs_mwh").shift(-1) - pl.col("mcp_rs_mwh")).alias("target_delta_dam"),
        # Target date t+1 calendar (100% known ahead)
        (pl.col("date") + pl.duration(days=1)).dt.weekday().alias("dow_next"),
        pl.col("date").dt.weekday().alias("dow_t"),
        (pl.col("date") + pl.duration(days=1)).dt.ordinal_day().alias("doy_next"),
        # Lagged DAM dynamics
        (pl.col("mcp_rs_mwh") - pl.col("mcp_rs_mwh").shift(1)).alias("dam_chg_1d"),
        (pl.col("mcp_rs_mwh") - pl.col("mcp_rs_mwh").shift(2)).alias("dam_chg_2d"),
        (pl.col("mcp_rs_mwh") - pl.col("mcp_rs_mwh").shift(7)).alias("dam_chg_7d"),
        (pl.col("mcp_rs_mwh").shift(-6) * 0).alias("_dummy"),  # placeholder removed below
        (pl.col("mcp_rs_mwh").shift(6) - pl.col("mcp_rs_mwh").shift(7)).alias("dam_wk_lag_diff"),
        (pl.col("mcp_rs_mwh") - pl.col("mcp_rs_mwh").rolling_mean(7)).alias("dam_vs_ma7"),
        (pl.col("mcp_rs_mwh") - pl.col("mcp_rs_mwh").rolling_mean(14)).alias("dam_vs_ma14"),
        (pl.col("mcp_rs_mwh") - pl.col("weighted_mcp_rs_mwh")).alias("duck_gap"),
        (pl.col("mcv_mwh") / (pl.col("purchase_bid_mwh") + 1.0)).alias("clear_ratio"),
        ((pl.col("purchase_bid_mwh") - pl.col("sell_bid_mwh")) / (pl.col("purchase_bid_mwh") + pl.col("sell_bid_mwh") + 1.0)).alias("bid_imbalance"),
        (pl.col("mcv_mwh") / (pl.col("mcv_mwh").rolling_mean(7) + 1.0) - 1.0).alias("mcv_vs_ma7"),
        # RTM(t-1) - DAM(t-1) tightness surprise!
        (pl.col("rtm_mcp_prev") - pl.col("mcp_rs_mwh").shift(1)).alias("rtm_dam_spread_prev"),
        (pl.col("rtm_mcv_prev") / (pl.col("mcv_mwh").shift(1) + 1.0)).alias("rtm_dam_vol_ratio_prev"),
        # GDAM(t) - DAM(t) green premium & RE supply
        (pl.col("gdam_mcp") - pl.col("mcp_rs_mwh")).alias("gdam_dam_spread"),
        (pl.col("gdam_wind_mcv") / (pl.col("mcv_mwh") + 1.0)).alias("gdam_wind_share"),
        (pl.col("gdam_re_mcv") / (pl.col("mcv_mwh") + 1.0)).alias("gdam_re_share"),
        (pl.col("gdam_hydro_mcv") / (pl.col("mcv_mwh") + 1.0)).alias("gdam_hydro_share"),
        # Weekly seasonal difference of 15-min cap frac (prev wk same transition)
        (pl.col("d15_cap_frac").shift(6) - pl.col("d15_cap_frac").shift(7)).alias("wk_lag_cap_diff"),
        # Weekend transition flags (Mon jump & Sat drop are huge!)
        ((pl.col("date") + pl.duration(days=1)).dt.weekday() == 6).cast(pl.Float64).alias("next_is_sat"),
        ((pl.col("date") + pl.duration(days=1)).dt.weekday() == 7).cast(pl.Float64).alias("next_is_sun"),
        (pl.col("date").dt.weekday() == 6).cast(pl.Float64).alias("t_is_sat"),
        (pl.col("date").dt.weekday() == 7).cast(pl.Float64).alias("t_is_sun"),
    ).drop("_dummy")

    # Wait! CRITICAL BUG CHECK: dam_wk_lag_diff = DAM(t-6) - DAM(t-7)!
    # Both t-6 and t-7 are strictly <= t (6 and 7 days ago!). That IS the exact same weekday transition
    # (e.g. Fri->Sat last week predicting Fri->Sat this week)! Zero look-ahead!

    # One-hot weekday of target day t+1 (1=Mon..7=Sun) + annual harmonics
    dow_cols = []
    for w in range(1, 7):  # drop Sun=7 as reference
        col = f"dow_next_{w}"
        df = df.with_columns((pl.col("dow_next") == w).cast(pl.Float64).alias(col))
        dow_cols.append(col)
    df = df.with_columns(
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

    # Clean nulls/infs on all feature cols + target
    keep = df.filter(pl.col("target_delta_dam").is_finite() & pl.col("dam_vs_ma14").is_finite())
    # Fill any tiny rare null (e.g. missing GDAM) with 0 after filtering core lags
    for c in f3:
        keep = keep.with_columns(pl.col(c).fill_null(0.0).fill_nan(0.0))

    groups = {"F0_calendar": f0, "F1_dam_ar": f1, "F2_15min": f2, "F3_rtm_gdam": f3}
    return keep, groups


@jax.jit
def ridge_fit_predict_jax(X_tr: jnp.ndarray, y_tr: jnp.ndarray, X_te: jnp.ndarray, lam: float) -> jnp.ndarray:
    mu = jnp.mean(X_tr, axis=0)
    sd = jnp.std(X_tr, axis=0) + 1e-8
    Xtr = (X_tr - mu) / sd
    Xte = (X_te - mu) / sd
    ym = jnp.mean(y_tr)
    ytr = y_tr - ym
    d = Xtr.shape[1]
    w = jnp.linalg.solve(Xtr.T @ Xtr + lam * jnp.eye(d), Xtr.T @ ytr)
    return Xte @ w + ym


def eval_walk_forward(df: pl.DataFrame, cols: list[str], lam: float = 30.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Monthly expanding walk-forward OOS over 2024-01 -> 2026-12 (zero look-ahead!)."""
    X_all = jnp.asarray(df.select(cols).to_numpy(), dtype=jnp.float64)
    y_all = jnp.asarray(df["target_delta_dam"].to_numpy(), dtype=jnp.float64)
    dates = df["date"].to_list()
    yms = np.array([d.strftime("%Y-%m") for d in dates])
    test_months = sorted(set(ym for ym in yms if ym >= "2024-01"))

    preds, trues, idxs = [], [], []
    for ym in test_months:
        tr_mask = yms < ym
        te_mask = yms == ym
        if tr_mask.sum() < 200 or te_mask.sum() == 0:
            continue
        p = np.asarray(ridge_fit_predict_jax(X_all[tr_mask], y_all[tr_mask], X_all[te_mask], lam))
        preds.append(p)
        trues.append(np.asarray(y_all[te_mask]))
        idxs.append(np.nonzero(te_mask)[0])
    return np.concatenate(idxs), np.concatenate(trues), np.concatenate(preds)


def report_metrics(name: str, y: np.ndarray, yhat: np.ndarray, yrs: np.ndarray) -> None:
    def block(yt: np.ndarray, yp: np.ndarray) -> str:
        mse = np.mean((yt - yp) ** 2)
        mae = np.mean(np.abs(yt - yp))
        r2 = 1.0 - mse / (np.var(yt) + 1e-12)
        ic = np.corrcoef(yt, yp)[0, 1] if np.std(yp) > 1e-9 else 0.0
        acc = np.mean(np.sign(yt) == np.sign(yp)) * 100.0
        return f"R2={r2:+.3f} | IC={ic:+.3f} | dir={acc:5.1f}% | MAE={mae:5.0f}"

    print(f"  {name:18s} | ALL: {block(y, yhat)} | 2025: {block(y[yrs==2025], yhat[yrs==2025])} | 2026: {block(y[yrs==2026], yhat[yrs==2026])}")


def backtest_mcx_pre12(df_pred: pl.DataFrame) -> None:
    """Backtest trading MCX ELECDMBL Rank 1 BEFORE 12:00 IST on day t using OOS predicted ΔDAM."""
    rows: list[dict] = []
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
            tdate = dt.date(int(yyyy), int(mm), int(dd))

            def snap(t0: int, t1: int, first: bool) -> tuple[float, float]:
                sub = d.filter((pl.col("sec") >= t0) & (pl.col("sec") <= t1))
                if sub.is_empty():
                    return (float("nan"), float("nan"))
                i = 0 if first else -1
                return (float(sub["BuyPrice"][i]), float(sub["SellPrice"][i]))

            b1130, a1130 = snap(11 * 3600, 12 * 3600, False)   # STRICTLY BEFORE 12:00 IST!
            b14, a14 = snap(13 * 3600 + 3600, 14 * 3600 + 1800, True)
            cb, ca = snap(21 * 3600, 23 * 3600 + 3600, False)
            rows.append(
                {
                    "date": tdate,
                    "ticker": tkr,
                    "in_deliv": (tdate.year, tdate.month) == (exp.year, exp.month),
                    "b1130": b1130, "a1130": a1130,
                    "b14": b14, "a14": a14,
                    "close_b": cb, "close_a": ca,
                }
            )

    mcx = pl.DataFrame(rows).sort("date").with_columns(
        pl.col("close_b").shift(-1).alias("nxt_close_b"),
        pl.col("close_a").shift(-1).alias("nxt_close_a"),
    )
    j = mcx.join(df_pred, on="date", how="inner").filter(pl.col("in_deliv"))

    print("\n=== 4. STRATEGY 2 BACKTEST: ENTER 11:30-12:00 IST (BEFORE IEX DAM CLEAR!) ===")
    for exit_lbl, xb_c, xa_c in [
        ("11:45 -> 14:00(t) [pure pre-clear]", "b14", "a14"),
        ("11:45 -> Close(t)", "close_b", "close_a"),
        ("11:45 -> Close(t+1)", "nxt_close_b", "nxt_close_a"),
    ]:
        print(f"\n  Exit: {exit_lbl}")
        for thr in [0, 200, 350, 500]:
            s = j.filter(
                pl.col("yhat").abs().ge(thr)
                & pl.col("b1130").is_finite() & pl.col("a1130").is_finite()
                & pl.col(xb_c).is_finite() & pl.col(xa_c).is_finite()
            )
            if s.height < 8:
                continue
            sgn = np.sign(s["yhat"].to_numpy())
            eb, ea = s["b1130"].to_numpy(), s["a1130"].to_numpy()
            xb, xa = s[xb_c].to_numpy(), s[xa_c].to_numpy()
            gm = sgn * (0.5 * (xb + xa) - 0.5 * (eb + ea))
            tk = np.where(sgn > 0, xb - ea, eb - xa) - FEE_RT
            mk = gm - FEE_RT
            t_tk = tk.mean() / (tk.std() / np.sqrt(len(tk)) + 1e-9)
            t_mk = mk.mean() / (mk.std() / np.sqrt(len(mk)) + 1e-9)
            print(
                f"    |ŷ|>={thr:3d}: n={s.height:3d} | mid={gm.mean():+6.2f} (hit {np.mean(gm>0)*100:4.1f}%) | "
                f"mk_net={mk.mean():+6.2f} (t={t_mk:+4.2f}) | tk_net={tk.mean():+6.2f} (t={t_tk:+4.2f})"
            )


def main() -> int:
    df, groups = build_feature_table()
    print(f"=== 1. DATASET: {df.height} days ({df['date'].min()} -> {df['date'].max()}) ===")
    y_all = df["target_delta_dam"].to_numpy()
    print(f"Target ΔDAM = DAM(t+1) - DAM(t): mean={y_all.mean():+.2f}, std={y_all.std():.1f}, MAE vs 0={np.abs(y_all).mean():.1f} Rs/MWh")

    print("\n=== 2. WALK-FORWARD OOS ABLATION (JAX Ridge, expanding train -> monthly OOS 2024-2026) ===")
    # Naive baselines over identical 2024-2026 OOS window
    idx0, y0, _ = eval_walk_forward(df, groups["F0_calendar"], lam=30.0)
    yrs0 = np.array([df["date"][int(i)].year for i in idx0])
    report_metrics("Baseline_zero", y0, np.zeros_like(y0), yrs0)
    wk_base = df["dam_wk_lag_diff"].to_numpy()[idx0]
    report_metrics("Baseline_wk_lag", y0, wk_base, yrs0)

    best_idx, best_y, best_yhat = idx0, y0, np.zeros_like(y0)
    best_name = ""
    best_r2 = -1e9
    for gname, cols in groups.items():
        idx, y, yhat = eval_walk_forward(df, cols, lam=30.0)
        yrs = np.array([df["date"][int(i)].year for i in idx])
        report_metrics(gname, y, yhat, yrs)
        r2 = 1.0 - np.mean((y - yhat) ** 2) / np.var(y)
        if r2 > best_r2:
            best_r2 = r2
            best_name = gname
            best_idx, best_y, best_yhat = idx, y, yhat

    print(f"\n=== 3. TOP FEATURE WEIGHTS ({best_name}, fit on full 2022-2026 standardized) ===")
    cols = groups[best_name]
    X = jnp.asarray(df.select(cols).to_numpy(), dtype=jnp.float64)
    y = jnp.asarray(df["target_delta_dam"].to_numpy(), dtype=jnp.float64)
    mu, sd = jnp.mean(X, axis=0), jnp.std(X, axis=0) + 1e-8
    Xs = (X - mu) / sd
    w = np.asarray(jnp.linalg.solve(Xs.T @ Xs + 30.0 * jnp.eye(Xs.shape[1]), Xs.T @ (y - jnp.mean(y))))
    top = sorted(zip(cols, w), key=lambda kv: abs(kv[1]), reverse=True)[:12]
    for col, coef in top:
        print(f"  {col:24s}: {coef:+7.1f} Rs/MWh per 1σ")

    df_pred = pl.DataFrame(
        {
            "date": [df["date"][int(i)] for i in best_idx],
            "target_delta_dam": best_y,
            "yhat": best_yhat,
        }
    )
    out_pq = ROOT / "data" / "iex" / "strategy2_delta_dam_oos.parquet"
    df_pred.write_parquet(out_pq)
    print(f"\nSaved OOS predictions -> {out_pq} ({df_pred.height} rows)")

    backtest_mcx_pre12(df_pred)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
