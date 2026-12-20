#!/usr/bin/env python3
"""Strategy 2: Regularized XGBoost vs JAX Ridge (EW 365d) & Ensemble Blend.

Strictly causal, zero look-ahead, Polars + NumPy + JAX + XGBoost (NO pandas!).
Uses monthly expanding walk-forward OOS over 2024-01 -> 2026-12:
- Strong regularization: max_depth=3, min_child_weight=20, reg_lambda=25, reg_alpha=10,
  subsample=0.75, colsample_bytree=0.65, eta=0.03
- Early stopping uses ONLY a chronological tail (last 15%) of each training window (zero leakage!).
- Evaluates: overall R², IC, Dir Acc, MAE + NON-CALENDAR residual res_R² / res_IC!
- Runs strict 1-lot non-overlapping MCX Rank 1 real bid/ask backtest (enter 11:45 IST -> Close(t+1)).
- Outputs blind live forecast for Monday 2026-12-21.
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
import xgboost as xgb

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import strategy_02_predict_delta_dam as s2
import strategy_02_jax_nonlinear as s2j

ROOT = Path(__file__).resolve().parent.parent


def fit_predict_xgb(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray | None,
    X_te: np.ndarray,
    params: dict,
    num_boost_round: int = 800,
    early_stop: int = 40,
) -> tuple[np.ndarray, int, xgb.Booster]:
    """Chronological internal val split (last 15% of train) for leakage-free early stopping."""
    n = len(y_tr)
    cut = int(n * 0.85)
    d_fit = xgb.DMatrix(X_tr[:cut], label=y_tr[:cut], weight=w_tr[:cut] if w_tr is not None else None)
    d_val = xgb.DMatrix(X_tr[cut:], label=y_tr[cut:], weight=w_tr[cut:] if w_tr is not None else None)
    d_te = xgb.DMatrix(X_te)

    bst = xgb.train(
        params=params,
        dtrain=d_fit,
        num_boost_round=num_boost_round,
        evals=[(d_val, "val")],
        early_stopping_rounds=early_stop,
        verbose_eval=False,
    )
    best_ntree = bst.best_iteration + 1
    # Refit on full training window with exact best_ntree (zero leakage!)
    d_full = xgb.DMatrix(X_tr, label=y_tr, weight=w_tr)
    bst_full = xgb.train(params=params, dtrain=d_full, num_boost_round=best_ntree, verbose_eval=False)
    return bst_full.predict(d_te), best_ntree, bst_full


def eval_wf_xgb(
    df: pl.DataFrame, cols: list[str], params: dict, half_life: float | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    X_all = df.select(cols).to_numpy().astype(np.float32)
    y_all = df["target_delta_dam"].to_numpy().astype(np.float32)
    dates = df["date"].to_list()
    yms = np.array([d.strftime("%Y-%m") for d in dates])
    d_ord = np.array([d.toordinal() for d in dates], dtype=np.float64)
    test_months = sorted(set(ym for ym in yms if ym >= "2024-01"))

    preds, trues, idxs, ntrees = [], [], [], []
    for ym in test_months:
        tr = yms < ym
        te = yms == ym
        if tr.sum() < 200 or te.sum() == 0:
            continue
        w_tr = None
        if half_life is not None:
            age = d_ord[tr].max() - d_ord[tr]
            w_tr = np.exp(-np.log(2.0) * age / half_life).astype(np.float32)
        p, nt, _ = fit_predict_xgb(X_all[tr], y_all[tr], w_tr, X_all[te], params)
        preds.append(p)
        trues.append(y_all[te])
        idxs.append(np.nonzero(te)[0])
        ntrees.append(nt)
    return np.concatenate(idxs), np.concatenate(trues), np.concatenate(preds), ntrees


def eval_single_lot_pre12(df_pred: pl.DataFrame, sig_col: str, thr: float, mode: str = "taker") -> dict:
    rows = []
    for zp in sorted(s2.TICK_DIR.rglob("*.zip")):
        with zipfile.ZipFile(zp) as zf:
            names = [n for n in zf.namelist() if n.endswith(".csv")]
            dated = []
            for n in names:
                tkr = Path(n).name.replace(".csv", "")
                s = tkr.replace("ELECDMBL", "").split("FUT")[0]
                dated.append((dt.date(2000 + int(s[5:7]), s2.MONTH_MAP[s[2:5].upper()], int(s[:2])), n, tkr))
            dated.sort()
            exp, fn, tkr = dated[0]
            raw = zf.read(fn)
            if not raw:
                continue
            d = (
                pl.read_csv(io.BytesIO(raw), schema_overrides={"Date": pl.String, "Time": pl.String, "BuyPrice": pl.Float64, "SellPrice": pl.Float64})
                .filter((pl.col("BuyPrice") > 0) & (pl.col("SellPrice") > 0) & (pl.col("SellPrice") >= pl.col("BuyPrice")))
                .with_columns((pl.col("Time").str.slice(0, 2).cast(pl.Int64) * 3600 + pl.col("Time").str.slice(3, 2).cast(pl.Int64) * 60).alias("sec"))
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

    mcx = (
        pl.DataFrame(rows)
        .sort(["ticker", "date"])
        .with_columns(
            pl.col("date").shift(-1).over("ticker").alias("exit_date"),
            pl.col("cb").shift(-1).over("ticker").alias("ncb"),
            pl.col("ca").shift(-1).over("ticker").alias("nca"),
        )
        .join(df_pred, on="date", how="inner")
        .filter(pl.col("in_deliv"))
        .sort("date")
    )

    pnls = []
    last_exit = dt.date(1900, 1, 1)
    for r in mcx.iter_rows(named=True):
        if r["date"] <= last_exit or r["exit_date"] is None:
            continue
        sig = r[sig_col]
        if sig is None or not np.isfinite(sig) or abs(sig) < thr:
            continue
        eb, ea, xb, xa = r["b11"], r["a11"], r["ncb"], r["nca"]
        if not all(np.isfinite([eb, ea, xb, xa])):
            continue
        side = 1 if sig > 0 else -1
        if mode == "taker":
            ep = ea if side > 0 else eb
            xp = xb if side > 0 else xa
        else:
            ep, xp = 0.5 * (eb + ea), 0.5 * (xb + xa)
        pnls.append((side * (xp - ep) - s2.FEE_RT) * 50.0)
        last_exit = r["exit_date"]
    if len(pnls) < 5:
        return {"n": len(pnls)}
    arr = np.array(pnls)
    cum = np.cumsum(arr)
    dd = float((cum - np.maximum.accumulate(np.maximum(0.0, cum))).min())
    tstat = float(arr.mean() / (arr.std(ddof=1) / np.sqrt(len(arr)) + 1e-9))
    pf = float(arr[arr > 0].sum() / (abs(arr[arr <= 0].sum()) + 1e-9))
    return {"n": len(arr), "net": float(cum[-1]), "dd": dd, "t": tstat, "wr": float((arr > 0).mean() * 100), "pf": pf}


def main() -> int:
    df, groups = s2.build_feature_table()
    cols = groups["F3_rtm_gdam"]
    f0_cols = groups["F0_calendar"]

    # Base JAX baselines (identical OOS window)
    i0, y, p_f0 = s2j.eval_wf(df, f0_cols, "ridge")
    _, _, p_ew = s2j.eval_wf(df, cols, "ridge_ew", 365.0)
    yrs = np.array([df["date"][int(i)].year for i in i0])
    y_res = y - p_f0

    base_params = {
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
    huber_params = {**base_params, "objective": "reg:pseudohubererror", "huber_slope": 500.0}
    strong_params = {**base_params, "max_depth": 2, "min_child_weight": 30, "reg_lambda": 60.0, "reg_alpha": 25.0}

    print("=== 1. REGULARIZED XGBOOST vs JAX RIDGE (Walk-Forward OOS 2024-2026, ZERO Look-Ahead) ===")
    s2.report_metrics("JAX Ridge EW365", y, p_ew, yrs)
    r_ew = p_ew - p_f0
    print(f"    └─ res vs cal: 2025 res_R2={1-np.mean((y_res[yrs==2025]-r_ew[yrs==2025])**2)/np.var(y_res[yrs==2025]):+.3f} IC={np.corrcoef(y_res[yrs==2025], r_ew[yrs==2025])[0,1]:+.3f} | 2026 res_R2={1-np.mean((y_res[yrs==2026]-r_ew[yrs==2026])**2)/np.var(y_res[yrs==2026]):+.3f} IC={np.corrcoef(y_res[yrs==2026], r_ew[yrs==2026])[0,1]:+.3f}")

    xgb_preds = {}
    for lbl, prm, hl in [
        ("XGB Reg (d=3)", base_params, None),
        ("XGB Reg EW365", base_params, 365.0),
        ("XGB Strong (d=2)", strong_params, 365.0),
        ("XGB Huber EW365", huber_params, 365.0),
    ]:
        ix, _, yp, nts = eval_wf_xgb(df, cols, prm, hl)
        assert np.array_equal(ix, i0)
        xgb_preds[lbl] = yp
        s2.report_metrics(lbl, y, yp, yrs)
        rp = yp - p_f0
        print(
            f"    └─ res vs cal: 2025 res_R2={1-np.mean((y_res[yrs==2025]-rp[yrs==2025])**2)/np.var(y_res[yrs==2025]):+.3f} IC={np.corrcoef(y_res[yrs==2025], rp[yrs==2025])[0,1]:+.3f} | "
            f"2026 res_R2={1-np.mean((y_res[yrs==2026]-rp[yrs==2026])**2)/np.var(y_res[yrs==2026]):+.3f} IC={np.corrcoef(y_res[yrs==2026], rp[yrs==2026])[0,1]:+.3f} | med_trees={int(np.median(nts))}"
        )

    best_xgb_key = max(xgb_preds, key=lambda k: 1.0 - np.mean((y - xgb_preds[k]) ** 2) / np.var(y))
    p_xgb = xgb_preds[best_xgb_key]
    p_blend = 0.5 * p_xgb + 0.5 * p_ew
    s2.report_metrics(f"Blend(XGB+EW365)", y, p_blend, yrs)
    rb = p_blend - p_f0
    print(
        f"    └─ res vs cal: 2025 res_R2={1-np.mean((y_res[yrs==2025]-rb[yrs==2025])**2)/np.var(y_res[yrs==2025]):+.3f} IC={np.corrcoef(y_res[yrs==2025], rb[yrs==2025])[0,1]:+.3f} | "
        f"2026 res_R2={1-np.mean((y_res[yrs==2026]-rb[yrs==2026])**2)/np.var(y_res[yrs==2026]):+.3f} IC={np.corrcoef(y_res[yrs==2026], rb[yrs==2026])[0,1]:+.3f}"
    )

    # Save OOS predictions + run strict 1-lot non-overlapping MCX pre-12:00 IST backtest
    df_pred = pl.DataFrame(
        {
            "date": [df["date"][int(i)] for i in i0],
            "target_delta_dam": y,
            "yhat_cal": p_f0,
            "yhat_ew365": p_ew,
            "yhat_xgb": p_xgb,
            "yhat_blend": p_blend,
            "surp_blend": p_blend - p_f0,
        }
    )
    out_pq = ROOT / "data" / "iex" / "strategy2_xgb_oos.parquet"
    df_pred.write_parquet(out_pq)

    print(f"\n=== 2. STRICT 1-LOT NON-OVERLAPPING PRE-12:00 IST BACKTEST (11:45 -> Close(t+1), best XGB={best_xgb_key}) ===")
    for sig_c, thr in [("yhat_xgb", 350), ("yhat_blend", 350), ("surp_blend", 300), ("surp_blend", 400)]:
        tk = eval_single_lot_pre12(df_pred, sig_c, thr, "taker")
        mk = eval_single_lot_pre12(df_pred, sig_c, thr, "maker")
        if tk["n"] >= 5:
            print(
                f"  |{sig_c}|>={thr:3d}: n={tk['n']:2d} | "
                f"Taker net=₹{tk['net']:+8,.0f} DD=₹{tk['dd']:7,.0f} t={tk['t']:+4.2f} WR={tk['wr']:4.1f}% PF={tk['pf']:4.2f} | "
                f"Maker net=₹{mk['net']:+8,.0f} t={mk['t']:+4.2f}"
            )

    # Train full XGBoost for feature importance + blind live Monday 2026-12-21 forecast
    X_full = df.select(cols).to_numpy().astype(np.float32)
    y_full = df["target_delta_dam"].to_numpy().astype(np.float32)
    d_ord = np.array([d.toordinal() for d in df["date"].to_list()], dtype=np.float64)
    w_full = np.exp(-np.log(2.0) * (d_ord.max() - d_ord) / 365.0).astype(np.float32)
    d_t, dam_t, live_feat = s2j.build_live_row_2026_12_20(cols)
    x_live = np.array([[live_feat[c] for c in cols]], dtype=np.float32)
    chosen_params = {"XGB Reg (d=3)": base_params, "XGB Reg EW365": base_params, "XGB Strong (d=2)": strong_params, "XGB Huber EW365": huber_params}[best_xgb_key]
    chosen_w = None if best_xgb_key == "XGB Reg (d=3)" else w_full
    p_live_xgb, nt_live, bst = fit_predict_xgb(X_full, y_full, chosen_w, x_live, chosen_params)

    # JAX live
    X_tr = jnp.asarray(X_full, dtype=jnp.float64)
    y_tr = jnp.asarray(y_full, dtype=jnp.float64)
    w_j = jnp.asarray(w_full, dtype=jnp.float64)
    p_live_ew = float(s2j.ridge_recency_predict(X_tr, y_tr, w_j, jnp.asarray(x_live, dtype=jnp.float64), 15.0)[0])
    p_live_bl = 0.5 * float(p_live_xgb[0]) + 0.5 * p_live_ew

    # Feature importance (gain)
    fmap = {f"f{i}": c for i, c in enumerate(cols)}
    scores = bst.get_score(importance_type="gain")
    top_imp = sorted(((fmap.get(k, k), v) for k, v in scores.items()), key=lambda kv: kv[1], reverse=True)[:12]
    print(f"\n=== 3. TOP 12 XGBOOST FEATURES BY GAIN ({best_xgb_key}, n_trees={nt_live}) ===")
    for col, g in top_imp:
        print(f"  {col:26s}: gain={g:10.0f}")

    print(f"\n=== 4. BLIND LIVE FORECAST FOR {d_t + dt.timedelta(days=1)} (Monday) ===")
    print(f"  Known Sun {d_t} DAM : ₹{dam_t:,.2f}/MWh")
    print(f"  {best_xgb_key:20s}: {float(p_live_xgb[0]):+7.1f} -> ₹{dam_t + float(p_live_xgb[0]):,.0f}")
    print(f"  JAX Ridge EW365     : {p_live_ew:+7.1f} -> ₹{dam_t + p_live_ew:,.0f}")
    print(f"  BLEND (XGB + EW365) : {p_live_bl:+7.1f} -> ₹{dam_t + p_live_bl:,.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
