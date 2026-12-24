"""Predict the MCX futures move directly (not ΔDAM), with DAM fundamentals + MorningPulse + market state as inputs.

Entry at 10:00 IST on day t (front contract). Targets (mid-to-mid, ₹/MWh):
  close_t   10:00 t -> close t        nx10   10:00 t -> 10:00 t+1
  close_t1  10:00 t -> close t+1      close_t2  10:00 t -> close t+2
Everything used is known at 10:00 t: the 53 MorningPulse features (built for a 10:00 forecast), the out-of-fold
monthly MorningPulse forecast (mu, sd, p_win), and futures state. DAM(t+1) is NOT known at 10:00 (published 15:00).

Models, monthly expanding walk-forward (train on all days before the 1st of the test month):
  mp_rule  MorningPulse as traded: sign(mu) when |mu|*p_win >= 190
  ridge_s  ridge on ~10 hand-picked inputs (standardised, alpha tuned by nothing: fixed 10)
  xgb_all  shallow XGB on 53 features + mu + futures state
Trading: 1 lot, sign(pred), entry at bid/ask, exit at bid/ask, ₹90 fees. "top half" trades only when |pred| is above the
median |pred| of earlier out-of-fold predictions. t-stats cluster by month. Holds over 1 day overlap.

  uv run python -m analysis.scripts.mcx_direct_model
"""

from __future__ import annotations

import numpy as np
import polars as pl
import xgboost as xgb
from scipy import stats

from analysis.scripts.fair_value_snapshots import cluster_t
from prod.quant.features import FEATURE_COLS_53, build_feature_table
from prod.tech.config import DATA_DIR, IEX_DIR, MCX_CACHE_DIR, PSP_DIR, WEATHER_DIR
from prod.tech.data_feeds import load_iex_bundle, load_psp_weighted_weather

LOT, FEE = 50.0, 90.0
FIRST_TEST = "2025-11-01"
TARGETS = {"close_t": ("s23", 0), "nx10": ("s10", 1), "close_t1": ("s23", 1), "close_t2": ("s23", 2)}
STATE = ["d_on", "d_prevday", "spread10", "days_left", "w_k", "sig_anchor", "gap_imp_anchor", "dam_minus_mid", "mtd_minus_mid"]
MP = ["mu", "sd", "p_win"]
RIDGE_COLS = ["mu", "p_win", "d_on", "d_prevday", "sig_anchor", "gap_imp_anchor", "dam_minus_mid", "mtd_minus_mid", "rtm_t_spd_00_09", "bid_imbalance"]
XGB_PARAMS = {"max_depth": 2, "eta": 0.03, "subsample": 0.8, "colsample_bytree": 0.5, "min_child_weight": 20, "lambda": 10.0, "objective": "reg:pseudohubererror", "huber_slope": 50.0, "verbosity": 0}


def build() -> pl.DataFrame:
    w = pl.read_parquet(DATA_DIR / "datasets" / "intraday_windows.parquet").drop("dam_next", "dam_surprise")  # not known at 10:00
    w = w.sort("ticker", "date").with_columns(
        *[pl.col(f"{s}_{k}").shift(-n).over("ticker").alias(f"{name}_{k}") for name, (s, n) in TARGETS.items() if n for k in ("bid", "ask", "mid")],
        *[pl.col(f"s23_{k}").alias(f"close_t_{k}") for k in ("bid", "ask", "mid")],
        (pl.col("s10_ask") - pl.col("s10_bid")).alias("spread10"),
    )
    fv = pl.read_parquet(DATA_DIR / "datasets" / "fair_value_snapshots.parquet").filter(pl.col("snap_min") == 600).select(
        "date", "ticker", pl.col("n_rem").cast(pl.Float64).alias("days_left"), "w_k", (pl.col("fair_anchor") - pl.col("mid")).alias("sig_anchor"),
        (pl.col("implied_vwap_r") - pl.col("anchor")).alias("gap_imp_anchor"), (pl.col("pv_k") / pl.col("v_k") - pl.col("mid")).alias("mtd_minus_mid"))
    iex = load_iex_bundle(IEX_DIR)
    feats, _, _ = build_feature_table(iex, load_psp_weighted_weather(WEATHER_DIR, PSP_DIR), require_target=False)
    mp = pl.read_parquet(MCX_CACHE_DIR / "oof_predictions_monthly.parquet").select("date", *MP)
    df = (w.join(fv, on=["date", "ticker"], how="left").join(feats.select("date", *FEATURE_COLS_53), on="date", how="left")
          .drop("mp_mu").join(mp, on="date", how="left")
          .with_columns((pl.col("mcp_rs_mwh") - pl.col("s10_mid")).alias("dam_minus_mid"))
          .filter(pl.col("s10_mid").is_not_null() & pl.col("mu").is_not_null()).sort("date"))
    for name in TARGETS:
        df = df.with_columns((pl.col(f"{name}_mid") - pl.col("s10_mid")).alias(f"y_{name}"))
    return df


def ridge_fit_predict(Xtr, ytr, Xte, alpha=10.0):
    mu, sd = np.nanmean(Xtr, 0), np.nanstd(Xtr, 0) + 1e-9
    Ztr, Zte = np.nan_to_num((Xtr - mu) / sd), np.nan_to_num((Xte - mu) / sd)
    b = np.linalg.solve(Ztr.T @ Ztr + alpha * np.eye(Ztr.shape[1]), Ztr.T @ (ytr - ytr.mean()))
    return Zte @ b + ytr.mean()


def walk_forward(df: pl.DataFrame, tname: str) -> pl.DataFrame:
    y = f"y_{tname}"
    d = df.filter(pl.col(y).is_not_null())
    xcols = FEATURE_COLS_53 + MP + STATE
    months = sorted(m for m in d["m"].unique().to_list() if m >= FIRST_TEST)
    out = []
    for m in months:
        tr, te = d.filter(pl.col("m") < m), d.filter(pl.col("m") == m)
        # drop training rows whose holding period runs into the test month (no peeking at test-month prices)
        tr = tr.filter(pl.col("date") < pl.lit(m).str.to_date() - pl.duration(days=TARGETS[tname][1] + 1))
        ytr = tr[y].to_numpy()
        p_r = ridge_fit_predict(tr.select(RIDGE_COLS).to_numpy().astype(float), ytr, te.select(RIDGE_COLS).to_numpy().astype(float))
        dtr = xgb.DMatrix(tr.select(xcols).to_numpy().astype(float), label=ytr)
        bst = xgb.train(XGB_PARAMS, dtr, num_boost_round=300)
        p_x = bst.predict(xgb.DMatrix(te.select(xcols).to_numpy().astype(float)))
        out.append(te.select("date", "m", "mu", "p_win", y, "s10_bid", "s10_ask", f"{tname}_bid", f"{tname}_ask")
                   .with_columns(pl.Series("ridge_s", p_r), pl.Series("xgb_all", p_x)))
    return pl.concat(out).sort("date")


def trade(o: pl.DataFrame, tname: str, side: np.ndarray) -> np.ndarray:
    eb, ea = o["s10_bid"].to_numpy(), o["s10_ask"].to_numpy()
    xb, xa = o[f"{tname}_bid"].to_numpy(), o[f"{tname}_ask"].to_numpy()
    pnl = np.where(side > 0, xb - ea, np.where(side < 0, eb - xa, 0.0)) * LOT - FEE * (side != 0)
    return pnl


def expanding_top_half(pred: np.ndarray, months: np.ndarray) -> np.ndarray:
    keep = np.ones(len(pred), bool)
    for m in np.unique(months):
        past = np.abs(pred[months < m])
        if len(past) >= 40:
            keep[months == m] = np.abs(pred[months == m]) > np.median(past)
    return keep


def main() -> int:
    df = build()
    print(f"rows {df.height} ({df['date'].min()} -> {df['date'].max()}); test from {FIRST_TEST}\n")
    rows = []
    for tname in TARGETS:
        o = walk_forward(df, tname)
        yv, months = o[f"y_{tname}"].to_numpy(), o["m"].to_numpy()
        mp_side = np.where(np.abs(o["mu"].to_numpy()) * o["p_win"].to_numpy() >= 190, np.sign(o["mu"].to_numpy()), 0.0)
        cands = {"mp_rule": (o["mu"].to_numpy(), mp_side)}
        for k in ("ridge_s", "xgb_all"):
            p = o[k].to_numpy()
            cands[k] = (p, np.sign(p))
            cands[k + " top-half"] = (p, np.sign(p) * expanding_top_half(p, months))
        cands["mu all days"] = (o["mu"].to_numpy(), np.sign(o["mu"].to_numpy()))
        for k, (p, side) in cands.items():
            pnl = trade(o, tname, side)
            tr = side != 0
            t, pv, _ = cluster_t(pnl[tr], months[tr]) if tr.sum() > 5 else (np.nan, np.nan, 0)
            rows.append({"target": tname, "model": k, "rho": round(float(stats.spearmanr(p, yv).statistic), 3), "n_trades": int(tr.sum()),
                         "hit": round(float(np.mean(np.sign(side[tr]) == np.sign(yv[tr]))), 3), "total_rs": round(float(pnl.sum())),
                         "avg_rs": round(float(pnl[tr].mean())) if tr.any() else 0, "t": round(t, 2), "p": round(pv, 3),
                         "pos_months": f"{int((pl.DataFrame({'m': months[tr], 'p': pnl[tr]}).group_by('m').agg(pl.col('p').sum())['p'] > 0).sum())}/{len(np.unique(months[tr]))}"})
    with pl.Config(tbl_rows=60, tbl_width_chars=220, tbl_cols=20):
        print(pl.DataFrame(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
