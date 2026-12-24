"""Horizon ΔDAM model: at 10:00 on day t (DAM known through t), predict for every horizon h = 1..31

    y(t, h) = VWAP_DDR(t+1 .. t+h) - DAM_t,     VWAP_DDR = sum(MCP_d * MCV_d) / sum(MCV_d)   (settlement formula)

One XGB model over stacked (t, h) rows, h is an input. Trained on IEX DAM only (2022-04 ->), so ~4.7 years.
Inputs (known at 10:00 t): MorningPulse's 53 features, h, window calendar (weekend / holiday share of t+1..t+h,
season at the window midpoint), and weather forecasts issued on day t for t+1/t+3/t+5/t+7 (archived previous-runs
leads), averaged over the leads inside the window, as change vs the forecast for day t.
Leak guard: when testing month M, training rows need t+h < 1st of M (the whole target window is in the past).

Evaluation (monthly walk-forward from 2024-01):
  1. MAE by horizon vs persistence (remaining days = DAM_t) and 7-day anchor (= last 7 days' VWAP).
  2. Futures: with h = days left in the month, FV = (PV_known + (DAM_t + yhat) * V_rem_hat) / (V_known + V_rem_hat).
     MAE of FV vs settlement, against the futures price itself and the 7-day anchor fair value.
  3. Trade sign(FV - F) at 10:00 bid/ask: hold to settlement, and exit at close t+1. Month-clustered t.

Contract-aligned mode (default, ALIGNED=True): each day t keeps only the row whose window ends on the last day of t's
month (h = days left in the month, the part of settlement still unknown at 10:00 t). Retrained quarterly
(FOLD="quarter"): a quarter's model only sees windows that ended before the quarter starts.

  uv run python -m analysis.scripts.horizon_dam_model
"""

from __future__ import annotations

import json
import time

import numpy as np
import polars as pl
import xgboost as xgb

from analysis.scripts.fair_value_snapshots import cluster_t
from prod.quant.features import FEATURE_COLS_53, INDIA_HOLIDAYS, build_feature_table
from prod.tech.config import DATA_DIR, IEX_DIR, PSP_DIR, WEATHER_DIR
from prod.tech.data_feeds import load_iex_bundle, load_psp_weighted_weather

H_MAX, FIRST_TEST, LOT, FEE = 31, "2024-01", 50.0, 90.0
ALIGNED, FOLD = True, "quarter"  # rows: only window ending at month end | retrain every quarter
WIN_COLS = ["h", "win_weekend_share", "win_holiday_share", "win_sin_doy", "win_cos_doy", "wx_dt2m_win", "wx_dcdd_win"]
XGB_PARAMS = {"max_depth": 4, "eta": 0.05, "subsample": 0.7, "colsample_bytree": 0.7, "min_child_weight": 50, "lambda": 5.0,
              "objective": "reg:pseudohubererror", "huber_slope": 300.0, "verbosity": 0, "nthread": 8}
ROUNDS = 400
OUT = DATA_DIR / "datasets" / "horizon_dam_oof.parquet"


def national_forecasts() -> pl.DataFrame:
    """PSP-load-weighted national t2m forecast per target date, for leads 1/3/5/7 days (issued date-lead)."""
    raw = pl.read_parquet(WEATHER_DIR / "open_meteo_archived_forecasts" / "rldc_prevruns_daily.parquet")
    pw = PSP_DIR / "psp_empirical_weights.json"
    reg_w = {"WRLDC": 0.335, "SRLDC": 0.271, "NRLDC": 0.269, "ERLDC": 0.113, "NERLDC": 0.012}
    if pw.exists():
        j = json.loads(pw.read_text())
        reg_w = j.get("demand_weights") or j.get("load_share") or reg_w
    hubs = raw.select("hub", "region").unique()
    n_reg = hubs.group_by("region").len()
    w = hubs.join(n_reg, on="region").with_columns((pl.col("region").replace_strict(reg_w, default=0.1) / pl.col("len")).alias("w"))
    w = w.with_columns(pl.col("w") / pl.col("w").sum()).select("hub", "w")
    leads = [1, 3, 5, 7]
    return (raw.join(w, on="hub").group_by("date").agg(
        *[(pl.col(f"t2m_fcst_d{k}") * pl.col("w")).sum().alias(f"t2m_l{k}") for k in leads],
        *[((pl.col(f"t2m_fcst_d{k}") - 24.0).clip(lower_bound=0.0) * pl.col("w")).sum().alias(f"cdd_l{k}") for k in leads],
    ).sort("date"))


def build() -> pl.DataFrame:
    iex = load_iex_bundle(IEX_DIR)
    feats, _, _ = build_feature_table(iex, load_psp_weighted_weather(WEATHER_DIR, PSP_DIR), require_target=False)
    dam = iex["dam_daily"].select("date", pl.col("mcp_rs_mwh").alias("dam"), pl.col("mcv_mwh").alias("mcv")).sort("date")
    dates = dam["date"].to_numpy()
    assert (np.diff(dates).astype("timedelta64[D]").astype(int) == 1).all(), "DAM dates must be contiguous"
    pv = np.r_[0.0, np.cumsum(dam["dam"].to_numpy() * dam["mcv"].to_numpy())]
    v = np.r_[0.0, np.cumsum(dam["mcv"].to_numpy())]
    n = len(dates)
    wk = np.array([dt.astype("datetime64[D]").item().isoweekday() >= 6 for dt in dates], float)
    hol = np.array([dt.astype("datetime64[D]").item() in INDIA_HOLIDAYS for dt in dates], float)
    cwk, chol = np.r_[0.0, np.cumsum(wk)], np.r_[0.0, np.cumsum(hol)]
    nf = national_forecasts()
    nfi = {d: i for i, d in enumerate(nf["date"].to_list())}
    t2m = {k: nf[f"t2m_l{k}"].to_numpy() for k in (1, 3, 5, 7)}
    cdd = {k: nf[f"cdd_l{k}"].to_numpy() for k in (1, 3, 5, 7)}
    dlist = dam["date"].to_list()

    rows = []
    for i in range(n):  # day t = dates[i]
        t = dlist[i]
        base_idx = nfi.get(t)  # forecast for day t issued t-1 (lead 1) ~ today's expected temperature
        base_t2m = t2m[1][base_idx] if base_idx is not None else np.nan
        base_cdd = cdd[1][base_idx] if base_idx is not None else np.nan
        fc = {}
        for k in (1, 3, 5, 7):  # forecast issued on day t for day t+k  == row (t+k), lead k
            j = nfi.get(dlist[i + k]) if i + k < n else None
            fc[k] = (t2m[k][j], cdd[k][j]) if j is not None else (np.nan, np.nan)
        for h in range(1, H_MAX + 1):
            e = i + h  # window t+1..t+h = indices i+1..i+h -> cumsum slice (i+1, i+h+1)
            y = (pv[e + 1] - pv[i + 1]) / (v[e + 1] - v[i + 1]) - dam["dam"][i] if e < n else None
            ks = [k for k in (1, 3, 5, 7) if k <= h and np.isfinite(fc[k][0])]
            mid = (t.toordinal() + (h + 1) / 2.0)
            rows.append((t, h, y,
                         (cwk[min(e, n - 1) + 1] - cwk[i + 1]) / h if e < n else float(sum((t.toordinal() + j + 1) % 7 in (6, 0) for j in range(h))) / h,
                         (chol[min(e, n - 1) + 1] - chol[i + 1]) / h if e < n else 0.0,
                         np.sin(2 * np.pi * (mid % 365.25) / 365.25), np.cos(2 * np.pi * (mid % 365.25) / 365.25),
                         np.mean([fc[k][0] for k in ks]) - base_t2m if ks else np.nan,
                         np.mean([fc[k][1] for k in ks]) - base_cdd if ks else np.nan))
    st = pl.DataFrame(rows, schema=["date", "h", "y", *WIN_COLS[1:]], orient="row").with_columns(pl.col("h").cast(pl.Float64))
    anchor = dam.with_columns(((pl.col("dam") * pl.col("mcv")).rolling_sum(7) / pl.col("mcv").rolling_sum(7) - pl.col("dam")).alias("anchor7_gap")).select("date", "dam", "anchor7_gap")
    out = st.join(anchor, on="date").join(feats.select("date", *FEATURE_COLS_53), on="date", how="inner").with_columns(
        pl.col("date").dt.truncate("1mo").dt.strftime("%Y-%m").alias("m"))
    if ALIGNED:  # keep the window t+1 .. last day of t's month (drop month-end days: nothing left to predict)
        out = out.filter(pl.col("h") == (pl.col("date").dt.month_end() - pl.col("date")).dt.total_days().cast(pl.Float64))
    return out.sort("date", "h")


def walk_forward(d: pl.DataFrame) -> pl.DataFrame:
    cols = FEATURE_COLS_53 + WIN_COLS + ["anchor7_gap"]
    out = []
    t0 = time.time()
    if FOLD == "quarter":
        d = d.with_columns((pl.col("date").dt.year().cast(pl.String) + "-" + ((pl.col("date").dt.month() - 1) // 3 * 3 + 1).cast(pl.String).str.zfill(2)).alias("fold"))
    else:
        d = d.with_columns(pl.col("m").alias("fold"))
    lab = d.filter(pl.col("y").is_not_null())
    for m in sorted(x for x in d["fold"].unique().to_list() if x >= FIRST_TEST):
        m0 = pl.lit(f"{m}-01").str.to_date()
        tr = lab.filter(pl.col("date") + pl.duration(days=pl.col("h").cast(pl.Int64)) < m0)  # whole window before test month
        te = d.filter(pl.col("fold") == m)
        bst = xgb.train(XGB_PARAMS, xgb.DMatrix(tr.select(cols).to_numpy().astype(float), label=tr["y"].to_numpy()), ROUNDS)
        out.append(te.select("date", "m", "h", "y", "dam", "anchor7_gap").with_columns(
            pl.Series("pred", bst.predict(xgb.DMatrix(te.select(cols).to_numpy().astype(float))))))
        print(f"  fold {m}: train {tr.height} rows [{time.time() - t0:.0f}s]", flush=True)
    return pl.concat(out)


def main() -> int:
    d = build()
    print(f"stacked rows {d.height} ({d['date'].min()} -> {d['date'].max()}), labelled {d['y'].drop_nulls().len()}")
    o = walk_forward(d)
    o.write_parquet(OUT)
    lab = o.filter(pl.col("y").is_not_null())

    print("\n=== 1. MAE (₹/MWh) of VWAP(t+1..t+h) - DAM_t, by horizon (= days left in month when aligned) ===")
    lab = lab.with_columns(pl.col("h").cut([1.5, 3.5, 7.5, 14.5], labels=["1", "2-3", "4-7", "8-14", "15-31"]).alias("hb"))
    tab = lab.group_by("hb").agg(pl.len().alias("n"), (pl.col("y") - pl.col("pred")).abs().mean().round(1).alias("model"),
                                 pl.col("y").abs().mean().round(1).alias("persistence"),
                                 (pl.col("y") - pl.col("anchor7_gap")).abs().mean().round(1).alias("anchor7"),
                                 pl.corr("y", "pred").round(3).alias("corr_model")).sort("hb")
    print(tab.with_columns((100 * (1 - pl.col("model") / pl.col("anchor7"))).round(1).alias("skill_vs_anchor7_%")))
    yr = lab.group_by(pl.col("date").dt.year().alias("year")).agg((pl.col("y") - pl.col("pred")).abs().mean().round(1).alias("model"),
                                                                 (pl.col("y") - pl.col("anchor7_gap")).abs().mean().round(1).alias("anchor7")).sort("year")
    print("by year:", yr.to_dicts())

    print("\n=== 2. Futures fair value at 10:00 (h = days left in month) vs settlement ===")
    fv = pl.read_parquet(DATA_DIR / "datasets" / "fair_value_snapshots.parquet").filter((pl.col("snap_min") == 600) & pl.col("month_complete"))
    fv = fv.with_columns(pl.col("n_rem").cast(pl.Float64).alias("h")).join(o.select("date", "h", "pred"), on=["date", "h"], how="inner")
    fv = fv.join(pl.read_parquet(DATA_DIR / "datasets" / "dam_to_mcx_bridge_oof.parquet").select("date", "x_bid", "x_ask"), on="date", how="left")
    dam_t = pl.read_parquet(IEX_DIR / "dam_daily.parquet").select("date", pl.col("mcp_rs_mwh").alias("dam_t"))
    fv = fv.join(dam_t, on="date").with_columns(
        ((pl.col("pv_k") + (pl.col("dam_t") + pl.col("pred")) * pl.col("v_r_hat")) / (pl.col("v_k") + pl.col("v_r_hat"))).alias("fv_model"),
        pl.col("m").dt.strftime("%Y-%m").alias("mm"))
    print(f"  snapshots {fv.height}, months {fv['mm'].n_unique()}")
    for name, c in (("futures price", "mid"), ("7-day anchor FV", "fair_anchor"), ("horizon model FV", "fv_model")):
        print(f"  MAE vs settlement  {name:<17} ₹{(fv[c] - fv['ddr']).abs().mean():6.1f}")
    rem_true = fv["vwap_r"] - fv["dam_t"]
    print(f"  remaining-days VWAP - DAM_t: MAE model ₹{(rem_true - fv['pred']).abs().mean():.1f} | implied by futures ₹{(fv['vwap_r'] - fv['implied_vwap_r']).abs().mean():.1f}")

    print("\n=== 3. Trade sign(FV_model - F) ===")
    sig = (fv["fv_model"] - fv["mid"]).to_numpy()
    side = np.sign(sig)
    entry = np.where(side > 0, fv["ask"], fv["bid"])
    mm = fv["mm"].to_numpy()
    for lab_, thr in (("all", 0), ("|FV-F|>=50", 50), ("|FV-F|>=150", 150)):
        k = np.abs(sig) >= thr
        exp_pnl = (side * (fv["ddr"].to_numpy() - entry) * LOT - FEE)[k]
        t1, p1, _ = cluster_t(exp_pnl, mm[k])
        xb, xa = fv["x_bid"].to_numpy(), fv["x_ask"].to_numpy()
        nd = (np.where(side > 0, xb - entry, entry - xa) * LOT - FEE)
        kk = k & np.isfinite(nd)
        t2, p2, _ = cluster_t(nd[kk], mm[kk])
        print(f"  {lab_:<12} n={k.sum():3} hold-to-settle: hit {np.mean(exp_pnl > 0):.0%} avg ₹{exp_pnl.mean():7,.0f} month-t {t1:+.2f} (p {p1:.3f}) | "
              f"exit close t+1: n={kk.sum()} avg ₹{nd[kk].mean():6,.0f} month-t {t2:+.2f} (p {p2:.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
