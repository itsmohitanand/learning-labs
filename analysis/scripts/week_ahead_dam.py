"""Week-ahead DAM model: at 10:00 on day t (DAM known through t) predict 7 cumulative settlement-style averages

    y_k = VWAP(t+1 .. t+k) - DAM_t,   VWAP = sum(MCP*MCV)/sum(MCV),   k = 1..7

One XGB model over stacked (t, k) rows (k is an input). Trained on IEX DAM only (2022-04 ->, ~4.7 years).
Inputs known at 10:00 t: MorningPulse's 53 features; k; calendar of the window and of its last day (day of week,
holiday, weekend share); weather forecasts issued on day t for t+1..t+7 (archived leads 1/3/5/7, leads 2/4/6 as the
mean of their neighbours) as change vs the forecast for day t; 7-day anchor; and "same window last week"
(VWAP(t+1-7 .. t+k-7) - DAM_t, fully known at t).
Quarterly walk-forward from 2024-Q1: a quarter's model only trains on rows whose window ended before the quarter.

Reports: (1) MAE per k vs persistence, 7-day anchor and same-window-last-week; (2) futures settlement estimate on days
with <= 7 days left (window = whole rest of the month) vs the futures price and the aligned horizon model.

  uv run python -m analysis.scripts.week_ahead_dam
"""

from __future__ import annotations

import time

import numpy as np
import polars as pl
import xgboost as xgb

from analysis.scripts.horizon_dam_model import national_forecasts
from prod.quant.features import FEATURE_COLS_53, INDIA_HOLIDAYS, build_feature_table
from prod.tech.config import DATA_DIR, IEX_DIR, PSP_DIR, WEATHER_DIR
from prod.tech.data_feeds import load_iex_bundle, load_psp_weighted_weather

K, FIRST_TEST = 7, "2024-01"
WIN = ["k", "last_dow", "last_is_weekend", "last_is_holiday", "win_weekend_share", "win_holiday_share",
       "wx_dt2m_last", "wx_dt2m_win", "wx_dcdd_last", "wx_dcdd_win", "anchor7_gap", "lastweek_gap"]
XGB_PARAMS = {"max_depth": 4, "eta": 0.05, "subsample": 0.7, "colsample_bytree": 0.7, "min_child_weight": 30, "lambda": 5.0,
              "objective": "reg:pseudohubererror", "huber_slope": 300.0, "verbosity": 0, "nthread": 8}
ROUNDS = 400
OUT = DATA_DIR / "datasets" / "week_ahead_dam_oof.parquet"


def build() -> pl.DataFrame:
    iex = load_iex_bundle(IEX_DIR)
    feats, _, _ = build_feature_table(iex, load_psp_weighted_weather(WEATHER_DIR, PSP_DIR), require_target=False)
    dam = iex["dam_daily"].select("date", pl.col("mcp_rs_mwh").alias("dam"), pl.col("mcv_mwh").alias("mcv")).sort("date")
    dl = dam["date"].to_list()
    assert all((b - a).days == 1 for a, b in zip(dl, dl[1:])), "DAM dates must be contiguous"
    p, v = dam["dam"].to_numpy(), dam["mcv"].to_numpy()
    cpv, cv = np.r_[0.0, np.cumsum(p * v)], np.r_[0.0, np.cumsum(v)]
    vw = lambda a, b: (cpv[b + 1] - cpv[a]) / (cv[b + 1] - cv[a])  # VWAP over indices a..b inclusive
    n = len(dl)
    nf = national_forecasts()
    nfi = {d: i for i, d in enumerate(nf["date"].to_list())}
    T = {k: nf[f"t2m_l{k}"].to_numpy() for k in (1, 3, 5, 7)}
    C = {k: nf[f"cdd_l{k}"].to_numpy() for k in (1, 3, 5, 7)}
    rows = []
    for i in range(7, n):
        t = dl[i]
        bi = nfi.get(t)
        b_t, b_c = (T[1][bi], C[1][bi]) if bi is not None else (np.nan, np.nan)
        fc = {}
        for k in (1, 3, 5, 7):  # issued on t for day t+k = archive row (t+k), lead k
            d = t.fromordinal(t.toordinal() + k)
            j = nfi.get(d)
            fc[k] = (T[k][j] - b_t, C[k][j] - b_c) if j is not None else (np.nan, np.nan)
        for k in (2, 4, 6):
            fc[k] = tuple(np.nanmean([fc[k - 1][x], fc[k + 1][x]]) for x in (0, 1))
        a7 = vw(i - 6, i) - p[i]
        for k in range(1, K + 1):
            days = [t.fromordinal(t.toordinal() + j) for j in range(1, k + 1)]
            last = days[-1]
            y = vw(i + 1, i + k) - p[i] if i + k < n else None
            rows.append((t, float(k), y, last.isoweekday(), float(last.isoweekday() >= 6), float(last in INDIA_HOLIDAYS),
                         sum(d.isoweekday() >= 6 for d in days) / k, sum(d in INDIA_HOLIDAYS for d in days) / k,
                         fc[k][0], float(np.nanmean([fc[j][0] for j in range(1, k + 1)])),
                         fc[k][1], float(np.nanmean([fc[j][1] for j in range(1, k + 1)])),
                         a7, vw(i + 1 - 7, i + k - 7) - p[i]))
    st = pl.DataFrame(rows, schema=["date", "k", "y", *WIN[1:]], orient="row")
    return (st.join(dam.select("date", "dam"), on="date").join(feats.select("date", *FEATURE_COLS_53), on="date", how="inner")
            .with_columns((pl.col("date").dt.year().cast(pl.String) + "-" + ((pl.col("date").dt.month() - 1) // 3 * 3 + 1).cast(pl.String).str.zfill(2)).alias("fold"))
            .sort("date", "k"))


def walk_forward(d: pl.DataFrame) -> pl.DataFrame:
    cols = FEATURE_COLS_53 + WIN
    lab = d.filter(pl.col("y").is_not_null())
    out, t0 = [], time.time()
    for q in sorted(x for x in d["fold"].unique().to_list() if x >= FIRST_TEST):
        q0 = pl.lit(f"{q}-01").str.to_date()
        tr = lab.filter(pl.col("date") + pl.duration(days=pl.col("k").cast(pl.Int64)) < q0)
        te = d.filter(pl.col("fold") == q)
        bst = xgb.train(XGB_PARAMS, xgb.DMatrix(tr.select(cols).to_numpy().astype(float), label=tr["y"].to_numpy()), ROUNDS)
        out.append(te.select("date", "k", "y", "dam", "anchor7_gap", "lastweek_gap").with_columns(
            pl.Series("pred", bst.predict(xgb.DMatrix(te.select(cols).to_numpy().astype(float))))))
        print(f"  quarter {q}: train {tr.height} rows [{time.time() - t0:.0f}s]", flush=True)
    return pl.concat(out)


def main() -> int:
    d = build()
    print(f"rows {d.height} ({d['date'].min()} -> {d['date'].max()}), labelled {d['y'].drop_nulls().len()}")
    o = walk_forward(d)
    o.write_parquet(OUT)
    lab = o.filter(pl.col("y").is_not_null())
    print("\n=== 1. MAE (₹/MWh) of VWAP(t+1..t+k) - DAM_t ===")
    tab = lab.group_by("k").agg(pl.len().alias("n"), (pl.col("y") - pl.col("pred")).abs().mean().round(1).alias("model"),
                                pl.col("y").abs().mean().round(1).alias("persistence"),
                                (pl.col("y") - pl.col("anchor7_gap")).abs().mean().round(1).alias("anchor7"),
                                (pl.col("y") - pl.col("lastweek_gap")).abs().mean().round(1).alias("same_window_last_week"),
                                pl.corr("y", "pred").round(3).alias("corr")).sort("k")
    best = pl.min_horizontal("persistence", "anchor7", "same_window_last_week")
    print(tab.with_columns((100 * (1 - pl.col("model") / best)).round(1).alias("skill_vs_best_baseline_%")))
    print("by year (k=7):", lab.filter(pl.col("k") == 7).group_by(pl.col("date").dt.year().alias("y")).agg(
        (pl.col("y") - pl.col("pred")).abs().mean().round(1).alias("model"), pl.col("y").abs().mean().round(1).alias("persist")).sort("y").to_dicts())

    print("\n=== 2. Settlement estimate on days with <= 7 days left (week window = rest of month) ===")
    fv = pl.read_parquet(DATA_DIR / "datasets" / "fair_value_snapshots.parquet").filter(
        (pl.col("snap_min") == 600) & pl.col("month_complete") & (pl.col("n_rem") <= K)).with_columns(pl.col("n_rem").cast(pl.Float64).alias("k"))
    fv = fv.join(o.select("date", "k", "pred", "dam"), on=["date", "k"], how="inner")
    hz = pl.read_parquet(DATA_DIR / "datasets" / "horizon_dam_oof.parquet").select("date", pl.col("h").alias("k"), pl.col("pred").alias("pred_hz"))
    fv = fv.join(hz, on=["date", "k"], how="left")
    est = lambda c: (pl.col("pv_k") + (pl.col("dam") + pl.col(c)) * pl.col("v_r_hat")) / (pl.col("v_k") + pl.col("v_r_hat"))
    fv = fv.with_columns(est("pred").alias("fv_week"), est("pred_hz").alias("fv_hz"))
    print(f"  snapshots {fv.height}, months {fv['m'].n_unique()}")
    for name, c in (("futures price", "mid"), ("horizon model", "fv_hz"), ("week-ahead model", "fv_week")):
        x = fv.filter(pl.col(c).is_not_null())
        print(f"  MAE vs settlement  {name:<17} ₹{(x[c] - x['ddr']).abs().mean():6.1f}  (n={x.height})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
