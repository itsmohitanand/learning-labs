"""Week-ahead DAM with MorningPulse's full machinery (Stage-1 XGB + 10 MLPs, Raw & Rank-Gauss -> Stage-2 Student-t
residual CFMs, 50/50 mixture), one model per k = 1..7, quarterly walk-forward.

Target k: y_k = VWAP(t+1 .. t+k) - DAM_t (settlement formula). Inputs: MorningPulse's 53 features + the week window
features from week_ahead_dam (day of week / holiday of the window's last day, weekend share, weather forecasts issued
on day t for the window, 7-day anchor, same window last week). NaNs in window inputs are filled with 0.

Leak guard: production `iter_folds` trains on rows dated before the fold start, which is correct for a 1-day target.
For k days the target of a row dated s uses DAM up to s+k, so the training mask is narrowed to s + k < fold start
(both stages). Done by wrapping `prod.quant.walkforward.iter_folds` inside this script only.

Outputs data/datasets/week_ahead_cfm_oof.parquet (date, k, y_true, mu, sd, p_win, quantiles) and prints scores.

  uv run python -m analysis.scripts.week_ahead_cfm [--k 1 2 ...]
"""

from __future__ import annotations

import argparse
import datetime as dt
import time

import numpy as np
import polars as pl

import prod.quant.walkforward as WF
from analysis.scripts.week_ahead_dam import WIN, build as build_week
from prod.quant.features import FEATURE_COLS_53, build_feature_table
from prod.quant.models import DeltaDAMConfig
from prod.quant.oof import oof_prediction_frame
from prod.quant.validation import score_distribution
from prod.tech.config import DATA_DIR, IEX_DIR, PSP_DIR, WEATHER_DIR
from prod.tech.data_feeds import load_iex_bundle, load_psp_weighted_weather

FREQ = "quarterly"
OUT = DATA_DIR / "datasets" / "week_ahead_cfm_oof.parquet"
_orig_iter_folds = WF.iter_folds


def embargoed_iter_folds(k: int):
    def _f(dates, freq, *, start_date, min_train_rows=180):
        out = []
        d_ord = np.array([d.toordinal() for d in dates], dtype=np.float64)
        for fold, tr, te in _orig_iter_folds(dates, freq, start_date=start_date, min_train_rows=min_train_rows):
            tr = tr & (d_ord + k < fold.start.toordinal())  # target window must end before the test period
            if tr.sum() >= min_train_rows:
                out.append((fold, tr, te))
        return out
    return _f


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, nargs="*", default=list(range(1, 8)))
    ap.add_argument("--freq", default=FREQ, choices=["monthly", "quarterly"])
    args = ap.parse_args()
    freq = args.freq
    out = OUT if freq == "quarterly" else OUT.with_name(f"week_ahead_cfm_{freq}_k{''.join(map(str, args.k))}_oof.parquet")
    t0 = time.time()
    cfg = DeltaDAMConfig()
    iex = load_iex_bundle(IEX_DIR)
    feats, feat_cols, cal_cols = build_feature_table(iex, load_psp_weighted_weather(WEATHER_DIR, PSP_DIR), require_target=False)
    week = build_week()
    win_cols = [c for c in WIN if c != "k"]
    frames, summaries = [], []
    for k in args.k:
        wk = week.filter((pl.col("k") == float(k)) & pl.col("y").is_not_null()).select("date", pl.col("y").alias("target_k"), *win_cols)
        df = (feats.drop("target_delta_dam", strict=False).join(wk, on="date", how="inner")
              .with_columns(pl.col("target_k").alias("target_delta_dam"), *[pl.col(c).fill_null(0.0).fill_nan(0.0) for c in win_cols])
              .sort("date"))
        cols = FEATURE_COLS_53 + win_cols
        WF.iter_folds = embargoed_iter_folds(k)
        try:
            s1 = WF.run_stage1_oof(df, cols, cal_cols, cfg, freq=freq)
            print(f"[k={k}] Stage-1 done ({df.height} rows) [{time.time() - t0:.0f}s]", flush=True)
            wf = WF.run_stage2_oof(s1, cfg, freq=freq)
        finally:
            WF.iter_folds = _orig_iter_folds
        summ, _ = score_distribution(f"k={k}", wf["S_mix"], wf["y_true"], wf["y_cal"], wf["dates"])
        oof = oof_prediction_frame(wf).with_columns(pl.lit(k).alias("k"))
        frames.append(oof)
        summaries.append({"k": k, **{m: summ[m] for m in ("n", "r2", "dir", "mae", "rmse", "crps", "c50", "c80", "ks_p")}})
        print(f"[k={k}] done: MAE ₹{summ['mae']} R2 {summ['r2']} CRPS {summ['crps']} [{time.time() - t0:.0f}s]", flush=True)
        pl.concat(frames).write_parquet(out)
    print(f"\n=== Week-ahead CFM, {freq} walk-forward (OOF 2024-01 ->) ===")
    with pl.Config(tbl_rows=10, tbl_width_chars=200):
        print(pl.DataFrame(summaries))
    print(f"saved {out} [{time.time() - t0:.0f}s]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
