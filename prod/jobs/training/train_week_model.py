"""Training Job: month-aligned WeekPulse model (7-day DAM VWAP), run on the 1st of each month.

Same DeltaDAMCFM architecture as MorningPulse; target = VWAP(t+1..t+7) - DAM_t, inputs = MorningPulse's 53 features
+ 11 week-window features (prod.quant.week_features). A row dated d is used only once DAM(d+7) is published before
the cutoff (horizon_days=7). Artifacts: prod_models/week_pulse_monthly_<YYYY-MM>.pkl and week_pulse_latest.pkl
(MorningPulse's latest.pkl is never touched).

Usage:
  uv run python -m prod.jobs.training.train_week_model                       # current month
  uv run python -m prod.jobs.training.train_week_model --use-cached-s1 --month 2026-12
  uv run python -m prod.jobs.training.train_week_model --oof --seed-history  # + walk-forward OOF and WeekGap |S| history
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time

import polars as pl

from prod.quant.features import build_feature_table
from prod.quant.models import DeltaDAMConfig
from prod.quant.monthly_model import month_start, save_month_model, train_month_aligned_model
from prod.quant.oof import oof_prediction_frame
from prod.quant.walkforward import run_stage1_oof, run_stage2_oof
from prod.quant.week_features import WEEK_K, build_week_table, join_week_features, week_feature_cols
from prod.tech.config import IEX_DIR, MCX_CACHE_DIR, PSP_DIR, WEATHER_DIR
from prod.tech.data_feeds import load_iex_bundle, load_psp_weighted_weather
from prod.tech.wg_runner import WG_LATEST_NAME, WG_MODEL_PREFIX, WG_OOF_PATH, seed_gap_history

S1_CACHE = MCX_CACHE_DIR / "stage1_oof_week_monthly.parquet"


def build_week_training_frame() -> tuple[pl.DataFrame, list[str], list[str]]:
    iex = load_iex_bundle(IEX_DIR)
    feats, feat_cols, cal_cols = build_feature_table(iex, load_psp_weighted_weather(WEATHER_DIR, PSP_DIR), require_target=False)
    df = join_week_features(feats, build_week_table(iex, k=WEEK_K)).filter(pl.col("target_week").is_not_null())
    return df, week_feature_cols(feat_cols), cal_cols


def main() -> int:
    ap = argparse.ArgumentParser(description="Train month-aligned WeekPulse model(s)")
    ap.add_argument("--month", action="append", default=None, help="YYYY-MM (repeatable; default: current month)")
    ap.add_argument("--use-cached-s1", action="store_true", help=f"Reuse {S1_CACHE.name}")
    ap.add_argument("--no-set-latest", action="store_true", help="Do not repoint week_pulse_latest.pkl")
    ap.add_argument("--oof", action="store_true", help="Also run the Stage-2 walk-forward and save OOF predictions")
    ap.add_argument("--seed-history", action="store_true", help="Seed the WeekGap |S| history from the OOF (needs --oof or a saved OOF)")
    args = ap.parse_args()

    months = sorted({dt.date.fromisoformat(f"{m}-01") for m in (args.month or [month_start(dt.date.today()).isoformat()[:7]])})
    t0 = time.time()
    cfg = DeltaDAMConfig()
    df, cols, cal_cols = build_week_training_frame()
    print(f"WeekPulse frame: {df.height} days, {len(cols)} inputs, -> {df['date'].max()}", flush=True)

    if args.use_cached_s1 and S1_CACHE.exists():
        s1 = pl.read_parquet(S1_CACHE).sort("date")
        print(f"Loaded cached Stage-1 OOF: {S1_CACHE} (-> {s1['date'].max()})", flush=True)
    else:
        s1 = run_stage1_oof(df, cols, cal_cols, cfg, freq="monthly", horizon_days=WEEK_K)
        S1_CACHE.parent.mkdir(parents=True, exist_ok=True)
        s1.write_parquet(S1_CACHE)
        print(f"Saved Stage-1 OOF -> {S1_CACHE} (-> {s1['date'].max()}) [{time.time() - t0:.1f}s]", flush=True)

    if args.oof:
        wf = run_stage2_oof(s1, cfg, freq="monthly", horizon_days=WEEK_K)
        oof = oof_prediction_frame(wf)
        oof.write_parquet(WG_OOF_PATH)
        mae = (oof["y_true"] - oof["mu"]).abs().mean()
        print(f"Saved WeekPulse OOF -> {WG_OOF_PATH} ({oof.height} days, MAE ₹{mae:.1f}) [{time.time() - t0:.1f}s]", flush=True)
    if args.seed_history:
        print(json.dumps(seed_gap_history(), indent=2), flush=True)

    for m in months:
        model = train_month_aligned_model(df, s1, cols, cfg, m, horizon_days=WEEK_K)
        model.meta["feature_cols"] = cols
        model.meta["target"] = f"VWAP(t+1..t+{WEEK_K}) - DAM_t"
        path = save_month_model(model, m, set_latest=(not args.no_set_latest and m == months[-1]),
                                prefix=WG_MODEL_PREFIX, latest_name=WG_LATEST_NAME)
        meta = {k: v for k, v in model.meta.items() if k != "feature_cols"}
        print(f"Saved {path.name} {json.dumps(meta)} [{time.time() - t0:.1f}s]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
