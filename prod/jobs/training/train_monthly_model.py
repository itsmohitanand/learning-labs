"""Training Job: month-aligned MorningPulse model (run on the 1st of each month).

Fits DeltaDAMCFM on all days before the 1st of the target month (= the monthly walk-forward fold's
training window), saves prod_models/morning_pulse_monthly_<YYYY-MM>.pkl and points latest.pkl at the newest.

Usage:
  uv run python -m prod.jobs.training.train_monthly_model --use-cached-s1                 # current month
  uv run python -m prod.jobs.training.train_monthly_model --month 2026-11 --month 2026-12  # several months
  bash prod/deploy/push_model.sh                                                          # ship to Hetzner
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
from prod.quant.walkforward import run_stage1_oof
from prod.tech.config import IEX_DIR, MCX_CACHE_DIR, PSP_DIR, WEATHER_DIR
from prod.tech.data_feeds import load_iex_bundle, load_psp_weighted_weather


def main() -> int:
    ap = argparse.ArgumentParser(description="Train month-aligned MorningPulse model(s)")
    ap.add_argument("--month", action="append", default=None, help="YYYY-MM (repeatable; default: current month)")
    ap.add_argument("--use-cached-s1", action="store_true", help="Reuse data/mcx/stage1_oof_monthly.parquet")
    ap.add_argument("--no-set-latest", action="store_true", help="Do not repoint prod_models/latest.pkl")
    args = ap.parse_args()

    months = sorted({dt.date.fromisoformat(f"{m}-01") for m in (args.month or [month_start(dt.date.today()).isoformat()[:7]])})
    t0 = time.time()
    cfg = DeltaDAMConfig()
    iex = load_iex_bundle(IEX_DIR)
    wx = load_psp_weighted_weather(WEATHER_DIR, PSP_DIR)
    df, feat_cols, cal_cols = build_feature_table(iex, wx, require_target=True)

    s1_cache = MCX_CACHE_DIR / "stage1_oof_monthly.parquet"
    if args.use_cached_s1 and s1_cache.exists():
        s1 = pl.read_parquet(s1_cache).sort("date")
        print(f"Loaded cached Stage-1 OOF: {s1_cache} (-> {s1['date'].max()})", flush=True)
    else:
        s1 = run_stage1_oof(df, feat_cols, cal_cols, cfg, freq="monthly")
        s1_cache.parent.mkdir(parents=True, exist_ok=True)
        s1.write_parquet(s1_cache)
        print(f"Saved Stage-1 OOF -> {s1_cache} (-> {s1['date'].max()}) [{time.time()-t0:.1f}s]", flush=True)

    for m in months:
        model = train_month_aligned_model(df, s1, feat_cols, cfg, m)
        path = save_month_model(model, m, set_latest=(not args.no_set_latest and m == months[-1]))
        print(f"Saved {path.name} {json.dumps(model.meta)} [{time.time()-t0:.1f}s]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
