"""Training Job 4: Rebuild walk-forward OOF ΔDAM predictions for the dashboard scatter.

Runs the same Stage-1 -> Stage-2B walk-forward as `train_and_eval` (no MCX backtest, no model save) and writes:
  - data/mcx/oof_predictions_<freq>.parquet  (monthly folds by default; date, y_true, mu, sd, p_win, quantiles)
  - prod/dashboard/oof_scatter.json           (committed; served by the dashboard on Hetzner)

Usage:
  uv run python -m prod.jobs.training.build_oof_scatter --use-cached-s1
  uv run python -m prod.jobs.training.build_oof_scatter            # recompute Stage-1 OOF too (slow)
"""

from __future__ import annotations

import argparse
import time

import polars as pl

from prod.quant.features import build_feature_table
from prod.quant.models import DeltaDAMConfig
from prod.quant.oof import oof_prediction_frame, write_oof_outputs
from prod.quant.walkforward import run_stage1_oof, run_stage2_oof
from prod.tech.config import IEX_DIR, MCX_CACHE_DIR, PSP_DIR, WEATHER_DIR
from prod.tech.data_feeds import load_iex_bundle, load_psp_weighted_weather


def main() -> int:
    ap = argparse.ArgumentParser(description="Rebuild walk-forward OOF predictions + dashboard scatter JSON")
    ap.add_argument("--freq", choices=["weekly", "monthly", "quarterly"], default="monthly")
    ap.add_argument("--use-cached-s1", action="store_true", help="Reuse data/mcx/stage1_oof_<freq>.parquet")
    args = ap.parse_args()

    t0 = time.time()
    cfg = DeltaDAMConfig()
    s1_cache = MCX_CACHE_DIR / f"stage1_oof_{args.freq}.parquet"
    if args.use_cached_s1 and s1_cache.exists():
        s1 = pl.read_parquet(s1_cache).sort("date")
        print(f"Loaded cached Stage-1 OOF: {s1_cache} ({s1.height} rows, -> {s1['date'].max()})", flush=True)
    else:
        iex = load_iex_bundle(IEX_DIR)
        wx = load_psp_weighted_weather(WEATHER_DIR, PSP_DIR)
        df, feat_cols, cal_cols = build_feature_table(iex, wx, require_target=True)
        s1 = run_stage1_oof(df, feat_cols, cal_cols, cfg, freq=args.freq)
        s1_cache.parent.mkdir(parents=True, exist_ok=True)
        s1.write_parquet(s1_cache)
        print(f"Saved Stage-1 OOF -> {s1_cache} ({s1.height} rows) [{time.time()-t0:.1f}s]", flush=True)

    oof = oof_prediction_frame(run_stage2_oof(s1, cfg, freq=args.freq))
    pq_path, sc_path = write_oof_outputs(oof, args.freq)
    print(f"Saved {oof.height} OOF days ({oof['date'].min()} -> {oof['date'].max()}) -> {pq_path}, {sc_path} [{time.time()-t0:.1f}s]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
