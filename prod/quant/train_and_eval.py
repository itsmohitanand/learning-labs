"""Simple end-to-end CLI: walk-forward train, validate, backtest & save DeltaDAMModel.

Usage:
  uv run python -m prod.quant.train_and_eval --save-model
  uv run python -m prod.quant.train_and_eval --freq weekly --save-model
  uv run python -m prod.quant.train_and_eval --freq monthly --use-cached-s1 --save-model
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time

import numpy as np
import polars as pl

from prod.quant.backtest import run_backtest
from prod.quant.models import DeltaDAMConfig
from prod.quant.features import build_feature_table
from prod.quant.execution_strategy import MorningPulseConfig, MorningPulseStrategy
from prod.quant.monthly_model import month_start, save_month_model, train_month_aligned_model
from prod.quant.oof import oof_prediction_frame, write_oof_outputs
from prod.quant.validation import newey_west_dm, score_distribution
from prod.quant.walkforward import run_stage1_oof, run_stage2_oof
from prod.tech.config import IEX_DIR, MCX_CACHE_DIR, PSP_DIR, TICK_DIR, WEATHER_DIR
from prod.tech.data_feeds import compute_monthly_ddr_map, load_iex_bundle, load_mcx_rank1_panel, load_psp_weighted_weather


def main() -> int:
    ap = argparse.ArgumentParser(description="End-to-end walk-forward train & eval for MorningPulse")
    ap.add_argument("--freq", choices=["weekly", "monthly", "quarterly"], default="monthly", help="Calendar fold frequency (default: monthly)")
    ap.add_argument("--use-cached-s1", action="store_true", help="Reuse cached Stage-1 OOF parquet for this fold freq")
    ap.add_argument("--save-model", action="store_true", help="Fit DeltaDAMModel on full history and save latest.pkl")
    args = ap.parse_args()

    t0 = time.time()
    cfg = DeltaDAMConfig()
    iex = load_iex_bundle(IEX_DIR)
    wx = load_psp_weighted_weather(WEATHER_DIR, PSP_DIR)
    df, feat_cols, cal_cols = build_feature_table(iex, wx, require_target=True)
    print(f"Loaded {df.height} rows x {len(feat_cols)} features | walk-forward freq={args.freq}", flush=True)

    s1_cache = MCX_CACHE_DIR / f"stage1_oof_{args.freq}.parquet"
    if args.use_cached_s1 and s1_cache.exists():
        s1 = pl.read_parquet(s1_cache).sort("date")
        print(f"Loaded cached Stage-1 OOF: {s1_cache} ({s1.height} rows)", flush=True)
    else:
        s1 = run_stage1_oof(df, feat_cols, cal_cols, cfg, freq=args.freq)
        s1_cache.parent.mkdir(parents=True, exist_ok=True)
        s1.write_parquet(s1_cache)
        print(f"Saved Stage-1 OOF -> {s1_cache} [{time.time()-t0:.1f}s]", flush=True)

    wf = run_stage2_oof(s1, cfg, freq=args.freq)

    S_mix = np.concatenate([wf["S_raw"], wf["S_rg"]], axis=1)
    print(f"\n=== PROPER SCORING & CALIBRATION ({args.freq}, n={len(wf['y_true'])}) ===")
    s_raw, v_raw = score_distribution("DeltaDAM_RawCFM", wf["S_raw"], wf["y_true"], wf["y_cal"], wf["dates"])
    s_rg, v_rg = score_distribution("DeltaDAM_RankGaussCFM", wf["S_rg"], wf["y_true"], wf["y_cal"], wf["dates"])
    s_mix, _ = score_distribution("DeltaDAMCFM (50/50)", S_mix, wf["y_true"], wf["y_cal"], wf["dates"])
    for row in (s_raw, s_rg, s_mix):
        print(json.dumps(row))
    mu_d, t_d, p_d = newey_west_dm(v_raw["crps"] - v_rg["crps"], lag=5)
    print(f"Diebold-Mariano CRPS (Raw - RankGauss): diff={mu_d:+.4f}, t={t_d:+.2f}, p={p_d:.4f}")

    oof = oof_prediction_frame(wf)
    pq_path, sc_path = write_oof_outputs(oof, args.freq)
    print(f"Saved OOF predictions -> {pq_path} & dashboard scatter -> {sc_path} ({oof.height} days)")
    pred_df = oof.select("date", "mu", "sd", "p_win")
    mcx_panel = load_mcx_rank1_panel(TICK_DIR)
    ddr_map = compute_monthly_ddr_map(iex["dam_daily"])

    print(f"\n=== MCX ELECDMBL BACKTEST (MorningPulse on DeltaDAMCFM 50/50, freq={args.freq}, Expiry->DDR) ===")
    for mode, thr, min_mu in [
        ("mu_times_p", 190.0, 0.0),
        ("sqrt_sigma", 11.5, 0.0),
        ("p_floor", 0.70, 250.0),
        ("p_floor", 0.75, 250.0),
    ]:
        strat = MorningPulseStrategy(MorningPulseConfig(rule_mode=mode, threshold=thr, min_abs_mu=min_mu))
        res = run_backtest(mcx_panel, pred_df, strat, ddr_map=ddr_map)
        print(json.dumps({k: v for k, v in res.items() if k != "trades"}))

    if args.save_model:
        if args.freq != "monthly":
            raise SystemExit("--save-model needs --freq monthly: production models are month-aligned (see prod/quant/monthly_model.py)")
        month = month_start(dt.date.today())
        model = train_month_aligned_model(df, s1, feat_cols, cfg, month)
        out_pkl = save_month_model(model, month)
        print(f"\nSaved month-aligned production model -> {out_pkl} (latest.pkl -> it) {json.dumps(model.meta)}")

    print(f"Done in {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
