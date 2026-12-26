"""Ablation: do CEA coal/lignite/nuclear outages improve DeltaDAMCFM / MorningPulse?

Same harness as coal_feature_ablation.py: full monthly walk-forward (Stage-1 XGB+MLP OOF -> Stage-2 Raw + Rank-Gauss
CFM) on identical rows, folds and seeds, baseline 53 features vs 53 + RE features; proper scores, Diebold-Mariano on
per-day CRPS, and the production MorningPulse backtest (|mu|*P(win) >= 190, 1 lot, real bid/ask).

Outage features for trade date t from the newest CEA Daily Outage Report published by 09:30 IST on t (in practice the
report for t-2, online on t-1 afternoon; prod/tech/outages.py): forced MW, planned MW, day change of forced MW,
7-report change of planned+forced, units on economic shutdown (RSD/low schedule), fresh forced trips of the report day.

  uv run python -m analysis.scripts.outage_feature_ablation [--use-cached]
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import polars as pl

from prod.quant.backtest import run_backtest
from prod.quant.execution_strategy import MorningPulseConfig, MorningPulseStrategy
from prod.quant.features import build_feature_table
from prod.quant.models import DeltaDAMConfig
from prod.quant.oof import oof_prediction_frame
from prod.quant.validation import newey_west_dm, score_distribution
from prod.quant.walkforward import run_stage1_oof, run_stage2_oof
from prod.tech.config import IEX_DIR, MCX_CACHE_DIR, PSP_DIR, TICK_DIR, WEATHER_DIR
from prod.tech.data_feeds import compute_monthly_ddr_map, load_iex_bundle, load_mcx_rank1_panel, load_psp_weighted_weather

OUT_DIR = MCX_CACHE_DIR / "ablation_outage"
from prod.tech.outages import OUTAGE_FEATURE_COLS as RE_COLS  # noqa: E402  (same variable name as the RE harness)
from prod.tech.outages import outage_features  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--use-cached", action="store_true", help="Reuse Stage-1 OOF parquets from a previous run")
    args = ap.parse_args()
    t0 = time.time()
    cfg = DeltaDAMConfig()
    iex = load_iex_bundle(IEX_DIR)
    wx = load_psp_weighted_weather(WEATHER_DIR, PSP_DIR)
    df, feat_cols, cal_cols = build_feature_table(iex, wx, require_target=True)
    feats = outage_features(df["date"])
    print("report age at the 09:30 cutoff (days):", feats["outage_report_age_days"].describe().select("statistic", "value").rows(), flush=True)
    df = df.join(feats.select("date", *RE_COLS), on="date", how="left")
    cov = df.filter(pl.col("out_forced_mw").is_not_null())
    print(f"rows={df.height} | outage coverage {cov.height} ({cov['date'].min()} -> {cov['date'].max()})", flush=True)
    print("corr with target ΔDAM (rows with data):",
          {c: round(float(np.corrcoef(cov[c].fill_null(0).to_numpy(), cov["target_delta_dam"].to_numpy())[0, 1]), 3) for c in RE_COLS}, flush=True)
    df = df.sort("date").with_columns([pl.col(c).forward_fill().fill_null(0.0).fill_nan(0.0) for c in RE_COLS])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    variants = {"baseline_53": feat_cols, f"outage_{len(feat_cols) + len(RE_COLS)}": feat_cols + RE_COLS}
    results, vecs, preds = {}, {}, {}
    mcx_panel = load_mcx_rank1_panel(TICK_DIR)
    ddr_map = compute_monthly_ddr_map(iex["dam_daily"])
    for name, cols in variants.items():
        p = OUT_DIR / f"stage1_{name}.parquet"
        if args.use_cached and p.exists():
            s1 = pl.read_parquet(p)
        else:
            s1 = run_stage1_oof(df, cols, cal_cols, cfg, freq="monthly")
            s1.write_parquet(p)
        print(f"[{name}] Stage-1 done [{time.time() - t0:.0f}s]", flush=True)
        wf = run_stage2_oof(s1, cfg, freq="monthly")
        summ, v = score_distribution(name, wf["S_mix"], wf["y_true"], wf["y_cal"], wf["dates"])
        oof = oof_prediction_frame(wf)
        oof.write_parquet(OUT_DIR / f"oof_{name}.parquet")
        bt = run_backtest(mcx_panel, oof.select("date", "mu", "sd", "p_win"),
                          MorningPulseStrategy(MorningPulseConfig(rule_mode="mu_times_p", threshold=190.0)), ddr_map=ddr_map)
        summ["bt"] = {k: v2 for k, v2 in bt.items() if k != "trades"}
        results[name], vecs[name], preds[name] = summ, v, oof
        print(f"[{name}] done [{time.time() - t0:.0f}s]", flush=True)

    base, new = list(variants)
    print("\n=== SCORES (monthly walk-forward OOF, DeltaDAMCFM 50/50) ===")
    keys = ["n", "r2", "r2_res", "r2_26", "r2_res_wk", "dir", "dir_wk", "ic", "rmse", "mae", "crps", "nll", "brier", "c50", "c80", "ks_p"]
    print(f"{'metric':<10}{base:>14}{new:>14}")
    for k in keys:
        print(f"{k:<10}{results[base][k]:>14}{results[new][k]:>14}")
    db, dn = preds[base]["date"].to_list(), preds[new]["date"].to_list()
    common = sorted(set(db) & set(dn))
    ib, inn = {x: i for i, x in enumerate(db)}, {x: i for i, x in enumerate(dn)}
    sb, sn = np.array([ib[x] for x in common]), np.array([inn[x] for x in common])
    d = vecs[new]["crps"][sn] - vecs[base]["crps"][sb]
    mu_d, t_d, p_d = newey_west_dm(d, lag=5)
    print(f"\nDiebold-Mariano CRPS (outage - baseline): diff={mu_d:+.3f} ₹/MWh, t={t_d:+.2f}, p={p_d:.4f}  (negative = outage better)")
    for yr in sorted({x.year for x in common}):
        m = np.array([x.year == yr for x in common])
        print(f"  {yr}: n={int(m.sum())} CRPS base={vecs[base]['crps'][sb][m].mean():.1f} outage={vecs[new]['crps'][sn][m].mean():.1f}")
    print("\n=== BACKTEST (MorningPulse |mu|*P>=190, 1 lot, real bid/ask) ===")
    for n in variants:
        print(n, json.dumps(results[n]["bt"]))
    (OUT_DIR / "summary.json").write_text(json.dumps({**results, "dm_crps": {"diff": mu_d, "t": t_d, "p": p_d}}, indent=2, default=str))
    print(f"\nDone in {time.time() - t0:.0f}s -> {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
