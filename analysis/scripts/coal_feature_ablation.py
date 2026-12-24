"""Ablation: does CEA coal stock (18:00 IST snapshot of t-1) improve DeltaDAMCFM / MorningPulse?

Runs the full monthly walk-forward (Stage-1 XGB+MLP OOF -> Stage-2 Raw + Rank-Gauss CFM) twice on identical
rows, folds and seeds: baseline 53 features vs 53 + coal features. Prints proper scores, a Diebold-Mariano
HAC test on per-day CRPS, and the production MorningPulse backtest (|mu|*P(win) >= 190) for both.

  uv run python -m analysis.scripts.coal_feature_ablation [--use-cached] [--features v2]

--features v2 tests two de-seasonalised / demand-normalised coal inputs instead of the 6 raw ones:
  coal_cover_actual  stock / mean actual consumption over the last 7 reports (days left at the real burn rate)
  coal_cover_yoy     days-of-cover minus its value ~1 year earlier (removes the seasonal build/draw cycle)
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
from prod.tech.coal_stock import COAL_FEATURE_COLS, DAILY_PATH, SNAPSHOT_TIME, coal_features
from prod.tech.config import IEX_DIR, MCX_CACHE_DIR, PSP_DIR, TICK_DIR, WEATHER_DIR
from prod.tech.data_feeds import compute_monthly_ddr_map, load_iex_bundle, load_mcx_rank1_panel, load_psp_weighted_weather

OUT_DIR = MCX_CACHE_DIR / "ablation_coal"
V2_COLS = ["coal_cover_actual", "coal_cover_yoy"]


def coal_features_v2(dates: pl.Series) -> pl.DataFrame:
    """V2 coal inputs per trade date t from the newest report published by 18:00 IST on t-1 (zero lookahead)."""
    rep = (
        pl.read_parquet(DAILY_PATH).filter(pl.col("published_ist").is_not_null()).sort("report_date")
        .with_columns((pl.col("stock_kt") / pl.col("consumption_kt").rolling_mean(7)).alias("coal_cover_actual"),
                      (pl.col("stock_kt") / pl.col("daily_req_kt")).alias("cover"))
    )
    year_ago = rep.select((pl.col("report_date") + pl.duration(days=364)).alias("report_date"), pl.col("cover").alias("cover_ly")).sort("report_date")
    rep = (rep.join_asof(year_ago, on="report_date", strategy="backward", tolerance="4d")
           .with_columns((pl.col("cover") - pl.col("cover_ly")).alias("coal_cover_yoy"))
           .sort("published_ist").with_columns(pl.col("report_date").cum_max().alias("_newest"))
           .filter(pl.col("report_date") == pl.col("_newest")).select("published_ist", *V2_COLS))
    d = pl.DataFrame({"date": dates.cast(pl.Date)}).with_columns(
        (pl.col("date").cast(pl.Datetime("us")) - pl.duration(days=1) + pl.duration(hours=SNAPSHOT_TIME.hour, minutes=SNAPSHOT_TIME.minute)).alias("cutoff")
    ).sort("cutoff")
    return d.join_asof(rep, left_on="cutoff", right_on="published_ist", strategy="backward").drop("cutoff", "published_ist").sort("date")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--use-cached", action="store_true", help="Reuse Stage-1 OOF parquets from a previous run")
    ap.add_argument("--features", choices=["v1", "v2"], default="v1", help="v1: 6 raw coal inputs, v2: actual-burn cover + YoY cover")
    args = ap.parse_args()
    t0 = time.time()
    cfg = DeltaDAMConfig()
    iex = load_iex_bundle(IEX_DIR)
    wx = load_psp_weighted_weather(WEATHER_DIR, PSP_DIR)
    df, feat_cols, cal_cols = build_feature_table(iex, wx, require_target=True)

    if args.features == "v2":
        ccols = V2_COLS
        coal = coal_features_v2(df["date"])
        print(f"rows={df.height} | v2 coverage: " + ", ".join(f"{c} {coal[c].drop_nulls().len()}" for c in ccols), flush=True)
    else:
        ccols = COAL_FEATURE_COLS
        coal = coal_features(df["date"])
        cov = coal.filter(pl.col("coal_days_cover").is_not_null())
        print(f"rows={df.height} | coal coverage {cov.height}/{coal.height} ({cov['date'].min()} -> {cov['date'].max()}), "
              f"report age at cutoff: median {coal['coal_report_age_days'].median()}d, max {coal['coal_report_age_days'].max()}d", flush=True)
    df = df.join(coal.select("date", *ccols), on="date", how="left").with_columns(
        [pl.col(c).forward_fill().fill_null(0.0).fill_nan(0.0) for c in ccols]
    )
    print("corr(coal feature, target ΔDAM):", {c: round(float(np.corrcoef(df[c].to_numpy(), df["target_delta_dam"].to_numpy())[0, 1]), 3) for c in ccols}, flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = "coalv2" if args.features == "v2" else "coal"
    variants = {"baseline_53": feat_cols, f"{tag}_{len(feat_cols) + len(ccols)}": feat_cols + ccols}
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

    base, coal_n = list(variants)
    print("\n=== SCORES (monthly walk-forward OOF, DeltaDAMCFM 50/50) ===")
    keys = ["n", "r2", "r2_res", "r2_26", "r2_res_wk", "dir", "dir_wk", "ic", "rmse", "mae", "crps", "nll", "brier", "c50", "c80", "ks_p"]
    print(f"{'metric':<10}{base:>14}{coal_n:>14}")
    for k in keys:
        print(f"{k:<10}{results[base][k]:>14}{results[coal_n][k]:>14}")
    # pair on common dates (a cached run can be a day shorter than a fresh one)
    db, dc = preds[base]["date"].to_list(), preds[coal_n]["date"].to_list()
    common = sorted(set(db) & set(dc))
    ib, ic = {x: i for i, x in enumerate(db)}, {x: i for i, x in enumerate(dc)}
    sel_b, sel_c = np.array([ib[x] for x in common]), np.array([ic[x] for x in common])
    vecs[base]["crps"], vecs[coal_n]["crps"] = vecs[base]["crps"][sel_b], vecs[coal_n]["crps"][sel_c]
    preds[base] = preds[base][sel_b.tolist()]
    d = vecs[coal_n]["crps"] - vecs[base]["crps"]
    mu_d, t_d, p_d = newey_west_dm(d, lag=5)
    print(f"\nDiebold-Mariano CRPS (coal - baseline): diff={mu_d:+.3f} ₹/MWh, t={t_d:+.2f}, p={p_d:.4f}  (negative = coal better)")
    dates = preds[base]["date"].to_list()
    for yr in sorted({x.year for x in dates}):
        m = np.array([x.year == yr for x in dates])
        print(f"  {yr}: n={int(m.sum())} CRPS base={vecs[base]['crps'][m].mean():.1f} coal={vecs[coal_n]['crps'][m].mean():.1f}")
    print("\n=== BACKTEST (MorningPulse |mu|*P>=190, 1 lot, real bid/ask) ===")
    for n in variants:
        print(n, json.dumps(results[n]["bt"]))
    (OUT_DIR / "summary.json").write_text(json.dumps({**results, "dm_crps": {"diff": mu_d, "t": t_d, "p": p_d}}, indent=2, default=str))
    print(f"\nDone in {time.time() - t0:.0f}s -> {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
