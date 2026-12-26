"""Ablation: do renewable-supply forecasts (solar radiation / wind at the RE parks) improve DeltaDAMCFM / MorningPulse?

Same harness as coal_feature_ablation.py: full monthly walk-forward (Stage-1 XGB+MLP OOF -> Stage-2 Raw + Rank-Gauss
CFM) on identical rows, folds and seeds, baseline 53 features vs 53 + RE features; proper scores, Diebold-Mariano on
per-day CRPS, and the production MorningPulse backtest (|mu|*P(win) >= 190, 1 lot, real bid/ask).

RE features for trade date t (target DAM(t+1) - DAM(t)), from Open-Meteo previous-runs archived forecasts (zero
lookahead: previous_day1 on row t+1 was issued on day t, as for the production weather inputs). Daily-mean shortwave
radiation (W/m2, includes cloud/fog) and 10 m wind (km/h), averaged over the parks:
  df_solar_d1    solar(t+1, issued t) - solar(t, issued t-1)      tomorrow's solar vs today's
  solar_rev13    solar(t+1, issued t) - solar(t+1, issued t-2)    cloud/fog surprise in the newest run
  df_rewind_d1   wind(t+1) - wind(t) at the wind parks
  rewind_rev13   wind revision d1 - d3 for t+1
History starts 2024-01-19 (earlier rows are 0 = no information, as in the coal test).

  uv run python -m analysis.scripts.re_feature_ablation [--use-cached]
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

OUT_DIR = MCX_CACHE_DIR / "ablation_re"
SOLAR_HUBS = ["bhadla_solar", "fatehgarh", "khavda_hybrid", "rewa_solar", "pavagada_solar"]
WIND_HUBS = ["khavda_hybrid", "muppandal_wind"]
RE_COLS = ["df_solar_d1", "solar_rev13", "df_rewind_d1", "rewind_rev13"]


def re_features() -> pl.DataFrame:
    raw = pl.read_parquet(WEATHER_DIR / "open_meteo_archived_forecasts" / "rldc_prevruns_daily.parquet")
    sol = raw.filter(pl.col("hub").is_in(SOLAR_HUBS)).group_by("date").agg(
        pl.col("sw_fcst_d1").mean().alias("s1"), pl.col("sw_fcst_d3").mean().alias("s3"))
    wnd = raw.filter(pl.col("hub").is_in(WIND_HUBS)).group_by("date").agg(
        pl.col("wind10m_fcst_d1").mean().alias("w1"), pl.col("wind10m_fcst_d3").mean().alias("w3"))
    nat = sol.join(wnd, on="date", how="full", coalesce=True).sort("date").upsample("date", every="1d")
    return nat.select(
        "date",
        (pl.col("s1").shift(-1) - pl.col("s1")).alias("df_solar_d1"),
        (pl.col("s1").shift(-1) - pl.col("s3").shift(-1)).alias("solar_rev13"),
        (pl.col("w1").shift(-1) - pl.col("w1")).alias("df_rewind_d1"),
        (pl.col("w1").shift(-1) - pl.col("w3").shift(-1)).alias("rewind_rev13"),
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--use-cached", action="store_true", help="Reuse Stage-1 OOF parquets from a previous run")
    args = ap.parse_args()
    t0 = time.time()
    cfg = DeltaDAMConfig()
    iex = load_iex_bundle(IEX_DIR)
    wx = load_psp_weighted_weather(WEATHER_DIR, PSP_DIR)
    df, feat_cols, cal_cols = build_feature_table(iex, wx, require_target=True)
    df = df.join(re_features(), on="date", how="left")
    cov = df.filter(pl.col("df_solar_d1").is_not_null())
    print(f"rows={df.height} | RE coverage {cov.height} ({cov['date'].min()} -> {cov['date'].max()})", flush=True)
    print("corr with target ΔDAM (rows with data):",
          {c: round(float(np.corrcoef(cov[c].fill_null(0).to_numpy(), cov["target_delta_dam"].to_numpy())[0, 1]), 3) for c in RE_COLS}, flush=True)
    df = df.with_columns([pl.col(c).fill_null(0.0).fill_nan(0.0) for c in RE_COLS])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    variants = {"baseline_53": feat_cols, f"re_{len(feat_cols) + len(RE_COLS)}": feat_cols + RE_COLS}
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
    print(f"\nDiebold-Mariano CRPS (RE - baseline): diff={mu_d:+.3f} ₹/MWh, t={t_d:+.2f}, p={p_d:.4f}  (negative = RE better)")
    for yr in sorted({x.year for x in common}):
        m = np.array([x.year == yr for x in common])
        print(f"  {yr}: n={int(m.sum())} CRPS base={vecs[base]['crps'][sb][m].mean():.1f} RE={vecs[new]['crps'][sn][m].mean():.1f}")
    print("\n=== BACKTEST (MorningPulse |mu|*P>=190, 1 lot, real bid/ask) ===")
    for n in variants:
        print(n, json.dumps(results[n]["bt"]))
    (OUT_DIR / "summary.json").write_text(json.dumps({**results, "dm_crps": {"diff": mu_d, "t": t_d, "p": p_d}}, indent=2, default=str))
    print(f"\nDone in {time.time() - t0:.0f}s -> {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
