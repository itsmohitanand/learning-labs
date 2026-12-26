"""Ablation: does a cold-spell / heat-spell input (forecast degree days for t+1 vs the trailing 14 days) help MorningPulse?

hdd_anom_14d = HDD18(t+1 forecast) - mean HDD18(t-13..t), cdd_anom_14d likewise for CDD24 (load-weighted national,
Open-Meteo previous-runs, issued on t). Picked after fundamentals_worth_it showed hdd_anom_14d correlates with MP's
residual in 2024/25/26 (+0.12/+0.08/+0.17), so a gain here is partly in-sample selection.
Baseline Stage-1 is reused from data/mcx/ablation_re (same model and data).

  uv run python -m analysis.scripts.coldspell_feature_ablation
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

OUT_DIR = MCX_CACHE_DIR / "ablation_coldspell"
BASE_S1 = MCX_CACHE_DIR / "ablation_re" / "stage1_baseline_53.parquet"
from analysis.scripts.fundamentals_worth_it import weather_feats  # noqa: E402

NEW = {"cold_54": ["hdd_anom_14d"], "heat_54": ["cdd_anom_14d"], "coldheat_55": ["hdd_anom_14d", "cdd_anom_14d"]}
RE_COLS = ["hdd_anom_14d", "cdd_anom_14d"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--use-cached", action="store_true", help="Reuse Stage-1 OOF parquets from a previous run")
    args = ap.parse_args()
    t0 = time.time()
    cfg = DeltaDAMConfig()
    iex = load_iex_bundle(IEX_DIR)
    wx = load_psp_weighted_weather(WEATHER_DIR, PSP_DIR)
    df, feat_cols, cal_cols = build_feature_table(iex, wx, require_target=True)
    df = df.join(weather_feats().select("date", *RE_COLS), on="date", how="left")
    cov = df.filter(pl.col("hdd_anom_14d").is_not_null())
    print(f"rows={df.height} | coverage {cov.height} ({cov['date'].min()} -> {cov['date'].max()})", flush=True)
    print("corr with target ΔDAM (rows with data):",
          {c: round(float(np.corrcoef(cov[c].fill_null(0).to_numpy(), cov["target_delta_dam"].to_numpy())[0, 1]), 3) for c in RE_COLS}, flush=True)
    df = df.with_columns([pl.col(c).fill_null(0.0).fill_nan(0.0) for c in RE_COLS])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    variants = {"baseline_53": feat_cols, **{k: feat_cols + v for k, v in NEW.items()}}
    results, vecs, preds = {}, {}, {}
    mcx_panel = load_mcx_rank1_panel(TICK_DIR)
    ddr_map = compute_monthly_ddr_map(iex["dam_daily"])
    for name, cols in variants.items():
        p = OUT_DIR / f"stage1_{name}.parquet"
        if name == "baseline_53" and BASE_S1.exists():
            s1 = pl.read_parquet(BASE_S1)
        elif args.use_cached and p.exists():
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

    base = "baseline_53"
    print("\n=== SCORES (monthly walk-forward OOF, DeltaDAMCFM 50/50) ===")
    keys = ["n", "r2", "r2_res", "r2_26", "r2_res_wk", "dir", "dir_wk", "ic", "rmse", "mae", "crps", "nll", "brier", "c50", "c80", "ks_p"]
    print(f"{'metric':<10}" + "".join(f"{n:>14}" for n in variants))
    for k in keys:
        print(f"{k:<10}" + "".join(f"{results[n][k]:>14}" for n in variants))
    dm = {}
    for new in NEW:
        db, dn = preds[base]["date"].to_list(), preds[new]["date"].to_list()
        common = sorted(set(db) & set(dn))
        ib, inn = {x: i for i, x in enumerate(db)}, {x: i for i, x in enumerate(dn)}
        sb, sn = np.array([ib[x] for x in common]), np.array([inn[x] for x in common])
        d = vecs[new]["crps"][sn] - vecs[base]["crps"][sb]
        mu_d, t_d, p_d = newey_west_dm(d, lag=5)
        dm[new] = {"diff": mu_d, "t": t_d, "p": p_d}
        print(f"\nDiebold-Mariano CRPS ({new} - baseline): diff={mu_d:+.3f} ₹/MWh, t={t_d:+.2f}, p={p_d:.4f}  (negative = better)")
        for yr in sorted({x.year for x in common}):
            m = np.array([x.year == yr for x in common])
            print(f"  {yr}: n={int(m.sum())} CRPS base={vecs[base]['crps'][sb][m].mean():.1f} new={vecs[new]['crps'][sn][m].mean():.1f}")
        win = np.array([x.month in (11, 12, 1, 2) for x in common])
        print(f"  Nov-Feb: n={int(win.sum())} CRPS base={vecs[base]['crps'][sb][win].mean():.1f} new={vecs[new]['crps'][sn][win].mean():.1f}")
    print("\n=== BACKTEST (MorningPulse |mu|*P>=190, 1 lot, real bid/ask) ===")
    for n in variants:
        print(n, json.dumps(results[n]["bt"]))
    (OUT_DIR / "summary.json").write_text(json.dumps({**results, "dm_crps": dm}, indent=2, default=str))
    print(f"\nDone in {time.time() - t0:.0f}s -> {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
