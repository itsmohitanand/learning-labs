"""Does the Stage-2 CFM need the disagreement input |XGB - MLP|, given it already sees both forecasts?

Reruns ONLY Stage 2 on the cached baseline Stage-1 OOF (data/mcx/ablation_re/stage1_baseline_53.parquet) with the
5-dim context [xgb, nn, |xgb-nn|, vol14, cap_frac] vs the 4-dim one without |xgb-nn|, each under two Stage-2 seeds
so the gap can be read against seed noise.

  uv run python -m analysis.scripts.cfm_context_ablation
"""

from __future__ import annotations

import dataclasses
import json
import time

import numpy as np
import polars as pl

import prod.quant.walkforward as wf_mod
from prod.quant.backtest import run_backtest
from prod.quant.execution_strategy import MorningPulseConfig, MorningPulseStrategy
from prod.quant.models import DeltaDAMConfig
from prod.quant.models.delta_dam import build_stage2_context
from prod.quant.oof import oof_prediction_frame
from prod.quant.validation import newey_west_dm, score_distribution
from prod.tech.config import IEX_DIR, MCX_CACHE_DIR, TICK_DIR
from prod.tech.data_feeds import compute_monthly_ddr_map, load_iex_bundle, load_mcx_rank1_panel

S1 = MCX_CACHE_DIR / "ablation_re" / "stage1_baseline_53.parquet"


def ctx_no_dis(y_xgb, y_nn, vol14, cap_frac):
    return np.column_stack([y_xgb, y_nn, vol14, cap_frac])


def main() -> None:
    t0 = time.time()
    s1 = pl.read_parquet(S1)
    base_cfg = DeltaDAMConfig()
    iex = load_iex_bundle(IEX_DIR)
    panel, ddr = load_mcx_rank1_panel(TICK_DIR), compute_monthly_ddr_map(iex["dam_daily"])
    res, vecs = {}, {}
    for seed_off in (0, 1000):
        cfg = dataclasses.replace(base_cfg, stage2_seed=base_cfg.stage2_seed + seed_off)
        for name, fn in (("ctx5", build_stage2_context), ("ctx4_no_dis", ctx_no_dis)):
            wf_mod.build_stage2_context = fn
            wf = wf_mod.run_stage2_oof(s1, cfg, freq="monthly")
            key = f"{name}_s{seed_off}"
            summ, v = score_distribution(key, wf["S_mix"], wf["y_true"], wf["y_cal"], wf["dates"])
            oof = oof_prediction_frame(wf)
            bt = run_backtest(panel, oof.select("date", "mu", "sd", "p_win"),
                              MorningPulseStrategy(MorningPulseConfig(rule_mode="mu_times_p", threshold=190.0)), ddr_map=ddr)
            summ["bt"] = {k: x for k, x in bt.items() if k != "trades"}
            res[key], vecs[key] = summ, v
            print(f"[{key}] done [{time.time() - t0:.0f}s]", flush=True)
    wf_mod.build_stage2_context = build_stage2_context
    keys = ["crps", "nll", "brier", "c50", "c80", "ks_p", "r2", "dir"]
    names = list(res)
    print(f"\n{'metric':<8}" + "".join(f"{n:>18}" for n in names))
    for k in keys:
        print(f"{k:<8}" + "".join(f"{res[n][k]:>18}" for n in names))
    print(f"{'P&L ₹':<8}" + "".join(f"{res[n]['bt']['net_rs']:>18,.0f}" for n in names))
    print(f"{'trades':<8}" + "".join(f"{res[n]['bt']['n_trades']:>18}" for n in names))
    print(f"{'Sharpe':<8}" + "".join(f"{res[n]['bt']['daily_sharpe']:>18}" for n in names))
    print()
    for a, b, label in (("ctx4_no_dis_s0", "ctx5_s0", "drop |dis|, seed 0"), ("ctx4_no_dis_s1000", "ctx5_s1000", "drop |dis|, seed 1000"),
                        ("ctx5_s1000", "ctx5_s0", "seed noise, 5 inputs"), ("ctx4_no_dis_s1000", "ctx4_no_dis_s0", "seed noise, 4 inputs")):
        mu, t, p = newey_west_dm(vecs[a]["crps"] - vecs[b]["crps"], lag=5)
        print(f"CRPS {label:<22} diff={mu:+.3f} ₹/MWh t={t:+.2f} p={p:.3f}")
    (MCX_CACHE_DIR / "ablation_re" / "cfm_context_summary.json").write_text(json.dumps(res, indent=2, default=str))
    print(f"\nDone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
