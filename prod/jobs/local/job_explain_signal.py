"""LOCAL JOB — SHAP attributions for today's MorningPulse forecast -> data/prod_runs/shap_<date>.json.

Keeps only the latest day's file. Runs after the 10:00 IST signal (mcx-morning-signal.service ExecStartPost); takes 1-2 min on the server.
Background: past days from the 12 months before the model's month (its training data).

Usage:
  uv run python -m prod.jobs.local.job_explain_signal [--date YYYY-MM-DD] [--pairs 100]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json

import numpy as np
import polars as pl

from prod.quant.explain import explain_forecast_seeds
from prod.quant.features import build_feature_table
from prod.quant.models import DeltaDAMModel
from prod.tech.config import IEX_DIR, MODEL_ARTIFACT_DIR, PROD_REPORTS_DIR, PSP_DIR, WEATHER_DIR
from prod.tech.data_feeds import load_iex_bundle, load_psp_weighted_weather


def main() -> int:
    ap = argparse.ArgumentParser(description="SHAP attributions for today's MorningPulse forecast")
    ap.add_argument("--date", default=None)
    ap.add_argument("--seeds", type=int, default=10, help="Repeats, each with its own background days")
    ap.add_argument("--pairs", type=int, default=8, help="Antithetic permutation pairs per seed (~114 evals each)")
    args = ap.parse_args()
    day = dt.date.fromisoformat(args.date) if args.date else dt.date.today()
    sig_path = PROD_REPORTS_DIR / f"signal_{day.isoformat()}.json"
    if not sig_path.exists() or json.loads(sig_path.read_text()).get("status") != "OK":
        print(f"No OK signal for {day}; nothing to explain")
        return 0

    model = DeltaDAMModel.load(MODEL_ARTIFACT_DIR / "latest.pkl")
    df, feature_cols, _ = build_feature_table(
        load_iex_bundle(IEX_DIR), load_psp_weighted_weather(WEATHER_DIR, PSP_DIR), require_target=False, live_date=day
    )
    row = df.filter(pl.col("date") == day)
    month0 = day.replace(day=1)
    hist = df.filter((pl.col("date") < month0) & (pl.col("date") >= month0.replace(year=month0.year - 1)))
    res = explain_forecast_seeds(
        model, feature_cols,
        row.select(feature_cols).to_numpy()[0], float(row["vol14_ddam"][0]),
        hist.select(feature_cols).to_numpy(), hist["vol14_ddam"].to_numpy(),
        n_seeds=args.seeds, pairs_per_seed=args.pairs, trade_date=day,
    )
    sig = json.loads(sig_path.read_text())
    res.update(trade_date=day.isoformat(), signal_mu=sig.get("mu_rs_mwh"),
               background=f"{hist['date'].min()} -> {hist['date'].max()}",
               created_at=dt.datetime.now().isoformat(timespec="seconds"))
    out = PROD_REPORTS_DIR / f"shap_{day.isoformat()}.json"
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(res, indent=2), encoding="utf-8")
    tmp.replace(out)
    for old in PROD_REPORTS_DIR.glob("shap_*.json"):  # keep only the latest day's explanation
        if old != out:
            old.unlink(missing_ok=True)
    print(f"{out}: mu {res['mu']} = base {res['base_mu']} + contributions; {res['n_evals']} evals in {res['seconds']}s")
    for d in res["display"][:10]:
        print(f"  {d['name']:<38} {d['mu']:+8.1f} ±{d['mu_se']:<5} ₹/MWh  ({d['value']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
