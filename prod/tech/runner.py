"""Daily live/paper orchestration runner for MorningPulse (ELECDMBL).

Expected IST schedule:
  07:45 IST -> Fetch cleared IEX RTM(t, 00:00-09:00 IST) & verify 36/36 blocks.
  09:45 IST -> Load trained DeltaDAMModel artifact, compute 53 features, generate posterior.
  10:00 IST -> Apply MorningPulse entry rule + RiskGuard, submit via Paper/Broker engine.
  23:00 IST -> Exit positions scheduled for Close(t+1) on the exact same contract.

Usage:
  uv run python -m prod.tech.runner --dry-run
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np

from prod.quant.composite import DeltaDAMModel
from prod.quant.features import build_feature_table
from prod.quant.strategy import MorningPulseConfig, MorningPulseStrategy
from prod.tech.config import IEX_DIR, MODEL_ARTIFACT_DIR, PROD_REPORTS_DIR, PSP_DIR, WEATHER_DIR
from prod.tech.data_feeds import load_iex_bundle, load_psp_weighted_weather, validate_morning_readiness
from prod.tech.execution import OrderIntent, PaperExecutionEngine, RiskGuard


def run_daily_cycle(
    trade_date: dt.date | None = None,
    *,
    dry_run: bool = True,
    artifact_dir: Path = MODEL_ARTIFACT_DIR,
    bid_px: float | None = None,
    ask_px: float | None = None,
    ticker: str | None = None,
    in_delivery_month: bool = False,
) -> dict:
    """Execute one daily MorningPulse inference & decision cycle (fail-closed)."""
    iex = load_iex_bundle(IEX_DIR)
    wx = load_psp_weighted_weather(WEATHER_DIR, PSP_DIR)
    if trade_date is None:
        trade_date = iex["rtm_15min"]["date"].max()

    ok, msg = validate_morning_readiness(iex["rtm_15min"], trade_date)
    if not ok:
        return {"status": "BLOCKED", "trade_date": trade_date.isoformat(), "reason": msg}

    model_path = artifact_dir / "latest.pkl"
    if not model_path.exists():
        return {
            "status": "NO_MODEL",
            "trade_date": trade_date.isoformat(),
            "reason": f"Missing model artifact {model_path}. Run: uv run python -m prod.quant.train_and_eval --save-model",
        }

    bundle = DeltaDAMModel.load(model_path)
    df, feature_cols, _ = build_feature_table(iex, wx, require_target=False)
    row_df = df.filter(df["date"] == trade_date)
    if row_df.is_empty():
        return {"status": "NO_FEATURES", "trade_date": trade_date.isoformat(), "reason": "No feature row for trade_date"}

    X_today = row_df.select(feature_cols).to_numpy().astype(np.float64)
    vol14 = row_df["vol14_ddam"].to_numpy().astype(np.float64)
    cap_frac = row_df["d15_cap_frac"].to_numpy().astype(np.float64)
    pred = bundle.predict_distribution(X_today, vol14=vol14, cap_frac=cap_frac)

    strat = MorningPulseStrategy(MorningPulseConfig())
    signal = strat.evaluate_day(
        mu=float(pred.mean[0]),
        sd=float(pred.std[0]),
        p_win=float(pred.p_win[0]),
        in_delivery_month=in_delivery_month,
        is_flat=True,
    )
    report = {
        "status": "OK",
        "trade_date": trade_date.isoformat(),
        "model": bundle.name,
        "strategy": strat.config.strategy_id,
        "mu_rs_mwh": round(float(pred.mean[0]), 1),
        "sd_rs_mwh": round(float(pred.std[0]), 1),
        "p_pos": round(float(pred.p_pos[0]), 4),
        "p_win": round(float(pred.p_win[0]), 4),
        "joint_score": round(abs(float(pred.mean[0])) * float(pred.p_win[0]), 1),
        "signal_side": signal.side,
        "signal_reason": signal.reason,
        "dry_run": dry_run,
    }

    if signal.side != 0 and not dry_run and bid_px is not None and ask_px is not None and ticker:
        intent = OrderIntent(
            strategy_id=strat.config.strategy_id,
            trade_date=trade_date,
            ticker=ticker,
            side="BUY" if signal.side > 0 else "SELL",
            lots=strat.config.lots,
            limit_px=ask_px if signal.side > 0 else bid_px,
            expected_edge_rs_mwh=float(pred.mean[0]),
            p_win=float(pred.p_win[0]),
            reason=signal.reason,
        )
        guard_ok, guard_msg = RiskGuard().check(
            intent,
            in_delivery_month=in_delivery_month,
            bid_px=bid_px,
            ask_px=ask_px,
            current_open_lots=0,
        )
        if not guard_ok:
            report["execution"] = f"REJECTED: {guard_msg}"
        else:
            engine = PaperExecutionEngine(PROD_REPORTS_DIR / "paper_fills.jsonl")
            fill = engine.submit(intent, bid_px, ask_px)
            report["execution"] = f"PAPER_FILLED @ ₹{fill.fill_px:.1f} (fee ₹{fill.fee_rs:.2f})"

    PROD_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = PROD_REPORTS_DIR / f"signal_{trade_date.isoformat()}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="MorningPulse daily live/paper runner")
    ap.add_argument("--date", type=str, default=None, help="ISO date YYYY-MM-DD (default: latest RTM date)")
    ap.add_argument("--dry-run", action="store_true", help="Score only, do not submit orders")
    args = ap.parse_args()
    td = dt.date.fromisoformat(args.date) if args.date else None
    rep = run_daily_cycle(td, dry_run=args.dry_run or True)
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
