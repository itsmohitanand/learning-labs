"""Daily live/paper orchestration runner for MorningPulse (ELECDMBL).

Fail-closed guards:
  - Refuses weekends (Sat/Sun — MCX closed).
  - Refuses incomplete morning IEX RTM(t, 00:00-09:00 IST, 36/36 blocks).
  - Refuses missing/null live weather features (no silent 0.0 fill!).
  - Uses persistent PositionLedger (`data/prod_runs/open_position.json`) for `is_flat` & `open_lots`.
  - Auto-derives `in_delivery_month` from contract expiry when `--ticker` is provided.
  - Logs `v2` exit advisory when holding (`KEEP_TO_NEXT_CLOSE`, `EXIT_NOW_1000`, `EXIT_AT_SCHEDULED_CLOSE`).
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
from prod.tech.data_feeds import (
    is_contract_in_delivery_month,
    load_iex_bundle,
    load_psp_weighted_weather,
    validate_morning_readiness,
    validate_weather_readiness,
)
from prod.tech.execution import OpenPosition, OrderIntent, PaperExecutionEngine, PositionLedger, RiskGuard


def run_daily_cycle(
    trade_date: dt.date | None = None,
    *,
    dry_run: bool = True,
    artifact_dir: Path = MODEL_ARTIFACT_DIR,
    bid_px: float | None = None,
    ask_px: float | None = None,
    ticker: str | None = None,
    in_delivery_month: bool | None = None,
) -> dict:
    """Execute one daily MorningPulse inference & decision cycle (fail-closed)."""
    if trade_date is None:
        trade_date = dt.date.today()

    if trade_date.isoweekday() >= 6:
        return {"status": "WEEKEND_CLOSED", "trade_date": trade_date.isoformat(), "reason": "MCX closed on weekends"}

    iex = load_iex_bundle(IEX_DIR)
    wx = load_psp_weighted_weather(WEATHER_DIR, PSP_DIR)

    ok_rtm, msg_rtm = validate_morning_readiness(iex["rtm_15min"], trade_date)
    if not ok_rtm:
        return {"status": "BLOCKED", "trade_date": trade_date.isoformat(), "reason": msg_rtm}

    ok_wx, msg_wx = validate_weather_readiness(wx, trade_date)
    if not ok_wx:
        return {"status": "BLOCKED", "trade_date": trade_date.isoformat(), "reason": msg_wx}

    model_path = artifact_dir / "latest.pkl"
    if not model_path.exists():
        return {
            "status": "NO_MODEL",
            "trade_date": trade_date.isoformat(),
            "reason": f"Missing model artifact {model_path}. Run: uv run python -m prod.quant.train_and_eval --save-model",
        }

    if in_delivery_month is None:
        in_deliv = is_contract_in_delivery_month(ticker, trade_date) if ticker else False
    else:
        in_deliv = bool(in_delivery_month)

    ledger = PositionLedger(PROD_REPORTS_DIR / "open_position.json")
    open_pos = ledger.load()
    is_flat = open_pos is None
    open_lots = open_pos.lots if open_pos is not None else 0

    bundle = DeltaDAMModel.load(model_path)
    df, feature_cols, _ = build_feature_table(iex, wx, require_target=False, live_date=trade_date)
    row_df = df.filter(df["date"] == trade_date)

    X_today = row_df.select(feature_cols).to_numpy().astype(np.float64)
    vol14 = row_df["vol14_ddam"].to_numpy().astype(np.float64)
    cap_frac = row_df["d15_cap_frac"].to_numpy().astype(np.float64)
    pred = bundle.predict_distribution(X_today, vol14=vol14, cap_frac=cap_frac)

    mu = float(pred.mean[0])
    sd = float(pred.std[0])
    p_win = float(pred.p_win[0])
    joint_score = abs(mu) * p_win

    strat = MorningPulseStrategy(MorningPulseConfig())
    signal = strat.evaluate_day(
        mu=mu,
        sd=sd,
        p_win=p_win,
        in_delivery_month=in_deliv,
        is_flat=is_flat,
    )

    # Advisory for exit rule v2 when holding an open position
    hold_advisory = None
    if open_pos is not None:
        strong_dir = 1 if (joint_score >= strat.config.threshold and mu > 0) else (-1 if (joint_score >= strat.config.threshold and mu < 0) else 0)
        if strong_dir == open_pos.side:
            hold_advisory = "KEEP_TO_NEXT_CLOSE (strong agree)"
        elif strong_dir == -open_pos.side:
            hold_advisory = "EXIT_NOW_1000 (strong disagree, no flip)"
        else:
            hold_advisory = f"EXIT_AT_SCHEDULED_CLOSE ({open_pos.planned_exit_date})"

    report = {
        "status": "OK",
        "trade_date": trade_date.isoformat(),
        "model": bundle.name,
        "strategy": strat.config.strategy_id,
        "ticker": ticker,
        "in_delivery_month": in_deliv,
        "is_flat": is_flat,
        "open_lots": open_lots,
        "mu_rs_mwh": round(mu, 1),
        "sd_rs_mwh": round(sd, 1),
        "p_pos": round(float(pred.p_pos[0]), 4),
        "p_win": round(p_win, 4),
        "joint_score": round(joint_score, 1),
        "signal_side": signal.side,
        "signal_reason": signal.reason,
        "v2_hold_advisory": hold_advisory,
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
            expected_edge_rs_mwh=mu,
            p_win=p_win,
            reason=signal.reason,
        )
        guard_ok, guard_msg = RiskGuard().check(
            intent,
            in_delivery_month=in_deliv,
            bid_px=bid_px,
            ask_px=ask_px,
            current_open_lots=open_lots,
        )
        if not guard_ok:
            report["execution"] = f"REJECTED: {guard_msg}"
        else:
            engine = PaperExecutionEngine(PROD_REPORTS_DIR / "paper_fills.jsonl")
            fill = engine.submit(intent, bid_px, ask_px)
            ledger.save(OpenPosition(
                strategy_id=strat.config.strategy_id,
                ticker=ticker,
                side=signal.side,
                lots=intent.lots,
                entry_date=trade_date,
                planned_exit_date=None,
                entry_px=fill.fill_px,
                entry_fee_rs=fill.fee_rs,
            ))
            report["execution"] = f"PAPER_FILLED @ ₹{fill.fill_px:.1f} (fee ₹{fill.fee_rs:.2f})"

    PROD_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = PROD_REPORTS_DIR / f"signal_{trade_date.isoformat()}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="MorningPulse daily live/paper runner")
    ap.add_argument("--date", type=str, default=None, help="ISO date YYYY-MM-DD (default: today)")
    ap.add_argument("--dry-run", action="store_true", help="Score only, do not submit orders")
    args = ap.parse_args()
    td = dt.date.fromisoformat(args.date) if args.date else None
    rep = run_daily_cycle(td, dry_run=args.dry_run or True)
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
