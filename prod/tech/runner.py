"""Daily live/paper orchestration runner for MorningPulse (ELECDMBL).

Writes data/prod_runs/signal_<date>.json; it never trades. Positions and orders belong to
prod/tech/autotrade/ (the auto-trader), which reads this file.

Fail-closed guards:
  - Refuses weekends (Sat/Sun — MCX closed).
  - Refuses incomplete morning IEX RTM(t) (see validate_morning_readiness).
  - Refuses missing/null live weather features (no silent 0.0 fill!).
  - Records the model's month (`model_month`): the auto-trader reminds you when it is not this month's.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import polars as pl

from prod.quant.models import DeltaDAMModel
from prod.quant.features import build_feature_table
from prod.quant.execution_strategy import MorningPulseConfig, MorningPulseStrategy
from prod.tech.config import IEX_DIR, MODEL_ARTIFACT_DIR, PROD_REPORTS_DIR, PSP_DIR, WEATHER_DIR
from prod.tech.data_feeds import (
    is_contract_in_delivery_month,
    load_iex_bundle,
    load_psp_weighted_weather,
    validate_morning_readiness,
    validate_weather_readiness,
)


def run_daily_cycle(
    trade_date: dt.date | None = None,
    *,
    artifact_dir: Path = MODEL_ARTIFACT_DIR,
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

    if ticker is None:
        # Scheduled runs pass no --ticker: use the delivery-month contract, else every day reads
        # "outside delivery month" and the signal never fires.
        try:
            from prod.tech.excom import delivery_month_contract

            contract = delivery_month_contract(trade_date)
            ticker = contract["trading_symbol"] if contract else None
        except Exception as exc:
            print(f"[runner] delivery-month contract lookup failed: {exc}", flush=True)
    if in_delivery_month is None:
        in_deliv = is_contract_in_delivery_month(ticker, trade_date) if ticker else False
    else:
        in_deliv = bool(in_delivery_month)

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
        is_flat=True,
    )

    samps = pred.samples[0]
    q_vals = np.percentile(samps, [5, 10, 25, 50, 75, 90, 95])
    quantiles = {
        k: round(float(v), 1)
        for k, v in zip(("p05", "p10", "p25", "p50", "p75", "p90", "p95"), q_vals)
    }
    lo_edge = float(np.floor(min(-1200.0, float(np.percentile(samps, 0.5))) / 100.0) * 100.0)
    hi_edge = float(np.ceil(max(1200.0, float(np.percentile(samps, 99.5))) / 100.0) * 100.0)
    n_bins = max(12, min(40, int(round((hi_edge - lo_edge) / 100.0))))
    edges = np.linspace(lo_edge, hi_edge, n_bins + 1)
    counts, _ = np.histogram(np.clip(samps, lo_edge + 1e-6, hi_edge - 1e-6), bins=edges)
    probs = counts / max(1, len(samps))
    dist_hist = {
        "edges": [round(float(x), 1) for x in edges],
        "probs": [round(float(p), 5) for p in probs],
        "n_samples": int(len(samps)),
    }

    report = {
        "status": "OK",
        "trade_date": trade_date.isoformat(),
        "model": bundle.name,
        "model_month": (getattr(bundle, "meta", None) or {}).get("month"),
        "strategy": strat.config.strategy_id,
        "ticker": ticker,
        "in_delivery_month": in_deliv,
        "mu_rs_mwh": round(mu, 1),
        "sd_rs_mwh": round(sd, 1),
        "p_pos": round(float(pred.p_pos[0]), 4),
        "p_win": round(p_win, 4),
        "joint_score": round(joint_score, 1),
        "signal_side": signal.side,
        "signal_reason": signal.reason,
        "quantiles": quantiles,
        "dist_hist": dist_hist,
    }

    PROD_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = PROD_REPORTS_DIR / f"signal_{trade_date.isoformat()}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


ADVERSE_SCRATCH_RS_MWH = 10.0
S1_THRESHOLD_RS_MWH = 300.0


def check_adverse_flow(entry_px: float, px_1200: float, side: str) -> dict:
    """Evaluate 12:00 IST adverse-flow scratch condition."""
    sgn = 1 if side.upper() == "LONG" else -1
    move = sgn * (px_1200 - entry_px)
    scratch = move <= -ADVERSE_SCRATCH_RS_MWH
    return {
        "checked_at": dt.datetime.now().isoformat(timespec="seconds"),
        "side": side.upper(),
        "entry_px": entry_px,
        "px_1200": px_1200,
        "signed_move_rs_mwh": round(move, 2),
        "threshold_rs_mwh": -ADVERSE_SCRATCH_RS_MWH,
        "action": "SCRATCH_ALERT" if scratch else "HOLD_TO_CLOSE_T1",
    }


def run_auction_check(
    date_str: str | None = None,
    entry_px: float | None = None,
    px_1200: float | None = None,
    side: str | None = None,
) -> dict:
    """12:00 IST auction-close health check; persists check1200_<date>.json."""
    d_str = date_str or dt.date.today().isoformat()
    PROD_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    if entry_px is not None and px_1200 is not None and side:
        out = check_adverse_flow(entry_px, px_1200, side)
    else:
        sig_path = PROD_REPORTS_DIR / f"signal_{d_str}.json"
        sig_info = json.loads(sig_path.read_text(encoding="utf-8")) if sig_path.exists() else None
        out = {
            "checked_at": dt.datetime.now().isoformat(timespec="seconds"),
            "date": d_str,
            "action": "NO_LIVE_QUOTE_PROVIDED",
            "morning_signal": sig_info,
        }
    out_path = PROD_REPORTS_DIR / f"check1200_{d_str}.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_dam_refresh(fetch: bool = False) -> tuple[int, dict]:
    """14:00 IST DAM refresh, blind MorningPulse scoring, and S1 drift check."""
    today = dt.date.today()
    if fetch:
        from prod.tech.data_refresh import refresh_iex
        refresh_iex(days_back=3)

    dam = pl.read_parquet(IEX_DIR / "dam_daily.parquet").sort("date")
    if dam.height < 2:
        return 1, {"error": "Insufficient DAM rows."}
    d_prev, p_prev = dam["date"][-2], float(dam["mcp_rs_mwh"][-2])
    d_last, p_last = dam["date"][-1], float(dam["mcp_rs_mwh"][-1])
    ddam = p_last - p_prev

    sig_path = PROD_REPORTS_DIR / f"signal_{d_prev.isoformat()}.json"
    score_info = None
    if sig_path.exists():
        sig = json.loads(sig_path.read_text(encoding="utf-8"))
        mu = sig.get("mu_rs_mwh")
        if mu is not None:
            score_info = {
                "forecast_date": d_prev.isoformat(),
                "pred_mu": mu,
                "actual_ddam": round(ddam, 1),
                "error_rs_mwh": round(ddam - float(mu), 1),
                "dir_correct": (ddam > 0) == (float(mu) > 0),
            }

    s1_side = "LONG" if ddam >= S1_THRESHOLD_RS_MWH else ("SHORT" if ddam <= -S1_THRESHOLD_RS_MWH else "FLAT")
    report = {
        "ran_at": dt.datetime.now().isoformat(timespec="seconds"),
        "latest_dam_date": d_last.isoformat(),
        "prev_dam_rs_mwh": round(p_prev, 1),
        "latest_dam_rs_mwh": round(p_last, 1),
        "delta_dam_rs_mwh": round(ddam, 1),
        "morning_pulse_score": score_info,
        "info_s1_d1_drift_signal": f"{s1_side} (|ΔDAM|={abs(ddam):.0f} vs ₹{S1_THRESHOLD_RS_MWH:.0f})",
    }
    PROD_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = PROD_REPORTS_DIR / f"dam1400_{today.isoformat()}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0, report


def main() -> int:
    ap = argparse.ArgumentParser(description="MorningPulse daily live/paper runner")
    ap.add_argument("--date", type=str, default=None, help="ISO date YYYY-MM-DD (default: today)")
    args = ap.parse_args()
    td = dt.date.fromisoformat(args.date) if args.date else None
    rep = run_daily_cycle(td)
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
