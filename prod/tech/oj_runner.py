"""Paper-trading orchestration for OvernightJumpXGB (`23:20 IST -> 10:00 IST`).

Completely independent from MorningPulse (`open_position.json`) and live DhanHQ orders.
Persists state to `data/prod_runs/oj_state.json` for the dashboard.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import polars as pl

from prod.quant.execution_strategy.overnight_jump import OvernightJumpStrategy
from prod.quant.features import build_feature_table
from prod.quant.models.overnight_jump import (
    OvernightJumpConfig,
    OvernightJumpModel,
    build_oj_training_panel,
    compute_dam_with_mtd,
    compute_live_eve_rtm,
)
from prod.tech.config import CONTRACT, DATA_DIR, IEX_DIR, MODEL_ARTIFACT_DIR, PROD_REPORTS_DIR, PSP_DIR, WEATHER_DIR
from prod.tech.costs import exact_rt_fee_rs
from prod.tech.data_feeds import is_contract_in_delivery_month, load_iex_bundle, load_psp_weighted_weather
from prod.tech.excom import DhanExCom

OJ_STATE_PATH = PROD_REPORTS_DIR / "oj_state.json"
OJ_LATEST_PKL = MODEL_ARTIFACT_DIR / "overnight_jump_latest.pkl"
FRONT_SECURITY_ID = "584325"


def _load_state() -> dict:
    if OJ_STATE_PATH.exists():
        return json.loads(OJ_STATE_PATH.read_text(encoding="utf-8"))
    return {"open_position": None, "last_signal": None, "closed_trades": [], "realized_net_rs": 0.0}


def _save_state(state: dict) -> None:
    OJ_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = OJ_STATE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(OJ_STATE_PATH)


def train_and_save_oj_model() -> Path:
    """Fit OvernightJumpXGB (Reg3 + EveRTM) on full MCX panel and save to prod_models/."""
    panel, cols = build_oj_training_panel()
    X = panel.select(cols).to_numpy().astype(np.float64)
    y = panel["target_on_jump"].to_numpy().astype(np.float64)
    model = OvernightJumpModel(OvernightJumpConfig()).fit(X, y, cols)
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    ts_path = MODEL_ARTIFACT_DIR / f"overnight_jump_{ts}.pkl"
    model.save(ts_path)
    model.save(OJ_LATEST_PKL)
    return ts_path


def _live_quote_mid_bid_ask(security_id: str = FRONT_SECURITY_ID) -> tuple[float, float, float, str]:
    q = DhanExCom().get_quote(security_id)
    bid = float(q.bid) if q.bid else float(q.ltp)
    ask = float(q.ask) if q.ask else float(q.ltp)
    mid = 0.5 * (bid + ask) if (bid > 0 and ask > 0) else float(q.ltp)
    return mid, bid, ask, q.trading_symbol


def close_oj_paper_position(security_id: str = FRONT_SECURITY_ID) -> dict:
    """Close any open OvernightJump paper position at 10:00 IST live Bid/Ask."""
    state = _load_state()
    pos = state.get("open_position")
    if not pos:
        return {"status": "NO_OPEN_PAPER_POSITION"}
    mid, bid, ask, _ = _live_quote_mid_bid_ask(security_id)
    side = int(pos["side"])
    xp = bid if side > 0 else ask
    ep = float(pos["entry_px"])
    fee = exact_rt_fee_rs(ep if side > 0 else xp, xp if side > 0 else ep, lots=int(pos["lots"]))
    pnl = side * (xp - ep) * CONTRACT.lot_mwh * int(pos["lots"]) - fee
    trade = {
        **pos,
        "exit_ts": dt.datetime.now().isoformat(timespec="seconds"),
        "exit_px": round(xp, 2),
        "fee_rs": round(fee, 2),
        "net_rs": round(pnl, 2),
    }
    state["open_position"] = None
    state.setdefault("closed_trades", []).append(trade)
    state["realized_net_rs"] = round(sum(float(t["net_rs"]) for t in state["closed_trades"]), 2)
    _save_state(state)
    return {"status": "PAPER_CLOSED", "trade": trade}


def run_oj_evening_cycle(
    *,
    trade_date: dt.date | None = None,
    security_id: str = FRONT_SECURITY_ID,
    ticker: str = "ELECDMBL-30Dec2026-FUT",
) -> dict:
    """Score tonight's OvernightJumpXGB signal and open a paper position if abs(pred) >= 20."""
    if not OJ_LATEST_PKL.exists():
        train_and_save_oj_model()
    model = OvernightJumpModel.load(OJ_LATEST_PKL)

    d_today = trade_date or dt.date.today()
    d_target = d_today + dt.timedelta(days=1)
    iex = load_iex_bundle(IEX_DIR)
    wx = load_psp_weighted_weather(WEATHER_DIR, PSP_DIR)
    df_f, _, _ = build_feature_table(iex, wx, require_target=False)
    rtm_live = compute_live_eve_rtm(iex)
    dam_d = compute_dam_with_mtd(iex["dam_daily"])

    mid, bid, ask, live_sym = _live_quote_mid_bid_ask(security_id)
    ticker = live_sym or ticker
    row_f = df_f.filter(pl.col("date") == d_today)
    row_rtm = rtm_live.filter(pl.col("prev_date") == d_today)
    dam_next = dam_d.filter(pl.col("date") == d_target)
    dam_cur = dam_d.filter(pl.col("date") == d_today)
    if row_f.is_empty() or dam_next.is_empty() or dam_cur.is_empty():
        return {"status": "SKIPPED", "reason": "Missing DAM(t+1) or today's feature row"}

    feed_path = DATA_DIR / "mcx" / "live_feed" / d_today.isoformat() / f"{ticker}.parquet"
    if feed_path.exists():
        lf = pl.read_parquet(feed_path).sort("recv_ts")
        first_ltp = float(lf["LTP"][0]) if lf.height else mid
    else:
        first_ltp = mid

    in_deliv = is_contract_in_delivery_month(ticker, d_today)
    extra = {
        "dam_ddam_t": float(dam_next["dam_ddam_t"][0]),
        "dam_vs_mcx_basis": float(dam_next["dam_t"][0]) - mid,
        "mtd_ddr_vs_mcx": float(dam_cur["mtd_ddr"][0]) - mid,
        "prev_intraday_chg": mid - first_ltp,
        "prev_in_deliv": 1.0 if in_deliv else 0.0,
        "dte": float((dt.date(2026, 12, 30) - d_target).days),
        "rtm_day_spd_live": float(row_rtm["rtm_day_spd_live"][0]) if row_rtm.height else 0.0,
        "rtm_eve_spd_live": float(row_rtm["rtm_eve_spd_live"][0]) if row_rtm.height else 0.0,
        "rtm_late_spd_live": float(row_rtm["rtm_late_spd_live"][0]) if row_rtm.height else 0.0,
        "rtm_eve_cap_live": float(row_rtm["rtm_eve_cap_live"][0]) if row_rtm.height else 0.0,
    }
    x_live = np.array([[float(row_f[c][0]) if c in row_f.columns else extra[c] for c in model.feature_cols_]], dtype=np.float64)
    pred = float(model.predict(x_live)[0])

    state = _load_state()
    is_flat = state.get("open_position") is None
    strat = OvernightJumpStrategy()
    dec = strat.evaluate(pred, is_flat=is_flat)

    sig = {
        "scored_at": dt.datetime.now().isoformat(timespec="seconds"),
        "trade_date": d_today.isoformat(),
        "target_date": d_target.isoformat(),
        "model": model.name,
        "ticker": ticker,
        "live_mid": round(mid, 2),
        "pred_rs_mwh": round(pred, 2),
        "threshold_rs_mwh": strat.config.threshold_rs_mwh,
        "signal_side": dec.side,
        "signal_reason": dec.reason,
        "dam_vs_mcx_basis": round(extra["dam_vs_mcx_basis"], 2),
        "rtm_eve_spd_live": round(extra["rtm_eve_spd_live"], 1),
    }
    state["last_signal"] = sig

    if dec.side != 0 and is_flat:
        ep = ask if dec.side > 0 else bid
        state["open_position"] = {
            "strategy_id": strat.config.strategy_id,
            "ticker": ticker,
            "side": dec.side,
            "lots": strat.config.lots,
            "entry_ts": dt.datetime.now().isoformat(timespec="seconds"),
            "entry_px": round(ep, 2),
            "planned_exit": f"{d_target.isoformat()} 10:00 IST",
            "pred_rs_mwh": round(pred, 2),
        }
    _save_state(state)
    return sig
