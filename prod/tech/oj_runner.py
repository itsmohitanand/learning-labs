"""OvernightJump signal (23:05 IST): writes data/prod_runs/oj_signal_<date>.json; it never trades.

The auto-trader (prod/tech/autotrade/) reads the file in its evening run and enters at ~23:20 if MorningPulse is flat.
Uses the newest month-aligned model on or before this month (prod_models/oj_monthly_<YYYY-MM>.pkl, pushed with
prod/deploy/push_model.sh). The last signal is also kept in oj_state.json for the dashboard card.
"""

from __future__ import annotations

import datetime as dt
import json

import numpy as np
import polars as pl

from prod.quant.models.overnight_jump import OvernightJumpModel, add_market_features, evening_features
from prod.tech.config import DATA_DIR, IEX_DIR, MODEL_ARTIFACT_DIR, PROD_REPORTS_DIR, PSP_DIR, WEATHER_DIR
from prod.tech.data_feeds import load_iex_bundle, load_psp_weighted_weather
from prod.tech.excom import DhanExCom, load_elecdmbl_scrips

OJ_STATE_PATH = PROD_REPORTS_DIR / "oj_state.json"


def latest_model(today: dt.date) -> OvernightJumpModel:
    paths = sorted(p for p in MODEL_ARTIFACT_DIR.glob("oj_monthly_*.pkl") if p.stem[-7:] <= f"{today:%Y-%m}")
    if not paths:
        raise FileNotFoundError("No prod_models/oj_monthly_<YYYY-MM>.pkl: train it locally and run prod/deploy/push_model.sh")
    return OvernightJumpModel.load(paths[-1])


def front_contract(today: dt.date) -> dict:
    """Nearest-expiry ELECDMBL future not yet expired (the contract OJ trades)."""
    live = [s for s in load_elecdmbl_scrips().values() if dt.date.fromisoformat(str(s["expiry"])[:10]) > today]
    s = min(live, key=lambda s: s["expiry"])
    return {**s, "expiry_date": dt.date.fromisoformat(str(s["expiry"])[:10])}


def mid_at_0930(symbol: str, today: dt.date, fallback: float) -> float:
    """Today's last traded price up to 09:30 from the live feed (the training feature uses the 09:30 quote)."""
    path = DATA_DIR / "mcx" / "live_feed" / today.isoformat() / f"{symbol}.parquet"
    if not path.exists():
        return fallback
    lf = pl.read_parquet(path).filter(pl.col("recv_ts").str.slice(11, 5) <= "09:30").sort("recv_ts")
    return float(lf["LTP"].cast(pl.Float64)[-1]) if lf.height else fallback


def run_oj_signal(today: dt.date | None = None) -> dict:
    today = today or dt.date.today()
    model = latest_model(today)
    ev, _ = evening_features(load_iex_bundle(IEX_DIR), load_psp_weighted_weather(WEATHER_DIR, PSP_DIR))
    ev = ev.filter(pl.col("p") == today)
    sig: dict = {"status": "BLOCKED", "trade_date": today.isoformat(), "model_month": model.meta.get("month"),
                 "scored_at": dt.datetime.now().isoformat(timespec="seconds")}
    if ev.is_empty():
        sig["reason"] = "missing DAM(t+1) or today's features"
    else:
        c = front_contract(today)
        q = DhanExCom().get_quote(c["security_id"])
        mid = 0.5 * (q.bid + q.ask)
        row = add_market_features(ev.with_columns(
            pl.lit(mid).alias("p_close"), pl.lit(mid_at_0930(c["trading_symbol"], today, mid)).alias("p_mid930"),
            pl.lit(c["expiry_date"]).alias("expiry"),
            pl.lit((today.year, today.month) == (c["expiry_date"].year, c["expiry_date"].month)).alias("p_in_deliv"),
            pl.lit(today + dt.timedelta(days=3 if today.weekday() == 4 else 1)).alias("exit_day")))  # holidays not known
        pred = float(model.predict(row.select(model.feature_cols_).to_numpy().astype(np.float64))[0])
        thr = model.config.threshold_rs_mwh
        sig.update(status="OK", pred_rs_mwh=round(pred, 1), threshold_rs_mwh=thr,
                   signal_side=int(np.sign(pred)) if abs(pred) >= thr else 0, live_mid=round(mid, 1),
                   security_id=c["security_id"], trading_symbol=c["trading_symbol"], expiry=str(c["expiry_date"]),
                   model=f"{model.name} {model.meta.get('month')}")
    PROD_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (PROD_REPORTS_DIR / f"oj_signal_{today.isoformat()}.json").write_text(json.dumps(sig, indent=2))
    state = json.loads(OJ_STATE_PATH.read_text()) if OJ_STATE_PATH.exists() else {"closed_trades": [], "realized_net_rs": 0.0}
    state.update(open_position=None, last_signal=sig)
    OJ_STATE_PATH.write_text(json.dumps(state, indent=2))
    return sig
