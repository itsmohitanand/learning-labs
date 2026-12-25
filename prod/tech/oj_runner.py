"""OvernightJump signal (23:05 IST): writes data/prod_runs/oj_signal_<date>.json; it never trades.

The auto-trader (prod/tech/autotrade/) reads the file in its evening run and enters at ~23:20 if MorningPulse is flat.
Fail-closed: the signal is BLOCKED (with the reason, and an alert) unless DAM today + tomorrow, all of today's RTM blocks
to 23:00, a real 09:00-09:30 price and every model input are present. It refreshes IEX and retries until 23:12 first.
Each OK signal stores its inputs and an exact TreeSHAP breakdown (for the dashboard and for checking local vs server).
Uses the newest month-aligned model on or before this month (prod_models/oj_monthly_<YYYY-MM>.pkl, pushed with
prod/deploy/push_model.sh). The last signal is also kept in oj_state.json for the dashboard card.
"""

from __future__ import annotations

import datetime as dt
import json
import time

import numpy as np
import polars as pl

from prod.quant.models.overnight_jump import OvernightJumpModel, add_market_features, evening_features
from prod.tech.config import DATA_DIR, IEX_DIR, MODEL_ARTIFACT_DIR, PROD_REPORTS_DIR, PSP_DIR, WEATHER_DIR
from prod.tech.data_feeds import load_iex_bundle, load_psp_weighted_weather
from prod.tech.data_refresh import refresh_iex
from prod.tech.excom import DhanExCom, ExComError, load_elecdmbl_scrips
from prod.tech.notify import notify
from prod.tech.pnl_log import candle_closes

OJ_STATE_PATH = PROD_REPORTS_DIR / "oj_state.json"
RTM_BLOCKS = 92          # today's RTM blocks 00:00-23:00 (hour <= 22), as in training (compute_live_eve_rtm)
DATA_WAIT_UNTIL = dt.time(23, 12)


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


def mid_at_0930(client, security_id: str, symbol: str, today: dt.date) -> tuple[float | None, str]:
    """Today's price at 09:30 (the training feature is the 09:00-09:30 quote): last real trade 09:00-09:30 in the live
    feed, else Dhan's 1-minute candle close at 09:29, else None (the signal is then blocked, never guessed)."""
    path = DATA_DIR / "mcx" / "live_feed" / today.isoformat() / f"{symbol}.parquet"
    if path.exists():
        lf = (pl.read_parquet(path, columns=["recv_ts", "LTP"])
              .with_columns(pl.col("recv_ts").str.slice(11, 5).alias("hm"), pl.col("LTP").cast(pl.Float64))
              .filter(pl.col("hm").is_between(pl.lit("09:00"), pl.lit("09:30")) & (pl.col("LTP") > 0)).sort("recv_ts"))
        if lf.height:
            return float(lf["LTP"][-1]), "live feed"
    try:
        c = candle_closes(client, {security_id}, today, today + dt.timedelta(days=1))
        c = c.filter((pl.col("ts").dt.date() == today) & pl.col("ts").dt.time().is_between(dt.time(9, 0), dt.time(9, 29)))
        if c.height:
            return float(c["mid"][-1]), "Dhan 1-min candle"
    except Exception:  # noqa: BLE001
        pass
    return None, "no trade 09:00-09:30 in the live feed or Dhan candles"


def data_check(iex: dict, today: dt.date) -> dict:
    """What the model needs from IEX tonight: DAM today + tomorrow, and today's RTM up to 23:00."""
    dam = set(iex["dam_daily"].filter(pl.col("date").is_between(today, today + dt.timedelta(days=1)))["date"].to_list())
    rtm = iex["rtm_15min"].filter((pl.col("date") == today) & (pl.col("block_idx") < RTM_BLOCKS)).height
    return {"dam_today": today in dam, "dam_tomorrow": today + dt.timedelta(days=1) in dam, "rtm_blocks": rtm,
            "rtm_blocks_needed": RTM_BLOCKS, "complete": len(dam) == 2 and rtm >= RTM_BLOCKS}


def load_complete_iex(today: dt.date, live: bool) -> tuple[dict, dict]:
    """Load IEX; if tonight's inputs are incomplete, refresh from IEX and retry (every minute, until 23:12)."""
    while True:
        iex = load_iex_bundle(IEX_DIR)
        chk = data_check(iex, today)
        if chk["complete"] or not live or dt.datetime.now().time() >= DATA_WAIT_UNTIL:
            return iex, chk
        try:
            refresh_iex()
        except Exception as exc:  # noqa: BLE001
            chk["refresh_error"] = str(exc)
        time.sleep(60)


def explain(model: OvernightJumpModel, x: np.ndarray, values: dict) -> dict:
    """Exact TreeSHAP per seed booster (xgboost pred_contribs), averaged; ± = seed spread / sqrt(n_seeds)."""
    import xgboost as xgb
    D = xgb.DMatrix(x.reshape(1, -1))
    C = np.array([b.predict(D, pred_contribs=True)[0] for b in model.boosters_])   # (seeds, n_features + 1), last = bias
    mu, se = C.mean(0), C.std(0, ddof=1) / np.sqrt(len(C)) if len(C) > 1 else np.zeros(C.shape[1])
    from prod.quant.feature_labels import label
    names = {"oj_ddam": "DAM tomorrow - today", "oj_dam_basis": "DAM tomorrow - futures", "oj_mtd_basis": "Month-to-date DDR - futures",
             "oj_intraday": "Futures move since 09:30", "oj_dte": "Days to expiry", "oj_in_deliv": "In delivery month",
             "oj_nights": "Nights to the exit", "rtm_day_spd_live": "Today's RTM - DAM (to 23:00)",
             "rtm_eve_spd_live": "Today's RTM - DAM, 18-23h", "rtm_late_spd_live": "Today's RTM - DAM, 21-23h",
             "rtm_eve_cap_live": "Today's RTM at cap, 18-23h"}
    rows = [{"name": names.get(f) or label(f), "key": f, "value": "" if values[f] is None else f"{values[f]:.4g}", "mu": round(float(mu[i]), 2),
             "mu_se": round(float(se[i]), 2), "seeds": [round(float(v), 2) for v in C[:, i]], "p_up": 0.0}
            for i, f in enumerate(model.feature_cols_)]
    rows.sort(key=lambda r: -abs(r["mu"]))
    return {"base_mu": round(float(mu[-1]), 1), "mu": round(float(mu.sum()), 1), "display": rows, "n_seeds": len(C)}


def run_oj_signal(today: dt.date | None = None, live: bool = True) -> dict:
    """Never raises: any failure is written as status ERROR with the reason (dashboard, alert); the trader then skips OJ."""
    today = today or dt.date.today()
    try:
        return _run(today, live)
    except Exception as exc:  # noqa: BLE001
        return _write(today, {"status": "ERROR", "trade_date": today.isoformat(), "reason": f"{type(exc).__name__}: {exc}",
                              "scored_at": dt.datetime.now().isoformat(timespec="seconds")})


def _run(today: dt.date, live: bool) -> dict:
    model = latest_model(today)
    iex, chk = load_complete_iex(today, live)
    ev, _ = evening_features(iex, load_psp_weighted_weather(WEATHER_DIR, PSP_DIR))
    ev = ev.filter(pl.col("p") == today)
    sig: dict = {"status": "BLOCKED", "trade_date": today.isoformat(), "model_month": model.meta.get("month"),
                 "scored_at": dt.datetime.now().isoformat(timespec="seconds"), "data_check": chk}
    if ev.is_empty():
        sig["reason"] = "missing DAM(t+1) or today's features"
    elif not chk["complete"]:  # never score on partial or stale inputs
        sig["reason"] = (f"incomplete IEX data by {DATA_WAIT_UNTIL:%H:%M}: DAM today {chk['dam_today']}, DAM tomorrow "
                         f"{chk['dam_tomorrow']}, RTM {chk['rtm_blocks']}/{RTM_BLOCKS} blocks")
    else:
        c = front_contract(today)
        ex = DhanExCom()
        if ex.traded_today(c["security_id"], today) is False:  # holiday: no intraday prices, no trade tonight
            sig.update(status="MARKET_CLOSED", reason="the contract did not trade today (holiday or no trading)")
            return _write(today, sig)
        try:
            q = ex.get_quote(c["security_id"])  # REST (retried), else the live feed's book
        except ExComError as exc:
            sig["reason"] = f"no live bid/ask: {exc}"
            return _write(today, sig)
        mid = 0.5 * (q.bid + q.ask)
        m930, src = mid_at_0930(ex._client, c["security_id"], c["trading_symbol"], today)
        sig["data_check"].update(price_0930=m930, price_0930_source=src, live_mid=round(mid, 1))
        if m930 is None or mid <= 0:
            sig["reason"] = f"today's 09:30 price: {src}" if m930 is None else "no live bid/ask"
            return _write(today, sig)
        row = add_market_features(ev.with_columns(
            pl.lit(mid).alias("p_close"), pl.lit(m930).alias("p_mid930"),
            pl.lit(c["expiry_date"]).alias("expiry"),
            pl.lit((today.year, today.month) == (c["expiry_date"].year, c["expiry_date"].month)).alias("p_in_deliv"),
            pl.lit(today + dt.timedelta(days=3 if today.weekday() == 4 else 1)).alias("exit_day")))  # holidays not known
        x = row.select(model.feature_cols_).to_numpy().astype(np.float64)[0]
        pred = float(model.predict(x.reshape(1, -1))[0])
        values = {f: (None if not np.isfinite(v) else float(v)) for f, v in zip(model.feature_cols_, x)}
        sig["features"] = values
        sig["missing_features"] = [f for f, v in values.items() if v is None]
        if sig["missing_features"]:
            sig["reason"] = f"missing inputs: {', '.join(sig['missing_features'])}"
            sig.pop("features")
            return _write(today, sig)
        sig["shap"] = explain(model, x, values)
        thr = model.config.threshold_rs_mwh
        sig.update(status="OK", pred_rs_mwh=round(pred, 1), threshold_rs_mwh=thr,
                   signal_side=int(np.sign(pred)) if abs(pred) >= thr else 0, live_mid=round(mid, 1),
                   security_id=c["security_id"], trading_symbol=c["trading_symbol"], expiry=str(c["expiry_date"]),
                   model=f"{model.name} {model.meta.get('month')}")
    return _write(today, sig)


def _write(today: dt.date, sig: dict) -> dict:
    if sig["status"] not in ("OK", "MARKET_CLOSED"):
        notify(f"OJ signal {sig['status']} for {today}: {sig.get('reason')} (no OJ trade tonight)")
    PROD_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (PROD_REPORTS_DIR / f"oj_signal_{today.isoformat()}.json").write_text(json.dumps(sig, indent=2))
    state = json.loads(OJ_STATE_PATH.read_text()) if OJ_STATE_PATH.exists() else {"closed_trades": [], "realized_net_rs": 0.0}
    state.update(open_position=None, last_signal=sig)
    OJ_STATE_PATH.write_text(json.dumps(state, indent=2))
    return sig
