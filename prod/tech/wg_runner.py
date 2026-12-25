"""Paper-trading orchestration for WeekGap (WeekPulse 7-day model vs futures-implied rest-of-month DAM).

Entry  10:00 IST (after MorningPulse's inputs are ready): score WeekPulse, compute S and the |S| threshold, open a
       1-lot PAPER position at the live bid/ask if the rule fires.
Exit   at the evening close (~23:20 IST) of the 2nd trading day after entry, at the live bid/ask.
Never places orders. Independent of MorningPulse (`open_position.json`) and OvernightJump (`oj_state.json`).

State   data/prod_runs/wg_state.json        open paper position, last signal, closed trades
History data/prod_runs/wg_gap_history.parquet  S per signal day (backtest seed + live), for the expanding median
Signals data/prod_runs/wg_signal_<date>.json
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import polars as pl

from prod.quant.execution_strategy.week_gap import WeekGapStrategy, trading_days_between
from prod.quant.fair_value import month_state
from prod.quant.features import INDIA_HOLIDAYS, build_feature_table
from prod.quant.models import DeltaDAMModel
from prod.quant.week_features import WEATHER_WINDOW_COLS, WEEK_K, build_week_table, join_week_features
from prod.tech.config import CONTRACT, DATA_DIR, IEX_DIR, MCX_CACHE_DIR, MODEL_ARTIFACT_DIR, PROD_REPORTS_DIR, PSP_DIR, WEATHER_DIR
from prod.tech.costs import exact_rt_fee_rs
from prod.tech.data_feeds import load_iex_bundle, load_psp_weighted_weather, validate_morning_readiness, validate_weather_readiness

WG_MODEL_PREFIX = "week_pulse_monthly"
WG_LATEST_NAME = "week_pulse_latest.pkl"
WG_LATEST_PKL = MODEL_ARTIFACT_DIR / WG_LATEST_NAME
WG_STATE_PATH = PROD_REPORTS_DIR / "wg_state.json"
WG_HISTORY_PATH = PROD_REPORTS_DIR / "wg_gap_history.parquet"
WG_OOF_PATH = MCX_CACHE_DIR / "week_pulse_oof_monthly.parquet"
FV_SNAPSHOTS = DATA_DIR / "datasets" / "fair_value_snapshots.parquet"  # research snapshots (tick data), seed only
LIVE_FEED_DIR = DATA_DIR / "mcx" / "live_feed"
QUOTE_MAX_AGE_MIN = 15


# ------------------------------------------------------------------ state & history
def _load_state() -> dict:
    if WG_STATE_PATH.exists():
        return json.loads(WG_STATE_PATH.read_text(encoding="utf-8"))
    return {"open_position": None, "last_signal": None, "closed_trades": [], "realized_net_rs": 0.0}


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _save_state(state: dict) -> None:
    _atomic_write(WG_STATE_PATH, json.dumps(state, indent=2))


def load_gap_history() -> pl.DataFrame:
    if WG_HISTORY_PATH.exists():
        return pl.read_parquet(WG_HISTORY_PATH).sort("date")
    return pl.DataFrame(schema={"date": pl.Date, "gap": pl.Float64, "source": pl.String})


def _upsert_history(date: dt.date, gap: float, source: str) -> None:
    h = load_gap_history().filter(pl.col("date") != date)
    row = pl.DataFrame({"date": [date], "gap": [float(gap)], "source": [source]})
    out = pl.concat([h, row]).sort("date")
    tmp = WG_HISTORY_PATH.with_suffix(".parquet.tmp")
    out.write_parquet(tmp)
    tmp.replace(WG_HISTORY_PATH)


def seed_gap_history(oof_path: Path = WG_OOF_PATH, fv_path: Path = FV_SNAPSHOTS) -> dict:
    """Seed the |S| history with walk-forward OOF signal days (10:00 delivery-month snapshots). Live rows are kept."""
    if not oof_path.exists() or not fv_path.exists():
        return {"status": "SKIPPED", "reason": f"need {oof_path.name} and {fv_path.name}"}
    oof = pl.read_parquet(oof_path).select("date", "mu")
    fv = pl.read_parquet(fv_path).filter(pl.col("snap_min") == 600).select("date", "implied_vwap_r")
    dam = load_iex_bundle(IEX_DIR)["dam_daily"].select("date", pl.col("mcp_rs_mwh").alias("dam_t"))
    seed = (oof.join(fv, on="date").join(dam, on="date")
            .select("date", (pl.col("dam_t") + pl.col("mu") - pl.col("implied_vwap_r")).alias("gap"), pl.lit("backtest_oof").alias("source"))
            .drop_nulls())
    live = load_gap_history().filter(pl.col("source") == "live")
    out = pl.concat([seed.filter(~pl.col("date").is_in(live["date"].to_list())), live]).sort("date")
    WG_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(WG_HISTORY_PATH)
    return {"status": "SEEDED", "rows": out.height, "backtest_rows": seed.height, "live_rows": live.height,
            "median_abs_gap": round(float(out["gap"].abs().median()), 1), "range": [str(out["date"].min()), str(out["date"].max())]}


# ------------------------------------------------------------------ contract & quotes
def delivery_contract(trade_date: dt.date) -> dict | None:
    """Dhan scrip of the contract whose delivery month is `trade_date`'s month (and not yet expired)."""
    from prod.tech.excom import load_elecdmbl_scrips

    for s in load_elecdmbl_scrips().values():
        exp = dt.date.fromisoformat(s["expiry"][:10])
        if (exp.year, exp.month) == (trade_date.year, trade_date.month) and exp > trade_date:
            return {**s, "expiry_date": exp}
    return None


def _feed_quote(symbol: str, day: dt.date, max_age_min: float | None) -> tuple[float, float, str] | None:
    """Last two-sided L1 from the local live-feed parquet (written by mcx-live-feed), if fresh enough."""
    path = LIVE_FEED_DIR / day.isoformat() / f"{symbol}.parquet"
    if not path.exists():
        return None
    df = pl.read_parquet(path, columns=["recv_ts", "depth"]).sort("recv_ts")
    for r in df.tail(500).reverse().iter_rows(named=True):
        lv = (r["depth"] or [None])[0]
        if not lv:
            continue
        b, a = float(lv["bid_price"] or 0), float(lv["ask_price"] or 0)
        if b > 0 and a >= b:
            ts = dt.datetime.fromisoformat(r["recv_ts"])
            if max_age_min is not None and (dt.datetime.now() - ts).total_seconds() > 60 * max_age_min:
                return None
            return b, a, f"live_feed {r['recv_ts']}"
    return None


def live_quote(contract: dict, day: dt.date, *, bid: float | None = None, ask: float | None = None) -> tuple[float, float, str]:
    if bid is not None and ask is not None:
        return float(bid), float(ask), "manual"
    q = _feed_quote(contract["trading_symbol"], day, QUOTE_MAX_AGE_MIN)
    if q:
        return q
    from prod.tech.excom import DhanExCom

    lq = DhanExCom().get_quote(contract["security_id"])
    if not (lq.bid and lq.ask):
        raise RuntimeError(f"No two-sided quote for {contract['trading_symbol']}")
    return float(lq.bid), float(lq.ask), "dhan_quote"


# ------------------------------------------------------------------ entry
def run_wg_entry(trade_date: dt.date | None = None, *, bid: float | None = None, ask: float | None = None,
                 artifact: Path = WG_LATEST_PKL) -> dict:
    t = trade_date or dt.date.today()
    base = {"strategy": "ELECDMBL_WeekGap_Paper", "trade_date": t.isoformat()}
    if t.isoweekday() >= 6:
        return {**base, "status": "WEEKEND_CLOSED"}
    c0 = delivery_contract(t)
    if c0 is not None and bid is None and not _is_trading_day(t, c0["security_id"]):
        return {**base, "status": "MARKET_CLOSED", "reason": "the contract has not traded today (holiday or no trading)"}
    if not artifact.exists():
        return {**base, "status": "NO_MODEL", "reason": f"Missing {artifact}. Run: uv run python -m prod.jobs.training.train_week_model"}

    iex = load_iex_bundle(IEX_DIR)
    wx = load_psp_weighted_weather(WEATHER_DIR, PSP_DIR)
    for ok, msg in (validate_morning_readiness(iex["rtm_15min"], t), validate_weather_readiness(wx, t)):
        if not ok:
            return {**base, "status": "BLOCKED", "reason": msg}

    week_raw = build_week_table(iex, k=WEEK_K).filter(pl.col("date") == t)
    if week_raw.is_empty():
        return {**base, "status": "BLOCKED", "reason": f"No DAM for {t} (week table ends {build_week_table(iex)['date'].max()})"}
    miss = [c for c in WEATHER_WINDOW_COLS if week_raw[c][0] is None]
    if miss:
        return {**base, "status": "BLOCKED", "reason": f"Missing 7-day weather forecasts {miss} (refresh weather to today+7)"}

    model = DeltaDAMModel.load(artifact)
    cols = model.meta["feature_cols"]
    feats, _, _ = build_feature_table(iex, wx, require_target=False, live_date=t)
    row = join_week_features(feats, week_raw).filter(pl.col("date") == t)
    if row.is_empty():
        return {**base, "status": "BLOCKED", "reason": "No feature row for today"}
    pred = model.predict_distribution(row.select(cols).to_numpy().astype(np.float64),
                                      vol14=row["vol14_ddam"].to_numpy().astype(np.float64),
                                      cap_frac=row["d15_cap_frac"].to_numpy().astype(np.float64))
    mu, sd = float(pred.mean[0]), float(pred.std[0])
    q10, q50, q90 = np.percentile(pred.samples[0], [10, 50, 90])

    contract = delivery_contract(t)
    dam_t = float(iex["dam_daily"].filter(pl.col("date") == t)["mcp_rs_mwh"][0])
    ms = month_state(iex["dam_daily"], t)
    state = _load_state()
    is_flat = state.get("open_position") is None
    hist = load_gap_history().filter(pl.col("date") < t)
    strat = WeekGapStrategy()

    sig = {**base, "status": "OK", "scored_at": dt.datetime.now().isoformat(timespec="seconds"),
           "model": WG_LATEST_NAME, "model_month": model.meta.get("month"),
           "dam_t": round(dam_t, 2), "mu_week": round(mu, 1), "sd_week": round(sd, 1),
           "week_avg_forecast": round(dam_t + mu, 1), "q10_q50_q90": [round(float(x), 1) for x in (q10, q50, q90)],
           "mtd_vwap": round(ms.mtd_vwap, 1), "days_left": ms.n_rem, "history_days": hist.height}
    if contract is None:
        dec = strat.evaluate(float("nan"), hist["gap"].abs().to_numpy(), is_flat=is_flat, in_delivery_month=False, trading_days_before_expiry=0)
        sig.update({"ticker": None, "signal_side": 0, "signal_reason": "no delivery-month contract"})
    else:
        b, a, src = live_quote(contract, t, bid=bid, ask=ask)
        mid = 0.5 * (b + a)
        implied = ms.implied_remaining(mid)
        gap = dam_t + mu - implied
        n_td = trading_days_between(t, contract["expiry_date"], INDIA_HOLIDAYS)
        dec = strat.evaluate(gap, hist["gap"].abs().to_numpy(), is_flat=is_flat, in_delivery_month=True, trading_days_before_expiry=n_td)
        sig.update({"ticker": contract["trading_symbol"], "bid": b, "ask": a, "quote_src": src, "futures_mid": round(mid, 2),
                    "implied_rest_of_month": round(implied, 1), "fair_ddr_from_forecast": round(ms.fair_ddr(dam_t + mu), 1),
                    "gap_S": round(gap, 1), "threshold": None if dec.threshold_rs_mwh is None else round(dec.threshold_rs_mwh, 1),
                    "signal_side": dec.side, "signal_reason": dec.reason, "trading_days_before_expiry": n_td})
        _upsert_history(t, gap, "live")
        if dec.side != 0:
            state["open_position"] = {
                "strategy_id": strat.config.strategy_id, "ticker": contract["trading_symbol"], "security_id": contract["security_id"],
                "side": dec.side, "lots": strat.config.lots, "entry_date": t.isoformat(),
                "entry_ts": dt.datetime.now().isoformat(timespec="seconds"), "entry_px": a if dec.side > 0 else b,
                "gap_S": round(gap, 1), "threshold": round(dec.threshold_rs_mwh, 1),
                "hold_trading_days": strat.config.hold_trading_days, "days_held": 0, "last_counted": None,
                "planned_exit": f"close of trading day #{strat.config.hold_trading_days} after {t.isoformat()}",
            }
    state["last_signal"] = sig
    _save_state(state)
    _atomic_write(PROD_REPORTS_DIR / f"wg_signal_{t.isoformat()}.json", json.dumps(sig, indent=2))
    return sig


# ------------------------------------------------------------------ exit
def _is_trading_day(day: dt.date, security_id: str) -> bool:
    """Did the contract trade on `day` (Dhan 1-minute candles)? If Dhan cannot say: weekdays minus India holidays.

    (Not the live-feed folder: the feed reconnects and stores the last book on closed days too.)"""
    from prod.tech.excom import DhanExCom

    try:
        traded = DhanExCom().traded_today(security_id, day)
    except Exception:  # noqa: BLE001
        traded = None
    if traded is not None:
        return traded
    return day.isoweekday() <= 5 and day not in INDIA_HOLIDAYS


def run_wg_close(day: dt.date | None = None, *, bid: float | None = None, ask: float | None = None) -> dict:
    """Evening job: count today as a holding day; on the last one close the paper position at the live bid/ask."""
    d = day or dt.date.today()
    state = _load_state()
    pos = state.get("open_position")
    if not pos:
        return {"status": "FLAT", "date": d.isoformat()}
    if d <= dt.date.fromisoformat(pos["entry_date"]) or pos.get("last_counted") == d.isoformat():
        return {"status": "HOLD", "date": d.isoformat(), "days_held": pos["days_held"]}
    if not _is_trading_day(d, pos["security_id"]):
        return {"status": "HOLD", "date": d.isoformat(), "reason": "not a trading day", "days_held": pos["days_held"]}
    pos["days_held"] = int(pos["days_held"]) + 1
    pos["last_counted"] = d.isoformat()
    if pos["days_held"] < int(pos["hold_trading_days"]):
        _save_state(state)
        return {"status": "HOLD", "date": d.isoformat(), "days_held": pos["days_held"]}

    contract = {"trading_symbol": pos["ticker"], "security_id": pos["security_id"]}
    b, a, src = live_quote(contract, d, bid=bid, ask=ask)
    side, ep, lots = int(pos["side"]), float(pos["entry_px"]), int(pos["lots"])
    xp = b if side > 0 else a
    fee = exact_rt_fee_rs(ep if side > 0 else xp, xp if side > 0 else ep, lots=lots)
    net = side * (xp - ep) * CONTRACT.lot_mwh * lots - fee
    trade = {**pos, "exit_ts": dt.datetime.now().isoformat(timespec="seconds"), "exit_px": round(xp, 2), "quote_src": src,
             "fee_rs": round(fee, 2), "net_rs": round(net, 2)}
    state["open_position"] = None
    state.setdefault("closed_trades", []).append(trade)
    state["realized_net_rs"] = round(sum(float(x["net_rs"]) for x in state["closed_trades"]), 2)
    _save_state(state)
    return {"status": "PAPER_CLOSED", "trade": trade}
