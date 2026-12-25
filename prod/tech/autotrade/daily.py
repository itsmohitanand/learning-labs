"""Pre-trade checks and the three daily runs.

Morning (09:28 IST): exit last night's OJ lot or a DAM15 lot (or keep it as a MorningPulse trade), then MorningPulse.
Afternoon (15:25 IST): exit yesterday's DAM15 lot at 15:30 (or hold it if today's DAM15 is on the same side); if flat, fetch
  tomorrow's IEX DAM from 15:55 and trade only if it is out by 16:00 (entry at 16:00); at 18:00 fetch it once more for the record.
Evening (23:00 IST): MorningPulse scheduled exit, then an OvernightJump entry at ~23:20 if flat.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import time

from prod.tech.autotrade.orders import Broker, work_order
from prod.tech.autotrade.rules import Halt, Position, dam15_action, evening_action, hand_to_oj, morning_action, oj_action
from prod.tech.autotrade.state import load_position, log, save_position
from prod.tech.config import PROD_REPORTS_DIR
from prod.tech.dhan_token import hours_until_expiry
from prod.tech.excom import KILL_SWITCH_PATH, _load_dotenv, delivery_month_contract
from prod.tech.notify import notify
from prod.tech.oj_runner import front_contract
from prod.tech.scrapers.fetch_iex_dam import fetch_range, parse_iex_date

LOTS = 1
MORNING = (dt.time(9, 30), dt.time(9, 50))   # order window start, deadline
OJ_EXIT_BY = dt.time(9, 40)                  # last night's OJ lot is out by then, leaving MorningPulse 10 minutes
EVENING = (dt.time(23, 0), dt.time(23, 17))  # MorningPulse exit
OJ_SIGNAL_BY = dt.time(23, 10)               # an exit due tonight waits this long for OJ (same side: no orders at all)
OJ_ENTRY = (dt.time(23, 15), dt.time(23, 27))
# DAM15 (backtest: 16:00 entry; 15:00-20:00 all worked). IEX usually publishes tomorrow's DAM ~13:00-15:00, later on holidays.
D15_EXIT = (dt.time(15, 30), dt.time(15, 45))  # yesterday's DAM15 lot
D15_FETCH_AT = dt.time(15, 55)                 # first IEX fetch for today's signal (retried every minute)
D15_DATA_BY = dt.time(16, 0)                   # tomorrow's DAM must be out by then to trade today
D15_ENTRY = dt.time(16, 0)
D15_ENTRY_MINUTES = 15                         # order window after the entry time
D15_RECHECK = dt.time(18, 0)                   # one more fetch, only to record tomorrow's DAM (dashboard)


def preflight(broker) -> None:
    if KILL_SWITCH_PATH.exists() or os.environ.get("EXCOM_KILL_SWITCH") == "1":
        raise Halt("kill switch is on")
    hours = hours_until_expiry(os.environ.get("DHAN_ACCESS_TOKEN", ""))
    if hours is None or hours < 1:
        raise Halt(f"Dhan token has {hours} h left; the renewal daemon should have renewed it")
    ok, why = broker.ex.orders_allowed()
    if not ok:
        raise Halt(f"Dhan does not accept orders from this server: {why}")


def market_open_today(broker, sid: str, today: dt.date, until: dt.time) -> bool | None:
    """True once the contract trades today, False on a closed day (weekend, exchange holiday), None if Dhan's market
    data cannot tell (checked every 30 s until `until`).

    Two independent sources, because Dhan's quote servers can be down, especially on closed days: the REST quote's
    last-trade date, then the 1-minute candles (a separate service). The live feed cannot tell: its packets carry no
    date and it re-sends the last book on every reconnect, even on holidays.
    """
    while True:
        try:
            q = broker.quote(sid)
            if getattr(q, "source", "dhan") == "dhan" and q.last_trade_time[:10] == today.strftime("%d/%m/%Y"):
                return True  # e.g. "24/12/2026 20:38:30"
        except Exception as exc:  # noqa: BLE001  (quote servers down: the candles decide)
            log("QUOTE_DOWN", why=str(exc)[:300])
        traded = broker.traded_today(sid, today)
        if traded:
            return True
        if dt.datetime.now().time() >= until:
            return False if traded is False else None
        time.sleep(30)


def closed_or_unknown(phase: str, is_open: bool | None) -> str:
    if is_open is False:
        return _done(phase, "NONE", "market closed today (holiday or no trading): nothing to do", notify_it=False)
    return _done(phase, "NONE", "Dhan market data is down (quotes and candles): no trade this run; positions unchanged")


def reconcile(broker, pos: Position | None, today: dt.date) -> Position | None:
    """Dhan's ELECDMBL position must match the state file; Dhan is the truth."""
    net, want = broker.net_lots(), (pos.side * pos.lots if pos else 0)
    if net == want:
        return pos
    if pos and net == 0:
        why = "settled at expiry" if today > dt.date.fromisoformat(pos.expiry) else "closed outside the auto-trader"
        notify(f"Position {pos.symbol} {pos.side * pos.lots:+d} lot is gone at the broker ({why}); state cleared.")
        return None
    raise Halt(f"Dhan shows {net:+d} lots but the auto-trader expects {want:+d}. Fix by hand, or hand it over "
               f"with `python -m prod.jobs.local.job_autotrade adopt`.")


def wait_for_signal(today: dt.date, until: dt.time, prefix: str = "signal") -> dict | None:
    path = PROD_REPORTS_DIR / f"{prefix}_{today.isoformat()}.json"
    while True:
        if path.exists():
            sig = json.loads(path.read_text())
            if sig.get("status") == "OK":
                return sig
        if dt.datetime.now().time() >= until:
            return None
        time.sleep(30)


def wait_until(t: dt.time) -> None:
    while dt.datetime.now().time() < t:
        time.sleep(5)


def run(phase: str) -> str:
    """phase: 'morning', 'afternoon' or 'evening'. Returns a one-line summary of the last step."""
    _load_dotenv(override=True)  # the token renewed overnight
    today = dt.date.today()
    try:
        broker = Broker()
        preflight(broker)
        pos = load_position()
        contract = delivery_month_contract(today)
        sid = pos.security_id if pos else (contract or {}).get("security_id")
        if sid is None and phase == "morning" and not (pos and pos.strategy == "D15"):
            return _done(phase, "NONE", "no position and no delivery-month contract", notify_it=False)
        if phase == "morning":
            return _morning(broker, pos, contract, sid, today)
        if phase == "afternoon":
            return _afternoon(broker, pos, today)
        return _evening(broker, pos, sid, today)
    except Halt as exc:
        return _done(phase, "HALT", str(exc))
    except Exception as exc:  # noqa: BLE001  (anything unexpected: stop and say so, never fail silently)
        return _done(phase, "ERROR", f"{type(exc).__name__}: {exc} — check the state with `job_autotrade status`")


def _morning(broker, pos, contract, sid, today) -> str:
    holding_oj = pos is not None and pos.strategy in ("OJ", "D15")  # its exit (if MP fires) must be done by 09:40
    signal = wait_for_signal(today, until=MORNING[0] if holding_oj else MORNING[1])
    if signal and signal.get("model_month") != f"{today:%Y-%m}":  # still trades on it; just a reminder
        notify(f"Trading on the {signal.get('model_month')} model: train and push the {today:%Y-%m} model when you can.")
    wait_until(MORNING[0])
    is_open = market_open_today(broker, sid, today, until=MORNING[1])
    if not is_open:
        return closed_or_unknown("morning", is_open)
    pos = reconcile(broker, pos, today)
    save_position(pos)
    action, why = morning_action(pos, today, signal, contract)
    if action == "CONVERT":
        pos.strategy, pos.hold_through, pos.entry_date = "MP", today.isoformat(), today.isoformat()
        save_position(pos)
        return _done("morning", "CONVERT", why)
    if action in ("EXIT_OJ", "EXIT_D15"):
        if not _exit(broker, pos, "OX" if action == "EXIT_OJ" else "DM", OJ_EXIT_BY, "morning", why):
            return f"morning: {pos.strategy} exit not filled"
        pos = None
        signal = signal or wait_for_signal(today, until=MORNING[1])
        action, why = morning_action(None, today, signal, contract)
    if action.startswith("ENTER"):
        return _enter(broker, action, contract, "EN", MORNING[1], "MP", "morning", why)
    if action == "EXTEND":
        pos.hold_through = today.isoformat()
        save_position(pos)
    if action == "EXIT":
        _exit(broker, pos, "XM", MORNING[1], "morning", why)
        return "morning: exit"
    return _done("morning", action, why)


def fetch_dam(today: dt.date) -> tuple[float | None, float | None]:
    """IEX DAM daily MCP for today and tomorrow (None if not published yet). Light: one page, two rows."""
    try:
        recs = fetch_range("DAILY", today, today + dt.timedelta(days=1), 366, delay=0.0)
    except Exception:  # noqa: BLE001  (IEX down: try again on the next poll)
        return None, None
    mcp = {parse_iex_date(r["date"]): float(r["mcp"]) for r in recs if r.get("mcp") and float(r.get("mcv") or 0) > 0}
    return mcp.get(today), mcp.get(today + dt.timedelta(days=1))


def wait_for_dam(today: dt.date, until: dt.time, every: float = 60.0) -> tuple[float | None, float | None, str | None]:
    """Poll IEX every `every` s until tomorrow's DAM is out or `until` -> (dam_today, dam_tomorrow, first-seen time)."""
    while True:
        d0, d1 = fetch_dam(today)
        if d0 is not None and d1 is not None:
            return d0, d1, dt.datetime.now().strftime("%H:%M")
        if dt.datetime.now().time() >= until:
            return d0, None, None
        time.sleep(every)


def _log_dam(d0, d1, seen, **extra) -> None:
    log("DAM15_SIGNAL", dam_today=d0, dam_tomorrow=d1, first_seen=seen, checked_at=dt.datetime.now().strftime("%H:%M"), **extra)


def _afternoon(broker, pos, today) -> str:
    res = _afternoon_trade(broker, pos, today)
    wait_until(D15_RECHECK)  # record tomorrow's DAM even if it came after 16:00 (no trading on it)
    d0, d1 = fetch_dam(today)
    _log_dam(d0, d1, None, note=f"{D15_RECHECK:%H:%M} check, record only")
    return res


def _afternoon_trade(broker, pos, today) -> str:
    front = front_contract(today)
    if pos is not None and pos.strategy == "D15" and pos.entry_date < today.isoformat():  # yesterday's DAM15 lot
        d0, d1, seen = wait_for_dam(today, until=D15_EXIT[0])
        _log_dam(d0, d1, seen)
        wait_until(D15_EXIT[0])
        is_open = market_open_today(broker, pos.security_id, today, until=D15_EXIT[1])
        if not is_open:
            return closed_or_unknown("afternoon", is_open)
        pos = reconcile(broker, pos, today)
        save_position(pos)
        if pos is not None:
            action, why = dam15_action(pos, today, d0, d1, front)
            if action == "EXTEND":
                pos.entry_date = today.isoformat()
                save_position(pos)
                return _done("afternoon", "D15 EXTEND", why)
            if not _exit(broker, pos, "DX", D15_EXIT[1], "afternoon", why):
                return "afternoon: DAM15 exit not filled"
            pos = None
    wait_until(D15_FETCH_AT)
    d0, d1, seen = wait_for_dam(today, until=D15_DATA_BY)
    _log_dam(d0, d1, seen)
    if pos is not None:  # the lot belongs to another strategy: no trade, the numbers are recorded
        return _done("afternoon", "NONE", f"holding a {pos.strategy} position: no DAM15 today", notify_it=False)
    if d1 is None:
        return _done("afternoon", "NONE", f"tomorrow's DAM not out by {D15_DATA_BY:%H:%M}: no DAM15 today", notify_it=False)
    action, why = dam15_action(None, today, d0, d1, front)
    if not action.startswith("ENTER"):
        return _done("afternoon", "NONE", why)
    start = max(D15_ENTRY, dt.datetime.now().time())  # 16:00 (a DAM seen right at 16:00 enters a moment later)
    wait_until(start)
    is_open = market_open_today(broker, front["security_id"], today, until=dt.time(16, 5))
    if not is_open:
        return closed_or_unknown("afternoon", is_open)
    reconcile(broker, None, today)  # must be flat at the broker too
    deadline = (dt.datetime.combine(today, start) + dt.timedelta(minutes=D15_ENTRY_MINUTES)).time()
    return _enter(broker, action, front, "DE", deadline, "D15", "afternoon", why + (f"; DAM seen {seen}" if seen else ""))


def _evening(broker, pos, sid, today) -> str:
    # Flat: nothing to do before the OJ signal (~23:07). An exit due tonight first waits for OJ (until 23:10): if OJ wants
    # the same side and contract, the lot is simply kept as tonight's OJ trade (no sell-and-buy-back).
    exit_due = pos is not None and evening_action(pos, today)[0] == "EXIT"
    oj = (wait_for_signal(today, until=dt.time(23, 22), prefix="oj_signal") if pos is None
          else wait_for_signal(today, until=OJ_SIGNAL_BY, prefix="oj_signal") if exit_due else None)
    sid = sid or (oj or {}).get("security_id")
    if sid is None:
        return _done("evening", "NONE", "no position and no OJ signal", notify_it=False)
    wait_until(EVENING[0])
    is_open = market_open_today(broker, sid, today, until=EVENING[1])
    if not is_open:
        return closed_or_unknown("evening", is_open)
    pos = reconcile(broker, pos, today)
    save_position(pos)
    action, why = evening_action(pos, today)
    if action == "EXIT" and hand_to_oj(pos, oj):
        was = pos.strategy
        pos.strategy, pos.entry_date, pos.hold_through, pos.exit_overdue = "OJ", today.isoformat(), today.isoformat(), False
        save_position(pos)
        return _done("evening", "HANDOVER", f"{was} exit due, but OJ fires the same way (₹{oj['pred_rs_mwh']:+.0f}): "
                                            f"lot kept as tonight's OJ trade, no orders")
    if action == "EXIT" and not _exit(broker, pos, "XE", EVENING[1], "evening", why):
        return "evening: exit not filled, no OJ tonight"
    if action == "EXIT":
        pos = None
    if pos is not None:  # still holding (MP to a later close, DAM15 to tomorrow 15:30): no OJ tonight, nothing to wait for
        return _done("evening", "NONE", why, notify_it=False)
    if oj is None:
        oj = wait_for_signal(today, until=dt.time(23, 22), prefix="oj_signal")
    action, why = oj_action(pos, oj)
    if not action.startswith("ENTER"):
        return _done("evening", "NONE", why, notify_it=pos is not None or (oj or {}).get("status") != "OK")
    wait_until(OJ_ENTRY[0])
    c = {"security_id": oj["security_id"], "trading_symbol": oj["trading_symbol"], "expiry_date": oj["expiry"]}
    return _enter(broker, action, c, "OE", OJ_ENTRY[1], "OJ", "evening", why)


def _enter(broker, action, contract, leg, deadline, strategy, phase, why) -> str:
    today = dt.date.today()
    side = action.split("_")[1]
    px = work_order(broker, contract["security_id"], side, LOTS, f"MP{today:%y%m%d}{leg}", dt.datetime.combine(today, deadline))
    if px is None:
        return _done(phase, f"{strategy}_ENTRY_NOT_FILLED", why)
    save_position(Position(side=1 if side == "BUY" else -1, lots=LOTS, security_id=contract["security_id"],
                           symbol=contract["trading_symbol"], expiry=str(contract["expiry_date"]), entry_date=today.isoformat(),
                           entry_px=px, hold_through=today.isoformat(), strategy=strategy))
    return _done(phase, f"{strategy} ENTERED {side} {LOTS} @ {px:.0f}", why)


def _exit(broker, pos, leg, deadline, phase, why) -> bool:
    today = dt.date.today()
    side = "SELL" if pos.side > 0 else "BUY"
    px = work_order(broker, pos.security_id, side, pos.lots, f"MP{today:%y%m%d}{leg}", dt.datetime.combine(today, deadline))
    if px is None:
        pos.exit_overdue = True
        save_position(pos)
        _done(phase, f"{pos.strategy}_EXIT_NOT_FILLED", f"{why}; position still open, retried next run — check by hand")
        return False
    save_position(None)
    pnl = pos.side * (px - pos.entry_px) * 50 * pos.lots
    _done(phase, f"{pos.strategy} EXITED @ {px:.0f} (entry {pos.entry_px:.0f}, ≈₹{pnl:+,.0f} before fees)", why)
    return True


def _done(phase: str, action: str, why: str, notify_it: bool = True) -> str:
    log(f"{phase.upper()}_{action.split()[0]}", action=action, why=why)
    msg = f"{phase}: {action} — {why}"
    if notify_it:
        notify(msg)
    return msg
