"""Pre-trade checks and the two daily runs.

Morning (09:28 IST): exit last night's OJ lot (or keep it as a MorningPulse trade), then MorningPulse enter/extend/exit.
Evening (23:00 IST): MorningPulse scheduled exit, then an OvernightJump entry at ~23:20 if flat.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import time

from prod.tech.autotrade.orders import Broker, work_order
from prod.tech.autotrade.rules import Halt, Position, evening_action, morning_action, oj_action
from prod.tech.autotrade.state import load_position, log, save_position
from prod.tech.config import PROD_REPORTS_DIR
from prod.tech.dhan_token import hours_until_expiry
from prod.tech.excom import KILL_SWITCH_PATH, _load_dotenv, delivery_month_contract
from prod.tech.notify import notify

LOTS = 1
MORNING = (dt.time(9, 30), dt.time(9, 50))   # order window start, deadline
OJ_EXIT_BY = dt.time(9, 40)                  # last night's OJ lot is out by then, leaving MorningPulse 10 minutes
EVENING = (dt.time(23, 0), dt.time(23, 12))  # MorningPulse exit
OJ_ENTRY = (dt.time(23, 15), dt.time(23, 27))


def preflight(broker) -> None:
    if KILL_SWITCH_PATH.exists() or os.environ.get("EXCOM_KILL_SWITCH") == "1":
        raise Halt("kill switch is on")
    hours = hours_until_expiry(os.environ.get("DHAN_ACCESS_TOKEN", ""))
    if hours is None or hours < 1:
        raise Halt(f"Dhan token has {hours} h left; the renewal daemon should have renewed it")
    ok, why = broker.ex.orders_allowed()
    if not ok:
        raise Halt(f"Dhan does not accept orders from this server: {why}")


def market_open_today(broker, sid: str, today: dt.date, until: dt.time) -> bool:
    """True once the contract trades today (checked until `until`). Weekends and exchange holidays come out False.

    (Not the live-feed file: the feed reconnects at midnight and stores a snapshot even on closed days.)
    """
    while True:
        if broker.quote(sid).last_trade_time[:10] == today.strftime("%d/%m/%Y"):  # e.g. "24/12/2026 20:38:30"
            return True
        if dt.datetime.now().time() >= until:
            return False
        time.sleep(30)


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
    """phase: 'morning' or 'evening'. Returns a one-line summary of the last step."""
    _load_dotenv(override=True)  # the token renewed overnight
    today = dt.date.today()
    try:
        broker = Broker()
        preflight(broker)
        pos = load_position()
        contract = delivery_month_contract(today)
        sid = pos.security_id if pos else (contract or {}).get("security_id")
        if sid is None and phase == "morning":
            return _done(phase, "NONE", "no position and no delivery-month contract", notify_it=False)
        if phase == "morning":
            return _morning(broker, pos, contract, sid, today)
        return _evening(broker, pos, sid, today)
    except Halt as exc:
        return _done(phase, "HALT", str(exc))
    except Exception as exc:  # noqa: BLE001  (anything unexpected: stop and say so, never fail silently)
        return _done(phase, "ERROR", f"{type(exc).__name__}: {exc} — check the state with `job_autotrade status`")


def _morning(broker, pos, contract, sid, today) -> str:
    holding_oj = pos is not None and pos.strategy == "OJ"
    signal = wait_for_signal(today, until=MORNING[0] if holding_oj else MORNING[1])
    if signal and signal.get("model_month") != f"{today:%Y-%m}":  # still trades on it; just a reminder
        notify(f"Trading on the {signal.get('model_month')} model: train and push the {today:%Y-%m} model when you can.")
    wait_until(MORNING[0])
    if not market_open_today(broker, sid, today, until=MORNING[1]):
        return _done("morning", "NONE", "no trade today: exchange holiday (or no trading)")
    pos = reconcile(broker, pos, today)
    save_position(pos)
    action, why = morning_action(pos, today, signal, contract)
    if action == "CONVERT":
        pos.strategy, pos.hold_through, pos.entry_date = "MP", today.isoformat(), today.isoformat()
        save_position(pos)
        return _done("morning", "CONVERT", why)
    if action == "EXIT_OJ":
        if not _exit(broker, pos, "OX", OJ_EXIT_BY, "morning", why):
            return "morning: OJ exit not filled"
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


def _evening(broker, pos, sid, today) -> str:
    # Flat: nothing to do before the OJ signal (~23:10). Holding: the MorningPulse exit at 23:00 comes first.
    oj = wait_for_signal(today, until=dt.time(23, 22), prefix="oj_signal") if pos is None else None
    sid = sid or (oj or {}).get("security_id")
    if sid is None:
        return _done("evening", "NONE", "no position and no OJ signal", notify_it=False)
    wait_until(EVENING[0])
    if not market_open_today(broker, sid, today, until=EVENING[1]):
        return _done("evening", "NONE", "no trade today: exchange holiday (or no trading)")
    pos = reconcile(broker, pos, today)
    save_position(pos)
    action, why = evening_action(pos, today)
    if action == "EXIT" and not _exit(broker, pos, "XE", EVENING[1], "evening", why):
        return "evening: exit not filled, no OJ tonight"
    if action == "EXIT":
        pos = None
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
