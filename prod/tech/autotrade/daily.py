"""Pre-trade checks and the two daily runs (morning 09:28, evening 23:00 IST)."""

from __future__ import annotations

import datetime as dt
import json
import os
import time

from prod.tech.autotrade.orders import Broker, work_order
from prod.tech.autotrade.rules import Halt, Position, evening_action, morning_action
from prod.tech.autotrade.state import load_position, log, save_position
from prod.tech.config import PROD_REPORTS_DIR
from prod.tech.dhan_token import hours_until_expiry
from prod.tech.excom import KILL_SWITCH_PATH, _load_dotenv, delivery_month_contract
from prod.tech.notify import notify

LOTS = 1
MORNING = (dt.time(9, 30), dt.time(9, 45))   # order window start, deadline
EVENING = (dt.time(23, 0), dt.time(23, 15))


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


def wait_for_signal(today: dt.date, until: dt.time) -> dict | None:
    path = PROD_REPORTS_DIR / f"signal_{today.isoformat()}.json"
    while True:
        if path.exists():
            sig = json.loads(path.read_text())
            if sig.get("status") == "OK":
                return sig
        if dt.datetime.now().time() >= until:
            return None
        time.sleep(30)


def run(phase: str) -> str:
    """phase: 'morning' (09:28 IST) or 'evening' (23:00 IST). Returns a one-line summary."""
    _load_dotenv(override=True)  # the token renewed overnight
    today = dt.date.today()
    tag_day = f"MP{today:%y%m%d}"
    try:
        broker = Broker()
        preflight(broker)
        pos = load_position()
        contract = delivery_month_contract(today)
        sid = pos.security_id if pos else (contract or {}).get("security_id")
        if sid is None:
            return _done(phase, "NONE", "no position and no delivery-month contract", notify_it=False)
        start, deadline = MORNING if phase == "morning" else EVENING
        signal = wait_for_signal(today, until=deadline) if phase == "morning" else None
        if signal and signal.get("model_month") != f"{today:%Y-%m}":  # still trades on it; just a reminder
            notify(f"Trading on the {signal.get('model_month')} model: train and push the {today:%Y-%m} model when you can.")
        while dt.datetime.now().time() < start:
            time.sleep(5)
        if not market_open_today(broker, sid, today, until=deadline):
            return _done(phase, "NONE", "no trade today: exchange holiday (or no trading)")
        pos = reconcile(broker, pos, today)
        save_position(pos)
        if phase == "morning":
            action, why = morning_action(pos, today, signal, contract)
        else:
            action, why = evening_action(pos, today)
        deadline_dt = dt.datetime.combine(today, deadline)

        if action.startswith("ENTER"):
            side = action.split("_")[1]
            px = work_order(broker, contract["security_id"], side, LOTS, f"{tag_day}EN", deadline_dt)
            if px is None:
                return _done(phase, "ENTRY_NOT_FILLED", why)
            pos = Position(side=1 if side == "BUY" else -1, lots=LOTS, security_id=contract["security_id"],
                           symbol=contract["trading_symbol"], expiry=str(contract["expiry_date"]),
                           entry_date=today.isoformat(), entry_px=px, hold_through=today.isoformat())
            save_position(pos)
            return _done(phase, f"ENTERED {side} {LOTS} @ {px:.0f}", why)
        if action == "EXTEND":
            pos.hold_through = today.isoformat()
            save_position(pos)
        if action == "EXIT":
            side = "SELL" if pos.side > 0 else "BUY"
            px = work_order(broker, pos.security_id, side, pos.lots, f"{tag_day}{'XM' if phase == 'morning' else 'XE'}", deadline_dt)
            if px is None:
                pos.exit_overdue = True
                save_position(pos)
                return _done(phase, "EXIT_NOT_FILLED", f"{why}; position still open, retry next morning — check by hand")
            pnl = pos.side * (px - pos.entry_px) * 50 * pos.lots
            save_position(None)
            return _done(phase, f"EXITED @ {px:.0f} (entry {pos.entry_px:.0f}, ≈₹{pnl:+,.0f} before fees)", why)
        return _done(phase, action, why, notify_it=action != "NONE" or phase == "morning")
    except Halt as exc:
        return _done(phase, "HALT", str(exc))
    except Exception as exc:  # noqa: BLE001  (anything unexpected: stop and say so, never fail silently)
        return _done(phase, "ERROR", f"{type(exc).__name__}: {exc} — check the state with `job_autotrade status`")


def _done(phase: str, action: str, why: str, notify_it: bool = True) -> str:
    log(f"{phase.upper()}_{action.split()[0]}", action=action, why=why)
    msg = f"{phase}: {action} — {why}"
    if notify_it:
        notify(msg)
    return msg
