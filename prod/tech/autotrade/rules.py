"""Strategy rules as pure functions: what to do this morning / afternoon / evening, and at what limit price."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

from prod.quant.execution_strategy import MorningPulseConfig, MorningPulseStrategy

STRATEGY = MorningPulseStrategy(MorningPulseConfig())
DAM15_THRESHOLD = 500.0  # ₹/MWh: |DAM(tomorrow) - DAM(today)| needed for a DAM15 trade


class Halt(RuntimeError):
    """Something is not as expected: stop and alert, never guess."""


@dataclass
class Position:
    side: int            # +1 long, -1 short
    lots: int
    security_id: str
    symbol: str
    expiry: str          # contract expiry date (ISO)
    entry_date: str
    entry_px: float
    hold_through: str    # MP: exit at the close of the first trading day AFTER this date
    exit_overdue: bool = False
    strategy: str = "MP"  # "MP" (MorningPulse), "OJ" (OvernightJump: exit at the next trading day's 09:30)
    #                       or "D15" (DAM15: exit at the next trading day's 15:30)


def strong_side(signal: dict | None) -> int:
    """+1/-1 if today's signal passes the MorningPulse entry rule, else 0."""
    if not signal or signal.get("status") != "OK":
        return 0
    return STRATEGY.evaluate_day(mu=signal["mu_rs_mwh"], sd=signal["sd_rs_mwh"], p_win=signal["p_win"],
                                 in_delivery_month=bool(signal["in_delivery_month"]), is_flat=True).side


def morning_action(pos: Position | None, today: dt.date, signal: dict | None, contract: dict | None) -> tuple[str, str]:
    """-> (ENTER_BUY | ENTER_SELL | EXIT | EXTEND | HOLD | SETTLE | CONVERT | EXIT_OJ | NONE, reason)."""
    if pos and pos.strategy == "OJ":
        if strong_side(signal) == pos.side and contract and contract["security_id"] == pos.security_id:
            return "CONVERT", "MorningPulse fires on the same side: keep the OJ lot as today's MorningPulse trade"
        return "EXIT_OJ", "OvernightJump exit at 09:30"
    if pos and pos.strategy == "D15":
        s = strong_side(signal)
        if s == pos.side and contract and contract["security_id"] == pos.security_id:
            return "CONVERT", "MorningPulse fires on the same side: keep the DAM15 lot as today's MorningPulse trade"
        if s != 0 and contract:
            return "EXIT_D15", "MorningPulse fires: exit the DAM15 lot now to free it"
        return "HOLD", "DAM15 exits at 15:30"
    if pos:
        if today >= dt.date.fromisoformat(pos.expiry):
            return "SETTLE", "expiry day: the exchange cash-settles at the DDR"
        if today <= dt.date.fromisoformat(pos.hold_through):
            return "HOLD", "not the exit day yet"
        if pos.exit_overdue:
            return "EXIT", "the last scheduled exit did not fill"
        s = strong_side(signal)
        if s == pos.side:
            return "EXTEND", "strong signal on the same side: hold to the next trading day's close"
        if s == -pos.side:
            return "EXIT", "strong signal on the opposite side: exit now"
        return "HOLD", "exit at today's close"
    s = strong_side(signal)
    if s == 0:
        return "NONE", (signal or {}).get("signal_reason", "no signal today")
    if contract is None:
        return "NONE", "no delivery-month contract before its expiry day"
    return ("ENTER_BUY" if s > 0 else "ENTER_SELL"), signal.get("signal_reason", "")


def evening_action(pos: Position | None, today: dt.date) -> tuple[str, str]:
    if pos is None:
        return "NONE", "flat"
    if pos.strategy == "OJ":  # normally gone by 09:40; still here only if the morning exit did not fill
        return ("EXIT", "OJ exit did not fill this morning") if pos.entry_date < today.isoformat() else ("NONE", "OJ entered tonight")
    if pos.strategy == "D15":
        return ("EXIT", "DAM15 exit did not fill this afternoon") if pos.exit_overdue else ("NONE", "DAM15 holds to 15:30 on the next trading day")
    if today >= dt.date.fromisoformat(pos.expiry):
        return "NONE", "expiry day: settles at the DDR"
    if today <= dt.date.fromisoformat(pos.hold_through):
        return "NONE", "holding to a later close"
    return "EXIT", "scheduled exit at today's close"


def hand_to_oj(pos: Position | None, oj_signal: dict | None) -> bool:
    """An exit due tonight on the side and contract OJ wants anyway: keep the lot as tonight's OJ trade (no orders)."""
    return bool(pos and oj_signal and oj_signal.get("status") == "OK" and oj_signal.get("signal_side") == pos.side
                and str(oj_signal.get("security_id")) == str(pos.security_id))


def oj_action(pos: Position | None, oj_signal: dict | None) -> tuple[str, str]:
    """Evening OvernightJump entry: only when flat (one lot at a time; MorningPulse positions come first)."""
    if pos is not None:
        return "NONE", "holding a position: no OJ tonight"
    if not oj_signal or oj_signal.get("status") != "OK":
        return "NONE", (oj_signal or {}).get("reason", "no OJ signal tonight")
    side, pred, thr = oj_signal["signal_side"], oj_signal["pred_rs_mwh"], oj_signal["threshold_rs_mwh"]
    if side == 0:
        return "NONE", f"OJ forecast ₹{pred:+.0f} below ±₹{thr:.0f}"
    return ("ENTER_BUY" if side > 0 else "ENTER_SELL"), f"OJ forecast ₹{pred:+.0f} (|≥{thr:.0f}|)"


def dam15_action(pos: Position | None, today: dt.date, dam_today: float | None, dam_tomorrow: float | None,
                 contract: dict | None) -> tuple[str, str]:
    """Afternoon DAM15: once DAM(tomorrow) is public, trade its change vs today for one trading day.

    -> (ENTER_BUY | ENTER_SELL | EXTEND | EXIT | NONE, reason). A DAM15 lot from an earlier day exits now (15:30)
    unless today's signal is on the same side, then it holds one more day (saves a round trip).
    """
    side, why = 0, "no DAM for tomorrow yet"
    if dam_today is not None and dam_tomorrow is not None:
        d = dam_tomorrow - dam_today
        side = (1 if d > 0 else -1) if abs(d) >= DAM15_THRESHOLD else 0
        why = f"DAM tomorrow ₹{dam_tomorrow:,.0f} vs today ₹{dam_today:,.0f} ({d:+,.0f}; needs ±{DAM15_THRESHOLD:,.0f})"
    if pos is not None and pos.strategy == "D15" and pos.entry_date < today.isoformat():
        if side == pos.side and not pos.exit_overdue and contract and contract["security_id"] == pos.security_id \
                and _room_to_exit(today, contract):
            return "EXTEND", why + ": same side, hold to the next trading day"
        return "EXIT", "DAM15 scheduled exit at 15:30"
    if pos is not None:
        return "NONE", "holding a position: no DAM15 today"
    if side == 0:
        return "NONE", why
    if contract is None or not _room_to_exit(today, contract):
        return "NONE", "front contract expires before the next trading day's 15:30"
    return ("ENTER_BUY" if side > 0 else "ENTER_SELL"), why


def _room_to_exit(today: dt.date, contract: dict) -> bool:
    """The exit (next weekday 15:30, one day of slack for a holiday) must come before the expiry day (closes at 12:00)."""
    nxt = today + dt.timedelta(days=3 if today.weekday() == 4 else 1)
    return dt.date.fromisoformat(str(contract["expiry_date"])[:10]) > nxt + dt.timedelta(days=1)


def limit_price(side: str, bid: float, ask: float, cross: bool) -> float:
    """Passive: one tick inside the spread if it is wider than a tick, else join the best. Cross: take the best."""
    if cross:
        return ask if side == "BUY" else bid
    if ask - bid >= 2:
        return bid + 1 if side == "BUY" else ask - 1
    return bid if side == "BUY" else ask
