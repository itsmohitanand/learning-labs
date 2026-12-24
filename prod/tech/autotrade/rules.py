"""Strategy rules as pure functions: what to do this morning / evening, and at what limit price."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

from prod.quant.execution_strategy import MorningPulseConfig, MorningPulseStrategy

STRATEGY = MorningPulseStrategy(MorningPulseConfig())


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
    hold_through: str    # exit at the close of the first trading day AFTER this date
    exit_overdue: bool = False


def strong_side(signal: dict | None) -> int:
    """+1/-1 if today's signal passes the MorningPulse entry rule, else 0."""
    if not signal or signal.get("status") != "OK":
        return 0
    return STRATEGY.evaluate_day(mu=signal["mu_rs_mwh"], sd=signal["sd_rs_mwh"], p_win=signal["p_win"],
                                 in_delivery_month=bool(signal["in_delivery_month"]), is_flat=True).side


def morning_action(pos: Position | None, today: dt.date, signal: dict | None, contract: dict | None) -> tuple[str, str]:
    """-> (ENTER_BUY | ENTER_SELL | EXIT | EXTEND | HOLD | SETTLE | NONE, reason)."""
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
    if signal.get("model_month") != f"{today:%Y-%m}":
        return "NONE", f"model is for {signal.get('model_month')}, not {today:%Y-%m}: push this month's model"
    if contract is None:
        return "NONE", "no delivery-month contract before its expiry day"
    return ("ENTER_BUY" if s > 0 else "ENTER_SELL"), signal.get("signal_reason", "")


def evening_action(pos: Position | None, today: dt.date) -> tuple[str, str]:
    if pos is None:
        return "NONE", "flat"
    if today >= dt.date.fromisoformat(pos.expiry):
        return "NONE", "expiry day: settles at the DDR"
    if today <= dt.date.fromisoformat(pos.hold_through):
        return "NONE", "holding to a later close"
    return "EXIT", "scheduled exit at today's close"


def limit_price(side: str, bid: float, ask: float, cross: bool) -> float:
    """Passive: one tick inside the spread if it is wider than a tick, else join the best. Cross: take the best."""
    if cross:
        return ask if side == "BUY" else bid
    if ask - bid >= 2:
        return bid + 1 if side == "BUY" else ask - 1
    return bid if side == "BUY" else ask
