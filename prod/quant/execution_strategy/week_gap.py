"""WeekGap paper strategy (10:00 IST entry, exit at the close of the 2nd trading day after entry).

Signal  S = (DAM_t + mu_week) - implied VWAP of the remaining delivery-month days (futures mid at 10:00)
        mu_week = WeekPulse forecast of VWAP(t+1..t+7) - DAM_t.
Rule    trade sign(S) when |S| > median |S| over all past signal days (needs >= `min_history` past days;
        no trade before that). One position at a time; delivery-month contract only; the exit day must fall
        before the contract's expiry day.
Backtest (dedicated monthly model, Aug 2025 -> Dec 2026, 1 lot, real bid/ask + fees): 64 trades, 72% hit,
+₹3.52L, t = 2.92 (analysis/scripts/week_ahead_strategy.py).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WeekGapConfig:
    strategy_id: str = "ELECDMBL_WeekGap_Paper"
    lots: int = 1
    hold_trading_days: int = 2
    min_history: int = 40


@dataclass(frozen=True)
class WeekGapDecision:
    side: int  # +1 long, -1 short, 0 flat
    gap_rs_mwh: float
    threshold_rs_mwh: float | None
    reason: str


class WeekGapStrategy:
    """Stateless evaluator; the caller supplies the past |S| history and position/contract context."""

    def __init__(self, config: WeekGapConfig | None = None) -> None:
        self.config = config or WeekGapConfig()

    def threshold(self, past_abs_gaps: np.ndarray) -> float | None:
        x = np.asarray(past_abs_gaps, dtype=float)
        x = x[np.isfinite(x)]
        return float(np.median(x)) if len(x) >= self.config.min_history else None

    def evaluate(
        self,
        gap_rs_mwh: float,
        past_abs_gaps: np.ndarray,
        *,
        is_flat: bool,
        in_delivery_month: bool,
        trading_days_before_expiry: int,
    ) -> WeekGapDecision:
        thr = self.threshold(past_abs_gaps)
        if not np.isfinite(gap_rs_mwh):
            return WeekGapDecision(0, float("nan"), thr, "non-finite gap")
        if thr is None:
            return WeekGapDecision(0, gap_rs_mwh, None, f"NO TRADE (history < {self.config.min_history} days)")
        if abs(gap_rs_mwh) <= thr:
            return WeekGapDecision(0, gap_rs_mwh, thr, f"NO TRADE (|S| {abs(gap_rs_mwh):.0f} <= threshold {thr:.0f})")
        side = 1 if gap_rs_mwh > 0 else -1
        lbl = "LONG" if side > 0 else "SHORT"
        if not is_flat:
            return WeekGapDecision(0, gap_rs_mwh, thr, f"SKIP {lbl} (paper position already open)")
        if not in_delivery_month:
            return WeekGapDecision(0, gap_rs_mwh, thr, f"SKIP {lbl} (no delivery-month contract)")
        if trading_days_before_expiry < self.config.hold_trading_days:
            return WeekGapDecision(0, gap_rs_mwh, thr, f"SKIP {lbl} (exit would fall on/after expiry)")
        return WeekGapDecision(side, gap_rs_mwh, thr, f"PAPER {lbl} (|S| {abs(gap_rs_mwh):.0f} > threshold {thr:.0f})")


def trading_days_between(start: dt.date, end: dt.date, holidays: frozenset[dt.date] | set[dt.date] = frozenset()) -> int:
    """Weekdays strictly after `start` and strictly before `end`, excluding `holidays`."""
    n, d = 0, start + dt.timedelta(days=1)
    while d < end:
        if d.isoweekday() <= 5 and d not in holidays:
            n += 1
        d += dt.timedelta(days=1)
    return n
