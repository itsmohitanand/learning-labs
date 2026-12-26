"""SHADOW ONLY (never trades): MorningPulse judged against an exponentially weighted DAM anchor on Mondays and Tuesdays.

Backtest (analysis/scripts/mp_ew_anchor.py + Mon/Tue-only check, Jul 2025 -> Dec 2026, production execution):
₹4,27,839 vs ₹3,52,625 for today's rule, t 4.03 vs 3.93, max DD -₹22,778 vs -₹21,427, better in 11 of 18 months.
In-sample choice, hence shadow first (user decision 26 Dec 2026).

Rule, on Mondays and Tuesdays only (other days: today's rule, nothing to log):
    EW   = exponentially weighted mean of daily DAM MCP up to and including DAM(t), half-life 2 days
           (weights ~29% t, 21% t-1, 15% t-2, ... so the weekend's low prints sit in the anchor)
    s    = mu + 0.5 * (DAM(t) - EW)
    P    = P(y > -shift) for a long, P(y < -shift) for a short, from MorningPulse's predictive quantiles p10..p90
           (linear between them, normal tails outside: the backtest's method)
    trade when |s| * P >= 190, side = sign(s)
"""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import polars as pl

HALF_LIFE_DAYS = 2.0
ALPHA = 0.5
THRESHOLD = 190.0
WEEKDAYS = (0, 1)  # Monday, Tuesday
_QS = (("p10", 0.10), ("p25", 0.25), ("p50", 0.50), ("p75", 0.75), ("p90", 0.90))


def _cdf(x: float, q: dict[str, float], mu: float, sd: float) -> float:
    qv = [q[k] for k, _ in _QS]; lv = [p for _, p in _QS]
    if qv[0] <= x <= qv[-1]:
        return float(np.interp(x, qv, lv))
    z = 0.5 * (1.0 + math.erf((x - mu) / (sd * math.sqrt(2.0))))
    return min(z, 0.10) if x < qv[0] else max(z, 0.90)


def ew_anchor_shadow(trade_date: dt.date, dam_daily: pl.DataFrame, mu: float, sd: float, quantiles: dict[str, float],
                     mp_side: int) -> dict:
    """What the Mon/Tue EW-anchor rule would do today (entry decision only). Never raises on missing data: says so."""
    out = {"rule": f"EW anchor h={HALF_LIFE_DAYS:g}d alpha={ALPHA:g} Mon/Tue, |s|*P>={THRESHOLD:g}", "applies": trade_date.weekday() in WEEKDAYS}
    if not out["applies"]:
        return {**out, "status": "NOT_APPLICABLE", "note": "Wed-Fri: same as today's rule"}
    d = dam_daily.select("date", "mcp_rs_mwh").filter(pl.col("date") <= trade_date).sort("date")
    if d.is_empty() or d["date"][-1] != trade_date:
        return {**out, "status": "MISSING_DAM", "note": f"DAM for {trade_date} not in the IEX file"}
    a = 1.0 - 0.5 ** (1.0 / HALF_LIFE_DAYS)
    ew = float(d.select(pl.col("mcp_rs_mwh").ewm_mean(alpha=a, adjust=True))["mcp_rs_mwh"][-1])
    dam_t = float(d["mcp_rs_mwh"][-1])
    shift = ALPHA * (dam_t - ew)
    s = mu + shift
    p_up = 1.0 - _cdf(-shift, quantiles, mu, sd)
    p = p_up if s > 0 else 1.0 - p_up
    score = abs(s) * p
    side = (1 if s > 0 else -1) if score >= THRESHOLD else 0
    return {**out, "status": "OK", "dam_today": round(dam_t, 2), "ew_anchor": round(ew, 2), "shift": round(shift, 1),
            "s_rs_mwh": round(s, 1), "p_win": round(p, 4), "score": round(score, 1), "shadow_side": side,
            "mp_side": int(mp_side), "differs_from_mp": side != int(mp_side)}
