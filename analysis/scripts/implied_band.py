"""Settlement fair value with an uncertainty band, and the price-implied average of the remaining DAM days.

As of a date k (DAMs known through k), for the month of the contract:
  locked     sum p*v over known days of the month (the exact DDR: MCV-weighted daily MCP)
  forecast   each remaining day = the latest known same weekday (d-7, d-14, ...); MCV for it = mean of the last 14 known days
  band       empirical: for every past as-of date with the same weekday as k (2023 ->), the error of this same forecast over
             the same number of remaining days (actual MCV-weighted average - forecast), scaled into the DDR by the remaining weight
  implied    the remaining-day average the market price F needs: (F * (V_locked + V_rest) - sum locked p*v) / V_rest

  uv run python -m analysis.scripts.implied_band --month 2026-12 --known 2026-12-25 --price 5974
"""

from __future__ import annotations

import argparse
import datetime as dt

import numpy as np
import polars as pl

from prod.tech.config import IEX_DIR

D1 = dt.timedelta(1)


def month_end(d: dt.date) -> dt.date:
    return dt.date(d.year + (d.month == 12), d.month % 12 + 1, 1) - D1


def fc(P: dict, d: dt.date, known: dt.date) -> float:
    x = d - 7 * D1
    while x > known:
        x -= 7 * D1
    return P[x]


def remaining_error(P, V, known, n):  # actual - forecast of the MCV-weighted average of the next n days
    days = [known + k * D1 for k in range(1, n + 1)]
    if any(d not in P for d in days):
        return None
    vb = np.mean([V[known - k * D1] for k in range(14)])
    f = np.array([fc(P, d, known) for d in days]); a = np.array([P[d] for d in days]); v = np.array([V[d] for d in days])
    return float(np.dot(a, v) / v.sum() - f.mean()), vb


def asof(P, V, month: dt.date, known: dt.date, price: float | None):
    first, last = month.replace(day=1), month_end(month)
    lk = [first + k * D1 for k in range((min(known, last) - first).days + 1)]
    rest = [known + k * D1 for k in range(1, (last - known).days + 1)]
    sp = sum(P[d] * V[d] for d in lk); sv = sum(V[d] for d in lk)
    vb = float(np.mean([V[known - k * D1] for k in range(14)])); vr = vb * len(rest)
    f_rest = float(np.mean([fc(P, d, known) for d in rest])) if rest else 0.0
    fv = (sp + f_rest * vr) / (sv + vr)
    w = vr / (sv + vr)
    errs = []
    for s in sorted(P):
        if s.year >= 2023 and s.weekday() == known.weekday() and s + len(rest) * D1 <= known and s - 14 * D1 in P:
            e = remaining_error(P, V, s, len(rest))
            if e is not None:
                errs.append(e[0])
    errs = np.array(errs)
    q = np.percentile(errs, [5, 25, 50, 75, 95]) if rest else np.zeros(5)
    out = {"known": known, "rest_days": len(rest), "locked_share": 1 - w, "locked_avg": sp / sv, "fcst_rest_avg": f_rest,
           "fv": fv, "band": {p: fv + w * x for p, x in zip((5, 25, 50, 75, 95), q)}, "n_hist": len(errs)}
    if price is not None and rest:
        out["implied_rest_avg"] = (price * (sv + vr) - sp) / vr
        out["price_pct"] = float(np.mean(fv + w * errs <= price)) * 100
    return out


def show(o, price):
    b = o["band"]
    print(f"DAMs known through {o['known']:%a %d %b}: {o['rest_days']} days left, {o['locked_share']:.0%} locked at ₹{o['locked_avg']:,.0f}; "
          f"forecast for the rest ₹{o['fcst_rest_avg']:,.0f}")
    print(f"  DDR fair value ₹{o['fv']:,.0f}  | 50% band ₹{b[25]:,.0f} - ₹{b[75]:,.0f}  | 90% band ₹{b[5]:,.0f} - ₹{b[95]:,.0f}  (from {o['n_hist']} past cases)")
    if "implied_rest_avg" in o:
        print(f"  at ₹{price:,.0f} the market needs the remaining days to average ₹{o['implied_rest_avg']:,.0f}; "
              f"price sits at the {o['price_pct']:.0f}th percentile of the band")


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--month", default="2026-12"); ap.add_argument("--known", action="append")
    ap.add_argument("--price", type=float); ap.add_argument("--dam", default=str(IEX_DIR / "dam_daily.parquet")); a = ap.parse_args()
    dam = pl.read_parquet(a.dam)
    P = dict(zip(dam["date"], dam["mcp_rs_mwh"])); V = dict(zip(dam["date"], dam["mcv_mwh"]))
    month = dt.date.fromisoformat(a.month + "-01")
    for k in a.known or [max(P).isoformat()]:
        show(asof(P, V, month, dt.date.fromisoformat(k), a.price), a.price); print()


if __name__ == "__main__":
    main()
