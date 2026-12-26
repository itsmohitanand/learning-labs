"""Remaining-days DAM forecast by a linear trend in time (working days), weekends as their own level, vs 'same weekday
last week'. Then the after-closure settlement-band trade with the trend forecast.

Trend fit on the last W calendar days up to the as-of date k:  DAM = a + b*t + c*Sat + d*Sun  (t in days, OLS)
Forecast for day d > k: a + b*min(t_d, t_k + cap)*damp + day-type level.  Variants: W in (14, 21, 28), slope damp (1, 0.5, 0), cap.
Accuracy: error of the MCV-weighted remaining-month average, every as-of date 2023 -> (whole window known).

  uv run python -m analysis.scripts.linear_trend_fv --dam <dam_daily.parquet>
"""

from __future__ import annotations

import argparse
import datetime as dt
import math

import numpy as np
import polars as pl

from analysis.scripts.implied_band import fc, month_end
from prod.tech.config import IEX_DIR, TICK_DIR
from prod.tech.costs import exact_leg_fees_rs
from prod.tech.data_feeds import compute_monthly_ddr_map, load_mcx_rank1_panel

D1 = dt.timedelta(1)


def trend_fc(P, known, days, W, damp, cap=None):
    hist = [known - k * D1 for k in range(W)]
    t = np.array([(x - known).days for x in hist], float)
    X = np.c_[np.ones(W), t, [x.weekday() == 5 for x in hist], [x.weekday() == 6 for x in hist]].astype(float)
    beta = np.linalg.lstsq(X, np.array([P[x] for x in hist]), rcond=None)[0]
    out = []
    for d in days:
        h = (d - known).days
        h = min(h, cap) if cap else h
        out.append(beta[0] + beta[1] * h * damp + beta[2] * (d.weekday() == 5) + beta[3] * (d.weekday() == 6))
    return np.array(out)


def methods():
    m = {"same weekday last week": None}
    for W in (14, 21, 28):
        for damp in (1.0, 0.5, 0.0):
            m[f"trend W={W} slope x{damp:g}"] = (W, damp, None)
    m["trend W=21 slope capped at 7d"] = (21, 1.0, 7)
    return m


def forecast(P, known, days, spec):
    return np.array([fc(P, d, known) for d in days]) if spec is None else trend_fc(P, known, days, *spec)


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--dam", default=str(IEX_DIR / "dam_daily.parquet")); a = ap.parse_args()
    dam = pl.read_parquet(a.dam); P = dict(zip(dam["date"], dam["mcp_rs_mwh"])); V = dict(zip(dam["date"], dam["mcv_mwh"]))
    M = methods()
    # (1) accuracy of the remaining-month average
    err = {k: {"1-7": [], "8-15": [], "16-30": []} for k in M}
    for k in sorted(P):
        last = month_end(k)
        if k.year < 2023 or last not in P or k == last or k - 30 * D1 not in P:
            continue
        days = [k + i * D1 for i in range(1, (last - k).days + 1)]
        act = np.array([P[d] for d in days]); v = np.array([V[d] for d in days]); A = np.dot(act, v) / v.sum()
        b = "1-7" if len(days) <= 7 else "8-15" if len(days) <= 15 else "16-30"
        for name, spec in M.items():
            f = forecast(P, k, days, spec)
            err[name][b].append(abs(np.dot(f, v) / v.sum() - A) / A)
    print("(1) error of the remaining-month average, % of actual (median absolute), by days left:")
    print(f"    {'method':<32}{'1-7':>8}{'8-15':>8}{'16-30':>8}")
    for name in M:
        e = err[name]; print(f"    {name:<32}" + "".join(f"{np.median(e[b]) * 100:>7.1f}%" for b in ("1-7", "8-15", "16-30")))
    print(f"    (cases: {', '.join(f'{b} {len(err[next(iter(M))][b])}' for b in ('1-7', '8-15', '16-30'))})")

    # (2) after-closure trade with each forecast: band from that method's own past relative errors (same weekday, no look-ahead)
    mcx = load_mcx_rank1_panel(TICK_DIR); ddr = compute_monthly_ddr_map(dam)
    td = sorted(mcx["date"].unique().to_list()); after = {d for p_, d in zip(td[:-1], td[1:]) if (d - p_).days >= 2}
    ent = [r for r in mcx.filter(pl.col("in_deliv")).iter_rows(named=True) if r["date"] in after and r["b10"] is not None
           and np.isfinite(r["b10"]) and month_end(r["date"]) in P and r["date"] < month_end(r["date"])]
    print(f"\n(2) after-closure trade, hold to DDR, first trading day after a closure in the delivery month ({len(ent)} days)")
    print(f"    {'method':<32}{'rule':>8}{'n':>4}{'₹ total':>11}{'hit':>6}{'t':>7}{'months +':>10}{'2025':>10}{'2026':>10}")
    cache = {}
    for name in ("same weekday last week", "trend W=14 slope x1", "trend W=21 slope x0.5", "trend W=21 slope x0", "trend W=28 slope x0.5"):
        spec = M[name]; rows = []
        for r in ent:
            d = r["date"]; first, last = d.replace(day=1), month_end(d)
            lk = [first + i * D1 for i in range((d - first).days + 1)]; rest = [d + i * D1 for i in range(1, (last - d).days + 1)]
            sp = sum(P[x] * V[x] for x in lk); sv = sum(V[x] for x in lk); vr = float(np.mean([V[d - i * D1] for i in range(14)])) * len(rest)
            f = float(forecast(P, d, rest, spec).mean()); n = len(rest)
            key = (name, d.weekday(), n, d)
            errs = []
            for s in sorted(P):
                if s.year >= 2023 and s.weekday() == d.weekday() and s + n * D1 <= d and s - 30 * D1 in P:
                    dd = [s + i * D1 for i in range(1, n + 1)]; vv = np.array([V[x] for x in dd])
                    errs.append(np.dot([P[x] for x in dd], vv) / vv.sum() / forecast(P, s, dd, spec).mean() - 1)
            cache[key] = 1
            dist = (sp + f * (1 + np.array(errs)) * vr) / (sv + vr); mid = (r["b10"] + r["a10"]) / 2
            rows.append((d, float(np.mean(dist <= mid)) * 100, r["b10"], r["a10"], ddr[(d.year, d.month)]))
        for hi in (70, 80):
            out = []
            for d, pct, b, a_, D in rows:
                s = -1 if pct >= hi else 1 if pct <= 100 - hi else 0
                if s:
                    e_ = a_ if s > 0 else b; out.append((d, s * (D - e_) * 50 - sum(exact_leg_fees_rs(e_, float(D), s))))
            if len(out) < 3:
                continue
            pn = np.array([x for _, x in out]); mo = {}
            for d, x in out:
                mo[d.strftime("%Y-%m")] = mo.get(d.strftime("%Y-%m"), 0) + x
            y25 = sum(x for d, x in out if d.year == 2025); y26 = sum(x for d, x in out if d.year == 2026)
            print(f"    {name:<32}{hi:>5}pct{len(pn):>4}{pn.sum():>11,.0f}{np.mean(pn > 0):>6.0%}{pn.mean() / (pn.std(ddof=1) / math.sqrt(len(pn))):>+7.2f}"
                  f"{f'{sum(v > 0 for v in mo.values())}/{len(mo)}':>10}{y25:>10,.0f}{y26:>10,.0f}")


if __name__ == "__main__":
    main()
