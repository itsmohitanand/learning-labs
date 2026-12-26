"""(1) How likely is a given remaining-days average? (2) Trade the settlement band on the first trading day after every
closure (weekend or holiday) in the delivery month.

Band errors are RELATIVE (actual / forecast - 1, MCV-weighted remaining average), from past as-of dates on the same weekday
whose whole window ended before the decision day (no look-ahead). Decision at 10:00 on day d (DAMs known through d):
price = 10:00 mid; pct = where the price sits in the DDR band. pct >= hi -> short, pct <= 100-hi -> long.
Exits: DDR at expiry (settlement), or close of d+1. Real bid/ask at entry (and at the close exit), exact fees.

  uv run python -m analysis.scripts.band_after_closures --dam <dam_daily.parquet>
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


def rel_errors(P, V, known, n):
    out = []
    for s in sorted(P):
        if s.year >= 2023 and s.weekday() == known.weekday() and s + n * D1 <= known and s - 14 * D1 in P:
            days = [s + k * D1 for k in range(1, n + 1)]
            f = np.array([fc(P, d, s) for d in days]); a = np.array([P[d] for d in days]); v = np.array([V[d] for d in days])
            out.append(float(np.dot(a, v) / v.sum() / f.mean() - 1))
    return np.array(out)


def state(P, V, known):
    first, last = known.replace(day=1), month_end(known)
    lk = [first + k * D1 for k in range((known - first).days + 1)]; rest = [known + k * D1 for k in range(1, (last - known).days + 1)]
    sp = sum(P[d] * V[d] for d in lk); sv = sum(V[d] for d in lk)
    vr = float(np.mean([V[known - k * D1] for k in range(14)])) * len(rest)
    f = float(np.mean([fc(P, d, known) for d in rest])) if rest else 0.0
    return sp, sv, vr, f, len(rest)


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--dam", default=str(IEX_DIR / "dam_daily.parquet")); a = ap.parse_args()
    dam = pl.read_parquet(a.dam); P = dict(zip(dam["date"], dam["mcp_rs_mwh"])); V = dict(zip(dam["date"], dam["mcv_mwh"]))

    # (1) December: remaining 28-31 Dec must average 7,113 vs forecast 6,683
    k = dt.date(2026, 12, 27); sp, sv, vr, f, n = state(P, V, k); e = rel_errors(P, V, k, n)
    need = 7113.0 / f - 1
    print(f"(1) Sun 27 Dec: forecast for 28-31 Dec ₹{f:,.0f}; ₹7,113 needs {need:+.1%}. Past {len(e)} Sundays, 4-day windows: "
          f"P(>= {need:+.1%}) = {np.mean(e >= need):.1%}; median {np.median(e):+.1%}, 90% range {np.percentile(e, 5):+.1%} .. {np.percentile(e, 95):+.1%}")
    for lvl in (6500, 6683, 6800, 7000, 7113, 7300):
        print(f"      P(average >= ₹{lvl:,}) = {np.mean(e >= lvl / f - 1):.0%}")

    # (2) trade after every closure, delivery month
    mcx = load_mcx_rank1_panel(TICK_DIR); ddr = compute_monthly_ddr_map(pl.DataFrame({"date": list(P), "mcp_rs_mwh": list(P.values()), "mcv_mwh": [V[d] for d in P]}))
    pan = mcx.sort("ticker", "date").with_columns(pl.col("cb").shift(-1).over("ticker").alias("cb1"), pl.col("ca").shift(-1).over("ticker").alias("ca1"))
    td = sorted(mcx["date"].unique().to_list()); after = {d for p_, d in zip(td[:-1], td[1:]) if (d - p_).days >= 2}
    rows = []
    for r in pan.filter(pl.col("in_deliv")).iter_rows(named=True):
        d = r["date"]
        if d not in after or r["b10"] is None or not np.isfinite(r["b10"]) or d + D1 > month_end(d):
            continue
        sp, sv, vr, f, n = state(P, V, d)
        if n < 1:
            continue
        e = rel_errors(P, V, d, n)
        dist = (sp + f * (1 + e) * vr) / (sv + vr); mid = (r["b10"] + r["a10"]) / 2
        D = ddr.get((d.year, d.month)) if month_end(d) in P else None  # only completed months
        rows.append({"d": d, "hol": d.weekday() != 0, "n_rest": n, "mid": mid, "b": r["b10"], "a": r["a10"], "cb1": r["cb1"], "ca1": r["ca1"],
                     "fv": float(np.median(dist)), "pct": float(np.mean(dist <= mid)) * 100, "ddr": D, "implied": (mid * (sv + vr) - sp) / vr, "f": f})
    T = pl.DataFrame(rows)
    print(f"\n(2) first trading days after a closure in the delivery month: {T.height} ({T['hol'].sum()} after a weekday holiday); "
          f"DDR known for {T['ddr'].is_not_null().sum()}")
    print(f"    price percentile in the band: median {T['pct'].median():.0f}, |FV - price| median ₹{(T['fv'] - T['mid']).abs().median():.0f}; "
          f"corr(FV - price, DDR - price) {np.corrcoef((T['fv'] - T['mid']).to_numpy()[T['ddr'].is_not_null().to_numpy()], (T['ddr'] - T['mid']).drop_nulls().to_numpy())[0, 1]:+.2f}")
    print(f"    {'rule':<22}{'exit':<12}{'n':>4}{'₹ total':>11}{'₹/trade':>10}{'hit':>6}{'t':>7}")
    for hi in (60, 70, 80, 90):
        for ex in ("DDR", "close t+1"):
            pn = []
            for r in T.iter_rows(named=True):
                s = -1 if r["pct"] >= hi else 1 if r["pct"] <= 100 - hi else 0
                if not s:
                    continue
                e_ = r["a"] if s > 0 else r["b"]
                if ex == "DDR":
                    if r["ddr"] is None:
                        continue
                    x = float(r["ddr"])
                else:
                    if r["cb1"] is None or not np.isfinite(r["cb1"]):
                        continue
                    x = r["cb1"] if s > 0 else r["ca1"]
                pn.append(s * (x - e_) * 50 - sum(exact_leg_fees_rs(e_, x, s)))
            pn = np.array(pn)
            if len(pn) >= 3:
                tt = pn.mean() / (pn.std(ddof=1) / math.sqrt(len(pn))) if len(pn) > 2 and pn.std() > 0 else float("nan")
                print(f"    pct>={hi} short/<={100 - hi} long  {ex:<12}{len(pn):>4}{pn.sum():>11,.0f}{pn.mean():>+10,.0f}{np.mean(pn > 0):>6.0%}{tt:>+7.2f}")


if __name__ == "__main__":
    main()

