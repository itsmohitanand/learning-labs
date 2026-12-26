"""MorningPulse execution overlay anchored on the DAMs of the days MCX was closed (no retraining, no EW).

On the first trading day t after a closure (weekend, holiday; trading days from the MCX panel):
    closed days C = calendar days strictly between the previous trading day p and t (Sat+Sun, 3 days, or 1 holiday)
    A = plain mean of DAM over C          (the prints the market never traded on)
    s = mu + alpha * (DAM(t) - A)          DAM(t) is published on t-1, so known at 10:00 on t
P(win) from MorningPulse's own predictive quantiles (as in mp_ew_anchor.py); entry rule |s| * P >= 190 unchanged.
Variant "+ next day": the same anchor A also on the second trading day after the closure (with that day's DAM).
All other days: today's rule.

  uv run python -m analysis.scripts.mp_closure_anchor
"""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import polars as pl

from analysis.scripts.mp_ew_anchor import OOF, overlay
from prod.quant.backtest import run_backtest
from prod.quant.execution_strategy.morning_pulse import MorningPulseConfig, MorningPulseStrategy
from prod.tech.config import IEX_DIR, TICK_DIR
from prod.tech.data_feeds import compute_monthly_ddr_map, load_iex_bundle, load_mcx_rank1_panel


def main() -> None:
    oof = pl.read_parquet(OOF).sort("date")
    iex = load_iex_bundle(IEX_DIR); mcx = load_mcx_rank1_panel(TICK_DIR); ddr = compute_monthly_ddr_map(iex["dam_daily"])
    P = dict(zip(iex["dam_daily"]["date"], iex["dam_daily"]["mcp_rs_mwh"]))
    strat = MorningPulseStrategy(MorningPulseConfig(rule_mode="mu_times_p", threshold=190.0))
    tdays = sorted(mcx["date"].unique().to_list())
    first, second = {}, {}  # trading day -> mean DAM of the closed days before it (or before the previous trading day)
    for i in range(1, len(tdays)):
        p, t = tdays[i - 1], tdays[i]
        closed = [p + dt.timedelta(k) for k in range(1, (t - p).days)]
        if closed and all(c in P for c in closed):
            a = float(np.mean([P[c] for c in closed]))
            first[t] = (a, len(closed))
            if i + 1 < len(tdays):
                second[tdays[i + 1]] = (a, len(closed))
    dates = oof["date"].to_list()
    dam_t = np.array([P.get(d, np.nan) for d in dates])
    print(f"first trading days after a closure: {len(first)} (closed-day counts {sorted(set(n for _, n in first.values()))}: "
          f"{ {n: sum(1 for _, k in first.values() if k == n) for n in sorted(set(k for _, k in first.values()))} })")

    def show(name: str, preds: pl.DataFrame) -> None:
        t = pl.DataFrame(run_backtest(mcx, preds, strat, ddr_map=ddr)["trades"])
        p = t["pnl_rs"].to_numpy(); eq = np.cumsum(t.sort("exit_date")["pnl_rs"].to_numpy())
        yr = {y: t.filter(pl.col("entry_date").dt.year() == y)["pnl_rs"].sum() for y in (2025, 2026)}
        af = t.filter(pl.col("entry_date").is_in(list(first)))
        by = "  ".join(f"{d} {s.height}:{s['pnl_rs'].sum() / 1000:+.0f}k" for d in ("Mon", "Tue", "Wed", "Thu", "Fri")
                       for s in [t.filter(pl.col("entry_date").dt.strftime("%a") == d)])
        print(f"{name:<40} trades {t.height:>3} ₹{p.sum():>9,.0f} t {p.mean() / (p.std(ddof=1) / math.sqrt(len(p))):+.2f} "
              f"maxDD ₹{(eq - np.maximum.accumulate(eq)).min():>8,.0f} | 2025 ₹{yr[2025]:>7,.0f} 2026 ₹{yr[2026]:>9,.0f} | "
              f"after-closure entries {af.height}: ₹{af['pnl_rs'].sum():,.0f} | {by}")

    ref = overlay(oof, np.zeros(oof.height), 0.0)
    show("reference (today's rule, recomputed P)", ref)
    for use_second in (False, True):
        a = np.array([first[d][0] if d in first else (second[d][0] if use_second and d in second else np.nan) for d in dates])
        c = dam_t - a  # NaN on days the rule does not apply -> overlay uses 0 there
        for alpha in (0.5, 1.0):
            ov = overlay(oof, c, alpha)
            show(f"closure anchor{' + next day' if use_second else ''}, a={alpha}", ov)
    # the holiday-only part: closures that are not a plain Sat+Sun weekend
    print(f"\nnon-weekend closures (holidays / long weekends) among first days: {sum(1 for d, (_, n) in first.items() if not (n == 2 and d.weekday() == 0))}")


if __name__ == "__main__":
    main()
