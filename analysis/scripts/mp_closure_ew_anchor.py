"""MorningPulse overlay: exponentially weighted anchor over ONLY the last closure's days + the trading days since (no retraining).

On the first (and optionally second) trading day t after a closure (weekend / holiday, from the MCX panel's trading days):
    window W = the closed days of that closure .. t           (normal Monday: Sat, Sun, Mon; Tuesday: Sat .. Tue)
    weights  w_k = 0.5 ** (k / h), k = days back from t, normalised to sum to 1     (most weight on the newest day)
    A = sum w_k * DAM(t - k)
    s = mu + alpha * (DAM(t) - A),  P(win) from MorningPulse's predictive quantiles, entry |s| * P >= 190 (unchanged)
All other days: today's rule.

  uv run python -m analysis.scripts.mp_closure_ew_anchor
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


def anchors(td: list[dt.date], P: dict, h: float, days_after: int) -> dict[dt.date, tuple[float, list[dt.date]]]:
    out = {}
    for i in range(1, len(td)):
        p, t1 = td[i - 1], td[i]
        if (t1 - p).days < 2:
            continue
        start = p + dt.timedelta(1)  # first closed day
        for j in range(i, min(i + days_after, len(td))):
            t = td[j]
            win = [start + dt.timedelta(k) for k in range((t - start).days + 1)]
            if any(d not in P for d in win):
                continue
            w = np.array([0.5 ** ((t - d).days / h) for d in win]); w /= w.sum()
            out[t] = (float(np.dot(w, [P[d] for d in win])), win)
    return out


def main() -> None:
    oof = pl.read_parquet(OOF).sort("date")
    iex = load_iex_bundle(IEX_DIR); mcx = load_mcx_rank1_panel(TICK_DIR); ddr = compute_monthly_ddr_map(iex["dam_daily"])
    P = dict(zip(iex["dam_daily"]["date"], iex["dam_daily"]["mcp_rs_mwh"]))
    strat = MorningPulseStrategy(MorningPulseConfig(rule_mode="mu_times_p", threshold=190.0))
    td = sorted(mcx["date"].unique().to_list()); dates = oof["date"].to_list()
    dam_t = np.array([P.get(d, np.nan) for d in dates])

    def show(name: str, preds: pl.DataFrame) -> None:
        t = pl.DataFrame(run_backtest(mcx, preds, strat, ddr_map=ddr)["trades"])
        p = t["pnl_rs"].to_numpy(); eq = np.cumsum(t.sort("exit_date")["pnl_rs"].to_numpy())
        yr = {y: t.filter(pl.col("entry_date").dt.year() == y)["pnl_rs"].sum() for y in (2025, 2026)}
        q = t.group_by("qtr").agg(pl.col("pnl_rs").sum())["pnl_rs"].to_numpy()
        by = "  ".join(f"{d} {s.height}:{s['pnl_rs'].sum() / 1000:+.0f}k" for d in ("Mon", "Tue", "Wed", "Thu", "Fri")
                       for s in [t.filter(pl.col("entry_date").dt.strftime("%a") == d)])
        print(f"{name:<36} trades {t.height:>3} ₹{p.sum():>9,.0f} t {p.mean() / (p.std(ddof=1) / math.sqrt(len(p))):+.2f} "
              f"maxDD ₹{(eq - np.maximum.accumulate(eq)).min():>8,.0f} posQ {np.sum(q > 0)}/{len(q)} | 2025 ₹{yr[2025]:>7,.0f} "
              f"2026 ₹{yr[2026]:>9,.0f} | {by}")

    show("reference (today's rule)", overlay(oof, np.zeros(oof.height), 0.0))
    ex = anchors(td, P, 1.0, 2)
    m = dt.date(2026, 12, 7)
    if m in ex:
        win = ex[m][1]; w = np.array([0.5 ** ((m - d).days / 1.0) for d in win]); w /= w.sum()
        print(f"  example {m}: " + ", ".join(f"{d:%a} ₹{P[d]:,.0f} w {x:.0%}" for d, x in zip(win, w)) + f" -> anchor ₹{ex[m][0]:,.0f}")
    for days_after in (1, 2):
        for h in (1.0, 2.0, 3.0):
            an = anchors(td, P, h, days_after)
            c = np.array([dam_t[i] - an[d][0] if d in an else np.nan for i, d in enumerate(dates)])
            for alpha in (0.5, 1.0):
                show(f"{'1st' if days_after == 1 else '1st+2nd'} day, h={h:.0f}d, a={alpha}", overlay(oof, c, alpha))


if __name__ == "__main__":
    main()
