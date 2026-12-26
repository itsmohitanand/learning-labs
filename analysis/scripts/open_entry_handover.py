"""Enter at the open (09:01 / 09:02 / 09:05 / 09:15) instead of MorningPulse's 09:30, and the after-closure 09:01 trade
that hands over to MorningPulse at 09:30 (same side) or closes at 09:30.

MorningPulse entries and sides: production backtest on the OOF forecasts (today's rule). Prices: front-month L1 ticks,
taker (buy at the ask, sell at the bid), first quote at or after each time.
  B  every MorningPulse entry day: gain of entering at τ instead of 09:30 = side * (P_0930 - P_τ) on the taker side, ₹/MWh
  A  first trading day after a closure, delivery month, lot not already held by MorningPulse:
     side = sign(unpriced weekend news at τ) (as weekend_open_trade.py). At 09:30: MP enters the same side -> handover
     (gain side*(P_0930 - P_τ), no extra fees); otherwise close at 09:30 (round trip, exact fees).

  uv run python -m analysis.scripts.open_entry_handover
"""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import polars as pl

from analysis.scripts.mp_ew_anchor import OOF, overlay
from prod.quant.backtest import run_backtest
from prod.quant.execution_strategy.morning_pulse import MorningPulseConfig, MorningPulseStrategy
from prod.tech.config import IEX_DIR, MCX_CACHE_DIR, TICK_DIR
from prod.tech.costs import exact_leg_fees_rs
from prod.tech.data_feeds import compute_monthly_ddr_map, load_iex_bundle, load_mcx_rank1_panel

TAU = {"09:01": 32460, "09:02": 32520, "09:05": 32700, "09:15": 33300}
T930 = 34200


def main() -> None:
    iex = load_iex_bundle(IEX_DIR); mcx = load_mcx_rank1_panel(TICK_DIR); ddr = compute_monthly_ddr_map(iex["dam_daily"])
    P = dict(zip(iex["dam_daily"]["date"], iex["dam_daily"]["mcp_rs_mwh"]))
    oof = pl.read_parquet(OOF).sort("date")
    T = pl.DataFrame(run_backtest(mcx, overlay(oof, np.zeros(oof.height), 0.0), MorningPulseStrategy(MorningPulseConfig(rule_mode="mu_times_p", threshold=190.0)), ddr_map=ddr)["trades"])
    mp_entry = dict(zip(T["entry_date"], T["side"]))
    held = set()
    for e, x in zip(T["entry_date"], T["exit_date"]):
        d = e + dt.timedelta(1)
        while d <= x:
            held.add(d); d += dt.timedelta(1)
    ds = pl.read_parquet(MCX_CACHE_DIR / "daily_summary.parquet").filter(pl.col("contract_rank") == 1).select("date", "ticker", "expiry")
    tk_of = dict(zip(ds["date"], ds["ticker"])); exp_of = dict(zip(ds["date"], ds["expiry"]))
    t = pl.read_parquet(MCX_CACHE_DIR / "front_ticks.parquet", columns=["day", "ts", "BuyPrice", "SellPrice"]).filter(
        (pl.col("BuyPrice") > 0) & (pl.col("SellPrice") > pl.col("BuyPrice")))
    days = sorted(t["day"].unique().to_list())
    by = {d: (g["ts"].to_numpy(), g["BuyPrice"].to_numpy(), g["SellPrice"].to_numpy()) for (d,), g in t.sort("day", "ts").group_by("day")}

    def q(day, s, before=False):
        if day not in by:
            return np.nan, np.nan
        ts, b, a = by[day]
        i = np.searchsorted(ts, s, side="right") - 1 if before else np.searchsorted(ts, s)
        ok = (i >= 0 and s - ts[i] < 3600) if before else (i < len(ts) and ts[i] - s < 120)
        return (b[i], a[i]) if ok else (np.nan, np.nan)

    # B: MorningPulse at the open instead of 09:30
    print("B) MorningPulse entry at the open instead of 09:30 (gain per trade, taker both ways, ₹/MWh; + = earlier is better)")
    for lab, s in TAU.items():
        g = []
        for d, side in mp_entry.items():
            b0, a0 = q(d, s); b1, a1 = q(d, T930)
            if np.isfinite(b0) and np.isfinite(b1):
                g.append(side * ((a1 - a0) if side > 0 else (b1 - b0)))
        g = np.array(g)
        print(f"   {lab}: n {len(g):>3}  mean {g.mean():+6.1f}  median {np.median(g):+6.1f}  better on {np.mean(g > 0):.0%}  "
              f"t {g.mean() / (g.std(ddof=1) / math.sqrt(len(g))):+.2f}  total ₹{g.sum() * 50:>8,.0f}")

    # A: after-closure open trade, handover or close at 09:30
    def sur(x):
        r = [P.get(x - dt.timedelta(7 * k)) for k in (1, 2)]
        return None if x not in P or None in r else P[x] - float(np.mean(r))

    print("\nA) after a closure: 09:xx entry on the unpriced weekend news; 09:30 handover to MorningPulse (same side) or close")
    for lab, s in TAU.items():
        res = {"handover": [], "close": []}
        for p, d in zip(days[:-1], days[1:]):
            if (d - p).days < 2 or tk_of.get(p) is None or tk_of.get(d) != tk_of[p] or d in held:
                continue
            exp = exp_of[p]; y, m = exp.year, exp.month
            dim = (dt.date(y + (m == 12), m % 12 + 1, 1) - dt.date(y, m, 1)).days
            un = [p + dt.timedelta(k) for k in range(2, (d - p).days + 1)]; su = [sur(x) for x in un]
            if None in su or not any((x.year, x.month) == (y, m) for x in un):
                continue
            news = sum(v for x, v in zip(un, su) if (x.year, x.month) == (y, m)) / dim
            bb, ab = q(p, 84000, before=True); b0, a0 = q(d, s); b1, a1 = q(d, T930)
            if not all(np.isfinite([bb, b0, b1])):
                continue
            left = news - ((b0 + a0) / 2 - (bb + ab) / 2)
            if abs(left) < 20:
                continue
            side = 1 if left > 0 else -1; e = a0 if side > 0 else b0
            if mp_entry.get(d) == side:
                res["handover"].append(side * ((a1 - e) if side > 0 else (b1 - e)))   # vs MorningPulse entering at 09:30
            else:
                x = b1 if side > 0 else a1
                res["close"].append(side * (x - e) - sum(exact_leg_fees_rs(e, x, side)) / 50)
        h, c = np.array(res["handover"]), np.array(res["close"]); allv = np.r_[h, c]
        print(f"   {lab}: handover n {len(h):>2} mean {h.mean() if len(h) else 0:+6.1f} | close n {len(c):>2} mean {c.mean():+6.1f} | "
              f"all n {len(allv)} mean {allv.mean():+6.1f} ₹/MWh  total ₹{allv.sum() * 50:>7,.0f}")


if __name__ == "__main__":
    main()
