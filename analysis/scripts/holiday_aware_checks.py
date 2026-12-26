"""Holiday-aware checks: (1) the 09:01->09:30 open trade with holiday DAMs judged against Sundays, weekends only;
(2) is the MorningPulse Monday anchor news, or just a Monday long tilt (weekend DAMs are always lower)?

  uv run python -m analysis.scripts.holiday_aware_checks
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
from prod.tech.mcx_calendar import CLOSED


def open_trade(P: dict) -> None:
    ds = pl.read_parquet(MCX_CACHE_DIR / "daily_summary.parquet").filter(pl.col("contract_rank") == 1).select("date", "ticker", "expiry")
    tk_of = dict(zip(ds["date"], ds["ticker"])); exp_of = dict(zip(ds["date"], ds["expiry"]))
    t = pl.read_parquet(MCX_CACHE_DIR / "front_ticks.parquet", columns=["day", "ts", "BuyPrice", "SellPrice"]).filter(
        (pl.col("BuyPrice") > 0) & (pl.col("SellPrice") > pl.col("BuyPrice")))
    days = sorted(t["day"].unique().to_list())
    by = {d: (g["ts"].to_numpy(), g["BuyPrice"].to_numpy(), g["SellPrice"].to_numpy()) for (d,), g in t.sort("day", "ts").group_by("day")}
    hol = set(CLOSED)

    def q(day, s, before=False):
        ts, b, a = by[day]
        i = np.searchsorted(ts, s, side="right") - 1 if before else np.searchsorted(ts, s)
        ok = (i >= 0 and s - ts[i] < 3600) if before else (i < len(ts) and ts[i] - s < 120)
        return (b[i], a[i]) if ok else (np.nan, np.nan)

    def ref(x):  # expected DAM for a closed day: same weekday 1-2 weeks back; a weekday holiday -> the last two Sundays
        if x in hol and x.weekday() < 5:
            sun = x - dt.timedelta((x.weekday() + 1) % 7 or 7)
            r = [P.get(sun), P.get(sun - dt.timedelta(7))]
        else:
            r = [P.get(x - dt.timedelta(7 * k)) for k in (1, 2)]
        return None if None in r else float(np.mean(r))

    rows = []
    for p, d in zip(days[:-1], days[1:]):
        if (d - p).days < 2 or tk_of.get(p) is None or tk_of.get(d) != tk_of[p]:
            continue
        exp = exp_of[p]; y, m = exp.year, exp.month
        dim = (dt.date(y + (m == 12), m % 12 + 1, 1) - dt.date(y, m, 1)).days
        un = [p + dt.timedelta(k) for k in range(2, (d - p).days + 1)]
        rf = [ref(x) for x in un]
        if None in rf or any(x not in P for x in un) or not any((x.year, x.month) == (y, m) for x in un):
            continue
        news = sum(P[x] - r for x, r in zip(un, rf) if (x.year, x.month) == (y, m)) / dim
        b0, a0 = q(p, 84000, before=True)
        r = {"d": d, "news": news, "holiday": any(x in hol for x in un), "base": (b0 + a0) / 2}
        for lab, s in (("0902", 32520), ("0930", 34200)):
            r[f"b{lab}"], r[f"a{lab}"] = q(d, s)
        rows.append(r)
    D = pl.DataFrame(rows).filter(pl.col("b0902").is_not_nan() & pl.col("b0930").is_not_nan() & pl.col("base").is_not_nan())
    print(f"(1) open trade 09:02 -> 09:30, holidays judged vs Sundays: {D.height} days ({D['holiday'].sum()} with a holiday)")
    for lab, S in (("all", D), ("weekends only", D.filter(~pl.col("holiday")))):
        mid = ((S["b0902"] + S["a0902"]) / 2).to_numpy(); left = S["news"].to_numpy() - (mid - S["base"].to_numpy())
        for k in (0, 20, 40):
            sel = np.abs(left) >= k; side = np.sign(left[sel])
            e = np.where(side > 0, S["a0902"].to_numpy()[sel], S["b0902"].to_numpy()[sel]); x = np.where(side > 0, S["b0930"].to_numpy()[sel], S["a0930"].to_numpy()[sel])
            fee = np.array([sum(exact_leg_fees_rs(a, b, int(c))) for a, b, c in zip(e, x, side)]) / 50
            net = side * (x - e) - fee; m2m = side * (((S["b0930"] + S["a0930"]) / 2).to_numpy()[sel] - mid[sel])
            print(f"    {lab:<14} |left|>={k:<3} n {sel.sum():>3}  mid-to-mid {m2m.mean():+5.1f}  net {net.mean():+5.1f} ₹/MWh  total ₹{net.sum() * 50:>8,.0f}")


def monday_tilt(P: dict, iex: dict) -> None:
    oof = pl.read_parquet(OOF).sort("date"); mcx = load_mcx_rank1_panel(TICK_DIR); ddr = compute_monthly_ddr_map(iex["dam_daily"])
    strat = MorningPulseStrategy(MorningPulseConfig(rule_mode="mu_times_p", threshold=190.0))
    dates = oof["date"].to_list()
    c = np.full(len(dates), np.nan)
    for i, d in enumerate(dates):
        win = [d - dt.timedelta(k) for k in (2, 1, 0)]
        if d.weekday() == 0 and all(x in P for x in win):
            w = np.array([0.25, 0.5, 1.0]); w /= w.sum(); c[i] = P[d] - float(np.dot(w, [P[x] for x in win]))
    # usual Monday gap from PAST Mondays only (all IEX history, so 2024 already has a long record)
    mons = sorted(d for d in P if d.weekday() == 0 and all(d - dt.timedelta(k) in P for k in (1, 2)))
    gap = {d: P[d] - (0.25 * P[d - dt.timedelta(2)] + 0.5 * P[d - dt.timedelta(1)] + P[d]) / 1.75 for d in mons}
    past = {}
    for d in mons:
        prev = [gap[x] for x in mons if d - dt.timedelta(365) <= x < d]
        past[d] = float(np.mean(prev)) if len(prev) >= 8 else np.nan
    usual = np.array([past.get(d, np.nan) for d in dates])
    mon = np.array([d.weekday() == 0 for d in dates])
    print(f"\n(2) MorningPulse, Monday anchor Sat/Sun/Mon (h=1, a=0.5): Monday gap DAM(Mon) - anchor, mean ₹{np.nanmean(c[mon]):,.0f}, "
          f"positive on {np.mean(c[mon & ~np.isnan(c)] > 0):.0%} of Mondays; usual gap (past year) mean ₹{np.nanmean(usual[mon]):,.0f}")

    def run(name, cc):
        T = pl.DataFrame(run_backtest(mcx, overlay(oof, cc, 0.5), strat, ddr_map=ddr)["trades"])
        p = T["pnl_rs"].to_numpy(); eq = np.cumsum(T.sort("exit_date")["pnl_rs"].to_numpy())
        m = T.filter(pl.col("entry_date").dt.weekday() == 1)
        print(f"    {name:<52} n {T.height:>3} ₹{p.sum():>9,.0f} t {p.mean() / (p.std(ddof=1) / math.sqrt(len(p))):+.2f} DD ₹{(eq - np.maximum.accumulate(eq)).min():>8,.0f} "
              f"| Mondays {m.height}: long {int((m['side'] > 0).sum())} short {int((m['side'] < 0).sum())} ₹{m['pnl_rs'].sum():>8,.0f}")
    run("today's rule", np.zeros(len(dates)))
    run("anchor as backtested (gap incl. the usual weekend dip)", c)
    run("anchor minus the usual Monday gap (news only)", c - usual)
    run("fixed tilt only (usual Monday gap, no news)", np.where(mon, usual, np.nan))


def main() -> None:
    iex = load_iex_bundle(IEX_DIR); P = dict(zip(iex["dam_daily"]["date"], iex["dam_daily"]["mcp_rs_mwh"]))
    open_trade(P); monday_tilt(P, iex)


if __name__ == "__main__":
    main()
