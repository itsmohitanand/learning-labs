"""Trade the unabsorbed weekend/holiday DAM news at the open: enter 09:01 (or later), exit 09:30, real bid/ask.

First trading day d after a closure (delivery month), news = mechanical settlement effect of the closed-time DAM surprises
(as weekend_absorption_curve.py). left = news - (mid at entry - mid at 23:20 on the last trading day p).
Trade sign(left) when |left| >= k: buy at the ask / sell at the bid at entry, exit at the 09:30 bid/ask; exact fees.
Also: sign(news) alone (ignore what is already priced).

  uv run python -m analysis.scripts.weekend_open_trade
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl

from prod.tech.config import IEX_DIR, MCX_CACHE_DIR
from prod.tech.costs import exact_leg_fees_rs


def main() -> None:
    dam = pl.read_parquet(IEX_DIR / "dam_daily.parquet").select("date", "mcp_rs_mwh"); P = dict(zip(dam["date"], dam["mcp_rs_mwh"]))
    ds = pl.read_parquet(MCX_CACHE_DIR / "daily_summary.parquet").filter(pl.col("contract_rank") == 1).select("date", "ticker", "expiry")
    tk_of = dict(zip(ds["date"], ds["ticker"])); exp_of = dict(zip(ds["date"], ds["expiry"]))
    t = pl.read_parquet(MCX_CACHE_DIR / "front_ticks.parquet", columns=["day", "ts", "BuyPrice", "SellPrice"]).filter(
        (pl.col("BuyPrice") > 0) & (pl.col("SellPrice") > pl.col("BuyPrice")))
    days = sorted(t["day"].unique().to_list())
    by = {d: (g["ts"].to_numpy(), g["BuyPrice"].to_numpy(), g["SellPrice"].to_numpy()) for (d,), g in t.sort("day", "ts").group_by("day")}

    def q(day, s, before=False):
        ts, b, a = by[day]
        i = np.searchsorted(ts, s, side="right") - 1 if before else np.searchsorted(ts, s)
        ok = (i >= 0 and s - ts[i] < 3600) if before else (i < len(ts) and ts[i] - s < 120)
        return (b[i], a[i]) if ok else (np.nan, np.nan)

    def sur(x):
        r = [P.get(x - dt.timedelta(7 * k)) for k in (1, 2)]
        return None if x not in P or None in r else P[x] - float(np.mean(r))

    rows = []
    for p, d in zip(days[:-1], days[1:]):
        if (d - p).days < 2 or tk_of.get(p) is None or tk_of.get(d) != tk_of[p]:
            continue
        exp = exp_of[p]; y, m = exp.year, exp.month
        dim = (dt.date(y + (m == 12), m % 12 + 1, 1) - dt.date(y, m, 1)).days
        un = [p + dt.timedelta(k) for k in range(2, (d - p).days + 1)]; su = [sur(x) for x in un]
        if None in su or not any((x.year, x.month) == (y, m) for x in un):
            continue
        news = sum(s for x, s in zip(un, su) if (x.year, x.month) == (y, m)) / dim
        b0, a0 = q(p, 23 * 3600 + 20 * 60, before=True); base = (b0 + a0) / 2
        r = {"d": d, "dow": d.strftime("%a"), "news": news, "holiday": d.weekday() != 0 or (d - p).days > 3}
        for lab, s in (("0901", 9 * 3600 + 60), ("0902", 9 * 3600 + 120), ("0905", 9 * 3600 + 300), ("0930", 9 * 3600 + 1800)):
            r[f"b{lab}"], r[f"a{lab}"] = q(d, s)
        rows.append(r)
    D = pl.DataFrame(rows)
    print(f"first days after a closure, delivery month: {D.height} ({D['holiday'].sum()} after a holiday)")
    for lab in ("0901", "0902", "0905"):
        s = D.filter(pl.col(f"b{lab}").is_not_nan() & pl.col("b0930").is_not_nan())
        print(f"  spread at {lab[:2]}:{lab[2:]} median ₹{(s[f'a{lab}'] - s[f'b{lab}']).median():.1f}, at 09:30 ₹{(s['a0930'] - s['b0930']).median():.1f} (n={s.height})")
    print()

    # store base for left
    base = []
    for r in D.iter_rows(named=True):
        i = days.index(r["d"]); p = days[i - 1]
        b0, a0 = q(p, 23 * 3600 + 20 * 60, before=True); base.append((b0 + a0) / 2)
    D = D.with_columns(pl.Series("base", base))
    print(f"{'entry':<7}{'signal':<16}{'min':>5}{'n':>4}{'₹/MWh net':>11}{'hit':>6}{'total ₹ (1 lot)':>17}{'mid-to-mid ₹/MWh':>18}")
    for lab in ("0901", "0902", "0905"):
        s = D.filter(pl.col(f"b{lab}").is_not_nan() & pl.col("b0930").is_not_nan() & pl.col("base").is_not_nan())
        mid = ((s[f"b{lab}"] + s[f"a{lab}"]) / 2).to_numpy(); mid30 = ((s["b0930"] + s["a0930"]) / 2).to_numpy()
        left = s["news"].to_numpy() - (mid - s["base"].to_numpy())
        for name, sig in (("unpriced part", left), ("news sign", s["news"].to_numpy())):
            for k in (0, 10, 20, 40):
                sel = np.abs(sig) >= k
                if sel.sum() < 5:
                    continue
                side = np.sign(sig[sel]); e = np.where(side > 0, s[f"a{lab}"].to_numpy()[sel], s[f"b{lab}"].to_numpy()[sel])
                x = np.where(side > 0, s["b0930"].to_numpy()[sel], s["a0930"].to_numpy()[sel])
                fee = np.array([sum(exact_leg_fees_rs(ei, xi, int(si))) for ei, xi, si in zip(e, x, side)]) / 50
                net = side * (x - e) - fee; m2m = side * (mid30[sel] - mid[sel])
                print(f"{lab[:2]}:{lab[2:]:<4}{name:<16}{k:>5}{sel.sum():>4}{net.mean():>+11.1f}{np.mean(net > 0):>6.0%}{net.sum() * 50:>17,.0f}{m2m.mean():>+18.1f}")


if __name__ == "__main__":
    main()
