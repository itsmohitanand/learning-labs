"""How fast does MCX price in the DAMs published while it is closed (weekends, holidays)?

For every gap of 2+ nights between trading days p and d (Fri -> Mon, holidays), same front contract on both days:
  unseen DAM days   p+2 .. d   (DAM(p+1) is out ~13:00 on p, before the close; the rest print while MCX is shut)
  news              sum over unseen days of (DAM - mean of the same weekday 1 and 2 weeks earlier) / days in month,
                    i.e. the surprise's mechanical weight in the contract's settlement (delivery month only;
                    before the delivery month the same sum without the 1/days-in-month weight is reported separately)
  move(τ)           mid at time τ on d (09:01, 09:05, 09:15, 09:30, 10:00, 12:00, 16:00, 23:00) - mid at 23:20 on p
Regress move(τ) on news: slope(τ) (1.0 = the market moves exactly the mechanical amount) and its share of the
end-of-day slope (how much of the adjustment is done by τ).

  uv run python -m analysis.scripts.weekend_dam_adjustment
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl

from prod.tech.config import IEX_DIR, MCX_CACHE_DIR

TIMES = {"09:01": 9 * 3600 + 60, "09:05": 9 * 3600 + 300, "09:15": 9 * 3600 + 900, "09:30": 9 * 3600 + 1800,
         "10:00": 36000, "12:00": 43200, "16:00": 57600, "23:00": 82800}


def main() -> None:
    dam = pl.read_parquet(IEX_DIR / "dam_daily.parquet").select("date", "mcp_rs_mwh")
    P = dict(zip(dam["date"], dam["mcp_rs_mwh"]))
    ds = pl.read_parquet(MCX_CACHE_DIR / "daily_summary.parquet").filter(pl.col("contract_rank") == 1).select("date", "ticker", "expiry")
    tk_of = dict(zip(ds["date"], ds["ticker"])); exp_of = dict(zip(ds["date"], ds["expiry"]))
    t = pl.read_parquet(MCX_CACHE_DIR / "front_ticks.parquet", columns=["day", "ts", "BuyPrice", "SellPrice"]).filter(
        (pl.col("BuyPrice") > 0) & (pl.col("SellPrice") > pl.col("BuyPrice"))).with_columns(((pl.col("BuyPrice") + pl.col("SellPrice")) / 2).alias("mid"))
    days = sorted(t["day"].unique().to_list())
    by_day = {d: (g["ts"].to_numpy(), g["mid"].to_numpy()) for (d,), g in t.sort("day", "ts").group_by("day")}

    def mid_at(day, sec, before=False):
        ts, m = by_day[day]
        i = np.searchsorted(ts, sec, side="right") - 1 if before else np.searchsorted(ts, sec)
        if before:
            return m[i] if i >= 0 and sec - ts[i] < 3600 else np.nan
        return m[i] if i < len(ts) and ts[i] - sec < 600 else np.nan

    rows = []
    for p, d in zip(days[:-1], days[1:]):
        if (d - p).days < 2 or tk_of.get(p) != tk_of.get(d) or tk_of.get(p) is None:
            continue
        exp = exp_of[p]; y, m = exp.year, exp.month
        dim = (dt.date(y + (m == 12), m % 12 + 1, 1) - dt.date(y, m, 1)).days
        unseen = [p + dt.timedelta(i) for i in range(2, (d - p).days + 1)]
        sur = []
        for x in unseen:
            ref = [P.get(x - dt.timedelta(7 * k)) for k in (1, 2)]
            if x not in P or None in ref:
                break
            sur.append((x, P[x] - np.mean(ref)))
        if len(sur) != len(unseen):
            continue
        in_m = [s for x, s in sur if (x.year, x.month) == (y, m)]
        base = mid_at(p, 23 * 3600 + 20 * 60, before=True)
        r = {"p": p, "d": d, "nights": (d - p).days, "deliv": len(in_m) > 0, "news": sum(in_m) / dim if in_m else 0.0,
             "raw_surprise": sum(s for _, s in sur) / len(sur)}
        for k, sec in TIMES.items():
            r[k] = mid_at(d, sec) - base
        nx = days.index(d) + 1
        r["next 09:30"] = (mid_at(days[nx], TIMES["09:30"]) - base) if nx < len(days) and tk_of.get(days[nx]) == tk_of[p] else np.nan
        rows.append(r)
    df = pl.DataFrame(rows)
    cols = list(TIMES) + ["next 09:30"]
    print(f"gaps {df.height} ({df['p'].min()} -> {df['p'].max()}), in delivery month {df['deliv'].sum()}, nights {sorted(set(df['nights']))}")

    def table(sub: pl.DataFrame, x: str, label: str) -> None:
        print(f"\n{label} (n={sub.height}); x = {x}, median |x| = ₹{np.median(np.abs(sub[x])):.1f}")
        ref = None
        for c in reversed(cols):
            s = sub.drop_nulls(c).filter(pl.col(c).is_not_nan())
            if c == "23:00":
                ref = np.polyfit(s[x], s[c], 1)[0]
        for c in cols:
            s = sub.drop_nulls(c).filter(pl.col(c).is_not_nan())
            b = np.polyfit(s[x], s[c], 1)[0]; r = np.corrcoef(s[x], s[c])[0, 1]
            print(f"  {c:<11} n={s.height:>3}  slope {b:+6.2f}  corr {r:+.2f}  share of 23:00 move {b / ref:6.0%}")

    table(df.filter(pl.col("deliv")), "news", "IN DELIVERY MONTH: price move vs mechanical settlement effect of the closed-day DAM surprise")
    table(df.filter(~pl.col("deliv")), "raw_surprise", "BEFORE DELIVERY MONTH: price move vs average closed-day DAM surprise (no mechanical link)")
    # simple trade: at 09:01 / 09:30 on d, go in the news direction if the move so far is smaller than the news, exit 23:00
    s = df.filter(pl.col("deliv") & (pl.col("news").abs() > 5))
    for c in ("09:01", "09:30"):
        left = s.with_columns((pl.col("news") - pl.col(c)).alias("left"), (pl.col("23:00") - pl.col(c)).alias("rest"))
        tr = left.filter(pl.col("left").abs() > 5)
        pnl = (tr["left"].sign() * tr["rest"]).to_numpy() - 8
        print(f"\ntrade the unadjusted part from {c} to 23:00 (|news|>5, |left|>5): n={tr.height}, ₹/MWh {pnl.mean():+.1f}, hit {np.mean(pnl > 0):.0%}")
    df.write_parquet(MCX_CACHE_DIR / "weekend_dam_adjustment.parquet")


if __name__ == "__main__":
    main()
