"""Noon momentum: direction of the mid move 11:40 -> 11:50 IST (the DAM auction window), enter that way at 12:00, exit at the close.

Front ELECDMBL contract, last quote at or before each time; entry crosses the spread at 12:00, exit crosses at the close
(last quote of the day). One trade a day, 1 lot, exact fees. Variants: minimum |move| and entry time.

  uv run python -m analysis.scripts.noon_momentum
"""

from __future__ import annotations

import numpy as np
import polars as pl

from analysis.scripts.tick_shock import load_front_ticks
from prod.tech.costs import exact_rt_fee_rs


def at(q: pl.DataFrame, hhmm: str, name: str) -> pl.DataFrame:
    t = int(hhmm[:2]) * 3600 + int(hhmm[3:]) * 60
    return (q.filter(pl.col("ts") <= t).group_by("day").agg(pl.col("BuyPrice").last().alias(f"b_{name}"),
                                                         pl.col("SellPrice").last().alias(f"a_{name}"), pl.col("ts").last().alias(f"t_{name}")))


def main() -> None:
    q = load_front_ticks().filter((pl.col("BuyPrice") > 0) & (pl.col("SellPrice") >= pl.col("BuyPrice"))).sort("day", "seq")
    close = q.group_by("day").agg(pl.col("BuyPrice").last().alias("b_close"), pl.col("SellPrice").last().alias("a_close"), pl.col("ts").last().alias("t_close"))
    D = at(q, "11:40", "s").join(at(q, "11:50", "e"), on="day").join(at(q, "12:00", "in"), on="day").join(at(q, "12:30", "in2"), on="day").join(close, on="day")
    D = D.filter((pl.col("t_s") >= 11 * 3600 + 20 * 60) & (pl.col("t_close") >= 21 * 3600)).sort("day").with_columns(
        ((pl.col("b_e") + pl.col("a_e")) / 2 - (pl.col("b_s") + pl.col("a_s")) / 2).alias("move"))
    days = D["day"].to_list(); half = days[len(days) // 2]
    print(f"{D.height} days {days[0]} -> {days[-1]}; median |11:40->11:50 move| ₹{D['move'].abs().median():.1f}")
    mid_in = ((D["b_in"] + D["a_in"]) / 2).to_numpy(); mid_close = ((D["b_close"] + D["a_close"]) / 2).to_numpy()
    print(f"corr(11:40->11:50 move, 12:00->close move) {np.corrcoef(D['move'], mid_close - mid_in)[0, 1]:+.3f}\n")
    for entry in ("in", "in2"):
        b, a = D[f"b_{entry}"].to_numpy(), D[f"a_{entry}"].to_numpy()
        for k in (0.5, 5, 10, 20, 40):
            s = np.where(np.abs(D["move"].to_numpy()) >= k, np.sign(D["move"].to_numpy()), 0)
            ent = np.where(s > 0, a, b); ex = np.where(s > 0, D["b_close"], D["a_close"])
            fee = np.array([exact_rt_fee_rs(min(x, y), max(x, y)) for x, y in zip(ent, ex)])
            pnl = np.where(s != 0, s * (ex - ent) * 50 - fee, 0.0); k_ = s != 0
            T = D.select("day").with_columns(pl.Series("pnl", pnl)).filter(pl.Series(k_))
            mo = T.group_by(pl.col("day").dt.strftime("%Y-%m")).agg(pl.col("pnl").sum())["pnl"].to_numpy()
            eq = T["pnl"].cum_sum(); h1 = T.filter(pl.col("day") < half)["pnl"].sum(); h2 = T.filter(pl.col("day") >= half)["pnl"].sum()
            tt = mo.mean() / (mo.std(ddof=1) / np.sqrt(len(mo)))
            print(f"enter {'12:00' if entry == 'in' else '12:30'}, |move|>=₹{k:<4}: trades {T.height:3d}  net ₹{T['pnl'].sum():>9,.0f}  "
                  f"per trade ₹{T['pnl'].mean():>6,.0f}  win {(T['pnl'] > 0).mean() * 100:4.1f}%  maxDD ₹{float((eq - eq.cum_max()).min()):>9,.0f}  "
                  f"+months {np.sum(mo > 0)}/{len(mo)}  t {tt:+.2f}  | halves ₹{h1:,.0f} / ₹{h2:,.0f}")
        print()
    s = np.sign(D["move"].to_numpy()); ent = np.where(s > 0, D["a_in"], D["b_in"]); ex = np.where(s > 0, D["b_close"], D["a_close"])
    T = D.select("day").with_columns(pl.Series("pnl", s * (ex - ent) * 50 - np.array([exact_rt_fee_rs(min(x, y), max(x, y)) for x, y in zip(ent, ex)])))
    print(T.group_by(pl.col("day").dt.strftime("%Y-%m").alias("month")).agg(pl.len().alias("trades"), pl.col("pnl").sum().round(0),
          (pl.col("pnl") > 0).mean().round(2).alias("win")).sort("month"))


if __name__ == "__main__":
    main()
