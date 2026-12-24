"""Momentum on slower scales: do sustained moves (not 100-second spikes) continue for the next 1-2 hours?

Front ELECDMBL contract, 5-minute grid of bid/ask/mid and open interest, 10:00-21:30 IST decision points.
Follow-the-move rules (no model fitting; a small grid, so every rule is also shown on each half of the sample):
  trend      : |move over last L min| >= k          -> follow for H min
  clean trend: same, and efficiency = |move| / path length over L >= 0.5 (steady, not one spike)
  breakout   : mid breaks the day's high / low (after 10:30) by >= k -> follow
  trend + OI : trend and open interest rose over L (new positions in the direction of the move)
Fills: cross the spread in and out, exact fees, 1 lot, one position at a time.

  uv run python -m analysis.scripts.tick_momentum
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl

from analysis.scripts.tick_shock import load_front_ticks
from prod.tech.costs import exact_rt_fee_rs

GRID = 300
START, END = 9 * 3600 + 5 * 60, 23 * 3600 + 25 * 60


def grid() -> pl.DataFrame:
    q = (load_front_ticks().filter((pl.col("BuyPrice") > 0) & (pl.col("SellPrice") >= pl.col("BuyPrice")))
         .with_columns(((pl.col("ts") // GRID) * GRID + GRID).alias("g"))
         .group_by("day", "g").agg(pl.col("BuyPrice").last().alias("bid"), pl.col("SellPrice").last().alias("ask"),
                                   pl.col("OpenInterest").last().alias("oi")).sort("day", "g"))
    q = q.filter(pl.col("g").is_between(START, END)).with_columns(((pl.col("bid") + pl.col("ask")) / 2).alias("mid"))
    # forward-fill onto a complete 5-min grid per day
    full = q.select("day").unique().join(pl.DataFrame({"g": np.arange(START // GRID * GRID + GRID, END, GRID)}), how="cross")
    return full.join(q, on=["day", "g"], how="left").sort("day", "g").with_columns(
        pl.col("bid", "ask", "mid", "oi").forward_fill().over("day")).drop_nulls()


def signals(G: pl.DataFrame) -> pl.DataFrame:
    out = G
    for Lm in (30, 60, 120):
        n = Lm // 5
        out = out.with_columns(
            (pl.col("mid") - pl.col("mid").shift(n).over("day")).alias(f"r{Lm}"),
            pl.col("mid").diff().abs().rolling_sum(n).over("day").alias(f"path{Lm}"),
            (pl.col("oi") - pl.col("oi").shift(n).over("day")).alias(f"doi{Lm}"))
    out = out.with_columns(pl.col("mid").cum_max().shift(1).over("day").alias("hi"), pl.col("mid").cum_min().shift(1).over("day").alias("lo"))
    for H in (60, 120):
        n = H // 5
        out = out.with_columns(pl.col("bid").shift(-n).over("day").alias(f"bid_{H}"), pl.col("ask").shift(-n).over("day").alias(f"ask_{H}"),
                               (pl.col("mid").shift(-n).over("day") - pl.col("mid")).alias(f"y{H}"))
    return out.filter(pl.col("g").is_between(10 * 3600, 21 * 3600 + 30 * 60))


def backtest(S: pl.DataFrame, side: np.ndarray, H: int) -> np.ndarray:
    day, g, b, a = S["day"].to_list(), S["g"].to_numpy(), S["bid"].to_numpy(), S["ask"].to_numpy()
    b2, a2 = S[f"bid_{H}"].to_numpy(), S[f"ask_{H}"].to_numpy()
    res, busy, cur = [], -1, None
    for i in range(len(side)):
        if day[i] != cur:
            cur, busy = day[i], -1
        if side[i] == 0 or g[i] < busy or not np.isfinite(b2[i]):
            continue
        ent, ex = (a[i], b2[i]) if side[i] > 0 else (b[i], a2[i])
        res.append((day[i], side[i] * (ex - ent) * 50 - exact_rt_fee_rs(min(ent, ex), max(ent, ex))))
        busy = g[i] + H * 60
    return res


def show(name: str, S: pl.DataFrame, side: np.ndarray, H: int, mid_day: dt.date) -> None:
    T = backtest(S, side, H)
    if len(T) < 15:
        return
    d = np.array([x[0] for x in T]); v = np.array([x[1] for x in T])
    h1, h2 = v[d < mid_day], v[d >= mid_day]
    print(f"{name:42s} H={H:3d}  trades {len(v):4d}  net ₹{v.sum():>9,.0f}  per trade ₹{v.mean():>5,.0f}  win {np.mean(v > 0) * 100:4.1f}%  "
          f"| 1st half ₹{h1.sum():>8,.0f} ({len(h1)})  2nd half ₹{h2.sum():>8,.0f} ({len(h2)})")


def main() -> None:
    S = signals(grid())
    days = sorted(S["day"].unique().to_list()); mid_day = days[len(days) // 2]
    print(f"{S.height} 5-min points on {len(days)} days; halves split at {mid_day}")
    for Lm in (30, 60, 120):
        print(f"corr(move over last {Lm:3d} min, next 60 min) {S.select(pl.corr(f'r{Lm}', 'y60')).item():+.3f}   "
              f"next 120 min {S.select(pl.corr(f'r{Lm}', 'y120')).item():+.3f}")
    print()
    for Lm in (30, 60, 120):
        r, path, doi = S[f"r{Lm}"].to_numpy(), S[f"path{Lm}"].to_numpy(), S[f"doi{Lm}"].to_numpy()
        eff = np.abs(r) / np.maximum(path, 1)
        for k in (20, 40, 60):
            for H in (60, 120):
                base = np.where(np.abs(r) >= k, np.sign(r), 0)
                show(f"trend L={Lm} |move|>={k}", S, base, H, mid_day)
                show(f"clean trend L={Lm} |move|>={k} eff>=0.5", S, np.where(eff >= 0.5, base, 0), H, mid_day)
                show(f"trend + OI rising L={Lm} |move|>={k}", S, np.where(doi > 0, base, 0), H, mid_day)
    mid, hi, lo, g = S["mid"].to_numpy(), S["hi"].to_numpy(), S["lo"].to_numpy(), S["g"].to_numpy()
    for k in (0, 10, 20):
        side = np.where(g >= 10 * 3600 + 30 * 60, np.where(mid >= hi + k, 1, np.where(mid <= lo - k, -1, 0)), 0)
        for H in (60, 120):
            show(f"breakout of day high/low by >= {k}", S, side, H, mid_day)


if __name__ == "__main__":
    main()
