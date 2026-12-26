"""Passive market making on MCX ELECDMBL front month (L1 ticks): is the spread worth earning?

Quotes from the book of the previous tick: bid = best bid - k, ask = best ask + k (k in rupees, 1 tick = ₹1).
Fill when a trade prints at (optimistic) or through (strict: we are last in the queue) our price.
Max 1 lot. Flat: quote both sides. Long: only the exit ask (best ask + exit_k); short: only the exit bid.
Stop: if the mid moves `stop` against the position, exit by crossing the spread. Quoting only inside the windows;
at each window end any position is closed by crossing. MP lean (optional): open only on the side of MP's mu for the day.
Fees: ₹1.8/MWh per round trip (brokerage ₹20/order + exchange + CTT + stamp, at 1 lot). Lot = 50 MWh.
Ignored: queue position at the touch beyond the strict rule, our own impact, API latency (see --lag), partial fills.

  uv run python -m analysis.scripts.market_making_sim
"""

from __future__ import annotations

import argparse

import numpy as np
import polars as pl

from prod.tech.config import MCX_CACHE_DIR

LOT, FEE_RT = 50.0, 1.8
WINDOWS = [(9 * 3600 + 15 * 60, 11 * 3600 + 25 * 60), (13 * 3600 + 45 * 60, 22 * 3600 + 45 * 60)]


def load() -> pl.DataFrame:
    t = pl.read_parquet(MCX_CACHE_DIR / "front_ticks.parquet").sort("day", "seq")
    return t.with_columns(
        pl.when((pl.col("BuyPrice") > 0) & (pl.col("SellPrice") > pl.col("BuyPrice"))).then(pl.col("BuyPrice")).alias("bb"),
        pl.when((pl.col("BuyPrice") > 0) & (pl.col("SellPrice") > pl.col("BuyPrice"))).then(pl.col("SellPrice")).alias("ba"),
    ).with_columns(pl.col("bb").forward_fill().over("day"), pl.col("ba").forward_fill().over("day"))


def sim_day(ts, ltp, ltq, bb, ba, k, exit_k, strict, stop, lean, lag):
    """Returns list of round-trip P&L (₹/MWh, before fees) and entry info."""
    n = len(ts)
    # book used for quoting at tick i: the last book at least `lag` seconds before ts[i] (lag=0: previous tick)
    if lag > 0:
        j = np.searchsorted(ts, ts - lag, side="right") - 1
    else:
        j = np.arange(n) - 1
    trips = []
    pos, entry, ent_ts, mae = 0, 0.0, 0, 0.0
    for i in range(1, n):
        q = j[i]
        if q < 0 or np.isnan(bb[q]) or np.isnan(ba[q]):
            continue
        t = ts[i]
        in_win = any(a <= t < b for a, b in WINDOWS)
        # close at window end / stop by crossing the current book
        if pos != 0:
            mid = (bb[i] + ba[i]) / 2 if not (np.isnan(bb[i]) or np.isnan(ba[i])) else np.nan
            if not np.isnan(mid):
                mae = min(mae, pos * (mid - entry))
            end_of_win = not in_win
            stopped = stop > 0 and not np.isnan(mid) and pos * (mid - entry) <= -stop
            if end_of_win or stopped:
                px = bb[i] if pos > 0 else ba[i]
                if not np.isnan(px):
                    trips.append((pos * (px - entry), ent_ts, "stop" if stopped else "eow", mae))
                    pos = 0
                continue
        if not in_win or ltq[i] <= 0:
            continue
        p = ltp[i]
        bid_q = bb[q] - (exit_k if pos < 0 else k)
        ask_q = ba[q] + (exit_k if pos > 0 else k)
        hit_bid = p < bid_q if strict else p <= bid_q
        hit_ask = p > ask_q if strict else p >= ask_q
        if pos == 0:
            if hit_bid and lean >= 0:
                pos, entry, ent_ts, mae = 1, bid_q, t, 0.0
            elif hit_ask and lean <= 0:
                pos, entry, ent_ts, mae = -1, ask_q, t, 0.0
        elif pos > 0 and hit_ask:
            trips.append((ask_q - entry, ent_ts, "passive", mae))
            pos = 0
        elif pos < 0 and hit_bid:
            trips.append((entry - bid_q, ent_ts, "passive", mae))
            pos = 0
    return trips


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lag", type=float, default=0.0, help="seconds between the book we quote from and the trade (API latency)")
    ap.add_argument("--afternoon", action="store_true", help="quote only 14:00-22:45 (skip the open and the pre-DAM/DAM-result hours)")
    ap.add_argument("--ks", default="0,1,2,4,8", help="comma list of quote offsets k")
    ap.add_argument("--window", default=None, help='quote only in this IST window, e.g. "16:00-22:00"')
    a = ap.parse_args()
    if a.afternoon:
        WINDOWS[:] = [(14 * 3600, 22 * 3600 + 45 * 60)]
    if a.window:
        lo, hi = (int(x.split(":")[0]) * 3600 + int(x.split(":")[1]) * 60 for x in a.window.split("-"))
        WINDOWS[:] = [(lo, hi)]
    ks = [int(x) for x in a.ks.split(",")]
    t = load()
    days = t.partition_by("day", as_dict=True, maintain_order=True)
    mp = pl.read_parquet(MCX_CACHE_DIR / "ablation_re" / "oof_baseline_53.parquet").select("date", "mu")
    mu = dict(zip(mp["date"].to_list(), mp["mu"].to_list()))
    print(f"tick days {len(days)} ({t['day'].min()} -> {t['day'].max()}); trades {int((t['LTQ'] > 0).sum())}; lag {a.lag}s")
    arrays = {d[0]: (g["ts"].to_numpy(), g["LTP"].to_numpy(), g["LTQ"].to_numpy(), g["bb"].to_numpy(), g["ba"].to_numpy()) for d, g in days.items()}

    def run(k, exit_k, strict, stop, use_lean):
        rows = []
        for day, (ts, ltp, ltq, bb, ba) in arrays.items():
            lean = 0
            if use_lean:
                m = mu.get(day)
                if m is None:
                    continue
                lean = 1 if m > 0 else -1
            for pnl, ets, why, mae in sim_day(ts, ltp, ltq, bb, ba, k, exit_k, strict, stop, lean, a.lag):
                rows.append((day, ets, pnl, why, mae))
        if not rows:
            return None
        r = pl.DataFrame(rows, schema=["day", "ts", "gross", "why", "mae"], orient="row").with_columns(
            ((pl.col("gross") - FEE_RT) * LOT).alias("net_rs"))
        return r

    print(f"\n{'k':>3}{'exit_k':>7}{'fill':>8}{'stop':>6}{'lean':>6} | {'trips':>6}{'gross/MWh':>10}{'net/lot':>9}{'total ₹':>11}"
          f"{'win%':>6}{'+mo':>6}{'2026 ₹':>11}{'maxDD ₹':>10}{'worst trip':>11}{'worst open':>11}  exits passive/stop/eow")
    grid = [(k, ek, s, st, ln) for s in (False, True) for k in ks for ek in (0,) for st in (0,) for ln in (False, True)]
    best = []
    for k, ek, strict, stop, lean in grid:
        r = run(k, ek, strict, stop, lean)
        if r is None:
            continue
        mo = r.group_by(pl.col("day").dt.strftime("%Y-%m")).agg(pl.col("net_rs").sum())
        y26 = r.filter(pl.col("day").dt.year() == 2026)["net_rs"].sum()
        ex = r["why"].value_counts()
        exs = "/".join(str(int(ex.filter(pl.col("why") == w)["count"].sum())) for w in ("passive", "stop", "eow"))
        eq = np.cumsum(r.sort("day", "ts")["net_rs"].to_numpy())
        dd = float((eq - np.maximum.accumulate(np.maximum(eq, 0))).min())
        print(f"{k:>3}{ek:>7}{'strict' if strict else 'optim':>8}{stop:>6}{'MP' if lean else '-':>6} | {r.height:>6}{r['gross'].mean():>10.2f}"
              f"{r['net_rs'].mean():>9.0f}{r['net_rs'].sum():>11,.0f}{(r['net_rs'] > 0).mean() * 100:>6.0f}"
              f"{int((mo['net_rs'] > 0).sum()):>3}/{mo.height:<2}{y26:>11,.0f}{dd:>10,.0f}{r['net_rs'].min():>11,.0f}{r['mae'].min() * LOT:>11,.0f}  {exs}")
        best.append((r["net_rs"].sum(), k, strict, stop, lean, r))
    # markouts of opening fills for the best strict setting, by hour
    strict_best = max((b for b in best if b[2]), key=lambda b: b[0])
    print(f"\nbest strict setting: k={strict_best[1]} stop={strict_best[3]} lean={'MP' if strict_best[4] else '-'} -> ₹{strict_best[0]:,.0f}")
    r = strict_best[5].with_columns((pl.col("ts") // 3600).alias("hour"))
    print(r.group_by("hour").agg(pl.len().alias("trips"), pl.col("gross").mean().round(2).alias("gross/MWh"),
                                 pl.col("net_rs").sum().round(0).alias("net ₹")).sort("hour"))
    print(r.group_by(pl.col("day").dt.strftime("%Y-%m").alias("m")).agg(pl.len().alias("trips"), pl.col("net_rs").sum().round(0).alias("net ₹")).sort("m"))


if __name__ == "__main__":
    main()
