"""Does the settlement arithmetic matter late in the month, and does MorningPulse's edge fade as expiry nears?

For each trading day t inside the delivery month (rank-1 contract, t < expiry), at the close:
  locked    DAM days d <= t+1 (DAM(t+1) is published ~13:00 on t), MCV-weighted (the exact DDR formula)
  rest      days d > t+1 estimated by the same weekday of the latest known week (d-7, d-14, ...)
  FV        (sum locked p*v + sum rest p_hat * vbar) / (locked v + n_rest * vbar),   vbar = mean MCV of the last 14 known days
  gap       FV - close                       (positive: MCX below where the arithmetic says it settles)
Outcomes: DDR - close (hold to settlement) and close(t+1) - close(t) (next day).

MorningPulse: OOF mu / p_win (data/mcx/ablation_re/oof_baseline_53.parquet); trade when |mu|*p_win >= 190, entry at the
10:00 front-month price, exit at close(t+1) of the same contract. Bucketed by days left to expiry.

  uv run python -m analysis.scripts.settlement_anchor
"""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import polars as pl

from prod.tech.config import IEX_DIR, MCX_CACHE_DIR

COST = 6.0  # ₹/MWh per round trip: half a ₹8-10 spread on entry + fees (settlement leg has no spread)


def load() -> tuple[pl.DataFrame, dict, dict]:
    dam = pl.read_parquet(IEX_DIR / "dam_daily.parquet").select("date", p="mcp_rs_mwh", v="mcv_mwh").sort("date")
    P = dict(zip(dam["date"], dam["p"])); V = dict(zip(dam["date"], dam["v"]))
    ds = pl.read_parquet(MCX_CACHE_DIR / "daily_summary.parquet").sort("date")
    return ds, P, V


def month_days(y: int, m: int) -> list[dt.date]:
    d0 = dt.date(y, m, 1); d1 = dt.date(y + (m == 12), m % 12 + 1, 1)
    return [d0 + dt.timedelta(i) for i in range((d1 - d0).days)]


def build() -> pl.DataFrame:
    ds, P, V = load()
    rows = []
    r1 = ds.filter((pl.col("contract_rank") == 1) & (pl.col("date") < pl.col("expiry"))
                   & (pl.col("date").dt.month() == pl.col("expiry").dt.month()) & (pl.col("date").dt.year() == pl.col("expiry").dt.year()))
    nxt = {(r["ticker"], r["date"]): r["close"] for r in ds.iter_rows(named=True)}
    by_tk = {}
    for r in ds.iter_rows(named=True):
        by_tk.setdefault(r["ticker"], []).append(r["date"])
    for r in r1.iter_rows(named=True):
        t, exp = r["date"], r["expiry"]
        days = month_days(exp.year, exp.month)
        if any(d not in P for d in days):
            continue  # month not complete in our DAM data: no DDR
        ddr = sum(P[d] * V[d] for d in days) / sum(V[d] for d in days)
        known_to = t + dt.timedelta(1)
        lk = [d for d in days if d <= known_to]; rest = [d for d in days if d > known_to]
        hist = [known_to - dt.timedelta(i) for i in range(14)]
        vbar = float(np.mean([V[d] for d in hist if d in V]))
        def phat(d):
            k = 1
            while d - dt.timedelta(7 * k) > known_to:
                k += 1
            return P[d - dt.timedelta(7 * k)]
        S = sum(P[d] * V[d] for d in lk); Vk = sum(V[d] for d in lk)
        fv = (S + sum(phat(d) for d in rest) * vbar) / (Vk + len(rest) * vbar)
        # next trading day close of the same contract
        dl = by_tk[r["ticker"]]; i = dl.index(t)
        c1 = nxt.get((r["ticker"], dl[i + 1])) if i + 1 < len(dl) else None
        rows.append({"date": t, "ticker": r["ticker"], "expiry": exp, "close": r["close"], "ddr": ddr, "fv": fv,
                     "mtd": S / Vk, "n_rest": len(rest), "w_rest": len(rest) * vbar / (Vk + len(rest) * vbar),
                     "td_left": sum(1 for d in dl[i + 1:] if d <= exp), "close_next": c1})
    return pl.DataFrame(rows).with_columns(
        (pl.col("fv") - pl.col("close")).alias("gap"), (pl.col("ddr") - pl.col("close")).alias("to_settle"),
        (pl.col("close_next") - pl.col("close")).alias("next_day"))


def bucket(n: pl.Expr) -> pl.Expr:
    return pl.when(n <= 3).then(pl.lit("a) 0-3 days left")).when(n <= 7).then(pl.lit("b) 4-7")).when(n <= 14).then(pl.lit("c) 8-14")).otherwise(pl.lit("d) 15+"))


def main() -> None:
    df = build()
    print(f"delivery-month days {df.height}, months {df['expiry'].n_unique()} ({df['date'].min()} -> {df['date'].max()})\n")
    df = df.with_columns(bucket(pl.col("n_rest")).alias("b"))
    print("=== does the gap (fair value - MCX close) predict settlement? ===")
    print(f"{'days left (DAM)':<18}{'n':>5}{'months':>7}{'|gap| med':>10}{'corr(gap, DDR-close)':>22}{'slope':>7}{'hit':>7}"
          f"{'  rule |gap|>15: n, ₹/MWh net, t'}")
    for (b,), s in sorted(df.group_by("b"), key=lambda x: x[0]):
        g = s["gap"].to_numpy(); y = s["to_settle"].to_numpy()
        c = np.corrcoef(g, y)[0, 1]; slope = np.polyfit(g, y, 1)[0]; hit = np.mean(np.sign(g) == np.sign(y)) * 100
        tr = np.abs(g) > 15
        pnl = np.sign(g[tr]) * y[tr] - COST
        # cluster by month: one mean per contract
        ms = s.filter(pl.Series(tr)).with_columns(pl.Series("pnl", pnl)).group_by("expiry").agg(pl.col("pnl").mean())["pnl"].to_numpy()
        tt = ms.mean() / (ms.std(ddof=1) / math.sqrt(len(ms))) if len(ms) > 2 else float("nan")
        print(f"{b:<18}{s.height:>5}{s['expiry'].n_unique():>7}{np.median(np.abs(g)):>10.0f}{c:>+22.3f}{slope:>7.2f}{hit:>6.0f}%"
              f"   {tr.sum():>4}, {pnl.mean() if tr.any() else float('nan'):>+7.1f}, {tt:+.2f} (by month)")
    print("\n(slope 1 = the gap closes fully by settlement; the rule holds to settlement, cost ₹6/MWh)")

    print("\n=== who predicts settlement better? median |error| ₹/MWh ===")
    for (b,), s in sorted(df.group_by("b"), key=lambda x: x[0]):
        print(f"{b:<18} MCX close {np.median(np.abs(s['to_settle'])):6.0f} | fair value {np.median(np.abs(s['ddr'] - s['fv'])):6.0f}"
              f" | locked MTD only {np.median(np.abs(s['ddr'] - s['mtd'])):6.0f}")
    print("\n=== does the gap predict the NEXT DAY's move? (what a daily trader can capture) ===")
    s2 = df.drop_nulls("next_day")
    for (b,), s in sorted(s2.group_by("b"), key=lambda x: x[0]):
        g = s["gap"].to_numpy(); y = s["next_day"].to_numpy()
        print(f"{b:<18} n={s.height:>4} corr {np.corrcoef(g, y)[0, 1]:+.3f}  slope {np.polyfit(g, y, 1)[0]:+.2f}")

    # ---- MorningPulse by days left
    oof = pl.read_parquet(MCX_CACHE_DIR / "ablation_re" / "oof_baseline_53.parquet").select("date", "mu", "p_win", "y_true")
    tk = pl.read_parquet(MCX_CACHE_DIR / "front_ticks.parquet", columns=["day", "ts", "LTP", "BuyPrice", "SellPrice"])
    p10 = (tk.filter((pl.col("ts") >= 36000) & (pl.col("BuyPrice") > 0) & (pl.col("SellPrice") > 0)).sort("day", "ts")
           .group_by("day").agg(((pl.col("BuyPrice") + pl.col("SellPrice")) / 2).first().alias("px10")).rename({"day": "date"}))
    m = df.join(oof, on="date", how="inner").join(p10, on="date", how="inner").drop_nulls("close_next")
    m = m.with_columns((pl.col("mu").abs() * pl.col("p_win") >= 190).alias("trade"),
                       (pl.col("mu").sign() * (pl.col("close_next") - pl.col("px10")) - COST).alias("mp_pnl"),
                       pl.col("mu").sign().alias("mp_side"))
    print("\n=== MorningPulse (|mu|*P>=190; 10:00 -> close(t+1), delivery month only) by days left ===")
    for (b,), s in sorted(m.filter(pl.col("trade")).group_by(bucket(pl.col("n_rest")).alias("b")), key=lambda x: x[0]):
        y = s["mp_pnl"].to_numpy()
        hit_dam = float(((s["mu"].sign() == s["y_true"].sign()).mean() or 0) * 100)
        agree = s.filter(pl.col("mp_side") == pl.col("gap").sign())
        dis = s.filter(pl.col("mp_side") != pl.col("gap").sign())
        print(f"{b:<18} trades {s.height:>3}  ΔDAM sign hit {hit_dam:4.0f}%  MCX ₹/MWh {y.mean():+6.1f} (t {y.mean() / (y.std(ddof=1) / math.sqrt(len(y))):+.2f})"
              f" | MP agrees with gap: n={agree.height} {agree['mp_pnl'].mean() if agree.height else float('nan'):+.1f}"
              f"  disagrees: n={dis.height} {dis['mp_pnl'].mean() if dis.height else float('nan'):+.1f}")
    df.write_parquet(MCX_CACHE_DIR / "settlement_anchor.parquet")


if __name__ == "__main__":
    main()
