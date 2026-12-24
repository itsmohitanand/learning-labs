"""MorningPulse: hold over a weekend/holiday to the next trading day's close, or exit at the close of day t?

Basic MorningPulse (monthly walk-forward OOF μ, |μ|·P ≥ 190, 09:30 bid/ask entry, delivery-month contract, 1 lot,
one position at a time). The normal exit is the close of the next MCX trading day. When that day is more than one
calendar day away the position carries an extra gap:
  weekend  — Friday entry, Monday exit (gap 3 days)
  holiday  — any other gap > 1 (an exchange holiday, with or without a weekend)
Exit rules compared: always next trading day | close t when holiday | close t when weekend or holiday | always close t.

  uv run python -m analysis.scripts.mp_holiday_exit
"""

from __future__ import annotations

import numpy as np
import polars as pl

from prod.tech.config import MCX_CACHE_DIR, TICK_DIR
from prod.tech.costs import exact_rt_fee_rs
from prod.tech.data_feeds import load_mcx_rank1_panel


def load() -> pl.DataFrame:
    P = load_mcx_rank1_panel(TICK_DIR, entry_window=(540, 570)).filter(pl.col("in_deliv"))
    oof = pl.read_parquet(MCX_CACHE_DIR / "oof_predictions_monthly.parquet").select("date", "mu", "p_win", "y_true")
    d = P.join(oof, on="date").filter(pl.col("b10").is_finite() & pl.col("a10").is_finite()).sort("date")
    gap = (pl.col("d_p1") - pl.col("date")).dt.total_days()
    return d.with_columns(
        gap.alias("gap"),
        pl.when(gap.is_null() | (gap <= 1)).then(pl.lit("next day"))
        .when((pl.col("date").dt.weekday() == 5) & (gap == 3)).then(pl.lit("weekend"))
        .otherwise(pl.lit("holiday")).alias("kind"),
    )


def simulate(d: pl.DataFrame, exit_same_day) -> pl.DataFrame:
    side = np.where(d["mu"].abs() * d["p_win"] >= 190, np.sign(d["mu"]), 0).astype(int)
    b, a, cb, ca, p1b, p1a = (d[c].to_numpy() for c in ("b10", "a10", "cb", "ca", "p1_cb", "p1_ca"))
    kind = d["kind"].to_list()
    rows, busy = [], -1
    for i in range(d.height):
        s = side[i]
        if i <= busy or s == 0:
            continue
        same = exit_same_day(kind[i])
        xb, xa = (cb[i], ca[i]) if same else (p1b[i], p1a[i])
        ent, ex = (a[i], xb) if s > 0 else (b[i], xa)
        if not np.isfinite(ex):
            continue
        rows.append((d["date"][i], kind[i], int(s), same, s * (ex - ent) * 50 - exact_rt_fee_rs(min(ent, ex), max(ent, ex))))
        busy = i if same else i + 1
    return pl.DataFrame(rows, schema=["date", "kind", "side", "same_day", "pnl"], orient="row")


def report(name: str, T: pl.DataFrame) -> None:
    eq = T["pnl"].cum_sum()
    dd = float((eq - eq.cum_max()).min())
    mo = T.group_by(pl.col("date").dt.strftime("%Y-%m")).agg(pl.col("pnl").sum())["pnl"].to_numpy()
    t = mo.mean() / (mo.std(ddof=1) / np.sqrt(len(mo)))
    by = "  ".join(f"{k}: {n} tr ₹{v / 1000:+.1f}k" for k, n, v in
                   T.group_by("kind").agg(pl.len(), pl.col("pnl").sum()).sort("kind").iter_rows())
    print(f"  {name:<36} trades {T.height:>3}  net ₹{T['pnl'].sum():>9,.0f}  win {100 * (T['pnl'] > 0).mean():>3.0f}%  "
          f"maxDD ₹{dd:>8,.0f}  bad mo {int((mo < 0).sum())}/{len(mo)}  t {t:.2f}\n        {by}")


def main() -> None:
    d = load()
    print(f"{d.height} delivery-month days {d['date'].min()} → {d['date'].max()}; next-day kinds:",
          dict(d.group_by("kind").len().iter_rows()))
    hol = d.filter(pl.col("kind") == "holiday").select("date", "d_p1", "gap")
    print("holiday gaps:", ", ".join(f"{a}→{b}" for a, b, _ in hol.iter_rows()))
    base = simulate(d, lambda k: False)
    print("\nPer-trade view under the current rule (hold to next trading day):")
    for k in ("next day", "weekend", "holiday"):
        z = base.filter(pl.col("kind") == k)
        if z.height:
            print(f"  {k:<9} {z.height:>3} trades  net ₹{z['pnl'].sum():>9,.0f}  avg ₹{z['pnl'].mean():>7,.0f}  win {100 * (z['pnl'] > 0).mean():.0f}%")
    # same trades, exit at close t instead
    same = simulate(d, lambda k: True)
    print("\nIf every trade exited at close t instead:")
    for k in ("next day", "weekend", "holiday"):
        z = same.filter(pl.col("kind") == k)
        if z.height:
            print(f"  {k:<9} {z.height:>3} trades  net ₹{z['pnl'].sum():>9,.0f}  avg ₹{z['pnl'].mean():>7,.0f}  win {100 * (z['pnl'] > 0).mean():.0f}%")
    print("\nExit rules (full sequence, one position at a time):")
    report("Hold to next trading day (current)", base)
    report("Exit close t if holiday", simulate(d, lambda k: k == "holiday"))
    report("Exit close t if weekend or holiday", simulate(d, lambda k: k != "next day"))
    report("Always exit close t", same)
    print("\nHoliday trades, current rule vs exit close t:")
    h1 = base.filter(pl.col("kind") == "holiday").select("date", "side", pl.col("pnl").round(0).alias("hold"))
    h2 = same.filter(pl.col("kind") == "holiday").select("date", pl.col("pnl").round(0).alias("close_t"))
    print(h1.join(h2, on="date", how="full", coalesce=True).sort("date"))


if __name__ == "__main__":
    main()
