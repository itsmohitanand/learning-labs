"""Upper bound: each strategy trades its own book (overlap allowed), 1-3 lots scaled by signal strength.

Tiers are fixed up front (not tuned):
  MorningPulse |mu|*P : >=190 -> 1, >=300 -> 2, >=450 -> 3
  DAM15 |dDAM|         : >=500 -> 1, >=750 -> 2, >=1000 -> 3   (enter 16:00, exit next trading day 15:30)
  OJ |forecast|        : >=15  -> 1, >=25  -> 2, >=35   -> 3
P&L per lot x lots (fees per lot, so slightly conservative on brokerage; no extra slippage for size).

  uv run python -m analysis.scripts.scaled_lots
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl

from analysis.scripts.mp_dam1530 import dam15_trades
from prod.quant.backtest import run_backtest
from prod.quant.execution_strategy import MorningPulseConfig, MorningPulseStrategy
from prod.quant.models.overnight_jump import backtest_month_models, build_oj_training_panel
from prod.tech.config import IEX_DIR, MCX_CACHE_DIR, TICK_DIR
from prod.tech.data_feeds import compute_monthly_ddr_map, load_iex_bundle, load_mcx_rank1_panel

START = dt.date(2025, 11, 1)
TIERS = {"MP": (190, 300, 450), "DAM15": (500, 750, 1000), "OJ": (15, 25, 35)}


def tier(score: pl.Expr, t: tuple) -> pl.Expr:
    return pl.when(score >= t[2]).then(3).when(score >= t[1]).then(2).otherwise(1)


def summary(name: str, T: pl.DataFrame) -> None:
    daily = T.group_by("d").agg(pl.col("pnl").sum()).sort("d")
    eq = daily["pnl"].cum_sum()
    mo = T.group_by(pl.col("d").dt.strftime("%Y-%m")).agg(pl.col("pnl").sum())["pnl"].to_numpy()
    print(f"  {name:38s} lot-trades {int(T['lots'].sum()):4d}  net ₹{T['pnl'].sum():>10,.0f}  maxDD ₹{float((eq - eq.cum_max()).min()):>9,.0f}  "
          f"worst month ₹{mo.min():>9,.0f}  +months {np.sum(mo > 0)}/{len(mo)}")


def main() -> None:
    iex = load_iex_bundle(IEX_DIR)
    oof = pl.read_parquet(MCX_CACHE_DIR / "oof_predictions_monthly.parquet").select("date", "mu", "sd", "p_win")
    r = run_backtest(load_mcx_rank1_panel(TICK_DIR, entry_window=(540, 570)), oof, MorningPulseStrategy(MorningPulseConfig()),
                     ddr_map=compute_monthly_ddr_map(iex["dam_daily"]))
    mp = pl.DataFrame(r["trades"]).select(pl.col("entry_date").cast(pl.Date).alias("entry"), pl.col("exit_date").cast(pl.Date).alias("d"),
                                          pl.col("pnl_rs").alias("pnl1"), (pl.col("mu").abs() * pl.col("p_win")).alias("score"))
    d15 = dam15_trades(set(), lambda d: False, single=False).select("entry", "d", pl.col("pnl").alias("pnl1"), "score")
    months = [dt.date(2025, 11, 1), dt.date(2025, 12, 1)] + [dt.date(2026, k, 1) for k in range(1, 13)]
    oj = (backtest_month_models(build_oj_training_panel()[0], months).filter(pl.col("side") != 0)
          .select(pl.col("p").alias("entry"), pl.col("date").alias("d"), pl.col("pnl").alias("pnl1"), pl.col("pred").abs().alias("score")))
    books = {"MP": mp, "DAM15": d15, "OJ": oj}
    books = {k: v.filter(pl.col("entry") >= START) for k, v in books.items()}

    def sized(mode: str) -> dict[str, pl.DataFrame]:
        out = {}
        for k, v in books.items():
            lots = pl.lit(1) if mode == "1" else pl.lit(3) if mode == "3" else tier(pl.col("score"), TIERS[k])
            out[k] = v.with_columns(lots.alias("lots")).with_columns((pl.col("pnl1") * pl.col("lots")).alias("pnl"))
        return out

    print(f"From {START}, each strategy its own book (overlap allowed), after fees\n")
    for mode, label in (("1", "flat 1 lot"), ("scaled", "scaled 1-3 lots"), ("3", "flat 3 lots")):
        S = sized(mode)
        print(f"--- {label} ---")
        for k, v in S.items():
            summary(k, v)
        summary("ALL THREE (overlapping)", pl.concat([v.select("entry", "d", "pnl", "lots") for v in S.values()]))
        if mode == "scaled":
            for k, v in S.items():
                print(f"     {k}: lots used " + ", ".join(f"{n}×{c}" for n, c in v.group_by("lots").len().sort("lots").iter_rows()))
            # peak lots held at once (calendar days between entry and exit, inclusive)
            held: dict[dt.date, int] = {}
            for v in S.values():
                for e, x, l in v.select("entry", "d", "lots").iter_rows():
                    for i in range((x - e).days + 1):
                        held[e + dt.timedelta(days=i)] = held.get(e + dt.timedelta(days=i), 0) + l
            vals = np.array(list(held.values()))
            print(f"     lots held at once: max {vals.max()}, days with >=6 lots: {(vals >= 6).sum()}")
        print()
    # per-lot quality by tier (does a stronger signal earn more per lot?)
    print("Per-lot P&L by tier (is the stronger signal worth more lots?)")
    for k, v in sized("scaled").items():
        print("  " + k + ": " + "  ".join(f"{n} lot tier: {c} trades, ₹{m:,.0f}/lot" for n, c, m in
              v.group_by("lots").agg(pl.len(), pl.col("pnl1").mean()).sort("lots").iter_rows()))


if __name__ == "__main__":
    main()
