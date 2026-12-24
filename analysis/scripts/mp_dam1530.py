"""Add the DAM trade ("DAM15": |dDAM| >= 500, enter 16:00, exit next trading day 15:30) to MorningPulse (and OJ).

Single lot, MP first (as in the live auto-trader):
  - DAM15 enters at 16:00 only if MP and DAM15 are both flat then (MP holds through 16:00 of its exit day);
  - if MP enters at 09:30 on the DAM15 exit day, DAM15 exits at 09:30 instead (the lot is freed for MP);
  - OJ (23:20) enters only if MP and DAM15 are both flat that night.
Overlapping lots: every strategy trades its own lot.

  uv run python -m analysis.scripts.mp_dam1530
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl

from analysis.scripts.dam_1530_hold import quotes
from prod.quant.backtest import run_backtest
from prod.quant.execution_strategy import MorningPulseConfig, MorningPulseStrategy
from prod.quant.models.overnight_jump import backtest_month_models, build_oj_training_panel
from prod.tech.config import IEX_DIR, MCX_CACHE_DIR, TICK_DIR
from prod.tech.costs import exact_rt_fee_rs
from prod.tech.data_feeds import compute_monthly_ddr_map, load_iex_bundle, load_mcx_rank1_panel

THR = 500
ENTRY = "1600"   # enter 16:00, exit next trading day 15:30


def dam15_trades(mp_enter_days: set, mp_busy, single: bool) -> pl.DataFrame:
    Q = quotes()
    dam = load_iex_bundle(IEX_DIR)["dam_daily"].sort("date").select(pl.col("date").alias("day"),
          (pl.col("mcp_rs_mwh").shift(-1) - pl.col("mcp_rs_mwh")).alias("ddam"))
    Q = Q.join(dam, on="day", how="left")
    day, tk, dd = Q["day"].to_list(), Q["Ticker"].to_list(), Q["ddam"].to_numpy()
    c = {k: Q[k].to_numpy() for k in ("b0930", "a0930", "b1530", "a1530", "b1600", "a1600", "t1600", "bcl", "acl")}
    res, busy = [], -1
    for i in range(len(day)):
        if i <= busy or not np.isfinite(dd[i]) or abs(dd[i]) < THR or not np.isfinite(c[f"b{ENTRY}"][i]) or c[f"t{ENTRY}"][i] < 15 * 3600 + 30 * 60:
            continue
        if single and mp_busy(day[i]):
            continue
        s, j = int(np.sign(dd[i])), i + 1
        if j >= len(day) or tk[j] != tk[i]:                    # contract ends: exit at today's close
            j, at = i, "cl"
        elif single and day[j] in mp_enter_days:               # MP needs the lot at 09:30
            at = "0930"
        else:
            at = "1530" if np.isfinite(c["b1530"][j]) else "cl"
        xb, xa = c[f"b{at}"][j], c[f"a{at}"][j]
        ent, ex = (c[f"a{ENTRY}"][i], xb) if s > 0 else (c[f"b{ENTRY}"][i], xa)
        res.append((day[i], day[j], at, s * (ex - ent) * 50 - exact_rt_fee_rs(min(ent, ex), max(ent, ex)), abs(float(dd[i]))))
        busy = j - 1 if at == "1530" or at == "0930" else j     # can re-enter at 15:30 on its exit day
    return pl.DataFrame(res, schema=["entry", "d", "exit_at", "pnl", "score"], orient="row")


def stats(name: str, T: pl.DataFrame, start: dt.date) -> None:
    T = T.filter(pl.col("d") >= start).sort("d")
    daily = T.group_by("d").agg(pl.col("pnl").sum()).sort("d")
    eq = daily["pnl"].cum_sum()
    mo = T.group_by(pl.col("d").dt.strftime("%Y-%m")).agg(pl.col("pnl").sum())["pnl"].to_numpy()
    print(f"  {name:44s} trades {T.height:3d}  net ₹{T['pnl'].sum():>9,.0f}  maxDD ₹{float((eq - eq.cum_max()).min()):>8,.0f}  "
          f"+months {np.sum(mo > 0)}/{len(mo)}")


def main() -> None:
    iex = load_iex_bundle(IEX_DIR)
    oof = pl.read_parquet(MCX_CACHE_DIR / "oof_predictions_monthly.parquet").select("date", "mu", "sd", "p_win")
    r = run_backtest(load_mcx_rank1_panel(TICK_DIR, entry_window=(540, 570)), oof, MorningPulseStrategy(MorningPulseConfig()),
                     ddr_map=compute_monthly_ddr_map(iex["dam_daily"]))
    mp = pl.DataFrame(r["trades"]).select(pl.col("entry_date").cast(pl.Date).alias("entry"), pl.col("exit_date").cast(pl.Date).alias("d"),
                                          pl.col("pnl_rs").alias("pnl"))
    spans = list(zip(mp["entry"].to_list(), mp["d"].to_list()))
    mp_busy = lambda d: any(e <= d <= x for e, x in spans)            # holding at 15:30
    mp_enter = set(mp["entry"].to_list())

    d_over = dam15_trades(mp_enter, mp_busy, single=False)
    d_single = dam15_trades(mp_enter, mp_busy, single=True)

    months = [dt.date(2025, 11, 1), dt.date(2025, 12, 1)] + [dt.date(2026, k, 1) for k in range(1, 13)]
    T = backtest_month_models(build_oj_training_panel()[0], months)
    oj = T.filter(pl.col("side") != 0).select(pl.col("p").alias("entry"), pl.col("date").alias("d"), "pnl")
    nights_mp = {e + dt.timedelta(days=k) for e, x in spans for k in range((x - e).days)}
    d15_nights = {e for e in d_single["entry"].to_list()}             # DAM15 holds the night of its entry day
    oj_single = oj.filter(~pl.col("entry").is_in(list(nights_mp | d15_nights)))

    for start in (dt.date(2025, 7, 1), dt.date(2025, 11, 1)):
        print(f"\n=== from {start} (1 lot each, after fees) ===")
        stats("MorningPulse alone", mp, start)
        stats("DAM15 alone", d_over, start)
        stats("MP + DAM15, single lot", pl.concat([mp, d_single.select(mp.columns)]), start)
        stats("MP + DAM15, overlapping lots", pl.concat([mp, d_over.select(mp.columns)]), start)
        if start >= dt.date(2025, 11, 1):
            stats("OJ alone", oj, start)
            stats("MP + OJ, single lot (live today)", pl.concat([mp, oj.filter(~pl.col("entry").is_in(list(nights_mp)))]), start)
            stats("MP + DAM15 + OJ, single lot", pl.concat([mp, d_single.select(mp.columns), oj_single]), start)
            stats("MP + DAM15 + OJ, overlapping lots", pl.concat([mp, d_over.select(mp.columns), oj]), start)
    ds = d_single.filter(pl.col("d") >= dt.date(2025, 7, 1))
    print(f"\nDAM15 in single-lot mode: {ds.height} trades; exits at 09:30 for MP: {(ds['exit_at'] == '0930').sum()}; "
          f"signals skipped because MP held: {d_over.height - ds.height}")


if __name__ == "__main__":
    main()
