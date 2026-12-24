"""Overlay MorningPulse and WeekGap backtests: monthly PnL, bad months, drawdown, overlap.

MorningPulse: |mu|*P(win) >= 190 on the monthly OOF, 10:00 entry, exit close t+1, 1 lot, one position at a time.
WeekGap:      S = DAM_t + mu_week - implied rest-of-month VWAP (10:00), |S| > expanding median (>= 40 days history),
              exit close t+2, 1 lot, one position at a time.
Both at real bid/ask + exact fees; each strategy runs its own position (up to 2 lots together).
PnL is booked on the exit day so monthly numbers are realised PnL.

  uv run python -m analysis.scripts.mp_weekgap_overlay [--wg-oof data/mcx/week_pulse_oof_monthly.parquet]
"""

from __future__ import annotations

import argparse

import numpy as np
import polars as pl

from analysis.scripts.fair_value_snapshots import cluster_t
from prod.tech.config import DATA_DIR, MCX_CACHE_DIR

LOT, FEE = 50.0, 90.0


def sim(d: pl.DataFrame, side: np.ndarray, hold: int) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, int]]]:
    """Returns pnl booked on exit row, per-row open lots, and (entry_row, exit_row, side) trades."""
    n = d.height
    pnl, open_lots = np.zeros(n), np.zeros(n)
    eb, ea = d["s10_bid"].to_numpy(), d["s10_ask"].to_numpy()
    xb, xa = d[f"c{hold}_bid"].to_numpy(), d[f"c{hold}_ask"].to_numpy()
    xrow = d[f"x{hold}_row"].to_numpy()
    trades, i = [], 0
    while i < n:
        if side[i] != 0 and np.isfinite(xb[i]) and np.isfinite(xa[i]) and xrow[i] >= 0:
            j = int(xrow[i])
            pnl[j] += (xb[i] - ea[i] if side[i] > 0 else eb[i] - xa[i]) * LOT - FEE
            open_lots[i:j + 1] += side[i]
            trades.append((i, j, int(side[i])))
            i = j + 1
        else:
            i += 1
    return pnl, open_lots, trades


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wg-oof", default=str(DATA_DIR / "datasets" / "week_ahead_cfm_monthly_k7_oof.parquet"))
    args = ap.parse_args()

    w = pl.read_parquet(DATA_DIR / "datasets" / "intraday_windows.parquet").sort("ticker", "date")
    w = w.with_columns(*[pl.col(f"s23_{c}").shift(-n).over("ticker").alias(f"c{n}_{c}") for n in (1, 2) for c in ("bid", "ask")],
                       *[pl.col("date").shift(-n).over("ticker").alias(f"x{n}_date") for n in (1, 2)])
    fv = pl.read_parquet(DATA_DIR / "datasets" / "fair_value_snapshots.parquet").filter(pl.col("snap_min") == 600).select("date", "ticker", "implied_vwap_r")
    dam = pl.read_parquet(DATA_DIR / "iex" / "dam_daily.parquet").select("date", pl.col("mcp_rs_mwh").alias("dam_t"))
    wo = pl.read_parquet(args.wg_oof)
    wo = (wo.filter(pl.col("k") == 7) if "k" in wo.columns else wo).select("date", pl.col("mu").alias("mu_week"))
    mp = pl.read_parquet(MCX_CACHE_DIR / "oof_predictions_monthly.parquet").select("date", "mu", "p_win")
    d = (w.join(fv, on=["date", "ticker"]).join(dam, on="date").join(wo, on="date").join(mp, on="date", how="left")
         .filter(pl.col("s10_bid").is_not_null()).sort("date").with_row_index("row"))
    idx = {x: i for i, x in enumerate(d["date"].to_list())}
    d = d.with_columns(*[pl.col(f"x{n}_date").map_elements(lambda x: idx.get(x, -1), return_dtype=pl.Int64).alias(f"x{n}_row") for n in (1, 2)])
    months = d["date"].dt.strftime("%Y-%m").to_numpy()

    S = (d["dam_t"] + d["mu_week"] - d["implied_vwap_r"]).to_numpy()
    a = np.abs(S)
    thr = np.array([np.median(a[:i]) if i >= 40 else np.inf for i in range(len(S))])
    wg_side = np.sign(S) * (a > thr)
    score = (d["mu"].abs() * d["p_win"]).fill_null(0).to_numpy()
    mp_side = np.where(score >= 190, np.sign(d["mu"].fill_null(0).to_numpy()), 0.0)

    p_mp, l_mp, t_mp = sim(d, mp_side, 1)
    p_wg, l_wg, t_wg = sim(d, wg_side, 2)
    p_all = p_mp + p_wg

    print(f"days {d.height} ({d['date'].min()} -> {d['date'].max()}), WeekGap OOF: {args.wg_oof.split('/')[-1]}")
    print(f"trades: MorningPulse {len(t_mp)}, WeekGap {len(t_wg)}")
    both = (l_mp != 0) & (l_wg != 0)
    same = both & (np.sign(l_mp) == np.sign(l_wg))
    print(f"days with both positions open: {int(both.sum())} (same direction {int(same.sum())}, opposite {int((both & ~same).sum())}) "
          f"| max lots at once {int(np.max(np.abs(l_mp) + np.abs(l_wg)))}")

    m = pl.DataFrame({"month": months, "MorningPulse": p_mp, "WeekGap": p_wg, "Both": p_all}).group_by("month").agg(
        pl.col("MorningPulse", "WeekGap", "Both").sum().round(0)).sort("month")
    with pl.Config(tbl_rows=30, tbl_width_chars=160):
        print(m)

    print("\n                 total      bad months   worst month   max drawdown   t (month-clustered)   positive rolling-3m")
    for name, p in (("MorningPulse", p_mp), ("WeekGap", p_wg), ("Both", p_all)):
        mm = m[name].to_numpy()
        cum = np.cumsum(p)
        dd = float((cum - np.maximum.accumulate(cum)).min())
        nz = p != 0
        t, _, _ = cluster_t(p[nz], months[nz])
        r3 = np.convolve(mm, np.ones(3), "valid")
        print(f"  {name:<14} ₹{p.sum():>9,.0f}   {int((mm < 0).sum()):>2} of {len(mm):<2}     ₹{mm.min():>9,.0f}   ₹{dd:>10,.0f}"
              f"   {t:>6.2f}               {int((r3 > 0).sum())}/{len(r3)}")
    print("months where both lost:", m.filter((pl.col("MorningPulse") < 0) & (pl.col("WeekGap") < 0))["month"].to_list())
    print("monthly PnL correlation MP vs WG:", round(float(np.corrcoef(m["MorningPulse"], m["WeekGap"])[0, 1]), 3))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
