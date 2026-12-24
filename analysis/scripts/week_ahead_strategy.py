"""Week-ahead strategy (pre-specified): trade the gap between our 7-day DAM forecast and the futures' implied price.

  S = (DAM_t + yhat_7) - implied_vwap_r       yhat_7 = MorningPulse-anchored 7-day cumulative forecast (OOF)
  implied_vwap_r = remaining-days price implied by the delivery-month futures mid at 10:00

Rule: at 10:00 if flat and |S| >= threshold -> 1 lot in sign(S) at bid/ask; exit at close t+2 (same contract) at bid/ask;
₹90 fees. One position at a time. Thresholds: 0, expanding median of past |S| ("top half"), fixed ₹300.
Compared with MorningPulse (|mu|*p_win >= 190, 10:00 -> close t+1, one position at a time) on the same days, and a
combined book (both, 1 lot each). Month-clustered t-stats.

  uv run python -m analysis.scripts.week_ahead_strategy
"""

from __future__ import annotations

import numpy as np
import polars as pl

from analysis.scripts.fair_value_snapshots import cluster_t
from prod.tech.config import DATA_DIR, IEX_DIR, MCX_CACHE_DIR

LOT, FEE = 50.0, 90.0


def build() -> pl.DataFrame:
    w = pl.read_parquet(DATA_DIR / "datasets" / "intraday_windows.parquet").sort("ticker", "date").with_columns(
        *[pl.col(f"s23_{c}").shift(-n).over("ticker").alias(f"c{n}_{c}") for n in (1, 2) for c in ("bid", "ask")])
    fv = pl.read_parquet(DATA_DIR / "datasets" / "fair_value_snapshots.parquet").filter(pl.col("snap_min") == 600).select("date", "ticker", "implied_vwap_r")
    a = pl.read_parquet(DATA_DIR / "datasets" / "week_ahead_mp_anchored_oof.parquet").filter(pl.col("k") == 7).select("date", pl.col("pred").alias("y7"))
    dam = pl.read_parquet(IEX_DIR / "dam_daily.parquet").select("date", pl.col("mcp_rs_mwh").alias("dam_t"))
    mp = pl.read_parquet(MCX_CACHE_DIR / "oof_predictions_monthly.parquet").select("date", "mu", "p_win")
    return (w.select("date", "ticker", "m", "s10_bid", "s10_ask", "c1_bid", "c1_ask", "c2_bid", "c2_ask")
            .join(fv, on=["date", "ticker"], how="inner").join(a, on="date", how="inner").join(dam, on="date").join(mp, on="date", how="left")
            .with_columns((pl.col("dam_t") + pl.col("y7") - pl.col("implied_vwap_r")).alias("S"), pl.col("m").str.slice(0, 7))
            .filter(pl.col("s10_bid").is_not_null()).sort("date"))


def simulate(d: pl.DataFrame, side: np.ndarray, hold: int) -> np.ndarray:
    """One position at a time; returns per-row PnL (0 where no trade). hold = closes after entry day (1 or 2)."""
    pnl = np.zeros(d.height)
    eb, ea = d["s10_bid"].to_numpy(), d["s10_ask"].to_numpy()
    xb, xa = d[f"c{hold}_bid"].to_numpy(), d[f"c{hold}_ask"].to_numpy()
    i = 0
    while i < d.height:
        if side[i] != 0 and np.isfinite(xb[i]) and np.isfinite(xa[i]):
            pnl[i] = (xb[i] - ea[i] if side[i] > 0 else eb[i] - xa[i]) * LOT - FEE
            i += hold + 1  # flat again on the day after the exit close
        else:
            i += 1
    return pnl


def report(name: str, pnl: np.ndarray, months: np.ndarray) -> dict:
    tr = pnl != 0
    t, p, _ = cluster_t(pnl[tr], months[tr]) if tr.sum() > 5 else (np.nan, np.nan, 0)
    pm = pl.DataFrame({"m": months, "p": pnl}).group_by("m").agg(pl.col("p").sum())
    cum = np.cumsum(pnl)
    return {"strategy": name, "trades": int(tr.sum()), "hit": round(float(np.mean(pnl[tr] > 0)), 3) if tr.any() else None,
            "total_rs": round(float(pnl.sum())), "avg_rs": round(float(pnl[tr].mean())) if tr.any() else 0,
            "max_dd_rs": round(float((cum - np.maximum.accumulate(cum)).min())), "t": round(t, 2), "p": round(p, 3),
            "pos_months": f"{int((pm['p'] > 0).sum())}/{pm.height}"}


def main() -> int:
    d = build()
    mo = d["m"].to_numpy()
    S = d["S"].to_numpy()
    med = np.array([np.median(np.abs(S[:i])) if i >= 40 else 0.0 for i in range(len(S))])
    rows, curves = [], {}
    for name, keep in (("week S, all days", np.ones(len(S), bool)), ("week S, top half (expanding median)", np.abs(S) > med),
                       ("week S, |S| >= ₹300", np.abs(S) >= 300)):
        for hold in (2, 1):
            pnl = simulate(d, np.sign(S) * keep, hold)
            rows.append(report(f"{name}, exit close t+{hold}", pnl, mo))
            curves[(name, hold)] = pnl
    mu, pw = d["mu"].to_numpy(), d["p_win"].to_numpy()
    mp_side = np.where(np.abs(mu) * pw >= 190, np.sign(mu), 0.0)
    mp_pnl = simulate(d, mp_side, 1)
    rows.append(report("MorningPulse rule, exit close t+1", mp_pnl, mo))
    wk = curves[("week S, top half (expanding median)", 2)]
    rows.append(report("COMBINED: MorningPulse + week top-half t+2 (1 lot each)", mp_pnl + wk, mo))
    agree = np.where((mp_side != 0) & (np.sign(S) == mp_side), mp_side, 0.0)
    rows.append(report("MorningPulse only when week S agrees", simulate(d, agree, 1), mo))
    print(f"days {d.height} ({d['date'].min()} -> {d['date'].max()}), months {len(set(mo))}")
    with pl.Config(tbl_rows=20, tbl_width_chars=220, fmt_str_lengths=60, tbl_cols=12):
        print(pl.DataFrame(rows))
    a, b = mp_pnl, wk
    both = (a != 0) | (b != 0)
    print(f"\ncorrelation of entry-day PnL (MorningPulse vs week top-half), days either trades: {np.corrcoef(a[both], b[both])[0, 1]:.2f}")
    print(f"direction agreement on days both signal: {np.mean(np.sign(S[mp_side != 0]) == mp_side[mp_side != 0]):.0%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
