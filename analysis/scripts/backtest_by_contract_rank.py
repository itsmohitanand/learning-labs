#!/usr/bin/env python3
"""Backtest D-1 DAM post-announcement drift & spread/friction by contract rank (M, M+1, M+2).

Strictly uses Polars + NumPy (no pandas) and real bid/ask fills from TickData/.
Also computes exact DTE (days to expiry) spread & move curves for Rank 1 (current month).
"""

from __future__ import annotations

import datetime as dt
import io
import zipfile
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
TICK_DIR = ROOT / "TickData"
IEX_DAILY = ROOT / "data" / "iex" / "dam_daily.parquet"
MCX_DAILY = ROOT / "data" / "mcx" / "daily_summary.parquet"
FEE_RT = 1.804  # Rs/MWh round-trip explicit fee (1 lot retail @ ~₹5,000/MWh)

MONTH_MAP = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}


def parse_expiry(tkr: str) -> dt.date:
    s = tkr.replace("ELECDMBL", "").split("FUT")[0]
    return dt.date(2000 + int(s[5:7]), MONTH_MAP[s[2:5].upper()], int(s[:2]))


def main() -> int:
    dam = (
        pl.read_parquet(IEX_DAILY)
        .sort("date")
        .with_columns(
            (pl.col("mcp_rs_mwh") - pl.col("mcp_rs_mwh").shift(1)).alias("dam_chg_1d"),
            (pl.col("mcp_rs_mwh") - pl.col("mcp_rs_mwh").shift(7)).alias("dam_chg_7d"),
            pl.col("date").dt.strftime("%Y-%m").alias("deliv_ym"),
        )
        .select(
            (pl.col("date") - pl.duration(days=1)).alias("trade_date"),
            "deliv_ym",
            "dam_chg_1d",
            "dam_chg_7d",
            pl.col("mcp_rs_mwh").alias("next_mcp"),
        )
    )

    rows: list[dict] = []
    for zp in sorted(TICK_DIR.rglob("*.zip")):
        with zipfile.ZipFile(zp) as zf:
            names = [n for n in zf.namelist() if n.endswith(".csv")]
            dated = []
            for n in names:
                tkr = Path(n).name.replace(".csv", "")
                dated.append((parse_expiry(tkr), n, tkr))
            dated.sort()
            for rank, (exp, fn, tkr) in enumerate(dated[:3], start=1):
                raw = zf.read(fn)
                if not raw:
                    continue
                df = (
                    pl.read_csv(
                        io.BytesIO(raw),
                        schema_overrides={
                            "Date": pl.String, "Time": pl.String,
                            "BuyPrice": pl.Float64, "SellPrice": pl.Float64,
                            "LTQ": pl.Float64,
                        },
                    )
                    .filter(
                        (pl.col("BuyPrice") > 0)
                        & (pl.col("SellPrice") > 0)
                        & (pl.col("SellPrice") >= pl.col("BuyPrice"))
                    )
                    .with_columns(
                        (
                            pl.col("Time").str.slice(0, 2).cast(pl.Int64) * 3600
                            + pl.col("Time").str.slice(3, 2).cast(pl.Int64) * 60
                        ).alias("sec"),
                        (pl.col("SellPrice") - pl.col("BuyPrice")).alias("spread"),
                        (0.5 * (pl.col("BuyPrice") + pl.col("SellPrice"))).alias("mid"),
                    )
                )
                if df.height < 10:
                    continue
                dd, mm, yyyy = df["Date"][0].split("/")
                tdate = dt.date(int(yyyy), int(mm), int(dd))
                e_sub = df.filter((pl.col("sec") >= 14 * 3600) & (pl.col("sec") <= 15 * 3600))
                x_sub = df.filter((pl.col("sec") >= 21 * 3600) & (pl.col("sec") <= 23 * 3600 + 3600))
                if e_sub.is_empty() or x_sub.is_empty():
                    continue
                rows.append(
                    {
                        "trade_date": tdate,
                        "yr": tdate.year,
                        "rank": rank,
                        "ticker": tkr,
                        "expiry": exp,
                        "dte": (exp - tdate).days,
                        "in_deliv_month": (tdate.year, tdate.month) == (exp.year, exp.month),
                        "med_spread": float(df["spread"].median()),
                        "entry_bid": float(e_sub["BuyPrice"][0]),
                        "entry_ask": float(e_sub["SellPrice"][0]),
                        "entry_sprd": float(e_sub["SellPrice"][0] - e_sub["BuyPrice"][0]),
                        "exit_bid": float(x_sub["BuyPrice"][-1]),
                        "exit_ask": float(x_sub["SellPrice"][-1]),
                        "exit_sprd": float(x_sub["SellPrice"][-1] - x_sub["BuyPrice"][-1]),
                        "vol_lots": float(df["LTQ"].sum()),
                    }
                )

    ev = pl.DataFrame(rows).join(dam, on="trade_date", how="inner")

    pl.Config.set_tbl_cols(20)
    pl.Config.set_tbl_width_chars(220)

    print("=== 1. BACKTEST: D-1 IEX DAM DRIFT (14:00 -> CLOSE) BY CONTRACT RANK ===")
    for thr in [300, 500]:
        print(f"\n--- Signal: |dam_chg_1d| >= Rs {thr}/MWh (Real Bid/Ask Fills, RT fee=Rs {FEE_RT:.2f}/MWh) ---")
        for rk, lbl in [
            (1, "Rank 1 (Current/Front)"),
            (2, "Rank 2 (Next Month)   "),
            (3, "Rank 3 (M+2 Month)    "),
        ]:
            s = ev.filter((pl.col("rank") == rk) & (pl.col("dam_chg_1d").abs() >= thr))
            if s.height < 5:
                print(f"  {lbl}: n={s.height} (too few)")
                continue
            sgn = np.sign(s["dam_chg_1d"].to_numpy())
            eb, ea = s["entry_bid"].to_numpy(), s["entry_ask"].to_numpy()
            xb, xa = s["exit_bid"].to_numpy(), s["exit_ask"].to_numpy()
            mid_g = sgn * (0.5 * (xb + xa) - 0.5 * (eb + ea))
            taker_net = np.where(sgn > 0, xb - ea, eb - xa) - FEE_RT
            maker_net = mid_g - FEE_RT
            rt_sprd = 0.5 * (s["entry_sprd"].to_numpy() + s["exit_sprd"].to_numpy()) * 2.0  # full RT crossing cost approx
            # exact spread paid = mid_g - taker_gross
            exact_sprd_paid = mid_g - (taker_net + FEE_RT)
            t_tk = taker_net.mean() / (taker_net.std() / np.sqrt(len(taker_net)) + 1e-9)
            t_mk = maker_net.mean() / (maker_net.std() / np.sqrt(len(maker_net)) + 1e-9)
            # Annualized Sharpe (assuming ~50-90 trades/yr at this signal)
            sh_tk = (taker_net.mean() / (taker_net.std() + 1e-9)) * np.sqrt(len(taker_net) / 1.44)
            sh_mk = (maker_net.mean() / (maker_net.std() + 1e-9)) * np.sqrt(len(maker_net) / 1.44)
            print(
                f"  {lbl} | n={s.height:3d} | med_sprd={np.median(s['med_spread'].to_numpy()):4.1f} | "
                f"sprd_paid={exact_sprd_paid.mean():5.1f} | mid={mid_g.mean():+6.2f} (hit {np.mean(mid_g>0)*100:4.1f}%) | "
                f"taker_net={taker_net.mean():+6.2f} (t={t_tk:+4.2f}, Sh={sh_tk:+4.2f}) | "
                f"maker_net={maker_net.mean():+6.2f} (t={t_mk:+4.2f}, Sh={sh_mk:+4.2f})"
            )

    print("\n=== 2. RANK 1 CURRENT-MONTH SUB-CHECK: IN DELIVERY MONTH vs PRE-DELIVERY ===")
    for thr in [300, 500]:
        for in_dm, lbl in [(True, "In delivery month"), (False, "Before 1st (roll)")]:
            s = ev.filter((pl.col("rank") == 1) & (pl.col("in_deliv_month") == in_dm) & (pl.col("dam_chg_1d").abs() >= thr))
            if s.height < 5:
                print(f"  |Δ1d|>={thr} {lbl}: n={s.height}")
                continue
            sgn = np.sign(s["dam_chg_1d"].to_numpy())
            eb, ea = s["entry_bid"].to_numpy(), s["entry_ask"].to_numpy()
            xb, xa = s["exit_bid"].to_numpy(), s["exit_ask"].to_numpy()
            mid_g = sgn * (0.5 * (xb + xa) - 0.5 * (eb + ea))
            taker_net = np.where(sgn > 0, xb - ea, eb - xa) - FEE_RT
            maker_net = mid_g - FEE_RT
            print(
                f"  |Δ1d|>={thr} {lbl:18s}: n={s.height:3d} | med_sprd={np.median(s['med_spread'].to_numpy()):4.1f} | "
                f"mid={mid_g.mean():+6.2f} | taker_net={taker_net.mean():+6.2f} | maker_net={maker_net.mean():+6.2f}"
            )

    print("\n=== 3. DAILY SPREAD-TO-MOVE RATIO BY CONTRACT RANK (Full 373-day Summary) ===")
    mcx = pl.read_parquet(MCX_DAILY).with_columns(
        (pl.col("high") - pl.col("low")).alias("hl"),
        ((pl.col("spread_rs_med") + FEE_RT)).alias("rt_cost"),
    )
    print(
        mcx.filter(pl.col("contract_rank") <= 3)
        .group_by("contract_rank")
        .agg(
            pl.len().alias("days"),
            pl.col("volume_lots").median().round(0).alias("med_lots"),
            pl.col("spread_rs_med").median().round(1).alias("med_sprd"),
            pl.col("rt_cost").median().round(1).alias("med_rt_cost"),
            pl.col("hl").median().round(1).alias("med_hl"),
            (pl.col("rt_cost") / pl.col("hl") * 100.0).median().round(1).alias("cost_pct_of_hl"),
        )
        .sort("contract_rank")
    )

    print("\n=== 4. RANK 1 (CURRENT MONTH) SPREAD, VOLUME & DRIFT BY DAYS TO EXPIRY (DTE) ===")
    r1 = (
        ev.filter(pl.col("rank") == 1)
        .with_columns(
            pl.when(pl.col("dte") <= 3).then(pl.lit("0-3d"))
            .when(pl.col("dte") <= 7).then(pl.lit("4-7d"))
            .when(pl.col("dte") <= 14).then(pl.lit("8-14d"))
            .when(pl.col("dte") <= 21).then(pl.lit("15-21d"))
            .otherwise(pl.lit("22d+"))
            .alias("dte_bin")
        )
    )
    order = {"0-3d": 1, "4-7d": 2, "8-14d": 3, "15-21d": 4, "22d+": 5}
    print(
        r1.group_by("dte_bin")
        .agg(
            pl.len().alias("days"),
            pl.col("vol_lots").median().round(0).alias("med_lots"),
            pl.col("med_spread").median().round(1).alias("med_sprd"),
            pl.col("entry_sprd").median().round(1).alias("sprd_1400"),
            pl.col("exit_sprd").median().round(1).alias("sprd_close"),
        )
        .with_columns(pl.col("dte_bin").replace_strict(order).alias("o"))
        .sort("o")
        .drop("o")
    )

    # Also test D-1 drift (|Δ1d|>=300) inside each DTE bucket for Rank 1
    print("\n=== 5. RANK 1 D-1 DRIFT (|Δ1d|>=300, 14:00->CLOSE) BY DTE BUCKET ===")
    for b in ["0-3d", "4-7d", "8-14d", "15-21d", "22d+"]:
        s = r1.filter((pl.col("dte_bin") == b) & (pl.col("dam_chg_1d").abs() >= 300))
        if s.height < 5:
            print(f"  DTE {b:6s}: n={s.height}")
            continue
        sgn = np.sign(s["dam_chg_1d"].to_numpy())
        eb, ea = s["entry_bid"].to_numpy(), s["entry_ask"].to_numpy()
        xb, xa = s["exit_bid"].to_numpy(), s["exit_ask"].to_numpy()
        mid_g = sgn * (0.5 * (xb + xa) - 0.5 * (eb + ea))
        taker_net = np.where(sgn > 0, xb - ea, eb - xa) - FEE_RT
        maker_net = mid_g - FEE_RT
        print(
            f"  DTE {b:6s}: n={s.height:2d} | med_sprd={np.median(s['med_spread'].to_numpy()):4.1f} | "
            f"mid={mid_g.mean():+6.2f} (hit {np.mean(mid_g>0)*100:4.1f}%) | "
            f"taker_net={taker_net.mean():+6.2f} | maker_net={maker_net.mean():+6.2f}"
        )

    # Check calendar spread (M+1 close - M close) autocorrelation / spread cost
    print("\n=== 6. SIMPLE 1-DAY MOMENTUM vs REVERSAL BY RANK (Close-to-Close, Net of Real Spread+Fees) ===")
    mcx_ret = (
        pl.read_parquet(MCX_DAILY)
        .filter(pl.col("contract_rank") <= 3)
        .sort(["ticker", "date"])
        .with_columns(
            (pl.col("close") - pl.col("close").shift(1)).over("ticker").alias("ret_1d"),
            (pl.col("close").shift(-1) - pl.col("close")).over("ticker").alias("fwd_1d"),
        )
        .filter(pl.col("ret_1d").is_not_null() & pl.col("fwd_1d").is_not_null())
    )
    for rk in [1, 2, 3]:
        s = mcx_ret.filter(pl.col("contract_rank") == rk)
        r = np.corrcoef(s["ret_1d"].to_numpy(), s["fwd_1d"].to_numpy())[0, 1]
        rt_cost = float(s["spread_rs_med"].median()) + FEE_RT
        # Test simple 1-day reversal (-sign(ret_1d) * fwd_1d)
        rev = -np.sign(s["ret_1d"].to_numpy()) * s["fwd_1d"].to_numpy()
        print(
            f"  Rank {rk}: n={s.height:3d} | acf_1d={r:+.3f} | rev_gross={rev.mean():+6.2f} | "
            f"med_rt_cost={rt_cost:5.1f} | rev_net_taker={(rev.mean() - rt_cost):+6.2f}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
