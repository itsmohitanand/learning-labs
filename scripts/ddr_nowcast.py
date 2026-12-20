#!/usr/bin/env python3
"""MCX ELECDMBL DDR Nowcast Tracker & D-1 IEX DAM Event Study.

Uses Polars, NumPy, and JAX only (no pandas).

Key verified settlement formula (9/9 MCXCCL DDRs matched to Rs 0 error):
  DDR = round( sum_d(DailyAvgMCP_d * DailyMCV_d) / sum_d(DailyMCV_d) )

Analyses:
1. Delivery-month DDR Nowcast Tracker:
   - Tracks exact realized-to-date DDR (including D-1 cleared DAM!) vs live ELECDMBL close.
   - Computes the market-implied rest-of-month (ROM) DDR required to justify the futures price.
   - Compares futures close vs naive simple-mean-based fair value to measure MCP-MCV covariance bias.
   - Tests whether the implied ROM deviation (vs trailing 7d / prior-month baseline) mean-reverts
     and predicts futures returns to expiry (net of fees + spread).
2. D-1 DAM Announcement Timing Study (13:00-14:00 IST):
   - Reads MCX front-month intraday ticks directly from TickData/ zips.
   - Measures price reaction from morning (pre-12:00 IST) -> afternoon (14:00-16:00 IST) -> close
     vs the DAM surprise (tomorrow's actual DAM MCP minus previous day's DAM MCP / 7d-ago DAM MCP).
   - Tests whether post-14:00 IST drift after big DAM surprises clears spread + fees!
"""

from __future__ import annotations

import calendar
import io
import zipfile
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
IEX_DAILY = ROOT / "data" / "iex" / "dam_daily.parquet"
MCX_DAILY = ROOT / "data" / "mcx" / "daily_summary.parquet"
TICK_DIR = ROOT / "TickData"
OUT_DIR = ROOT / "data" / "mcx"

RT_COST_RS = 7.8  # ~₹1.80 fees + ₹6.00 median 2026-H2 spread (RS/MWh round-trip taker)


def build_ddr_nowcast() -> pl.DataFrame:
    dam = pl.read_parquet(IEX_DAILY).sort("date").with_columns(
        pl.col("date").dt.strftime("%Y-%m").alias("ym"),
        (pl.col("mcp_rs_mwh") * pl.col("mcv_mwh")).alias("num"),
        pl.col("mcp_rs_mwh").shift(7).alias("mcp_lag7"),
        pl.col("mcp_rs_mwh").rolling_mean(window_size=7).alias("mcp_ma7"),
        pl.col("mcp_rs_mwh").rolling_mean(window_size=14).alias("mcp_ma14"),
        pl.col("mcv_mwh").rolling_mean(window_size=7).alias("mcv_ma7"),
    )

    # Compute exact cumulative realized DDR and simple mean through each delivery day d
    dam = dam.with_columns(
        pl.col("num").cum_sum().over("ym").alias("cum_num"),
        pl.col("mcv_mwh").cum_sum().over("ym").alias("cum_mcv"),
        pl.col("mcp_rs_mwh").cum_sum().over("ym").alias("cum_mcp_sum"),
        pl.int_range(1, pl.len() + 1).over("ym").alias("cum_days"),
    ).with_columns(
        (pl.col("cum_num") / pl.col("cum_mcv")).alias("mtd_ddr_exact"),
        (pl.col("cum_mcp_sum") / pl.col("cum_days")).alias("mtd_simple_mean"),
        pl.col("date").dt.month_end().dt.day().alias("days_in_month"),
    ).with_columns(
        (pl.col("days_in_month") - pl.col("cum_days")).alias("rem_days"),
    )

    # Full-month final exact DDR (for ex-post PnL evaluation only — never used as feature!)
    final_ddr = dam.group_by("ym").agg(
        (pl.col("num").sum() / pl.col("mcv_mwh").sum()).alias("final_ddr"),
        pl.col("mcp_rs_mwh").mean().alias("final_simple_mean"),
        pl.col("date").count().alias("obs_days_in_month"),
    )

    mcx = pl.read_parquet(MCX_DAILY).filter(pl.col("contract_rank") == 1).with_columns(
        pl.col("expiry").dt.strftime("%Y-%m").alias("ym"),
    )

    # IMPORTANT TIMING: On MCX close of trading date `t` (23:30 IST), IEX DAM for
    # delivery day `t + 1` (tomorrow!) is ALREADY KNOWN (published ~13:00-14:00 IST on t).
    # Join against delivery date = t + 1 ONLY if same expiry month, else latest realized day <= t.
    mcx_keyed = mcx.with_columns(
        (pl.col("date") + pl.duration(days=1)).alias("known_deliv_date")
    ).with_columns(
        pl.when(pl.col("known_deliv_date").dt.strftime("%Y-%m") == pl.col("ym"))
        .then(pl.col("known_deliv_date"))
        .otherwise(pl.col("date"))
        .alias("dam_asof_date")
    )

    df = (
        mcx_keyed.join(
            dam.select(
                pl.col("date").alias("dam_asof_date"),
                pl.col("ym").alias("dam_ym"),
                "cum_days",
                "days_in_month",
                "rem_days",
                "cum_num",
                "cum_mcv",
                "mtd_ddr_exact",
                "mtd_simple_mean",
                "mcp_ma7",
                "mcv_ma7",
                pl.col("mcp_rs_mwh").alias("known_next_mcp"),
                pl.col("mcv_mwh").alias("known_next_mcv"),
            ),
            on="dam_asof_date",
            how="left",
        )
        .filter(pl.col("ym") == pl.col("dam_ym"))  # inside delivery month only
        .join(final_ddr, on="ym", how="left")
        .with_columns(
            # Model-free baseline nowcast assuming ROM days clear at trailing 7d avg MCP
            (
                (pl.col("cum_num") + pl.col("rem_days") * pl.col("mcp_ma7") * pl.col("mcv_ma7"))
                / (pl.col("cum_mcv") + pl.col("rem_days") * pl.col("mcv_ma7"))
            ).alias("nowcast_ma7"),
            # Implied average MCP for remaining days backed out from MCX close (assuming ROM MCV = mcv_ma7)
            pl.when(pl.col("rem_days") > 0)
            .then(
                (
                    pl.col("close") * (pl.col("cum_mcv") + pl.col("rem_days") * pl.col("mcv_ma7"))
                    - pl.col("cum_num")
                )
                / (pl.col("rem_days") * pl.col("mcv_ma7"))
            )
            .otherwise(pl.col("mtd_ddr_exact"))
            .alias("implied_rom_mcp"),
            # Realized covariance bias so far inside the month
            (pl.col("mtd_ddr_exact") - pl.col("mtd_simple_mean")).alias("mtd_cov_bias"),
            # Remaining settlement error if holding close -> expiry (for completed months)
            (pl.col("final_ddr") - pl.col("close")).alias("fwd_pnl_to_expiry"),
        )
        .with_columns(
            (pl.col("nowcast_ma7") - pl.col("close")).alias("edge_ma7_vs_close"),
            (pl.col("implied_rom_mcp") - pl.col("mcp_ma7")).alias("implied_rom_minus_ma7"),
            (pl.col("cum_days") / pl.col("days_in_month")).alias("month_pct_known"),
        )
        .sort("date")
    )

    df.write_parquet(OUT_DIR / "ddr_nowcast.parquet")

    pl.Config.set_tbl_cols(20)
    pl.Config.set_tbl_width_chars(220)

    print("=== 1. DELIVERY-MONTH DDR NOWCAST (Latest 15 Trading Days — Live 2026-12!) ===")
    print(
        df.tail(15).select(
            "date",
            "ticker",
            "cum_days",
            "rem_days",
            pl.col("close").round(0).alias("mcx_close"),
            pl.col("mtd_ddr_exact").round(1).alias("mtd_ddr"),
            pl.col("mtd_simple_mean").round(1).alias("mtd_simp"),
            pl.col("mtd_cov_bias").round(1).alias("cov_bias"),
            pl.col("known_next_mcp").round(0).alias("next_dam"),
            pl.col("mcp_ma7").round(0).alias("ma7_mcp"),
            pl.col("implied_rom_mcp").round(0).alias("imp_rom"),
            pl.col("spread_rs_med").round(1).alias("sprd"),
        )
    )

    # Evaluate convergence & edge on completed months (exclude live 2026-12)
    comp = df.filter(pl.col("ym") < "2026-12")
    print("\n=== 2. CONVERGENCE ERROR |FINAL_DDR - MCX_CLOSE| BY DAYS REMAINING ===")
    bins = (
        comp.with_columns(
            pl.when(pl.col("rem_days") <= 1).then(pl.lit("0-1d"))
            .when(pl.col("rem_days") <= 3).then(pl.lit("2-3d"))
            .when(pl.col("rem_days") <= 7).then(pl.lit("4-7d"))
            .when(pl.col("rem_days") <= 14).then(pl.lit("8-14d"))
            .otherwise(pl.lit("15d+"))
            .alias("bucket")
        )
        .group_by("bucket")
        .agg(
            pl.len().alias("n"),
            pl.col("fwd_pnl_to_expiry").abs().mean().round(1).alias("mae_vs_ddr"),
            pl.col("fwd_pnl_to_expiry").abs().median().round(1).alias("med_ae"),
            pl.col("fwd_pnl_to_expiry").mean().round(1).alias("mean_bias"),
            pl.col("edge_ma7_vs_close").abs().mean().round(1).alias("avg_abs_ma7_edge"),
            pl.col("spread_rs_med").median().round(1).alias("med_sprd"),
        )
    )
    order = {"0-1d": 1, "2-3d": 2, "4-7d": 3, "8-14d": 4, "15d+": 5}
    print(bins.with_columns(pl.col("bucket").replace_strict(order).alias("o")).sort("o").drop("o"))

    # Simple ex-ante rule check: fade |nowcast_ma7 - close| when > threshold
    print("\n=== 3. SIMPLE NOWCAST SIGNAL TEST (Completed Months, Hold to Expiry, Zero Look-Ahead) ===")
    for thr in [0, 30, 60, 100, 150]:
        sub = comp.filter((pl.col("rem_days") >= 1) & (pl.col("edge_ma7_vs_close").abs() >= thr))
        if sub.is_empty():
            continue
        sgn = np.sign(sub["edge_ma7_vs_close"].to_numpy())
        pnl = sgn * sub["fwd_pnl_to_expiry"].to_numpy()
        net = pnl - RT_COST_RS
        print(
            f"  |edge|>={thr:3d}: n={len(pnl):3d}, hit={np.mean(pnl > 0)*100:5.1f}%, "
            f"gross={pnl.mean():+6.1f} Rs/MWh, net={net.mean():+6.1f} Rs/MWh, "
            f"t-stat={net.mean() / (net.std() / np.sqrt(len(net)) + 1e-9):+5.2f}"
        )

    # Check specifically: does realized mtd_cov_bias predict final_ddr - close?
    print("\n=== 4. CORRELATION CHECK (Completed Months, rem_days 1..15) ===")
    mid = comp.filter((pl.col("rem_days") >= 1) & (pl.col("rem_days") <= 15))
    for col in ["edge_ma7_vs_close", "mtd_cov_bias", "implied_rom_minus_ma7"]:
        x = mid[col].to_numpy()
        y = mid["fwd_pnl_to_expiry"].to_numpy()
        ok = np.isfinite(x) & np.isfinite(y)
        r = np.corrcoef(x[ok], y[ok])[0, 1]
        print(f"  corr({col:24s}, final_ddr - close) = {r:+.3f} (n={int(ok.sum())})")

    return df


def d1_announcement_event_study() -> None:
    """Test whether ELECDMBL reacts slowly to D-1 IEX DAM publication (~13:00-14:00 IST)."""
    dam = (
        pl.read_parquet(IEX_DAILY)
        .sort("date")
        .with_columns(
            (pl.col("mcp_rs_mwh") - pl.col("mcp_rs_mwh").shift(1)).alias("dam_chg_1d"),
            (pl.col("mcp_rs_mwh") - pl.col("mcp_rs_mwh").shift(7)).alias("dam_chg_7d"),
            pl.col("date").dt.strftime("%Y-%m").alias("ym"),
        )
    )
    # Map trading date t -> delivery date t+1 (announced ~13:00-14:00 IST on day t)
    dam_map = dam.select(
        (pl.col("date") - pl.duration(days=1)).alias("trade_date"),
        pl.col("date").alias("deliv_date"),
        pl.col("ym").alias("deliv_ym"),
        pl.col("mcp_rs_mwh").alias("next_mcp"),
        "dam_chg_1d",
        "dam_chg_7d",
    )

    zips = sorted(TICK_DIR.rglob("*.zip"))
    events: list[dict] = []
    month_map = {
        "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
        "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
    }
    def parse_expiry_ym(ticker: str) -> str:
        s = ticker.replace("ELECDMBL", "").split("FUT")[0]
        return f"{2000 + int(s[5:7]):04d}-{month_map[s[2:5].upper()]:02d}"

    for zp in zips:
        with zipfile.ZipFile(zp) as zf:
            names = sorted(n for n in zf.namelist() if n.endswith(".csv"))
            if not names:
                continue
            # Pick earliest expiry = front month
            dated = []
            for n in names:
                tkr = Path(n).name.replace(".csv", "")
                s = tkr.replace("ELECDMBL", "").split("FUT")[0]
                key = (2000 + int(s[5:7]), month_map[s[2:5].upper()], int(s[:2]))
                dated.append((key, n, tkr))
            dated.sort()
            _, fname, tkr = dated[0]
            raw = zf.read(fname)
            if not raw:
                continue
            df = pl.read_csv(
                io.BytesIO(raw),
                schema_overrides={
                    "Date": pl.String, "Time": pl.String,
                    "BuyPrice": pl.Float64, "SellPrice": pl.Float64,
                },
            ).filter(
                (pl.col("BuyPrice") > 0) & (pl.col("SellPrice") > 0) & (pl.col("SellPrice") >= pl.col("BuyPrice"))
            ).with_columns(
                (0.5 * (pl.col("BuyPrice") + pl.col("SellPrice"))).alias("mid"),
                (
                    pl.col("Time").str.slice(0, 2).cast(pl.Int64) * 3600
                    + pl.col("Time").str.slice(3, 2).cast(pl.Int64) * 60
                ).alias("sec"),
            )
            if df.height < 20:
                continue
            dd, mm, yyyy = df["Date"][0].split("/")
            tdate = f"{yyyy}-{mm}-{dd}"

            def mid_in(t0: int, t1: int, which: str) -> float:
                sub = df.filter((pl.col("sec") >= t0) & (pl.col("sec") <= t1))
                if sub.is_empty():
                    return float("nan")
                return float(sub["mid"][0] if which == "first" else sub["mid"][-1])

            events.append(
                {
                    "trade_date": tdate,
                    "ticker": tkr,
                    "expiry_ym": parse_expiry_ym(tkr),
                    "p_1200": mid_in(11 * 3600, 12 * 3600 + 1800, "last"),   # pre-DAM clear
                    "p_1400": mid_in(13 * 3600 + 3600, 14 * 3600 + 1800, "first"),  # just post-clear
                    "p_1530": mid_in(15 * 3600, 16 * 3600, "last"),
                    "p_1800": mid_in(17 * 3600 + 1800, 18 * 3600 + 1800, "last"),
                    "p_close": mid_in(21 * 3600, 23 * 3600 + 3600, "last"),
                }
            )

    ev = (
        pl.DataFrame(events)
        .with_columns(pl.col("trade_date").str.to_date("%Y-%m-%d"))
        .join(dam_map, on="trade_date", how="inner")
        .with_columns(
            (pl.col("p_1400") - pl.col("p_1200")).alias("ret_pre_to_1400"),
            (pl.col("p_1530") - pl.col("p_1400")).alias("ret_1400_to_1530"),
            (pl.col("p_1800") - pl.col("p_1400")).alias("ret_1400_to_1800"),
            (pl.col("p_close") - pl.col("p_1400")).alias("ret_1400_to_close"),
            (pl.col("p_close") - pl.col("p_1200")).alias("ret_1200_to_close"),
            (pl.col("expiry_ym") == pl.col("deliv_ym")).alias("is_delivery_month"),
        )
    )
    ev.write_parquet(OUT_DIR / "d1_dam_events.parquet")

    print("\n=== 5. D-1 IEX DAM ANNOUNCEMENT STUDY (13:00-14:00 IST, Front-Month ELECDMBL) ===")
    for label, sub in [
        ("ALL front-month days", ev),
        ("Delivery month ONLY", ev.filter(pl.col("is_delivery_month"))),
        ("Big surprise |Δ1d|>=500", ev.filter(pl.col("dam_chg_1d").abs() >= 500)),
        ("Delivery & |Δ1d|>=500", ev.filter(pl.col("is_delivery_month") & (pl.col("dam_chg_1d").abs() >= 500))),
    ]:
        print(f"\n  [{label}] n={sub.height}")
        for rcol in ["ret_pre_to_1400", "ret_1400_to_1530", "ret_1400_to_1800", "ret_1400_to_close", "ret_1200_to_close"]:
            x = sub["dam_chg_1d"].to_numpy()
            y = sub[rcol].to_numpy()
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() < 10:
                continue
            r = np.corrcoef(x[ok], y[ok])[0, 1]
            # Avg signed return following sign(dam_chg_1d)
            signed = np.sign(x[ok]) * y[ok]
            tstat = signed.mean() / (signed.std() / np.sqrt(len(signed)) + 1e-9)
            print(
                f"    {rcol:18s}: corr={r:+.3f}, mean_dir={signed.mean():+6.2f} Rs/MWh, "
                f"hit={np.mean(signed > 0)*100:5.1f}%, t={tstat:+5.2f} (n={int(ok.sum())})"
            )


def main() -> int:
    build_ddr_nowcast()
    d1_announcement_event_study()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
