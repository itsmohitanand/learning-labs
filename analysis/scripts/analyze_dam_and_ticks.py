#!/usr/bin/env python3
"""Validate IEX DAM data, build Parquet caches, and inspect MCX ELECDMBL ticks.

Uses Polars, NumPy, and JAX only (no pandas).
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
IEX_DIR = ROOT / "data" / "iex"
MCX_OUT = ROOT / "data" / "mcx"
TICK_DIR = ROOT / "TickData"


def validate_and_cache_iex() -> tuple[pl.DataFrame, pl.DataFrame]:
    daily = (
        pl.read_csv(
            IEX_DIR / "dam_daily.csv",
            schema_overrides={"date": pl.String},
        )
        .with_columns(pl.col("date").str.to_date("%Y-%m-%d"))
        .sort("date")
    )
    intraday = (
        pl.read_csv(
            IEX_DIR / "dam_15min.csv",
            schema_overrides={"date": pl.String, "time_block": pl.String, "congestion": pl.String},
        )
        .with_columns(pl.col("date").str.to_date("%Y-%m-%d"))
        .sort(["date", "time_block"])
    )

    daily.write_parquet(IEX_DIR / "dam_daily.parquet")
    intraday.write_parquet(IEX_DIR / "dam_15min.parquet")

    # Completeness checks
    d_min, d_max = daily["date"].min(), daily["date"].max()
    expected_days = (d_max - d_min).days + 1
    print(f"=== IEX DAM Daily: {daily.height} rows ({d_min} -> {d_max}, expected {expected_days}) ===")
    print("Null counts:", daily.null_count().to_dicts()[0])

    i_min, i_max = intraday["date"].min(), intraday["date"].max()
    i_days = (i_max - i_min).days + 1
    blocks_per_day = intraday.group_by("date").len()
    bad_days = blocks_per_day.filter(pl.col("len") != 96)
    print(
        f"\n=== IEX DAM 15-min: {intraday.height} rows ({i_min} -> {i_max}, "
        f"expected {i_days * 96}, bad days={bad_days.height}) ==="
    )
    print("Null counts:", intraday.null_count().to_dicts()[0])
    print("Congestion counts:", intraday.group_by("congestion").len().to_dicts())

    # Cross-check 15-min aggregation vs daily
    agg = intraday.group_by("date").agg(
        pl.col("mcp_rs_mwh").mean().alias("mcp_15m_mean"),
        (
            (pl.col("mcp_rs_mwh") * pl.col("mcv_mw")).sum()
            / pl.col("mcv_mw").sum()
        ).alias("wmcp_15m"),
        (pl.col("mcv_mw").sum() / 4.0).alias("mcv_15m_mwh"),
    )
    chk = daily.join(agg, on="date", how="inner").with_columns(
        (pl.col("mcp_15m_mean") - pl.col("mcp_rs_mwh")).abs().alias("mcp_abs_err"),
        (pl.col("wmcp_15m") - pl.col("weighted_mcp_rs_mwh")).abs().alias("wmcp_abs_err"),
        (pl.col("mcv_15m_mwh") - pl.col("mcv_mwh")).abs().alias("mcv_abs_err"),
    )
    print("\n=== Cross-check 15-min -> Daily ===")
    print(
        chk.select(
            pl.col("mcp_abs_err").max().alias("max_mcp_err"),
            pl.col("mcp_abs_err").mean().alias("mean_mcp_err"),
            pl.col("wmcp_abs_err").max().alias("max_wmcp_err"),
            pl.col("wmcp_abs_err").mean().alias("mean_wmcp_err"),
            pl.col("mcv_abs_err").max().alias("max_mcv_err"),
        )
    )

    # Monthly summary (latest 18 months)
    monthly = (
        daily.with_columns(
            pl.col("date").dt.strftime("%Y-%m").alias("ym"),
        )
        .group_by("ym")
        .agg(
            pl.len().alias("days"),
            pl.col("mcp_rs_mwh").mean().round(1).alias("mcp_mean"),
            pl.col("weighted_mcp_rs_mwh").mean().round(1).alias("wmcp_mean"),
            pl.col("mcp_rs_mwh").std().round(1).alias("mcp_std"),
            pl.col("mcp_rs_mwh").min().round(1).alias("mcp_min"),
            pl.col("mcp_rs_mwh").max().round(1).alias("mcp_max"),
            pl.col("mcv_mwh").mean().round(0).alias("mcv_avg"),
        )
        .sort("ym")
    )
    print("\n=== IEX DAM Monthly Stats (last 18 months) ===")
    print(monthly.tail(18))

    # JAX/NumPy autocorrelation & volatility of daily MCP & log-changes
    y = jnp.asarray(daily["mcp_rs_mwh"].to_numpy(), dtype=jnp.float64)
    dy = jnp.diff(y)
    r = jnp.diff(jnp.log(y))

    def acf_jax(x: jnp.ndarray, max_lag: int) -> np.ndarray:
        xc = x - jnp.mean(x)
        var = jnp.dot(xc, xc)
        vals = [1.0]
        for k in range(1, max_lag + 1):
            vals.append(float(jnp.dot(xc[:-k], xc[k:]) / var))
        return np.array(vals)

    acf_lvl = acf_jax(y, 14)
    acf_ret = acf_jax(r, 14)
    print("\n=== Daily IEX DAM Dynamics (JAX) ===")
    print(
        f"Level mean={float(jnp.mean(y)):.2f}, std={float(jnp.std(y)):.2f}, "
        f"daily |diff| mean={float(jnp.mean(jnp.abs(dy))):.2f} Rs/MWh, "
        f"daily diff std={float(jnp.std(dy)):.2f} Rs/MWh"
    )
    print(
        f"Log-return std={float(jnp.std(r)) * 100:.2f}% "
        f"(ann={float(jnp.std(r)) * np.sqrt(365) * 100:.1f}%)"
    )
    print("ACF level  (lags 1,2,3,7,14):", np.round(acf_lvl[[1, 2, 3, 7, 14]], 3))
    print("ACF logret (lags 1,2,3,7,14):", np.round(acf_ret[[1, 2, 3, 7, 14]], 3))

    return daily, intraday


def build_mcx_summary(daily_iex: pl.DataFrame) -> pl.DataFrame:
    MCX_OUT.mkdir(parents=True, exist_ok=True)
    zips = sorted(TICK_DIR.rglob("*.zip"))
    print(f"\n=== Scanning {len(zips)} MCX TickData zip files ===")

    rows: list[dict] = []
    # Also accumulate 1m, 5m, 15m, 60m mid-price move distributions for front-month contract
    horizon_secs = [60, 300, 900, 3600]
    abs_moves: dict[int, list[np.ndarray]] = {h: [] for h in horizon_secs}
    rel_spreads_front: list[np.ndarray] = []

    month_map = {
        "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
        "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
    }

    def parse_expiry(ticker: str) -> str:
        # e.g. ELECDMBL29AUG25FUT.MCX
        s = ticker.replace("ELECDMBL", "").split("FUT")[0]
        day = int(s[:2])
        mon = month_map[s[2:5].upper()]
        yr = 2000 + int(s[5:7])
        return f"{yr:04d}-{mon:02d}-{day:02d}"

    for zp in zips:
        with zipfile.ZipFile(zp) as zf:
            csv_names = sorted(n for n in zf.namelist() if n.endswith(".csv"))
            day_dfs: list[tuple[str, str, pl.DataFrame]] = []
            for name in csv_names:
                raw = zf.read(name)
                if not raw:
                    continue
                df = pl.read_csv(
                    io.BytesIO(raw),
                    schema_overrides={
                        "Ticker": pl.String,
                        "Date": pl.String,
                        "Time": pl.String,
                        "LTP": pl.Float64,
                        "BuyPrice": pl.Float64,
                        "BuyQty": pl.Float64,
                        "SellPrice": pl.Float64,
                        "SellQty": pl.Float64,
                        "LTQ": pl.Float64,
                        "OpenInterest": pl.Float64,
                    },
                )
                if df.is_empty():
                    continue
                ticker = df["Ticker"][0]
                exp = parse_expiry(ticker)
                day_dfs.append((exp, ticker, df))

            day_dfs.sort(key=lambda t: t[0])
            for rank, (exp, ticker, df) in enumerate(day_dfs, start=1):
                trade_date = df["Date"][0]
                dd, mm, yyyy = trade_date.split("/")
                iso_date = f"{yyyy}-{mm}-{dd}"

                valid_q = df.filter(
                    (pl.col("BuyPrice") > 0)
                    & (pl.col("SellPrice") > 0)
                    & (pl.col("SellPrice") >= pl.col("BuyPrice"))
                ).with_columns(
                    (0.5 * (pl.col("BuyPrice") + pl.col("SellPrice"))).alias("mid"),
                    (pl.col("SellPrice") - pl.col("BuyPrice")).alias("spread"),
                    (
                        (pl.col("SellPrice") - pl.col("BuyPrice"))
                        / (0.5 * (pl.col("BuyPrice") + pl.col("SellPrice")))
                        * 1e4
                    ).alias("spread_bps"),
                )
                trades = df.filter(pl.col("LTQ") > 0)
                total_ltq = float(trades["LTQ"].sum()) if not trades.is_empty() else 0.0
                vwap = (
                    float((trades["LTP"] * trades["LTQ"]).sum() / total_ltq)
                    if total_ltq > 0
                    else float("nan")
                )

                rows.append(
                    {
                        "date": iso_date,
                        "ticker": ticker,
                        "expiry": exp,
                        "contract_rank": rank,
                        "ticks": df.height,
                        "trade_ticks": trades.height,
                        "volume_lots": total_ltq,
                        "open": float(df["LTP"][0]),
                        "high": float(df["LTP"].max()),
                        "low": float(df["LTP"].min()),
                        "close": float(df["LTP"][-1]),
                        "vwap": vwap,
                        "oi_close": float(df["OpenInterest"][-1]),
                        "valid_quote_pct": valid_q.height / df.height * 100.0,
                        "spread_rs_med": float(valid_q["spread"].median()) if valid_q.height else float("nan"),
                        "spread_rs_mean": float(valid_q["spread"].mean()) if valid_q.height else float("nan"),
                        "spread_bps_med": float(valid_q["spread_bps"].median()) if valid_q.height else float("nan"),
                        "spread_bps_mean": float(valid_q["spread_bps"].mean()) if valid_q.height else float("nan"),
                    }
                )

                # Horizon move stats for front-month contract (2026+ or full sample)
                if rank == 1 and valid_q.height > 10:
                    ts = (
                        valid_q.select(
                            (
                                pl.col("Time").str.slice(0, 2).cast(pl.Int64) * 3600
                                + pl.col("Time").str.slice(3, 2).cast(pl.Int64) * 60
                                + pl.col("Time").str.slice(6, 2).cast(pl.Int64)
                            ).alias("sec"),
                            "mid",
                            "spread",
                        )
                        .group_by("sec")
                        .agg(pl.col("mid").last(), pl.col("spread").last())
                        .sort("sec")
                    )
                    secs = ts["sec"].to_numpy()
                    mids = ts["mid"].to_numpy()
                    if iso_date >= "2026-07-01":
                        rel_spreads_front.append(ts["spread"].to_numpy())
                    # Use searchsorted on seconds grid for exact lookahead moves
                    for h in horizon_secs:
                        idx = np.searchsorted(secs, secs + h, side="left")
                        ok = idx < len(secs)
                        # require match within 30s of target horizon to avoid gaps
                        if np.any(ok):
                            idx_ok = idx[ok]
                            dt_ok = secs[idx_ok] - secs[ok] - h
                            tight = dt_ok <= 30
                            if np.any(tight):
                                dm = np.abs(mids[idx_ok[tight]] - mids[ok][tight])
                                abs_moves[h].append(dm)

    summary = (
        pl.DataFrame(rows)
        .with_columns(
            pl.col("date").str.to_date("%Y-%m-%d"),
            pl.col("expiry").str.to_date("%Y-%m-%d"),
        )
        .sort(["date", "contract_rank"])
    )
    summary.write_parquet(MCX_OUT / "daily_summary.parquet")
    print(f"Wrote {summary.height} rows to {MCX_OUT / 'daily_summary.parquet'}")
    print(f"Unique trading dates: {summary['date'].n_unique()} ({summary['date'].min()} -> {summary['date'].max()})")

    # Liquidity evolution by quarter for front-month
    qtr = (
        summary.filter(pl.col("contract_rank") == 1)
        .with_columns(
            (pl.col("date").dt.year().cast(pl.String) + "-Q" + pl.col("date").dt.quarter().cast(pl.String)).alias("qtr")
        )
        .group_by("qtr")
        .agg(
            pl.len().alias("days"),
            pl.col("volume_lots").mean().round(1).alias("avg_lots"),
            pl.col("oi_close").mean().round(1).alias("avg_oi"),
            pl.col("ticks").mean().round(0).alias("avg_ticks"),
            pl.col("spread_rs_med").median().round(2).alias("med_spread_rs"),
            pl.col("spread_bps_med").median().round(1).alias("med_spread_bps"),
            (pl.col("high") - pl.col("low")).mean().round(1).alias("avg_hl_rs"),
        )
        .sort("qtr")
    )
    print("\n=== Front-Month MCX ELECDMBL Liquidity & Spread by Quarter ===")
    print(qtr)

    print("\n=== Front-Month |Δmid| (Rs/MWh) vs Horizon (full sample) ===")
    for h in horizon_secs:
        arr = np.concatenate(abs_moves[h]) if abs_moves[h] else np.array([])
        if arr.size:
            print(
                f"  h={h:4d}s ({h/60:5.1f}m): n={arr.size:7d}, "
                f"mean={arr.mean():5.2f}, med={np.median(arr):5.2f}, "
                f"p75={np.percentile(arr, 75):5.2f}, p90={np.percentile(arr, 90):5.2f}"
            )
    if rel_spreads_front:
        sp = np.concatenate(rel_spreads_front)
        print(
            f"  2026-H2 front-month spread (Rs/MWh): "
            f"mean={sp.mean():.2f}, med={np.median(sp):.2f}, p75={np.percentile(sp, 75):.2f}"
        )

    # Empirical settlement convergence check: contract close on expiry date vs monthly IEX DAM mean / weighted mean
    iex_m = (
        daily_iex.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym"))
        .group_by("ym")
        .agg(
            pl.col("mcp_rs_mwh").mean().round(2).alias("iex_mcp_mean"),
            pl.col("weighted_mcp_rs_mwh").mean().round(2).alias("iex_wmcp_mean"),
            (
                (pl.col("weighted_mcp_rs_mwh") * pl.col("mcv_mwh")).sum()
                / pl.col("mcv_mwh").sum()
            )
            .round(2)
            .alias("iex_vw_mcp"),
        )
    )
    last_day = (
        summary.sort("date")
        .group_by("ticker")
        .last()
        .with_columns(pl.col("expiry").dt.strftime("%Y-%m").alias("ym"))
        .join(iex_m, on="ym", how="inner")
        .select(
            "ticker",
            "date",
            "expiry",
            pl.col("close").round(2).alias("mcx_last_close"),
            "iex_mcp_mean",
            "iex_wmcp_mean",
            "iex_vw_mcp",
            (pl.col("close") - pl.col("iex_mcp_mean")).round(2).alias("diff_vs_mcp"),
            (pl.col("close") - pl.col("iex_wmcp_mean")).round(2).alias("diff_vs_wmcp"),
        )
        .sort("expiry")
    )
    print("\n=== Contract Last Trade Close vs Monthly IEX DAM Averages ===")
    print(last_day)

    return summary


def main() -> int:
    daily, _ = validate_and_cache_iex()
    build_mcx_summary(daily)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
