"""Data ingestion interfaces & validation checks (Polars only — zero pandas)."""

from __future__ import annotations

import datetime as dt
import io
import json
import re
import zipfile
from pathlib import Path

import polars as pl

from prod.tech.config import IEX_DIR, PSP_DIR, TICK_DIR, WEATHER_DIR

MONTH_MAP = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}

# Verified RLDC hub mapping (matches Grid-India PSP empirical weights)
HUB_TO_RLDC: dict[str, str] = {
    "delhi": "NR", "lucknow": "NR", "chandigarh": "NR", "bhadla_solar": "NR", "fatehgarh": "NR",
    "mumbai": "WR", "ahmedabad": "WR", "pune": "WR", "khavda_hybrid": "WR", "rewa_solar": "WR",
    "bengaluru": "SR", "chennai": "SR", "hyderabad": "SR", "pavagada": "SR", "muppandal_wind": "SR",
    "kolkata": "ER", "patna": "ER",
    "guwahati": "NER",
}


def parse_expiry(ticker: str) -> dt.date:
    """Parse MCX ELECDMBL contract ticker (e.g. 'ELECDMBL29AUG25FUT.MCX' or 'ELECDMBL28FEB2026')."""
    m = re.search(r"(\d{2})([A-Z]{3})(\d{2,4})", ticker.upper())
    if not m:
        raise ValueError(f"Cannot parse expiry from ticker: {ticker!r}")
    yr = int(m.group(3))
    if yr < 100:
        yr += 2000
    return dt.date(yr, MONTH_MAP[m.group(2)], int(m.group(1)))


def normalize_15min(df: pl.DataFrame) -> pl.DataFrame:
    """Normalize IEX 15-min block table to standard research/prod columns."""
    tc = "block_start" if "block_start" in df.columns else "time_block"
    out = df.sort(["date", "block_idx"] if "block_idx" in df.columns else ["date", tc])
    if "block_idx" not in out.columns:
        out = out.with_columns(
            (pl.col(tc).str.slice(0, 2).cast(pl.Int64) * 4 + pl.col(tc).str.slice(3, 2).cast(pl.Int64) // 15).alias("block_idx")
        )
    if "hr" not in out.columns:
        out = out.with_columns((pl.col("block_idx") // 4).alias("hr"))
    if "mcp_rs_mwh" not in out.columns and "mcp" in out.columns:
        out = out.with_columns(pl.col("mcp").cast(pl.Float64).alias("mcp_rs_mwh"))
    if "mcp" not in out.columns:
        out = out.with_columns(pl.col("mcp_rs_mwh").cast(pl.Float64).alias("mcp"))
    if "mcv_mw" not in out.columns and "mcv_mwh" in out.columns:
        out = out.with_columns((pl.col("mcv_mwh").cast(pl.Float64) * 4.0).alias("mcv_mw"))
    if "purchase_bid_mw" not in out.columns and "purchase_bid_mwh" in out.columns:
        out = out.with_columns((pl.col("purchase_bid_mwh").cast(pl.Float64) * 4.0).alias("purchase_bid_mw"))
    if "is_cap" not in out.columns:
        out = out.with_columns((pl.col("mcp_rs_mwh") >= 9999.0).alias("is_cap"))
    if "is_cong" not in out.columns:
        if "congestion" in out.columns:
            out = out.with_columns((pl.col("congestion") == "YES").cast(pl.Int64).alias("is_cong"))
        else:
            out = out.with_columns((pl.col("mcp_rs_mwh") >= 9999.0).cast(pl.Int64).alias("is_cong"))
    if "congestion" not in out.columns:
        out = out.with_columns(pl.when(pl.col("is_cong") == 1).then(pl.lit("YES")).otherwise(pl.lit("NO")).alias("congestion"))
    return out


def load_iex_bundle(iex_dir: Path = IEX_DIR) -> dict[str, pl.DataFrame]:
    """Load cached IEX DAM/RTM (daily + 15-min) and GDAM daily parquet tables."""
    dam_15 = normalize_15min(pl.read_parquet(iex_dir / "dam_15min.parquet"))
    rtm_15 = normalize_15min(pl.read_parquet(iex_dir / "rtm_15min.parquet"))
    return {
        "dam_15min": dam_15,
        "rtm_15min": rtm_15,
        "dam_daily": pl.read_parquet(iex_dir / "dam_daily.parquet").sort("date"),
        "rtm_daily": pl.read_parquet(iex_dir / "rtm_daily.parquet").sort("date"),
        "gdam_daily": pl.read_parquet(iex_dir / "gdam_daily.parquet").sort("date"),
    }


def load_psp_weights(psp_dir: Path = PSP_DIR) -> dict[str, float]:
    """Load Grid-India empirical RLDC drawal weights (fallback to documented defaults)."""
    path = psp_dir / "psp_empirical_weights.json"
    if path.exists():
        raw = json.loads(path.read_text(encoding="utf-8"))
        for key in ("load_weights", "weights", "rldc_weights"):
            if key in raw and isinstance(raw[key], dict):
                vals = {k: float(v) for k, v in raw[key].items()}
                s = sum(vals.values())
                if s > 0:
                    return {k: v / s for k, v in vals.items()}
    return {"WR": 0.335, "SR": 0.271, "NR": 0.269, "ER": 0.113, "NER": 0.012}


def load_psp_weighted_weather(
    weather_dir: Path = WEATHER_DIR,
    psp_dir: Path = PSP_DIR,
) -> pl.DataFrame:
    """Build strictly zero-lookahead PSP-load-weighted Open-Meteo `previous-runs` features.

    Note: `previous_day1` on row `t+1` is the forecast issued ON day `t` (strictly causal).
    """
    wx_path = weather_dir / "open_meteo_archived_forecasts" / "rldc_prevruns_daily.parquet"
    raw = pl.read_parquet(wx_path).sort(["hub", "date"])
    psp_path = psp_dir / "psp_empirical_weights.json"
    reg_w = {"WRLDC": 0.335, "SRLDC": 0.271, "NRLDC": 0.269, "ERLDC": 0.113, "NERLDC": 0.012}
    if psp_path.exists():
        pw = json.loads(psp_path.read_text(encoding="utf-8"))
        if "demand_weights" in pw:
            reg_w = pw["demand_weights"]
        elif "load_share" in pw:
            reg_w = pw["load_share"]

    hub_meta = raw.select("hub", "region").unique().sort("hub")
    cnts = {r["region"]: r["len"] for r in hub_meta.group_by("region").len().iter_rows(named=True)}
    w_rows = [{"hub": r["hub"], "w_dem": float(reg_w.get(r["region"], 0.1)) / cnts[r["region"]]} for r in hub_meta.iter_rows(named=True)]
    tot_w = sum(x["w_dem"] for x in w_rows)
    w_df = pl.DataFrame([{"hub": x["hub"], "w_dem": x["w_dem"] / tot_w} for x in w_rows])

    nat = (
        raw.join(w_df, on="hub", how="left")
        .with_columns(
            (pl.col("t2m_fcst_d1") - 24.0).clip(lower_bound=0.0).alias("cdd24_d1"),
            (18.0 - pl.col("t2m_fcst_d1")).clip(lower_bound=0.0).alias("hdd18_d1"),
        )
        .group_by("date")
        .agg(
            (pl.col("t2m_fcst_d1") * pl.col("w_dem")).sum().alias("wx_t2m_d1"),
            (pl.col("t2m_fcst_d7") * pl.col("w_dem")).sum().alias("wx_t2m_d7"),
            (pl.col("cdd24_d1") * pl.col("w_dem")).sum().alias("wx_cdd24_d1"),
            (pl.col("hdd18_d1") * pl.col("w_dem")).sum().alias("wx_hdd18_d1"),
            (pl.col("wind10m_fcst_d1") * pl.col("w_dem")).sum().alias("wx_wind_d1"),
        )
        .sort("date")
        .with_columns(
            (pl.col("wx_cdd24_d1").shift(-1) - pl.col("wx_cdd24_d1")).alias("df_cdd24_d1"),
            (pl.col("wx_hdd18_d1").shift(-1) - pl.col("wx_hdd18_d1")).alias("df_hdd18_d1"),
            (pl.col("wx_wind_d1").shift(-1) - pl.col("wx_wind_d1")).alias("df_wind_d1"),
            (pl.col("wx_t2m_d1").shift(-1) - pl.col("wx_t2m_d7").shift(-1)).alias("wx_t2m_rev17"),
        )
    )
    return nat.select(["date", "df_cdd24_d1", "df_hdd18_d1", "df_wind_d1", "wx_t2m_rev17"])


def load_mcx_rank1_panel(
    tick_dir: Path = TICK_DIR,
    entry_window: tuple[int, int] = (9 * 60 + 30, 10 * 60 + 15),
    close_window: tuple[int, int] = (21 * 60, 23 * 60 + 59),
) -> pl.DataFrame:
    """Load Rank 1 MCX ELECDMBL L1 Bid/Ask snapshots with strictly same-contract shifts."""
    rows: list[dict] = []
    for zp in sorted(tick_dir.rglob("*.zip")):
        with zipfile.ZipFile(zp) as zf:
            names = [n for n in zf.namelist() if n.endswith(".csv")]
            if not names:
                continue
            exp, fn, tkr = sorted(
                (parse_expiry(Path(n).name.replace(".csv", "")), n, Path(n).name.replace(".csv", ""))
                for n in names
            )[0]
            raw = zf.read(fn)
            if not raw:
                continue
            d = (
                pl.read_csv(
                    io.BytesIO(raw),
                    schema_overrides={
                        "Date": pl.String, "Time": pl.String,
                        "BuyPrice": pl.Float64, "SellPrice": pl.Float64,
                    },
                )
                .filter((pl.col("BuyPrice") > 0) & (pl.col("SellPrice") > 0) & (pl.col("SellPrice") >= pl.col("BuyPrice")))
                .with_columns(
                    (pl.col("Time").str.slice(0, 2).cast(pl.Int64) * 60 + pl.col("Time").str.slice(3, 2).cast(pl.Int64)).alias("mn")
                )
            )
            if d.height < 20:
                continue
            dd, mm, yy = d["Date"][0].split("/")
            td = dt.date(int(yy), int(mm), int(dd))

            def snap(t0: int, t1: int) -> tuple[float, float]:
                sub = d.filter((pl.col("mn") >= t0) & (pl.col("mn") <= t1))
                return (float(sub["BuyPrice"][-1]), float(sub["SellPrice"][-1])) if not sub.is_empty() else (float("nan"), float("nan"))

            b10, a10 = snap(*entry_window)
            cb, ca = snap(*close_window)
            rows.append({
                "date": td, "ticker": tkr, "expiry": exp,
                "in_deliv": (td.year, td.month) == (exp.year, exp.month) and td < exp,
                "b10": b10, "a10": a10, "cb": cb, "ca": ca,
                "close_mid": 0.5 * (cb + ca),
            })
    return (
        pl.DataFrame(rows)
        .sort(["ticker", "date"])
        .with_columns(
            pl.col("date").shift(-1).over("ticker").alias("d_p1"),
            pl.col("cb").shift(-1).over("ticker").alias("p1_cb"),
            pl.col("ca").shift(-1).over("ticker").alias("p1_ca"),
        )
    )


def is_contract_in_delivery_month(ticker: str, trade_date: dt.date) -> bool:
    """Return True iff `trade_date` is inside `ticker`'s delivery month and strictly before expiry."""
    exp = parse_expiry(ticker)
    return (trade_date.year, trade_date.month) == (exp.year, exp.month) and trade_date < exp


def compute_monthly_ddr_map(dam_daily: pl.DataFrame) -> dict[tuple[int, int], float]:
    """Exact verified MCXCCL DDR settlement formula: round(sum(MCP * MCV) / sum(MCV))."""
    agg = (
        dam_daily.with_columns(
            pl.col("date").dt.year().alias("yr"),
            pl.col("date").dt.month().alias("mo"),
            (pl.col("mcp_rs_mwh") * pl.col("mcv_mwh")).alias("wx_num"),
        )
        .group_by(["yr", "mo"])
        .agg((pl.col("wx_num").sum() / pl.col("mcv_mwh").sum()).round(0).alias("ddr"))
    )
    return {(int(r["yr"]), int(r["mo"])): float(r["ddr"]) for r in agg.iter_rows(named=True)}


def validate_morning_readiness(rtm_15min: pl.DataFrame, trade_date: dt.date, min_block: int = 35) -> tuple[bool, str]:
    """Fail-closed check ensuring RTM(t, 00:00-09:00 IST) is completely cleared before trading."""
    sub = rtm_15min.filter((pl.col("date") == trade_date) & (pl.col("block_idx") <= min_block))
    n = sub.height
    expected = min_block + 1
    if n < expected:
        return False, f"Incomplete morning RTM for {trade_date}: {n}/{expected} blocks"
    if sub["mcp"].null_count() > 0:
        return False, f"Null MCP found in morning RTM for {trade_date}"
    return True, f"OK ({n}/{expected} blocks cleared for {trade_date})"


def validate_weather_readiness(weather: pl.DataFrame, trade_date: dt.date) -> tuple[bool, str]:
    """Fail-closed check ensuring live weather features for `trade_date` are non-null/finite."""
    sub = weather.filter(pl.col("date") == trade_date)
    if sub.is_empty():
        return False, f"Missing weather row for {trade_date} (latest={weather['date'].max()})"
    wx_cols = ["df_cdd24_d1", "df_hdd18_d1", "df_wind_d1", "wx_t2m_rev17"]
    for c in wx_cols:
        val = sub[c][0]
        if val is None or not (val == val):  # NaN check without numpy import
            return False, f"Null/NaN weather feature '{c}' for {trade_date}"
    return True, f"OK (all 4 weather features present for {trade_date})"
