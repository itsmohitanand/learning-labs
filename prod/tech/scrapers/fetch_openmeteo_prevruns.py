#!/usr/bin/env python3
"""Fetch zero-lookahead archived Open-Meteo forecasts (previous-runs API) for 18 RLDC hubs.

Pulls archived forecasts issued 1, 3, 5, and 7 days prior (point-in-time, NO look-ahead!)
and aggregates hourly -> daily per hub into:
  data/weather/open_meteo_archived_forecasts/rldc_prevruns_daily.{csv,parquet}

Coverage:
- 2024-01-01 -> latest: temperature_2m, shortwave_radiation, wind_speed_10m, precipitation (d1/d3/d5/d7)
- 2022-04-01 -> 2023-12-31: temperature_2m (d1/d3/d5/d7)
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "data" / "weather" / "open_meteo_archived_forecasts"
BASE_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"

HUBS = [
    ("delhi", "NRLDC", 28.61, 77.21),
    ("lucknow", "NRLDC", 26.85, 80.95),
    ("chandigarh", "NRLDC", 30.90, 75.86),
    ("bhadla_solar", "NRLDC", 27.53, 71.91),
    ("fatehgarh", "NRLDC", 26.92, 70.90),
    ("mumbai", "WRLDC", 19.08, 72.88),
    ("ahmedabad", "WRLDC", 23.02, 72.57),
    ("pune", "WRLDC", 18.52, 73.86),
    ("khavda_hybrid", "WRLDC", 24.11, 69.35),
    ("rewa_solar", "WRLDC", 24.53, 81.41),
    ("bengaluru", "SRLDC", 12.97, 77.59),
    ("chennai", "SRLDC", 13.08, 80.27),
    ("hyderabad", "SRLDC", 17.39, 78.49),
    ("pavagada_solar", "SRLDC", 14.12, 77.27),
    ("muppandal_wind", "SRLDC", 8.25, 77.55),
    ("kolkata", "ERLDC", 22.57, 88.36),
    ("patna", "ERLDC", 25.59, 85.14),
    ("guwahati", "NERLDC", 26.14, 91.74),
]

HOURLY_VARS = [
    "temperature_2m_previous_day1",
    "temperature_2m_previous_day3",
    "temperature_2m_previous_day5",
    "temperature_2m_previous_day7",
    "shortwave_radiation_previous_day1",
    "shortwave_radiation_previous_day3",
    "wind_speed_10m_previous_day1",
    "wind_speed_10m_previous_day3",
    "precipitation_previous_day1",
    "precipitation_previous_day3",
]


def fetch_chunk(start: str, end: str, batch: list[tuple], retries: int = 3) -> pl.DataFrame:
    params = {
        "latitude": ",".join(str(h[2]) for h in batch),
        "longitude": ",".join(str(h[3]) for h in batch),
        "start_date": start,
        "end_date": end,
        "hourly": ",".join(HOURLY_VARS),
        "timezone": "Asia/Kolkata",
    }
    url = f"{BASE_URL}?{urllib.parse.urlencode(params)}"
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "mcx-elec-research/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                payload = json.loads(r.read().decode("utf-8"))
            items = payload if isinstance(payload, list) else [payload]
            frames = []
            for (hub, reg, _, _), item in zip(batch, items):
                h = item.get("hourly", {})
                times = h.get("time", [])
                if not times:
                    continue
                df = pl.DataFrame(
                    {
                        "date": [t[:10] for t in times],
                        "hub": [hub] * len(times),
                        "region": [reg] * len(times),
                        **{v: [None if x is None else float(x) for x in h.get(v, [None] * len(times))] for v in HOURLY_VARS},
                    }
                )
                agg = df.group_by(["date", "hub", "region"]).agg(
                    pl.col("temperature_2m_previous_day1").mean().alias("t2m_fcst_d1"),
                    pl.col("temperature_2m_previous_day1").max().alias("t2m_max_fcst_d1"),
                    pl.col("temperature_2m_previous_day3").mean().alias("t2m_fcst_d3"),
                    pl.col("temperature_2m_previous_day5").mean().alias("t2m_fcst_d5"),
                    pl.col("temperature_2m_previous_day7").mean().alias("t2m_fcst_d7"),
                    pl.col("shortwave_radiation_previous_day1").mean().alias("sw_fcst_d1"),
                    pl.col("shortwave_radiation_previous_day3").mean().alias("sw_fcst_d3"),
                    pl.col("wind_speed_10m_previous_day1").mean().alias("wind10m_fcst_d1"),
                    pl.col("wind_speed_10m_previous_day3").mean().alias("wind10m_fcst_d3"),
                    pl.col("precipitation_previous_day1").sum().alias("precip_fcst_d1"),
                    pl.col("precipitation_previous_day3").sum().alias("precip_fcst_d3"),
                )
                frames.append(agg)
            return pl.concat(frames) if frames else pl.DataFrame()
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt < retries:
                time.sleep(3.0 * attempt)
    raise RuntimeError(f"Failed {start}->{end}: {last_err}")


def add_derived(df: pl.DataFrame) -> pl.DataFrame:
    """Parse the date and add the CDD / revision columns stored in rldc_prevruns_daily."""
    return df.with_columns(pl.col("date").str.to_date("%Y-%m-%d")).with_columns(
        (pl.col("t2m_fcst_d1") - 24.0).clip(lower_bound=0.0).alias("cdd24_fcst_d1"),
        (pl.col("t2m_fcst_d3") - 24.0).clip(lower_bound=0.0).alias("cdd24_fcst_d3"),
        (pl.col("t2m_fcst_d7") - 24.0).clip(lower_bound=0.0).alias("cdd24_fcst_d7"),
        (pl.col("t2m_fcst_d1") - pl.col("t2m_fcst_d3")).alias("t2m_rev_d1_vs_d3"),
        (pl.col("t2m_fcst_d1") - pl.col("t2m_fcst_d7")).alias("t2m_rev_d1_vs_d7"),
    )


def fetch_recent(start: str, end: str, batch_size: int = 6) -> pl.DataFrame:
    """Archived d1/d3/d5/d7 forecasts for all hubs over a short window (live refresh), same schema as history."""
    parts = [fetch_chunk(start, end, HUBS[i : i + batch_size], retries=4) for i in range(0, len(HUBS), batch_size)]
    return add_derived(pl.concat([x for x in parts if not x.is_empty()], how="diagonal_relaxed"))


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    chunk_dir = OUT_DIR / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    # 6-month chunks x 3 hubs = small JSON payloads, zero timeouts, 100% resumable
    # Order 2024-2026 first (full 4-variable archived forecast coverage + MCX overlap!)
    half_ranges = [
        ("2024-01-01", "2024-06-30"),
        ("2024-07-01", "2024-12-31"),
        ("2025-01-01", "2025-06-30"),
        ("2025-07-01", "2025-12-31"),
        ("2026-01-01", "2026-06-30"),
        ("2026-07-01", "2026-12-19"),
        ("2022-04-01", "2022-12-31"),
        ("2023-01-01", "2023-06-30"),
        ("2023-07-01", "2023-12-31"),
    ]
    all_parts: list[pl.DataFrame] = []
    for hs, he in half_ranges:
        for bi in range(0, len(HUBS), 3):
            batch = HUBS[bi : bi + 3]
            tag = f"{hs}_{he}_b{bi // 3 + 1}.parquet"
            cp = chunk_dir / tag
            if cp.exists():
                all_parts.append(pl.read_parquet(cp))
                continue
            part = fetch_chunk(hs, he, batch, retries=4)
            part.write_parquet(cp)
            all_parts.append(part)
            print(f"[prevruns] {hs}..{he} batch {bi // 3 + 1}/6: {part.height} rows", flush=True)
            time.sleep(1.0)

    full = (
        add_derived(pl.concat(all_parts, how="diagonal_relaxed"))
        .unique(subset=["hub", "date"], keep="last")
        .sort(["hub", "date"])
    )
    full.write_csv(OUT_DIR / "rldc_prevruns_daily.csv")
    full.write_parquet(OUT_DIR / "rldc_prevruns_daily.parquet")
    print(f"Wrote {full.height} rows -> {OUT_DIR / 'rldc_prevruns_daily.parquet'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
