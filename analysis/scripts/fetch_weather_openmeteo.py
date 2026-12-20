#!/usr/bin/env python3
"""Fetch weather data for the 18 India RLDC hubs into separate folders under data/weather/.

Sources (all free, no API key required):
1. Open-Meteo ERA5 Historical Archive (2022-04-01 -> latest) -> data/weather/open_meteo_historical/
2. Open-Meteo Operational Forecast (0-16 days)               -> data/weather/open_meteo_forecast/
3. Open-Meteo ECMWF SEAS5 Seasonal (0-7 months daily)        -> data/weather/ecmwf_seas5/

Outputs CSV + Parquet using Polars (no pandas).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
WEATHER_DIR = ROOT / "data" / "weather"

# 18 India RLDC hubs (demand + solar + wind) documented in agents.md
RLDC_HUBS: list[dict] = [
    # NRLDC
    {"hub": "delhi", "region": "NRLDC", "type": "demand", "lat": 28.61, "lon": 77.21},
    {"hub": "lucknow", "region": "NRLDC", "type": "demand", "lat": 26.85, "lon": 80.95},
    {"hub": "chandigarh", "region": "NRLDC", "type": "demand", "lat": 30.90, "lon": 75.86},
    {"hub": "bhadla_solar", "region": "NRLDC", "type": "solar", "lat": 27.53, "lon": 71.91},
    {"hub": "fatehgarh", "region": "NRLDC", "type": "solar_wind", "lat": 26.92, "lon": 70.90},
    # WRLDC
    {"hub": "mumbai", "region": "WRLDC", "type": "demand", "lat": 19.08, "lon": 72.88},
    {"hub": "ahmedabad", "region": "WRLDC", "type": "demand", "lat": 23.02, "lon": 72.57},
    {"hub": "pune", "region": "WRLDC", "type": "demand", "lat": 18.52, "lon": 73.86},
    {"hub": "khavda_hybrid", "region": "WRLDC", "type": "solar_wind", "lat": 24.11, "lon": 69.35},
    {"hub": "rewa_solar", "region": "WRLDC", "type": "solar", "lat": 24.53, "lon": 81.41},
    # SRLDC
    {"hub": "bengaluru", "region": "SRLDC", "type": "demand", "lat": 12.97, "lon": 77.59},
    {"hub": "chennai", "region": "SRLDC", "type": "demand", "lat": 13.08, "lon": 80.27},
    {"hub": "hyderabad", "region": "SRLDC", "type": "demand", "lat": 17.39, "lon": 78.49},
    {"hub": "pavagada_solar", "region": "SRLDC", "type": "solar", "lat": 14.12, "lon": 77.27},
    {"hub": "muppandal_wind", "region": "SRLDC", "type": "wind", "lat": 8.25, "lon": 77.55},
    # ERLDC & NERLDC
    {"hub": "kolkata", "region": "ERLDC", "type": "demand", "lat": 22.57, "lon": 88.36},
    {"hub": "patna", "region": "ERLDC", "type": "demand", "lat": 25.59, "lon": 85.14},
    {"hub": "guwahati", "region": "NERLDC", "type": "demand", "lat": 26.14, "lon": 91.74},
]

DAILY_VARS = [
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "relative_humidity_2m_mean",
    "dew_point_2m_mean",
    "precipitation_sum",
    "shortwave_radiation_sum",
    "wind_speed_10m_mean",
    "wind_speed_10m_max",
    "wind_speed_100m_mean",
    "cloud_cover_mean",
]

FORECAST_VARS = [
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "shortwave_radiation_sum",
    "wind_speed_10m_mean",
    "wind_speed_10m_max",
    "cloud_cover_mean",
]

SEASONAL_VARS = [
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "shortwave_radiation_sum",
    "wind_speed_10m_mean",
    "relative_humidity_2m_mean",
]


def fetch_json(base_url: str, params: dict, retries: int = 3) -> list[dict] | dict:
    url = f"{base_url}?{urllib.parse.urlencode(params)}"
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "mcx-elec-research/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt < retries:
                time.sleep(3.0 * attempt)
    raise RuntimeError(f"Failed GET {base_url}: {last_err}")


def normalize_openmeteo_batch(payload, hubs: list[dict], run_date: str | None = None) -> pl.DataFrame:
    items = payload if isinstance(payload, list) else [payload]
    frames: list[pl.DataFrame] = []
    for meta, item in zip(hubs, items):
        daily = item.get("daily", {})
        if not daily or "time" not in daily:
            continue
        data: dict[str, list] = {
            "date": daily["time"],
            "hub": [meta["hub"]] * len(daily["time"]),
            "region": [meta["region"]] * len(daily["time"]),
            "hub_type": [meta["type"]] * len(daily["time"]),
            "lat": [meta["lat"]] * len(daily["time"]),
            "lon": [meta["lon"]] * len(daily["time"]),
        }
        if run_date is not None:
            data["run_date"] = [run_date] * len(daily["time"])
        for k, vals in daily.items():
            if k == "time":
                continue
            # Seasonal ensemble responses can return lists of floats or dicts; keep floats/mean
            if vals and isinstance(vals[0], (int, float, type(None))):
                data[k] = vals
        frames.append(pl.DataFrame(data))
    if not frames:
        return pl.DataFrame()
    df = pl.concat(frames, how="diagonal_relaxed").with_columns(
        pl.col("date").str.to_date("%Y-%m-%d")
    )
    if "run_date" in df.columns:
        df = df.with_columns(pl.col("run_date").str.to_date("%Y-%m-%d"))
    return df


def fetch_historical(start: str, end: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Save hub metadata
    pl.DataFrame(RLDC_HUBS).write_csv(out_dir / "rldc_hubs.csv")

    all_frames: list[pl.DataFrame] = []
    # Query in batches of 6 hubs to keep HTTP responses snappy
    for i in range(0, len(RLDC_HUBS), 6):
        batch = RLDC_HUBS[i : i + 6]
        params = {
            "latitude": ",".join(str(h["lat"]) for h in batch),
            "longitude": ",".join(str(h["lon"]) for h in batch),
            "start_date": start,
            "end_date": end,
            "daily": ",".join(DAILY_VARS),
            "timezone": "Asia/Kolkata",
        }
        payload = fetch_json("https://archive-api.open-meteo.com/v1/archive", params)
        df = normalize_openmeteo_batch(payload, batch)
        all_frames.append(df)
        print(f"[historical] batch {i // 6 + 1}/3: {df.height} rows", flush=True)
        time.sleep(0.5)

    full = pl.concat(all_frames, how="diagonal_relaxed").sort(["hub", "date"])
    # Add derived cooling/heating degree days (base 24C for Indian AC demand)
    if "temperature_2m_mean" in full.columns:
        full = full.with_columns(
            (pl.col("temperature_2m_mean") - 24.0).clip(lower_bound=0.0).alias("cdd_24"),
            (18.0 - pl.col("temperature_2m_mean")).clip(lower_bound=0.0).alias("hdd_18"),
        )
    full.write_csv(out_dir / "rldc_daily.csv")
    full.write_parquet(out_dir / "rldc_daily.parquet")
    print(f"Wrote {full.height} rows -> {out_dir / 'rldc_daily.parquet'}", flush=True)


def fetch_forecast(out_dir: Path, run_date: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    params = {
        "latitude": ",".join(str(h["lat"]) for h in RLDC_HUBS),
        "longitude": ",".join(str(h["lon"]) for h in RLDC_HUBS),
        "daily": ",".join(FORECAST_VARS),
        "forecast_days": 16,
        "timezone": "Asia/Kolkata",
    }
    payload = fetch_json("https://api.open-meteo.com/v1/forecast", params)
    df = normalize_openmeteo_batch(payload, RLDC_HUBS, run_date=run_date).sort(["hub", "date"])
    if "temperature_2m_mean" in df.columns:
        df = df.with_columns(
            (pl.col("temperature_2m_mean") - 24.0).clip(lower_bound=0.0).alias("cdd_24"),
        )
    df.write_csv(out_dir / f"rldc_16d_forecast_{run_date}.csv")
    df.write_parquet(out_dir / f"rldc_16d_forecast_{run_date}.parquet")
    df.write_parquet(out_dir / "rldc_16d_forecast_latest.parquet")
    print(f"Wrote {df.height} rows -> {out_dir / f'rldc_16d_forecast_{run_date}.parquet'}", flush=True)


def fetch_seasonal(out_dir: Path, run_date: str) -> None:
    """Fetch ECMWF SEAS5 daily seasonal forecast via Open-Meteo Seasonal API (no key)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    all_frames: list[pl.DataFrame] = []
    # Keep raw ensemble stats (mean, p10, p50, p90 across 51 SEAS5 members!)
    for i in range(0, len(RLDC_HUBS), 3):
        batch = RLDC_HUBS[i : i + 3]
        params = {
            "latitude": ",".join(str(h["lat"]) for h in batch),
            "longitude": ",".join(str(h["lon"]) for h in batch),
            "daily": ",".join(SEASONAL_VARS),
            "models": "ecmwf_seas5",
        }
        payload = fetch_json("https://seasonal-api.open-meteo.com/v1/seasonal", params)
        items = payload if isinstance(payload, list) else [payload]
        for meta, item in zip(batch, items):
            daily = item.get("daily", {})
            times = daily.get("time", [])
            if not times:
                continue
            cols: dict[str, list] = {
                "run_date": [run_date] * len(times),
                "date": times,
                "hub": [meta["hub"]] * len(times),
                "region": [meta["region"]] * len(times),
                "hub_type": [meta["type"]] * len(times),
                "lat": [meta["lat"]] * len(times),
                "lon": [meta["lon"]] * len(times),
            }
            # Group ensemble member keys like temperature_2m_mean_member01...member51
            grouped: dict[str, list[list[float]]] = {v: [] for v in SEASONAL_VARS}
            for k, vals in daily.items():
                if k == "time":
                    continue
                for v in SEASONAL_VARS:
                    if k == v or k.startswith(v + "_member"):
                        arr = [np.nan if x is None else float(x) for x in vals]
                        grouped[v].append(arr)
                        break
            for v, member_lists in grouped.items():
                if not member_lists:
                    continue
                mat = np.asarray(member_lists, dtype=np.float64)  # (n_members, n_days)
                with np.errstate(all="ignore"):
                    cols[f"{v}_mean"] = np.nanmean(mat, axis=0).tolist()
                    cols[f"{v}_p10"] = np.nanpercentile(mat, 10, axis=0).tolist()
                    cols[f"{v}_p50"] = np.nanpercentile(mat, 50, axis=0).tolist()
                    cols[f"{v}_p90"] = np.nanpercentile(mat, 90, axis=0).tolist()
            all_frames.append(pl.DataFrame(cols))
        print(f"[ecmwf_seas5] batch {i // 3 + 1}/6 done", flush=True)
        time.sleep(0.5)

    full = (
        pl.concat(all_frames, how="diagonal_relaxed")
        .with_columns(
            pl.col("run_date").str.to_date("%Y-%m-%d"),
            pl.col("date").str.to_date("%Y-%m-%d"),
        )
        .sort(["hub", "date"])
    )
    full.write_csv(out_dir / f"rldc_seas5_daily_{run_date}.csv")
    full.write_parquet(out_dir / f"rldc_seas5_daily_{run_date}.parquet")
    full.write_parquet(out_dir / "rldc_seas5_daily_latest.parquet")
    print(f"Wrote {full.height} rows -> {out_dir / f'rldc_seas5_daily_{run_date}.parquet'}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch RLDC hub weather via Open-Meteo")
    parser.add_argument("--mode", choices=["historical", "forecast", "seasonal", "all"], default="all")
    parser.add_argument("--hist-from", default="2022-04-01")
    parser.add_argument("--hist-to", default="2026-12-19")
    parser.add_argument("--run-date", default=dt.date.today().isoformat())
    args = parser.parse_args()

    if args.mode in ("historical", "all"):
        fetch_historical(args.hist_from, args.hist_to, WEATHER_DIR / "open_meteo_historical")
    if args.mode in ("forecast", "all"):
        fetch_forecast(WEATHER_DIR / "open_meteo_forecast", args.run_date)
    if args.mode in ("seasonal", "all"):
        fetch_seasonal(WEATHER_DIR / "ecmwf_seas5", args.run_date)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
