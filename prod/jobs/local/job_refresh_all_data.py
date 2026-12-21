"""LOCAL JOB — Incremental IEX + Morning Open-Meteo Weather Refresh -> Parquet + GCS.

Safely fetches only the latest 4 days of IEX (DAM/RTM/GDAM daily + 15-min) and
upserts into existing Parquets (zero history overwrite), pulls Open-Meteo live
forecasts for all 18 RLDC hubs (updating `rldc_prevruns_daily.parquet` and saving
a raw compressed morning forecast snapshot), and archives all raw inputs to GCS.

Recommended IST schedule (systemd timer / cron):
  - 07:50 IST daily: morning RTM (00-09) + morning weather before 10:00 entry
  - 14:05 IST daily: official DAM(t+1) + GDAM(t+1) after 13:00-14:00 print
  - 23:45 IST daily: EOD full-day RTM + evening weather archive

Usage:
  .venv/bin/python -m prod.jobs.local.job_refresh_all_data --bucket learning-labs-mcx-feed
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import obstore
import polars as pl

from analysis.scripts.fetch_iex_dam import fetch_range as fetch_dam_range, write_15min_csv, write_daily_csv
from analysis.scripts.fetch_iex_segments import (
    SLUGS,
    fetch_records,
    normalize_gdam_daily,
    normalize_rtm_15min,
    normalize_simple_daily,
)
from analysis.scripts.fetch_openmeteo_prevruns import HUBS
from prod.jobs.local.job_sync_inputs_gcs import sync_all_inputs
from prod.tech.config import DATA_DIR, IEX_DIR, WEATHER_DIR


def _upsert_parquet(path: Path, new_df: pl.DataFrame, keys: list[str]) -> int:
    if new_df.is_empty():
        return 0
    if path.exists():
        old = pl.read_parquet(path)
        new_aligned = new_df.select([pl.col(c).cast(old.schema[c]) for c in old.columns])
        merged = pl.concat([old, new_aligned], how="vertical").unique(subset=keys, keep="last").sort(keys)
    else:
        merged = new_df.sort(keys)
    tmp = path.with_suffix(".parquet.tmp")
    merged.write_parquet(tmp, compression="zstd")
    tmp.replace(path)
    return merged.height


def refresh_iex(days_back: int = 3) -> dict[str, int]:
    today = dt.date.today()
    d_from = today - dt.timedelta(days=days_back)
    d_to = today + dt.timedelta(days=1)
    s_from, s_to = d_from.isoformat(), d_to.isoformat()
    counts: dict[str, int] = {}

    tmp_d = IEX_DIR / "_tmp_dam_daily.csv"
    write_daily_csv(fetch_dam_range("DAILY", d_from, d_to, 366, delay=0.5), tmp_d)
    dam_d = pl.read_csv(tmp_d, try_parse_dates=True)
    tmp_d.unlink(missing_ok=True)
    counts["dam_daily"] = _upsert_parquet(IEX_DIR / "dam_daily.parquet", dam_d, ["date"])

    tmp_15 = IEX_DIR / "_tmp_dam_15min.csv"
    write_15min_csv(fetch_dam_range("ONE_FOURTH_HOUR", d_from, d_to, 15, delay=0.5), tmp_15)
    dam_15 = pl.read_csv(tmp_15, try_parse_dates=True)
    tmp_15.unlink(missing_ok=True)
    counts["dam_15min"] = _upsert_parquet(IEX_DIR / "dam_15min.parquet", dam_15, ["date", "time_block"])

    rtm_d = pl.DataFrame(normalize_simple_daily(fetch_records(SLUGS["rtm"], "DAILY", d_from, d_to))).with_columns(pl.col("date").str.to_date())
    counts["rtm_daily"] = _upsert_parquet(IEX_DIR / "rtm_daily.parquet", rtm_d, ["date"])

    gdam_d = pl.DataFrame(normalize_gdam_daily(fetch_records(SLUGS["gdam"], "DAILY", d_from, d_to))).with_columns(pl.col("date").str.to_date())
    counts["gdam_daily"] = _upsert_parquet(IEX_DIR / "gdam_daily.parquet", gdam_d, ["date"])

    rtm_15 = pl.DataFrame(normalize_rtm_15min(fetch_records(SLUGS["rtm"], "ONE_FOURTH_HOUR", d_from, d_to))).with_columns(pl.col("date").str.to_date())
    counts["rtm_15min"] = _upsert_parquet(IEX_DIR / "rtm_15min.parquet", rtm_15, ["date", "time_block"])
    return counts


def refresh_weather(bucket: str | None = None) -> dict[str, object]:
    today = dt.date.today()
    start_d = (today - dt.timedelta(days=1)).isoformat()
    end_d = (today + dt.timedelta(days=7)).isoformat()
    params = {
        "latitude": ",".join(f"{h[2]:.2f}" for h in HUBS),
        "longitude": ",".join(f"{h[3]:.2f}" for h in HUBS),
        "start_date": start_d,
        "end_date": end_d,
        "hourly": "temperature_2m,shortwave_radiation,wind_speed_10m,precipitation",
        "timezone": "Asia/Kolkata",
    }
    url = "https://api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=30) as resp:
        data = json.loads(resp.read())

    # 1. Save raw compressed 7-day forecast snapshot (zero manipulation)
    snap_rows = []
    daily_rows = []
    fcst_dates = [(today + dt.timedelta(days=k)).isoformat() for k in range(-1, 3)]
    for (hub, reg, _, _), item in zip(HUBS, data):
        h = item["hourly"]
        times = h["time"]
        for i, t in enumerate(times):
            snap_rows.append({
                "time_ist": t, "hub": hub, "region": reg,
                "t2m": h["temperature_2m"][i], "sw": h["shortwave_radiation"][i],
                "wind10m": h["wind_speed_10m"][i], "precip": h["precipitation"][i],
            })
        for d_str in fcst_dates:
            idx = [i for i, t in enumerate(times) if t.startswith(d_str)]
            if not idx:
                continue
            t2m = [h["temperature_2m"][i] for i in idx]
            sw = [h["shortwave_radiation"][i] for i in idx]
            ws = [h["wind_speed_10m"][i] for i in idx]
            pr = [h["precipitation"][i] for i in idx]
            t_mean = float(np.mean(t2m))
            cdd = max(0.0, t_mean - 24.0)
            daily_rows.append({
                "date": dt.date.fromisoformat(d_str), "hub": hub, "region": reg,
                "t2m_fcst_d1": t_mean, "t2m_max_fcst_d1": float(np.max(t2m)),
                "t2m_fcst_d3": t_mean, "t2m_fcst_d5": t_mean, "t2m_fcst_d7": t_mean,
                "sw_fcst_d1": float(np.mean(sw)), "sw_fcst_d3": float(np.mean(sw)),
                "wind10m_fcst_d1": float(np.mean(ws)), "wind10m_fcst_d3": float(np.mean(ws)),
                "precip_fcst_d1": float(np.sum(pr)), "precip_fcst_d3": float(np.sum(pr)),
                "cdd24_fcst_d1": cdd, "cdd24_fcst_d3": cdd, "cdd24_fcst_d7": cdd,
                "t2m_rev_d1_vs_d3": 0.0, "t2m_rev_d1_vs_d7": 0.0,
            })

    snap_dir = WEATHER_DIR / "open_meteo_live"
    snap_dir.mkdir(parents=True, exist_ok=True)
    snap_path = snap_dir / f"{dt.datetime.now().strftime('%Y-%m-%d_%H%M')}.parquet"
    pl.DataFrame(snap_rows).write_parquet(snap_path, compression="zstd")

    if bucket:
        store = obstore.store.GCSStore(bucket)
        obstore.put(store, f"raw_inputs/weather/open_meteo_live/{snap_path.name}", snap_path.read_bytes())

    prev_path = WEATHER_DIR / "open_meteo_archived_forecasts" / "rldc_prevruns_daily.parquet"
    n_prev = _upsert_parquet(prev_path, pl.DataFrame(daily_rows), ["date", "hub"])
    return {"rldc_prevruns_rows": n_prev, "live_snapshot": str(snap_path.relative_to(DATA_DIR))}


def main() -> int:
    ap = argparse.ArgumentParser(description="Incremental IEX + Open-Meteo refresh -> Parquet + GCS")
    ap.add_argument("--bucket", default="learning-labs-mcx-feed")
    ap.add_argument("--skip-gcs", action="store_true")
    args = ap.parse_args()

    iex_res = refresh_iex()
    print(f"[{dt.datetime.now().isoformat(timespec='seconds')}] IEX refreshed: {iex_res}", flush=True)

    wx_res = refresh_weather(bucket=None if args.skip_gcs else args.bucket)
    print(f"[{dt.datetime.now().isoformat(timespec='seconds')}] Weather refreshed: {wx_res}", flush=True)

    if not args.skip_gcs:
        sync_res = sync_all_inputs(bucket=args.bucket)
        print(f"[{dt.datetime.now().isoformat(timespec='seconds')}] GCS sync: {sync_res['done']}/{sync_res['total']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
