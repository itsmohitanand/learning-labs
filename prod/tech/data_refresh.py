"""Incremental & full IEX + Open-Meteo data refresh -> Parquet + GCS."""

from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import obstore
import polars as pl

from prod.tech.config import DATA_DIR, IEX_DIR, REPO_ROOT, WEATHER_DIR
from prod.tech.gcs_sync import sync_all_inputs
from prod.tech.scrapers.fetch_iex_dam import fetch_range as fetch_dam_range, write_15min_csv, write_daily_csv
from prod.tech.scrapers.fetch_iex_segments import (
    SLUGS,
    fetch_records,
    normalize_gdam_daily,
    normalize_rtm_15min,
    normalize_simple_daily,
)
from prod.tech.scrapers.fetch_openmeteo_prevruns import HUBS

SCRAPERS_DIR = Path(__file__).resolve().parent / "scrapers"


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
    """Incrementally fetch latest IEX DAM/RTM/GDAM daily + 15-min and upsert into Parquets."""
    today = dt.date.today()
    d_from = today - dt.timedelta(days=days_back)
    d_to = today + dt.timedelta(days=1)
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
    """Pull Open-Meteo live forecasts for all 18 RLDC hubs and upsert rldc_prevruns_daily.parquet."""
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


def refresh_all_data(bucket: str = "learning-labs-mcx-feed", skip_gcs: bool = False) -> dict:
    """Run incremental IEX + weather refresh and optionally sync raw inputs to GCS."""
    iex_res = refresh_iex()
    print(f"[{dt.datetime.now().isoformat(timespec='seconds')}] IEX refreshed: {iex_res}", flush=True)

    wx_res = refresh_weather(bucket=None if skip_gcs else bucket)
    print(f"[{dt.datetime.now().isoformat(timespec='seconds')}] Weather refreshed: {wx_res}", flush=True)

    sync_res = None
    if not skip_gcs:
        sync_res = sync_all_inputs(bucket=bucket)
        print(f"[{dt.datetime.now().isoformat(timespec='seconds')}] GCS sync: {sync_res['done']}/{sync_res['total']}", flush=True)
    return {"iex": iex_res, "weather": wx_res, "gcs": sync_res}


def download_training_data(
    only: str = "all",
    daily_from: str = "2022-04-01",
    intraday_from: str = "2022-04-01",
    to_date: str | None = None,
    dry_run: bool = False,
) -> int:
    """Run full/historical scrapers under prod.tech.scrapers for training datasets."""
    to_d = to_date or dt.date.today().isoformat()
    py = sys.executable

    def _run(cmd: list[str]) -> int:
        print(f"  $ {' '.join(cmd)}", flush=True)
        if dry_run:
            return 0
        return subprocess.run(cmd, cwd=str(REPO_ROOT), check=False).returncode

    rc = 0
    if only in ("all", "iex"):
        print("[1/2] Refreshing IEX DAM (daily + 15-min)...", flush=True)
        rc |= _run([
            py, str(SCRAPERS_DIR / "fetch_iex_dam.py"),
            "--mode", "all",
            "--daily-from", daily_from,
            "--intraday-from", intraday_from,
            "--to-date", to_d,
            "--out-dir", str(IEX_DIR),
            "--delay", "1.0",
        ])
        print("[2/2] Refreshing IEX RTM (daily + 15-min) & GDAM...", flush=True)
        rc |= _run([
            py, str(SCRAPERS_DIR / "fetch_iex_segments.py"),
            "--segments", "rtm", "gdam", "rtm_15min",
            "--daily-from", daily_from,
            "--intraday-from", intraday_from,
            "--to-date", to_d,
            "--out-dir", str(IEX_DIR),
            "--delay", "0.5",
        ])

    if only in ("all", "weather"):
        print("[weather] Refreshing Open-Meteo previous-runs forecasts...", flush=True)
        wx_script = SCRAPERS_DIR / "fetch_openmeteo_prevruns.py"
        if wx_script.exists():
            rc |= _run([py, str(wx_script)])
        else:
            print(f"  Missing {wx_script}", flush=True)
            rc = 1

    return 0 if rc == 0 else 1
