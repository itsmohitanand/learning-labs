#!/usr/bin/env python3
"""Extract 18 India RLDC hubs from Google WeatherNext 3 Zarr v3 (zero-cost stats bucket).

Pure zarr + obstore + google-auth + numpy + polars (NO xarray, NO pandas).
Reads ONLY the byte-range inner chunks covering our 18 RLDC hubs from:
  gs://weathernext_3_0_0_statistics/zarr/predictions.zarr
(Requester Pays OFF.)

Usage:
  .venv/bin/python scripts/fetch_weathernext3.py --n-inits 4
  .venv/bin/python scripts/fetch_weathernext3.py --init-start 2026-12-01 --init-end 2026-12-20
"""

from __future__ import annotations

import argparse
import datetime as dt
import time
from pathlib import Path

import numpy as np
import obstore.store
import polars as pl
import zarr
from zarr.storage import ObjectStore

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "weather" / "weathernext3"
BUCKET = "weathernext_3_0_0_statistics"
PREFIX = "zarr/predictions.zarr"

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

VARS_0P05 = [
    "station_head_temperature_2m_mean",
    "station_head_temperature_2m_p10",
    "station_head_temperature_2m_p50",
    "station_head_temperature_2m_p90",
    "station_head_dewpoint_temperature_2m_mean",
    "station_head_dewpoint_temperature_2m_p50",
]

VARS_0P1 = [
    "temperature_2m_mean",
    "temperature_2m_p10",
    "temperature_2m_p50",
    "temperature_2m_p90",
    "wind_speed_100m_mean",
    "wind_speed_100m_p10",
    "wind_speed_100m_p50",
    "wind_speed_100m_p90",
    "surface_solar_radiation_downwards_1hr_mean",
    "surface_solar_radiation_downwards_1hr_p50",
    "total_sky_direct_solar_radiation_at_surface_1hr_mean",
    "total_precipitation_1hr_mean",
    "total_precipitation_1hr_p50",
    "total_precipitation_1hr_p90",
    "total_cloud_cover_mean",
]


def make_gcs_store() -> ObjectStore:
    gcs = obstore.store.GCSStore(bucket=BUCKET, prefix=PREFIX)
    return ObjectStore(gcs, read_only=True)


def decode_init_times(arr: zarr.Array) -> np.ndarray:
    raw = np.asarray(arr[:])
    units = arr.attrs.get("units", "seconds since 1970-01-01")
    # Parse e.g. "hours since 2024-01-01" or "nanoseconds since 1970-01-01"
    if np.issubdtype(raw.dtype, np.datetime64):
        return raw.astype("datetime64[s]")
    parts = str(units).split(" since ")
    unit_word = parts[0].strip().lower()
    base = np.datetime64(parts[1].strip().replace("T", " ").rstrip("Z"), "s")
    scale = {
        "nanoseconds": np.timedelta64(1, "ns"),
        "microseconds": np.timedelta64(1, "us"),
        "milliseconds": np.timedelta64(1, "ms"),
        "seconds": np.timedelta64(1, "s"),
        "minutes": np.timedelta64(1, "m"),
        "hours": np.timedelta64(1, "h"),
        "days": np.timedelta64(1, "D"),
    }.get(unit_word, np.timedelta64(1, "s"))
    return (base + raw.astype(np.int64) * scale).astype("datetime64[s]")


def decode_lead_hours(arr: zarr.Array) -> np.ndarray:
    raw = np.asarray(arr[:])
    if np.issubdtype(raw.dtype, np.timedelta64):
        return (raw / np.timedelta64(1, "h")).astype(np.int32)
    units = str(arr.attrs.get("units", "hours")).lower()
    if "nano" in units:
        return (raw / 3.6e12).astype(np.int32)
    if "second" in units:
        return (raw / 3600.0).astype(np.int32)
    return raw.astype(np.int32)


def extract_group(
    store: ObjectStore,
    group_name: str,
    var_names: list[str],
    init_start: str | None,
    init_end: str | None,
    n_inits: int | None,
    only_6hr: bool,
    max_lead_hours: int,
) -> pl.DataFrame:
    grp = zarr.open_group(store=store, path=group_name, mode="r")
    init_times = decode_init_times(grp["init_time"])
    lead_hours = decode_lead_hours(grp["lead_time"])
    lats = np.asarray(grp["lat"][:], dtype=np.float64)
    lons = np.asarray(grp["lon"][:], dtype=np.float64)
    is_proc = np.asarray(grp["is_processed"][:], dtype=bool)
    max_lh_arr = np.asarray(grp["max_lead_hours"][:]) if "max_lead_hours" in grp else None

    print(
        f"[{group_name}] total inits={len(init_times)}, processed={int(is_proc.sum())}, "
        f"leads={len(lead_hours)} ({lead_hours[0]}..{lead_hours[-1]}h), "
        f"grid=({len(lats)}x{len(lons)}), lon=[{lons.min():.2f},{lons.max():.2f}]",
        flush=True,
    )

    # Filter processed init times
    mask = is_proc.copy()
    if only_6hr:
        hours = (init_times.astype("datetime64[h]") - init_times.astype("datetime64[D]")).astype(int)
        mask &= np.isin(hours, [0, 6, 12, 18])
        if max_lh_arr is not None:
            mask &= max_lh_arr >= 240
    if init_start:
        mask &= init_times >= np.datetime64(init_start, "s")
    if init_end:
        mask &= init_times <= np.datetime64(init_end + "T23:59:59", "s")
    idxs = np.nonzero(mask)[0]
    if n_inits is not None and len(idxs) > n_inits:
        idxs = idxs[-n_inits:]
    if len(idxs) == 0:
        raise RuntimeError(f"No processed init_times match filter in {group_name}")

    lead_idx = np.nonzero(lead_hours <= max_lead_hours)[0]
    print(
        f"[{group_name}] extracting {len(idxs)} inits: "
        f"{init_times[idxs[0]]} -> {init_times[idxs[-1]]}, {len(lead_idx)} lead steps",
        flush=True,
    )

    # Map each hub to nearest grid index (handle 0..360 or -180..180 lon)
    hub_lat_idx = []
    hub_lon_idx = []
    for _, _, hlat, hlon in HUBS:
        li = int(np.argmin(np.abs(lats - hlat)))
        target_lon = hlon if lons.min() >= 0 else hlon
        if lons.min() >= 0 and target_lon < 0:
            target_lon += 360.0
        lo = int(np.argmin(np.abs(lons - target_lon)))
        hub_lat_idx.append(li)
        hub_lon_idx.append(lo)

    # Group hubs by unique (chunk_lat, chunk_lon) inner chunk (45x45) so we read
    # ONLY the ~16 chunks containing our 18 hubs instead of the ~100-chunk India bbox!
    unique_chunks: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for hi, (li, lo) in enumerate(zip(hub_lat_idx, hub_lon_idx)):
        key = (li // 45, lo // 45)
        unique_chunks.setdefault(key, []).append((hi, li, lo))
    print(
        f"[{group_name}] 18 hubs map to {len(unique_chunks)} unique 45x45 inner chunks "
        f"(vs bbox {(max(hub_lat_idx)-min(hub_lat_idx))//45+1}x{(max(hub_lon_idx)-min(hub_lon_idx))//45+1})",
        flush=True,
    )

    available = [v for v in var_names if v in grp]
    print(f"[{group_name}] variables ({len(available)}): {available}", flush=True)

    # Contiguous lead slice (0..n_l) is fastest for Zarr v3 sharded reads
    lead_end = int(lead_idx[-1]) + 1
    n_h = len(HUBS)
    n_l = lead_end

    def fetch_one_var(it: int, v: str) -> tuple[str, np.ndarray]:
        arr = grp[v]
        out = np.empty((n_h, n_l), dtype=np.float32)
        for (_, _), members in unique_chunks.items():
            lis = [m[1] for m in members]
            los = [m[2] for m in members]
            r0, r1 = min(lis), max(lis) + 1
            c0, c1 = min(los), max(los) + 1
            # Single inner-chunk byte-range read across all lead shards (1..lead_end)
            block = np.asarray(arr[int(it), 0:lead_end, r0:r1, c0:c1], dtype=np.float32)
            for hi, li, lo in members:
                out[hi, :] = block[:, li - r0, lo - c0]
        return v, out.reshape(-1)

    chunks_out: list[pl.DataFrame] = []
    t0 = time.time()
    for pos, it in enumerate(idxs, 1):
        data: dict[str, object] = {
            "init_time": np.repeat(str(init_times[it]), n_h * n_l),
            "lead_hour": np.tile(lead_hours[:n_l], n_h),
            "hub": np.repeat([h[0] for h in HUBS], n_l),
            "region": np.repeat([h[1] for h in HUBS], n_l),
        }
        for vi, v in enumerate(available, 1):
            tv = time.time()
            _, flat = fetch_one_var(int(it), v)
            data[v] = flat
            print(
                f"  [{group_name}] init {pos}/{len(idxs)} var {vi}/{len(available)} "
                f"{v} ({time.time() - tv:.1f}s)",
                flush=True,
            )
        chunks_out.append(pl.DataFrame(data))
        print(
            f"  [{group_name}] init {pos}/{len(idxs)} DONE ({init_times[it]}) "
            f"total={time.time() - t0:.1f}s",
            flush=True,
        )

    return pl.concat(chunks_out)


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract 18 India RLDC hubs from WeatherNext 3")
    parser.add_argument("--group", choices=["res_0p05", "res_0p1", "both"], default="both")
    parser.add_argument("--init-start", default=None)
    parser.add_argument("--init-end", default=None)
    parser.add_argument("--n-inits", type=int, default=4, help="Latest N processed synoptic inits")
    parser.add_argument("--all-inits", action="store_true", help="Include interim 48h hourly inits")
    parser.add_argument("--max-lead-hours", type=int, default=360)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "hub": [h[0] for h in HUBS],
            "region": [h[1] for h in HUBS],
            "lat": [h[2] for h in HUBS],
            "lon": [h[3] for h in HUBS],
        }
    ).write_csv(OUT_DIR / "rldc_hubs.csv")

    store = make_gcs_store()
    groups = ["res_0p05", "res_0p1"] if args.group == "both" else [args.group]
    for g in groups:
        vlist = VARS_0P05 if g == "res_0p05" else VARS_0P1
        df = extract_group(
            store=store,
            group_name=g,
            var_names=vlist,
            init_start=args.init_start,
            init_end=args.init_end,
            n_inits=None if (args.init_start and args.init_end and args.n_inits == 0) else args.n_inits,
            only_6hr=not args.all_inits,
            max_lead_hours=args.max_lead_hours,
        )
        out_pq = OUT_DIR / f"wn3_{g}_latest.parquet"
        df.write_parquet(out_pq)
        print(f"Wrote {df.height} rows -> {out_pq}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
