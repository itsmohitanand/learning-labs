"""Fetch hourly Open-Meteo previous-runs forecasts (day-1 and day-2 leads) for 11 solar/wind/load hubs, 2024 onward.

Why: the archived daily file only has day-1 and day-3 leads. For hour h of day t+1, the day-1 value comes from the
run issued ~24 h earlier, i.e. after 09:30 IST on day t for most of t+1. Day-2 values come from runs issued before
09:30 on t, so day-1 vs day-2 shows how much of a "fresh weather" effect is really available at the 09:30 entry.

Saves one parquet per quarter (resumable) and a combined file:
  data/weather/open_meteo_archived_forecasts/chunks_d1d2/<start>_<end>.parquet
  data/weather/open_meteo_archived_forecasts/prevruns_d1d2_hourly_11hubs.parquet

  uv run python -m analysis.scripts.fetch_openmeteo_d1d2_hourly
"""

from __future__ import annotations

import datetime as dt
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import polars as pl

from prod.tech.scrapers.fetch_openmeteo_prevruns import BASE_URL, HUBS

KEEP = {"fatehgarh", "bhadla_solar", "khavda_hybrid", "pavagada_solar", "hyderabad", "chennai",
        "delhi", "lucknow", "patna", "pune", "mumbai"}
VARS = [f"{v}_previous_day{k}" for v in ("shortwave_radiation", "precipitation", "temperature_2m", "wind_speed_10m") for k in (1, 2)]
OUT_DIR = Path("data/weather/open_meteo_archived_forecasts")
CHUNKS = OUT_DIR / "chunks_d1d2"
OUT = OUT_DIR / "prevruns_d1d2_hourly_11hubs.parquet"


def quarter_end(d: dt.date) -> dt.date:
    m = (d.month - 1) // 3 * 3 + 3
    return (dt.date(d.year + m // 12, m % 12 + 1, 1)) - dt.timedelta(days=1)


def fetch(batch: list[tuple], start: dt.date, end: dt.date) -> list[pl.DataFrame]:
    p = {"latitude": ",".join(str(h[2]) for h in batch), "longitude": ",".join(str(h[3]) for h in batch),
         "start_date": start.isoformat(), "end_date": end.isoformat(), "hourly": ",".join(VARS), "timezone": "Asia/Kolkata"}
    url = f"{BASE_URL}?{urllib.parse.urlencode(p)}"
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "mcx-elec-research/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                pay = json.loads(r.read())
            break
        except Exception as ex:  # noqa: BLE001
            print(f"retry {start} ({ex})", flush=True)
            time.sleep(30 * (attempt + 1))
    else:
        raise SystemExit(f"failed {start}..{end}")
    out = []
    for (hub, _, _, _), item in zip(batch, pay if isinstance(pay, list) else [pay]):
        h = item["hourly"]
        out.append(pl.DataFrame({"time": h["time"], "hub": [hub] * len(h["time"]),
                                 **{v: [None if x is None else float(x) for x in h[v]] for v in VARS}}))
    return out


def main(start: dt.date = dt.date(2024, 1, 1), end: dt.date | None = None) -> None:
    end = end or dt.date.today() - dt.timedelta(days=1)
    CHUNKS.mkdir(parents=True, exist_ok=True)
    hubs = [h for h in HUBS if h[0] in KEEP]
    s = start
    while s <= end:
        e = min(quarter_end(s), end)
        cf = CHUNKS / f"{s}_{e}.parquet"
        if cf.exists():
            print(f"skip {s}", flush=True)
        else:
            frames = fetch(hubs[:6], s, e)
            time.sleep(3)
            frames += fetch(hubs[6:], s, e)
            pl.concat(frames).write_parquet(cf)
            print(f"ok {s}..{e}", flush=True)
            time.sleep(3)
        s = e + dt.timedelta(days=1)
    pl.concat([pl.read_parquet(f) for f in sorted(CHUNKS.glob("*.parquet"))]).unique(["time", "hub"]).write_parquet(OUT)
    print(f"done {OUT}", flush=True)


if __name__ == "__main__":
    main()
