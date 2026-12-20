#!/usr/bin/env python3
"""Backfill NOAA CFSv2 archived monthly surface-flux forecasts from s3://noaa-cfs-pds.

Uses .idx byte-range HTTP Range requests to download ONLY the 8 power-market
surface records (~580 KB instead of ~5.3 MB per file = ~9x faster & smaller!).
Completely free, unsigned anonymous S3, strictly point-in-time (zero look-ahead).

Records extracted:
  TMP:2 m above ground, TMAX:2 m above ground, TMIN:2 m above ground,
  SPFH:2 m above ground, PRATE:surface, DSWRF:surface,
  UGRD:10 m above ground, VGRD:10 m above ground, TCDC:entire atmosphere

Saves sliced .grb2 + .idx + manifest JSON into:
  data/weather/noaa_cfsv2/backfill/YYYY_MM/
"""

from __future__ import annotations

import argparse
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = "https://noaa-cfs-pds.s3.amazonaws.com"
OUT_ROOT = Path(__file__).resolve().parent.parent / "data" / "weather" / "noaa_cfsv2" / "backfill"

KEEP_PATTERNS = (
    ":TMP:2 m above ground:",
    ":TMAX:2 m above ground:",
    ":TMIN:2 m above ground:",
    ":SPFH:2 m above ground:",
    ":PRATE:surface:",
    ":DSWRF:surface:",
    ":UGRD:10 m above ground:",
    ":VGRD:10 m above ground:",
    ":TCDC:entire atmosphere",
)


def http_get(url: str, byte_range: tuple[int, int] | None = None, timeout: int = 45, retries: int = 3) -> bytes:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            headers = {"User-Agent": "mcx-elec-research/1.0"}
            if byte_range is not None:
                start, end = byte_range
                headers["Range"] = f"bytes={start}-{end}" if end is not None else f"bytes={start}-"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise
            last_err = exc
        except Exception as exc:  # noqa: BLE001
            last_err = exc
        if attempt < retries:
            time.sleep(1.5 * attempt)
    raise RuntimeError(f"GET {url} failed: {last_err}")


def list_monthly_keys(init_ymd: str, cycle: str = "00", daily_mean: bool = False) -> list[str]:
    prefix = f"cfs.{init_ymd}/{cycle}/monthly_grib_01/"
    url = f"{BASE}/?list-type=2&delimiter=/&prefix={prefix}"
    xml = http_get(url, timeout=30).decode("utf-8", errors="replace")
    suffix = ".avrg.grib.grb2" if daily_mean else f".avrg.grib.{cycle}Z.grb2"
    keys = [
        k
        for k in re.findall(r"<Key>([^<]+)</Key>", xml)
        if f"flxf.01.{init_ymd}{cycle}." in k
        and k.endswith(suffix)
    ]
    return sorted(keys)


def parse_ranges(idx_text: str) -> list[tuple[int, int | None, str]]:
    lines = [ln.strip() for ln in idx_text.splitlines() if ln.strip()]
    entries: list[tuple[int, str]] = []
    for ln in lines:
        parts = ln.split(":")
        if len(parts) < 5:
            continue
        entries.append((int(parts[1]), ln))

    ranges: list[tuple[int, int | None, str]] = []
    seen_starts: set[int] = set()
    for i, (offset, line) in enumerate(entries):
        if not any(pat in line for pat in KEEP_PATTERNS):
            continue
        if offset in seen_starts:
            continue
        seen_starts.add(offset)
        # Find next distinct byte offset (handles multi-message UGRD/VGRD sharing an offset)
        end_offset: int | None = None
        for j in range(i + 1, len(entries)):
            if entries[j][0] > offset:
                end_offset = entries[j][0] - 1
                break
        ranges.append((offset, end_offset, line))
    return ranges


def iter_months(from_ym: str, to_ym: str) -> list[tuple[int, int]]:
    sy, sm = map(int, from_ym.split("-"))
    ey, em = map(int, to_ym.split("-"))
    out = []
    y, m = sy, sm
    while (y, m) <= (ey, em):
        out.append((y, m))
        m += 1
        if m == 13:
            m = 1
            y += 1
    return out


def fetch_slice(init_ymd: str, cycle: str, max_leads: int, delay: float, daily_mean: bool = False) -> tuple[int, int, int]:
    out_root = (OUT_ROOT.parent / "backfill_24h") if daily_mean else OUT_ROOT
    ym_dir = out_root / f"{init_ymd[:4]}_{init_ymd[4:6]}"
    ym_dir.mkdir(parents=True, exist_ok=True)
    keys = list_monthly_keys(init_ymd, cycle, daily_mean=daily_mean)
    if not keys:
        return 0, 0, 0
    if max_leads > 0:
        keys = keys[:max_leads]
    dl = 0
    skip = 0
    total_bytes = 0
    for key in keys:
        fname = Path(key).name.replace(".grb2", ".india_vars.grb2")
        out_path = ym_dir / fname
        if out_path.exists() and out_path.stat().st_size > 10_000:
            skip += 1
            continue
        idx_bytes = http_get(f"{BASE}/{key}.idx", timeout=30)
        idx_text = idx_bytes.decode("utf-8", errors="replace")
        ranges = parse_ranges(idx_text)
        chunks = [http_get(f"{BASE}/{key}", byte_range=(s, e), timeout=45) for s, e, _ in ranges]
        blob = b"".join(chunks)
        out_path.write_bytes(blob)
        (ym_dir / f"{fname}.idx").write_bytes(
            ("\n".join(line for _, _, line in ranges) + "\n").encode("utf-8")
        )
        dl += 1
        total_bytes += len(blob)
        if delay > 0:
            time.sleep(delay)
    return dl, skip, total_bytes


def main() -> int:
    parser = argparse.ArgumentParser(description="Backfill NOAA CFSv2 archived monthly forecasts (byte-range subset)")
    parser.add_argument("--from-ym", required=True, help="Start init month YYYY-MM")
    parser.add_argument("--to-ym", required=True, help="End init month YYYY-MM")
    parser.add_argument("--day", type=int, default=1, help="Day of month to pull (default: 1)")
    parser.add_argument("--cycle", default="00", help="Init cycle UTC (default: 00)")
    parser.add_argument("--max-leads", type=int, default=5, help="Max target lead months M+0..M+k-1 (default: 5)")
    parser.add_argument("--delay", type=float, default=0.05)
    parser.add_argument("--daily-mean", action="store_true", help="Fetch 24h mean .avrg.grib.grb2 into backfill_24h/")
    args = parser.parse_args()

    months = iter_months(args.from_ym, args.to_ym)
    tot_dl = tot_skip = tot_b = 0
    for i, (y, m) in enumerate(months, 1):
        # Use day 01 (or fallback to day 02 if 01 missing on S3)
        used_day = None
        for d in (args.day, args.day + 1, args.day + 2):
            ymd = f"{y:04d}{m:02d}{d:02d}"
            try:
                dl, sk, nb = fetch_slice(ymd, args.cycle, args.max_leads, args.delay, daily_mean=args.daily_mean)
                if dl + sk > 0:
                    used_day = ymd
                    tot_dl += dl
                    tot_skip += sk
                    tot_b += nb
                    print(
                        f"[{i}/{len(months)}] {ymd} {args.cycle}Z: dl={dl} skip={sk} ({nb/1024:.0f} KB)",
                        flush=True,
                    )
                    break
            except urllib.error.HTTPError:
                continue
        if used_day is None:
            print(f"[{i}/{len(months)}] {y:04d}-{m:02d}: no monthly_grib_01 found", flush=True)

    print(
        f"DONE {args.from_ym}..{args.to_ym}: downloaded={tot_dl}, skipped={tot_skip}, "
        f"total={tot_b/(1024*1024):.2f} MB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
