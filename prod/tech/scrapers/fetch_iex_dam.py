#!/usr/bin/env python3
"""Fetch IEX India Day-Ahead Market (DAM) data from iexindia.com Market Snapshot.

Uses only the Python standard library. Parses the server-rendered Next.js RSC
`reportData.records` payload returned by:
  https://www.iexindia.com/market-data/day-ahead-market/market-snapshot
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Iterable

BASE_URL = "https://www.iexindia.com/market-data/day-ahead-market/market-snapshot"
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)

NEXT_F_RE = re.compile(r'self\.__next_f\.push\(\[1,"(.*?)"\]\)', re.S)


def parse_iso_date(s: str) -> dt.date:
    return dt.date.fromisoformat(s)


def fmt_iex_date(d: dt.date) -> str:
    return d.strftime("%d-%m-%Y")


def parse_iex_date(s: str) -> dt.date:
    return dt.datetime.strptime(s.strip(), "%d-%m-%Y").date()


def iter_date_chunks(
    start: dt.date, end: dt.date, max_days: int
) -> Iterable[tuple[dt.date, dt.date]]:
    cur = start
    step = dt.timedelta(days=max_days - 1)
    while cur <= end:
        chunk_end = min(cur + step, end)
        yield cur, chunk_end
        cur = chunk_end + dt.timedelta(days=1)


def fetch_html(interval: str, start: dt.date, end: dt.date, timeout: int = 30) -> str:
    params = {
        "interval": interval,
        "dp": "SELECT_RANGE",
        "showGraph": "false",
        "fromDate": fmt_iex_date(start),
        "toDate": fmt_iex_date(end),
    }
    url = f"{BASE_URL}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def extract_report_records(html: str) -> list[dict]:
    full_rsc_parts: list[str] = []
    for raw in NEXT_F_RE.findall(html):
        try:
            full_rsc_parts.append(json.loads(f'"{raw}"'))
        except json.JSONDecodeError:
            continue
    full_rsc = "".join(full_rsc_parts)
    marker = '"reportData":'
    idx = full_rsc.find(marker)
    if idx == -1:
        raise RuntimeError(
            "Could not find 'reportData' in IEX response HTML "
            f"(page length={len(html)}, rsc length={len(full_rsc)})."
        )
    decoder = json.JSONDecoder()
    obj, _ = decoder.raw_decode(full_rsc, idx + len(marker))
    if not isinstance(obj, dict) or "records" not in obj:
        raise RuntimeError(f"Unexpected reportData structure: {type(obj).__name__}")
    records = obj["records"]
    if not isinstance(records, list):
        raise RuntimeError(f"Unexpected reportData.records type: {type(records).__name__}")
    return records


def fetch_range(
    interval: str,
    start: dt.date,
    end: dt.date,
    chunk_days: int,
    delay: float,
    retries: int = 3,
) -> list[dict]:
    all_records: list[dict] = []
    chunks = list(iter_date_chunks(start, end, chunk_days))
    for i, (c_start, c_end) in enumerate(chunks, start=1):
        last_err: Exception | None = None
        for attempt in range(1, retries + 1):
            try:
                html = fetch_html(interval, c_start, c_end)
                records = extract_report_records(html)
                print(
                    f"[{interval}] ({i}/{len(chunks)}) {c_start} -> {c_end}: "
                    f"{len(records)} records",
                    flush=True,
                )
                all_records.extend(records)
                last_err = None
                break
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                print(
                    f"[{interval}] ({i}/{len(chunks)}) {c_start} -> {c_end} "
                    f"attempt {attempt}/{retries} failed: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                if attempt < retries:
                    time.sleep(2.0 * attempt)
        if last_err is not None:
            raise RuntimeError(
                f"Failed to fetch {interval} {c_start} -> {c_end}: {last_err}"
            ) from last_err
        if i < len(chunks) and delay > 0:
            time.sleep(delay)
    return all_records


def write_daily_csv(records: list[dict], out_path: Path) -> int:
    by_date: dict[str, dict] = {}
    for r in records:
        iso = parse_iex_date(r["date"]).isoformat()
        by_date[iso] = {
            "date": iso,
            "purchase_bid_mwh": r.get("purchase_bid", ""),
            "sell_bid_mwh": r.get("sell_bid", ""),
            "mcv_mwh": r.get("mcv", ""),
            "final_scheduled_volume_mwh": r.get("final_scheduled_volume", ""),
            "mcp_rs_mwh": r.get("mcp", ""),
            "weighted_mcp_rs_mwh": r.get("total_weighted_mcp", ""),
        }
    rows = [by_date[k] for k in sorted(by_date)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "date",
        "purchase_bid_mwh",
        "sell_bid_mwh",
        "mcv_mwh",
        "final_scheduled_volume_mwh",
        "mcp_rs_mwh",
        "weighted_mcp_rs_mwh",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def write_15min_csv(records: list[dict], out_path: Path) -> int:
    by_key: dict[tuple[str, str], dict] = {}
    for r in records:
        iso = parse_iex_date(r["date"]).isoformat()
        period = r.get("period", "").strip()
        by_key[(iso, period)] = {
            "date": iso,
            "time_block": period,
            "purchase_bid_mw": r.get("purchase_bid", ""),
            "sell_bid_mw": r.get("sell_bid", ""),
            "mcv_mw": r.get("mcv", ""),
            "final_scheduled_volume_mw": r.get("final_scheduled_volume", ""),
            "mcp_rs_mwh": r.get("mcp", ""),
            "congestion": r.get("congestion", ""),
        }
    rows = [by_key[k] for k in sorted(by_key)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "date",
        "time_block",
        "purchase_bid_mw",
        "sell_bid_mw",
        "mcv_mw",
        "final_scheduled_volume_mw",
        "mcp_rs_mwh",
        "congestion",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch IEX DAM data from iexindia.com")
    parser.add_argument(
        "--mode",
        choices=["daily", "15min", "all"],
        default="all",
        help="Which interval(s) to fetch (default: all)",
    )
    parser.add_argument(
        "--daily-from",
        type=parse_iso_date,
        default=dt.date(2022, 4, 1),
        help="Start date for daily DAM (YYYY-MM-DD, default: 2022-04-01)",
    )
    parser.add_argument(
        "--intraday-from",
        type=parse_iso_date,
        default=dt.date(2025, 7, 1),
        help="Start date for 15-min DAM (YYYY-MM-DD, default: 2025-07-01)",
    )
    parser.add_argument(
        "--to-date",
        type=parse_iso_date,
        default=dt.date.today(),
        help="End date (YYYY-MM-DD, default: today)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/iex"),
        help="Output directory (default: data/iex)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.0,
        help="Seconds to sleep between requests (default: 1.0)",
    )
    args = parser.parse_args()

    if args.mode in ("daily", "all"):
        daily_records = fetch_range(
            interval="DAILY",
            start=args.daily_from,
            end=args.to_date,
            chunk_days=366,
            delay=args.delay,
        )
        out = args.out_dir / "dam_daily.csv"
        n = write_daily_csv(daily_records, out)
        print(f"Wrote {n} unique daily rows to {out}", flush=True)

    if args.mode in ("15min", "all"):
        intraday_records = fetch_range(
            interval="ONE_FOURTH_HOUR",
            start=args.intraday_from,
            end=args.to_date,
            chunk_days=15,
            delay=args.delay,
        )
        out = args.out_dir / "dam_15min.csv"
        n = write_15min_csv(intraday_records, out)
        print(f"Wrote {n} unique 15-min rows to {out}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
