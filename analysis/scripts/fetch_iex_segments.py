#!/usr/bin/env python3
"""Fetch complementary IEX market segments (RTM, GDAM, HPDAM) from iexindia.com.

Saves CSV + Parquet files into data/iex/. Uses stdlib for HTTP/parsing and
Polars for Parquet export (no pandas).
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

import polars as pl

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)
NEXT_F_RE = re.compile(r'self\.__next_f\.push\(\[1,"(.*?)"\]\)', re.S)

SLUGS = {
    "rtm": "real-time-market",
    "gdam": "green-day-ahead-market",
    "hpdam": "high-price-day-ahead-market",
}


def fmt_iex_date(d: dt.date) -> str:
    return d.strftime("%d-%m-%Y")


def parse_iex_date(s: str) -> dt.date:
    return dt.datetime.strptime(s.strip(), "%d-%m-%Y").date()


def iter_chunks(start: dt.date, end: dt.date, max_days: int) -> Iterable[tuple[dt.date, dt.date]]:
    cur = start
    step = dt.timedelta(days=max_days - 1)
    while cur <= end:
        c_end = min(cur + step, end)
        yield cur, c_end
        cur = c_end + dt.timedelta(days=1)


def fetch_records(slug: str, interval: str, start: dt.date, end: dt.date, retries: int = 3) -> list[dict]:
    base = f"https://www.iexindia.com/market-data/{slug}/market-snapshot"
    params = {
        "interval": interval,
        "dp": "SELECT_RANGE",
        "showGraph": "false",
        "fromDate": fmt_iex_date(start),
        "toDate": fmt_iex_date(end),
    }
    url = f"{base}?{urllib.parse.urlencode(params)}"
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml"},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                html = resp.read().decode("utf-8", errors="replace")
            parts: list[str] = []
            for raw in NEXT_F_RE.findall(html):
                try:
                    parts.append(json.loads(f'"{raw}"'))
                except json.JSONDecodeError:
                    continue
            rsc = "".join(parts)
            idx = rsc.find('"reportData":')
            if idx == -1:
                raise RuntimeError(f"No reportData found (html={len(html)}, rsc={len(rsc)})")
            obj, _ = json.JSONDecoder().raw_decode(rsc, idx + len('"reportData":'))
            recs = obj.get("records", [])
            if not isinstance(recs, list):
                raise RuntimeError(f"Unexpected records type: {type(recs).__name__}")
            return recs
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt < retries:
                time.sleep(2.0 * attempt)
    raise RuntimeError(f"Failed {slug} {interval} {start}->{end}: {last_err}")


def fetch_all(slug: str, interval: str, start: dt.date, end: dt.date, chunk_days: int, delay: float) -> list[dict]:
    out: list[dict] = []
    chunks = list(iter_chunks(start, end, chunk_days))
    for i, (cs, ce) in enumerate(chunks, 1):
        recs = fetch_records(slug, interval, cs, ce)
        print(f"[{slug}:{interval}] ({i}/{len(chunks)}) {cs} -> {ce}: {len(recs)} records", flush=True)
        out.extend(recs)
        if i < len(chunks) and delay > 0:
            time.sleep(delay)
    return out


def to_float(v) -> float | None:
    if v is None or v == "":
        return None
    try:
        return float(v)
    except ValueError:
        return None


def save_csv_parquet(rows: list[dict], stem: Path, date_col: str = "date") -> int:
    if not rows:
        print(f"WARNING: no rows for {stem}", file=sys.stderr)
        return 0
    stem.parent.mkdir(parents=True, exist_ok=True)
    csv_path = stem.with_suffix(".csv")
    pq_path = stem.with_suffix(".parquet")
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    df = pl.DataFrame(rows, infer_schema_length=None).with_columns(
        pl.col(date_col).str.to_date("%Y-%m-%d")
    )
    df.write_parquet(pq_path)
    print(f"Wrote {df.height} rows -> {csv_path} & {pq_path}", flush=True)
    return df.height


def normalize_simple_daily(recs: list[dict]) -> list[dict]:
    by_date: dict[str, dict] = {}
    for r in recs:
        iso = parse_iex_date(r["date"]).isoformat()
        by_date[iso] = {
            "date": iso,
            "purchase_bid_mwh": to_float(r.get("purchase_bid")),
            "sell_bid_mwh": to_float(r.get("sell_bid")),
            "mcv_mwh": to_float(r.get("mcv")),
            "final_scheduled_volume_mwh": to_float(r.get("final_scheduled_volume")),
            "mcp_rs_mwh": to_float(r.get("mcp")),
            "weighted_mcp_rs_mwh": to_float(r.get("weighted_mcp", r.get("total_weighted_mcp"))),
        }
    return [by_date[k] for k in sorted(by_date)]


def normalize_gdam_daily(recs: list[dict]) -> list[dict]:
    by_date: dict[str, dict] = {}
    for r in recs:
        iso = parse_iex_date(r["date"]).isoformat()
        by_date[iso] = {
            "date": iso,
            "purchase_bid_mwh": to_float(r.get("purchase_bid")),
            "total_sell_bid_mwh": to_float(r.get("total_sell_bid")),
            "hydro_sell_bid_mwh": to_float(r.get("hydro_sell_bid")),
            "wind_sell_bid_mwh": to_float(r.get("wind_sell_bid")),
            "other_re_sell_bid_mwh": to_float(r.get("other_re_sell_bid")),
            "dre_sell_bid_mwh": to_float(r.get("dre_sell_bid")),
            "total_mcv_mwh": to_float(r.get("total_unconstrained_m_c_v")),
            "hydro_mcv_mwh": to_float(r.get("hydro_unconstrained_m_c_v")),
            "wind_mcv_mwh": to_float(r.get("wind_unconstrained_m_c_v")),
            "other_re_mcv_mwh": to_float(r.get("other_re_unconstrained_m_c_v")),
            "dre_mcv_mwh": to_float(r.get("dre_unconstrained_m_c_v")),
            "total_fsv_mwh": to_float(r.get("total_final_scheduled_volume")),
            "mcp_rs_mwh": to_float(r.get("mcp")),
            "weighted_mcp_rs_mwh": to_float(r.get("weighted_m_c_p")),
        }
    return [by_date[k] for k in sorted(by_date)]


def normalize_rtm_15min(recs: list[dict]) -> list[dict]:
    by_key: dict[tuple[str, str], dict] = {}
    for r in recs:
        iso = parse_iex_date(r["date"]).isoformat()
        period = str(r.get("period", "")).strip()
        by_key[(iso, period)] = {
            "date": iso,
            "time_block": period,
            "purchase_bid_mw": to_float(r.get("purchase_bid")),
            "sell_bid_mw": to_float(r.get("sell_bid")),
            "mcv_mw": to_float(r.get("mcv")),
            "final_scheduled_volume_mw": to_float(r.get("final_scheduled_volume")),
            "mcp_rs_mwh": to_float(r.get("mcp")),
            "congestion": str(r.get("congestion", "")).strip(),
        }
    return [by_key[k] for k in sorted(by_key)]


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch IEX RTM, GDAM, HPDAM datasets")
    parser.add_argument("--segments", nargs="+", default=["rtm", "gdam", "hpdam", "rtm_15min"])
    parser.add_argument("--daily-from", type=dt.date.fromisoformat, default=dt.date(2022, 4, 1))
    parser.add_argument("--intraday-from", type=dt.date.fromisoformat, default=dt.date(2025, 7, 1))
    parser.add_argument("--to-date", type=dt.date.fromisoformat, default=dt.date(2026, 12, 20))
    parser.add_argument("--out-dir", type=Path, default=Path("data/iex"))
    parser.add_argument("--delay", type=float, default=0.5)
    args = parser.parse_args()

    for seg in args.segments:
        if seg == "rtm":
            recs = fetch_all(SLUGS["rtm"], "DAILY", args.daily_from, args.to_date, 366, args.delay)
            save_csv_parquet(normalize_simple_daily(recs), args.out_dir / "rtm_daily")
        elif seg == "gdam":
            recs = fetch_all(SLUGS["gdam"], "DAILY", args.daily_from, args.to_date, 366, args.delay)
            save_csv_parquet(normalize_gdam_daily(recs), args.out_dir / "gdam_daily")
        elif seg == "hpdam":
            # HPDAM launched in March 2023 on IEX
            hp_start = max(args.daily_from, dt.date(2023, 3, 1))
            recs = fetch_all(SLUGS["hpdam"], "DAILY", hp_start, args.to_date, 366, args.delay)
            save_csv_parquet(normalize_simple_daily(recs), args.out_dir / "hpdam_daily")
        elif seg == "rtm_15min":
            recs = fetch_all(SLUGS["rtm"], "ONE_FOURTH_HOUR", args.intraday_from, args.to_date, 15, args.delay)
            save_csv_parquet(normalize_rtm_15min(recs), args.out_dir / "rtm_15min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
