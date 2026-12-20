#!/usr/bin/env python3
"""Fetch Grid-India (NLDC) Daily PSP Excel files via webapi.grid-india.in.

Saves catalog CSV and Excel (.xls/.xlsx) files into data/fundamentals/grid_india_psp/.
Resumable: skips already-downloaded files.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
import urllib.request
from pathlib import Path

API_LIST = "https://webapi.grid-india.in/api/v1/file"
FILE_BASES = [
    "https://webcdn.grid-india.in/",
]
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)


def list_month(year: int, month: int) -> list[dict]:
    body = json.dumps(
        {
            "_source": "GRDW",
            "_type": "DAILY_PSP_REPORT",
            "_fileDate": year,
            "_month": f"{month:02d}",
        }
    ).encode()
    req = urllib.request.Request(
        API_LIST,
        data=body,
        headers={
            "User-Agent": USER_AGENT,
            "Content-Type": "application/json",
            "Origin": "https://grid-india.in",
            "Referer": "https://grid-india.in/",
        },
    )
    with urllib.request.urlopen(req, timeout=25) as r:
        data = json.loads(r.read().decode())
    return data.get("retData") or []


def iter_ym(start_ym: str, end_ym: str) -> list[tuple[int, int]]:
    sy, sm = map(int, start_ym.split("-"))
    ey, em = map(int, end_ym.split("-"))
    out = []
    y, m = sy, sm
    while (y, m) <= (ey, em):
        out.append((y, m))
        m += 1
        if m == 13:
            m = 1
            y += 1
    return out


def download_file(rel_path: str, dest: Path) -> int:
    last_err: Exception | None = None
    for base in FILE_BASES:
        url = base + rel_path.lstrip("/")
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": USER_AGENT, "Referer": "https://grid-india.in/"},
            )
            with urllib.request.urlopen(req, timeout=40) as r:
                raw = r.read()
            if len(raw) < 1024:
                raise RuntimeError(f"Unexpected small response ({len(raw)} bytes) from {url}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw)
            return len(raw)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise RuntimeError(f"Failed downloading {rel_path}: {last_err}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch Grid-India Daily PSP Excel files")
    parser.add_argument("--from-ym", default="2026-07")
    parser.add_argument("--to-ym", default="2026-12")
    parser.add_argument("--catalog-from-ym", default="2025-07")
    parser.add_argument("--out-dir", type=Path, default=Path("data/fundamentals/grid_india_psp"))
    parser.add_argument("--max-files", type=int, default=0, help="0 = download all in range")
    parser.add_argument("--delay", type=float, default=0.15)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    catalog: list[dict] = []
    for y, m in iter_ym(args.catalog_from_ym, args.to_ym):
        items = list_month(y, m)
        xls_items = [
            x
            for x in items
            if str(x.get("FilePath", "")).lower().endswith((".xls", ".xlsx"))
        ]
        print(f"[catalog] {y}-{m:02d}: {len(xls_items)} excel files (of {len(items)} total)", flush=True)
        for x in xls_items:
            catalog.append(
                {
                    "year": y,
                    "month": f"{m:02d}",
                    "report_date": x.get("Field2", ""),
                    "title": x.get("Title_", ""),
                    "file_path": x.get("FilePath", ""),
                    "size_kb": x.get("SizeInKb", ""),
                }
            )
        time.sleep(0.15)

    cat_path = args.out_dir / "catalog_excel.csv"
    with cat_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["year", "month", "report_date", "title", "file_path", "size_kb"])
        w.writeheader()
        w.writerows(catalog)
    print(f"Wrote {len(catalog)} entries -> {cat_path}", flush=True)

    targets = [r for r in catalog if f"{r['year']}-{r['month']}" >= args.from_ym]
    targets.sort(key=lambda r: r["file_path"], reverse=True)
    if args.max_files > 0:
        targets = targets[: args.max_files]

    dl = 0
    skip = 0
    for i, r in enumerate(targets, 1):
        rel = r["file_path"]
        dest = args.out_dir / f"{r['year']}_{r['month']}" / Path(rel).name
        if dest.exists():
            skip += 1
            continue
        sz = download_file(rel, dest)
        dl += 1
        if dl % 10 == 0 or i == 1 or i == len(targets):
            print(f"[{i}/{len(targets)}] saved {dest.name} ({sz/1024:.0f} KB)", flush=True)
        if args.delay > 0:
            time.sleep(args.delay)
    print(f"Done: downloaded={dl}, skipped={skip}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
