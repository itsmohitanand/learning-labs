"""LOCAL JOB — Archive all raw model inputs (IEX, Weather, PSP) to GCS (compressed, zero manipulation).

Uploads raw Parquet / gzip-compressed JSON files to:
  gs://<bucket>/raw_inputs/<rel_path>
and writes live progress to `data/prod_runs/data_sync_status.json` for the dashboard Data tab.

Usage:
  .venv/bin/python -m prod.jobs.local.job_sync_inputs_gcs --bucket learning-labs-mcx-feed
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
from pathlib import Path

import obstore
import polars as pl

from prod.tech.config import DATA_DIR, IEX_DIR, PROD_REPORTS_DIR, PSP_DIR, WEATHER_DIR
from prod.tech.excom import AUDIT_LOG_PATH, DhanExCom

SYNC_STATUS_PATH = PROD_REPORTS_DIR / "data_sync_status.json"

INPUT_FILES: list[tuple[str, Path]] = [
    ("IEX DAM Daily", IEX_DIR / "dam_daily.parquet"),
    ("IEX DAM 15-min", IEX_DIR / "dam_15min.parquet"),
    ("IEX RTM Daily", IEX_DIR / "rtm_daily.parquet"),
    ("IEX RTM 15-min", IEX_DIR / "rtm_15min.parquet"),
    ("IEX GDAM Daily", IEX_DIR / "gdam_daily.parquet"),
    ("Open-Meteo PrevRuns Weather", WEATHER_DIR / "open_meteo_archived_forecasts" / "rldc_prevruns_daily.parquet"),
    ("Grid-India PSP Weights", PSP_DIR / "psp_empirical_weights.json"),
]


def inspect_input_file(label: str, path: Path) -> dict:
    """Return lightweight metadata (rows, date range, size) without altering data."""
    if not path.exists():
        return {"label": label, "path": str(path.relative_to(DATA_DIR)), "exists": False, "rows": 0, "size_mb": 0.0, "range": "—"}
    size_mb = round(path.stat().st_size / (1024 * 1024), 2)
    rows = 0
    drange = "—"
    if path.suffix == ".parquet":
        lf = pl.scan_parquet(path)
        cols = lf.collect_schema().names()
        if "date" in cols:
            agg = lf.select(pl.len().alias("n"), pl.col("date").min().alias("d0"), pl.col("date").max().alias("d1")).collect()
            rows = int(agg["n"][0])
            drange = f"{agg['d0'][0]} → {agg['d1'][0]}"
        else:
            rows = int(lf.select(pl.len()).collect().item())
    elif path.suffix == ".json":
        rows = 1
    return {"label": label, "path": str(path.relative_to(DATA_DIR)), "exists": True, "rows": rows, "size_mb": size_mb, "range": drange}


def _write_status(payload: dict) -> None:
    SYNC_STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = SYNC_STATUS_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(SYNC_STATUS_PATH)


def sync_orders_to_gcs(bucket: str = "learning-labs-mcx-feed", gcs_prefix: str = "orders") -> dict:
    """Archive today's live DhanHQ orders, positions, and ExCom audit log to GCS (gzip JSON)."""
    store = obstore.store.GCSStore(bucket)
    today_str = dt.date.today().isoformat()
    ex = DhanExCom()
    payload = {
        "synced_at_ist": dt.datetime.now().isoformat(timespec="seconds"),
        "orders": ex.get_orders(),
        "positions": ex.get_positions(),
        "audit_lines": AUDIT_LOG_PATH.read_text(encoding="utf-8").splitlines() if AUDIT_LOG_PATH.exists() else [],
    }
    raw_gz = gzip.compress(json.dumps(payload, indent=2).encode("utf-8"))
    obj_key = f"{gcs_prefix.strip('/')}/{today_str}/orders_positions.json.gz"
    obstore.put(store, obj_key, raw_gz)
    return {
        "gcs_uri": f"gs://{bucket}/{obj_key}",
        "orders": len(payload["orders"]),
        "positions": len(payload["positions"]),
        "synced_at_ist": payload["synced_at_ist"],
    }


def sync_all_inputs(bucket: str = "learning-labs-mcx-feed", gcs_prefix: str = "raw_inputs") -> dict:
    """Upload all raw model inputs compressed (parquet zstd / .json.gz) to GCS."""
    store = obstore.store.GCSStore(bucket)
    items = [inspect_input_file(lbl, p) for lbl, p in INPUT_FILES]
    total = sum(1 for it in items if it["exists"])
    done = 0
    status = {
        "running": True,
        "bucket": bucket,
        "done": 0,
        "total": total,
        "current": "Starting...",
        "started_at": dt.datetime.now().isoformat(timespec="seconds"),
        "updated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "items": items,
    }
    _write_status(status)

    for (lbl, path), item in zip(INPUT_FILES, items):
        if not path.exists():
            item["gcs_status"] = "missing"
            continue
        status["current"] = lbl
        status["updated_at"] = dt.datetime.now().isoformat(timespec="seconds")
        _write_status(status)

        rel = path.relative_to(DATA_DIR).as_posix()
        raw_bytes = path.read_bytes()
        if path.suffix == ".json":
            raw_bytes = gzip.compress(raw_bytes)
            obj_key = f"{gcs_prefix.strip('/')}/{rel}.gz"
        else:
            obj_key = f"{gcs_prefix.strip('/')}/{rel}"

        obstore.put(store, obj_key, raw_bytes)
        done += 1
        item["gcs_status"] = "synced"
        item["gcs_uri"] = f"gs://{bucket}/{obj_key}"
        item["uploaded_mb"] = round(len(raw_bytes) / (1024 * 1024), 2)
        status["done"] = done
        status["updated_at"] = dt.datetime.now().isoformat(timespec="seconds")
        _write_status(status)

    try:
        ord_res = sync_orders_to_gcs(bucket=bucket)
        status["orders_gcs"] = ord_res
    except Exception as exc:
        status["orders_gcs"] = {"error": str(exc)}

    status["running"] = False
    status["current"] = "Complete"
    status["finished_at"] = dt.datetime.now().isoformat(timespec="seconds")
    status["updated_at"] = status["finished_at"]
    _write_status(status)
    return status


def main() -> int:
    ap = argparse.ArgumentParser(description="Archive raw model inputs (compressed) to GCS")
    ap.add_argument("--bucket", default="learning-labs-mcx-feed")
    ap.add_argument("--gcs-prefix", default="raw_inputs")
    args = ap.parse_args()
    res = sync_all_inputs(bucket=args.bucket, gcs_prefix=args.gcs_prefix)
    print(f"Synced {res['done']}/{res['total']} raw inputs -> gs://{args.bucket}/{args.gcs_prefix}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
