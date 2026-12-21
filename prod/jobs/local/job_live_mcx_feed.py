"""LOCAL JOB — Real-time DhanHQ MarketFeed (5-level order book + trades) -> Parquet + GCS.

Subscribes to ALL active MCX `ELECDMBL-*-FUT` contracts simultaneously in
`MarketFeed.Full` (21) mode, buffers packets to append-only NDJSONL, and
periodically compacts via Polars to Zstd Parquet and uploads to GCS (free ingress).

Usage:
  .venv/bin/python -m prod.jobs.local.job_live_mcx_feed --bucket learning-labs-mcx-feed --max-seconds 15
  .venv/bin/python -m prod.jobs.local.job_live_mcx_feed --bucket learning-labs-mcx-feed
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import os
import signal
import time
from pathlib import Path

import obstore
import polars as pl
from dhanhq import DhanContext, MarketFeed

from prod.tech.config import DATA_DIR
from prod.tech.excom import _load_dotenv, load_elecdmbl_scrips


def _compact_and_upload(jsonl_path: Path, out_dir: Path, bucket: str, gcs_prefix: str) -> dict[str, int]:
    if not jsonl_path.exists() or jsonl_path.stat().st_size == 0:
        return {}
    df = pl.read_ndjson(jsonl_path)
    if "trading_symbol" not in df.columns:
        return {}
    store = obstore.store.GCSStore(bucket)
    counts: dict[str, int] = {}
    for sym, part in df.partition_by("trading_symbol", as_dict=True).items():
        sym_str = str(sym[0] if isinstance(sym, tuple) else sym)
        pq_path = out_dir / f"{sym_str}.parquet"
        part.write_parquet(pq_path, compression="zstd")
        obj_path = f"{gcs_prefix.strip('/')}/{out_dir.name}/{sym_str}.parquet"
        obstore.put(store, obj_path, pq_path.read_bytes())
        counts[sym_str] = part.height
    return counts


def main() -> int:
    ap = argparse.ArgumentParser(description="Live MCX ELECDMBL Full-depth recorder -> Parquet + GCS")
    ap.add_argument("--bucket", default="learning-labs-mcx-feed", help="GCS bucket name")
    ap.add_argument("--gcs-prefix", default="mcx/live_feed", help="GCS key prefix")
    ap.add_argument("--sync-interval-sec", type=float, default=300.0, help="Parquet compact + GCS upload interval")
    ap.add_argument("--max-seconds", type=float, default=0.0, help="Optional test stop after N seconds (0 = until 23:55 IST)")
    args = ap.parse_args()

    _load_dotenv()
    cid = os.environ["DHAN_CLIENT_ID"].strip()
    tok = os.environ["DHAN_ACCESS_TOKEN"].strip()
    ctx = DhanContext(cid, tok)

    scrips = load_elecdmbl_scrips(refresh=True)
    instruments = [(MarketFeed.MCX, sid, MarketFeed.Full) for sid in scrips]
    print(f"Subscribing to {len(instruments)} ELECDMBL contracts: {[v['trading_symbol'] for v in scrips.values()]}", flush=True)

    today_str = dt.date.today().isoformat()
    out_dir = DATA_DIR / "mcx" / "live_feed" / today_str
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "raw_packets.jsonl"

    buf: list[str] = []
    last_flush = time.monotonic()
    last_sync = time.monotonic()
    t_start = time.monotonic()
    stop_requested = False

    def _on_sigterm(_signum: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, _on_sigterm)

    def flush(force: bool = False) -> None:
        nonlocal last_flush, last_sync
        if buf and (force or len(buf) >= 50 or time.monotonic() - last_flush >= 5.0):
            with jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write("\n".join(buf) + "\n")
            buf.clear()
            last_flush = time.monotonic()
        if force or time.monotonic() - last_sync >= args.sync_interval_sec:
            try:
                counts = _compact_and_upload(jsonl_path, out_dir, args.bucket, args.gcs_prefix)
                if counts:
                    print(f"[{dt.datetime.now().isoformat(timespec='seconds')}] Synced -> gs://{args.bucket}/{args.gcs_prefix}/{today_str}/ {counts}", flush=True)
            except Exception as exc:
                print(f"[{dt.datetime.now().isoformat(timespec='seconds')}] GCS sync error: {exc}", flush=True)
            last_sync = time.monotonic()

    def record_msg(msg: object) -> None:
        if not isinstance(msg, dict):
            return
        row = dict(msg)
        row["recv_ts"] = dt.datetime.now().isoformat(timespec="milliseconds")
        sid = str(row.get("security_id", ""))
        if sid in scrips:
            row["trading_symbol"] = scrips[sid]["trading_symbol"]
        buf.append(json.dumps(row))
        flush()

    backoff = 5.0
    while not stop_requested and dt.datetime.now().time() < dt.time(23, 55):
        if args.max_seconds > 0 and time.monotonic() - t_start >= args.max_seconds:
            break
        feed = None
        try:
            _load_dotenv(override=True)
            ctx = DhanContext(os.environ["DHAN_CLIENT_ID"].strip(), os.environ["DHAN_ACCESS_TOKEN"].strip())
            feed = MarketFeed(ctx, instruments, version="v2")
            feed.run_forever()
            backoff = 5.0
            while not stop_requested and dt.datetime.now().time() < dt.time(23, 55):
                if args.max_seconds > 0 and time.monotonic() - t_start >= args.max_seconds:
                    break
                try:
                    msg = feed.loop.run_until_complete(asyncio.wait_for(feed.get_instrument_data(), timeout=2.0))
                except asyncio.TimeoutError:
                    flush()
                    continue
                if msg:
                    record_msg(msg)
        except KeyboardInterrupt:
            break
        except Exception as exc:
            flush(force=True)
            print(f"Feed disconnected ({exc}); reconnecting in {backoff:.0f}s...", flush=True)
            time.sleep(backoff)
            backoff = min(backoff * 2.0, 60.0)
        finally:
            if feed is not None:
                try:
                    feed.close_connection()
                except Exception:
                    pass

    flush(force=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
