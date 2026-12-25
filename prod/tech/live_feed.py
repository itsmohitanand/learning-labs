"""Real-time DhanHQ MarketFeed (Full depth + trades) -> NDJSONL -> Parquet + GCS."""

from __future__ import annotations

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
from prod.tech.excom import FEED_BOOK_PATH, _load_dotenv, load_elecdmbl_scrips


def compact_and_upload(jsonl_path: Path, out_dir: Path, bucket: str, gcs_prefix: str) -> dict[str, int]:
    """Partition raw NDJSONL packets by trading_symbol, write Zstd Parquet, and upload to GCS."""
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


BOOK_WRITE_SEC = 2.0       # how often the latest book + heartbeat is written for the traders' quote fallback
STALL_SEC = 120.0          # no packet for this long during market hours -> force reconnect
CLOSE_TIMEOUT_SEC = 3.0    # never block on a dead socket's close handshake
DAY_END = dt.time(23, 59, 30)  # after the latest close (23:55 IST in US-DST months, else 23:30); never past midnight: files are per date


def market_open(now: dt.datetime) -> bool:
    """MCX ELECDMBL session: Mon-Fri 09:00 IST to 23:30 IST (23:55 in US-DST months; the later close is used so the
    stall check also covers those months). The process runs with TZ=Asia/Kolkata."""
    return now.weekday() < 5 and dt.time(9, 0) <= now.time() < dt.time(23, 55)


def write_book(book: dict[str, dict], connected_since: str | None, last_error: str | None) -> None:
    """Latest top of book per contract + a heartbeat, atomically (read by excom.feed_quote).

    A connected socket sends packets only when the book changes, so on a quiet market the last packet can be
    old and still current: what makes it trustworthy is that it came on the *current* connection (each connect
    starts with a full snapshot) and that this heartbeat is fresh. A dropped socket sets connected_since None.
    """
    rec = {"updated": dt.datetime.now().isoformat(timespec="seconds"), "connected_since": connected_since,
           "last_error": last_error, "book": book}
    FEED_BOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = FEED_BOOK_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec), encoding="utf-8")
    tmp.replace(FEED_BOOK_PATH)


def close_quietly(feed: MarketFeed) -> None:
    """Close the websocket with a hard timeout, then abort the transport (dead sockets hung ~5 min before)."""
    feed._running = False
    try:
        feed.loop.run_until_complete(asyncio.wait_for(feed.disconnect(), timeout=CLOSE_TIMEOUT_SEC))
    except Exception:
        pass
    finally:
        transport = getattr(getattr(feed, "ws", None), "transport", None)
        if transport is not None:
            transport.abort()
        try:  # MarketFeed makes a new event loop per instance: cancel its tasks and close it (no leak per reconnect)
            pending = asyncio.all_tasks(feed.loop)
            for task in pending:
                task.cancel()
            if pending:
                feed.loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            feed.loop.close()
        except Exception:
            pass


def run_live_feed(
    bucket: str = "learning-labs-mcx-feed",
    gcs_prefix: str = "mcx/live_feed",
    sync_interval_sec: float = 60.0,
    max_seconds: float = 0.0,
) -> int:
    """Subscribe to all active ELECDMBL-*-FUT contracts and record ticks until 23:59:30 IST (then roll to the next day)."""
    _load_dotenv()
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
    book: dict[str, dict] = {}
    conn = {"since": None, "error": None, "written": 0.0}

    def heartbeat(force: bool = False) -> None:
        if force or time.monotonic() - conn["written"] >= BOOK_WRITE_SEC:
            try:
                write_book(book, conn["since"], conn["error"])
            except OSError as exc:
                print(f"book write failed: {exc}", flush=True)
            conn["written"] = time.monotonic()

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
        if force or time.monotonic() - last_sync >= sync_interval_sec:
            try:
                counts = compact_and_upload(jsonl_path, out_dir, bucket, gcs_prefix)
                if counts:
                    print(f"[{dt.datetime.now().isoformat(timespec='seconds')}] Synced -> gs://{bucket}/{gcs_prefix}/{today_str}/ {counts}", flush=True)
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
        lv = (row.get("depth") or [{}])[0]
        if lv and conn["since"]:
            book[sid] = {"bid": float(lv.get("bid_price") or 0), "ask": float(lv.get("ask_price") or 0),
                         "ltp": float(row.get("LTP") or 0), "ltt": row.get("LTT"), "volume": row.get("volume"),
                         "prev_close": float(row.get("close") or 0), "recv_ts": row["recv_ts"]}
        buf.append(json.dumps(row))
        flush()
        heartbeat()

    backoff = 5.0
    while not stop_requested and dt.datetime.now().time() < DAY_END:
        if max_seconds > 0 and time.monotonic() - t_start >= max_seconds:
            break
        feed = None
        try:
            _load_dotenv(override=True)  # pick up a renewed DHAN_ACCESS_TOKEN on every (re)connect
            ctx = DhanContext(os.environ["DHAN_CLIENT_ID"].strip(), os.environ["DHAN_ACCESS_TOKEN"].strip())
            feed = MarketFeed(ctx, instruments, version="v2")
            feed.run_forever()
            print(f"[{dt.datetime.now().isoformat(timespec='seconds')}] Feed connected", flush=True)
            book.clear()  # only books from this connection count (it starts with a full snapshot)
            conn.update(since=dt.datetime.now().isoformat(timespec="seconds"), error=None)
            heartbeat(force=True)
            backoff = 5.0
            last_msg = time.monotonic()
            while not stop_requested and dt.datetime.now().time() < DAY_END:
                if max_seconds > 0 and time.monotonic() - t_start >= max_seconds:
                    break
                try:
                    msg = feed.loop.run_until_complete(asyncio.wait_for(feed.get_instrument_data(), timeout=2.0))
                except asyncio.TimeoutError:
                    flush()
                    heartbeat()
                    if market_open(dt.datetime.now()) and time.monotonic() - last_msg > STALL_SEC:
                        raise RuntimeError(f"no packets for {STALL_SEC:.0f}s during market hours (stalled socket)")
                    continue
                if msg:
                    last_msg = time.monotonic()
                    record_msg(msg)
        except KeyboardInterrupt:
            break
        except Exception as exc:
            print(f"[{dt.datetime.now().isoformat(timespec='seconds')}] Feed disconnected ({exc}); reconnecting in {backoff:.0f}s...", flush=True)
            conn.update(since=None, error=str(exc)[:200])
            heartbeat(force=True)
            if feed is not None:
                close_quietly(feed)
                feed = None
            flush(force=True)
            wake = time.monotonic() + backoff
            while time.monotonic() < wake and not stop_requested:  # keep the heartbeat fresh while waiting
                time.sleep(min(BOOK_WRITE_SEC, max(0.0, wake - time.monotonic())))
                heartbeat()
            backoff = min(backoff * 2.0, 60.0)
        finally:
            if feed is not None:
                close_quietly(feed)

    flush(force=True)
    conn.update(since=None, error="feed stopped for the day")
    heartbeat(force=True)
    # Day rollover: wait for midnight, then exit once so systemd starts a fresh process for the new day's files
    # (exiting at DAY_END made Restart=always respawn it every 10 s until 00:00).
    if not stop_requested and max_seconds <= 0:
        resume = dt.datetime.combine(dt.date.today() + dt.timedelta(days=1), dt.time(0, 0, 30))
        while not stop_requested and dt.datetime.now() < resume:
            time.sleep(5.0)
    return 0
