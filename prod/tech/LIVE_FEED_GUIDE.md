# Live MCX Order Book & Trade Feed Guide (DhanHQ v2)

How to stream and persist real-time **MCX `ELECDMBL`** trades + multi-level order book (`L1`–`L5` via `MarketFeed.Full`, or `L20` via `FullDepth`) using `dhanhq==2.3.0` and **Polars** (no `pandas`).

---

## 1. Feed Modes in `dhanhq==2.3.0`

| Class | Mode / Depth | Payload | Best For |
|---|---|---|---|
| **`MarketFeed`** | `MarketFeed.Full` (`21`) | LTP, LTQ, LTT, Volume, OI, Total Buy/Sell Qty, OHLC, **5-level Bid/Ask depth** | Live `MorningPulse` execution, L1/L5 microstructure, `TickData/`-compatible capture |
| **`MarketFeed`** | `MarketFeed.Quote` (`17`) | Trades + OHLC + Volume + OI (no depth) | Lightweight bar building |
| **`FullDepth`** | `depth_level=20` | **20-level Bid/Ask order book** | Deep L2 order-flow / queue-imbalance research (requires Dhan Data API depth entitlement) |

- **Exchange constant:** `MarketFeed.MCX` (`5`) for WebSocket subscriptions; `"MCX_COMM"` for REST calls (`DhanExCom.get_quote`).
- **Active contracts:** Dynamically resolved via `prod.tech.excom.load_elecdmbl_scrips()` (e.g. `584325` = `ELECDMBL-30Dec2026-FUT`, `587175` = `Jan27`, `590891` = `Feb27`, `596322` = `Mar27`).

---

## 2. Storage Architecture (Crash-Safe + Fast Polars Compaction)

Never rewrite a Parquet file on every tick. Use a **two-stage append + compact** pipeline:

1. **During market hours (`09:00–23:35 IST`):**
   - Receive WebSocket packets in memory and flush every `50` packets or `5s` to an **append-only NDJSONL** file:
     `data/mcx/live_feed/YYYY-MM-DD/raw_packets.jsonl`
   - If the process crashes or reconnects, zero already-flushed ticks are lost.
2. **End of day (or hourly):**
   - Compact `raw_packets.jsonl` into a Zstd-compressed Polars Parquet file:
     `data/mcx/live_feed/YYYY-MM-DD/elecdmbl_l5.parquet`
   - Optionally export `TickData/`-compatible L1 columns (`Ticker, Date, Time, LTP, BuyPrice, BuyQty, SellPrice, SellQty, LTQ, OpenInterest`) so `prod.tech.data_feeds.load_mcx_rank1_panel()` can read it directly.

---

## 3. Reference Recorder (`MarketFeed.Full` — 5-Level Order Book + Trades)

```python
import datetime as dt
import json
import os
import time
from pathlib import Path

import polars as pl
from dhanhq import DhanContext, MarketFeed

from prod.tech.config import DATA_DIR
from prod.tech.excom import _load_dotenv, load_elecdmbl_scrips

_load_dotenv()
ctx = DhanContext(os.environ["DHAN_CLIENT_ID"], os.environ["DHAN_ACCESS_TOKEN"])
scrips = load_elecdmbl_scrips()  # active ELECDMBL-*-FUT security IDs

# Subscribe to front + next contracts in Full (21) mode (5-level depth + trades + OI)
instruments = [(MarketFeed.MCX, sid, MarketFeed.Full) for sid in scrips]

out_dir = DATA_DIR / "mcx" / "live_feed" / dt.date.today().isoformat()
out_dir.mkdir(parents=True, exist_ok=True)
jsonl_path = out_dir / "raw_packets.jsonl"

buf: list[str] = []
last_flush = time.monotonic()


def flush(force: bool = False) -> None:
    global last_flush
    if not buf or (not force and len(buf) < 50 and time.monotonic() - last_flush < 5.0):
        return
    with jsonl_path.open("a", encoding="utf-8") as fh:
        fh.write("\n".join(buf) + "\n")
    buf.clear()
    last_flush = time.monotonic()


def on_message(ws, msg: dict) -> None:
    # Packet includes: security_id, LTP, LTQ, LTT, volume, OI, total_buy_qty, total_sell_qty, depth (5x bid/ask)
    msg["recv_ts"] = dt.datetime.now().isoformat(timespec="milliseconds")
    buf.append(json.dumps(msg))
    flush()


# Reconnect loop with exponential backoff during MCX hours (09:00-23:35 IST)
backoff = 1.0
while dt.datetime.now().time() < dt.time(23, 35):
    try:
        feed = MarketFeed(ctx, instruments, version="v2", on_message=on_message)
        backoff = 1.0
        feed.run_forever()
    except KeyboardInterrupt:
        break
    except Exception as exc:
        flush(force=True)
        print(f"Feed disconnected ({exc}); reconnecting in {backoff:.0f}s...")
        time.sleep(backoff)
        backoff = min(backoff * 2.0, 30.0)
flush(force=True)

# EOD compaction -> Zstd Parquet
if jsonl_path.exists():
    df = pl.read_ndjson(jsonl_path)
    df.write_parquet(out_dir / "elecdmbl_l5.parquet", compression="zstd")
```

### 20-Level Order Book (`FullDepth`)

To capture 20 levels of depth instead of 5, swap `MarketFeed` for `FullDepth`:

```python
from dhanhq import FullDepth

depth_feed = FullDepth(ctx, [(MarketFeed.MCX, sid) for sid in scrips], depth_level=20)
```

---

## 4. Automated 24h Token Refresh (No Manual Copy-Paste)

`dhanhq==2.3.0` includes `DhanLogin` with two ways to avoid manual daily tokens:

1. **Rolling renewal (`DhanLogin.renew_token`) — zero extra secrets:**
   If called **before** the current 24h token expires (e.g. daily cron at `08:30 IST` or `22:00 IST`), it issues a fresh 24h token:

   ```python
   import os
   from pathlib import Path
   from dhanhq import DhanLogin
   from prod.tech.excom import _load_dotenv

   _load_dotenv()
   login = DhanLogin(os.environ["DHAN_CLIENT_ID"])
   new_tok = login.renew_token(os.environ["DHAN_ACCESS_TOKEN"])
   # Update DHAN_ACCESS_TOKEN in .env (keep DHAN_CLIENT_ID intact)
   ```

2. **Unattended recovery after expiry (`DhanLogin.generate_token(pin, totp)`):**
   If the machine was off over the weekend and the token expired, `generate_token(pin, totp)` generates a brand-new token programmatically using your Dhan PIN and TOTP secret (e.g., via `pyotp.TOTP(secret).now()`).

---

## 5. Operational Rules & Gotchas

- **Token lifecycle:** DhanHQ access tokens expire every 24 hours. Refresh `DHAN_ACCESS_TOKEN` in `.env` before `09:00 IST`.
- **REST vs WebSocket:** Do **not** poll `/v2/marketfeed/quote` in a tight loop (it is rate-limited to **1 req/sec**, enforced by `DhanExCom.get_quote`). Use WebSocket (`MarketFeed`) for continuous recording and `DhanExCom.get_quote` only for pre-trade validation.
- **MCX trading hours:** Mon–Fri `09:00–23:30 IST` (`23:55` during US DST). On expiry day (`last` trading day of the contract), trading closes at **`12:00 IST`**.
- **Mapping `elecdmbl_l5.parquet` to L1 `TickData/` schema:**
  Extract `depth.buy[0].price`, `depth.buy[0].quantity`, `depth.sell[0].price`, `depth.sell[0].quantity` alongside `LTP`, `LTQ`, `OI`, and `LTT` to match `BuyPrice, BuyQty, SellPrice, SellQty, LTP, LTQ, OpenInterest`.
