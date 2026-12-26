"""IEX Day-Ahead Market aggregate demand/supply (bid) curves -> data/iex/dam_curves.parquet.

Source: https://www.iexindia.com/market-data/day-ahead-market/aggregate-demand-supply (server-rendered Next.js RSC,
like the market snapshot). One request returns one 15-minute block of one delivery day: 10 price bands of ₹1,000
(0-1000 ... 9001-10000) with the buy demand and sell supply (MW) bid at that price. Available from delivery day
2022-04-01; a delivery day's curves appear with the DAM result (~13:00-15:00 IST the day before).

Polite by design: one request per `delay` seconds (default 1.0). Re-runnable: blocks already stored are skipped.

  uv run python -m prod.tech.scrapers.fetch_iex_curves --days 2               # tomorrow + today, all 96 blocks
  uv run python -m prod.tech.scrapers.fetch_iex_curves --start 2025-12-01 --end 2026-12-24 --blocks backfill
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
import urllib.parse
import urllib.request

import polars as pl

from prod.tech.config import IEX_DIR
from prod.tech.scrapers.fetch_iex_dam import NEXT_F_RE, USER_AGENT

BASE_URL = "https://www.iexindia.com/market-data/day-ahead-market/aggregate-demand-supply"
OUT_PATH = IEX_DIR / "dam_curves.parquet"
FIRST_DAY = dt.date(2022, 4, 1)
SCHEMA = {"delivery_date": pl.Date, "block": pl.Int16, "period": pl.Utf8, "price_lo": pl.Int32, "price_hi": pl.Int32,
          "buy_mw": pl.Float64, "sell_mw": pl.Float64, "fetched_at": pl.Utf8}
# history: night, morning ramp, solar midday, afternoon, and every hour of the evening peak (where DAM hits the cap)
BACKFILL_BLOCKS = [0, 12, 24, 36, 48, 60, 72, 76, 80, 84, 88]  # 00:00 03:00 06:00 09:00 12:00 15:00 18:00 19:00 20:00 21:00 22:00


def period_label(block: int) -> str:
    a = dt.datetime(2000, 1, 1) + dt.timedelta(minutes=15 * block)
    b = a + dt.timedelta(minutes=15)
    end = "24:00" if block == 95 else b.strftime("%H:%M")
    return f"{a:%H:%M}-{end}"


def fetch_block(day: dt.date, block: int, timeout: int = 60) -> list[dict]:
    """The 10 price bands of one block. [] if IEX has nothing for it (e.g. tomorrow before the result)."""
    nxt = period_label(min(block + 1, 95))
    params = {"date": f"{day:%d-%m-%Y}", "fromTime": period_label(block), "toTime": nxt}
    req = urllib.request.Request(f"{BASE_URL}?{urllib.parse.urlencode(params)}", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        html = r.read().decode("utf-8", errors="replace")
    rsc = "".join(json.loads(f'"{raw}"') for raw in NEXT_F_RE.findall(html) if raw)
    i = rsc.find('"recordData":')
    if i < 0:
        raise RuntimeError(f"no recordData for {day} {period_label(block)} (page {len(html)} bytes)")
    recs, _ = json.JSONDecoder().raw_decode(rsc, i + len('"recordData":'))
    now = dt.datetime.now().isoformat(timespec="seconds")
    out = []
    for x in recs:
        if x.get("deliveryDate") != day.isoformat() or x.get("period") != period_label(block):
            continue  # IEX falls back to its latest day when the asked one is not out yet
        lo, hi = (int(v) for v in str(x["price"]).split("-"))
        out.append({"delivery_date": day, "block": block, "period": x["period"], "price_lo": lo, "price_hi": hi,
                    "buy_mw": float(x["buyDemand"]), "sell_mw": float(x["sellSupply"]), "fetched_at": now})
    return out


def load() -> pl.DataFrame:
    return pl.read_parquet(OUT_PATH) if OUT_PATH.exists() else pl.DataFrame(schema=SCHEMA)


def save(new_rows: list[dict]) -> int:
    if not new_rows:
        return 0
    df = pl.concat([load(), pl.DataFrame(new_rows, schema=SCHEMA)]).unique(["delivery_date", "block", "price_lo"], keep="last")
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_PATH.with_suffix(".tmp")
    df.sort("delivery_date", "block", "price_lo").write_parquet(tmp)
    tmp.replace(OUT_PATH)
    return len(new_rows)


def fetch(days: list[dt.date], blocks: list[int], delay: float = 1.0, save_every: int = 200) -> dict:
    have = load().select("delivery_date", "block").unique()
    done = {(r[0], r[1]) for r in have.iter_rows()}
    todo = [(d, b) for d in days for b in blocks if (d, b) not in done and d >= FIRST_DAY]
    buf, stats = [], {"asked": len(todo), "stored_blocks": 0, "empty": 0, "errors": 0}
    for n, (d, b) in enumerate(todo, 1):
        for attempt in range(3):
            try:
                rows = fetch_block(d, b)
                break
            except Exception as exc:  # noqa: BLE001
                if attempt == 2:
                    print(f"  {d} {period_label(b)}: {exc}", flush=True)
                    rows = None
                time.sleep(5 * (attempt + 1))
        if rows is None:
            stats["errors"] += 1
        elif rows:
            buf += rows
            stats["stored_blocks"] += 1
        else:
            stats["empty"] += 1
        if len(buf) >= save_every * 10 or n == len(todo):
            save(buf)
            buf = []
            print(f"  {n}/{len(todo)} blocks ({d})", flush=True)
        time.sleep(delay)
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--days", type=int, default=None, help="Tomorrow and the N-1 days before it (daily job: 2)")
    ap.add_argument("--start", type=str, default=None)
    ap.add_argument("--end", type=str, default=None)
    ap.add_argument("--blocks", choices=["all", "backfill"], default="all")
    ap.add_argument("--delay", type=float, default=1.0)
    args = ap.parse_args()
    if args.days:
        end = dt.date.today() + dt.timedelta(days=1)
        days = [end - dt.timedelta(days=i) for i in range(args.days)][::-1]
    else:
        start, end = dt.date.fromisoformat(args.start), dt.date.fromisoformat(args.end)
        days = [start + dt.timedelta(days=i) for i in range((end - start).days + 1)]
    blocks = list(range(96)) if args.blocks == "all" else BACKFILL_BLOCKS
    print(f"fetching {len(days)} days x {len(blocks)} blocks ({days[0]} -> {days[-1]}) -> {OUT_PATH}", flush=True)
    print(json.dumps(fetch(days, blocks, delay=args.delay)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
