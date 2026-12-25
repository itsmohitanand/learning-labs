"""Live ELECDMBL trade & PnL log (DhanHQ, read-only).

Files (data/prod_runs/, gitignored; optionally mirrored to GCS):
  - live_trades.parquet       every ELECDMBL fill with Dhan's itemised charges (deduped, append-only)
  - live_pnl_snapshots.jsonl  one line per run: position, mark, unrealised / realised PnL, total fees

Realised PnL pairs fills FIFO per contract (kept after a position is closed); all PnL in ₹ (50 MWh/lot).
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import polars as pl

from prod.tech.config import PROD_REPORTS_DIR
from prod.tech.costs import leg_fee_rs
from prod.tech.excom import DhanExCom

TRADES_PATH = PROD_REPORTS_DIR / "live_trades.parquet"
CONTRACT_LAUNCH = dt.date(2025, 7, 10)  # ELECDMBL launch: earliest possible fill
SNAPSHOTS_PATH = PROD_REPORTS_DIR / "live_pnl_snapshots.jsonl"
LOT_MWH = 50.0
FEE_COLS = ["brokerageCharges", "exchangeTransactionCharges", "sebiTax", "stt", "stampDuty", "serviceTax"]
# Stable across trade book & trade history. Quantity is compared in MWh: history reports 50 per lot, the trade
# book can report 1 per lot, and keying on the raw number kept the same fill twice.
TRADE_KEY = ["orderId", "transactionType", "tradedPrice", "_qty_mwh"]


def fetch_trades(ex: DhanExCom, from_date: dt.date, to_date: dt.date) -> pl.DataFrame:
    """All ELECDMBL fills between the dates (Dhan trade history, paged)."""
    rows: list[dict] = []
    page = 0
    while True:
        resp = ex._client.get_trade_history(from_date.isoformat(), to_date.isoformat(), page)
        if resp.get("status") != "success":
            raise RuntimeError(f"Dhan get_trade_history failed: {resp}")
        data = resp.get("data") or []
        rows.extend(t for t in data if "ELECDMBL" in f"{t.get('customSymbol', '')}{t.get('tradingSymbol', '')}")
        if len(data) < 20:  # Dhan pages hold 20 rows
            break
        page += 1
    for r in rows:
        r["source"] = "history"
    # Today's fills appear in the trade book before trade history (history adds the itemised charges later).
    book = ex._client.get_trade_book()
    if book.get("status") == "success":
        for t in book.get("data") or []:
            if "ELECDMBL" in f"{t.get('customSymbol', '')}{t.get('tradingSymbol', '')}":
                rows.append({**t, "source": "tradebook"})
    if not rows:
        return pl.DataFrame()
    df = pl.DataFrame(rows, infer_schema_length=None)
    for c in FEE_COLS:
        if c not in df.columns:
            df = df.with_columns(pl.lit(0.0).alias(c))
    return df.with_columns(
        pl.col("exchangeTime").str.to_datetime(strict=False),
        pl.col("tradedPrice").cast(pl.Float64),
        pl.col("tradedQuantity").cast(pl.Int64),
        *[pl.col(c).cast(pl.Float64).fill_null(0.0) for c in FEE_COLS if c in df.columns],
    ).with_columns(pl.sum_horizontal([c for c in FEE_COLS if c in df.columns]).alias("fees_rs"))


def update_trade_log(new: pl.DataFrame, path: Path = TRADES_PATH) -> pl.DataFrame:
    """Merge new fills into the append-only trade log (dedup on Dhan ids + time/price/qty)."""
    if path.exists():
        old = pl.read_parquet(path)
        allt = pl.concat([old, new], how="diagonal_relaxed") if not new.is_empty() else old
    else:
        allt = new
    if allt.is_empty():
        return allt
    # Prefer the trade-history row (has charges) over the same fill seen earlier in the trade book.
    allt = (
        allt.with_columns(
            pl.col("orderId").cast(pl.String),
            (pl.col("source") == "history").alias("_hist"),
            pl.when((pl.col("tradedQuantity") >= LOT_MWH) & (pl.col("tradedQuantity") % LOT_MWH == 0))
            .then(pl.col("tradedQuantity").cast(pl.Float64))
            .otherwise(pl.col("tradedQuantity").cast(pl.Float64) * LOT_MWH)
            .alias("_qty_mwh"),
        )
        .sort(["_hist", "exchangeTime"], descending=[True, False])
        .unique(subset=TRADE_KEY, keep="first")
        .drop("_hist", "_qty_mwh")
        .sort("exchangeTime")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    allt.write_parquet(tmp)
    tmp.replace(path)
    return allt



def _qty_mwh(q: float) -> float:
    """Dhan trade history reports MWh (50/lot); the trade book may report lots. Normalise to MWh."""
    q = float(q)
    return q if q >= LOT_MWH and q % LOT_MWH == 0 else q * LOT_MWH


def pnl_ledger(trades: pl.DataFrame, marks: dict[str, float] | None = None) -> dict:
    """FIFO ledger over all fills: per-fill realised PnL & cumulative net, open lots, unrealised at `marks`.

    Realised PnL is kept forever (closing a position never resets it); fees are Dhan's itemised charges,
    or the exact fee model while a same-day trade-book fill has no charges yet.
    """
    marks = marks or {}
    events: list[dict] = []
    open_pos: dict[str, dict] = {}
    cum_real = cum_fees = 0.0
    if trades.is_empty():
        return {"events": [], "open": {}, "realised_gross_rs": 0.0, "fees_rs": 0.0, "unrealised_rs": 0.0, "net_rs": 0.0, "n_trades": 0}
    books: dict[str, list[list[float]]] = {}
    sym_col = "customSymbol" if "customSymbol" in trades.columns else "tradingSymbol"
    for sid, side, qty, px, fee, ts, sym in trades.sort("exchangeTime").select(
        pl.col("securityId").cast(pl.String), "transactionType", "tradedQuantity", "tradedPrice", "fees_rs", "exchangeTime", sym_col
    ).iter_rows():
        q_mwh = _qty_mwh(qty)
        is_buy = side == "BUY"
        fee = float(fee or 0.0) or leg_fee_rs(float(px), is_buy=is_buy, lots=max(1, round(q_mwh / LOT_MWH)))
        book = books.setdefault(sid, [])
        q = q_mwh if is_buy else -q_mwh
        real = 0.0
        while q != 0 and book and (book[0][0] > 0) != (q > 0):
            take = min(abs(q), abs(book[0][0]))
            open_sign = 1.0 if book[0][0] > 0 else -1.0
            real += open_sign * take * (float(px) - book[0][1])
            book[0][0] -= open_sign * take
            q += open_sign * take
            if book[0][0] == 0:
                book.pop(0)
        if q != 0:
            book.append([q, float(px)])
        cum_real += real
        cum_fees += fee
        events.append({
            "ts": ts.isoformat(timespec="seconds") if hasattr(ts, "isoformat") else str(ts),
            "symbol": sym, "side": side, "lots": round(q_mwh / LOT_MWH, 2), "px": float(px),
            "fees_rs": round(fee, 2), "realised_rs": round(real, 2), "cum_net_rs": round(cum_real - cum_fees, 2),
        })
    unreal = 0.0
    for sid, book in books.items():
        net_mwh = sum(b[0] for b in book)
        if net_mwh == 0:
            continue
        avg = sum(b[0] * b[1] for b in book) / net_mwh
        mark = marks.get(sid, avg)
        u = sum(b[0] * (mark - b[1]) for b in book)
        unreal += u
        open_pos[sid] = {"net_lots": round(net_mwh / LOT_MWH, 2), "avg_px": round(avg, 2), "mark_px": round(mark, 2), "unrealised_rs": round(u, 2)}
    return {
        "events": events,
        "open": open_pos,
        "realised_gross_rs": round(cum_real, 2),
        "fees_rs": round(cum_fees, 2),
        "unrealised_rs": round(unreal, 2),
        "net_rs": round(cum_real + unreal - cum_fees, 2),
        "n_trades": trades.height,
    }


def refresh_trade_log(ex: DhanExCom, today: dt.date | None = None, path: Path = TRADES_PATH) -> pl.DataFrame:
    """Pull recent fills into the append-only log (full history since contract launch on first run)."""
    today = today or dt.date.today()
    since = today - dt.timedelta(days=7) if path.exists() else CONTRACT_LAUNCH
    return update_trade_log(fetch_trades(ex, since, today), path)


def snapshot_live_pnl(today: dt.date | None = None) -> dict:
    """Refresh the trade log from Dhan and append one PnL snapshot line; returns the snapshot."""
    ex = DhanExCom()
    trades = refresh_trade_log(ex, today)
    marks = {}
    for p in ex.get_positions():
        if int(p.get("netQty", 0)) != 0:
            sid = str(p.get("securityId"))
            try:  # retried inside get_quote, then the live feed's book
                q = ex.get_quote(sid)
                if q.mid == q.mid and q.mid > 0:  # not NaN
                    marks[sid] = float(q.mid)
            except Exception as exc:  # noqa: BLE001  (closed day or outage: the last traded price)
                last = ex.last_traded(sid)
                if last:
                    marks[sid] = last[0]
                print(f"no quote for {sid} ({exc}); marking at " + (f"last trade {last[0]} ({last[1]})" if last else "cost"), flush=True)
    led = pnl_ledger(trades, marks)
    snap = {"ts": dt.datetime.now().isoformat(timespec="seconds"), **{k: v for k, v in led.items() if k != "events"}}
    SNAPSHOTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SNAPSHOTS_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(snap) + "\n")
    return snap


# --------------------------------------------------------------------------------------------------
# Month-to-date curve (resets on the 1st of the current month; carried positions re-marked at month start)
# --------------------------------------------------------------------------------------------------

def feed_mids(feed_root: Path, start: dt.date, end: dt.date, sids: set[str]) -> pl.DataFrame:
    """1-minute last L1 mid (fallback LTP) per security from compacted live-feed parquets in [start, end]."""
    files = [
        f for i in range((end - start).days + 1)
        for f in sorted((feed_root / (start + dt.timedelta(days=i)).isoformat()).glob("*.parquet"))
    ]
    if not files or not sids:
        return pl.DataFrame(schema={"security_id": pl.String, "ts": pl.Datetime("us"), "mid": pl.Float64})
    lf = pl.concat(
        [pl.scan_parquet(f).select(pl.col("security_id").cast(pl.String), "recv_ts", "LTP", pl.col("depth").list.first().alias("d0")) for f in files],
        how="vertical_relaxed",
    )
    return (
        lf.filter(pl.col("security_id").is_in(list(sids)))
        .with_columns(
            pl.col("recv_ts").str.to_datetime(strict=False).alias("ts"),
            pl.col("d0").struct.field("bid_price").cast(pl.Float64, strict=False).alias("bid"),
            pl.col("d0").struct.field("ask_price").cast(pl.Float64, strict=False).alias("ask"),
            pl.col("LTP").cast(pl.Float64, strict=False).alias("ltp"),
        )
        .with_columns(
            pl.when((pl.col("bid") > 0) & (pl.col("ask") > 0)).then((pl.col("bid") + pl.col("ask")) / 2).otherwise(pl.col("ltp")).alias("mid")
        )
        .filter(pl.col("mid") > 0)
        .sort("ts")
        .group_by_dynamic("ts", every="1m", group_by="security_id")
        .agg(pl.col("mid").last())
        .collect()
        .select("security_id", pl.col("ts").cast(pl.Datetime("us")), "mid")
        .sort("ts")
    )


MARK_SCHEMA = {"security_id": pl.String, "ts": pl.Datetime("us"), "mid": pl.Float64}


def candle_closes(client: object, sids: set[str], start: dt.date, end: dt.date) -> pl.DataFrame:
    """Dhan 1-minute candle closes (IST, minute start) per contract: fills minutes the live feed missed."""
    frames = []
    for sid in sorted(sids):
        r = client.intraday_minute_data(sid, "MCX_COMM", "FUTCOM", start.isoformat(), end.isoformat(), 1)
        d = r.get("data") if isinstance(r, dict) else None
        if r.get("status") != "success" or not isinstance(d, dict) or not d.get("timestamp"):
            continue
        frames.append(
            pl.DataFrame({"t": d["timestamp"], "mid": d["close"]}, schema={"t": pl.Float64, "mid": pl.Float64}).select(
                pl.lit(sid).alias("security_id"),
                pl.from_epoch(pl.col("t").cast(pl.Int64), time_unit="s").dt.replace_time_zone("UTC").dt.convert_time_zone("Asia/Kolkata")
                .dt.replace_time_zone(None).cast(pl.Datetime("us")).alias("ts"),
                "mid",
            )
        )
    return pl.concat(frames).filter(pl.col("mid") > 0).sort("ts") if frames else pl.DataFrame(schema=MARK_SCHEMA)


def fill_mark_gaps(primary: pl.DataFrame, fallback: pl.DataFrame) -> pl.DataFrame:
    """Keep every primary (feed mid) minute; add fallback (candle close) rows only for minutes the primary lacks."""
    if fallback.is_empty():
        return primary
    keyed = primary.with_columns(pl.col("ts").dt.truncate("1m").alias("_m"))
    extra = fallback.with_columns(pl.col("ts").dt.truncate("1m").alias("_m")).join(keyed.select("security_id", "_m"), on=["security_id", "_m"], how="anti")
    return pl.concat([primary, extra.drop("_m")], how="vertical_relaxed").sort("ts")


def _fifo_states(trades: pl.DataFrame) -> pl.DataFrame:
    """Per-fill FIFO state: realised & fee on the fill, and the contract's open MWh / open cost after it."""
    rows = []
    books: dict[str, list[list[float]]] = {}
    for sid, side, qty, px, fee, ts in trades.sort("exchangeTime").select(
        pl.col("securityId").cast(pl.String), "transactionType", "tradedQuantity", "tradedPrice", "fees_rs", "exchangeTime"
    ).iter_rows():
        q_mwh = _qty_mwh(qty)
        is_buy = side == "BUY"
        fee = float(fee or 0.0) or leg_fee_rs(float(px), is_buy=is_buy, lots=max(1, round(q_mwh / LOT_MWH)))
        book = books.setdefault(sid, [])
        q = q_mwh if is_buy else -q_mwh
        real = 0.0
        while q != 0 and book and (book[0][0] > 0) != (q > 0):
            take = min(abs(q), abs(book[0][0]))
            open_sign = 1.0 if book[0][0] > 0 else -1.0
            real += open_sign * take * (float(px) - book[0][1])
            book[0][0] -= open_sign * take
            q += open_sign * take
            if book[0][0] == 0:
                book.pop(0)
        if q != 0:
            book.append([q, float(px)])
        rows.append({
            "ts": ts, "security_id": sid, "side": side, "lots": round(q_mwh / LOT_MWH, 2), "px": float(px),
            "realised_rs": real, "fees_rs": fee,
            "open_mwh": sum(b[0] for b in book), "open_cost": sum(b[0] * b[1] for b in book),
        })
    return pl.DataFrame(rows, schema_overrides={"ts": pl.Datetime("us")}) if rows else pl.DataFrame()


def month_pnl_curve(
    trades: pl.DataFrame,
    mids: pl.DataFrame,
    now: dt.datetime,
    now_marks: dict[str, float] | None = None,
    max_points: int = 900,
) -> dict:
    """Month-to-date net PnL over time for the month containing `now` (starts afresh on the 1st).

    net(t) = Σ realised(fills in month ≤ t) − Σ fees(fills in month ≤ t) + Σ_contract [MTM(t) − MTM(month start)],
    with MTM = open_mwh × mid − open_cost, so a position carried into the month only counts this month's move.
    """
    m0 = dt.datetime(now.year, now.month, 1)
    empty = {"month": m0.strftime("%Y-%m"), "points": [], "events": [], "net_rs": 0.0, "realised_rs": 0.0, "fees_rs": 0.0, "mtm_rs": 0.0, "n_trades": 0}
    st = _fifo_states(trades) if not trades.is_empty() else pl.DataFrame()
    marks = now_marks or {}
    live = pl.DataFrame(
        {"security_id": list(marks), "ts": [now] * len(marks), "mid": [float(v) for v in marks.values()]},
        schema={"security_id": pl.String, "ts": pl.Datetime("us"), "mid": pl.Float64},
    )
    px = pl.concat([mids.filter(pl.col("ts") >= m0), live]).sort("ts") if not mids.is_empty() or marks else live
    month_ev = st.filter(pl.col("ts") >= m0) if not st.is_empty() else st
    if st.is_empty():
        return empty

    # Timeline: month start, every fill this month, every price minute, now.
    grid = pl.concat([
        pl.DataFrame({"ts": [m0, now]}, schema={"ts": pl.Datetime("us")}),
        month_ev.select("ts"),
        px.select("ts"),
    ]).unique().sort("ts")

    cum = month_ev.select("ts", pl.col("realised_rs").cum_sum().alias("cum_real"), pl.col("fees_rs").cum_sum().alias("cum_fees"))
    curve = grid.join_asof(cum, on="ts", strategy="backward").with_columns(pl.col("cum_real", "cum_fees").fill_null(0.0))
    curve = curve.with_columns(pl.lit(0.0).alias("mtm"))
    for sid in st["security_id"].unique().to_list():
        s_st = st.filter(pl.col("security_id") == sid).select("ts", "open_mwh", "open_cost")
        s_px = px.filter(pl.col("security_id") == sid).select("ts", "mid")
        g = (
            grid.join_asof(s_st, on="ts", strategy="backward")
            .join_asof(s_px, on="ts", strategy="backward")
            .with_columns(pl.col("open_mwh", "open_cost").fill_null(0.0))
        )
        avg = pl.when(pl.col("open_mwh") != 0).then(pl.col("open_cost") / pl.col("open_mwh")).otherwise(0.0)
        g = g.with_columns(pl.coalesce(pl.col("mid"), avg).alias("mark")).with_columns(
            (pl.col("open_mwh") * pl.col("mark") - pl.col("open_cost")).alias("mtm_s")
        )
        # Re-mark a carried position at the first price seen this month.
        open0 = g.filter(pl.col("ts") == m0)
        base = 0.0
        if open0.height and float(open0["open_mwh"][0]) != 0:
            first_px = s_px.filter(pl.col("ts") >= m0)
            p0 = float(first_px["mid"][0]) if first_px.height else float(open0["mark"][0])
            base = float(open0["open_mwh"][0]) * p0 - float(open0["open_cost"][0])
        curve = curve.with_columns((pl.col("mtm") + g["mtm_s"] - base).alias("mtm"))
    curve = curve.with_columns((pl.col("cum_real") - pl.col("cum_fees") + pl.col("mtm")).alias("net")).filter(pl.col("ts") <= now)

    # Thin by age so zoomed views stay sharp: every minute today, every 3rd over the past week, ~max_points/3 before.
    # Fills, the month start and the last point are always kept; flat stretches (net unchanged) are dropped.
    keep = pl.col("ts").is_in(list(set(month_ev["ts"].to_list()) | {curve["ts"][-1], m0}))
    curve = curve.filter(keep | (pl.col("net").round(1) != pl.col("net").round(1).shift(1)).fill_null(True))
    day0 = dt.datetime.combine(now.date(), dt.time(0))
    old = curve.filter(pl.col("ts") < day0 - dt.timedelta(days=7)).height
    old_step = max(1, old // max(1, max_points // 3))
    curve = curve.with_row_index("_i").filter(
        keep
        | (pl.col("ts") >= day0)
        | ((pl.col("ts") >= day0 - dt.timedelta(days=7)) & (pl.col("_i") % 3 == 0))
        | (pl.col("_i") % old_step == 0)
    ).drop("_i")

    last = curve.tail(1)
    pts = curve.select(
        pl.col("ts").dt.strftime("%Y-%m-%dT%H:%M:%S"),
        pl.col("net").round(1), pl.col("cum_real").round(1).alias("real"),
        pl.col("cum_fees").round(1).alias("fees"), pl.col("mtm").round(1),
    ).to_dicts()
    evs = month_ev.select(
        pl.col("ts").dt.strftime("%Y-%m-%dT%H:%M:%S"), "side", "lots", "px",
        pl.col("fees_rs").round(2), pl.col("realised_rs").round(2),
    ).to_dicts()
    return {
        "month": m0.strftime("%Y-%m"),
        "points": pts,
        "events": evs,
        "net_rs": round(float(last["net"][0]), 2),
        "realised_rs": round(float(last["cum_real"][0]), 2),
        "fees_rs": round(float(last["cum_fees"][0]), 2),
        "mtm_rs": round(float(last["mtm"][0]), 2),
        "n_trades": month_ev.height,
    }
