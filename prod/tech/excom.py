"""Exchange Communication (`ExCom`) — fail-closed DhanHQ wrapper for MCX ELECDMBL.

Design principles (safety-first, never misused):
  1. `dry_run=True` by default. Live order submission requires BOTH `dry_run=False`
     AND explicit `confirm="LIVE"`.
  2. Product type is locked to `MARGIN` (Normal/carryforward) — `INTRADAY` is
     rejected so overnight MorningPulse trades are never auto-squared off.
  3. Pre-trade live checks before every order:
       - Kill switch (`EXCOM_KILL_SWITCH=1` or `data/prod_runs/KILL_SWITCH`)
       - `ELECDMBL` futures contract whitelist & non-expired check
       - Max lots per order & max net position check via live `get_positions()`
       - Live L1 Bid/Ask spread cap & fat-finger limit-price band vs live mid
       - Open/pending duplicate-order guard via live `get_order_list()`
  4. Every action and rejection is appended to `data/prod_runs/excom_audit.jsonl`
     without ever recording credentials.
  5. All Dhan traffic goes over IPv4: Dhan accepts orders only from the whitelisted static IPv4
     (65.21.104.54 on Hetzner), and Python would otherwise prefer the server's IPv6 address.
"""

from __future__ import annotations

import datetime as dt
import io
import json
import os
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import socket

import polars as pl
import requests
import urllib3.util.connection
from dhanhq import DhanContext, dhanhq

from prod.tech.config import DATA_DIR, PROD_REPORTS_DIR, REPO_ROOT

urllib3.util.connection.allowed_gai_family = lambda: socket.AF_INET  # see 5. above

SCRIP_MASTER_URL = "https://images.dhan.co/api-data/api-scrip-master.csv"
SCRIP_CACHE_PATH = DATA_DIR / "dhan_elecdmbl_scrips.json"
AUDIT_LOG_PATH = PROD_REPORTS_DIR / "excom_audit.jsonl"
KILL_SWITCH_PATH = PROD_REPORTS_DIR / "KILL_SWITCH"
FEED_BOOK_PATH = DATA_DIR / "mcx" / "live_feed" / "book.json"  # written by live_feed every 2 s
FEED_HEARTBEAT_MAX_S = 30.0   # the feed process must have written book.json this recently
QUOTE_RETRY_S = (2.0, 5.0, 10.0)  # REST quote retries (Dhan market data returns 502 / empty bodies in outages)
REST_DOWN_S = 60.0            # after REST quotes failed, go straight to the feed for this long

SideType = Literal["BUY", "SELL"]
OrderType = Literal["LIMIT", "MARKET"]


@dataclass(frozen=True)
class ExComLimits:
    """Hard safety limits enforced on every order."""

    max_lots_per_order: int = 1
    max_net_lots: int = 1
    max_spread_rs_mwh: float = 15.0
    max_slippage_from_mid_rs: float = 25.0
    allow_market_orders: bool = False


@dataclass(frozen=True)
class LiveQuote:
    """Normalized L1 quote snapshot for an MCX ELECDMBL contract."""

    security_id: str
    trading_symbol: str
    ltp: float
    bid: float
    ask: float
    spread: float
    mid: float
    prev_close: float
    volume: int
    oi: int
    last_trade_time: str  # "dd/mm/yyyy HH:MM:SS" from Dhan REST; "" from the feed (its packets carry no date)
    source: str = "dhan"  # "dhan" (REST quote) or "feed" (live websocket book)


class ExComError(RuntimeError):
    """Raised when a safety guard, credential check, or DhanHQ API call fails."""


def _load_dotenv(env_path: Path = REPO_ROOT / ".env", override: bool = False) -> None:
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        if override:
            os.environ[k.strip()] = v.strip()
        else:
            os.environ.setdefault(k.strip(), v.strip())


def load_elecdmbl_scrips(refresh: bool = False) -> dict[str, dict]:
    """Return `{security_id: metadata}` for active MCX ELECDMBL futures."""
    if SCRIP_CACHE_PATH.exists() and not refresh:
        cached = json.loads(SCRIP_CACHE_PATH.read_text(encoding="utf-8"))
        if cached.get("date") == dt.date.today().isoformat() and cached.get("scrips"):
            return cached["scrips"]

    req = urllib.request.Request(SCRIP_MASTER_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read()
    df = pl.read_csv(io.BytesIO(raw), infer_schema_length=1000, ignore_errors=True)
    sub = df.filter(
        (pl.col("SEM_EXM_EXCH_ID") == "MCX")
        & pl.col("SEM_TRADING_SYMBOL").str.contains("ELECDMBL")
        & pl.col("SEM_TRADING_SYMBOL").str.ends_with("-FUT")
    )
    scrips: dict[str, dict] = {}
    for r in sub.iter_rows(named=True):
        sid = str(r["SEM_SMST_SECURITY_ID"])
        scrips[sid] = {
            "security_id": sid,
            "trading_symbol": str(r["SEM_TRADING_SYMBOL"]),
            "expiry": str(r["SEM_EXPIRY_DATE"]),
            "lot_units": float(r["SEM_LOT_UNITS"]),
        }
    SCRIP_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    SCRIP_CACHE_PATH.write_text(
        json.dumps({"date": dt.date.today().isoformat(), "scrips": scrips}, indent=2),
        encoding="utf-8",
    )
    return scrips


def delivery_month_contract(trade_date: dt.date) -> dict | None:
    """Scrip of the ELECDMBL contract delivering in `trade_date`'s month and not yet expired, else None."""
    for scrip in load_elecdmbl_scrips().values():
        exp = dt.date.fromisoformat(str(scrip["expiry"])[:10])
        if (exp.year, exp.month) == (trade_date.year, trade_date.month) and exp > trade_date:
            return {**scrip, "expiry_date": exp}
    return None


def feed_quote(security_id: str, trading_symbol: str = "") -> tuple[LiveQuote | None, str]:
    """Top of book from the live websocket feed (book.json), or (None, why not).

    Valid only if the feed process is alive (heartbeat < FEED_HEARTBEAT_MAX_S old), its socket is connected, and the
    book arrived on that connection. How old the last packet is does not matter: a quiet market sends nothing,
    and the connection's opening snapshot stays current until something changes.
    """
    try:
        rec = json.loads(FEED_BOOK_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, f"no book file ({type(exc).__name__})"
    age = (dt.datetime.now() - dt.datetime.fromisoformat(rec["updated"])).total_seconds()
    if age > FEED_HEARTBEAT_MAX_S:
        return None, f"feed heartbeat {age:.0f}s old (feed process down?)"
    if not rec.get("connected_since"):
        return None, f"feed disconnected ({rec.get('last_error')})"
    b = (rec.get("book") or {}).get(str(security_id))
    if not b or b["recv_ts"] < rec["connected_since"]:
        return None, "no book for this contract on the current connection"
    bid, ask = float(b["bid"]), float(b["ask"])
    if not (bid > 0 and ask >= bid):
        return None, f"one-sided feed book (bid {bid}, ask {ask})"
    return LiveQuote(security_id=str(security_id), trading_symbol=trading_symbol, ltp=float(b.get("ltp") or 0),
                     bid=bid, ask=ask, spread=ask - bid, mid=0.5 * (bid + ask), prev_close=float(b.get("prev_close") or 0),
                     volume=int(b.get("volume") or 0), oi=0, last_trade_time="", source="feed"), "ok"


class DhanExCom:
    """Fail-closed Exchange Communication wrapper for DhanHQ MCX ELECDMBL."""

    EXCHANGE_SEGMENT = "MCX_COMM"
    PRODUCT_TYPE = "MARGIN"  # Locked to Normal/Carryforward; never INTRADAY.

    def __init__(
        self,
        limits: ExComLimits | None = None,
        *,
        audit_path: Path = AUDIT_LOG_PATH,
    ) -> None:
        _load_dotenv()
        client_id = os.environ.get("DHAN_CLIENT_ID", "").strip()
        access_token = os.environ.get("DHAN_ACCESS_TOKEN", "").strip()
        if not client_id or not access_token:
            raise ExComError("Missing DHAN_CLIENT_ID or DHAN_ACCESS_TOKEN in environment / .env")

        self.limits = limits or ExComLimits()
        self.audit_path = audit_path
        self._client = dhanhq(DhanContext(client_id, access_token))
        self._scrips = load_elecdmbl_scrips()
        self._last_quote_ts: float = 0.0
        self._rest_down_until: float = 0.0
        self.last_quote_error: str | None = None

    def _audit(self, event: str, payload: dict) -> None:
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        rec = {"ts": dt.datetime.now().isoformat(timespec="seconds"), "event": event, **payload}
        with self.audit_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")

    def _assert_live_allowed(self, dry_run: bool, confirm: str | None) -> None:
        if dry_run:
            return
        if confirm != "LIVE":
            raise ExComError("Live execution blocked: pass dry_run=False AND confirm='LIVE'.")
        if os.environ.get("EXCOM_KILL_SWITCH", "") == "1" or KILL_SWITCH_PATH.exists():
            raise ExComError("Kill switch active — all live order placements are blocked.")

    def _validate_security(self, security_id: str) -> dict:
        sid = str(security_id).strip()
        if sid not in self._scrips:
            self._scrips = load_elecdmbl_scrips(refresh=True)
        if sid not in self._scrips:
            raise ExComError(f"Security {sid!r} is not an active MCX ELECDMBL futures contract.")
        meta = self._scrips[sid]
        exp_date = dt.date.fromisoformat(meta["expiry"][:10])
        if dt.date.today() > exp_date:
            raise ExComError(f"Contract {meta['trading_symbol']} expired on {exp_date}.")
        return meta

    def get_quote(self, security_id: str, retry: bool = True) -> LiveQuote:
        """Live L1 Bid/Ask/LTP for an active ELECDMBL contract.

        Dhan's REST quote first (retried: its market-data servers sometimes answer 502 or an empty body); if that
        keeps failing, the live websocket book (see feed_quote). Raises ExComError only when neither has a quote.
        """
        meta = self._validate_security(security_id)
        rest_err = "skipped: REST quotes failed in the last minute"
        if time.monotonic() >= self._rest_down_until:
            for wait in (0.0, *(QUOTE_RETRY_S if retry else ())):
                time.sleep(wait)
                try:
                    q = self._rest_quote(security_id, meta)
                    self.last_quote_error = None
                    return q
                except ExComError as exc:
                    rest_err = str(exc)
            self._rest_down_until = time.monotonic() + REST_DOWN_S
        q, feed_err = feed_quote(security_id, meta["trading_symbol"])
        self.last_quote_error = f"REST: {rest_err[:160]}" + ("" if q else f"; feed: {feed_err}")
        if q is None:
            raise ExComError(f"No quote for {meta['trading_symbol']}: Dhan REST {rest_err[:200]}; live feed {feed_err}")
        self._audit("QUOTE_FROM_FEED", {"security_id": str(security_id), "bid": q.bid, "ask": q.ask, "rest_error": rest_err[:200]})
        return q

    def _rest_quote(self, security_id: str, meta: dict) -> LiveQuote:
        wait_s = 1.1 - (time.monotonic() - self._last_quote_ts)  # Dhan allows ~1 quote request per second
        if wait_s > 0:
            time.sleep(wait_s)
        self._last_quote_ts = time.monotonic()
        try:
            resp = self._client.quote_data(securities={self.EXCHANGE_SEGMENT: [int(security_id)]})
            q = resp["data"]["data"][self.EXCHANGE_SEGMENT][str(security_id)] if resp.get("status") == "success" else None
        except Exception as exc:  # noqa: BLE001  (network errors, malformed payloads)
            raise ExComError(f"Dhan quote_data error: {type(exc).__name__}: {exc}") from exc
        if not q:
            raise ExComError(f"Dhan quote_data failed: {resp}")
        buys = q.get("depth", {}).get("buy") or []
        sells = q.get("depth", {}).get("sell") or []
        bid = float(buys[0]["price"]) if buys else 0.0
        ask = float(sells[0]["price"]) if sells else 0.0
        return LiveQuote(
            security_id=str(security_id),
            trading_symbol=meta["trading_symbol"],
            ltp=float(q.get("last_price", 0.0)),
            bid=bid,
            ask=ask,
            spread=ask - bid if (bid > 0 and ask > 0) else float("nan"),
            mid=0.5 * (bid + ask) if (bid > 0 and ask > 0) else float("nan"),
            prev_close=float(q.get("ohlc", {}).get("close", 0.0)),
            volume=int(q.get("volume", 0)),
            oi=int(q.get("oi", 0)),
            last_trade_time=str(q.get("last_trade_time", "")),
        )

    def last_traded(self, security_id: str, days_back: int = 10) -> tuple[float, str] | None:
        """(last 1-minute candle close, its IST time) over the past `days_back` days: a price for closed days and
        quote outages. Not for orders (no bid/ask)."""
        today = dt.date.today()
        try:
            r = self._client.intraday_minute_data(str(security_id), self.EXCHANGE_SEGMENT, "FUTCOM",
                                                  (today - dt.timedelta(days=days_back)).isoformat(),
                                                  (today + dt.timedelta(days=1)).isoformat(), 1)
        except Exception:  # noqa: BLE001
            return None
        d = r.get("data") if isinstance(r, dict) else None
        if not isinstance(d, dict) or not d.get("timestamp"):
            return None
        pairs = [(t, c) for t, c in zip(d["timestamp"], d["close"]) if c and float(c) > 0]
        if not pairs:
            return None
        t, c = pairs[-1]
        ist = dt.timezone(dt.timedelta(hours=5, minutes=30))
        return float(c), dt.datetime.fromtimestamp(float(t), ist).strftime("%d/%m/%Y %H:%M")

    def traded_today(self, security_id: str, day: dt.date) -> bool | None:
        """Did the contract trade on `day`? From Dhan's 1-minute candles (a separate service from quotes).
        None when that API fails too (unknown)."""
        try:
            r = self._client.intraday_minute_data(str(security_id), self.EXCHANGE_SEGMENT, "FUTCOM",
                                                  day.isoformat(), (day + dt.timedelta(days=1)).isoformat(), 1)
        except Exception:  # noqa: BLE001
            return None
        d = r.get("data") if isinstance(r, dict) else None
        if not isinstance(r, dict) or r.get("status") != "success":
            return None
        ts = (d or {}).get("timestamp") if isinstance(d, dict) else None
        if not ts:
            return False
        ist = dt.timezone(dt.timedelta(hours=5, minutes=30))
        return any(dt.datetime.fromtimestamp(float(t), ist).date() == day for t in ts)

    def get_positions(self) -> list[dict]:
        """Return active MCX ELECDMBL positions."""
        resp = self._client.get_positions()
        if resp.get("status") != "success":
            raise ExComError(f"Dhan get_positions failed: {resp}")
        return [p for p in (resp.get("data") or []) if "ELECDMBL" in str(p.get("tradingSymbol", ""))]

    def get_orders(self) -> list[dict]:
        """Return today's MCX ELECDMBL orders."""
        resp = self._client.get_order_list()
        if resp.get("status") != "success":
            raise ExComError(f"Dhan get_order_list failed: {resp}")
        return [o for o in (resp.get("data") or []) if "ELECDMBL" in str(o.get("tradingSymbol", ""))]

    def orders_allowed(self) -> tuple[bool, str]:
        """Ask Dhan whether it accepts orders from this machine (static-IP whitelist), without placing one."""
        h = {"access-token": os.environ["DHAN_ACCESS_TOKEN"], "client-id": os.environ["DHAN_CLIENT_ID"], "Accept": "application/json"}
        try:
            r = requests.get("https://api.dhan.co/v2/ip/getIP", headers=h, timeout=15).json()
        except Exception as exc:  # noqa: BLE001
            return False, f"IP check failed: {exc}"
        ok = bool(r.get("ordersAllowed")) and r.get("detectedIP") in (r.get("primaryIP"), r.get("secondaryIP"))
        return ok, f"detected {r.get('detectedIP')}, whitelisted {r.get('primaryIP')}/{r.get('secondaryIP')}, ordersAllowed={r.get('ordersAllowed')}"

    def place_order(
        self,
        *,
        security_id: str,
        side: SideType,
        lots: int,
        limit_px: float,
        order_type: OrderType = "LIMIT",
        tag: str = "MorningPulse",
        dry_run: bool = True,
        confirm: str | None = None,
    ) -> dict:
        """Validate all risk/quote/duplicate guards and place (or simulate) an order."""
        sid = str(security_id).strip()
        try:
            self._assert_live_allowed(dry_run, confirm)
            meta = self._validate_security(sid)

            if side not in ("BUY", "SELL"):
                raise ExComError(f"Invalid side={side!r}")
            if lots < 1 or lots > self.limits.max_lots_per_order:
                raise ExComError(f"lots={lots} outside [1, {self.limits.max_lots_per_order}]")
            if order_type == "MARKET" and not self.limits.allow_market_orders:
                raise ExComError("MARKET orders are disabled by ExComLimits; use LIMIT.")

            # Net position cap check
            positions = self.get_positions()
            cur_net = sum(int(p.get("netQty", 0)) for p in positions if str(p.get("securityId")) == sid)
            delta = lots if side == "BUY" else -lots
            if abs(cur_net + delta) > self.limits.max_net_lots:
                raise ExComError(
                    f"Order would breach max_net_lots={self.limits.max_net_lots}: current={cur_net}, delta={delta}"
                )

            # Duplicate pending order check
            pending_states = {"PENDING", "TRANSIT", "PART_TRADED"}
            for o in self.get_orders():
                if (
                    str(o.get("securityId")) == sid
                    and str(o.get("transactionType")) == side
                    and str(o.get("orderStatus")) in pending_states
                ):
                    raise ExComError(f"Duplicate pending {side} order already open: {o.get('orderId')}")

            # Live quote & fat-finger price check
            q = self.get_quote(sid)
            if q.bid <= 0 or q.ask <= 0 or q.ask < q.bid:
                raise ExComError(f"Invalid live L1 quote: bid={q.bid}, ask={q.ask}")
            if q.spread > self.limits.max_spread_rs_mwh:
                raise ExComError(f"Live spread ₹{q.spread:.1f} > max ₹{self.limits.max_spread_rs_mwh:.1f}/MWh")
            px = round(float(limit_px))
            if abs(px - q.mid) > self.limits.max_slippage_from_mid_rs:
                raise ExComError(
                    f"Limit px ₹{px} deviates ₹{abs(px - q.mid):.1f} from live mid ₹{q.mid:.1f} "
                    f"(max ₹{self.limits.max_slippage_from_mid_rs:.1f})"
                )

            req_summary = {
                "security_id": sid,
                "trading_symbol": meta["trading_symbol"],
                "exchange_segment": self.EXCHANGE_SEGMENT,
                "product_type": self.PRODUCT_TYPE,
                "side": side,
                "lots": lots,
                "order_type": order_type,
                "limit_px": px,
                "live_bid": q.bid,
                "live_ask": q.ask,
                "tag": tag,
                "dry_run": dry_run,
            }
            if dry_run:
                self._audit("PLACE_ORDER_DRY_RUN", req_summary)
                return {"status": "dry_run", "order": req_summary}

            resp = self._client.place_order(
                security_id=sid,
                exchange_segment=self.EXCHANGE_SEGMENT,
                transaction_type=side,
                quantity=lots,
                order_type=order_type,
                product_type=self.PRODUCT_TYPE,
                price=px,
                validity="DAY",
                tag=tag[:20],
            )
            self._audit("PLACE_ORDER_LIVE", {**req_summary, "response": resp})
            if resp.get("status") != "success":
                raise ExComError(f"Dhan place_order failed: {resp}")
            return resp
        except ExComError as exc:
            self._audit("PLACE_ORDER_REJECTED", {"security_id": sid, "side": side, "lots": lots, "error": str(exc)})
            raise

    def modify_order(self, order_id: str, *, lots: int, limit_px: float, dry_run: bool = True, confirm: str | None = None) -> dict:
        """Re-price a pending LIMIT order (same kill-switch / LIVE confirmation as place_order)."""
        oid = str(order_id).strip()
        self._assert_live_allowed(dry_run, confirm)
        if dry_run:
            self._audit("MODIFY_ORDER_DRY_RUN", {"order_id": oid, "limit_px": limit_px})
            return {"status": "dry_run", "order_id": oid}
        resp = self._client.modify_order(oid, "LIMIT", "", lots, round(float(limit_px)), 0, 0, "DAY")
        self._audit("MODIFY_ORDER_LIVE", {"order_id": oid, "limit_px": limit_px, "response": resp})
        if resp.get("status") != "success":
            raise ExComError(f"Dhan modify_order failed: {resp}")
        return resp

    def cancel_order(
        self,
        order_id: str,
        *,
        dry_run: bool = True,
        confirm: str | None = None,
    ) -> dict:
        """Withdraw/cancel an open order (requires dry_run=False and confirm='LIVE')."""
        oid = str(order_id).strip()
        if dry_run:
            self._audit("CANCEL_ORDER_DRY_RUN", {"order_id": oid})
            return {"status": "dry_run", "order_id": oid}
        if confirm != "LIVE":
            raise ExComError("Live cancel blocked: pass dry_run=False AND confirm='LIVE'.")
        resp = self._client.cancel_order(oid)
        self._audit("CANCEL_ORDER_LIVE", {"order_id": oid, "response": resp})
        if resp.get("status") != "success":
            raise ExComError(f"Dhan cancel_order failed: {resp}")
        return resp
