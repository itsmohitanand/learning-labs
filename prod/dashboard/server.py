"""Lightweight stdlib HTTP + JSON API server for the MorningPulse Vue.js live PnL dashboard.

Reads:
  - Live quote, positions, and orders via `prod.tech.excom.DhanExCom` (cached 2s to respect 1 req/s limit)
  - Live intraday ticks from `data/mcx/live_feed/YYYY-MM-DD/raw_packets.jsonl`
  - IEX DAM MTD DDR from `data/iex/dam_daily.parquet`
  - Latest MorningPulse forecast from `data/prod_runs/signal_YYYY-MM-DD.json` (or computes live)

Usage:
  .venv/bin/python -m prod.dashboard.server --port 8765
"""

from __future__ import annotations

import argparse
import base64
import dataclasses
import datetime as dt
import hmac
import json
import os
import shutil
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import polars as pl

from prod.tech.config import DATA_DIR, IEX_DIR, PROD_REPORTS_DIR, REPO_ROOT
from prod.tech.costs import CONTRACT, exact_leg_fees_rs
from prod.tech.excom import KILL_SWITCH_PATH, DhanExCom, ExComError, _load_dotenv
from prod.tech.autotrade.state import load_position
from prod.tech.pnl_log import TRADES_PATH, candle_closes, feed_mids, fill_mark_gaps, month_pnl_curve, refresh_trade_log
from prod.tech.mcx_calendar import holidays_ahead
from prod.tech.gcs_sync import INPUT_FILES, SYNC_STATUS_PATH, inspect_input_file, sync_all_inputs

DASHBOARD_DIR = Path(__file__).resolve().parent
FRONT_SECURITY_ID = "584325"  # ELECDMBL-30Dec2026-FUT


class StateProvider:
    """Thread-safe state aggregator with 2s Dhan REST cache."""

    def __init__(self, security_id: str = FRONT_SECURITY_ID) -> None:
        self.security_id = security_id
        self._lock = threading.Lock()
        self._excom: DhanExCom | None = None
        self._last_dhan_ts: float = 0.0
        self._dhan_cache: dict = {}
        self._live_pts: list[dict] = []
        self._pnl_trades: pl.DataFrame | None = None
        self._pnl_ts: float = 0.0
        self._pnl_sig: tuple | None = None
        self._pnl_refreshing = False
        self._pnl_error: str | None = None
        self._closed_note: tuple[float, dict] | None = None

    def _get_excom(self) -> DhanExCom:
        if self._excom is None:
            self._excom = DhanExCom()
        return self._excom

    def _dhan_snapshot(self) -> dict:
        now = time.monotonic()
        with self._lock:
            if self._dhan_cache and (now - self._last_dhan_ts) < 2.5:
                return self._dhan_cache
            try:
                ex = self._get_excom()
                positions = ex.get_positions()
                orders = ex.get_orders()
                q, quote_note = None, None
                try:
                    q = ex.get_quote(self.security_id, retry=False)  # no retry here: the page polls every few seconds
                except ExComError as exc:
                    quote_note = self._closed_day_note(ex, exc)
                self._dhan_cache = {
                    "ok": True,
                    "error": None,
                    "quote_note": quote_note,
                    "quote": None if q is None else {
                        "security_id": q.security_id,
                        "trading_symbol": q.trading_symbol,
                        "ltp": q.ltp,
                        "bid": q.bid,
                        "ask": q.ask,
                        "spread": q.spread,
                        "mid": q.mid,
                        "prev_close": q.prev_close,
                        "volume": q.volume,
                        "oi": q.oi,
                        "last_trade_time": q.last_trade_time,
                        "source": q.source,
                    },
                    "positions": positions,
                    "orders": orders,
                }
                if q is None:
                    self._last_dhan_ts = time.monotonic()
                    return self._dhan_cache
                if q.mid > 0:
                    now_dt = dt.datetime.now()
                    if self._live_pts and self._live_pts[-1]["dt"][:10] != now_dt.date().isoformat():
                        self._live_pts = []  # new trading day: never carry yesterday's points into today's chart
                    self._live_pts.append({
                        "dt": now_dt.isoformat(timespec="seconds"),
                        "ts": now_dt.strftime("%H:%M:%S"),
                        "px": round(q.mid, 2),
                        "ltp": q.ltp,
                        "bid": q.bid,
                        "ask": q.ask,
                    })
                    if len(self._live_pts) > 360:
                        self._live_pts = self._live_pts[-360:]
                self._last_dhan_ts = time.monotonic()
            except Exception as exc:
                _load_dotenv(override=True)
                self._excom = None  # reload fresh DHAN_ACCESS_TOKEN on next call
                if not self._dhan_cache:
                    self._dhan_cache = {"ok": False, "error": str(exc), "quote": None, "positions": [], "orders": []}
                else:
                    self._dhan_cache = {**self._dhan_cache, "ok": False, "error": str(exc)}
            return self._dhan_cache

    def _closed_day_note(self, ex: DhanExCom, exc: Exception) -> dict:
        """Quote unavailable: say whether the market is simply closed today, with the last traded price
        (Dhan's quote servers are often down on closed days). Cached for 5 minutes."""
        now = time.monotonic()
        if self._closed_note and now - self._closed_note[0] < 300:
            return self._closed_note[1]
        traded = ex.traded_today(self.security_id, dt.date.today())
        last = ex.last_traded(self.security_id)
        note = {"market": {True: "open", False: "closed"}.get(traded, "unknown"), "error": str(exc)[:300],
                "last_px": last[0] if last else None, "last_at": last[1] if last else None}
        self._closed_note = (now, note)
        return note

    def _mtd_ddr(self) -> dict:
        dam_path = IEX_DIR / "dam_daily.parquet"
        if not dam_path.exists():
            return {}
        today = dt.date.today()
        dam = pl.read_parquet(dam_path).sort("date")
        dec = dam.filter((pl.col("date").dt.year() == today.year) & (pl.col("date").dt.month() == today.month) & (pl.col("date") <= today))
        if dec.is_empty():
            return {}
        mcv_sum = float(dec["mcv_mwh"].sum())
        ddr = float((dec["mcp_rs_mwh"] * dec["mcv_mwh"]).sum() / mcv_sum) if mcv_sum > 0 else 0.0
        today_row = dam.filter(pl.col("date") == today)
        next_row = dam.filter(pl.col("date") == today + dt.timedelta(days=1))
        today_mcp = float(today_row["mcp_rs_mwh"][0]) if not today_row.is_empty() else None
        next_mcp = float(next_row["mcp_rs_mwh"][0]) if not next_row.is_empty() else None
        next_src = "iex_files" if next_mcp is not None else None
        if next_mcp is None:  # the IEX files refresh at 07:50, 14:05, 15:10, 15:55 and 23:45; the DAM15 job fetches it on trading days
            d15 = self._strategies_state().get("dam15") or {}
            if d15.get("dam_tomorrow") and (d15.get("ts") or "")[:10] == today.isoformat():
                next_mcp, next_src = float(d15["dam_tomorrow"]), "dam15_job"
        if today_mcp is None or (next_mcp is None and dt.datetime.now().hour >= 12):  # gaps, weekends, holidays: ask IEX (cached)
            d0, d1 = self._iex_dams(today)
            today_mcp = today_mcp if today_mcp is not None else d0
            if next_mcp is None and d1 is not None:
                next_mcp, next_src = d1, "iex_live"
        # never stand yesterday's DAM in for today's: without today's, no ΔDAM
        actual_ddam = round(next_mcp - today_mcp, 2) if next_mcp is not None and today_mcp is not None else None
        return {
            "days_locked": dec.height,
            "latest_dam_date": today.isoformat() if today_mcp is not None else dec["date"][-1].isoformat(),
            "latest_dam_mcp": round(today_mcp, 2) if today_mcp is not None else None,
            "today_dam_mcp": round(today_mcp, 2) if today_mcp is not None else None,
            "mtd_ddr": round(ddr, 2),
            "mcv_sum": mcv_sum,
            "avg_mcv": round(float(dec["mcv_mwh"].mean()), 1),
            "next_dam_date": (today + dt.timedelta(days=1)).isoformat(),
            "next_dam_mcp": round(next_mcp, 2) if next_mcp is not None else None,
            "actual_delta_dam": actual_ddam,
            "next_dam_source": next_src,
        }

    def _iex_dams(self, today: dt.date) -> tuple[float | None, float | None]:
        """Today's and tomorrow's DAM MCP straight from IEX: both found -> kept for the day; else asked again after 5 min."""
        cache = getattr(self, "_dam_cache", None)
        if cache and cache[0] == today and (cache[2] is not None or time.monotonic() - cache[3] < 300):
            return cache[1], cache[2]
        from prod.tech.autotrade.daily import fetch_dam
        d0, d1 = fetch_dam(today)
        self._dam_cache = (today, d0, d1, time.monotonic())
        return d0, d1

    def _feed_points_today(self) -> list[dict]:
        """Front-contract L1 points from today's raw feed, parsed incrementally (only bytes appended since last call).

        The old code re-parsed the whole NDJSON (~130 MB by the evening) on every 2.5 s poll.
        """
        today_str = dt.date.today().isoformat()
        path = DATA_DIR / "mcx" / "live_feed" / today_str / "raw_packets.jsonl"
        fc = getattr(self, "_feed_cache", None)
        if fc is None or fc["date"] != today_str:
            fc = {"date": today_str, "offset": 0, "pts": [], "total": 0}
            self._feed_cache = fc
        if not path.exists():
            return fc["pts"]
        size = path.stat().st_size
        if size < fc["offset"]:  # file was replaced: start over
            fc.update(offset=0, pts=[], total=0)
        if size > fc["offset"]:
            with path.open("rb") as fh:
                fh.seek(fc["offset"])
                chunk = fh.read(size - fc["offset"])
            end = chunk.rfind(b"\n") + 1  # only complete lines; the rest is read next time
            for line in chunk[:end].splitlines():
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if str(r.get("security_id", "")) != self.security_id:
                    continue
                ltp = float(r.get("LTP", 0) or 0)
                depth = r.get("depth") or []
                bid = float(depth[0].get("bid_price", 0) or 0) if depth else 0.0
                ask = float(depth[0].get("ask_price", 0) or 0) if depth else 0.0
                px = 0.5 * (bid + ask) if (bid > 0 and ask > 0) else ltp
                fc["total"] += 1
                if px > 0:
                    rts = str(r.get("recv_ts") or "")
                    fc["pts"].append({"dt": rts[:19], "ts": rts[11:19], "px": round(px, 2), "ltp": ltp, "bid": bid, "ask": ask})
            fc["offset"] += end
        return fc["pts"]

    def _live_series(self, entry_px: float | None, side: int, lots: int) -> dict:
        today_str = dt.date.today().isoformat()
        with self._lock:
            feed_pts = list(self._feed_points_today())
            live = [p for p in self._live_pts if p["dt"].startswith(today_str)]
        last_dt = feed_pts[-1]["dt"] if feed_pts else ""
        pts = feed_pts + [p for p in live if p["dt"] > last_dt]
        total = getattr(self, "_feed_cache", {}).get("total", 0)
        last_recv = pts[-1]["ts"] if pts else None

        def pnl(px: float) -> float:
            return round(side * (px - entry_px) * CONTRACT.lot_mwh * max(1, lots), 1) if (entry_px and side != 0) else 0.0

        if len(pts) > 180:
            step = max(1, len(pts) // 180)
            pts = pts[::step] + ([pts[-1]] if (len(pts) - 1) % step else [])
        return {"points": [{**p, "pnl": pnl(p["px"])} for p in pts], "packet_count": total, "last_recv": last_recv}

    SIGNAL_RULE = "MorningPulse (|μ|·P >= 190)"
    SIGNAL_EXIT_RULE = (
        "Hold through tonight; re-check tomorrow 10:00 IST (exit 10:00 if |μ|·P>=190 disagrees, "
        "keep if >=190 agrees, else Close(t+1))."
    )

    def _signal_info(self) -> dict:
        """Today's MorningPulse signal file, or a PENDING stub (never stale numbers) before the 10:00 IST run."""
        today_str = dt.date.today().isoformat()
        sig_path = PROD_REPORTS_DIR / f"signal_{today_str}.json"
        base = {"rule": self.SIGNAL_RULE, "exit_rule": self.SIGNAL_EXIT_RULE}
        if sig_path.exists():
            return {**base, **json.loads(sig_path.read_text(encoding="utf-8"))}
        return {**base, "trade_date": today_str, "status": "PENDING", "mu_rs_mwh": None}

    def _shap_info(self) -> dict | None:
        """Today's feature attributions (written ~1-2 min after the 10:00 signal), else None."""
        p = PROD_REPORTS_DIR / f"shap_{dt.date.today().isoformat()}.json"
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None

    @staticmethod
    def _entry_px(active: dict | None) -> float | None:
        """The open trade's own entry price: the auto-trader state when it matches Dhan's position.

        Dhan's costPrice averages every fill of the day on that side, so after a closed round trip it mixes the old
        trade's price into the open one (e.g. sells at 6025 and 5951 -> cost 5988), which misstates the open P&L.
        """
        if not active:
            return None
        pos = load_position()
        if pos and str(pos.security_id) == str(active.get("securityId")) and pos.side * pos.lots == int(active["netQty"]):
            return float(pos.entry_px)
        return float(active["costPrice"])

    def get_state(self) -> dict:
        dhan = self._dhan_snapshot()
        q = dhan.get("quote") or {}
        pos_list = dhan.get("positions") or []
        orders = dhan.get("orders") or []
        active = next((p for p in pos_list if int(p.get("netQty", 0)) != 0), None)

        net_qty = int(active["netQty"]) if active else 0
        side = 1 if net_qty > 0 else (-1 if net_qty < 0 else 0)
        lots = abs(net_qty)
        entry_px = self._entry_px(active)
        note = dhan.get("quote_note") or None
        mark_px = float(q.get("mid") or q.get("ltp") or (note or {}).get("last_px") or 0.0)  # closed day: last trade

        gross_rs = 0.0
        est_fee_rs = 0.0
        net_rs = 0.0
        if active and entry_px and mark_px > 0:
            gross_rs = side * (mark_px - entry_px) * CONTRACT.lot_mwh * lots
            e_fee, x_fee = exact_leg_fees_rs(entry_px, mark_px, side, lots=lots)
            est_fee_rs = e_fee + x_fee
            net_rs = gross_rs - est_fee_rs

        ddr = self._mtd_ddr()
        implied_rem = None
        if ddr and mark_px > 0 and ddr.get("avg_mcv", 0) > 0:
            rem_days = max(1, 31 - int(ddr["days_locked"]))
            num = mark_px * (ddr["mcv_sum"] + rem_days * ddr["avg_mcv"]) - ddr["mtd_ddr"] * ddr["mcv_sum"]
            implied_rem = round(num / (rem_days * ddr["avg_mcv"]), 2)

        sig = self._signal_info()
        series = self._live_series(entry_px, side, lots)
        data_tab = self._data_tab_state()

        return {
            "server_time": dt.datetime.now().isoformat(timespec="seconds"),
            "dhan_ok": dhan["ok"],
            "dhan_error": dhan["error"],
            "quote": q,
            "quote_note": note,
            "position": {
                "is_open": bool(active),
                "symbol": active.get("tradingSymbol") if active else q.get("trading_symbol", "ELECDMBL-30Dec2026-FUT"),
                "side": "LONG" if side > 0 else ("SHORT" if side < 0 else "FLAT"),
                "lots": lots,
                "product": active.get("productType") if active else "MARGIN",
                "entry_px": entry_px,
                "mark_px": round(mark_px, 2) if mark_px else None,
                "mark_live": bool(q.get("mid") or q.get("ltp")),  # False: marked at the last trade (no live quote)
                "gross_rs": round(gross_rs, 1),
                "est_fee_rs": round(est_fee_rs, 1),
                "net_rs": round(net_rs, 1),
                "pts_mwh": round(side * (mark_px - entry_px), 2) if (active and entry_px and mark_px) else 0.0,
            },
            "orders": orders,
            "ddr": {**ddr, "implied_rem_dam": implied_rem},
            "holidays_7d": holidays_ahead(dt.date.today()),
            "signal": sig,
            "shap": self._shap_info(),
            "overnight_jump": self._overnight_jump_state(q),
            "week_gap": self._week_gap_state(q),
            "dhan_token": self._dhan_token_state(),
            "system": self._system_state(),
            "kill_switch": KILL_SWITCH_PATH.exists(),
            "strategies": self._strategies_state(),
            "oof_scatter": self._oof_scatter(),
            "pnl": self._pnl_state(dhan, q),
            "series": series,
            "data_tab": data_tab,
        }

    def _oof_scatter(self) -> list[dict]:
        """OOF μ vs realised ΔDAM (MCP(d+1) − MCP(d)), plus live days from signal_*.json.

        Cached on input mtimes because the dashboard polls /api/state every few seconds.
        """
        sc_path = DASHBOARD_DIR / "oof_scatter.json"
        if not sc_path.exists():
            return []
        dam_p = IEX_DIR / "dam_daily.parquet"
        sig_paths = sorted(PROD_REPORTS_DIR.glob("signal_*.json"))
        key = tuple((str(f), f.stat().st_mtime) for f in [sc_path, *sig_paths, *([dam_p] if dam_p.exists() else [])])
        cached = getattr(self, "_oof_cache", None)
        if cached and cached[0] == key:
            return cached[1]

        pts: list[dict] = json.loads(sc_path.read_text(encoding="utf-8"))
        seen = {p["d"] for p in pts}
        new_sigs = [f for f in sig_paths if f.stem.removeprefix("signal_") not in seen]
        if dam_p.exists() and new_sigs:
            ddam = (
                pl.read_parquet(dam_p, columns=["date", "mcp_rs_mwh"])
                .sort("date")
                .select(
                    pl.col("date").cast(pl.String).alias("d"),
                    (pl.col("mcp_rs_mwh").shift(-1) - pl.col("mcp_rs_mwh")).round(1).alias("a"),
                )
                .drop_nulls()
            )
            ddam_map = dict(zip(ddam["d"].to_list(), ddam["a"].to_list()))
            for sp in new_sigs:
                d_s = sp.stem.removeprefix("signal_")
                if d_s not in ddam_map:
                    continue  # actual ΔDAM not published yet
                sig = json.loads(sp.read_text(encoding="utf-8"))
                mu = sig.get("mu_rs_mwh")
                if mu is None:
                    continue
                pts.append({
                    "d": d_s,
                    "p": round(float(mu), 1),
                    "a": ddam_map[d_s],
                    "tr": float(sig.get("joint_score") or 0.0) >= 190.0,
                })
        pts.sort(key=lambda p: p["d"])
        self._oof_cache = (key, pts)
        return pts

    PNL_REFRESH_SEC = 60.0

    def _refresh_pnl(self) -> None:
        try:
            self._pnl_trades = refresh_trade_log(DhanExCom())  # own client: runs off the request thread
            self._pnl_error = None
        except Exception as exc:
            self._pnl_error = str(exc)
        finally:
            self._pnl_ts = time.monotonic()
            self._pnl_refreshing = False

    CANDLE_REFRESH_SEC = 60.0

    def _refresh_candles(self, sids: set[str], m0: dt.date, today: dt.date) -> None:
        try:
            self._candles = (tuple(sorted(sids)), m0, candle_closes(DhanExCom()._client, sids, m0, today))
        except Exception as exc:
            print(f"[dashboard] candle refresh failed: {exc}", flush=True)
        finally:
            self._candles_ts = time.monotonic()
            self._candles_refreshing = False

    def _candle_marks(self, sids: set[str], m0: dt.date, today: dt.date) -> pl.DataFrame:
        """Dhan 1-min candle closes for this month, refreshed every minute off the request thread."""
        cached = getattr(self, "_candles", None)
        fresh = cached is not None and cached[0] == tuple(sorted(sids)) and cached[1] == m0
        if (not fresh or time.monotonic() - getattr(self, "_candles_ts", 0.0) > self.CANDLE_REFRESH_SEC) \
                and sids and not getattr(self, "_candles_refreshing", False):
            self._candles_refreshing = True
            threading.Thread(target=self._refresh_candles, args=(set(sids), m0, today), daemon=True).start()
        return cached[2] if fresh else pl.DataFrame(schema={"security_id": pl.String, "ts": pl.Datetime("us"), "mid": pl.Float64})

    def _month_mids(self, sids: set[str]) -> pl.DataFrame:
        """1-min mids for this month: live-feed parquets (cached on file mtimes) + in-memory quotes, gaps filled by candles."""
        today = dt.date.today()
        m0 = today.replace(day=1)
        root = DATA_DIR / "mcx" / "live_feed"
        files = sorted(f for f in root.glob("*/*.parquet") if f.parent.name >= m0.isoformat())
        key = (tuple(sorted(sids)), tuple((str(f), f.stat().st_mtime) for f in files))
        cached = getattr(self, "_mids_cache", None)
        if not cached or cached[0] != key:
            cached = (key, feed_mids(root, m0, today, sids))
            self._mids_cache = cached
        mids = cached[1]
        if self.security_id in sids and self._live_pts:
            live = pl.DataFrame({
                "security_id": [self.security_id] * len(self._live_pts),
                "ts": [dt.datetime.fromisoformat(p["dt"]) for p in self._live_pts],
                "mid": [float(p["px"]) for p in self._live_pts],
            }, schema={"security_id": pl.String, "ts": pl.Datetime("us"), "mid": pl.Float64})
            mids = pl.concat([mids, live]).unique(subset=["security_id", "ts"], keep="last").sort("ts")
        # minutes with no recorded tick (feed not running here, websocket gaps) fall back to Dhan's 1-min candle close
        return fill_mark_gaps(mids, self._candle_marks(sids, m0, today))

    def _pnl_state(self, dhan: dict, quote: dict) -> dict:
        """Month-to-date live PnL curve (starts afresh on the 1st; realised stays after a position is closed)."""
        sig = (
            tuple(sorted((str(p.get("securityId")), int(p.get("netQty", 0))) for p in dhan.get("positions") or [])),
            len(dhan.get("orders") or []),
        )
        stale = (time.monotonic() - self._pnl_ts) > self.PNL_REFRESH_SEC or sig != self._pnl_sig
        if stale and dhan.get("ok") and not self._pnl_refreshing:
            self._pnl_refreshing = True
            self._pnl_sig = sig
            threading.Thread(target=self._refresh_pnl, daemon=True).start()
        trades = self._pnl_trades
        if trades is None:
            trades = pl.read_parquet(TRADES_PATH) if TRADES_PATH.exists() else pl.DataFrame()
        sids = set(trades["securityId"].cast(pl.String).unique().to_list()) if not trades.is_empty() else set()
        marks = {str(quote["security_id"]): float(quote["mid"])} if quote.get("security_id") and quote.get("mid") else {}
        curve = month_pnl_curve(trades, self._month_mids(sids), dt.datetime.now(), marks)
        return {**curve, "error": self._pnl_error}

    def _overnight_jump_state(self, quote: dict) -> dict:
        oj_path = PROD_REPORTS_DIR / "oj_state.json"
        if not oj_path.exists():
            return {"open_position": None, "last_signal": None, "closed_trades": [], "realized_net_rs": 0.0, "live_net_rs": 0.0}
        st = json.loads(oj_path.read_text(encoding="utf-8"))
        pos = st.get("open_position")
        live_net = 0.0
        if pos:
            side = int(pos["side"])
            ep = float(pos["entry_px"])
            lots = int(pos.get("lots", 1))
            mark = float(quote.get("bid") if side > 0 else quote.get("ask") or quote.get("ltp") or ep)
            fee = exact_leg_fees_rs(ep, mark, side, lots=lots)[0] * 2.0
            live_net = round(side * (mark - ep) * CONTRACT.lot_mwh * lots - fee, 1)
        st["live_net_rs"] = live_net
        return st

    def _system_state(self) -> dict:
        """Server health for the header pill: RAM, disk, load. /proc and statvfs only (cheap), cached 30 s."""
        now = time.monotonic()
        cached = getattr(self, "_sys_cache", None)
        if cached and now - cached[0] < 30:
            return cached[1]
        out: dict = {}
        try:
            mem = {k: int(v.split()[0]) for k, v in (ln.split(":", 1) for ln in Path("/proc/meminfo").read_text().splitlines()[:5])}
            out["ram_used_gb"] = round((mem["MemTotal"] - mem["MemAvailable"]) / 1048576, 1)
            out["ram_total_gb"] = round(mem["MemTotal"] / 1048576, 1)
        except Exception:  # noqa: BLE001  (not Linux)
            pass
        du = shutil.disk_usage("/")
        out.update(disk_pct=round(100 * du.used / du.total), disk_free_gb=round(du.free / 1e9, 1),
                   load=round(os.getloadavg()[0], 2), cpus=os.cpu_count())
        self._sys_cache = (now, out)
        return out

    def _strategies_state(self) -> dict:
        """Auto-trader position (which strategy holds the lot) and today's DAM15 numbers from its log."""
        from prod.tech.autotrade.state import LOG_PATH
        pos = load_position()
        d15 = None
        if LOG_PATH.exists():
            with LOG_PATH.open("rb") as fh:  # the log is small, but read only its tail
                fh.seek(max(0, LOG_PATH.stat().st_size - 20000))
                lines = fh.read().decode("utf-8", errors="ignore").splitlines()[1:]
            for ln in reversed(lines):
                if '"DAM15_SIGNAL"' in ln or '"AFTERNOON_' in ln:
                    try:
                        e = json.loads(ln)
                    except Exception:  # noqa: BLE001
                        continue
                    if d15 is None:
                        d15 = {}
                    if e["event"] == "DAM15_SIGNAL" and "dam_today" not in d15:
                        d15.update({k: e.get(k) for k in ("ts", "dam_today", "dam_tomorrow", "first_seen", "checked_at")})
                    elif e["event"].startswith("AFTERNOON_") and "action" not in d15:
                        d15.update(action=e.get("action"), why=e.get("why"))
                    if "dam_today" in d15 and "action" in d15:
                        break
        return {"position": dataclasses.asdict(pos) if pos else None, "dam15": d15}

    def _dhan_token_state(self) -> dict:
        """Token health from .env (expiry claim only) plus the renewal daemon's last status."""
        from prod.tech.dhan_token import STATUS_PATH, hours_until_expiry

        tok = ""
        env_path = REPO_ROOT / ".env"
        if env_path.exists():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith("DHAN_ACCESS_TOKEN="):
                    tok = line.split("=", 1)[1].strip()
        h = hours_until_expiry(tok) if tok else None
        try:
            st = json.loads(STATUS_PATH.read_text()) if STATUS_PATH.exists() else {}
        except Exception:
            st = {}
        return {"hours_left": None if h is None else round(h, 1), "error": st.get("error"),
                "last_renewed": st.get("last_renewed"), "checked_at": st.get("checked_at")}

    def _week_gap_state(self, quote: dict) -> dict:
        wg_path = PROD_REPORTS_DIR / "wg_state.json"
        if not wg_path.exists():
            return {"open_position": None, "last_signal": None, "closed_trades": [], "realized_net_rs": 0.0, "live_net_rs": 0.0}
        st = json.loads(wg_path.read_text(encoding="utf-8"))
        pos = st.get("open_position")
        live_net = 0.0
        if pos and pos.get("ticker") == quote.get("trading_symbol", pos.get("ticker")):
            side = int(pos["side"])
            ep = float(pos["entry_px"])
            lots = int(pos.get("lots", 1))
            mark = float((quote.get("bid") if side > 0 else quote.get("ask")) or quote.get("ltp") or ep)
            fee = exact_leg_fees_rs(ep, mark, side, lots=lots)[0] * 2.0
            live_net = round(side * (mark - ep) * CONTRACT.lot_mwh * lots - fee, 1)
        st["live_net_rs"] = live_net
        return st

    def _next_schedule_ist(self) -> dict:
        now = dt.datetime.now()
        slots = [
            (7, 50, "Morning RTM + Weather"),
            (14, 5, "Official IEX DAM + GDAM"),
            (15, 10, "Official IEX DAM Catch-up"),
            (23, 45, "EOD Full Archive"),
        ]
        candidates = []
        for day_off in (0, 1):
            base_d = now.date() + dt.timedelta(days=day_off)
            for hh, mm, desc in slots:
                cand = dt.datetime(base_d.year, base_d.month, base_d.day, hh, mm)
                if cand > now:
                    candidates.append((cand, desc))
        nxt_dt, nxt_desc = candidates[0]
        mins = int((nxt_dt - now).total_seconds() // 60)
        h_rem, m_rem = divmod(mins, 60)
        day_lbl = "Today" if nxt_dt.date() == now.date() else "Tomorrow"
        return {
            "next_data_refresh": f"{day_lbl} {nxt_dt.strftime('%H:%M')} IST (in {h_rem}h {m_rem}m) — {nxt_desc}",
            "schedule_ist": "07:50, 14:05, 15:10, 15:55, 23:45 IST (02:20, 08:35, 09:40, 10:25, 18:15 UTC)",
            "mcx_feed_sync": "Every 5 min → gs://learning-labs-mcx-feed/mcx/live_feed/",
            "orders_bucket": "gs://learning-labs-mcx-feed/orders/",
        }

    def _data_tab_state(self) -> dict:
        today_str = dt.date.today().isoformat()
        live_dir = DATA_DIR / "mcx" / "live_feed" / today_str
        mcx_files = []
        if live_dir.exists():
            for p in sorted(live_dir.glob("*.parquet")):
                rows = int(pl.scan_parquet(p).select(pl.len()).collect().item())
                mcx_files.append({"symbol": p.stem, "rows": rows, "size_kb": round(p.stat().st_size / 1024, 1)})
        sync_status = (
            json.loads(SYNC_STATUS_PATH.read_text(encoding="utf-8"))
            if SYNC_STATUS_PATH.exists()
            else {"running": False, "done": 0, "total": len(INPUT_FILES), "current": "Idle", "items": [inspect_input_file(lbl, p) for lbl, p in INPUT_FILES]}
        )
        return {"mcx_live_files": mcx_files, "sync": sync_status, "schedule": self._next_schedule_ist()}

    def trigger_sync(self) -> bool:
        if SYNC_STATUS_PATH.exists():
            try:
                if json.loads(SYNC_STATUS_PATH.read_text(encoding="utf-8")).get("running"):
                    return False
            except Exception:
                pass
        threading.Thread(target=sync_all_inputs, daemon=True).start()
        return True


def make_handler(provider: StateProvider, auth_user: str | None = None, auth_pass: str | None = None):
    expected_b64 = (
        base64.b64encode(f"{auth_user}:{auth_pass}".encode("utf-8")).decode("ascii")
        if auth_user and auth_pass
        else None
    )

    class Handler(BaseHTTPRequestHandler):
        def _authorized(self) -> bool:
            if not expected_b64:
                return True
            hdr = self.headers.get("Authorization", "")
            if not hdr.startswith("Basic "):
                return False
            return hmac.compare_digest(hdr[6:].strip(), expected_b64)

        def do_GET(self) -> None:
            if not self._authorized():
                self.send_response(401)
                self.send_header("WWW-Authenticate", 'Basic realm="MorningPulse"')
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(b"Authentication required")
                return
            if self.path.startswith("/api/state"):
                payload = json.dumps(provider.get_state()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(payload)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write((DASHBOARD_DIR / "index.html").read_bytes())

        def do_POST(self) -> None:
            if not self._authorized():
                self.send_response(401)
                self.send_header("WWW-Authenticate", 'Basic realm="MorningPulse"')
                self.end_headers()
                return
            if self.path.startswith("/api/sync-inputs"):
                started = provider.trigger_sync()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"started": started}).encode("utf-8"))
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description="MorningPulse Vue.js real-time PnL dashboard")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--security-id", default=FRONT_SECURITY_ID)
    args = ap.parse_args()

    _load_dotenv()
    auth_user = os.environ.get("DASHBOARD_USER", "").strip() or None
    auth_pass = os.environ.get("DASHBOARD_PASS", "").strip() or None
    provider = StateProvider(security_id=args.security_id)
    provider.get_state()  # warm up DhanExCom & cache before first browser request
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(provider, auth_user, auth_pass))
    auth_msg = f"BasicAuth user={auth_user}" if (auth_user and auth_pass) else "NO AUTH"
    print(f"Dashboard running at http://{args.host}:{args.port} ({auth_msg}) (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
