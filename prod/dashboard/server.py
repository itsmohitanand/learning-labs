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
import datetime as dt
import hmac
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import polars as pl

from prod.tech.config import DATA_DIR, IEX_DIR, PROD_REPORTS_DIR
from prod.tech.costs import CONTRACT, exact_leg_fees_rs
from prod.tech.excom import DhanExCom, _load_dotenv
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
                q = ex.get_quote(self.security_id)
                positions = ex.get_positions()
                orders = ex.get_orders()
                self._dhan_cache = {
                    "ok": True,
                    "error": None,
                    "quote": {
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
                    },
                    "positions": positions,
                    "orders": orders,
                }
                if q.mid > 0:
                    self._live_pts.append({
                        "ts": dt.datetime.now().strftime("%H:%M:%S"),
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
        today_mcp = float(today_row["mcp_rs_mwh"][0]) if not today_row.is_empty() else float(dec["mcp_rs_mwh"][-1])
        next_mcp = float(next_row["mcp_rs_mwh"][0]) if not next_row.is_empty() else None
        actual_ddam = round(next_mcp - today_mcp, 2) if next_mcp is not None else None
        return {
            "days_locked": dec.height,
            "latest_dam_date": dec["date"][-1].isoformat(),
            "latest_dam_mcp": round(today_mcp, 2),
            "mtd_ddr": round(ddr, 2),
            "mcv_sum": mcv_sum,
            "avg_mcv": round(float(dec["mcv_mwh"].mean()), 1),
            "next_dam_date": (today + dt.timedelta(days=1)).isoformat(),
            "next_dam_mcp": round(next_mcp, 2) if next_mcp is not None else None,
            "actual_delta_dam": actual_ddam,
        }

    def _live_series(self, entry_px: float | None, side: int, lots: int) -> dict:
        today_str = dt.date.today().isoformat()
        jsonl_path = DATA_DIR / "mcx" / "live_feed" / today_str / "raw_packets.jsonl"
        if not jsonl_path.exists():
            return {"points": [], "packet_count": 0, "last_recv": None}
        pts: list[dict] = []
        total = 0
        last_recv = None
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if str(r.get("security_id", "")) != self.security_id:
                continue
            total += 1
            last_recv = r.get("recv_ts")
            ltp = float(r.get("LTP", 0) or 0)
            depth = r.get("depth") or []
            bid = float(depth[0].get("bid_price", 0) or 0) if depth else 0.0
            ask = float(depth[0].get("ask_price", 0) or 0) if depth else 0.0
            px = 0.5 * (bid + ask) if (bid > 0 and ask > 0) else ltp
            if px <= 0:
                continue
            pnl = (side * (px - entry_px) * CONTRACT.lot_mwh * max(1, lots)) if (entry_px and side != 0) else 0.0
            pts.append({"ts": str(last_recv or "")[-12:-4], "px": round(px, 2), "ltp": ltp, "bid": bid, "ask": ask, "pnl": round(pnl, 1)})
        for lp in self._live_pts:
            if not pts or lp["ts"] >= pts[-1]["ts"]:
                pnl = (side * (lp["px"] - entry_px) * CONTRACT.lot_mwh * max(1, lots)) if (entry_px and side != 0) else 0.0
                pts.append({**lp, "pnl": round(pnl, 1)})
                last_recv = lp["ts"]
        if len(pts) > 180:
            step = max(1, len(pts) // 180)
            pts = pts[::step]
        return {"points": pts, "packet_count": total, "last_recv": last_recv}

    def _signal_info(self) -> dict:
        today_str = dt.date.today().isoformat()
        sig_path = PROD_REPORTS_DIR / f"signal_{today_str}.json"
        if sig_path.exists():
            return json.loads(sig_path.read_text(encoding="utf-8"))
        return {
            "trade_date": today_str,
            "model": "DeltaDAMCFM (50/50, EW 730d, Holiday_55f)",
            "mu_nov_cutoff": -178.5,
            "p_win_nov_cutoff": 0.780,
            "score_nov_cutoff": 139.3,
            "mu_latest": -152.7,
            "p_win_latest": 0.751,
            "score_latest": 114.6,
            "quantiles": {"p05": -631.8, "p10": -478.0, "p25": -288.4, "p50": -133.9, "p75": 0.0, "p90": 146.7, "p95": 285.6},
            "dist_hist": {
                "edges": [-1600.0, -1500.0, -1400.0, -1300.0, -1200.0, -1100.0, -1000.0, -900.0, -800.0, -700.0, -600.0, -500.0, -400.0, -300.0, -200.0, -100.0, 0.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0, 1000.0, 1100.0, 1200.0],
                "probs": [0.00547, 0.00117, 0.00156, 0.00078, 0.00234, 0.00352, 0.00234, 0.00703, 0.01562, 0.01641, 0.03242, 0.05859, 0.08789, 0.14062, 0.19336, 0.17461, 0.11563, 0.06484, 0.03047, 0.01719, 0.01094, 0.00664, 0.00352, 0.00273, 0.0, 0.00117, 0.00117, 0.00195],
                "n_samples": 2560,
            },
            "rule": "MorningPulse (|μ|·P >= 190)",
            "exit_rule": "Hold through tonight; re-check tomorrow 10:00 IST (exit 10:00 if |μ|·P>=190 disagrees, keep if >=190 agrees, else Close(t+1)).",
        }

    def get_state(self) -> dict:
        dhan = self._dhan_snapshot()
        q = dhan.get("quote") or {}
        pos_list = dhan.get("positions") or []
        orders = dhan.get("orders") or []
        active = next((p for p in pos_list if int(p.get("netQty", 0)) != 0), None)

        net_qty = int(active["netQty"]) if active else 0
        side = 1 if net_qty > 0 else (-1 if net_qty < 0 else 0)
        lots = abs(net_qty)
        entry_px = float(active["costPrice"]) if active else None
        mark_px = float(q.get("mid") or q.get("ltp") or 0.0)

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
            "position": {
                "is_open": bool(active),
                "symbol": active.get("tradingSymbol") if active else q.get("trading_symbol", "ELECDMBL-30Dec2026-FUT"),
                "side": "LONG" if side > 0 else ("SHORT" if side < 0 else "FLAT"),
                "lots": lots,
                "product": active.get("productType") if active else "MARGIN",
                "entry_px": entry_px,
                "mark_px": round(mark_px, 2) if mark_px else None,
                "gross_rs": round(gross_rs, 1),
                "est_fee_rs": round(est_fee_rs, 1),
                "net_rs": round(net_rs, 1),
                "pts_mwh": round(side * (mark_px - entry_px), 2) if (active and entry_px and mark_px) else 0.0,
            },
            "orders": orders,
            "ddr": {**ddr, "implied_rem_dam": implied_rem},
            "signal": sig,
            "overnight_jump": self._overnight_jump_state(q),
            "oof_scatter": self._oof_scatter(),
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
            "schedule_ist": "07:50, 14:05, 15:10, 23:45 IST (02:20, 08:35, 09:40, 18:15 UTC)",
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
