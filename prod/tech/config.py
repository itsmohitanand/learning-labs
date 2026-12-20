"""Centralized paths, MCX ELECDMBL contract specs, and fee schedule."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
IEX_DIR = DATA_DIR / "iex"
WEATHER_DIR = DATA_DIR / "weather"
PSP_DIR = DATA_DIR / "fundamentals" / "grid_india_psp"
MCX_CACHE_DIR = DATA_DIR / "mcx"
TICK_DIR = REPO_ROOT / "TickData"
MODEL_ARTIFACT_DIR = DATA_DIR / "models" / "morning_pulse"
PROD_REPORTS_DIR = DATA_DIR / "prod_runs"


@dataclass(frozen=True)
class ContractSpec:
    """Verified MCX Electricity Futures (ELECDMBL Base Load) contract specs."""

    symbol: str = "ELECDMBL"
    lot_mwh: float = 50.0
    tick_rs_mwh: float = 1.0
    tick_rs_lot: float = 50.0
    dpr_initial_pct: float = 6.0
    dpr_max_pct: float = 9.0
    min_span_margin_pct: float = 10.0
    elm_margin_pct: float = 1.25
    expiry_close_hhmm: str = "12:00"
    session_open_hhmm: str = "09:00"
    session_close_hhmm: str = "23:30"


@dataclass(frozen=True)
class FeeSchedule:
    """Exact statutory + broker round-trip fee parameters (per order/leg)."""

    brokerage_per_order_rs: float = 20.0
    mcx_txn_rate: float = 2.10 / 100_000.0
    sebi_rate: float = 10.0 / 10_000_000.0
    gst_rate: float = 0.18
    ctt_sell_rate: float = 0.0001
    stamp_buy_rate: float = 0.00002


@dataclass(frozen=True)
class ExecutionLimits:
    """Pre-trade risk guardrails for live / paper execution."""

    max_lots_per_trade: int = 1
    max_open_lots: int = 1
    max_spread_rs_mwh: float = 20.0
    require_in_delivery_month: bool = True
    morning_rtm_cutoff_block: int = 35  # 00:00-09:00 IST (clears ~07:45 IST)
    entry_time_window_ist: tuple[str, str] = ("09:30", "10:15")
    exit_time_window_ist: tuple[str, str] = ("21:00", "23:59")


CONTRACT = ContractSpec()
FEES = FeeSchedule()
LIMITS = ExecutionLimits()
