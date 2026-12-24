"""Futures-implied DAM for the rest of the delivery month (settlement = MCV-weighted monthly DAM, DDR).

At a snapshot on day t with DAM known through day `known_through` (10:00 IST -> t; after 15:00 -> t+1):
    PV_K, V_K   month-to-date sum(MCP*MCV), sum(MCV) through known_through
    V_R_hat     remaining calendar days x trailing 7-day mean MCV (no lookahead)
    implied VWAP_R = (F * (V_K + V_R_hat) - PV_K) / V_R_hat,    F = futures mid
Matches analysis/scripts/fair_value_snapshots (validated research).
"""

from __future__ import annotations

import calendar
import datetime as dt
from dataclasses import dataclass

import polars as pl


@dataclass(frozen=True)
class MonthState:
    known_through: dt.date
    pv_k: float
    v_k: float
    v_ma7: float
    n_rem: int  # calendar days after known_through until month end

    @property
    def mtd_vwap(self) -> float:
        return self.pv_k / self.v_k

    @property
    def v_r_hat(self) -> float:
        return self.n_rem * self.v_ma7

    def implied_remaining(self, futures_mid: float) -> float:
        if self.n_rem <= 0:
            raise ValueError("No remaining days in the delivery month")
        return (futures_mid * (self.v_k + self.v_r_hat) - self.pv_k) / self.v_r_hat

    def fair_ddr(self, remaining_avg: float) -> float:
        return (self.pv_k + remaining_avg * self.v_r_hat) / (self.v_k + self.v_r_hat)


def month_state(dam_daily: pl.DataFrame, known_through: dt.date) -> MonthState:
    """Month-to-date state of `known_through`'s calendar month from IEX DAM daily (date, mcp_rs_mwh, mcv_mwh)."""
    d = dam_daily.select("date", pl.col("mcp_rs_mwh").alias("p"), pl.col("mcv_mwh").alias("v")).sort("date")
    d = d.filter(pl.col("date") <= known_through)
    if d.is_empty() or d["date"].max() != known_through:
        raise ValueError(f"DAM not available through {known_through} (latest {d['date'].max() if d.height else None})")
    m0 = known_through.replace(day=1)
    mtd = d.filter(pl.col("date") >= m0)
    last7 = d.tail(7)
    month_end = known_through.replace(day=calendar.monthrange(known_through.year, known_through.month)[1])
    return MonthState(
        known_through=known_through,
        pv_k=float((mtd["p"] * mtd["v"]).sum()),
        v_k=float(mtd["v"].sum()),
        v_ma7=float(last7["v"].mean()),
        n_rem=(month_end - known_through).days,
    )
