"""DAM15 with a weekend anchor on Mondays/Tuesdays (no retraining; standalone DAM15 book, live rules).

Today:   at 16:00 on t, dd = DAM(t+1) - DAM(t); |dd| >= 500 -> enter side sign(dd) at the 16:00 quote; exit next trading day
         15:30 unless today's signal is the same side (room before expiry) -> extend.
Overlay: on Mon/Tue only, dd' = dd + alpha * (DAM(t) - A_t), A_t = anchor that still holds the closure's DAMs:
         "ew"      exponentially weighted DAM through t, half-life h (as the MorningPulse shadow)
         "closure" exp. weights over the last closure's days .. t only (1st + 2nd trading day after a closure)

  uv run python -m analysis.scripts.d15_ew_anchor
"""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import polars as pl

from analysis.scripts.dam_1530_hold import quotes
from analysis.scripts.mp_closure_ew_anchor import anchors
from prod.tech.config import IEX_DIR, TICK_DIR
from prod.tech.costs import exact_leg_fees_rs
from prod.tech.data_feeds import load_iex_bundle, load_mcx_rank1_panel

THR, LOT = 500.0, 50.0


def room(day: dt.date, exp: dt.date) -> bool:
    nxt = day + dt.timedelta(days=3 if day.weekday() == 4 else 1)
    return exp > nxt + dt.timedelta(days=1)


def simulate(Q: pl.DataFrame, sig: dict[dt.date, float], thr: float = THR) -> pl.DataFrame:
    pos, out = None, []
    for q in Q.iter_rows(named=True):
        d = q["day"]; dd = sig.get(d)
        s = int(np.sign(dd)) if dd is not None and np.isfinite(dd) and abs(dd) >= thr else 0
        fexp = dt.date.fromisoformat(q["Ticker"])
        if pos and pos["day"] < d and q["b1530"] is not None:
            if s == pos["side"] and fexp == pos["exp"] and room(d, fexp):
                pos["day"] = d
            else:
                x = q["b1530"] if pos["side"] > 0 else q["a1530"]
                fe, fx = exact_leg_fees_rs(pos["px"], x, pos["side"])
                out.append({"entry_date": pos["entry"], "exit_date": d, "side": pos["side"],
                            "pnl": pos["side"] * (x - pos["px"]) * LOT - fe - fx}); pos = None
        if pos is None and s and q["b1600"] is not None and room(d, fexp):
            pos = {"side": s, "exp": fexp, "px": q["a1600"] if s > 0 else q["b1600"], "day": d, "entry": d}
    return pl.DataFrame(out)


def main() -> None:
    iex = load_iex_bundle(IEX_DIR); dam = iex["dam_daily"].select("date", "mcp_rs_mwh").sort("date")
    P = dict(zip(dam["date"], dam["mcp_rs_mwh"]))
    Q = quotes().filter(pl.col("day") >= dt.date(2025, 7, 10)).sort("day")
    td = sorted(load_mcx_rank1_panel(TICK_DIR)["date"].unique().to_list())
    days = Q["day"].to_list()
    base = {d: P[d + dt.timedelta(1)] - P[d] for d in days if d in P and d + dt.timedelta(1) in P}

    def show(name, T):
        p = T["pnl"].to_numpy(); eq = np.cumsum(T.sort("exit_date")["pnl"].to_numpy())
        yr = {y: T.filter(pl.col("entry_date").dt.year() == y)["pnl"].sum() for y in (2025, 2026)}
        mo = T.group_by(pl.col("exit_date").dt.strftime("%Y-%m")).agg(pl.col("pnl").sum())["pnl"].to_numpy()
        by = "  ".join(f"{w} {s.height}:{s['pnl'].sum() / 1000:+.0f}k" for w in ("Mon", "Tue", "Wed", "Thu", "Fri")
                       for s in [T.filter(pl.col("entry_date").dt.strftime("%a") == w)])
        print(f"{name:<34} n {T.height:>3} ₹{p.sum():>9,.0f} t {p.mean() / (p.std(ddof=1) / math.sqrt(len(p))):+.2f} "
              f"DD ₹{(eq - np.maximum.accumulate(eq)).min():>8,.0f} +mo {np.sum(mo > 0)}/{len(mo)} | 2025 ₹{yr[2025]:>7,.0f} "
              f"2026 ₹{yr[2026]:>9,.0f} | {by}")
        return T

    show("today's rule (|dd|>=500)", simulate(Q, base))
    for h in (1.0, 2.0, 3.0):
        a = 1 - 0.5 ** (1 / h)
        ew = dict(zip(dam["date"], dam.select(pl.col("mcp_rs_mwh").ewm_mean(alpha=a, adjust=True))["mcp_rs_mwh"]))
        for alpha in (0.5, 1.0):
            sig = {d: v + (alpha * (P[d] - ew[d]) if d.weekday() in (0, 1) else 0.0) for d, v in base.items()}
            show(f"EW Mon/Tue h={h:g} a={alpha}", simulate(Q, sig))
    for h in (1.0, 2.0):
        an = anchors(td, P, h, 2)
        for alpha in (0.5, 1.0):
            sig = {d: v + (alpha * (P[d] - an[d][0]) if d in an else 0.0) for d, v in base.items()}
            show(f"closure EW 1st+2nd h={h:g} a={alpha}", simulate(Q, sig))


if __name__ == "__main__":
    main()
