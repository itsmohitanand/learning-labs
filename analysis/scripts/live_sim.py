"""Operational backtest: MorningPulse + DAM15 + OvernightJump on ONE lot, day by day, with the live auto-trader's rules.

Daily order (as prod/tech/autotrade/daily.py):
  09:30  MorningPulse first. Holding OJ/DAM15: MP same side + same contract -> CONVERT (no orders);
         MP fires otherwise -> exit the lot (09:30 quote), then MP enters. OJ always exits at 09:30.
  15:30  DAM15 lot from an earlier day: today's DAM15 same side (room before expiry) -> EXTEND, else exit (15:30 quote).
  16:00  Flat: |DAM(t+1) - DAM(t)| >= 500 -> DAM15 enters on the front contract (16:00 quote).
  23:00  MorningPulse scheduled exit (its backtest close price); if OJ fires the same side + contract -> HANDOVER (no orders).
  23:20  Flat: OJ enters if |forecast| >= 15 (23:10-23:20 quote).
MorningPulse decisions and fills come from prod/quant/backtest.py (it always gets the lot, as live). OJ from the saved
monthly models. Fees per actual fill (exact leg fees); a handover/convert costs nothing. P&L is attributed to each strategy
by marking the handover at its price.

  uv run python -m analysis.scripts.live_sim
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl

from analysis.scripts.dam_1530_hold import quotes
from prod.quant.backtest import run_backtest
from prod.quant.execution_strategy import MorningPulseConfig, MorningPulseStrategy
from prod.quant.models.overnight_jump import backtest_month_models, build_oj_training_panel
from prod.tech.config import IEX_DIR, MCX_CACHE_DIR, TICK_DIR
from prod.tech.costs import exact_leg_fees_rs
from prod.tech.data_feeds import compute_monthly_ddr_map, load_iex_bundle, load_mcx_rank1_panel

D15_THR, LOT = 500.0, 50.0


def weekgap_signals() -> dict:
    """WeekGap (prod WeekPulse monthly OOF): S = DAM_t + mu_week - implied rest-of-month VWAP at 10:00; trade sign(S) when
    |S| > expanding median (>= 40 days); entry 10:00 bid/ask, exit close of the 2nd trading day (same contract)."""
    from prod.tech.config import DATA_DIR
    w = pl.read_parquet(DATA_DIR / "datasets" / "intraday_windows.parquet").sort("ticker", "date").with_columns(
        pl.col("s23_bid").shift(-2).over("ticker").alias("xb"), pl.col("s23_ask").shift(-2).over("ticker").alias("xa"),
        pl.col("date").shift(-2).over("ticker").alias("xd"))
    fv = pl.read_parquet(DATA_DIR / "datasets" / "fair_value_snapshots.parquet").filter(pl.col("snap_min") == 600).select("date", "ticker", "implied_vwap_r")
    dam = pl.read_parquet(IEX_DIR / "dam_daily.parquet").select("date", pl.col("mcp_rs_mwh").alias("dam_t"))
    wo = pl.read_parquet(MCX_CACHE_DIR / "week_pulse_oof_monthly.parquet")
    wo = (wo.filter(pl.col("k") == 7) if "k" in wo.columns else wo).select("date", pl.col("mu").alias("mu_week"))
    d = (w.join(fv, on=["date", "ticker"]).join(dam, on="date").join(wo, on="date").filter(pl.col("s10_bid").is_not_null()).sort("date"))
    S = (d["dam_t"] + d["mu_week"] - d["implied_vwap_r"]).to_numpy()
    a = np.abs(S)
    thr = np.array([np.median(a[:i]) if i >= 40 else np.inf for i in range(len(S))])
    out = {}
    for k, r in enumerate(d.iter_rows(named=True)):
        if a[k] > thr[k] and r["xd"] is not None and r["xb"] is not None:
            out[r["date"]] = {"side": int(np.sign(S[k])), "ticker": r["ticker"], "eb": r["s10_bid"], "ea": r["s10_ask"],
                              "exit_day": r["xd"], "xb": r["xb"], "xa": r["xa"]}
    return out


def main(with_wg: bool = False) -> None:
    iex = load_iex_bundle(IEX_DIR)
    mcx = load_mcx_rank1_panel(TICK_DIR, entry_window=(540, 570))
    oof = pl.read_parquet(MCX_CACHE_DIR / "oof_predictions_monthly.parquet").select("date", "mu", "sd", "p_win")
    r = run_backtest(mcx, oof, MorningPulseStrategy(MorningPulseConfig()), ddr_map=compute_monthly_ddr_map(iex["dam_daily"]))
    exp_of = dict(zip(mcx["ticker"].to_list(), mcx["expiry"].cast(pl.Date).to_list()))
    px = {(d, t): (b, a, cb, ca) for d, t, b, a, cb, ca in mcx.select("date", "ticker", "b10", "a10", "cb", "ca").iter_rows()}
    mp_in, mp_out = {}, {}
    for t in r["trades"]:
        e, x, tk, s = t["entry_date"], t["exit_date"], t["ticker"], t["side"]
        b, a, cb, ca = px.get((x, tk), (None,) * 4)
        when = "0930" if t["exit_px"] == (b if s > 0 else a) and x != e else "close" if t["exit_px"] == (cb if s > 0 else ca) else "ddr"
        mp_in[e] = {"side": s, "exp": exp_of[tk], "px": t["entry_px"]}
        mp_out[x] = {"px": t["exit_px"], "when": when}

    months = [dt.date(2025, 11, 1), dt.date(2025, 12, 1)] + [dt.date(2026, k, 1) for k in range(1, 13)]
    panel = build_oj_training_panel()[0]
    oj = backtest_month_models(panel, months).filter(pl.col("side") != 0).select("p", "date", "side")
    oj = oj.join(panel.select("p", "date", "expiry", "p_cb", "p_ca", "b10", "a10"), on=["p", "date"])
    oj_night = {p: {"side": s, "exit_day": d, "exp": e.date() if hasattr(e, "date") else e, "eb": eb, "ea": ea, "xb": xb, "xa": xa}
                for p, d, s, e, eb, ea, xb, xa in oj.select("p", "date", "side", "expiry", "p_cb", "p_ca", "b10", "a10").iter_rows()}

    Q = quotes()
    dam = iex["dam_daily"].sort("date").select(pl.col("date").alias("day"), (pl.col("mcp_rs_mwh").shift(-1) - pl.col("mcp_rs_mwh")).alias("dd"))
    Q = Q.join(dam, on="day", how="left")
    fq = {row["day"]: row for row in Q.iter_rows(named=True)}

    wg = weekgap_signals() if with_wg else {}
    days = sorted(set(mcx["date"].to_list()) | set(fq))
    start = dt.date(2025, 7, 10)
    pos = None
    book: list[tuple] = []          # (close day, strategy, pnl)
    counts = {"fills": 0, "convert": 0, "handover": 0, "d15_extend": 0, "d15_exit_for_mp": 0, "wg_exit_for_mp": 0}

    def fee(entry, exit_, side, legs):
        e, x = exact_leg_fees_rs(entry, exit_, side)
        return (e if "in" in legs else 0) + (x if "out" in legs else 0)

    def close(day, mark, paid_exit: bool):
        nonlocal pos
        g = pos["side"] * (mark - pos["px"]) * LOT
        f = fee(pos["px"], mark, pos["side"], ("in" if pos["paid_in"] else "") + ("out" if paid_exit else ""))
        book.append((day, pos["strat"], g - f))
        counts["fills"] += paid_exit
        pos = None

    def open_(strat, side, exp, px_, day, paid):
        nonlocal pos
        pos = {"strat": strat, "side": side, "exp": exp, "px": px_, "day": day, "paid_in": paid}
        counts["fills"] += paid

    def room(day, exp):
        nxt = day + dt.timedelta(days=3 if day.weekday() == 4 else 1)
        return exp > nxt + dt.timedelta(days=1)

    for i, d in enumerate(days):
        if d < start:
            continue
        q = fq.get(d)
        # ---- 09:30
        m = mp_in.get(d)
        if pos and pos["strat"] == "MP" and mp_out.get(d, {}).get("when") == "0930":
            close(d, mp_out[d]["px"], True)
        if pos and pos["strat"] == "WG" and pos["day"] < d and m:
            if m["side"] == pos["side"] and m["exp"] == pos["exp"]:
                close(d, m["px"], False); open_("MP", m["side"], m["exp"], m["px"], d, False); counts["convert"] += 1; m = None
            else:
                b, a, _, _ = px.get((d, pos["wg"]["ticker"]), (None,) * 4)
                if b is not None and np.isfinite(b):
                    close(d, b if pos["side"] > 0 else a, True); counts["wg_exit_for_mp"] += 1
        if pos and pos["strat"] in ("OJ", "D15") and pos["day"] < d:
            if m and m["side"] == pos["side"] and m["exp"] == pos["exp"]:
                close(d, m["px"], False); open_("MP", m["side"], m["exp"], m["px"], d, False); counts["convert"] += 1; m = None
            elif pos["strat"] == "OJ":
                o = pos["oj"]; close(d, o["xb"] if pos["side"] > 0 else o["xa"], True)
            elif m:
                close(d, q["b0930"] if pos["side"] > 0 else q["a0930"], True); counts["d15_exit_for_mp"] += 1
        if m and pos is None:
            open_("MP", m["side"], m["exp"], m["px"], d, True)
        # ---- 10:00 WeekGap (lot free after MorningPulse)
        g = wg.get(d)
        if pos is None and g and g["ticker"] in exp_of:
            open_("WG", g["side"], exp_of[g["ticker"]], g["ea"] if g["side"] > 0 else g["eb"], d, True); pos["wg"] = g
        # ---- 15:30 / 16:00 DAM15
        if q is not None:
            dd = q["dd"]; s15 = int(np.sign(dd)) if dd is not None and np.isfinite(dd) and abs(dd) >= D15_THR else 0
            fexp = dt.date.fromisoformat(q["Ticker"])
            if pos and pos["strat"] == "D15" and pos["day"] < d and q["b1530"] is not None:
                if s15 == pos["side"] and fexp == pos["exp"] and room(d, fexp):
                    pos["day"] = d; counts["d15_extend"] += 1
                else:
                    close(d, q["b1530"] if pos["side"] > 0 else q["a1530"], True)
            if pos is None and s15 and q["b1600"] is not None and room(d, fexp):
                open_("D15", s15, fexp, q["a1600"] if s15 > 0 else q["b1600"], d, True)
        # ---- 23:00 MP / WeekGap exit, 23:20 OJ
        o = oj_night.get(d)
        if pos and pos["strat"] == "WG" and d >= pos["wg"]["exit_day"]:
            xpx = pos["wg"]["xb"] if pos["side"] > 0 else pos["wg"]["xa"]
            if o and o["side"] == pos["side"] and o["exp"] == pos["exp"]:
                close(d, xpx, False); open_("OJ", o["side"], o["exp"], xpx, d, False); pos["oj"] = o; counts["handover"] += 1
            else:
                close(d, xpx, True)
        if pos and pos["strat"] == "MP" and d in mp_out and mp_out[d]["when"] != "0930" and pos["day"] <= d:
            if o and mp_out[d]["when"] == "close" and o["side"] == pos["side"] and o["exp"] == pos["exp"]:
                close(d, mp_out[d]["px"], False); open_("OJ", o["side"], o["exp"], mp_out[d]["px"], d, False)
                pos["oj"] = o; counts["handover"] += 1
            else:
                close(d, mp_out[d]["px"], mp_out[d]["when"] == "close")
        if pos is None and o:
            open_("OJ", o["side"], o["exp"], o["ea"] if o["side"] > 0 else o["eb"], d, True); pos["oj"] = o

    B = pl.DataFrame(book, schema=["d", "strat", "pnl"], orient="row")
    for s0 in (dt.date(2025, 7, 1), dt.date(2025, 11, 1)):
        X = B.filter(pl.col("d") >= s0)
        daily = X.group_by("d").agg(pl.col("pnl").sum()).sort("d"); eq = daily["pnl"].cum_sum()
        mo = X.group_by(pl.col("d").dt.strftime("%Y-%m").alias("m")).agg(pl.col("pnl").sum()).sort("m")
        print(f"\n=== single lot, live rules, from {s0}{' (OJ models start 2025-11)' if s0.month == 7 else ''} ===")
        print(f"net ₹{X['pnl'].sum():,.0f}   max drawdown ₹{float((eq - eq.cum_max()).min()):,.0f}   "
              f"positive months {int((mo['pnl'] > 0).sum())}/{mo.height}   worst month ₹{mo['pnl'].min():,.0f}")
        print(X.group_by("strat").agg(pl.len().alias("trades"), pl.col("pnl").sum().round(0).alias("net"),
                                      (pl.col("pnl") > 0).mean().round(2).alias("win")).sort("strat"))
        if s0.month == 11:
            with pl.Config(tbl_rows=20):
                print(mo.with_columns(pl.col("pnl").round(0), pl.col("pnl").cum_sum().round(0).alias("cumulative")))
    print("\ncounts:", counts)


if __name__ == "__main__":
    import sys
    main(with_wg="--wg" in sys.argv)
