"""MorningPulse exit rules (same entries): today's rule vs hold-until-flip vs hold-until-strong-opposite.

  today     exit at close(t+1); morning re-check: strong same side -> extend to the next close; strong opposite -> exit now
  flip      hold; exit at the morning price on the first day the forecast's sign is opposite (any size); DDR at expiry
  opp190    hold; exit at the morning price only when the opposite side passes |mu|*P >= 190; DDR at expiry
Real bid/ask (the backtest's 10:00 price as the morning price), exact fees, MorningPulse alone on one lot.

  uv run python -m analysis.scripts.mp_hold_rules
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl

from analysis.scripts.mp_ew_anchor import OOF, overlay
from prod.quant.backtest import run_backtest
from prod.quant.execution_strategy.morning_pulse import MorningPulseConfig, MorningPulseStrategy
from prod.tech.config import IEX_DIR, TICK_DIR
from prod.tech.costs import exact_rt_fee_rs
from prod.tech.data_feeds import compute_monthly_ddr_map, load_iex_bundle, load_mcx_rank1_panel

THR = 190.0


def simulate(mj: pl.DataFrame, ddr: dict, mode: str) -> pl.DataFrame:
    tr, pos = [], None
    ok = lambda *x: all(v is not None and np.isfinite(v) for v in x)

    def close(d, px):
        nonlocal pos
        fee = exact_rt_fee_rs(pos["px"] if pos["side"] > 0 else px, px if pos["side"] > 0 else pos["px"], lots=1)
        tr.append({"entry_date": pos["d"], "exit_date": d, "ticker": pos["tk"], "side": pos["side"], "entry_px": pos["px"],
                   "exit_px": px, "fee_rs": fee, "pnl_rs": pos["side"] * (px - pos["px"]) * 50 - fee}); pos = None

    for r in mj.iter_rows(named=True):
        d = r["date"]; has = ok(r["mu"], r["p_win"])
        sc = abs(r["mu"]) * r["p_win"] if has else 0.0
        strong = (1 if r["mu"] > 0 else -1) if has and sc >= THR and r["in_deliv"] else 0
        if pos:
            if r["ticker"] != pos["tk"]:
                pos = None; continue
            if d == pos["exp"]:
                v = ddr.get((d.year, d.month))
                if v is not None:
                    close(d, float(v))
                pos = None; continue
            morning = r["b10"] if pos["side"] > 0 else r["a10"]
            if mode == "today":
                if strong == pos["side"] and r["d_p1"] is not None:
                    pos["sched"] = r["d_p1"]
                elif strong == -pos["side"] and ok(r["b10"], r["a10"]):
                    close(d, float(morning)); continue
                if d >= pos["sched"] and ok(r["cb"], r["ca"]):
                    close(d, float(r["cb"] if pos["side"] > 0 else r["ca"]))
                elif d >= pos["sched"]:
                    pos = None
                continue
            opp = (has and np.sign(r["mu"]) == -pos["side"]) if mode == "flip" else strong == -pos["side"]
            if opp and ok(r["b10"], r["a10"]):
                close(d, float(morning))
            continue
        if strong and r["d_p1"] is not None and ok(r["b10"], r["a10"]):
            pos = {"d": d, "tk": r["ticker"], "exp": r["expiry"], "side": strong, "sched": r["d_p1"],
                   "px": float(r["a10"] if strong > 0 else r["b10"])}
    return pl.DataFrame(tr)


def main() -> None:
    iex = load_iex_bundle(IEX_DIR); mcx = load_mcx_rank1_panel(TICK_DIR); ddr = compute_monthly_ddr_map(iex["dam_daily"])
    oof = pl.read_parquet(OOF).sort("date"); pred = overlay(oof, np.zeros(oof.height), 0.0)
    mj = mcx.join(pred.select("date", "mu", "sd", "p_win"), on="date", how="left").sort("date")
    chk = pl.DataFrame(run_backtest(mcx, pred, MorningPulseStrategy(MorningPulseConfig(rule_mode="mu_times_p", threshold=THR)), ddr_map=ddr)["trades"])
    closes = {(r["ticker"], r["date"]): (r["cb"] + r["ca"]) / 2 for r in mcx.iter_rows(named=True)
              if r["cb"] is not None and r["ca"] is not None and np.isfinite(r["cb"]) and np.isfinite(r["ca"])}
    tdays = sorted(mcx["date"].unique().to_list())

    def monthly(T):
        out = {}
        for t in T.iter_rows(named=True):
            ds = [d for d in tdays if t["entry_date"] <= d <= t["exit_date"]]; prev = t["entry_px"]
            for k, d in enumerate(ds):
                px = t["exit_px"] if k == len(ds) - 1 else closes.get((t["ticker"], d), prev)
                m = d.strftime("%Y-%m"); out[m] = out.get(m, 0.0) + t["side"] * (px - prev) * 50 - (t["fee_rs"] if k == 0 else 0.0); prev = px
        return out

    res = {m: simulate(mj, ddr, m) for m in ("today", "flip", "opp190")}
    print(f"check: today's rule here ₹{res['today']['pnl_rs'].sum():,.0f} vs production backtest ₹{chk['pnl_rs'].sum():,.0f}\n")
    lab = {"today": "today's rule", "flip": "hold until direction flips", "opp190": "hold until strong opposite (>=190)"}
    for m, T in res.items():
        p = T["pnl_rs"].to_numpy(); mo = np.array(list(monthly(T).values()))
        daily = {}
        for t in T.iter_rows(named=True):
            daily[t["exit_date"]] = daily.get(t["exit_date"], 0) + t["pnl_rs"]
        eq = np.cumsum([daily[k] for k in sorted(daily)])
        hold = (T["exit_date"] - T["entry_date"]).dt.total_days()
        sh = T.filter(pl.col("side") < 0)["pnl_rs"].sum(); lg = T.filter(pl.col("side") > 0)["pnl_rs"].sum()
        exits = T.with_columns(((pl.col("exit_date") == pl.col("exit_date")) & pl.col("exit_px").is_in(list(ddr.values()))).alias("ddr"))["ddr"].sum()
        print(f"{lab[m]:<36} n {T.height:>3} ₹{p.sum():>9,.0f} t {p.mean() / (p.std(ddof=1) / math.sqrt(len(p))):+.2f} maxDD ₹{(eq - np.maximum.accumulate(eq)).min():>8,.0f} "
              f"| hold median {hold.median():.0f}d mean {hold.mean():.1f}d | to DDR {exits} | +months {np.sum(mo > 0)}/{len(mo)} worst ₹{mo.min():,.0f} | longs ₹{lg:,.0f} shorts ₹{sh:,.0f}")
    M = {m: monthly(T) for m, T in res.items()}
    print(f"\n{'month':<9}{'today':>10}{'flip':>10}{'diff':>9}{'opp190':>10}{'diff':>9}")
    for mo in sorted(set().union(*M.values())):
        a, b, c = (M[k].get(mo, 0.0) for k in ("today", "flip", "opp190"))
        print(f"{mo:<9}{a:>10,.0f}{b:>10,.0f}{b - a:>+9,.0f}{c:>10,.0f}{c - a:>+9,.0f}")
    tot = {k: sum(v.values()) for k, v in M.items()}
    print(f"{'total':<9}{tot['today']:>10,.0f}{tot['flip']:>10,.0f}{tot['flip'] - tot['today']:>+9,.0f}{tot['opp190']:>10,.0f}{tot['opp190'] - tot['today']:>+9,.0f}")


if __name__ == "__main__":
    main()
