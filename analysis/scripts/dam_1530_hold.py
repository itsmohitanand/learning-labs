"""Enter at 15:30 IST in the direction of dDAM = DAM(t+1) - DAM(t) (public by 15:00); test longer exits.

Front ELECDMBL contract; quotes = last bid/ask at or before each time. Exits on the k-th next trading day of the SAME contract
(at 09:30, 15:30 or the close); if the contract stops trading first, exit at its last close. Cross the spread both ways, fees, 1 lot.
One position at a time (a new signal is skipped while a trade is open).

  uv run python -m analysis.scripts.dam_1530_hold
"""

from __future__ import annotations

import numpy as np
import polars as pl

from analysis.scripts.tick_shock import load_front_ticks
from prod.tech.config import IEX_DIR, TICK_DIR
from prod.tech.costs import exact_rt_fee_rs
from prod.tech.data_feeds import load_iex_bundle, load_mcx_rank1_panel


def quotes() -> pl.DataFrame:
    q = load_front_ticks().filter((pl.col("BuyPrice") > 0) & (pl.col("SellPrice") >= pl.col("BuyPrice"))).sort("day", "seq")
    snaps = [q.filter(pl.col("ts") <= t).group_by("day").agg(pl.col("BuyPrice").last().alias(f"b{n}"), pl.col("SellPrice").last().alias(f"a{n}"),
                                                                     pl.col("ts").last().alias(f"t{n}"))
             for n, t in (("0930", 9 * 3600 + 30 * 60), ("1530", 15 * 3600 + 30 * 60), ("1600", 16 * 3600), ("cl", 24 * 3600))]
    Q = snaps[-1]
    for sn in snaps[:-1]:
        Q = Q.join(sn, on="day", how="left")
    Q = Q.sort("day")
    # contract id per day: nearest expiry after the day (as the front-tick cache picks it)
    exps = sorted(load_mcx_rank1_panel(TICK_DIR, entry_window=(920, 930))["expiry"].cast(pl.Date).unique().to_list())
    E = np.array(exps, dtype="datetime64[D]")
    d = Q["day"].cast(pl.Date).to_numpy().astype("datetime64[D]")
    Q = Q.with_columns(pl.Series("Ticker", E[np.minimum(np.searchsorted(E, d, side="right"), len(E) - 1)].astype(str)))
    return Q.filter(pl.col("tcl") >= 21 * 3600)


def main() -> None:
    Q = quotes()
    dam = load_iex_bundle(IEX_DIR)["dam_daily"].sort("date").select(pl.col("date").alias("day"),
          (pl.col("mcp_rs_mwh").shift(-1) - pl.col("mcp_rs_mwh")).alias("ddam"))
    Q = Q.join(dam, on="day", how="left")
    day, tk, dd = Q["day"].to_list(), Q["Ticker"].to_list(), Q["ddam"].to_numpy()
    px = {c: Q[c].to_numpy() for c in ("b0930", "a0930", "b1530", "a1530", "bcl", "acl", "t1530")}
    half = day[len(day) // 2]
    print(f"{Q.height} days {day[0]} -> {day[-1]}\n")
    exits = [("same-day close", 0, "cl"), ("next day 09:30", 1, "0930"), ("next day 15:30", 1, "1530"), ("next close", 1, "cl"),
             ("2nd day 09:30", 2, "0930"), ("2nd day close", 2, "cl"), ("3rd day close", 3, "cl"), ("5th day close", 5, "cl")]
    for k_thr in (300, 500):
        print(f"--- |dDAM| >= ₹{k_thr}, enter 15:30 ---")
        for lab, k, at in exits:
            res, busy = [], -1
            for i in range(len(day)):
                if i <= busy or not np.isfinite(dd[i]) or abs(dd[i]) < k_thr or not np.isfinite(px["b1530"][i]) or px["t1530"][i] < 15 * 3600:
                    continue
                j = i
                for _ in range(k):  # step forward k trading days on the same contract
                    if j + 1 < len(day) and tk[j + 1] == tk[i]:
                        j += 1
                xb, xa = px[f"b{at}"][j], px[f"a{at}"][j]
                if j < i + k or not np.isfinite(xb):        # contract ran out: its last close
                    xb, xa = px["bcl"][j], px["acl"][j]
                s = int(np.sign(dd[i]))
                ent, ex = (px["a1530"][i], xb) if s > 0 else (px["b1530"][i], xa)
                res.append((day[i], s * (ex - ent) * 50 - exact_rt_fee_rs(min(ent, ex), max(ent, ex))))
                busy = j - (1 if at != "cl" else 0)  # can re-enter on the exit day if the exit is before 15:30
            T = pl.DataFrame(res, schema=["d", "pnl"], orient="row")
            mo = T.group_by(pl.col("d").dt.strftime("%Y-%m")).agg(pl.col("pnl").sum())["pnl"].to_numpy()
            eq = T["pnl"].cum_sum()
            h1, h2 = T.filter(pl.col("d") < half)["pnl"].sum(), T.filter(pl.col("d") >= half)["pnl"].sum()
            print(f"  exit {lab:15s} trades {T.height:3d}  net ₹{T['pnl'].sum():>9,.0f}  per ₹{T['pnl'].mean():>6,.0f}  win {(T['pnl'] > 0).mean() * 100:4.1f}%  "
                  f"maxDD ₹{float((eq - eq.cum_max()).min()):>8,.0f}  +mo {np.sum(mo > 0):2d}/{len(mo)}  t {mo.mean() / (mo.std(ddof=1) / np.sqrt(len(mo))):+.2f}  "
                  f"| ₹{h1:,.0f} / ₹{h2:,.0f}")
        print()


if __name__ == "__main__":
    main()
