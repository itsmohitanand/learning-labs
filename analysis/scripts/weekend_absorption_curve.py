"""How long does MCX take to absorb the DAMs published while it was shut (Sat/Sun/Mon prints after a Friday close)?

Gaps of 2+ nights between trading days p and d, delivery month, same front contract through d+2.
  news      = sum over the closed-time DAM days p+2 .. d of (DAM - mean same weekday 1 and 2 weeks earlier) / days in month
              (the mechanical settlement effect of the weekend surprise; slope 1.0 = fully priced)
  later     = the same for DAM days published after d's open (DAM(d+1) at ~13:00 on d, DAM(d+2) at ~13:00 on d+1, ...)
  move(τ)   = mid at τ - mid at 23:20 on p
Regression move = b * news + c * later (no intercept), b and a bootstrap 90% interval at each τ.

  uv run python -m analysis.scripts.weekend_absorption_curve
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl

from prod.tech.config import IEX_DIR, MCX_CACHE_DIR

TIMES = ["09:01", "09:05", "09:15", "09:30", "10:00", "11:00", "12:00", "12:55", "14:00", "16:00", "19:00", "23:00"]


def sec(s: str) -> int:
    h, m = s.split(":"); return int(h) * 3600 + int(m) * 60


def main() -> None:
    dam = pl.read_parquet(IEX_DIR / "dam_daily.parquet").select("date", "mcp_rs_mwh")
    P = dict(zip(dam["date"], dam["mcp_rs_mwh"]))
    ds = pl.read_parquet(MCX_CACHE_DIR / "daily_summary.parquet").filter(pl.col("contract_rank") == 1).select("date", "ticker", "expiry")
    tk_of = dict(zip(ds["date"], ds["ticker"])); exp_of = dict(zip(ds["date"], ds["expiry"]))
    t = pl.read_parquet(MCX_CACHE_DIR / "front_ticks.parquet", columns=["day", "ts", "BuyPrice", "SellPrice"]).filter(
        (pl.col("BuyPrice") > 0) & (pl.col("SellPrice") > pl.col("BuyPrice"))).with_columns(((pl.col("BuyPrice") + pl.col("SellPrice")) / 2).alias("mid"))
    days = sorted(t["day"].unique().to_list())
    by_day = {d: (g["ts"].to_numpy(), g["mid"].to_numpy()) for (d,), g in t.sort("day", "ts").group_by("day")}

    def mid_at(day, s, before=False):
        ts, m = by_day[day]
        if before:
            i = np.searchsorted(ts, s, side="right") - 1
            return m[i] if i >= 0 and s - ts[i] < 3600 else np.nan
        i = np.searchsorted(ts, s)
        return m[i] if i < len(ts) and ts[i] - s < 900 else np.nan

    def surprise(x):
        ref = [P.get(x - dt.timedelta(7 * k)) for k in (1, 2)]
        return None if x not in P or None in ref else P[x] - float(np.mean(ref))

    rows = []
    for i in range(len(days) - 3):
        p, d = days[i], days[i + 1]
        if (d - p).days < 2 or tk_of.get(p) is None or any(tk_of.get(days[i + k]) != tk_of[p] for k in (1, 2, 3)):
            continue
        exp = exp_of[p]; y, m = exp.year, exp.month
        dim = (dt.date(y + (m == 12), m % 12 + 1, 1) - dt.date(y, m, 1)).days
        inm = lambda x: (x.year, x.month) == (y, m)
        unseen = [p + dt.timedelta(k) for k in range(2, (d - p).days + 1)]
        su = [surprise(x) for x in unseen]
        if None in su or not any(inm(x) for x in unseen):
            continue
        news = sum(s for x, s in zip(unseen, su) if inm(x)) / dim
        base = mid_at(p, sec("23:20"), before=True)
        for k in (0, 1, 2):
            day = days[i + 1 + k]
            for tau in TIMES:
                # DAM days published after d's open and before tau: DAM(day'+1) for each trading day day' in d..day with 13:00 < tau
                pub = [days[i + 1 + j] + dt.timedelta(1) for j in range(k + 1) if j < k or sec(tau) >= sec("13:05")]
                # a trading day before a closure publishes only its next day; closed-day DAMs come in the next gap (ignored)
                ls = [surprise(x) for x in pub]
                later = sum(s for x, s in zip(pub, ls) if s is not None and inm(x)) / dim
                rows.append({"p": p, "k": k, "tau": tau, "news": news, "later": later, "move": mid_at(day, sec(tau)) - base})
    df = pl.DataFrame(rows).filter(pl.col("move").is_not_nan())
    n_gaps = df["p"].n_unique()
    print(f"weekend/holiday gaps in the delivery month: {n_gaps}; median |news| ₹{df.filter((pl.col('k') == 0) & (pl.col('tau') == '09:30'))['news'].abs().median():.1f}/MWh\n")
    rng = np.random.default_rng(0)
    print(f"{'when':<14}{'n':>4}{'absorbed b':>12}{'90% interval':>18}{'later-DAM c':>13}")
    for k, lab in ((0, "Mon"), (1, "Tue"), (2, "Wed")):
        for tau in TIMES:
            s = df.filter((pl.col("k") == k) & (pl.col("tau") == tau))
            if s.height < 20:
                continue
            X = np.c_[s["news"].to_numpy(), s["later"].to_numpy()]; yv = s["move"].to_numpy()
            fit = lambda Xa, ya: np.linalg.lstsq(Xa, ya, rcond=None)[0] if Xa[:, 1].any() else np.r_[np.linalg.lstsq(Xa[:, :1], ya, rcond=None)[0], 0.0]
            b = fit(X, yv)
            bs = []
            for _ in range(2000):
                j = rng.integers(0, len(yv), len(yv)); bs.append(fit(X[j], yv[j])[0])
            lo, hi = np.percentile(bs, [5, 95])
            print(f"{lab} {tau:<10}{s.height:>4}{b[0]:>+12.2f}{f'[{lo:+.2f}, {hi:+.2f}]':>18}{b[1]:>+13.2f}")
        print()


if __name__ == "__main__":
    main()
