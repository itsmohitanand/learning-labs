"""Tick shock -> 2-hour move: can the last 100 trade-seconds predict the next 2 hours, net of spread and fees?

Front ELECDMBL contract (on its expiry day, the next one). Decision points every 5 min, 09:30-21:15 IST.
Features from the last 100 distinct seconds with a trade before t (plus a little context):
  r100 move, span (s) it took, volume, buy/sell-signed volume share, trade count, choppiness, shock = r100 / choppiness,
  book imbalance and spread at t, OI change over the window, move over the last 30 min and since the open, time of day.
Target: mid(t + 2h) - mid(t). Trading: one position at a time, cross the spread in and out, exact fees, 1 lot.
Models: monthly walk-forward XGB; baselines follow / fade the shock.

  uv run python -m analysis.scripts.tick_shock
"""

from __future__ import annotations

import datetime as dt
import io
import re
import zipfile

import numpy as np
import polars as pl
import xgboost as xgb

from prod.tech.config import MCX_CACHE_DIR, TICK_DIR
from prod.tech.costs import exact_rt_fee_rs

CACHE = MCX_CACHE_DIR / "front_ticks.parquet"
N_TS, HORIZON, STEP = 100, 2 * 3600, 300
T0, T1 = 9 * 3600 + 30 * 60, 21 * 3600 + 15 * 60
MON = {m: i for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}


def expiry_of(name: str) -> dt.date:
    d, m, y = re.search(r"ELECDMBL(\d{2})([A-Z]{3})(\d{2})FUT", name).groups()
    return dt.date(2000 + int(y), MON[m], int(d))


def load_front_ticks() -> pl.DataFrame:
    if CACHE.exists():
        return pl.read_parquet(CACHE)
    out = []
    for zp in sorted(TICK_DIR.rglob("*.zip")):
        day = dt.datetime.strptime(re.search(r"(\d{8})\.zip$", zp.name).group(1), "%d%m%Y").date()
        with zipfile.ZipFile(zp) as zf:
            names = sorted((n for n in zf.namelist() if n.endswith(".csv")), key=expiry_of)
            names = [n for n in names if expiry_of(n) > day] or names  # skip the contract expiring today
            if not names:
                continue
            raw = zf.read(names[0])
        if not raw:
            continue
        d = pl.read_csv(io.BytesIO(raw), schema_overrides={"Date": pl.String, "Time": pl.String}, infer_schema_length=0)
        d = d.select(
            pl.lit(day).alias("day"),
            (pl.col("Time").str.slice(0, 2).cast(pl.Int32) * 3600 + pl.col("Time").str.slice(3, 2).cast(pl.Int32) * 60
             + pl.col("Time").str.slice(6, 2).cast(pl.Int32)).alias("ts"),
            *[pl.col(c).cast(pl.Float64) for c in ("LTP", "BuyPrice", "BuyQty", "SellPrice", "SellQty", "LTQ", "OpenInterest")])
        out.append(d.with_row_index("seq"))
    T = pl.concat(out)
    T.write_parquet(CACHE)
    return T


def day_samples(d: pl.DataFrame) -> list[dict]:
    q = d.filter((pl.col("BuyPrice") > 0) & (pl.col("SellPrice") >= pl.col("BuyPrice")))
    if q.height < 200:
        return []
    qt, bid, ask = q["ts"].to_numpy(), q["BuyPrice"].to_numpy(), q["SellPrice"].to_numpy()
    bq, sq, oi = q["BuyQty"].to_numpy(), q["SellQty"].to_numpy(), q["OpenInterest"].to_numpy()
    mid = (bid + ask) / 2
    tr = q.filter(pl.col("LTQ") > 0).with_columns(
        pl.when(pl.col("LTP") >= pl.col("SellPrice")).then(1.0).when(pl.col("LTP") <= pl.col("BuyPrice")).then(-1.0).otherwise(0.0).alias("sgn"))
    sec = tr.group_by("ts", maintain_order=True).agg(pl.col("LTP").last(), pl.col("LTQ").sum().alias("v"),
                                                     (pl.col("LTQ") * pl.col("sgn")).sum().alias("sv"), pl.len().alias("n")).sort("ts")
    if sec.height < N_TS + 5:
        return []
    st, px, v, sv, n = (sec[c].to_numpy() for c in ("ts", "LTP", "v", "sv", "n"))
    cv, csv_, cn = np.r_[0, np.cumsum(v)], np.r_[0, np.cumsum(sv)], np.r_[0, np.cumsum(n)]
    dpx = np.abs(np.diff(px, prepend=px[0])); cd = np.r_[0, np.cumsum(dpx)]
    open_mid = mid[np.searchsorted(qt, 9 * 3600 + 60)] if qt[-1] > 9 * 3600 + 60 else mid[0]
    rows = []
    for t in range(T0, T1 + 1, STEP):
        i = np.searchsorted(st, t, side="right") - 1       # last trade-second <= t
        k = np.searchsorted(qt, t, side="right") - 1        # quote at t
        k2 = np.searchsorted(qt, t + HORIZON, side="right") - 1
        if i < N_TS or k < 0 or qt[-1] < t + HORIZON or t - st[i] > 1800:
            continue
        j = i - N_TS + 1
        k30 = max(np.searchsorted(qt, t - 1800, side="right") - 1, 0)
        kj = max(np.searchsorted(qt, st[j], side="right") - 1, 0)
        r100, chop = px[i] - px[j], cd[i + 1] - cd[j + 1]
        vol = cv[i + 1] - cv[j]
        rows.append({
            "t": t, "r100": r100, "span": float(st[i] - st[j]), "vol": vol, "ofi": (csv_[i + 1] - csv_[j]) / max(vol, 1),
            "ntr": float(cn[i + 1] - cn[j]), "chop": chop, "shock": r100 / max(chop, 1.0), "stale": float(t - st[i]),
            "imb": (bq[k] - sq[k]) / max(bq[k] + sq[k], 1), "spread": ask[k] - bid[k], "doi": oi[k] - oi[kj],
            "r30": mid[k] - mid[k30], "r_open": mid[k] - open_mid, "ltp_vs_mid": px[i] - mid[k],
            "bid": bid[k], "ask": ask[k], "bid2": bid[k2], "ask2": ask[k2], "y": mid[k2] - mid[k]})
    return rows


FEATS = ["r100", "span", "vol", "ofi", "ntr", "chop", "shock", "stale", "imb", "spread", "doi", "r30", "r_open", "ltp_vs_mid", "t"]


def trade(S: pl.DataFrame, side: np.ndarray) -> pl.DataFrame:
    """One position at a time: a signal at t holds to t + 2h; signals before that are skipped."""
    res, busy_until, day = [], -1, None
    for r, s in zip(S.iter_rows(named=True), side):
        if r["day"] != day:
            day, busy_until = r["day"], -1
        if s == 0 or r["t"] < busy_until:
            continue
        ent, ex = (r["ask"], r["bid2"]) if s > 0 else (r["bid"], r["ask2"])
        res.append((r["day"], s * (ex - ent) * 50 - exact_rt_fee_rs(min(ent, ex), max(ent, ex))))
        busy_until = r["t"] + HORIZON
    return pl.DataFrame(res, schema=["day", "pnl"], orient="row")


def summary(name: str, T: pl.DataFrame) -> None:
    if T.is_empty():
        print(f"{name:40s} no trades"); return
    mo = T.group_by(pl.col("day").dt.strftime("%Y-%m")).agg(pl.col("pnl").sum())["pnl"].to_numpy()
    eq = T["pnl"].cum_sum()
    t = mo.mean() / (mo.std(ddof=1) / np.sqrt(len(mo))) if len(mo) > 2 else float("nan")
    print(f"{name:40s} trades {T.height:4d}  net ₹{T['pnl'].sum():>9,.0f}  per trade ₹{T['pnl'].mean():>6,.0f}  "
          f"win {(T['pnl'] > 0).mean() * 100:4.1f}%  maxDD ₹{float((eq - eq.cum_max()).min()):>8,.0f}  +months {np.sum(mo > 0)}/{len(mo)}  t {t:+.2f}")


def main() -> None:
    ticks = load_front_ticks()
    rows = []
    for (day,), d in ticks.group_by("day", maintain_order=True):
        for r in day_samples(d.sort("seq")):
            rows.append({"day": day, **r})
    S = pl.DataFrame(rows).sort("day", "t")
    print(f"{S.height} decision points on {S['day'].n_unique()} days ({S['day'].min()} -> {S['day'].max()})")
    print(f"2h move: mean |y| ₹{S['y'].abs().mean():.1f}, median spread ₹{S['spread'].median():.0f}; "
          f"corr with r100 {np.corrcoef(S['r100'], S['y'])[0, 1]:+.3f}, shock {np.corrcoef(S['shock'], S['y'])[0, 1]:+.3f}, "
          f"ofi {np.corrcoef(S['ofi'], S['y'])[0, 1]:+.3f}, imb {np.corrcoef(S['imb'], S['y'])[0, 1]:+.3f}, r30 {np.corrcoef(S['r30'], S['y'])[0, 1]:+.3f}")

    start = dt.date(2025, 11, 1)
    E = S.filter(pl.col("day") >= start)
    print(f"\nOut-of-sample from {start}: {E.height} points\n-- rules on the shock (|shock| = |r100| / choppiness)")
    for k in (0.3, 0.5, 0.7):
        sh = E["shock"].to_numpy(); big = np.abs(sh) >= k
        summary(f"follow shock |shock|>={k}", trade(E, np.where(big, np.sign(sh), 0)))
        summary(f"fade shock   |shock|>={k}", trade(E, np.where(big, -np.sign(sh), 0)))

    X, y, days = S.select(FEATS).to_numpy(), S["y"].to_numpy(), S["day"].cast(pl.Datetime("ms")).to_numpy()
    pred = np.full(len(y), np.nan)
    prm = {"objective": "reg:squarederror", "max_depth": 3, "eta": 0.03, "lambda": 25.0, "min_child_weight": 50,
           "subsample": 0.75, "colsample_bytree": 0.6, "verbosity": 0}
    m = start
    while m <= S["day"].max():
        nx = dt.date(m.year + m.month // 12, m.month % 12 + 1, 1)
        tr, te = days < np.datetime64(m), (days >= np.datetime64(m)) & (days < np.datetime64(nx))
        if te.any():
            pred[te] = np.mean([xgb.train({**prm, "seed": s}, xgb.DMatrix(X[tr], label=y[tr]), 200).predict(xgb.DMatrix(X[te]))
                                for s in range(3)], axis=0)
        m = nx
    ok = np.isfinite(pred)
    Eo, po = S.filter(pl.Series(ok)), pred[ok]
    print(f"\n-- XGB on last-100-trade-second features (monthly walk-forward): corr(pred, 2h move) {np.corrcoef(po, Eo['y'])[0, 1]:+.3f}, "
          f"direction hit {np.mean(np.sign(po) == np.sign(Eo["y"].to_numpy())) * 100:.1f}%")
    for thr in (5, 10, 15, 20, 30):
        summary(f"XGB |pred| >= {thr}", trade(Eo, np.where(np.abs(po) >= thr, np.sign(po), 0)))


if __name__ == "__main__":
    main()


def large_moves() -> None:
    """Direction accuracy restricted to large moves: by the size of the actual 2h move, the shock, and the forecast."""
    ticks = load_front_ticks()
    rows = [{"day": day, **r} for (day,), d in ticks.group_by("day", maintain_order=True) for r in day_samples(d.sort("seq"))]
    S = pl.DataFrame(rows).sort("day", "t")
    X, y, days = S.select(FEATS).to_numpy(), S["y"].to_numpy(), S["day"].cast(pl.Datetime("ms")).to_numpy()
    prm = {"objective": "reg:squarederror", "max_depth": 3, "eta": 0.03, "lambda": 25.0, "min_child_weight": 50,
           "subsample": 0.75, "colsample_bytree": 0.6, "verbosity": 0}
    pred, m = np.full(len(y), np.nan), dt.date(2025, 11, 1)
    while m <= S["day"].max():
        nx = dt.date(m.year + m.month // 12, m.month % 12 + 1, 1)
        tr, te = days < np.datetime64(m), (days >= np.datetime64(m)) & (days < np.datetime64(nx))
        if te.any():
            pred[te] = xgb.train({**prm, "seed": 0}, xgb.DMatrix(X[tr], label=y[tr]), 200).predict(xgb.DMatrix(X[te]))
        m = nx
    ok = np.isfinite(pred); p, yy, sh = pred[ok], y[ok], S["shock"].to_numpy()[ok]
    hit = lambda a, b, k: f"{np.mean(np.sign(a[k]) == np.sign(b[k])) * 100:5.1f}% (n={k.sum()})"
    print("Direction hit, out-of-sample from 2025-11 (50% = coin flip)")
    for q in (0.0, 0.8, 0.9, 0.95, 0.99):
        big = np.abs(yy) >= np.quantile(np.abs(yy), q)
        print(f"  actual |2h move| top {100 - q * 100:4.0f}% (>= ₹{np.quantile(np.abs(yy), q):4.0f}):  XGB {hit(p, yy, big)}   "
              f"follow-shock {hit(sh, yy, big & (sh != 0))}")
    for q in (0.9, 0.95, 0.99):
        k = np.abs(p) >= np.quantile(np.abs(p), q)
        print(f"  XGB |forecast| top {100 - q * 100:3.0f}%: hit {hit(p, yy, k)}")
        k = np.abs(sh) >= np.quantile(np.abs(sh), q)
        print(f"  |shock| top {100 - q * 100:3.0f}%:        follow hit {hit(sh, yy, k)}")
