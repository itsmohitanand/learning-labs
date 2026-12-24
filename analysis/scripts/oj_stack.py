"""OvernightJump (OJ) on top of MorningPulse (MP): honest walk-forward OJ, then three ways to stack it.

OJ trade: enter at the evening close of day p (≈23:30 last quote, cross the spread), exit at 09:30 of the next MCX
trading day d (cross). Features are only what is known at 23:20 on p:
  * MP's morning features of p (all <= 10:00 of p),
  * the DAM for p+1 (published ~13:00 on p) — the old panel used DAM(d), which on a Monday is Sunday's print (lookahead),
  * MTD DDR to p, RTM-DAM spreads cleared up to 22:45 of p, days to expiry from p,
  * p's intraday change = close(p) − 09:30 mid(p).
Walk-forward by month: the model for month M is trained on OJ nights with d before the 1st of M.

Stacks (1 lot each, real bid/ask, exact fees):
  A  MP + OJ as an independent extra lot (up to 2 lots open)
  B  OJ only on nights MP is flat (never more than 1 lot)
  C  OJ as MP's exit filter: on MP's scheduled close exit, if OJ agrees with the position, exit at 09:30 next day instead

  uv run python -m analysis.scripts.oj_stack
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import xgboost as xgb

from prod.quant.backtest import run_backtest
from prod.quant.execution_strategy import MorningPulseConfig, MorningPulseStrategy
from prod.quant.features import build_feature_table
from prod.quant.models.overnight_jump import OvernightJumpConfig, compute_live_eve_rtm
from prod.tech.config import IEX_DIR, MCX_CACHE_DIR, PSP_DIR, TICK_DIR, WEATHER_DIR
from prod.tech.costs import exact_rt_fee_rs
from prod.tech.data_feeds import compute_monthly_ddr_map, load_iex_bundle, load_mcx_rank1_panel, load_psp_weighted_weather

LOT = 50


def oj_panel(iex, mcx) -> tuple[pl.DataFrame, list[str]]:
    wx = load_psp_weighted_weather(WEATHER_DIR, PSP_DIR)
    df_f, fcols, _ = build_feature_table(iex, wx, require_target=False)
    dam = iex["dam_daily"].sort("date").with_columns(
        (pl.col("mcp_rs_mwh") * pl.col("mcv_mwh")).alias("pv"), pl.col("date").dt.strftime("%Y-%m").alias("m"))
    dam = dam.with_columns((pl.col("pv").cum_sum().over("m") / pl.col("mcv_mwh").cum_sum().over("m")).alias("mtd_ddr"))
    dmap = dam.select("date", "mcp_rs_mwh", "mtd_ddr")
    m = (mcx.sort(["ticker", "date"]).with_columns(
            pl.col("date").shift(1).over("ticker").alias("p"),
            pl.col("cb").shift(1).over("ticker").alias("p_cb"), pl.col("ca").shift(1).over("ticker").alias("p_ca"),
            (0.5 * (pl.col("b10") + pl.col("a10"))).shift(1).over("ticker").alias("p_mid930"),
            pl.col("in_deliv").shift(1).over("ticker").alias("p_in_deliv"))
         .filter(pl.col("p").is_not_null() & pl.col("p_cb").is_finite() & pl.col("b10").is_finite())
         .with_columns(((pl.col("p_cb") + pl.col("p_ca")) / 2).alias("p_close"),
                       (pl.col("p") + pl.duration(days=1)).alias("p1")))
    P = (m.join(df_f.select(["date"] + fcols).rename({"date": "p"}), on="p", how="inner")
          .join(compute_live_eve_rtm(iex).rename({"prev_date": "p"}), on="p", how="left")
          .join(dmap.rename({"date": "p1", "mcp_rs_mwh": "dam_p1"}).drop("mtd_ddr"), on="p1", how="inner")
          .join(dmap.rename({"date": "p", "mcp_rs_mwh": "dam_p"}), on="p", how="inner")
          .with_columns(
              (pl.col("dam_p1") - pl.col("dam_p")).alias("oj_ddam"),
              (pl.col("dam_p1") - pl.col("p_close")).alias("oj_dam_basis"),
              (pl.col("mtd_ddr") - pl.col("p_close")).alias("oj_mtd_basis"),
              (pl.col("p_close") - pl.col("p_mid930")).alias("oj_intraday"),
              (pl.col("expiry") - pl.col("p")).dt.total_days().cast(pl.Float64).alias("oj_dte"),
              pl.col("p_in_deliv").cast(pl.Float64).alias("oj_in_deliv"),
              ((pl.col("b10") + pl.col("a10")) / 2 - (pl.col("p_cb") + pl.col("p_ca")) / 2).alias("y"))
          .sort("date"))
    cols = fcols + ["oj_ddam", "oj_dam_basis", "oj_mtd_basis", "oj_intraday", "oj_dte", "oj_in_deliv",
                    "rtm_day_spd_live", "rtm_eve_spd_live", "rtm_late_spd_live", "rtm_eve_cap_live"]
    return P, cols


def walk_forward(P: pl.DataFrame, cols: list[str], first: dt.date, min_train: int = 60) -> pl.DataFrame:
    c = OvernightJumpConfig()
    prm = {"objective": "reg:squarederror", "max_depth": c.max_depth, "eta": c.eta, "lambda": c.reg_lambda,
           "min_child_weight": c.min_child_weight, "colsample_bytree": c.colsample_bytree, "subsample": c.subsample,
           "verbosity": 0}
    X = P.select(cols).to_numpy().astype(float); y = P["y"].to_numpy(); d = P["date"].to_numpy()
    pred = np.full(len(y), np.nan)
    months = sorted({(x.year, x.month) for x in P["date"].to_list() if x >= first})
    for yr, mo in months:
        m0 = np.datetime64(dt.date(yr, mo, 1)); m1 = np.datetime64(dt.date(yr + mo // 12, mo % 12 + 1, 1))
        tr, te = d < m0, (d >= m0) & (d < m1)
        if tr.sum() < min_train or te.sum() == 0:
            continue
        ps = []
        for seed in range(5):  # a small seed bag: 300 rows make a single tree ensemble noisy
            b = xgb.train({**prm, "seed": seed}, xgb.DMatrix(X[tr], label=y[tr]), num_boost_round=c.n_estimators)
            ps.append(b.predict(xgb.DMatrix(X[te])))
        pred[te] = np.mean(ps, axis=0)
    return P.with_columns(pl.Series("pred", pred)).filter(pl.col("pred").is_finite())


def oj_trades(W: pl.DataFrame, thr: float, deliv_only: bool) -> pl.DataFrame:
    s = np.where(W["pred"].abs() >= thr, np.sign(W["pred"]), 0)
    if deliv_only:
        s = np.where(W["oj_in_deliv"] > 0, s, 0)
    ent = np.where(s > 0, W["p_ca"], W["p_cb"]); ex = np.where(s > 0, W["b10"], W["a10"])
    fee = np.array([exact_rt_fee_rs(min(a, b), max(a, b)) for a, b in zip(ent, ex)])
    pnl = np.where(s != 0, s * (ex - ent) * LOT - fee, 0.0)
    return W.select("p", "date", "pred", "y").with_columns(pl.Series("side", s.astype(int)), pl.Series("pnl", pnl)).filter(pl.col("side") != 0)


def summary(name: str, dates, pnls) -> str:
    T = pl.DataFrame({"d": dates, "pnl": pnls}).sort("d")
    if T.is_empty():
        return f"{name:44s} no trades"
    eq = T["pnl"].cum_sum(); dd = float((eq - eq.cum_max()).min())
    mo = T.group_by(pl.col("d").dt.strftime("%Y-%m")).agg(pl.col("pnl").sum())["pnl"].to_numpy()
    t = mo.mean() / (mo.std(ddof=1) / np.sqrt(len(mo))) if len(mo) > 2 else float("nan")
    return (f"{name:44s} n={T.height:3d} net ₹{T['pnl'].sum():>9,.0f}  win {np.mean(T["pnl"].to_numpy() > 0) * 100:4.1f}%  "
            f"maxDD ₹{dd:>8,.0f}  +months {np.sum(mo > 0)}/{len(mo)}  t(month) {t:+.2f}")


def main() -> None:
    iex = load_iex_bundle(IEX_DIR)
    mcx = load_mcx_rank1_panel(TICK_DIR, entry_window=(540, 570))
    P, cols = oj_panel(iex, mcx)
    first = dt.date(2025, 11, 1)
    W = walk_forward(P, cols, first)
    ic = np.corrcoef(W["pred"], W["y"])[0, 1]
    hit = float(np.mean(np.sign(W["pred"].to_numpy()) == np.sign(W["y"].to_numpy())))
    print(f"OJ panel {P.height} nights ({P['date'].min()} -> {P['date'].max()}); out-of-sample {W.height} nights from {first}")
    print(f"OJ out-of-sample: corr(pred, jump) {ic:+.3f}, direction hit {hit * 100:.1f}%, mean |jump| ₹{W['y'].abs().mean():.1f}, "
          f"spread at entry ₹{(W['p_ca'] - W['p_cb']).median():.0f} + exit ₹{(W['a10'] - W['b10']).median():.0f}")

    # MP baseline over the same window
    oof = pl.read_parquet(MCX_CACHE_DIR / "oof_predictions_monthly.parquet").select("date", "mu", "sd", "p_win")
    r = run_backtest(mcx, oof, MorningPulseStrategy(MorningPulseConfig()), ddr_map=compute_monthly_ddr_map(iex["dam_daily"]))
    MP = pl.DataFrame(r["trades"]).with_columns(pl.col("entry_date").cast(pl.Date), pl.col("exit_date").cast(pl.Date)).filter(pl.col("entry_date") >= first)
    print("\n" + summary("MP alone (from 2025-11)", MP["exit_date"], MP["pnl_rs"]))

    print("\n-- OJ alone")
    for thr in (10, 20, 30, 40):
        for dl in (False, True):
            T = oj_trades(W, thr, dl)
            print(summary(f"OJ |pred|>={thr}{' deliv-month' if dl else ''}", T["date"], T["pnl"]))

    # MP holding intervals: a night (p -> d) is "MP open" if MP holds across it
    held = set()
    for e, x in zip(MP["entry_date"], MP["exit_date"]):
        for p in W.filter((pl.col("p") >= e) & (pl.col("p") < x))["p"].to_list():
            held.add(p)
    print("\n-- Stacks (MP + OJ)")
    for thr in (20, 30):
        T = oj_trades(W, thr, False)
        A_d = MP["exit_date"].to_list() + T["date"].to_list(); A_p = MP["pnl_rs"].to_list() + T["pnl"].to_list()
        print(summary(f"A  MP + OJ extra lot, thr {thr}", A_d, A_p))
        Tb = T.filter(~pl.col("p").is_in(list(held)))
        print(summary(f"B  MP + OJ when MP flat, thr {thr}", MP["exit_date"].to_list() + Tb["date"].to_list(),
                      MP["pnl_rs"].to_list() + Tb["pnl"].to_list()))
        dm = {a: b for a, b in zip(MP["exit_date"].to_list(), MP["pnl_rs"].to_list())}
        om = {}
        for a, b in zip(T["date"].to_list(), T["pnl"].to_list()):
            om[a] = om.get(a, 0) + b
        alld = sorted(set(dm) | set(om))
        mp_m = pl.DataFrame({"d": alld, "mp": [dm.get(x, 0.0) for x in alld], "oj": [om.get(x, 0.0) for x in alld]})
        mm = mp_m.group_by(pl.col("d").dt.strftime("%Y-%m")).agg(pl.col("mp").sum(), pl.col("oj").sum())
        print(f"   monthly corr(MP, OJ) {np.corrcoef(mm['mp'], mm['oj'])[0, 1]:+.2f}")

    # C: OJ as MP's exit filter
    Wd = {p: (pr, b, a) for p, pr, b, a in zip(W["p"].to_list(), W["pred"].to_list(), W["b10"].to_list(), W["a10"].to_list())}
    closes = {d_: (cb, ca) for d_, cb, ca in zip(mcx["date"].to_list(), mcx["cb"].to_list(), mcx["ca"].to_list())}
    for thr in (0, 20, 40):
        out, n_hold = [], 0
        for tr in MP.iter_rows(named=True):
            pnl, x = tr["pnl_rs"], tr["exit_date"]
            cl = closes.get(x)
            is_close_exit = cl is not None and tr["exit_px"] in cl
            if is_close_exit and x in Wd and np.sign(Wd[x][0]) == tr["side"] and abs(Wd[x][0]) >= thr:
                pr, b, a = Wd[x]
                new_ex = b if tr["side"] > 0 else a
                fee_new = exact_rt_fee_rs(min(tr["entry_px"], new_ex), max(tr["entry_px"], new_ex))
                pnl = tr["side"] * (new_ex - tr["entry_px"]) * LOT - fee_new
                n_hold += 1
            out.append(pnl)
        print(summary(f"C  MP, hold overnight if OJ agrees (|pred|>={thr}) [{n_hold} held]", MP["exit_date"], out))


if __name__ == "__main__":
    main()
