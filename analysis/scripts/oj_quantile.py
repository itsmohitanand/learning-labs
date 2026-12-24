"""OJ with XGBoost quantile models: do quantile-based bets beat the point forecast? (quick test)

Same OJ nights, features, walk-forward months and fills as oj_stack (entry 23:10-23:20 quote, exit 09:30, from 2025-11).
One multi-quantile XGB per month (5 seeds), with 9 quantiles (0.1..0.9) or just 3 (0.2, 0.5, 0.8). Crossing quantiles
are counted before they are sorted. P(jump > C) is read off the interpolated quantiles, C = cost.

  uv run python -m analysis.scripts.oj_quantile
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import xgboost as xgb

from analysis.scripts.oj_stack import oj_panel, oj_trades, summary, walk_forward
from prod.quant.models.overnight_jump import OvernightJumpConfig
from prod.tech.config import IEX_DIR, TICK_DIR
from prod.tech.costs import exact_rt_fee_rs
from prod.tech.data_feeds import load_iex_bundle, load_mcx_rank1_panel

START = dt.date(2025, 11, 1)


def quantile_wf(P: pl.DataFrame, cols: list[str], Q: np.ndarray) -> tuple[np.ndarray, float]:
    c = OvernightJumpConfig()
    prm = {"objective": "reg:quantileerror", "quantile_alpha": Q, "max_depth": c.max_depth, "eta": c.eta,
           "lambda": c.reg_lambda, "min_child_weight": c.min_child_weight, "colsample_bytree": c.colsample_bytree,
           "subsample": c.subsample, "verbosity": 0}
    X = P.select(cols).to_numpy().astype(float); y = P["y"].to_numpy(); d = P["date"].to_numpy()
    out = np.full((len(y), len(Q)), np.nan)
    crossed, total = 0, 0
    for yr, mo in sorted({(x.year, x.month) for x in P["date"].to_list() if x >= START}):
        m0 = np.datetime64(dt.date(yr, mo, 1)); m1 = np.datetime64(dt.date(yr + mo // 12, mo % 12 + 1, 1))
        tr, te = d < m0, (d >= m0) & (d < m1)
        if tr.sum() < 60 or te.sum() == 0:
            continue
        ps = [xgb.train({**prm, "seed": s}, xgb.DMatrix(X[tr], label=y[tr]), num_boost_round=c.n_estimators * 2)
              .predict(xgb.DMatrix(X[te])) for s in range(5)]
        avg = np.mean(ps, axis=0)
        crossed += int(np.sum(np.any(np.diff(avg, axis=1) < 0, axis=1))); total += len(avg)
        out[te] = np.sort(avg, axis=1)  # sort: no crossing quantiles
    return out, crossed / max(total, 1)


def prob_above(qs: np.ndarray, c: float, Q: np.ndarray) -> np.ndarray:
    """P(y > c) from the quantiles, linear in between, half the outer tail mass beyond the outer ones."""
    return np.array([1 - np.interp(c, row, Q, left=Q[0] / 2, right=1 - (1 - Q[-1]) / 2) for row in qs])


def main() -> None:
    iex = load_iex_bundle(IEX_DIR)
    mcx = load_mcx_rank1_panel(TICK_DIR, entry_window=(540, 570), close_window=(23 * 60 + 10, 23 * 60 + 20))
    P, cols = oj_panel(iex, mcx)
    Wx = walk_forward(P, cols, START)
    for thr in (10, 15, 20):
        T = oj_trades(Wx, thr, False); print(summary(f"point XGB |pred|>={thr} (today)", T["date"], T["pnl"]))
    for Q in (np.arange(0.1, 0.91, 0.1), np.array([0.2, 0.5, 0.8])):
        test(P, cols, Wx, np.round(Q, 2))


def test(P, cols, Wx, Q) -> None:
    qs_all, crossed = quantile_wf(P, cols, Q)
    ok = np.isfinite(qs_all[:, 0])
    W = P.filter(pl.Series(ok)); qs = qs_all[ok]
    assert Wx["date"].to_list() == W["date"].to_list()
    y = W["y"].to_numpy(); mid = int(np.argmin(np.abs(Q - 0.5)))
    C = float(((W["p_ca"] - W["p_cb"]) + (W["a10"] - W["b10"])).median() / 2) + exact_rt_fee_rs(6000, 6000) / 50
    cover = {f"q{int(round(q*100))}": f"{np.mean(y <= qs[:, i]) * 100:.0f}%" for i, q in enumerate(Q)}
    print(f"\n===== {len(Q)} quantiles {list(Q)}: {len(y)} nights, cost C = ₹{C:.1f}, nights with crossing quantiles {crossed * 100:.1f}%")
    print(f"calibration (share of jumps below each quantile): {cover}")
    print(f"corr(median, jump) {np.corrcoef(qs[:, mid], y)[0, 1]:+.3f}   corr(XGB point, jump) {np.corrcoef(Wx['pred'], y)[0, 1]:+.3f}")

    def run(side, label):
        side = side.astype(int)
        ent = np.where(side > 0, W["p_ca"], W["p_cb"]); ex = np.where(side > 0, W["b10"], W["a10"])
        f = np.array([exact_rt_fee_rs(min(a, b), max(a, b)) for a, b in zip(ent, ex)])
        pnl = side * (ex - ent) * 50 - f; k = side != 0
        dates = W["date"].to_list()
        print(summary(label, [dates[int(i)] for i in np.nonzero(k)[0]], pnl[k]))

    p_up, p_dn = prob_above(qs, C, Q), 1 - prob_above(qs, -C, Q)
    for p in (0.55, 0.60, 0.65, 0.70):
        run(np.where(p_up >= p, 1, np.where(p_dn >= p, -1, 0)), f"P(win after cost) >= {p:.2f}")
    for thr in (10, 15):
        run(np.where(np.abs(qs[:, mid]) >= thr, np.sign(qs[:, mid]), 0), f"median |q50|>={thr}")
    pt = Wx["pred"].to_numpy()
    for thr in (10, 15):
        side = np.where(np.abs(pt) >= thr, np.sign(pt), 0)
        conf = np.where(side > 0, p_up, p_dn)
        for p in (0.55, 0.60):
            run(np.where(conf >= p, side, 0), f"point |pred|>={thr} AND P>={p:.2f}")


if __name__ == "__main__":
    main()


def matched(target: int = 85) -> None:
    """Every rule at about `target` trades: rank nights by its confidence score and take the top ones."""
    iex = load_iex_bundle(IEX_DIR)
    mcx = load_mcx_rank1_panel(TICK_DIR, entry_window=(540, 570), close_window=(23 * 60 + 10, 23 * 60 + 20))
    P, cols = oj_panel(iex, mcx)
    Wx = walk_forward(P, cols, START)
    W = Wx
    C = float(((W["p_ca"] - W["p_cb"]) + (W["a10"] - W["b10"])).median() / 2) + exact_rt_fee_rs(6000, 6000) / 50
    dates = W["date"].to_list()

    def run(side, score, label):
        k = np.zeros(len(side), bool)
        k[np.argsort(-score)[:target]] = True
        side = np.where(k, side, 0).astype(int)
        ent = np.where(side > 0, W["p_ca"], W["p_cb"]); ex = np.where(side > 0, W["b10"], W["a10"])
        f = np.array([exact_rt_fee_rs(min(a, b), max(a, b)) for a, b in zip(ent, ex)])
        pnl = side * (ex - ent) * 50 - f; k = side != 0
        cut = np.sort(score)[::-1][target - 1]
        print(summary(f"{label} (score >= {cut:.2f})", [dates[int(i)] for i in np.nonzero(k)[0]], pnl[k]))

    pt = W["pred"].to_numpy()
    print(f"all rules at {target} trades, cost C = ₹{C:.1f}")
    run(np.sign(pt), np.abs(pt), "point XGB |pred|")
    for Q in ([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], [0.2, 0.5, 0.8], [0.35, 0.5, 0.65], [0.4, 0.5, 0.6]):
        Q = np.array(Q)
        qs, crossed = quantile_wf(P, cols, Q)
        qs = qs[np.isfinite(qs[:, 0])]
        p_up, p_dn = prob_above(qs, C, Q), 1 - prob_above(qs, -C, Q)
        side = np.where(p_up >= p_dn, 1, -1)
        conf = np.maximum(p_up, p_dn)
        run(side, conf, f"P(win) from q{list(Q)}")
        run(np.where(side == np.sign(pt), side, 0), conf + 1e-6 * np.abs(pt), f"P(win) q{list(Q)}, agrees w/ point")


if __name__ == "__main__":
    import sys
    if "--matched" in sys.argv:
        matched()
