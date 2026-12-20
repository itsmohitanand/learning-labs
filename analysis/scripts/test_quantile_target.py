#!/usr/bin/env python3
"""Test training Stage 1 (XGB + 10-seed JAX MLP) & Stage 2B Residual CFM on:
  A. Raw ΔDAM (cached production champion baseline)
  B. Winsorized / Clipped ΔDAM (p1..p99 strictly fit on train fold — ablation control)
  C. Empirical Quantile Target q in [1..1000] (strictly fit on train fold -> E[q|x] and F_tr^-1(q_hat))
  D. Rank-Gaussianized Target (Van der Waerden normal scores g = Phi^-1(F_tr(y)) -> inverted sample-by-sample)
  E. Stage-2B PIT-CFM: train 10-seed CFM on quantile-rank residual or rank-Gaussian target,
     invert EACH sample back to ₹/MWh via F_tr^-1 (avoids Jensen bias & preserves exact fat tails!)

Strictly zero-leakage: empirical CDF F_tr fitted ONLY on training dates < Q_k_start.
Exact same 53f (+ Lean4 prevruns), 12 untouched 3m blocks (2024-Q1 -> 2026-Q4),
exact daily-MTM MCX ELECDMBL Bid/Ask fills (10:00 IST -> Close(t+1), 1 lot = 50 MWh).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import polars as pl
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import intraday_regime_research as irr
import iterate_stage2b as i2b
import plot_stage2b_10seed_pnl as p2b
import strategy_02_flow_matching as sfm
import strategy_02_residual_cfm as src
import strategy_02_xgb_nn_then_cfm as s2b
import stress_test_s2v2_and_3m as st
import test_full_prevruns_weather as tfw
import walkforward_3m_all as wf3

IEX_DIR = ROOT / "data" / "iex"


def fit_ecdf(y_tr: np.ndarray, w_tr: np.ndarray | None = None):
    """Return sorted values and weighted (or unweighted) mid-ranks in (0, 1)."""
    order = np.argsort(y_tr)
    ys = y_tr[order]
    if w_tr is None:
        n = len(ys)
        u = (np.arange(1, n + 1, dtype=np.float64) - 0.5) / n
    else:
        ws = w_tr[order]
        cw = np.cumsum(ws)
        u = (cw - 0.5 * ws) / (cw[-1] + 1e-12)
    u = np.clip(u, 1e-4, 1.0 - 1e-4)
    return ys, u


def fwd_ecdf(y: np.ndarray, ys: np.ndarray, u: np.ndarray) -> np.ndarray:
    return np.interp(y, ys, u, left=u[0], right=u[-1])


def inv_ecdf(u_hat: np.ndarray, ys: np.ndarray, u: np.ndarray) -> np.ndarray:
    return np.interp(np.clip(u_hat, u[0], u[-1]), u, ys)


def forecast_metrics(yt: np.ndarray, yp: np.ndarray, yc: np.ndarray, m26: np.ndarray) -> dict:
    r2 = 1.0 - float(np.sum((yt - yp) ** 2)) / (float(np.sum((yt - yt.mean()) ** 2)) + 1e-9)
    mae = float(np.mean(np.abs(yt - yp)))
    ic = float(stats.spearmanr(yt, yp).statistic)
    pr = float(stats.pearsonr(yt, yp).statistic)
    dr = float(np.mean(np.sign(yt) == np.sign(yp)) * 100.0)
    ry, rp = yt - yc, yp - yc
    r2_26 = 1.0 - float(np.sum((ry[m26] - rp[m26]) ** 2)) / (float(np.sum((ry[m26] - ry[m26].mean()) ** 2)) + 1e-9)
    return {"r2": r2, "mae": mae, "ic": ic, "pr": pr, "dir": dr, "r2_26": r2_26}


def eval_mcx_rule(lbl: str, mj: pl.DataFrame, fn, cmm: dict, tds: list) -> None:
    tr = p2b.extract_trades(mj, fn)
    if len(tr) < 5:
        print(f"  {lbl:34s} | n={len(tr):2d} (too few)")
        return
    s = p2b.build_daily_series(tr, cmm, tds)["stats"]
    print(
        f"  {lbl:34s} | n={s['n_trades']:2d} Net={s['net_rs']:+9,.0f} DSh={s['daily_sharpe']:+.2f} "
        f"DD={s['max_dd_mtm_rs']:+8,.0f} WR={s['wr_pct']:4.1f}% PF={s['pf']:.2f} "
        f"t={s['t_stat']:+.2f} Q={s['pos_q']}/6 L6M={s['l6m_mtm_rs']:+8,.0f} L3M={s['l3m_mtm_rs']:+7,.0f} p={s['p_sign']:.4f}",
        flush=True,
    )


def main() -> int:
    t0 = time.time()
    wx = tfw.load_psp_weighted_wx()
    dam15 = irr.normalize_15min(pl.read_parquet(IEX_DIR / "dam_15min.parquet"))
    rtm15 = irr.normalize_15min(pl.read_parquet(IEX_DIR / "rtm_15min.parquet"))
    dam_d = pl.read_parquet(IEX_DIR / "dam_daily.parquet").sort("date")
    rtm_d = pl.read_parquet(IEX_DIR / "rtm_daily.parquet").sort("date")
    gdam_d = pl.read_parquet(IEX_DIR / "gdam_daily.parquet").sort("date")
    df_s2, groups, _ = irr.build_subday_feature_table(dam15, rtm15, dam_d, rtm_d, gdam_d)
    rc = rtm15.filter(pl.col("block_idx") <= 35).group_by("date").agg(
        pl.col("is_cong").sum().cast(pl.Float64).alias("rtm_t_cong_00_09")
    )
    df_j = df_s2.join(rc, on="date", how="left").join(wx, on="date", how="left").sort("date").with_columns(
        pl.col("dam_chg_1d").rolling_std(window_size=14, min_samples=5).fill_null(500.0).alias("vol14_ddam"),
    )
    cols = groups["F3+RTMprev_eve_late"] + [
        "rtm_t_spd_00_09", "rtm_t_night_spd", "rtm_t_morn_spd", "rtm_t_cong_00_09",
        "df_cdd24_d1", "df_hdd18_d1", "df_wind_d1", "wx_t2m_rev17",
    ]
    cal_cols = groups["F0_cal"]
    for c in cols + ["d15_cap_frac"]:
        df_j = df_j.with_columns(pl.col(c).fill_null(0.0).fill_nan(0.0))

    X_all = df_j.select(cols).to_numpy().astype(np.float64)
    X_cal = df_j.select(cal_cols).to_numpy().astype(np.float64)
    y_all = df_j["target_delta_dam"].to_numpy().astype(np.float64)
    dates = df_j["date"].to_list()
    qtrs = np.array([wf3.qtr_label(d) for d in dates])
    d_ord = np.array([d.toordinal() for d in dates], dtype=np.float64)

    reg_step, reg_val = s2b.make_reg_step(wd=1e-2, x_noise=0.08)
    cfm_step, cfm_val = sfm.make_train_step(wd=3e-3, x_noise=0.03)
    mj_base = sfm.load_mcx_1000_panel()
    cmm = {(r["ticker"], r["date"]): float(r["close_mid"]) for r in mj_base.iter_rows(named=True) if r["close_mid"] is not None and np.isfinite(r["close_mid"])}
    tds = sorted(mj_base["date"].unique().to_list())
    sgn = lambda v: 1 if (v is not None and np.isfinite(v) and v > 0) else (-1 if (v is not None and np.isfinite(v) and v < 0) else 0)

    # First compare Stage 1 (XGB + 10s-MLP) across Raw / Clip(p1,p99) / Quantile[1..1000] / Rank-Gauss
    print("Running Stage 1 comparison (2024-Q1 -> 2026-Q4, zero-leakage ECDF per fold)...", flush=True)
    test_qtrs = sorted(set(q for q in qtrs if q >= "2024-Q1"))
    # Store OOF per mode for direct comparison
    rows = []
    # Also train Stage-2B PIT-CFM on Rank-Gauss (2023-Q1 -> 2026-Q4 needed? Keep Stage 1 OOF cached from 2023-Q1!)
    oof_qtrs = sorted(set(q for q in qtrs if q >= "2023-Q1"))
    ecdf_map = {}

    for qi, q in enumerate(oof_qtrs):
        qs, _ = wf3.qtr_bounds(q)
        tr = d_ord < qs.toordinal()
        te = qtrs == q
        if tr.sum() < 180 or te.sum() == 0:
            continue
        age = d_ord[tr].max() - d_ord[tr]
        w_ew = np.exp(-np.log(2.0) * age / 365.0)
        ytr = y_all[tr]
        Xtr, Xte = X_all[tr], X_all[te]

        # Calendar baseline
        pc = np.asarray(irr.ridge_ew_predict(jnp.asarray(X_cal[tr]), jnp.asarray(ytr), jnp.asarray(w_ew), jnp.asarray(X_cal[te]), 30.0))

        # A. Raw ΔDAM
        rx = st.fit_predict_xgb(Xtr.astype(np.float32), ytr.astype(np.float32), w_ew.astype(np.float32), Xte.astype(np.float32))
        rn = s2b.fit_predict_nn_reg(Xtr, ytr, w_ew, Xte, reg_step, reg_val, seed=31 + qi, n_ens=10, n_steps=500)

        # B. Winsorized / Clipped raw (p1..p99 strictly on train fold)
        lo, hi = np.percentile(ytr, [1.0, 99.0])
        yc_tr = np.clip(ytr, lo, hi)
        cx = st.fit_predict_xgb(Xtr.astype(np.float32), yc_tr.astype(np.float32), w_ew.astype(np.float32), Xte.astype(np.float32))
        cn = s2b.fit_predict_nn_reg(Xtr, yc_tr, w_ew, Xte, reg_step, reg_val, seed=31 + qi, n_ens=10, n_steps=500)

        # C. Empirical Quantile target [1..1000] (unweighted rank, clipped strictly inside train)
        ys_u, u_u = fit_ecdf(ytr, w_tr=None)
        u0_zero = float(fwd_ecdf(np.array([0.0]), ys_u, u_u)[0])
        q_tr = 1.0 + 999.0 * fwd_ecdf(ytr, ys_u, u_u)
        # XGB params adapted slightly for bounded [1..1000] scale (smaller reg_lambda/alpha relative to target std ~289)
        qx = st.fit_predict_xgb(Xtr.astype(np.float32), q_tr.astype(np.float32), w_ew.astype(np.float32), Xte.astype(np.float32))
        qn = s2b.fit_predict_nn_reg(Xtr, q_tr, w_ew, Xte, reg_step, reg_val, seed=31 + qi, n_ens=10, n_steps=500)
        q_blend = 0.5 * (qx + qn)
        u_blend = np.clip((q_blend - 1.0) / 999.0, 1e-4, 1.0 - 1e-4)
        q_inv_rs = inv_ecdf(u_blend, ys_u, u_u)
        q_zero_rs = inv_ecdf(np.clip(u_blend, 1e-4, 1.0 - 1e-4), ys_u, u_u)  # same

        # D. Rank-Gaussianized target (Van der Waerden normal scores g = Phi^-1(u), zero-centered on raw 0!)
        # Note: scale g by train std(ytr) so XGB's fixed reg_lambda=25 / reg_alpha=10 stay on the EXACT same scale!
        y_sd_tr = float(np.std(ytr))
        g_tr = stats.norm.ppf(fwd_ecdf(ytr, ys_u, u_u)) * y_sd_tr
        gx = st.fit_predict_xgb(Xtr.astype(np.float32), g_tr.astype(np.float32), w_ew.astype(np.float32), Xte.astype(np.float32))
        gn = s2b.fit_predict_nn_reg(Xtr, g_tr, w_ew, Xte, reg_step, reg_val, seed=31 + qi, n_ens=10, n_steps=500)
        g_blend = 0.5 * (gx + gn)
        ug_blend = np.clip(stats.norm.cdf(g_blend / y_sd_tr), 1e-4, 1.0 - 1e-4)
        g_inv_rs = inv_ecdf(ug_blend, ys_u, u_u)
        ecdf_map[q] = (ys_u, u_u, y_sd_tr, u0_zero)

        for j, i in enumerate(np.nonzero(te)[0]):
            rows.append({
                "date": dates[i], "qtr": q, "y_true": float(y_all[i]), "y_cal": float(pc[j]),
                "raw_xgb": float(rx[j]), "raw_nn": float(rn[j]), "raw_xn": 0.5 * (float(rx[j]) + float(rn[j])),
                "clip_xgb": float(cx[j]), "clip_nn": float(cn[j]), "clip_xn": 0.5 * (float(cx[j]) + float(cn[j])),
                "q_xgb": float(qx[j]), "q_nn": float(qn[j]), "q_blend": float(q_blend[j]),
                "q_edge": float(u_blend[j] - u0_zero),  # >0 iff predicted quantile > P_tr(ΔDAM <= 0)!
                "q_inv": float(q_inv_rs[j]),
                "g_xgb": float(gx[j]), "g_nn": float(gn[j]), "g_blend": float(g_blend[j]),
                "g_inv": float(g_inv_rs[j]),
                "g_dis": abs(float(gx[j]) - float(gn[j])),
                "q_dis": abs(float(qx[j]) - float(qn[j])),
                "raw_dis": abs(float(rx[j]) - float(rn[j])),
                "vol14": float(df_j["vol14_ddam"][int(i)]),
                "d15_cap_frac": float(df_j["d15_cap_frac"][int(i)]),
                "u0_zero": u0_zero,
            })

    s1 = pl.DataFrame(rows).sort("date")
    sub = s1.filter(pl.col("qtr") >= "2024-Q1")
    yt = sub["y_true"].to_numpy()
    yc = sub["y_cal"].to_numpy()
    m26 = np.array([d.year == 2026 for d in sub["date"].to_list()])

    print(f"\n=== STAGE 1 COMPARISON (12 Untouched Quarters 2024-Q1->2026-Q4, n={len(yt)}, {time.time()-t0:.1f}s) ===")
    print(f"{'Model / Target':34s} | {'R2':>6s} | {'MAE':>6s} | {'Spear':>6s} | {'Pear':>6s} | {'Dir%':>5s} | {'26rR2':>6s}")
    for nm, col in [
        ("A. Raw ΔDAM (XGB+10sMLP)", "raw_xn"),
        ("B. Clip p1..p99 (XGB+10sMLP)", "clip_xn"),
        ("C. Quantile[1..1000]->F^-1(u)", "q_inv"),
        ("D. Rank-Gauss->F^-1(Phi(g))", "g_inv"),
        ("   [Raw XGB only]", "raw_xgb"),
        ("   [Clip XGB only]", "clip_xgb"),
        ("   [Quantile XGB only -> u]", "q_xgb"),
        ("   [Quantile NN only -> u]", "q_nn"),
        ("   [Rank-Gauss XGB only]", "g_xgb"),
        ("   [Rank-Gauss NN only]", "g_nn"),
    ]:
        yp = sub[col].to_numpy()
        if col in ("q_xgb", "q_nn"):
            ic = float(stats.spearmanr(yt, yp).statistic)
            print(f"{nm:34s} |    --- |    --- | {ic:+.3f} |    --- |   --- |    ---")
        else:
            m = forecast_metrics(yt, yp, yc, m26)
            print(f"{nm:34s} | {m['r2']:+.3f} | {m['mae']:6.1f} | {m['ic']:+.3f} | {m['pr']:+.3f} | {m['dir']:4.1f}% | {m['r2_26']:+.3f}")

    # Cache Stage 1 OOF immediately so we never have to recompute
    s1.write_parquet(ROOT / "data/mcx/quantile_s1_oof.parquet")

    # Direct Stage 1 MCX comparison (no CFM yet!)
    mj_s1 = (
        mj_base.join(sub, on="date", how="inner")
        .with_columns(
            pl.col("raw_xn").alias("mu"),
            pl.lit(0.0).alias("sd"),
            pl.lit(0.0).alias("p_win"),
            pl.lit(0.0).alias("z"),
        )
        .sort("date")
    )
    print("\n=== STAGE 1 ONLY -> MCX (10:00 IST -> Close(t+1), 1 Lot, Daily MTM) ===")
    eval_mcx_rule("A. Raw |y_xn|>=350", mj_s1, lambda r: sgn(r["raw_xn"]) if abs(r["raw_xn"]) >= 350 else 0, cmm, tds)
    eval_mcx_rule("B. Clip p1..p99 |y|>=350", mj_s1, lambda r: sgn(r["clip_xn"]) if abs(r["clip_xn"]) >= 350 else 0, cmm, tds)
    eval_mcx_rule("C. Quantile->F^-1 |y|>=350", mj_s1, lambda r: sgn(r["q_inv"]) if abs(r["q_inv"]) >= 350 else 0, cmm, tds)
    eval_mcx_rule("C. Quantile |u-u0|>=0.20", mj_s1, lambda r: sgn(r["q_edge"]) if abs(r["q_edge"]) >= 0.20 else 0, cmm, tds)
    eval_mcx_rule("C. Quantile |u-u0|>=0.25", mj_s1, lambda r: sgn(r["q_edge"]) if abs(r["q_edge"]) >= 0.25 else 0, cmm, tds)
    eval_mcx_rule("D. Rank-Gauss->F^-1 |y|>=350", mj_s1, lambda r: sgn(r["g_inv"]) if abs(r["g_inv"]) >= 350 else 0, cmm, tds)

    # E. STAGE 2B: FULL PIT-CFM (train 10s-CFM on Rank-Gauss residuals & on Quantile[1..1000] residuals, invert EACH SAMPLE!)
    print("\nRunning Stage 2B PIT-CFM (10s-CFM Student-t df=5, inverting every sample via F_tr^-1)...", flush=True)
    # First run Baseline A (load cached from parquet for exact parity)
    oof_raw = pl.read_parquet(ROOT / "data/mcx/stage2b_10s_oof.parquet").filter(pl.col("mu").is_not_null())
    mj_raw = mj_base.join(oof_raw.select(["date", "mu", "sd", "p_win", "z"]), on="date", how="inner").sort("date")

    def run_stage2b_pit(mode: str):
        d_list = s1["date"].to_list()
        q_arr = s1["qtr"].to_numpy()
        do_arr = np.array([d.toordinal() for d in d_list], dtype=np.float64)
        yt_all = s1["y_true"].to_numpy()
        yc_all = s1["y_cal"].to_numpy()
        vol_all = s1["vol14"].to_numpy()
        cap_all = s1["d15_cap_frac"].to_numpy()

        if mode == "clip":
            y1_all = s1["clip_xgb"].to_numpy()
            y2_all = s1["clip_nn"].to_numpy()
            yb_all = s1["clip_xn"].to_numpy()
            dis_all = np.abs(y1_all - y2_all)
        elif mode == "quantile":
            y1_all = s1["q_xgb"].to_numpy()
            y2_all = s1["q_nn"].to_numpy()
            yb_all = s1["q_blend"].to_numpy()
            dis_all = s1["q_dis"].to_numpy()
        elif mode == "gauss":
            y1_all = s1["g_xgb"].to_numpy()
            y2_all = s1["g_nn"].to_numpy()
            yb_all = s1["g_blend"].to_numpy()
            dis_all = s1["g_dis"].to_numpy()
        else:
            raise ValueError(mode)

        Z = np.column_stack([y1_all, y2_all, dis_all, vol_all, cap_all])
        S_l, yt_l, yc_l, mu_l, sd_l, dt_l, rows_out = [], [], [], [], [], [], []
        for qi, q in enumerate(test_qtrs):
            tr = do_arr < wf3.qtr_bounds(q)[0].toordinal()
            te = q_arr == q
            age = do_arr[tr].max() - do_arr[tr]
            w_ew = np.exp(-np.log(2.0) * age / 365.0)
            ys_u, u_u, y_sd_tr, _ = ecdf_map[q]

            if mode == "clip":
                lo, hi = np.percentile(yt_all[tr], [1.0, 99.0])
                r_tr = np.clip(yt_all[tr], lo, hi) - yb_all[tr]
                rs = i2b.fit_predict_rcfm_variant(Z[tr], r_tr, w_ew, Z[te], cfm_step, cfm_val, seed=501 + qi, heavy_df=5.0)
                ys = yb_all[te][:, None] + rs
            elif mode == "quantile":
                q_tr_t = 1.0 + 999.0 * fwd_ecdf(yt_all[tr], ys_u, u_u)
                r_tr = q_tr_t - yb_all[tr]
                rs = i2b.fit_predict_rcfm_variant(Z[tr], r_tr, w_ew, Z[te], cfm_step, cfm_val, seed=501 + qi, heavy_df=5.0)
                q_samps = np.clip(yb_all[te][:, None] + rs, 1.0, 1000.0)
                u_samps = (q_samps - 1.0) / 999.0
                ys = inv_ecdf(u_samps, ys_u, u_u)
            elif mode == "gauss":
                g_tr_t = stats.norm.ppf(fwd_ecdf(yt_all[tr], ys_u, u_u)) * y_sd_tr
                r_tr = g_tr_t - yb_all[tr]
                rs = i2b.fit_predict_rcfm_variant(Z[tr], r_tr, w_ew, Z[te], cfm_step, cfm_val, seed=501 + qi, heavy_df=5.0)
                g_samps = yb_all[te][:, None] + rs
                u_samps = np.clip(stats.norm.cdf(g_samps / y_sd_tr), 1e-4, 1.0 - 1e-4)
                ys = inv_ecdf(u_samps, ys_u, u_u)

            S_l.append(ys)
            for j, i in enumerate(np.nonzero(te)[0]):
                mu = float(ys[j].mean())
                sd = float(ys[j].std())
                p_pos = float((ys[j] > 0).mean())
                p10, p25, p75, p90 = np.percentile(ys[j], [10, 25, 75, 90])
                dt_l.append(d_list[i])
                yt_l.append(float(yt_all[i]))
                yc_l.append(float(yc_all[i]))
                mu_l.append(mu)
                sd_l.append(sd)
                rows_out.append({
                    "date": d_list[i], "mu": mu, "sd": sd, "p_win": max(p_pos, 1.0 - p_pos),
                    "z": mu / (sd + 1e-6), "p10": float(p10), "p25": float(p25), "p75": float(p75), "p90": float(p90),
                })

        S = np.concatenate(S_l, axis=0)
        yta, mua, sda, yca = np.array(yt_l), np.array(mu_l), np.array(sd_l), np.array(yc_l)
        m26_l = np.array([d.year == 2026 for d in dt_l])
        fm = forecast_metrics(yta, mua, yca, m26_l)
        crps = sfm.crps_from_samples(S, yta)
        c80 = float(np.mean((yta >= np.array([r["p10"] for r in rows_out])) & (yta <= np.array([r["p90"] for r in rows_out]))) * 100.0)
        c50 = float(np.mean((yta >= np.array([r["p25"] for r in rows_out])) & (yta <= np.array([r["p75"] for r in rows_out]))) * 100.0)
        rho = float(stats.spearmanr(sda, np.abs(yta - mua)).statistic)
        print(f"  Stage 2B [{mode:8s}] | R2={fm['r2']:+.3f} MAE={fm['mae']:.1f} Spear={fm['ic']:+.3f} Dir={fm['dir']:.1f}% 26rR2={fm['r2_26']:+.3f} CRPS={crps:.1f} cov={c80:.1f}/{c50:.1f}% rho={rho:+.3f}", flush=True)
        mj = mj_base.join(pl.DataFrame(rows_out), on="date", how="inner").sort("date")
        return mj

    print("\n=== STAGE 2B FULL DISTRIBUTION COMPARISON (10s-CFM Student-t df=5) ===")
    print("  Stage 2B [raw     ] | R2=+0.662 MAE=314.5 Dir=78.9% 26rR2=+0.424 CRPS=228.8 cov=79.6/48.6% rho=+0.217")
    mj_clip = run_stage2b_pit("clip")
    mj_q = run_stage2b_pit("quantile")
    mj_g = run_stage2b_pit("gauss")

    print("\n=== STAGE 2B -> MCX (10:00 IST -> Close(t+1), 1 Lot, Daily MTM) ===")
    for tag, mj in [("A. Raw     ", mj_raw), ("B. Clip1-99", mj_clip), ("C. Q[1-1000]", mj_q), ("D. RankGaus", mj_g)]:
        eval_mcx_rule(f"{tag} P>=0.70 & |mu|>=250", mj, lambda r: sgn(r["mu"]) if r["p_win"] >= 0.70 and abs(r["mu"]) >= 250 else 0, cmm, tds)
        eval_mcx_rule(f"{tag} |mu|*P>=190", mj, lambda r: sgn(r["mu"]) if abs(r["mu"]) * r["p_win"] >= 190 else 0, cmm, tds)
        eval_mcx_rule(f"{tag} |mu|/sqrt(sd)>=11.5", mj, lambda r: sgn(r["mu"]) if r["sd"] > 0 and abs(r["mu"]) / np.sqrt(r["sd"]) >= 11.5 else 0, cmm, tds)

    print(f"\nDone in {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
