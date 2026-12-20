#!/usr/bin/env python3
"""Pure Statistical Proper-Scoring-Rule Evaluation (NO PnL chasing!):
   Compares across ALL 12 untouched 3-month blocks (2024-Q1 -> 2026-Q4, n=1,084):
     1. Raw Stage 2B (XGB+10sMLP -> 10s-CFM Student-t df=5)
     2. Rank-Gauss PIT-CFM (Phi^-1(F_tr(y)) -> 10s-CFM -> sample-wise F_tr^-1)
     3. 50/50 Predictive Mixture (pool 1,280 Raw + 1,280 Rank-Gauss samples = 2,560/day)

   Also tests whether Rank-Gauss's mean/variance pairs better with:
     - Stage 1 50/50 blend (Raw_XN + RankGauss_XN)
     - Pairwise Diebold-Mariano (Newey-West HAC, lag=5) on daily CRPS, SE, AE
     - PIT uniformity (KS test vs Uniform(0,1) + bin counts)
     - Coverage (50/80/90/95%) & Sharpness (mean width)
     - Calibration reliability of P(ΔDAM > 0) (Brier score, Log-Loss, ECE)
     - Secondary sanity check: MCX daily-MTM (NOT used to pick the winner!)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import iterate_stage2b as i2b
import plot_stage2b_10seed_pnl as p2b
import strategy_02_flow_matching as sfm
import test_quantile_target as tqt
import walkforward_3m_all as wf3


def per_day_crps(S: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact empirical CRPS per observation via sorted-sample identity (O(M log M))."""
    n, m = S.shape
    out = np.empty(n, dtype=np.float64)
    idx = np.arange(m, dtype=np.float64)
    wt = (2.0 * idx - m + 1.0) / (m * m)
    for i in range(n):
        xs = np.sort(S[i])
        term1 = np.mean(np.abs(xs - y[i]))
        term2 = float(np.dot(wt, xs))
        out[i] = term1 - term2
    return out


def newey_west_dm(d: np.ndarray, lag: int = 5) -> tuple[float, float, float]:
    """Paired Diebold-Mariano test on loss differential d = L_B - L_A (<0 means B better)."""
    n = len(d)
    mu = float(np.mean(d))
    dc = d - mu
    var = float(np.dot(dc, dc)) / n
    for k in range(1, lag + 1):
        w = 1.0 - k / (lag + 1.0)
        cov = float(np.dot(dc[k:], dc[:-k])) / n
        var += 2.0 * w * cov
    se = np.sqrt(max(var, 1e-12) / n)
    t = mu / se
    p = float(2.0 * (1.0 - stats.norm.cdf(abs(t))))
    return mu, t, p


def eval_distribution(name: str, S: np.ndarray, yt: np.ndarray, yc: np.ndarray, m26: np.ndarray) -> dict:
    mu = S.mean(axis=1)
    sd = S.std(axis=1)
    crps_vec = per_day_crps(S, yt)
    se_vec = (yt - mu) ** 2
    ae_vec = np.abs(yt - mu)
    r2 = 1.0 - float(se_vec.sum()) / (float(np.sum((yt - yt.mean()) ** 2)) + 1e-9)
    ry, rp = yt - yc, mu - yc
    r2_res = 1.0 - float(np.sum((ry - rp) ** 2)) / (float(np.sum((ry - ry.mean()) ** 2)) + 1e-9)
    r2_26 = 1.0 - float(np.sum((ry[m26] - rp[m26]) ** 2)) / (float(np.sum((ry[m26] - ry[m26].mean()) ** 2)) + 1e-9)
    mae = float(ae_vec.mean())
    rmse = float(np.sqrt(se_vec.mean()))
    ic = float(stats.spearmanr(yt, mu).statistic)
    dr = float(np.mean(np.sign(yt) == np.sign(mu)) * 100.0)

    # Proper scoring of sign probability P(ΔDAM > 0)
    p_pos = np.clip((S > 0.0).mean(axis=1), 1e-4, 1.0 - 1e-4)
    y_bin = (yt > 0.0).astype(np.float64)
    brier = float(np.mean((p_pos - y_bin) ** 2))
    logloss = float(-np.mean(y_bin * np.log(p_pos) + (1.0 - y_bin) * np.log(1.0 - p_pos)))
    # ECE (10 equal-width bins)
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (p_pos >= b0) & (p_pos < b1 if b1 < 1.0 else p_pos <= b1)
        if m.sum() > 0:
            ece += (m.sum() / len(p_pos)) * abs(float(p_pos[m].mean()) - float(y_bin[m].mean()))

    # Coverage & Sharpness
    q025, q05, q10, q25, q75, q90, q95, q975 = np.percentile(S, [2.5, 5, 10, 25, 75, 90, 95, 97.5], axis=1)
    c50 = float(np.mean((yt >= q25) & (yt <= q75)) * 100.0)
    c80 = float(np.mean((yt >= q10) & (yt <= q90)) * 100.0)
    c90 = float(np.mean((yt >= q05) & (yt <= q95)) * 100.0)
    c95 = float(np.mean((yt >= q025) & (yt <= q975)) * 100.0)
    w80 = float(np.mean(q90 - q10))
    w50 = float(np.mean(q75 - q25))

    # PIT uniformity (KS test vs Uniform(0,1))
    pit = (S <= yt[:, None]).mean(axis=1)
    ks_stat, ks_p = stats.kstest(pit, "uniform")
    rho_err = float(stats.spearmanr(sd, ae_vec).statistic)

    # Approximate Gaussian-kernel density log-score (bandwidth = Silverman per row)
    h = np.maximum(1.06 * sd * (S.shape[1] ** -0.2), 15.0)
    log_dens = np.empty(len(yt), dtype=np.float64)
    for i in range(len(yt)):
        z = (yt[i] - S[i]) / h[i]
        m_val = float(np.max(-0.5 * z * z))
        log_dens[i] = m_val + np.log(np.mean(np.exp(-0.5 * z * z - m_val)) + 1e-300) - np.log(h[i] * np.sqrt(2.0 * np.pi))
    nll = float(-np.mean(log_dens))

    print(
        f"{name:18s} | R2={r2:+.3f} rR2={r2_res:+.3f} 26rR2={r2_26:+.3f} RMSE={rmse:5.1f} MAE={mae:5.1f} IC={ic:+.3f} Dir={dr:4.1f}% | "
        f"CRPS={crps_vec.mean():5.1f} NLL={nll:5.3f} Brier={brier:.4f} LL={logloss:.4f} ECE={ece:.3f}"
    )
    print(
        f"{'':18s} | cov 50/80/90/95={c50:4.1f}/{c80:4.1f}/{c90:4.1f}/{c95:4.1f}% | w50={w50:5.0f} w80={w80:5.0f} | "
        f"PIT KS={ks_stat:.3f} (p={ks_p:.3f}) | rho(sd,|e|)={rho_err:+.3f}"
    )
    return {
        "crps": crps_vec, "se": se_vec, "ae": ae_vec, "nll": -log_dens,
        "brier": (p_pos - y_bin) ** 2, "pit": pit, "mu": mu, "sd": sd,
        "p_win": np.maximum(p_pos, 1.0 - p_pos),
    }


def main() -> int:
    t0 = time.time()
    s1 = pl.read_parquet(ROOT / "data/mcx/quantile_s1_oof.parquet").sort("date")
    d_list = s1["date"].to_list()
    q_arr = s1["qtr"].to_numpy()
    do_arr = np.array([d.toordinal() for d in d_list], dtype=np.float64)
    yt_all = s1["y_true"].to_numpy()
    yc_all = s1["y_cal"].to_numpy()
    vol_all = s1["vol14"].to_numpy()
    cap_all = s1["d15_cap_frac"].to_numpy()
    test_qtrs = sorted(set(q for q in q_arr if q >= "2024-Q1"))

    cfm_step, cfm_val = sfm.make_train_step(wd=3e-3, x_noise=0.03)

    # 1. Raw Stage 2B
    Z_raw = np.column_stack([s1["raw_xgb"].to_numpy(), s1["raw_nn"].to_numpy(), s1["raw_dis"].to_numpy(), vol_all, cap_all])
    yb_raw = s1["raw_xn"].to_numpy()
    # 2. Rank-Gauss Stage 2B
    Z_g = np.column_stack([s1["g_xgb"].to_numpy(), s1["g_nn"].to_numpy(), s1["g_dis"].to_numpy(), vol_all, cap_all])
    yb_g = s1["g_blend"].to_numpy()

    S_raw_l, S_g_l, yt_l, yc_l, dt_l = [], [], [], [], []
    print("Training 10s-CFM (Student-t df=5) for Raw and Rank-Gauss on cached Stage-1 OOF...", flush=True)
    for qi, q in enumerate(test_qtrs):
        qs, _ = wf3.qtr_bounds(q)
        tr = do_arr < qs.toordinal()
        te = q_arr == q
        age = do_arr[tr].max() - do_arr[tr]
        w_ew = np.exp(-np.log(2.0) * age / 365.0)

        # Raw
        rs_r = i2b.fit_predict_rcfm_variant(Z_raw[tr], yt_all[tr] - yb_raw[tr], w_ew, Z_raw[te], cfm_step, cfm_val, seed=501 + qi, heavy_df=5.0)
        ys_r = yb_raw[te][:, None] + rs_r

        # Rank-Gauss PIT-CFM (ECDF fit strictly on train fold!)
        ys_u, u_u = tqt.fit_ecdf(yt_all[tr], w_tr=None)
        y_sd_tr = float(np.std(yt_all[tr]))
        g_tr_t = stats.norm.ppf(tqt.fwd_ecdf(yt_all[tr], ys_u, u_u)) * y_sd_tr
        rs_g = i2b.fit_predict_rcfm_variant(Z_g[tr], g_tr_t - yb_g[tr], w_ew, Z_g[te], cfm_step, cfm_val, seed=501 + qi, heavy_df=5.0)
        g_samps = yb_g[te][:, None] + rs_g
        u_samps = np.clip(stats.norm.cdf(g_samps / y_sd_tr), 1e-4, 1.0 - 1e-4)
        ys_g = tqt.inv_ecdf(u_samps, ys_u, u_u)

        S_raw_l.append(ys_r)
        S_g_l.append(ys_g)
        yt_l.extend(yt_all[te].tolist())
        yc_l.extend(yc_all[te].tolist())
        dt_l.extend([d_list[i] for i in np.nonzero(te)[0]])

    S_raw = np.concatenate(S_raw_l, axis=0)
    S_g = np.concatenate(S_g_l, axis=0)
    # Exact 50/50 predictive mixture (pool equal samples -> 2,560 samples/day)
    S_mix = np.concatenate([S_raw, S_g], axis=1)
    # Optimal post-hoc check: also evaluate Gaussian-variance-calibrated df=5 Student-t around S_mix mean? Keep strictly zero-tuning!
    yt = np.array(yt_l)
    yc = np.array(yc_l)
    m26 = np.array([d.year == 2026 for d in dt_l])

    print(f"\n=== PROPER SCORING & CALIBRATION (ALL 12 UNTOUCHED QUARTERS, n={len(yt)}, {time.time()-t0:.1f}s) ===")
    m_raw = eval_distribution("1. Raw 2B", S_raw, yt, yc, m26)
    m_g = eval_distribution("2. RankGauss PIT", S_g, yt, yc, m26)
    m_mix = eval_distribution("3. 50/50 Mixture", S_mix, yt, yc, m26)

    print("\n=== PAIRED DIEBOLD-MARIANO TESTS (Newey-West HAC, lag=5; negative = 2nd model BETTER) ===")
    for lbl, a, b in [
        ("RankGauss − Raw", m_raw, m_g),
        ("Mixture   − Raw", m_raw, m_mix),
        ("Mixture   − RankG", m_g, m_mix),
    ]:
        for metric in ("crps", "ae", "se", "nll", "brier"):
            d = b[metric] - a[metric]
            mu, t, p = newey_west_dm(d, lag=5)
            verdict = "BETTER" if (mu < 0 and p < 0.05) else ("WORSE " if (mu > 0 and p < 0.05) else "tie   ")
            print(f"  {lbl} | {metric:5s} | diff={mu:+9.4f} | DM t={t:+5.2f} | p={p:.4f} | {verdict}")

    print("\n=== 2026-ONLY PROPER SCORING (n=%d) ===" % int(m26.sum()))
    for nm, m in [("Raw", m_raw), ("RankGauss", m_g), ("50/50 Mix", m_mix)]:
        print(f"  {nm:10s} | CRPS={m['crps'][m26].mean():.2f} | MAE={m['ae'][m26].mean():.1f} | RMSE={np.sqrt(m['se'][m26].mean()):.1f} | NLL={m['nll'][m26].mean():.3f} | Brier={m['brier'][m26].mean():.4f}")

    # Secondary check: MCX daily-MTM (sanity only!)
    print("\n=== SECONDARY SANITY CHECK: MCX (10:00 -> Close(t+1), 1 Lot, Daily MTM) ===")
    mj_base = sfm.load_mcx_1000_panel()
    cmm = {(r["ticker"], r["date"]): float(r["close_mid"]) for r in mj_base.iter_rows(named=True) if r["close_mid"] is not None and np.isfinite(r["close_mid"])}
    tds = sorted(mj_base["date"].unique().to_list())
    sgn = lambda v: 1 if (v is not None and np.isfinite(v) and v > 0) else (-1 if (v is not None and np.isfinite(v) and v < 0) else 0)
    for tag, m in [("Raw", m_raw), ("RankGauss", m_g), ("50/50 Mix", m_mix)]:
        pdf = pl.DataFrame({
            "date": dt_l, "mu": m["mu"], "sd": m["sd"],
            "p_win": m["p_win"], "z": m["mu"] / (m["sd"] + 1e-6),
        })
        mj = mj_base.join(pdf, on="date", how="inner").sort("date")
        for rlbl, fn in [
            ("P>=0.70 & |mu|>=250", lambda r: sgn(r["mu"]) if r["p_win"] >= 0.70 and abs(r["mu"]) >= 250 else 0),
            ("|mu|*P>=190", lambda r: sgn(r["mu"]) if abs(r["mu"]) * r["p_win"] >= 190 else 0),
            ("|mu|/sqrt(sd)>=11.5", lambda r: sgn(r["mu"]) if r["sd"] > 0 and abs(r["mu"]) / np.sqrt(r["sd"]) >= 11.5 else 0),
        ]:
            tr = p2b.extract_trades(mj, fn)
            s = p2b.build_daily_series(tr, cmm, tds)["stats"]
            print(f"  {tag:10s} {rlbl:20s} | n={s['n_trades']:2d} Net={s['net_rs']:+9,.0f} DSh={s['daily_sharpe']:+.2f} DD={s['max_dd_mtm_rs']:+8,.0f} WR={s['wr_pct']:4.1f}% PF={s['pf']:.2f} t={s['t_stat']:+.2f} Q={s['pos_q']}/6 p={s['p_sign']:.4f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
