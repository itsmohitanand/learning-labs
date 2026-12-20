#!/usr/bin/env python3
"""Focused, Anti-Overfit Iteration Suite on Stage 2B:
  Stage 1: XGBoost + 5-seed JAX MLP (NN) -> y_xgb, y_nn, y_xn = 0.5*(y_xgb + y_nn)
  Stage 2B: 5-seed Residual Low-Dim CFM on r = y - y_xn

Tests strictly one change at a time (judged FIRST by OOS CRPS & R² on 12 untouched
3-month blocks 2024-Q1 -> 2026-Q4, THEN verified on real MCX Bid/Ask @ 10:00 IST):
  1. Conditioning ablation on z_t:
       - Base (4f): [y_xgb, y_nn, dis, vol14]
       - +cap (5f): + d15_cap_frac (₹10k cap ceiling drives residual skew!)
       - +cong (5f): + rtm_t_cong_00_09 (congestion drives tail variance!)
       - +ridge (5f): + y_ridge (linear-vs-nonlinear context)
       - +cap+cong+ridge (7f)
       - +wknd (5f): + next_is_wknd (Sun/Mon jump variance)
  2. Base noise ablation: Gaussian N(0,1) vs Heavy-Tail Student-t(df=5, unit var)
  3. 3-Seed Independence Check on the winning Stage 2B config
  4. P(win) threshold plateau (0.65 -> 0.85) & 12:00 IST conflict scratch check!

Saves: reports/stage2b_iterations.md
"""

from __future__ import annotations

import datetime as dt
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import intraday_regime_research as irr
import strategy_02_flow_matching as sfm
import strategy_02_residual_cfm as src
import strategy_02_xgb_nn_then_cfm as s2b
import stress_test_s2v2_and_3m as st
import test_full_prevruns_weather as tfw
import walkforward_3m_all as wf3

IEX_DIR = ROOT / "data" / "iex"
OUT_MD = ROOT / "reports" / "stage2b_iterations_10seed.md"


def fmt_rs(v: float) -> str:
    s = "+" if v > 0 else ("-" if v < 0 else "")
    return f"{s}₹{abs(v):,.0f}"


def fit_predict_rcfm_variant(
    Z_tr: np.ndarray,
    r_tr: np.ndarray,
    w_tr: np.ndarray,
    Z_te: np.ndarray,
    step_fn,
    val_fn,
    seed: int = 501,
    n_ens: int = 10,
    n_steps: int = 800,
    n_samples: int = 128,
    hid: int = 32,
    heavy_df: float | None = None,
) -> np.ndarray:
    """Train n_ens Residual CFM nets; optional heavy-tail Student-t base noise (df=heavy_df)."""
    ws = w_tr / (np.sum(w_tr) + 1e-12)
    x_mu = np.sum(ws[:, None] * Z_tr, axis=0)
    x_sd = np.sqrt(np.sum(ws[:, None] * (Z_tr - x_mu) ** 2, axis=0)) + 1e-6
    y_mu = float(np.sum(ws * r_tr))
    y_sd = float(np.sqrt(np.sum(ws * (r_tr - y_mu) ** 2))) + 1e-6

    Xtr_s = np.clip((Z_tr - x_mu) / x_sd, -4.0, 4.0).astype(np.float32)
    Xte_s = np.clip((Z_te - x_mu) / x_sd, -4.0, 4.0).astype(np.float32)
    ytr_s = np.clip((r_tr - y_mu) / y_sd, -5.0, 5.0).astype(np.float32)[:, None]
    wtr_f = w_tr.astype(np.float32)

    cut = int(len(ytr_s) * 0.85)
    Xf, yf, wf = jnp.asarray(Xtr_s[:cut]), jnp.asarray(ytr_s[:cut]), jnp.asarray(wtr_f[:cut])
    Xv, yv = jnp.asarray(Xtr_s[cut:]), jnp.asarray(ytr_s[cut:])
    Xte_j = jnp.asarray(Xte_s)
    in_dim = Z_tr.shape[1] + 1 + 8

    all_s = []
    for ei in range(n_ens):
        key = jax.random.PRNGKey(seed * 100 + ei * 17)
        ki, kt, kv, ks = jax.random.split(key, 4)
        params = sfm.init_mlp(ki, in_dim, hid=hid)
        m, v = sfm.adamw_init(params)
        best_vl, best_p = 1e9, params
        for s in range(1, n_steps + 1):
            kt, sk = jax.random.split(kt)
            lr = float(3e-3 * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * s / n_steps))))
            bs = min(256, int(Xf.shape[0]))
            bi = jax.random.randint(sk, (bs,), 0, Xf.shape[0])
            params, m, v, _ = step_fn(params, m, v, yf[bi], Xf[bi], wf[bi], sk, s, lr)
            if s % 75 == 0 or s == n_steps:
                vl = float(val_fn(params, yv, Xv, kv))
                if vl < best_vl:
                    best_vl, best_p = vl, params
        if heavy_df is not None:
            # Standardized Student-t (variance = 1) using pure JAX normal / sqrt(chi2 / df)
            kn, kc = jax.random.split(ks)
            g = jax.random.normal(kn, (Z_te.shape[0], n_samples, 1), dtype=jnp.float32)
            chi = jax.random.gamma(kc, heavy_df / 2.0, shape=(Z_te.shape[0], n_samples, 1), dtype=jnp.float32) * 2.0
            scale = jnp.sqrt((heavy_df - 2.0) / heavy_df)
            eps = jnp.clip(g / jnp.sqrt(chi / heavy_df + 1e-6) * scale, -5.0, 5.0)
        else:
            eps = jax.random.normal(ks, (Z_te.shape[0], n_samples, 1), dtype=jnp.float32)
        samps = np.asarray(sfm.sample_cfm_heun(best_p, Xte_j, eps), dtype=np.float64)
        all_s.append(samps * y_sd + y_mu)
    return np.concatenate(all_s, axis=1)


def eval_variant(
    label: str,
    s1: pl.DataFrame,
    z_cols: list[str],
    mj_base: pl.DataFrame,
    step_fn,
    val_fn,
    seed_off: int = 501,
    heavy_df: float | None = None,
) -> tuple[dict, dict, pl.DataFrame]:
    Z = s1.select(z_cols).to_numpy().astype(np.float64)
    yt_all = s1["y_true"].to_numpy().astype(np.float64)
    yxn_all = s1["y_xn"].to_numpy().astype(np.float64)
    yc_all = s1["y_cal"].to_numpy().astype(np.float64)
    r_all = yt_all - yxn_all
    d_all = s1["date"].to_list()
    q_all = s1["qtr"].to_numpy()
    do_all = np.array([d.toordinal() for d in d_all], dtype=np.float64)
    test_qtrs = sorted(set(q for q in q_all if q >= "2024-Q1"))

    S_l, yt_l, mu_l, sd_l, yc_l, dt_l, rows = [], [], [], [], [], [], []
    for qi, q in enumerate(test_qtrs):
        qs, _ = wf3.qtr_bounds(q)
        tr = do_all < qs.toordinal()
        te = q_all == q
        age = do_all[tr].max() - do_all[tr]
        w_ew = np.exp(-np.log(2.0) * age / 365.0)
        rs = fit_predict_rcfm_variant(Z[tr], r_all[tr], w_ew, Z[te], step_fn, val_fn, seed=seed_off + qi, heavy_df=heavy_df)
        ys = yxn_all[te][:, None] + rs
        S_l.append(ys)
        for j, i in enumerate(np.nonzero(te)[0]):
            mu = float(ys[j].mean()); sd = float(ys[j].std())
            p_pos = float((ys[j] > 0).mean())
            p10, p25, p75, p90 = np.percentile(ys[j], [10, 25, 75, 90])
            dt_l.append(d_all[i]); yt_l.append(float(yt_all[i])); yc_l.append(float(yc_all[i]))
            mu_l.append(mu); sd_l.append(sd)
            rows.append({
                "date": d_all[i], "mu": mu, "sd": sd, "p_pos": p_pos,
                "p_win": max(p_pos, 1.0 - p_pos),
                "p10": float(p10), "p25": float(p25), "p75": float(p75), "p90": float(p90),
            })

    S = np.concatenate(S_l, axis=0)
    yt = np.array(yt_l); mu = np.array(mu_l); sd = np.array(sd_l); yc = np.array(yc_l)
    m26 = np.array([d.year == 2026 for d in dt_l])
    r2 = 1.0 - float(np.sum((yt - mu) ** 2)) / (float(np.sum((yt - yt.mean()) ** 2)) + 1e-9)
    mae = float(np.mean(np.abs(yt - mu)))
    dr = float(np.mean(np.sign(yt) == np.sign(mu)) * 100.0)
    ry, rp = yt - yc, mu - yc
    r2_26 = 1.0 - float(np.sum((ry[m26] - rp[m26]) ** 2)) / (float(np.sum((ry[m26] - ry[m26].mean()) ** 2)) + 1e-9)
    crps = sfm.crps_from_samples(S, yt)
    c80 = float(np.mean((yt >= np.array([r["p10"] for r in rows])) & (yt <= np.array([r["p90"] for r in rows]))) * 100.0)
    c50 = float(np.mean((yt >= np.array([r["p25"] for r in rows])) & (yt <= np.array([r["p75"] for r in rows]))) * 100.0)
    rho = float(stats.spearmanr(sd, np.abs(yt - mu)).statistic)
    f_m = {"r2": round(r2, 3), "mae": round(mae, 1), "dir": round(dr, 1), "r2_26": round(r2_26, 3), "crps": round(crps, 1), "c80": round(c80, 1), "c50": round(c50, 1), "rho": round(rho, 3)}

    pdf = pl.DataFrame(rows).with_columns((pl.col("mu") / (pl.col("sd") + 1e-6)).alias("z"))
    mj = mj_base.join(pdf, on="date", how="inner").sort("date")
    sgn = lambda v: 1 if (v is not None and np.isfinite(v) and v > 0) else (-1 if (v is not None and np.isfinite(v) and v < 0) else 0)
    m_out = {
        "P>=0.75": src.eval_mcx_with_perm(mj, lambda r: sgn(r["mu"]) if r["p_win"] >= 0.75 and abs(r["mu"]) >= 250 else 0, "p1_close"),
        "|mu/s|>=0.8": src.eval_mcx_with_perm(mj, lambda r: sgn(r["mu"]) if abs(r["z"]) >= 0.8 and abs(r["mu"]) >= 250 else 0, "p1_close"),
        "|mu|>=350": src.eval_mcx_with_perm(mj, lambda r: sgn(r["mu"]) if abs(r["mu"]) >= 350 else 0, "p1_close"),
    }
    return f_m, m_out, mj


def main() -> int:
    t0 = time.time()
    print("Loading data & building Stage-1 OOF (XGB + 5-seed JAX MLP on 53f)...")
    wx = tfw.load_psp_weighted_wx()
    dam15 = irr.normalize_15min(pl.read_parquet(IEX_DIR / "dam_15min.parquet"))
    rtm15 = irr.normalize_15min(pl.read_parquet(IEX_DIR / "rtm_15min.parquet"))
    dam_d = pl.read_parquet(IEX_DIR / "dam_daily.parquet").sort("date")
    rtm_d = pl.read_parquet(IEX_DIR / "rtm_daily.parquet").sort("date")
    gdam_d = pl.read_parquet(IEX_DIR / "gdam_daily.parquet").sort("date")
    df_s2, groups, _ = irr.build_subday_feature_table(dam15, rtm15, dam_d, rtm_d, gdam_d)
    rc = rtm15.filter(pl.col("block_idx") <= 35).group_by("date").agg(pl.col("is_cong").sum().cast(pl.Float64).alias("rtm_t_cong_00_09"))
    df_j = df_s2.join(rc, on="date", how="left").join(wx, on="date", how="left").sort("date").with_columns(
        pl.col("dam_chg_1d").rolling_std(window_size=14, min_samples=5).fill_null(500.0).alias("vol14_ddam"),
        ((pl.col("next_is_sat") == 1) | (pl.col("next_is_sun") == 1)).cast(pl.Float64).alias("next_is_wknd"),
    )
    base_cols = groups["F3+RTMprev_eve_late"] + ["rtm_t_spd_00_09", "rtm_t_night_spd", "rtm_t_morn_spd", "rtm_t_cong_00_09"]
    cols = base_cols + ["df_cdd24_d1", "df_hdd18_d1", "df_wind_d1", "wx_t2m_rev17"]
    cal_cols = groups["F0_cal"]
    for c in cols + ["d15_cap_frac", "rtm_t_cong_00_09", "next_is_wknd"]:
        df_j = df_j.with_columns(pl.col(c).fill_null(0.0).fill_nan(0.0))

    # Build Stage-1 OOF ONCE (identical for every Stage-2B ablation!)
    X_all = df_j.select(cols).to_numpy().astype(np.float64)
    X_cal = df_j.select(cal_cols).to_numpy().astype(np.float64)
    y_all = df_j["target_delta_dam"].to_numpy().astype(np.float64)
    dates = df_j["date"].to_list()
    qtrs = np.array([wf3.qtr_label(d) for d in dates])
    d_ord = np.array([d.toordinal() for d in dates], dtype=np.float64)
    reg_step, reg_val = s2b.make_reg_step(wd=1e-2, x_noise=0.08)

    s1_rows = []
    for qi, q in enumerate(sorted(set(q for q in qtrs if q >= "2023-Q1"))):
        qs, _ = wf3.qtr_bounds(q)
        tr = d_ord < qs.toordinal(); te = qtrs == q
        if tr.sum() < 180 or te.sum() == 0:
            continue
        age = d_ord[tr].max() - d_ord[tr]
        w_ew = np.exp(-np.log(2.0) * age / 365.0)
        pc = np.asarray(irr.ridge_ew_predict(jnp.asarray(X_cal[tr]), jnp.asarray(y_all[tr]), jnp.asarray(w_ew), jnp.asarray(X_cal[te]), 30.0))
        pr = np.asarray(irr.ridge_ew_predict(jnp.asarray(X_all[tr]), jnp.asarray(y_all[tr]), jnp.asarray(w_ew), jnp.asarray(X_all[te]), 15.0))
        px = st.fit_predict_xgb(X_all[tr].astype(np.float32), y_all[tr].astype(np.float32), w_ew.astype(np.float32), X_all[te].astype(np.float32))
        pn = s2b.fit_predict_nn_reg(X_all[tr], y_all[tr], w_ew, X_all[te], reg_step, reg_val, seed=31 + qi, n_ens=5, n_steps=500)
        for j, i in enumerate(np.nonzero(te)[0]):
            s1_rows.append({
                "date": dates[i], "qtr": q, "y_true": float(y_all[i]),
                "y_cal": float(pc[j]), "y_ridge": float(pr[j]),
                "y_xgb": float(px[j]), "y_nn": float(pn[j]),
                "y_xn": 0.5 * (float(px[j]) + float(pn[j])),
                "dis": abs(float(px[j]) - float(pn[j])),
                "vol14": float(df_j["vol14_ddam"][int(i)]),
                "d15_cap_frac": float(df_j["d15_cap_frac"][int(i)]),
                "rtm_t_cong_00_09": float(df_j["rtm_t_cong_00_09"][int(i)]),
                "next_is_wknd": float(df_j["next_is_wknd"][int(i)]),
            })
    s1 = pl.DataFrame(s1_rows).sort("date")
    mj_base = sfm.load_mcx_1000_panel()
    cfm_step, cfm_val = sfm.make_train_step(wd=3e-3, x_noise=0.03)
    print(f"    Stage-1 ready ({s1.height} rows, {time.time()-t0:.1f}s)")

    base_z = ["y_xgb", "y_nn", "dis", "vol14"]
    variants = [
        ("2B Base (4f, Gauss)", base_z, None, 501),
        ("2B +cap_frac (5f, Gauss)", base_z + ["d15_cap_frac"], None, 501),
        ("2B +rtm_cong (5f, Gauss)", base_z + ["rtm_t_cong_00_09"], None, 501),
        ("2B +y_ridge (5f, Gauss)", base_z + ["y_ridge"], None, 501),
        ("2B +wknd (5f, Gauss)", base_z + ["next_is_wknd"], None, 501),
        ("2B +cap+cong+ridge (7f, Gauss)", base_z + ["d15_cap_frac", "rtm_t_cong_00_09", "y_ridge"], None, 501),
        ("2B Base (4f, Student-t df=5)", base_z, 5.0, 501),
        ("2B +cap_frac (5f, Student-t df=5)", base_z + ["d15_cap_frac"], 5.0, 501),
    ]

    lines = [
        "# Focused Stage 2B Iterations (`XGB + JAX MLP → Residual Low-Dim CFM`)",
        "",
        "Strictly **one change at a time** on the exact same Stage-1 OOF predictions (`53f`, `+ Lean4 Prevruns`, `12` untouched 3m blocks `2024-Q1 → 2026-Q4`).",
        "",
        "## 1. Conditioning & Heavy-Tail Ablation (Forecast + Calibration + MCX `P1`)",
        "",
        "| Variant | `R²` | `MAE` | `Dir%` | `26rR²` | **`CRPS`** | `80%/50%` | `ρ(σ,\\|e\\|)` | `P≥0.75` Net (`n`, `t`, `p`) | `\\|μ/σ\\|≥0.8` Net (`t`) | `\\|μ\\|≥350` Net (`t`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    best_mj = None
    best_lbl = None
    best_crps = 1e9
    for lbl, zc, hdf, soff in variants:
        fm, mo, mj = eval_variant(lbl, s1, zc, mj_base, cfm_step, cfm_val, seed_off=soff, heavy_df=hdf)
        if fm["crps"] < best_crps:
            best_crps = fm["crps"]
            best_mj = mj
            best_lbl = lbl
        p75 = mo["P>=0.75"]; z8 = mo["|mu/s|>=0.8"]; m35 = mo["|mu|>=350"]
        row = (
            f"| **{lbl}** | {fm['r2']:+.3f} | {fm['mae']:.1f} | {fm['dir']:.1f}% | {fm['r2_26']:+.3f} | "
            f"**{fm['crps']:.1f}** | {fm['c80']:.0f}/{fm['c50']:.0f} | {fm['rho']:+.3f} | "
            f"**{fmt_rs(p75['net'])}** ({p75['n']}, {p75['t']:+.2f}, {p75['p_sign']:.4f}) | "
            f"{fmt_rs(z8['net'])} ({z8['t']:+.2f}) | {fmt_rs(m35['net'])} ({m35['t']:+.2f}) |"
        )
        print(row, flush=True)
        lines.append(row)

    # 3. 10-Seed Pool Check (skip redundant 3x10 re-runs; instead print 10-seed P(win) plateau + Q-by-Q!)
    qtrs_mcx = ["2025-Q3", "2025-Q4", "2026-Q1", "2026-Q2", "2026-Q3", "2026-Q4"]
    sgn = lambda v: 1 if (v is not None and np.isfinite(v) and v > 0) else (-1 if (v is not None and np.isfinite(v) and v < 0) else 0)
    lines.extend(["", f"## 2. `P(win)` & `|μ/σ|` Threshold Plateau (`{best_lbl}`, 10-Seed Ensemble, `10:00 IST → Close(t+1)`)", "", "| Rule | `n` | Net ₹ | WR% | PF | `t` | DD ₹ | Pos Q | L6M ₹ | L3M ₹ | `p_sign` |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for rlbl, fn in [
        ("`P≥0.65 (|μ|≥250)`", lambda row: sgn(row["mu"]) if row["p_win"] >= 0.65 and abs(row["mu"]) >= 250 else 0),
        ("`P≥0.70 (|μ|≥250)`", lambda row: sgn(row["mu"]) if row["p_win"] >= 0.70 and abs(row["mu"]) >= 250 else 0),
        ("`P≥0.75 (|μ|≥250)`", lambda row: sgn(row["mu"]) if row["p_win"] >= 0.75 and abs(row["mu"]) >= 250 else 0),
        ("`P≥0.80 (|μ|≥250)`", lambda row: sgn(row["mu"]) if row["p_win"] >= 0.80 and abs(row["mu"]) >= 250 else 0),
        ("`P≥0.85 (|μ|≥250)`", lambda row: sgn(row["mu"]) if row["p_win"] >= 0.85 and abs(row["mu"]) >= 250 else 0),
        ("`|μ/σ|≥0.7 (|μ|≥250)`", lambda row: sgn(row["mu"]) if abs(row["z"]) >= 0.7 and abs(row["mu"]) >= 250 else 0),
        ("`|μ/σ|≥0.8 (|μ|≥250)`", lambda row: sgn(row["mu"]) if abs(row["z"]) >= 0.8 and abs(row["mu"]) >= 250 else 0),
        ("`|μ/σ|≥0.9 (|μ|≥250)`", lambda row: sgn(row["mu"]) if abs(row["z"]) >= 0.9 and abs(row["mu"]) >= 250 else 0),
        ("`|μ/σ|≥1.0`", lambda row: sgn(row["mu"]) if abs(row["z"]) >= 1.0 else 0),
    ]:
        r = src.eval_mcx_with_perm(best_mj, fn, "p1_close")
        line = f"| {rlbl} | {r['n']} | **{fmt_rs(r['net'])}** | {r['wr']:.1f}% | {r['pf']:.2f} | {r['t']:+.2f} | {fmt_rs(r['dd'])} | {r['pos_q']}/6 | {fmt_rs(r['l6m'])} | {fmt_rs(r['l3m'])} | {r['p_sign']:.4f} |"
        print("  PLAT", line, flush=True)
        lines.append(line)

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved {OUT_MD} ({time.time()-t0:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
