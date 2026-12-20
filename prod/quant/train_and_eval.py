"""Single CLI entry point: walk-forward train, validate, backtest & save DeltaDAMModel.

Usage:
  uv run python -m prod.quant.train_and_eval                 # full end-to-end (~6 min CPU)
  uv run python -m prod.quant.train_and_eval --use-cached-s1 # reuse Stage-1 OOF (~2 min CPU)
  uv run python -m prod.quant.train_and_eval --save-model    # fit & persist latest.pkl for prod/tech/runner
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import polars as pl

from prod.quant.backtest import run_backtest
from prod.quant.composite import DeltaDAMConfig, DeltaDAMModel, build_stage2_context, ew_weights
from prod.quant.features import build_feature_table
from prod.quant.models import IdentityTransform, JaxEWRidgeModel, JaxMLPRegressor, JaxResidualCFM, RankGaussTransform, RegularizedXGBModel
from prod.quant.strategy import MorningPulseConfig, MorningPulseStrategy
from prod.quant.validation import newey_west_dm, qtr_bounds, qtr_label, score_distribution
from prod.tech.config import IEX_DIR, MCX_CACHE_DIR, MODEL_ARTIFACT_DIR, PSP_DIR, TICK_DIR, WEATHER_DIR
from prod.tech.data_feeds import load_iex_bundle, load_mcx_rank1_panel, load_psp_weighted_weather

S1_CACHE = MCX_CACHE_DIR / "quantile_s1_oof.parquet"


def build_stage1_oof(df: pl.DataFrame, feat_cols: list[str], cal_cols: list[str], cfg: DeltaDAMConfig) -> pl.DataFrame:
    """Expanding 3m walk-forward Stage-1 OOF for both Raw & Rank-Gauss branches (2023-Q1 -> latest)."""
    X_all = df.select(feat_cols).to_numpy().astype(np.float64)
    X_cal = df.select(cal_cols).to_numpy().astype(np.float64)
    y_all = df["target_delta_dam"].to_numpy().astype(np.float64)
    dates = df["date"].to_list()
    qtrs = np.array([qtr_label(d) for d in dates])
    d_ord = np.array([d.toordinal() for d in dates], dtype=np.float64)
    vol14 = df["vol14_ddam"].to_numpy().astype(np.float64)
    cap_f = df["d15_cap_frac"].to_numpy().astype(np.float64)

    rows = []
    for qi, q in enumerate(sorted(set(q for q in qtrs if q >= "2023-Q1"))):
        qs, _ = qtr_bounds(q)
        tr = d_ord < qs.toordinal()
        te = qtrs == q
        if tr.sum() < 180 or te.sum() == 0:
            continue
        w_ew = ew_weights(d_ord[tr], cfg.ew_half_life_days)
        ytr = y_all[tr]

        pc = JaxEWRidgeModel(l2_alpha=30.0).fit(X_cal[tr], ytr, w_ew).predict(X_cal[te])

        # Raw branch
        rx = RegularizedXGBModel().fit(X_all[tr], ytr, w_ew).predict(X_all[te])
        rn = JaxMLPRegressor(n_ens=cfg.mlp_n_ens, hid=cfg.mlp_hid, n_steps=cfg.mlp_steps, seed=cfg.stage1_seed + qi).fit(X_all[tr], ytr, w_ew).predict(X_all[te])

        # Rank-Gauss branch
        rg = RankGaussTransform().fit(ytr)
        gtr = rg.forward(ytr)
        gx = RegularizedXGBModel().fit(X_all[tr], gtr, w_ew).predict(X_all[te])
        gn = JaxMLPRegressor(n_ens=cfg.mlp_n_ens, hid=cfg.mlp_hid, n_steps=cfg.mlp_steps, seed=cfg.stage1_seed + qi).fit(X_all[tr], gtr, w_ew).predict(X_all[te])

        for j, i in enumerate(np.nonzero(te)[0]):
            rows.append({
                "date": dates[i], "qtr": q, "y_true": float(y_all[i]), "y_cal": float(pc[j]),
                "raw_xgb": float(rx[j]), "raw_nn": float(rn[j]), "raw_xn": 0.5 * (float(rx[j]) + float(rn[j])),
                "raw_dis": abs(float(rx[j]) - float(rn[j])),
                "g_xgb": float(gx[j]), "g_nn": float(gn[j]), "g_blend": 0.5 * (float(gx[j]) + float(gn[j])),
                "g_dis": abs(float(gx[j]) - float(gn[j])),
                "vol14": float(vol14[i]), "d15_cap_frac": float(cap_f[i]),
            })
    return pl.DataFrame(rows).sort("date")


def main() -> int:
    ap = argparse.ArgumentParser(description="Train, validate, and backtest DeltaDAMModel + MorningPulse")
    ap.add_argument("--use-cached-s1", action="store_true", help="Reuse cached Stage-1 OOF parquet if available")
    ap.add_argument("--save-model", action="store_true", help="Fit latest DeltaDAMModel on full history and save latest.pkl")
    args = ap.parse_args()

    t0 = time.time()
    cfg = DeltaDAMConfig()
    iex = load_iex_bundle(IEX_DIR)
    wx = load_psp_weighted_weather(WEATHER_DIR, PSP_DIR)
    df, feat_cols, cal_cols = build_feature_table(iex, wx, require_target=True)
    print(f"Loaded {df.height} rows x {len(feat_cols)} features ({df['date'].min()} -> {df['date'].max()})", flush=True)

    if args.use_cached_s1 and S1_CACHE.exists():
        s1 = pl.read_parquet(S1_CACHE).sort("date")
        print(f"Loaded cached Stage-1 OOF: {S1_CACHE} ({s1.height} rows)", flush=True)
    else:
        print("Building Stage-1 expanding 3m walk-forward OOF...", flush=True)
        s1 = build_stage1_oof(df, feat_cols, cal_cols, cfg)
        S1_CACHE.parent.mkdir(parents=True, exist_ok=True)
        s1.write_parquet(S1_CACHE)
        print(f"Saved Stage-1 OOF to {S1_CACHE} [{time.time()-t0:.1f}s]", flush=True)

    # Expanding 3m walk-forward Stage 2B for both branches + 50/50 Mixture
    d_list = s1["date"].to_list()
    q_arr = s1["qtr"].to_numpy()
    do_arr = np.array([d.toordinal() for d in d_list], dtype=np.float64)
    yt_all = s1["y_true"].to_numpy()
    yc_all = s1["y_cal"].to_numpy()
    vol_all = s1["vol14"].to_numpy()
    cap_all = s1["d15_cap_frac"].to_numpy()
    test_qtrs = sorted(set(q for q in q_arr if q >= "2024-Q1"))

    Z_raw = build_stage2_context(s1["raw_xgb"].to_numpy(), s1["raw_nn"].to_numpy(), vol_all, cap_all)
    Z_g = build_stage2_context(s1["g_xgb"].to_numpy(), s1["g_nn"].to_numpy(), vol_all, cap_all)
    yb_raw = s1["raw_xn"].to_numpy()
    yb_g = s1["g_blend"].to_numpy()

    S_raw_l, S_g_l, yt_l, yc_l, dt_l = [], [], [], [], []
    print("Running Stage 2B expanding 3m walk-forward (Raw + Rank-Gauss PIT-CFM)...", flush=True)
    for qi, q in enumerate(test_qtrs):
        qs, _ = qtr_bounds(q)
        tr = do_arr < qs.toordinal()
        te = q_arr == q
        w_ew = ew_weights(do_arr[tr], cfg.ew_half_life_days)

        cfm_r = JaxResidualCFM(
            n_ens=cfg.cfm_n_ens, hid=cfg.cfm_hid, n_steps=cfg.cfm_steps,
            n_samples_per_seed=cfg.cfm_samples_per_seed, heavy_df=cfg.cfm_heavy_df, seed=cfg.stage2_seed + qi,
        ).fit(Z_raw[tr], yt_all[tr] - yb_raw[tr], w_ew)
        ys_r = yb_raw[te][:, None] + cfm_r.sample(Z_raw[te])

        rg = RankGaussTransform().fit(yt_all[tr])
        g_tr_t = rg.forward(yt_all[tr])
        cfm_g = JaxResidualCFM(
            n_ens=cfg.cfm_n_ens, hid=cfg.cfm_hid, n_steps=cfg.cfm_steps,
            n_samples_per_seed=cfg.cfm_samples_per_seed, heavy_df=cfg.cfm_heavy_df, seed=cfg.stage2_seed + qi,
        ).fit(Z_g[tr], g_tr_t - yb_g[tr], w_ew)
        ys_g = rg.inverse(yb_g[te][:, None] + cfm_g.sample(Z_g[te]))

        S_raw_l.append(ys_r)
        S_g_l.append(ys_g)
        yt_l.extend(yt_all[te].tolist())
        yc_l.extend(yc_all[te].tolist())
        dt_l.extend([d_list[i] for i in np.nonzero(te)[0]])

    S_raw = np.concatenate(S_raw_l, axis=0)
    S_g = np.concatenate(S_g_l, axis=0)
    S_mix = np.concatenate([S_raw, S_g], axis=1)
    yt = np.array(yt_l)
    yc = np.array(yc_l)

    print("\n=== PROPER SCORING & CALIBRATION (12 UNTOUCHED QUARTERS, n=%d) ===" % len(yt))
    s_raw, v_raw = score_distribution("Raw 2B (1,280s)", S_raw, yt, yc, dt_l)
    s_g, v_g = score_distribution("Rank-Gauss PIT (1,280s)", S_g, yt, yc, dt_l)
    s_mix, v_mix = score_distribution("50/50 Mixture (2,560s)", S_mix, yt, yc, dt_l)
    for row in (s_raw, s_g, s_mix):
        print(json.dumps(row))
    mu_d, t_d, p_d = newey_west_dm(v_mix["crps"] - v_g["crps"], lag=5)
    print(f"Diebold-Mariano CRPS (Mixture - RankGauss): diff={mu_d:+.4f}, t={t_d:+.2f}, p={p_d:.4f}")

    # MCX L1 Bid/Ask Backtest of MorningPulse
    pred_df = pl.DataFrame({
        "date": dt_l,
        "mu": S_mix.mean(axis=1),
        "sd": S_mix.std(axis=1),
        "p_win": np.maximum((S_mix > 0.0).mean(axis=1), 1.0 - (S_mix > 0.0).mean(axis=1)),
    })
    mcx_panel = load_mcx_rank1_panel(TICK_DIR)
    print("\n=== MCX ELECDMBL BACKTEST (MorningPulse, Real L1 Bid/Ask, Daily-MTM, 1 Lot) ===")
    for mode, thr, min_mu in [
        ("mu_times_p", 190.0, 0.0),
        ("sqrt_sigma", 11.5, 0.0),
        ("p_floor", 0.70, 250.0),
        ("p_floor", 0.75, 250.0),
    ]:
        strat = MorningPulseStrategy(MorningPulseConfig(rule_mode=mode, threshold=thr, min_abs_mu=min_mu))
        res = run_backtest(mcx_panel, pred_df, strat)
        res_disp = {k: v for k, v in res.items() if k != "trades"}
        print(json.dumps(res_disp))

    if args.save_model:
        print("\nFitting production DeltaDAMModel artifact on full history...", flush=True)
        X_full = df.select(feat_cols).to_numpy().astype(np.float64)
        y_full = df["target_delta_dam"].to_numpy().astype(np.float64)
        do_full = np.array([d.toordinal() for d in df["date"].to_list()], dtype=np.float64)
        w_full = ew_weights(do_full, cfg.ew_half_life_days)
        w_oof = ew_weights(do_arr, cfg.ew_half_life_days)

        model = DeltaDAMModel(cfg)
        model.branches_ = [
            model.fit_branch_from_oof(
                name="raw", transform=IdentityTransform(),
                X_all=X_full, y_all=y_full, w_all=w_full,
                y_xgb_oof=s1["raw_xgb"].to_numpy(), y_nn_oof=s1["raw_nn"].to_numpy(),
                w_oof=w_oof, y_oof_true=yt_all, vol14_oof=vol_all, cap_frac_oof=cap_all,
                stage1_seed=cfg.stage1_seed + 99, stage2_seed=cfg.stage2_seed + 99,
            ),
            model.fit_branch_from_oof(
                name="rank_gauss", transform=RankGaussTransform(),
                X_all=X_full, y_all=y_full, w_all=w_full,
                y_xgb_oof=s1["g_xgb"].to_numpy(), y_nn_oof=s1["g_nn"].to_numpy(),
                w_oof=w_oof, y_oof_true=yt_all, vol14_oof=vol_all, cap_frac_oof=cap_all,
                stage1_seed=cfg.stage1_seed + 99, stage2_seed=cfg.stage2_seed + 99,
            ),
        ]
        out_pkl = MODEL_ARTIFACT_DIR / "latest.pkl"
        model.save(out_pkl)
        print(f"Saved production model artifact -> {out_pkl}")

    print(f"\nDone in {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
