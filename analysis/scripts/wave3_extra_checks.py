#!/usr/bin/env python3
"""Wave 3 Extra Checks:
1. Test 6-Session Two-Part Cap-Aware + dDAM Ridge blend on MCX Rank 1 (bug-free .over("ticker")!).
2. Test whether cached 2024 Open-Meteo previous-runs weather forecasts add lift ON TOP of S2v2 (00-11 IST).
3. Test Strategy 2v2 combined with Penny+1t passive entry optimization!
4. Sanity-check NOAA CFSv2 24h mean DSWRF on 2022-04 (verify non-zero!).
"""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl

jax.config.update("jax_enable_x64", True)
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import intraday_regime_research as irr
import parse_noaa_cfsv2 as pnc
import strategy_02_with_weather as s2w
import stress_test_s2v2_and_3m as st
import walkforward_3m_all as wf3

IEX_DIR = ROOT / "data" / "iex"


def check_cfsv2_24h_dswrf() -> None:
    sample = sorted((ROOT / "data" / "weather" / "noaa_cfsv2" / "backfill_24h" / "2022_04").glob("*.grb2"))
    if not sample:
        print("[1] No 2022_04 24h file yet.")
        return
    fp = sample[0]
    fields, _ = pnc.parse_grib2_file(fp)
    dswrf = fields["dswrf_w_m2"]
    tmp_c = fields["tmp_k"] - 273.15
    print(f"[1] CFSv2 24h sanity check ({fp.name}):")
    print(f"    Global DSWRF min={dswrf.min():.1f} mean={dswrf.mean():.1f} max={dswrf.max():.1f} W/m²")
    # Interpolate Delhi (28.61, 77.21)
    ip = pnc.make_bilinear_weights(np.array([28.61]), np.array([77.21]))
    d_sw = float(pnc.interp_grid(dswrf, *ip)[0])
    d_t = float(pnc.interp_grid(tmp_c, *ip)[0])
    d_tx = float(pnc.interp_grid(fields["tmax_k"] - 273.15, *ip)[0])
    d_tn = float(pnc.interp_grid(fields["tmin_k"] - 273.15, *ip)[0])
    print(f"    Delhi 2022-04 24H forecast: DSWRF={d_sw:.1f} W/m² ({d_sw*0.0864:.2f} MJ/m²/d), TMP={d_t:.2f}°C, TMAX={d_tx:.2f}°C, TMIN={d_tn:.2f}°C")


def check_weather_on_top_of_s2v2(df: pl.DataFrame, groups: dict[str, list[str]]) -> None:
    print("\n[2] Strict 2024 Open-Meteo previous-runs weather lift ON TOP of S2v2 (00-11 IST):")
    chunks_dir = ROOT / "data" / "weather" / "open_meteo_archived_forecasts" / "chunks"
    wx_files = sorted(chunks_dir.glob("*.parquet"))
    if not wx_files:
        print("    No cached chunks found.")
        return
    # Reuse s2w.load_weather_features if available
    try:
        wx, _wx_cols = s2w.load_prevruns_features()
    except Exception as exc:
        print(f"    Failed load_prevruns_features: {exc}")
        return
    j = df.join(wx, on="date", how="inner").sort("date")
    print(f"    Joined rows: {j.height} ({j['date'].min()} -> {j['date'].max()})")
    cal_cols = groups["F0_cal"]
    base_cols = groups["F3+eve_late+t_00_11"]
    wx_lean = [c for c in ("df_cdd24_d1", "df_hdd18_d1", "df_wind_spd", "wx_t2m_rev17") if c in j.columns]
    if not wx_lean:
        print("    Weather cols:", [c for c in j.columns if "df_" in c or "wx_" in c][:15])
        return
    # Expanding daily/weekly walk-forward on 2024 with min 40 train rows
    y = j["target_delta_dam"].to_numpy().astype(np.float64)
    def wf_r2(cols: list[str], lam: float = 15.0) -> tuple[float, float, float]:
        X = j.select(cols).fill_null(0.0).fill_nan(0.0).to_numpy().astype(np.float64)
        Xc = j.select(cal_cols).fill_null(0.0).fill_nan(0.0).to_numpy().astype(np.float64)
        preds, pcals, trues = [], [], []
        for i in range(60, len(y)):
            pr = float(irr.ridge_ew_predict(jnp.asarray(X[:i]), jnp.asarray(y[:i]), jnp.ones(i), jnp.asarray(X[i:i+1]), lam)[0])
            pc = float(irr.ridge_ew_predict(jnp.asarray(Xc[:i]), jnp.asarray(y[:i]), jnp.ones(i), jnp.asarray(Xc[i:i+1]), 30.0)[0])
            preds.append(pr); pcals.append(pc); trues.append(y[i])
        yt, yp, yc = np.array(trues), np.array(preds), np.array(pcals)
        r2 = 1.0 - np.sum((yt - yp) ** 2) / np.sum((yt - yt.mean()) ** 2)
        ry, rp = yt - yc, yp - yc
        rr2 = 1.0 - np.sum((ry - rp) ** 2) / np.sum((ry - ry.mean()) ** 2)
        ric = float(np.corrcoef(ry, rp)[0, 1])
        return float(r2), float(rr2), ric

    r_b = wf_r2(base_cols, 15.0)
    r_w = wf_r2(base_cols + wx_lean, 15.0)
    print(f"    S2v2 (00-11, no weather): R²={r_b[0]:+.3f}, res_R²={r_b[1]:+.3f}, res_IC={r_b[2]:+.3f}")
    print(f"    S2v2 + lean4 weather   : R²={r_w[0]:+.3f}, res_R²={r_w[1]:+.3f}, res_IC={r_w[2]:+.3f} (Δres_R²={r_w[1]-r_b[1]:+.3f})")


def check_6sess_twopart_mcx(df: pl.DataFrame, groups: dict[str, list[str]], dam15: pl.DataFrame) -> None:
    print("\n[3] 6-Session Two-Part Cap-Aware + dDAM Ridge Blend -> MCX Rank 1 (.over('ticker') fixed!):")
    sess_t = irr.build_session_targets(dam15)
    j = df.join(sess_t, on="date", how="inner").sort("date")
    cols = groups["F3+eve_late+t_00_11"]
    dates = j["date"].to_list()
    qtrs = np.array([wf3.qtr_label(d) for d in dates])
    d_ord = np.array([d.toordinal() for d in dates], dtype=np.float64)
    X_all = j.select(cols).to_numpy().astype(np.float64)
    y_dam_t = j["mcp_rs_mwh"].to_numpy().astype(np.float64)
    y_ddam = j["target_delta_dam"].to_numpy().astype(np.float64)

    # 6 sessions with exact weights (hours / 24)
    sess_defs = [
        ("night", 6.0 / 24.0), ("morn", 4.0 / 24.0), ("solar", 6.0 / 24.0),
        ("ramp", 2.0 / 24.0), ("eve", 4.0 / 24.0), ("late", 2.0 / 24.0),
    ]
    # Check exact column names in sess_t
    scols = sess_t.columns
    print("    sess_t sample cols:", scols[:10])
    # Match exact naming pattern
    sess_keys = []
    for sn, w in sess_defs:
        sess_keys.append((sn, w, f"nxt_s_{sn}_fcap", f"nxt_s_{sn}_noncap_mcp"))

    test_qtrs = sorted(set(q for q in qtrs if q >= "2025-Q3"))
    pred_dates, pred_blend, pred_2p, pred_dr = [], [], [], []
    for q in test_qtrs:
        qs, _ = wf3.qtr_bounds(q)
        tr = (d_ord < qs.toordinal()) & (d_ord >= dt.date(2023, 4, 4).toordinal())
        te = qtrs == q
        age = d_ord[tr].max() - d_ord[tr]
        w_ew = np.exp(-np.log(2.0) * age / 365.0)
        # Direct dDAM Ridge
        p_dr = np.asarray(irr.ridge_ew_predict(jnp.asarray(X_all[tr]), jnp.asarray(y_ddam[tr]), jnp.asarray(w_ew), jnp.asarray(X_all[te]), 15.0))
        # 6-Session Two-Part
        yhat_lvl = np.zeros(int(te.sum()), dtype=np.float64)
        for sn, w_h, f_col, m_col in sess_keys:
            yf = j[f_col].to_numpy().astype(np.float64)
            ym = j[m_col].to_numpy().astype(np.float64)
            pf = np.clip(np.asarray(irr.fit_predict_frac_logit(jnp.asarray(X_all[tr]), jnp.asarray(yf[tr]), jnp.asarray(w_ew), jnp.asarray(X_all[te]), 25.0)), 0.0, 1.0)
            m_ok = np.isfinite(ym[tr])
            if m_ok.sum() >= 30:
                pm = np.asarray(irr.ridge_ew_predict(jnp.asarray(X_all[tr][m_ok]), jnp.asarray(ym[tr][m_ok]), jnp.asarray(w_ew[m_ok]), jnp.asarray(X_all[te]), 25.0))
                pm = np.clip(pm, 0.0, 10000.0)
            else:
                pm = np.full(int(te.sum()), 3000.0)
            yhat_lvl += w_h * (pf * 10000.0 + (1.0 - pf) * pm)
        p_2p = yhat_lvl - y_dam_t[te]
        pred_dates.extend([dates[i] for i in np.nonzero(te)[0]])
        pred_2p.extend(p_2p.tolist())
        pred_dr.extend(p_dr.tolist())
        pred_blend.extend((0.5 * p_2p + 0.5 * p_dr).tolist())

    pdf = pl.DataFrame({"date": pred_dates, "p_2p": pred_2p, "p_dr": pred_dr, "p_bl": pred_blend})
    mcx = st.load_mcx_rank1_1145_panel().join(pdf, on="date", how="inner")
    for lbl, col in [("6s-2Part alone", "p_2p"), ("Direct dDAM Ridge", "p_dr"), ("50/50 Blend(6s-2P+dDAM)", "p_bl")]:
        for thr in (300.0, 350.0, 400.0):
            trs = st.sim_s2v2(mcx, col, thr, "p1_close", "taker", 0.0)
            arr = np.array([t["net_rs"] for t in trs], dtype=np.float64)
            qv = {q: float(sum(t["net_rs"] for t in trs if t["qtr"] == q)) for q in test_qtrs}
            posq = sum(1 for q in test_qtrs if qv[q] > 0)
            ts = float(arr.mean() / (arr.std(ddof=1) / np.sqrt(len(arr)) + 1e-9)) if len(arr) >= 2 else 0.0
            wr = float(np.mean(arr > 0) * 100.0) if len(arr) else 0.0
            print(f"    {lbl:26s} |ŷ|≥{thr:3.0f}: n={len(trs):2d} Net={arr.sum():+9,.0f} WR={wr:4.1f}% t={ts:+4.2f} PosQ={posq}/6")


def main() -> int:
    check_cfsv2_24h_dswrf()
    dam15 = irr.normalize_15min(pl.read_parquet(IEX_DIR / "dam_15min.parquet"))
    rtm15 = irr.normalize_15min(pl.read_parquet(IEX_DIR / "rtm_15min.parquet"))
    dam_d = pl.read_parquet(IEX_DIR / "dam_daily.parquet").sort("date")
    rtm_d = pl.read_parquet(IEX_DIR / "rtm_daily.parquet").sort("date")
    gdam_d = pl.read_parquet(IEX_DIR / "gdam_daily.parquet").sort("date")
    df, groups, _ = irr.build_subday_feature_table(dam15, rtm15, dam_d, rtm_d, gdam_d)
    check_weather_on_top_of_s2v2(df, groups)
    check_6sess_twopart_mcx(df, groups, dam15)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
