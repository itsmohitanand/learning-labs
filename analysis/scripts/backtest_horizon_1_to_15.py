#!/usr/bin/env python3
"""Horizon-by-horizon (h = 1, 2, ..., 15 days) Weather -> MCX ELECDMBL Backtest.

Polars + NumPy + JAX ONLY (no pandas).
Tests every holding horizon h = 1..15 on Rank 1 ELECDMBL (same-contract, no roll jumps)
with REAL L1 bid/ask crossing fills + exact MCX RT fee (₹1.804/MWh).

Compares:
- Panel A: STRICT ZERO-LOOKAHEAD `No-Weather` Baseline (DAM/DOW/MTD-DDR mean reversion).
- Panel B: `ORACLE Weather Change` (DIAGNOSTIC UPPER BOUND ONLY — NOT tradeable!):
  uses future T2m/CDD24/HDD18 change over [t -> t+h] mapped via strictly pre-MCX JAX
  elasticities (fit on 2022-04 -> 2025-06) to locate the exact horizon sweet spot h*
  where weather-forecast trading clears MCX spread + fees.
  (Will swap in strict archived Open-Meteo `previous-runs` d1/d3/d5/d7 once task-384 completes.)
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest_momentum_and_combo as bm
import backtest_weather_ddr as bw
import wn3_dec2026_fair_ddr as w3

ROOT = Path(__file__).resolve().parent.parent
LOT_MWH = 50.0
FEE_RT = 1.804


def main() -> int:
    dam = pl.read_parquet(bw.DAM_DAILY).sort("date").with_columns(
        pl.col("date").dt.strftime("%Y-%m").alias("ym"),
        (pl.col("mcp_rs_mwh") * pl.col("mcv_mwh")).alias("num"),
        pl.col("date").dt.weekday().alias("dow"),
    )
    era5 = pl.read_parquet(bw.ERA5_DAILY).sort(["hub", "date"])
    wx = w3.compute_hub_daily_features(era5, "temperature_2m_mean", "dew_point_2m_mean")

    # Fit smooth JAX elasticity STRICTLY PRE-MCX (2022-04 -> 2025-06)
    wx_vars = ["nat_cdd24", "nat_hdd18", "nat_dew_dep"]
    base = (
        dam.join(wx, on="date", how="inner")
        .sort("date")
        .with_columns(
            pl.col("mcp_rs_mwh").rolling_mean(14).shift(1).alias("mcp_b14"),
            *[pl.col(c).rolling_mean(14).shift(1).alias(f"{c}_b14") for c in wx_vars],
        )
        .filter(pl.col("mcp_b14").is_finite() & pl.col("nat_hdd18_b14").is_finite())
        .with_columns(
            (pl.col("mcp_rs_mwh") - pl.col("mcp_b14")).alias("y_mcp"),
            *[(pl.col(c) - pl.col(f"{c}_b14")).alias(f"d_{c}") for c in wx_vars],
        )
    )
    dow_cols = []
    for k in range(1, 7):
        base = base.with_columns((pl.col("dow") == k).cast(pl.Float64).alias(f"dow_{k}"))
        dow_cols.append(f"dow_{k}")
    feat_cols = dow_cols + [f"d_{c}" for c in wx_vars]

    tr = (base["date"] < dt.date(2025, 7, 1)).to_numpy()
    X_wx = jnp.asarray(base.select(feat_cols).to_numpy(), dtype=jnp.float64)
    y_mcp = jnp.asarray(base["y_mcp"].to_numpy(), dtype=jnp.float64)
    mu_w, sd_w, w_w = bw.fit_ridge_nonneg_slope(X_wx[tr], y_mcp[tr], 40.0)
    # Extract exact ₹/MWh per +1 unit elasticity for each weather variable (last 3 entries)
    wx_betas = {c: float(w_w[len(dow_cols) + i] / sd_w[len(dow_cols) + i]) for i, c in enumerate(wx_vars)}
    print("=== 1. PRE-MCX JAX WEATHER ELASTICITIES (2022-04 -> 2025-06) ===")
    for c, b in wx_betas.items():
        print(f"  {c:14s}: {b:+7.1f} Rs/MWh per +1 unit")

    # Build daily weather-implied DAM level index: wx_idx(d) = sum_c beta_c * wx_c(d)
    wx_idx_map = {
        r["date"]: sum(wx_betas[c] * r[c] for c in wx_vars)
        for r in wx.iter_rows(named=True)
    }
    dam_map = {r["date"]: r for r in dam.iter_rows(named=True)}

    # Load Rank 1 MCX daily executable bid/ask panel (close_b, close_a) from TickData/
    panel = (
        bm.load_intraday_panel()
        .filter((pl.col("rank") == 1) & pl.col("close_b").is_finite() & pl.col("close_a").is_finite())
        .sort(["ticker", "date"])
        .with_columns((0.5 * (pl.col("close_b") + pl.col("close_a"))).alias("close_mid"))
    )

    # Precompute daily weather-implied DDR shift over next h CALENDAR days (scaled by rem_days!)
    # AND zero-lookahead 14d anchor gap (fair_base - close)
    # Also include realized-MTD + 14d anchor gap as baseline for comparison!
    mcx_rows = []
    for r in panel.iter_rows(named=True):
        td = r["date"]
        exp = r["expiry"]
        if td not in dam_map or td not in wx_idx_map:
            continue
        mend = (td.replace(day=28) + dt.timedelta(days=4)).replace(day=1) - dt.timedelta(days=1)
        in_dm = (td.year, td.month) == (exp.year, exp.month)
        kend = min(td + dt.timedelta(days=1), mend) if in_dm else td
        rem_days = max((mend - kend).days, 1)

        # Anchor gap (strictly zero look-ahead!)
        anch = [kend - dt.timedelta(days=k) for k in range(14) if (kend - dt.timedelta(days=k)) in dam_map]
        mcp_b14 = float(np.mean([dam_map[d]["mcp_rs_mwh"] for d in anch]))
        if in_dm:
            rn = rm = 0.0
            c = td.replace(day=1)
            while c <= kend:
                dr = dam_map[c]
                rn += dr["mcp_rs_mwh"] * dr["mcv_mwh"]
                rm += dr["mcv_mwh"]
                c += dt.timedelta(days=1)
            fair_base = (rn + rem_days * mcp_b14 * (rm / max((kend - td.replace(day=1)).days + 1, 1))) / (
                rm + rem_days * (rm / max((kend - td.replace(day=1)).days + 1, 1))
            )
        else:
            fair_base = mcp_b14

        mcx_rows.append(
            {
                "date": td,
                "ticker": r["ticker"],
                "in_deliv": in_dm,
                "rem_days": rem_days,
                "close_b": r["close_b"],
                "close_a": r["close_a"],
                "close_mid": r["close_mid"],
                "wx_idx": wx_idx_map[td],
                "base_edge": fair_base - r["close_mid"],
            }
        )
    df = pl.DataFrame(mcx_rows).sort(["ticker", "date"])

    # Also build realized weather-index dict for looking forward h calendar days (ORACLE diagnostic!)
    print("\n=== 2. HORIZON SWEEP h = 1..15 TRADING DAYS (Rank 1, SAME Contract, Real Bid/Ask Fills) ===")
    print("  Panel B uses ORACLE future weather Δ over [t -> t+h] ONLY as an upper-bound diagnostic!")
    print(f"  {'h':>2s} | {'n_ov':>4s} | {'B_IC':>6s} | {'B_Mid':>7s} | {'B_TkNet':>8s} | {'B_WR':>5s} | {'B_1lot_t':>8s} | {'B_1lot₹':>9s} || {'A_IC':>6s} | {'A_TkNet':>8s} | {'A_1lot_t':>8s} | {'A_1lot₹':>9s}")
    print("  " + "-" * 118)

    horizons = list(range(1, 16))
    for h in horizons:
        sub = (
            df.with_columns(
                pl.col("date").shift(-h).over("ticker").alias("f_date"),
                pl.col("close_b").shift(-h).over("ticker").alias("f_b"),
                pl.col("close_a").shift(-h).over("ticker").alias("f_a"),
                pl.col("close_mid").shift(-h).over("ticker").alias("f_mid"),
                pl.col("wx_idx").shift(-h).over("ticker").alias("f_wx"),
            )
            .filter(pl.col("f_date").is_not_null() & pl.col("f_mid").is_finite() & pl.col("f_wx").is_finite())
        )
        if sub.height < 20:
            continue

        # Actual market move over [t -> t+h]
        y_mid = (sub["f_mid"] - sub["close_mid"]).to_numpy()
        eb, ea = sub["close_b"].to_numpy(), sub["close_a"].to_numpy()
        xb, xa = sub["f_b"].to_numpy(), sub["f_a"].to_numpy()

        # Panel B: ORACLE expected weather Δ over [t -> t+h] (avg future wx vs current wx, scaled by rem_days)
        wx_chg = (sub["f_wx"] - sub["wx_idx"]).to_numpy()
        # Require minimal weather signal |Δwx| >= 50 Rs/MWh equivalent? First test ALL days (pure horizon curve!)
        ic_b = float(np.corrcoef(wx_chg, y_mid)[0, 1]) if np.std(wx_chg) > 1e-9 else 0.0
        sgn_b = np.sign(wx_chg)
        mid_b = sgn_b * y_mid
        tk_b = np.where(sgn_b > 0, xb - ea, eb - xa) - FEE_RT

        # Strict 1-lot non-overlapping for Panel B (step by exit date!)
        def non_overlap_1lot(sig_arr: np.ndarray) -> tuple[float, float, int]:
            dates = sub["date"].to_list()
            fdates = sub["f_date"].to_list()
            pnls = []
            last_x = dt.date(1900, 1, 1)
            for i in range(len(dates)):
                if dates[i] <= last_x or sig_arr[i] == 0:
                    continue
                s = 1 if sig_arr[i] > 0 else -1
                p = (xb[i] - ea[i] if s > 0 else eb[i] - xa[i]) - FEE_RT
                pnls.append(p * LOT_MWH)
                last_x = fdates[i]
            if len(pnls) < 3:
                return 0.0, 0.0, len(pnls)
            a = np.array(pnls)
            t_s = float(a.mean() / (a.std(ddof=1) / np.sqrt(len(a)) + 1e-9))
            return t_s, float(a.sum()), len(a)

        tb_no, rs_b, nb_no = non_overlap_1lot(wx_chg)

        # Panel A: STRICT ZERO-LOOKAHEAD no-weather baseline edge (fair_base - close)
        base_sig = sub["base_edge"].to_numpy()
        ic_a = float(np.corrcoef(base_sig, y_mid)[0, 1]) if np.std(base_sig) > 1e-9 else 0.0
        sgn_a = np.sign(base_sig)
        tk_a = np.where(sgn_a > 0, xb - ea, eb - xa) - FEE_RT
        ta_no, rs_a, na_no = non_overlap_1lot(base_sig)

        print(
            f"  {h:2d} | {sub.height:4d} | {ic_b:+6.3f} | {mid_b.mean():+7.1f} | {tk_b.mean():+8.1f} | "
            f"{np.mean(tk_b>0)*100:4.1f}% | {tb_no:+8.2f} | {rs_b:+9,.0f} || "
            f"{ic_a:+6.3f} | {tk_a.mean():+8.1f} | {ta_no:+8.2f} | {rs_a:+9,.0f}"
        )

    print("\n  Note: Columns B_* = ORACLE future weather Δ(t -> t+h) [UPPER BOUND, NOT tradeable!]")
    print("        Columns A_* = STRICT ZERO-LOOKAHEAD baseline (MTD DDR + 14d anchor - close)")
    print("        1lot₹ = strict 1-lot non-overlapping cumulative INR net of real L1 bid/ask + ₹1.80/MWh fee.")
    print("        Swap in real archived forecasts once Open-Meteo prevruns (task-384) completes!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
