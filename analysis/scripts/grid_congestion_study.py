#!/usr/bin/env python3
"""Forensic Grid Congestion Study — Full 4.7-Yr IEX DAM & RTM + MCX ELECDMBL.

Checks:
1. Congestion frequency & seasonality by year, hour-session, and price regime (cap vs solar floor).
2. 4.7-yr IEX price impact (n=1,725 days!): is the MCX RTM(00-09) congestion drop REAL or an n=18 fluke?
3. Real L1 Bid/Ask MCX ELECDMBL backtest (2025-07 -> 2026-12):
   - RTM(t, 00-09) morning congestion (individual trade audit!)
   - DAM(t+1) congestion (known ~14:00 IST on day t) standalone & as S1 overlay
   - RTM(t-1) & DAM(t) congestion streaks (transmission outage regimes)
   - Monthly DDR anomaly vs monthly congestion count

Polars + NumPy + SciPy only (ZERO pandas).
"""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import intraday_regime_research as irr
import strategy_portfolio_and_robustness as spr

IEX_DIR = ROOT / "data" / "iex"


def main() -> int:
    dam15 = irr.normalize_15min(pl.read_parquet(IEX_DIR / "dam_15min.parquet"))
    rtm15 = irr.normalize_15min(pl.read_parquet(IEX_DIR / "rtm_15min.parquet"))
    dam_d = pl.read_parquet(IEX_DIR / "dam_daily.parquet").sort("date")
    rtm_d = pl.read_parquet(IEX_DIR / "rtm_daily.parquet").sort("date")

    # 1. Frequency by Year & Session
    print("=== 1. CONGESTION FREQUENCY BY YEAR & SESSION (2022-04 -> 2026-12) ===")
    for nm, df in [("DAM", dam15), ("RTM", rtm15)]:
        yr = (
            df.group_by("year")
            .agg(
                pl.len().alias("blks"),
                pl.col("is_cong").sum().alias("cong_blks"),
                (pl.col("is_cong").mean() * 100).alias("cong_pct"),
                pl.col("mcp_rs_mwh").filter(pl.col("is_cong")).mean().alias("cong_mcp"),
                pl.col("mcp_rs_mwh").filter(~pl.col("is_cong")).mean().alias("nocong_mcp"),
                (pl.col("is_cong").filter((pl.col("hr") >= 0) & (pl.col("hr") <= 5)).mean() * 100).alias("night_p"),
                (pl.col("is_cong").filter((pl.col("hr") >= 10) & (pl.col("hr") <= 15)).mean() * 100).alias("solar_p"),
                (pl.col("is_cong").filter((pl.col("hr") >= 18) & (pl.col("hr") <= 21)).mean() * 100).alias("eve_p"),
                (pl.col("is_cap").filter(pl.col("is_cong")).mean() * 100).alias("cap_in_cong"),
                (pl.col("is_le1k").filter(pl.col("is_cong")).mean() * 100).alias("le1k_in_cong"),
            )
            .sort("year")
        )
        print(f"\n[{nm}]")
        for r in yr.iter_rows(named=True):
            cm = f"{r['cong_mcp']:6.0f}" if r["cong_mcp"] is not None else "   nan"
            cp = f"{r['cap_in_cong']:4.1f}%" if r["cap_in_cong"] is not None else "  nan"
            lp = f"{r['le1k_in_cong']:4.1f}%" if r["le1k_in_cong"] is not None else "  nan"
            print(
                f"  {r['year']} | {r['cong_blks']:5d}/{r['blks']:5d} ({r['cong_pct']:4.2f}%) | "
                f"MCP cong={cm} vs no={r['nocong_mcp']:5.0f} | "
                f"N={r['night_p']:4.2f}% S={r['solar_p']:4.2f}% E={r['eve_p']:4.2f}% | "
                f"cap={cp} <=1k={lp}"
            )

    # 2. Daily congestion table + 4.7-yr IEX price impact (n=1,725!)
    dc = dam15.group_by("date").agg(
        pl.col("is_cong").sum().alias("dam_cong"),
        pl.col("is_cong").filter(pl.col("block_idx") <= 35).sum().alias("dam_cong_00_09"),
    )
    rc = rtm15.group_by("date").agg(
        pl.col("is_cong").sum().alias("rtm_cong"),
        pl.col("is_cong").filter(pl.col("block_idx") <= 35).sum().alias("rtm_cong_00_09"),
        pl.col("is_cong").filter((pl.col("hr") >= 10) & (pl.col("hr") <= 15)).sum().alias("rtm_cong_sol"),
        pl.col("is_cong").filter((pl.col("hr") >= 18) & (pl.col("hr") <= 21)).sum().alias("rtm_cong_eve"),
        pl.col("mcp_rs_mwh").filter(pl.col("block_idx") <= 35).mean().alias("rtm_mcp_00_09"),
        pl.col("mcp_rs_mwh").filter(pl.col("block_idx") >= 48).mean().alias("rtm_mcp_12_24"),
    )
    dd = (
        dam_d.select("date", pl.col("mcp_rs_mwh").alias("dam_mcp"), pl.col("mcv_mwh").alias("dam_mcv"))
        .join(rtm_d.select("date", pl.col("mcp_rs_mwh").alias("rtm_mcp")), on="date", how="left")
        .join(dc, on="date", how="left")
        .join(rc, on="date", how="left")
        .sort("date")
        .with_columns(
            (pl.col("dam_mcp").shift(-1) - pl.col("dam_mcp")).alias("ddam_p1"),
            (pl.col("dam_mcp").shift(-2) - pl.col("dam_mcp")).alias("ddam_p2"),
            (pl.col("dam_mcp") - pl.col("dam_mcp").shift(1)).alias("ddam_0"),
            pl.col("dam_cong").shift(-1).alias("dam_cong_t1"),
            pl.col("rtm_cong").shift(1).alias("rtm_cong_prev"),
            (pl.col("rtm_mcp_12_24") - pl.col("rtm_mcp_00_09")).alias("rtm_pm_minus_am"),
            (pl.col("rtm_mcp") - pl.col("dam_mcp")).alias("rd_spd"),
            pl.col("date").dt.weekday().alias("dow"),
        )
    )

    print("\n=== 2. 4.7-YR IEX PHYSICAL PRICE IMPACT (ALL DAYS, n=1,725!) ===")
    # Compare day-of-week adjusted (subtract expanding/sample DOW mean of ddam_p1!)
    dow_mu = dd.group_by("dow").agg(pl.col("ddam_p1").mean().alias("dow_mu"))
    dd = dd.join(dow_mu, on="dow", how="left").with_columns((pl.col("ddam_p1") - pl.col("dow_mu")).alias("ddam_p1_exdow"))

    for label, col_flag, tgt in [
        ("RTM(t, 00-09) cong>0 -> ΔDAM(t+1 - t) [exDOW]", pl.col("rtm_cong_00_09") > 0, "ddam_p1_exdow"),
        ("RTM(t, 00-09) cong>=4 -> ΔDAM(t+1 - t) [exDOW]", pl.col("rtm_cong_00_09") >= 4, "ddam_p1_exdow"),
        ("RTM(t, 00-09) cong>0 -> RTM(12-24 - 00-09)", pl.col("rtm_cong_00_09") > 0, "rtm_pm_minus_am"),
        ("RTM(t, full)  cong>0 -> ΔDAM(t+1 - t) [exDOW]", pl.col("rtm_cong") > 0, "ddam_p1_exdow"),
        ("DAM(t, full)  cong>0 -> ΔDAM(t+1 - t) [exDOW]", pl.col("dam_cong") > 0, "ddam_p1_exdow"),
        ("DAM(t, full)  cong>=10 -> ΔDAM(t+1 - t) [exDOW]", pl.col("dam_cong") >= 10, "ddam_p1_exdow"),
        ("DAM(t+1)      cong>0 -> ΔDAM(t+1 - t) [exDOW]", pl.col("dam_cong_t1") > 0, "ddam_p1_exdow"),
        ("DAM(t+1)      cong>0 -> ΔDAM(t+2 - t) [raw]", pl.col("dam_cong_t1") > 0, "ddam_p2"),
    ]:
        yes = dd.filter(col_flag & pl.col(tgt).is_finite())[tgt].to_numpy()
        no = dd.filter((~col_flag) & pl.col(tgt).is_finite())[tgt].to_numpy()
        if len(yes) < 5:
            continue
        tstat, pval = stats.ttest_ind(yes, no, equal_var=False)
        print(f"  {label:48s} | YES n={len(yes):3d} mu={yes.mean():+6.0f} | NO n={len(no):4d} mu={no.mean():+6.0f} | diff={yes.mean()-no.mean():+6.0f} (t={tstat:+5.2f}, p={pval:.4f})")

    # Congestion persistence (autocorrelation of daily cong flag)
    d_c = (dd["dam_cong"].fill_null(0).to_numpy() > 0).astype(float)
    r_c = (dd["rtm_cong"].fill_null(0).to_numpy() > 0).astype(float)
    print(f"\n  Congestion clustering (lag-1 autocorrelation): DAM={np.corrcoef(d_c[:-1], d_c[1:])[0,1]:+.3f}, RTM={np.corrcoef(r_c[:-1], r_c[1:])[0,1]:+.3f}")
    p_d_stay = d_c[1:][d_c[:-1] == 1].mean() * 100
    p_r_stay = r_c[1:][r_c[:-1] == 1].mean() * 100
    print(f"  P(cong tomorrow | cong today): DAM={p_d_stay:.1f}% (base {d_c.mean()*100:.1f}%), RTM={p_r_stay:.1f}% (base {r_c.mean()*100:.1f}%)")

    # 3. MCX ELECDMBL Direct Backtest (2025-07 -> 2026-12, real L1 Bid/Ask!)
    print("\n=== 3. MCX ELECDMBL REAL BID/ASK CONGESTION BACKTEST (2025-07 -> 2026-12) ===")
    panel = spr.load_full_intraday_panel()
    r1 = spr.enrich_rank1(panel, dam_d).join(
        dd.select("date", "dam_cong", "rtm_cong", "rtm_cong_00_09", "dam_cong_t1", "rtm_cong_prev"),
        on="date", how="left",
    )
    def run_mcx(label: str, df_sub: pl.DataFrame, side: int, eb: str, ea: str, xb: str, xa: str, xd: str):
        pnls, dts = [], []
        lx = dt.date(1900, 1, 1)
        for r in df_sub.sort("date").iter_rows(named=True):
            if not r["in_deliv"] or r["date"] <= lx or r[xd] is None:
                continue
            vals = [r[eb], r[ea], r[xb], r[xa]]
            if not all(v is not None and np.isfinite(v) for v in vals):
                continue
            ep = r[ea] if side > 0 else r[eb]
            xp = r[xb] if side > 0 else r[xa]
            fee = spr.exact_rt_fee_rs(ep if side > 0 else xp, xp if side > 0 else ep)
            pnls.append(side * (xp - ep) * 50.0 - fee)
            dts.append(r["date"])
            lx = r[xd]
        if len(pnls) < 3:
            print(f"  {label:46s} | n={len(pnls)}")
            return
        a = np.array(pnls)
        ts = float(a.mean() / (a.std(ddof=1) / np.sqrt(len(a)) + 1e-9)) if len(a) >= 2 else 0.0
        pf = float(a[a > 0].sum() / (abs(a[a < 0].sum()) + 1e-9))
        print(f"  {label:46s} | n={len(a):3d} | Net={a.sum():+9,.0f} | Avg={a.mean():+7,.0f} | WR={(a>0).mean()*100:4.1f}% | PF={pf:4.2f} | t={ts:+5.2f}")

    # Test RTM morning cong -> SHORT 14:00->Close(t) & Close(t+1) (and inspect individual trades!)
    r_morn = r1.filter(pl.col("rtm_cong_00_09") > 0)
    run_mcx("SHORT RTM(00-09) cong>0 | 14:00->Close(t)", r_morn, -1, "t1400_b", "t1400_a", "close_b", "close_a", "date")
    run_mcx("SHORT RTM(00-09) cong>0 | 14:00->Close(t+1)", r_morn, -1, "t1400_b", "t1400_a", "p1_close_b", "p1_close_a", "d_p1")
    run_mcx("SHORT RTM(t-1) cong>0   | 14:00->Close(t+1)", r1.filter(pl.col("rtm_cong_prev") > 0), -1, "t1400_b", "t1400_a", "p1_close_b", "p1_close_a", "d_p1")
    run_mcx("LONG  DAM(t+1) cong>0   | 14:00->Close(t+1)", r1.filter(pl.col("dam_cong_t1") > 0), +1, "t1400_b", "t1400_a", "p1_close_b", "p1_close_a", "d_p1")
    run_mcx("SHORT DAM(t+1) cong>0   | 14:00->Close(t+1)", r1.filter(pl.col("dam_cong_t1") > 0), -1, "t1400_b", "t1400_a", "p1_close_b", "p1_close_a", "d_p1")
    run_mcx("SHORT DAM(t)   cong>0   | 14:00->Close(t+1)", r1.filter(pl.col("dam_cong") > 0), -1, "t1400_b", "t1400_a", "p1_close_b", "p1_close_a", "d_p1")
    run_mcx("LONG  DAM(t)   cong>=8  | 14:00->Close(t+1)", r1.filter(pl.col("dam_cong") >= 8), +1, "t1400_b", "t1400_a", "p1_close_b", "p1_close_a", "d_p1")

    # Does congestion boost or hurt Strategy 1?
    s1_all = spr.simulate_s1(r1.with_columns(pl.when(pl.col("in_deliv") & (pl.col("dam_chg_1d").abs() >= 300)).then(pl.col("dam_chg_1d")).otherwise(0.0).alias("_s")), "_s", "t1400_b", "t1400_a", "p1_close_b", "p1_close_a", "d_p1", 1400, 2330, "taker")
    dcong_map = {r["date"]: (int(r["dam_cong_t1"] or 0), int(r["rtm_cong_00_09"] or 0)) for r in dd.iter_rows(named=True)}
    y_s1 = np.array([t["net_rs"] for t in s1_all])
    hc = np.array([(dcong_map.get(t["entry_date"], (0, 0))[0] > 0) for t in s1_all])
    rc_m = np.array([(dcong_map.get(t["entry_date"], (0, 0))[1] > 0) for t in s1_all])
    print("\n  S1 (|dDAM|>=300) split by DAM(t+1) congestion:")
    print(f"    Cong=YES (n={hc.sum():2d}): Net={y_s1[hc].sum():+8,.0f} Avg={y_s1[hc].mean() if hc.sum() else 0:+7,.0f} WR={(y_s1[hc]>0).mean()*100 if hc.sum() else 0:4.1f}%")
    print(f"    Cong=NO  (n={(~hc).sum():2d}): Net={y_s1[~hc].sum():+8,.0f} Avg={y_s1[~hc].mean():+7,.0f} WR={(y_s1[~hc]>0).mean()*100:4.1f}%")
    print("  S1 (|dDAM|>=300) split by RTM(00-09) congestion:")
    print(f"    Cong=YES (n={rc_m.sum():2d}): Net={y_s1[rc_m].sum():+8,.0f} Avg={y_s1[rc_m].mean() if rc_m.sum() else 0:+7,.0f} WR={(y_s1[rc_m]>0).mean()*100 if rc_m.sum() else 0:4.1f}%")
    print(f"    Cong=NO  (n={(~rc_m).sum():2d}): Net={y_s1[~rc_m].sum():+8,.0f} Avg={y_s1[~rc_m].mean():+7,.0f} WR={(y_s1[~rc_m]>0).mean()*100:4.1f}%")

    # Monthly congestion vs deseasonalized DDR anomaly (4.7 yrs!)
    mo = (
        dd.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym"), pl.col("date").dt.month().alias("mm"))
        .group_by(["ym", "mm"])
        .agg(
            ((pl.col("dam_mcp") * pl.col("dam_mcv")).sum() / pl.col("dam_mcv").sum()).alias("ddr"),
            pl.col("dam_cong").sum().alias("dam_c"),
            pl.col("rtm_cong").sum().alias("rtm_c"),
        )
        .filter(pl.col("ym") <= "2026-11")
        .sort("ym")
    )
    rows_m = list(mo.iter_rows(named=True))
    xs_d, xs_r, ys_d = [], [], []
    for r in rows_m:
        pri = [x["ddr"] for x in rows_m if x["ym"] < r["ym"] and x["mm"] == r["mm"]]
        if pri:
            xs_d.append(r["dam_c"])
            xs_r.append(r["rtm_c"])
            ys_d.append(r["ddr"] - float(np.mean(pri)))
    print(f"\n=== 4. MONTHLY CONGESTION vs DESEASONALIZED DDR (n={len(ys_d)}) ===")
    rd, pd = stats.spearmanr(xs_d, ys_d)
    rr, pr = stats.spearmanr(xs_r, ys_d)
    print(f"  Monthly DAM cong count vs DDR_anom: rho={rd:+.3f} (p={pd:.3f})")
    print(f"  Monthly RTM cong count vs DDR_anom: rho={rr:+.3f} (p={pr:.3f})")

    # Print RTM(00-09) cong dates in MCX delivery month to see if clustered!
    print("\n  Dates of RTM(00-09) cong>0 in MCX delivery month:")
    print("   ", r_morn.filter(pl.col("in_deliv")).select("date", "rtm_cong_00_09").sort("date").to_dicts())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
