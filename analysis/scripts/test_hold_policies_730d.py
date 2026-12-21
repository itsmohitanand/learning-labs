"""Compare SKIP vs EXTEND vs v2 hold policies on EW 730d DeltaDAM_RawCFM_v1 OOF predictions.

Policies checked each morning at 10:00 IST while holding (signal = |μ|·P(win) ≥ K):
  - SKIP:   always exit at Close(t+1), skip all signals while holding.
  - EXTEND: if strong agree (s == side), extend exit to d_p1; else exit at scheduled close.
  - v2:     if strong agree (s == side), extend exit to d_p1;
            if strong disagree (s == -side), exit now at 10:00 touch (no flip same day);
            else exit at scheduled close.

Uses real L1 Bid/Ask, exact MCX/statutory fees, true daily-MTM, and exact DDR settlement
on expiry days. Asserts SKIP matches prod.quant.backtest.run_backtest to ₹0.

Usage:
  .venv/bin/python -m analysis.scripts.test_hold_policies_730d
"""

from __future__ import annotations

import numpy as np
import polars as pl

from prod.quant.backtest import jax_sign_perm_pvalue, run_backtest
from prod.quant.composite import DeltaDAMConfig
from prod.quant.strategy import MorningPulseConfig, MorningPulseStrategy
from prod.quant.walkforward import run_stage2_oof
from prod.tech.config import IEX_DIR, MCX_CACHE_DIR, TICK_DIR
from prod.tech.costs import CONTRACT, exact_leg_fees_rs
from prod.tech.data_feeds import compute_monthly_ddr_map, load_mcx_rank1_panel

LOT_MWH = CONTRACT.lot_mwh
QTRS = ["2025-Q3", "2025-Q4", "2026-Q1", "2026-Q2", "2026-Q3", "2026-Q4"]


def _ok(*vals: object) -> bool:
    return all(v is not None and np.isfinite(v) for v in vals)


def simulate_policy(
    panel: pl.DataFrame,
    pred: pl.DataFrame,
    ddr_map: dict[tuple[int, int], float],
    *,
    threshold: float = 190.0,
    extend: bool = False,
    exit_on_disagree: bool = False,
    skip_first_td: bool = False,
) -> dict[str, object]:
    """Simulate SKIP / EXTEND / v2 with exact fees, daily-MTM, and DDR expiry settlement."""
    tdates = sorted(panel["date"].unique().to_list())
    q = {(r["ticker"], r["date"]): r for r in panel.iter_rows(named=True)}
    deliv = {r["date"]: r for r in panel.filter(pl.col("in_deliv")).iter_rows(named=True)}
    pm = {r["date"]: (float(r["mu"]), float(r["p_win"])) for r in pred.iter_rows(named=True)}

    first_deliv_td: set[object] = set()
    if skip_first_td:
        seen_ym: set[tuple[int, int]] = set()
        for r in panel.filter(pl.col("in_deliv")).sort("date").iter_rows(named=True):
            ym = (r["expiry"].year, r["expiry"].month)
            if ym not in seen_ym:
                seen_ym.add(ym)
                first_deliv_td.add(r["date"])

    def sig(d: object) -> int:
        if d not in pm:
            return 0
        mu, pw = pm[d]
        return int(np.sign(mu)) if abs(mu) * pw >= threshold else 0

    def close_quotes(ticker: str, d: object) -> tuple[float, float] | None:
        if d is None or (ticker, d) not in q:
            return None
        r = q[(ticker, d)]
        if _ok(r["cb"], r["ca"]):
            return float(r["cb"]), float(r["ca"])
        if r["expiry"] is not None and d == r["expiry"]:
            ddr = ddr_map.get((r["expiry"].year, r["expiry"].month))
            if ddr is not None:
                return float(ddr), float(ddr)
        return None

    daily: dict[object, float] = {d: 0.0 for d in tdates}
    trades: list[dict[str, object]] = []
    pos: dict[str, object] | None = None

    def close_pos(p: dict[str, object], d: object, x_px: float, reason: str) -> None:
        e_fee, x_fee = exact_leg_fees_rs(float(p["entry_px"]), x_px, int(p["side"]))
        daily[d] += int(p["side"]) * (x_px - float(p["mark"])) * LOT_MWH - x_fee
        net = int(p["side"]) * (x_px - float(p["entry_px"])) * LOT_MWH - (e_fee + x_fee)
        trades.append({
            "entry_date": p["entry_date"],
            "exit_date": d,
            "qtr": f"{p['entry_date'].year}-Q{(p['entry_date'].month - 1) // 3 + 1}",
            "side": int(p["side"]),
            "net_rs": float(net),
            "reason": reason,
        })

    for d in tdates:
        s = sig(d)
        no_entry = False

        if pos is not None and d > pos["entry_date"]:
            if exit_on_disagree and s == -int(pos["side"]):
                r = q.get((pos["ticker"], d))
                if r is not None and _ok(r["b10"], r["a10"]):
                    x_px = float(r["b10"] if int(pos["side"]) > 0 else r["a10"])
                    close_pos(pos, d, x_px, "disagree@10:00")
                    pos = None
                    no_entry = True
            elif extend and s == int(pos["side"]):
                r = q.get((pos["ticker"], d))
                if r is not None and close_quotes(str(pos["ticker"]), r["d_p1"]) is not None:
                    pos["exit_date"] = r["d_p1"]

        if pos is None and s != 0 and not no_entry and d not in first_deliv_td:
            r = deliv.get(d)
            if r is not None and _ok(r["b10"], r["a10"]) and close_quotes(str(r["ticker"]), r["d_p1"]) is not None:
                e_px = float(r["a10"] if s > 0 else r["b10"])
                e_fee, _ = exact_leg_fees_rs(e_px, e_px, s)
                daily[d] -= e_fee
                pos = {
                    "ticker": str(r["ticker"]),
                    "side": s,
                    "entry_date": d,
                    "exit_date": r["d_p1"],
                    "entry_px": e_px,
                    "mark": e_px,
                }

        if pos is not None:
            if d >= pos["exit_date"]:
                cq = close_quotes(str(pos["ticker"]), d)
                if cq is not None:
                    x_px = cq[0] if int(pos["side"]) > 0 else cq[1]
                    close_pos(pos, d, x_px, "scheduled_close")
                    pos = None
            if pos is not None:
                cq = close_quotes(str(pos["ticker"]), d)
                if cq is not None:
                    m = 0.5 * (cq[0] + cq[1])
                    daily[d] += int(pos["side"]) * (m - float(pos["mark"])) * LOT_MWH
                    pos["mark"] = m

    pnls = np.array([t["net_rs"] for t in trades], dtype=float)
    dv = np.array([daily[d] for d in tdates], dtype=float)
    cum = np.cumsum(dv)
    maxdd = float(np.min(cum - np.maximum.accumulate(cum))) if dv.size else 0.0
    sd = float(np.std(dv, ddof=1)) if dv.size > 1 else 0.0
    dsh = float(np.mean(dv) / sd * np.sqrt(252.0)) if sd > 0 else 0.0
    gp = float(pnls[pnls > 0].sum()) if pnls.size else 0.0
    gl = float(-pnls[pnls <= 0].sum()) if pnls.size else 0.0
    pf = gp / gl if gl > 0 else float("inf")
    q_map = {qtr: 0.0 for qtr in QTRS}
    for t in trades:
        if t["qtr"] in q_map:
            q_map[str(t["qtr"])] += float(t["net_rs"])
    pos_q = sum(1 for v in q_map.values() if v > 0)
    return {
        "n": len(trades),
        "net": float(pnls.sum()),
        "dsh": round(dsh, 2),
        "maxdd": round(maxdd, 0),
        "wr": round(float((pnls > 0).mean() * 100.0), 1) if pnls.size else 0.0,
        "pf": round(pf, 2),
        "pos_q": pos_q,
        "p_sign": round(jax_sign_perm_pvalue(pnls), 4) if pnls.size else 1.0,
        "early_exits": sum(1 for t in trades if t["reason"] == "disagree@10:00"),
    }


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--freq", default="monthly", choices=["quarterly", "monthly"])
    args = ap.parse_args()

    cfg = DeltaDAMConfig()
    assert cfg.ew_half_life_days == 730.0, f"Expected 730.0, got {cfg.ew_half_life_days}"
    s1 = pl.read_parquet(MCX_CACHE_DIR / f"stage1_oof_{args.freq}.parquet").sort("date")
    s2 = run_stage2_oof(s1, cfg, freq=args.freq)
    S_raw = s2["S_raw"]
    pred = pl.DataFrame({
        "date": s2["dates"],
        "mu": S_raw.mean(axis=1),
        "sd": S_raw.std(axis=1),
        "p_win": np.maximum((S_raw > 0.0).mean(axis=1), 1.0 - (S_raw > 0.0).mean(axis=1)),
    })

    panel = load_mcx_rank1_panel(TICK_DIR)
    ddr_map = compute_monthly_ddr_map(pl.read_parquet(IEX_DIR / "dam_daily.parquet"))

    # Exact parity check against prod.quant.backtest.run_backtest
    ref = run_backtest(panel, pred, MorningPulseStrategy(MorningPulseConfig(threshold=190.0)), ddr_map=ddr_map)
    chk = simulate_policy(panel, pred, ddr_map, threshold=190.0, extend=False, exit_on_disagree=False)
    assert chk["n"] == ref["n_trades"] and abs(chk["net"] - ref["net_rs"]) < 1.0, (chk, ref)
    print(f"[{args.freq}] Parity check PASSED: SKIP matches prod.quant.backtest exactly (n={chk['n']}, net=₹{chk['net']:,.0f}, D-Sh={chk['dsh']:+.2f})\n")

    print("| Threshold | Policy | n | Early@10 | Net ₹ | D-Sh | MaxDD (MTM) | WR% | PF | Q+ | p_sign |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for thr in (190.0, 170.0):
        for name, ext, ex_dis, sk1 in [
            ("SKIP", False, False, False),
            ("EXTEND", True, False, False),
            ("v2 (keep + exit@10)", True, True, False),
            ("SKIP + Skip1stTD", False, False, True),
            ("v2 + Skip1stTD", True, True, True),
        ]:
            r = simulate_policy(
                panel, pred, ddr_map,
                threshold=thr, extend=ext, exit_on_disagree=ex_dis, skip_first_td=sk1,
            )
            print(
                f"| ≥{thr:.0f} | {name} | {r['n']} | {r['early_exits']} | ₹{r['net']:,.0f} | "
                f"{r['dsh']:+.2f} | ₹{r['maxdd']:,.0f} | {r['wr']:.1f}% | {r['pf']:.2f} | "
                f"{r['pos_q']}/6 | {r['p_sign']:.4f} |"
            )


if __name__ == "__main__":
    main()
