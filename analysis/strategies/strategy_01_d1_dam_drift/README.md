# Strategy 1: D-1 IEX DAM Post-Announcement Drift (`ELECDMBL` Rank 1)

**Status:** Archived baseline (saved 2026-12-20). Likely to decay as more participants automate against the ~13:00–14:00 IST IEX DAM clear.

## Rules
- **Instrument:** Front-month / Rank 1 `ELECDMBL` (MCX Base Load Electricity Futures), **only during its delivery month**.
- **Size:** 1 lot (50 MWh), max 1 open position at a time.
- **Entry:** ~14:00 IST on trading day `t` (after IEX publishes `DAM_MCP(t+1)`).
- **Signal:**
  - `dam_taker`: Go `sign(Δ1d)` if `|DAM_MCP(t+1) − DAM_MCP(t)| ≥ ₹300/MWh`.
  - `combo_taker` / `combo_maker`: Same plus `sign(Δ1d) == sign(close[t−1] − close[t−2])` (orthogonal: `r = +0.016`).
- **Exit:** End of next trading day `Close(t+1)` (~21:00–23:30 IST; ~1.4-day hold).

## Strict 1-Lot Non-Overlapping Backtest (2025-07-10 → 2026-12-18)
Real L1 Bid/Ask fills + exact MCX fees (`₹20/order` brok, `₹2.10/lakh` MCX, SEBI, 18% GST, 0.01% CTT sell, 0.002% stamp buy):

| Variant | Trades | Total Net PnL | Max DD | Sharpe | Calmar | Win Rate | PF |
|---|---:|---:|---:|---:|---:|---:|---:|
| `combo_taker` | 45 | +₹1,14,160 | −₹13,160 | +2.40 | +6.32 | 66.7% | 3.33 |
| `combo_maker` | 45 | +₹1,26,759 | −₹12,735 | +2.66 | +7.26 | 66.7% | 3.80 |
| `dam_taker` | 85 | +₹1,64,250 | −₹17,684 | +2.36 | +6.77 | 62.4% | 2.28 |

## Artifacts
- Backtest script: [scripts/backtest_momentum_and_combo.py](../../scripts/backtest_momentum_and_combo.py)
- Tearsheet generator: [scripts/generate_backtest_html.py](../../scripts/generate_backtest_html.py)
- Interactive HTML report: [reports/backtest_tearsheet.html](../../reports/backtest_tearsheet.html)
