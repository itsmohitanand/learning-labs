# Strategy 3: Beginning-of-Month (BOM) Regime Anchoring (`ELECDMBL` Rank 1)

**Status:** Research validation complete (2026-12-20). **Caution:** strong headline historical metrics (`n = 16` completed months), **5.87× larger** true intra-month daily-MTM drawdown than trade-close drawdown, and a live **−₹46,755 open MTM loss** in `2026-12` as of `2026-12-18`.

## Rules (Strictly Causal)
- **Instrument:** Front-month / Rank 1 `ELECDMBL` (MCX Base Load Electricity Futures), strictly **inside its delivery month** (`2025-08` → `2026-11`, `n = 16` completed months). Live `2026-12` is tracked separately and excluded from all backtest statistics.
- **Size:** Strictly **1 lot (50 MWh)**, cash-settled at expiry to the exact verified MCXCCL DDR:
  $$\text{DDR} = \text{round}\!\left(\frac{\sum_{d \in \text{month}} \text{DailyAvgMCP}_d \cdot \text{DailyMCV}_d}{\sum_{d \in \text{month}} \text{DailyMCV}_d}\right)$$
- **Entry timing:** First MCX trading day inside month `ym` with calendar `day >= d` (primary: `d = 1`, robustness: `d = 3, 5` plus late-month controls `d = 10, 15, 20`), at `MCX_close` (~23:30 IST).
- **Signal (`Fair_DDR` vs `MCX_close`):**
  - Known IEX DAM through `known_end = min(t + 1d, month_end)` (D-1 DAM clears ~13:00–14:00 IST on `t`). Sensitivity without D-1 DAM (`known_end = t`) is identical for `D1 / 14d`.
  - Trailing `W`-day mean `mcp_anchor` and `mcv_anchor` strictly `<= known_end` (primary: `14d`, robustness: `7d, 14d, 21d, 30d`).
  - Causal day-of-week multipliers (`dow_mcp`, `dow_mcv`): centered 7-day rolling ratio fit **strictly on prior months `< ym`**, normalized so the 7 weekday multipliers average to `1.0`.
  - `Fair_DDR = (Σ_MTD MCP·MCV + Σ_{d > known_end} (mcp_anchor·dow_mcp[d])·(mcv_anchor·dow_mcv[d])) / (Σ_MTD MCV + Σ_{d > known_end} (mcv_anchor·dow_mcv[d]))`.
  - Go `LONG` if `Fair_DDR - MCX_close >= thr`, `SHORT` if `<= -thr`, else flat.
- **Cost model:**
  - Entry friction: `0.5 × entry_day median_spread` from `data/mcx/daily_summary.parquet` (total `₹2,100` over 16 trades for `D1 / 14d`).
  - Exact MCX RT statutory + brokerage fees at actual fill prices (`₹20/order` brok, `₹2.10/lakh` MCX, `₹10/cr` SEBI, `18%` GST on brok+MCX+SEBI, `0.01%` CTT sell, `0.002%` stamp buy; total `₹1,381` over 16 trades for `D1 / 14d`).
  - Exit spread at cash-settled expiry = `0` (sensitivity exiting at expiry-day close adds exit half-spread + expiry-close basis; see below).

## True Daily-MTM Backtest Summary (`2025-08` → `2026-11`, `n = 16`, 1 Lot = 50 MWh)
Every open position is marked to daily `MCX_close` on every trading day inside the delivery month, plus the final cash-settlement leg to exact DDR.

| Variant | Trades | Total Net PnL | Ex-Sep '26 | Trade-Close Max DD | **True Daily-MTM Max DD** | Daily Sharpe | Active Sharpe | Sortino | Monthly Sharpe (95% Boot CI) | Calmar | Win Rate | PF | Worst Single Day |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`d1_14` (Primary)** | 16 | **+₹3,03,119** | +₹1,99,973 | −₹12,609 | **−₹73,955** | **+2.19** | +2.19 | +3.73 | **+2.34** `[+1.40, +4.12]` | +3.08 | 68.8% | 14.02 | −₹22,200 (`2026-09-17`) |
| `d1_21` | 16 | +₹3,03,119 | +₹1,99,973 | −₹12,609 | −₹73,955 | +2.19 | +2.19 | +3.73 | +2.34 `[+1.40, +4.12]` | +3.08 | 68.8% | 14.02 | −₹22,200 (`2026-09-17`) |
| `d3_14` | 16 | +₹2,41,819 | +₹1,78,875 | −₹22,334 | −₹73,305 | +2.05 | +2.12 | +3.33 | +2.46 `[+0.94, +4.80]` | +2.48 | 68.8% | 6.78 | −₹22,200 (`2026-09-17`) |
| `d5_14` | 16 | +₹2,10,097 | +₹1,70,204 | −₹26,272 | −₹71,831 | +1.91 | +2.05 | +3.02 | +2.66 `[+1.00, +5.48]` | +2.20 | 75.0% | 6.07 | −₹22,200 (`2026-09-17`) |
| `d5_21` | 16 | +₹1,57,699 | +₹1,17,806 | −₹41,863 | −₹80,233 | +1.43 | +1.53 | +2.19 | +1.76 `[+0.08, +4.28]` | +1.48 | 68.8% | 3.31 | −₹22,200 (`2026-09-17`) |
| `d1_14_t200` | 13 | +₹2,82,499 | +₹1,79,354 | −₹8,208 | −₹48,973 | +2.27 | +2.52 | +4.05 | +2.21 `[+1.42, +3.80]` | +4.34 | 76.9% | 25.11 | −₹22,200 (`2026-09-17`) |

- **`d1_14` Max DD window:** `2026-02-09` → `2026-03-13` (`−₹73,955` / `−₹1,479.1/MWh`), driven primarily by the `2026-03` short hitting an intra-month trough of `−₹58,674` before recovering to close at `−₹8,907`.
- **`d1_14` costs & margin:** Gross `+₹3,06,600`, Entry spread `−₹2,100`, Exact RT fees `−₹1,381`. Avg 20% margin proxy `₹44,511` (annualized ROC `511.8%` over `1.33 yrs`, **unadjusted for live `2026-12` drawdown**).
- Note: `d1_14` and `d1_21` produce identical monthly signs across all 16 completed months at `thr = 0`, though their `fair_ddr` projections differ (and diverge clearly at `thr >= 200` / `300`).

## Robustness: Entry Day × Anchor Window (`thr = 0`, Total Net PnL / Daily Sharpe / Monthly Sharpe)
The edge is sharply concentrated at the **beginning of the month** (`d >= 1, 3, 5`) and decays/inverts on mid-to-late-month control entries (`d >= 10, 15, 20`):

| Entry Rule | `7d` Anchor | `14d` Anchor | `21d` Anchor | `30d` Anchor |
|---|---:|---:|---:|---:|
| **`d >= 1` (BOM)** | +₹3,03,719 (`+2.19` / `+2.34`) | +₹3,03,119 (`+2.19` / `+2.34`) | +₹3,03,119 (`+2.19` / `+2.34`) | +₹1,03,327 (`+0.74` / `+0.66`) |
| **`d >= 3` (BOM)** | +₹1,42,623 (`+1.21` / `+1.25`) | +₹2,41,819 (`+2.05` / `+2.46`) | +₹63,026 (`+0.53` / `+0.52`) | +₹66,326 (`+0.56` / `+0.55`) |
| **`d >= 5` (BOM)** | +₹14,505 (`+0.13` / `+0.14`) | +₹2,10,097 (`+1.91` / `+2.66`) | +₹1,57,699 (`+1.43` / `+1.76`) | +₹40,704 (`+0.37` / `+0.40`) |
| `d >= 10` (Control) | −₹45,496 (`−0.47` / `−0.52`) | −₹40,596 (`−0.42` / `−0.46`) | +₹55,000 (`+0.57` / `+0.63`) | +₹1,09,098 (`+1.13` / `+1.33`) |
| `d >= 15` (Control) | −₹1,96,676 (`−2.95` / `−2.90`) | −₹44,682 (`−0.66` / `−0.51`) | +₹32,015 (`+0.47` / `+0.36`) | +₹89,812 (`+1.33` / `+1.07`) |
| `d >= 20` (Control) | −₹52,895 (`−1.08` / `−1.04`) | −₹93,493 (`−1.92` / `−2.05`) | −₹38,895 (`−0.79` / `−0.75`) | −₹69,594 (`−1.43` / `−1.42`) |

## Threshold Sweep (`|edge| >= ₹/MWh`)

| Variant | `thr >= 0` | `thr >= 100` | `thr >= 200` | `thr >= 300` |
|---|---|---|---|---|
| `D1 / 14d` | `n=16`, +₹3,03,119, D-Sh `+2.19`, DD −₹73,955 | `n=15`, +₹3,05,783, D-Sh `+2.25`, DD −₹73,955 | `n=13`, +₹2,82,499, D-Sh `+2.27`, DD −₹48,973 | `n=11`, +₹2,83,730, D-Sh `+2.53`, DD −₹41,877 |
| `D1 / 21d` | `n=16`, +₹3,03,119, D-Sh `+2.19`, DD −₹73,955 | `n=15`, +₹3,06,821, D-Sh `+2.25`, DD −₹59,750 | `n=13`, +₹2,38,557, D-Sh `+1.78`, DD −₹59,750 | `n=11`, +₹1,44,319, D-Sh `+1.45`, DD −₹48,973 |
| `D5 / 14d` | `n=16`, +₹2,10,097, D-Sh `+1.91`, DD −₹71,831 | `n=15`, +₹1,87,480, D-Sh `+1.72`, DD −₹81,608 | `n=13`, +₹1,88,151, D-Sh `+1.84`, DD −₹81,608 | `n=10`, +₹1,65,323, D-Sh `+1.77`, DD −₹68,831 |

## Execution, Timing & Exit-Mode Sensitivity (`D1 / 14d`)

| Assumption | Total Net PnL | Daily Sharpe | Max DD | Fees | Spread |
|---|---:|---:|---:|---:|---:|
| Baseline (entry-day ½ spread, DDR settle, D-1 DAM) | +₹3,03,119 | +2.19 | −₹73,955 | ₹1,381 | ₹2,100 |
| Month-median ½ spread entry (DDR settle) | +₹3,03,519 | +2.19 | −₹73,955 | ₹1,381 | ₹1,700 |
| Exit at expiry-day close (pays ½ exit spread + basis) | +₹3,05,693 | +2.26 | −₹73,980 | ₹1,382 | ₹3,275 |
| No D-1 DAM peek (`known_end = t` only) | +₹3,03,119 | +2.19 | −₹73,955 | ₹1,381 | ₹2,100 |
| No DOW adjustment (flat anchor only) | +₹3,03,119 | +2.19 | −₹73,955 | ₹1,381 | ₹2,100 |
| Zero spread friction (maker/mid entry diagnostic) | +₹3,05,219 | +2.20 | −₹73,830 | ₹1,381 | ₹0 |

Note on expiry-day basis: in 14 of 16 months `|expClose - DDR| <= ₹6/MWh`, with two notable outliers where remaining month days cleared after the last trading session (`2026-05`: `+₹21/MWh`; `2026-08`: `+₹76/MWh` over Sat–Mon Aug 29–31).

## Live `2026-12` Status (Excluded from Backtest Stats)
As of **MCX close `2026-12-18` (`₹5,993.0`, spread `₹8.0`)** and **IEX DAM through `2026-12-20` (`20/31` days, exact MTD DDR `₹5,731.7`, simple mean `₹5,773.6`, covariance bias `−₹41.9`)**:

| Rule | Entry Date | Side | MCX Close | Entry Fill | Fair DDR | Edge | Open MTM (`2026-12-18`) |
|---|---|---|---:|---:|---:|---:|---:|
| `D1 / 14d` | `2026-12-01` | SHORT | ₹5,064 | ₹5,059.0 | ₹4,507 | −557 | **−₹46,755** (`−₹935.1/MWh`) |
| `D1 / 21d` | `2026-12-01` | SHORT | ₹5,064 | ₹5,059.0 | ₹4,293 | −771 | **−₹46,755** (`−₹935.1/MWh`) |
| `D3 / 14d` | `2026-12-03` | SHORT | ₹4,981 | ₹4,977.5 | ₹4,646 | −335 | **−₹50,830** (`−₹1,016.6/MWh`) |
| `D5 / 14d` | `2026-12-07` | SHORT | ₹5,416 | ₹5,408.5 | ₹5,014 | −402 | **−₹29,283** (`−₹585.7/MWh`) |
| `D5 / 21d` | `2026-12-07` | SHORT | ₹5,416 | ₹5,408.5 | ₹4,745 | −671 | **−₹29,283** (`−₹585.7/MWh`) |

## Honest Caveats (`n = 16` Months)
1. **Small sample size:** Only 16 completed delivery months exist since `ELECDMBL` launched in July 2025. Even with a JAX 20,000-trial bootstrap CI of `[+1.40, +4.12]` on Monthly Sharpe, structural regime shifts in a young market can rapidly invalidate point estimates.
2. **Live `2026-12` stress test:** Entering short into the December 2026 regime spike immediately generates a `−₹46.8k` to `−₹50.8k` open MTM loss — demonstrating that a single wrong-way month without stops or weather conditioning can wipe out ~15–20% of the prior 16-month cumulative PnL.
3. **Trade-close DD hides true risk:** Naive trade-close drawdown (`−₹12,609` for `D1 / 14d`) understates true daily-MTM drawdown (`−₹73,955`) by **5.87×**. Margin sizing must assume 30–40%+ of notional (plus explicit drawdown buffers), not minimum SPAN+ELM (~11–12%).
4. **PnL concentration & sticky direction:** `2026-09` alone accounts for `+₹1,03,145` (**34.0%** of `D1 / 14d` total, though ex-Sep '26 still sums to `+₹1,99,973`). All 9 months `2025-08`→`2026-04` were `SHORT`, and all 7 months `2026-05`→`2026-11` were `LONG` — so a regime transition month (like `2026-12`) can be caught badly offside.
5. **No weather conditioning yet:** Pure trailing DAM anchoring lags sharp cold-snap/heatwave regime transitions. Pairing BOM anchoring with weather-forecast anomalies (WeatherNext 3 / CFSv2) or stop/risk-scaling rules is a natural next research step.

## Artifacts
- Backtest & tearsheet generator: [scripts/generate_strategy3_html.py](../../scripts/generate_strategy3_html.py)
- Interactive dark-mode HTML report: [reports/strategy3_tearsheet.html](../../reports/strategy3_tearsheet.html)
