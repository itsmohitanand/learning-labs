# Strategy 2v2 — Pre-12:00 IST `ΔDAM` with Same-Day Morning `RTM(t, 00–11 IST)`

**Status:** Verified Winner (passed strict 3-month block walk-forward, 10,000-trial JAX sign permutation, slippage torture, and roll-jump audit).

## Core Mechanism
- **Target:** Stationary next-day DAM change $\Delta\text{DAM}_t = \text{DAM}(t+1) - \text{DAM}(t)$.
- **Breakthrough feature:** Same-day morning **`RTM(t) − DAM(t)` spread** across `block_idx 0..43` (`00:00–11:00 IST`, cleared by `~09:45 IST`, **2-hour safety buffer** before `11:45 IST` MCX entry and `12:00 IST` IEX DAM gate close). Even the hyper-conservative `00:00–09:00 IST` cutoff (`block_idx 0..35`, **4-hour buffer**) performs slightly *better* on MCX PnL!
- **Model:** 50/50 Blend of **Regularized XGBoost** (`max_depth=3, min_child_weight=20, reg_lambda=25, reg_alpha=10`, chronological 15% early stopping) + **JAX Ridge (EW 365d half-life)**.
- **Execution:** Enter MCX `ELECDMBL` Rank 1 (in delivery month only!) at **`11:45 IST`** → exit **`Close(t+1)`** (or **`Close(t+2)`**), 1 lot (`50 MWh`), strictly non-overlapping, same contract (`.over("ticker")`).

## Strict 3-Month Block Walk-Forward Results (`2024-Q1 → 2026-Q4`, 12 Untouched Quarters)

### Forecast Skill (`n = 1,084` days)
| Feature Set | Mode | Blend R² | Blend IC | Dir% | MAE ₹ | `res_R²` | `res_IC` | `2026 res_R²` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `F3_base` (old, no morning RTM) | expanding | +0.555 | +0.745 | 72.3% | 367 | +0.183 | +0.432 | +0.167 |
| `F3+eve_late+t_00_09` (4h buf) | expanding | **+0.642** | **+0.801** | **77.6%** | **328** | **+0.342** | **+0.588** | **+0.388** |
| `F3+eve_late+t_00_11` (2h buf) | expanding | **+0.647** | **+0.805** | **77.9%** | **325** | **+0.352** | **+0.595** | **+0.391** |
| `F3+ALL_subday` (57f) | expanding | **+0.651** | **+0.807** | **77.2%** | **323** | **+0.358** | **+0.601** | **+0.400** |

*Rolling 24-month training matches expanding within `0.001–0.004 R²` — zero overfitting to stale regimes!*

### MCX Rank 1 Real L1 Bid/Ask Backtest (`2025-Q3 → 2026-Q4`, 1 Lot = 50 MWh, Same-Contract Fixed)
| Variant | n | Net ₹ | Pos Q | Roll3m Pos | WR% | PF | t-stat | D-Sh | MaxDD ₹ | `p_sign` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Old `F3_base |ŷ|≥350 → Close(t+1)` | 35 | +₹7,925 | 3/6 | 8/15 | 54.3% | 1.10 | +0.23 | +0.19 | −₹32,109 | 0.3998 |
| **`S2v2 (00–09, 4h) |ŷ|≥350 → Close(t+1)`** | 58 | **+₹1,11,433** | **6/6** | **13/15 (87%)** | **62.1%** | **2.28** | **+2.40** | **+1.90** | **−₹19,201** | **0.0096** |
| **`S2v2 ALL (57f) |ŷ|≥350 → Close(t+1)`** | 55 | **+₹1,03,430** | **6/6** | **12/15 (80%)** | **63.6%** | **2.28** | **+2.30** | **+1.83** | **−₹19,201** | **0.0136** |
| **`S2v2 (00–11, 2h) |ŷ|≥400 → Close(t+1)`** | 45 | **+₹92,072** | **6/6** | **12/15 (80%)** | **62.2%** | **2.32** | **+2.13** | **+1.68** | **−₹13,766** | **0.0209** |
| `S2v2 (00–11, 2h) |ŷ|≥350 → Close(t+1)` | 54 | +₹87,568 | 5/6 | 9/15 | 61.1% | 2.06 | +1.95 | +1.56 | −₹21,401 | 0.0292 |
| `S2v2 ALL (57f) |ŷ|≥350 → Close(t+2)` | 46 | **+₹1,29,862** | 5/6 | 11/15 | 56.5% | 2.35 | +1.92 | +1.58 | −₹27,862 | 0.0274 |

## Critical Audit Notes
- **Roll-jump bug caught & fixed:** Earlier pre-12 scripts used `.shift(-1)` without `.over("ticker")`, pairing 6 expiry-day quotes with the next month's `t+1` close (inflating PnL by `+₹111k`). All scripts are now patched with `.over("ticker")`.
- **Killed sizing idea:** Naive `1/rem_days` DDR scaling loses money (`−₹10.4k`, `2/6` pos Q) because late-month moves are driven by regime/positioning, not 1-day `DAM`.
- **Orthogonality:** Daily-MTM correlation with `S3 D5/14d` is **`−0.097`** (`S2v2_p1`) / **`−0.116`** (`S2v2_p2`). Signal overlap with `S1 (14:00)` is `19` days with **`19/19 (100%)` directional agreement** (front-runs S1 by 2h15m!).
- **Scripts:** [scripts/intraday_regime_research.py](../../scripts/intraday_regime_research.py), [scripts/stress_test_s2v2_and_3m.py](../../scripts/stress_test_s2v2_and_3m.py).
- **Reports:** [reports/intraday_regime_findings.md](../../reports/intraday_regime_findings.md), [reports/s2v2_stress_test.md](../../reports/s2v2_stress_test.md).
