# Strategy 2v2 — Pre-10:00 IST `ΔDAM` with Morning `RTM(t, 00–09 IST)`, `prevruns` Weather & Stage 2B Residual CFM

**Status:** Verified Winner — Production Champion uses **Stage 2B (`10s-MLP + 10s-CFM Student-t df=5`)** at **`10:00 IST`** (passed strict 12-quarter walk-forward, 10,000-trial JAX sign permutation, slippage torture, and roll-jump audit).

## 🏆 Stage 2B Production Champion (`10s-MLP + 10s-CFM Student-t df=5`, `10:00 IST`)
- **Features (`53f`):** `F3` + `eve_late` + same-day morning **`RTM(t, 00:00–09:00 IST)`** (cleared `~07:45 IST`, **2h+ buffer** before `10:00 IST` entry) + **Lean4 Open-Meteo `previous-runs` archived forecasts** (strictly zero-lookahead).
- **Two-Stage Architecture (`114.9s` full 12-quarter CPU walk-forward):**
  1. **Stage 1 (Mean Predictors):** Regularized **XGBoost** + **10-seed JAX MLP** (`NN R²=+0.650, MAE ₹320.6`; `XGB+NN R²=+0.668, MAE ₹312.1, Dir 79.3%`).
  2. **Stage 2B (Low-Dim Uncertainty):** **10-seed Residual CFM** with **`Student-t (df=5)`** base distribution conditioned on `z = [y_xgb, y_nn, |y_xgb−y_nn|, vol14, d15_cap_frac]`.
- **Entry / Exit:** Moving entry from `11:45 → 10:00 IST` captures both the informed `11:30–11:50 IST` DAM auction bidding rush and overnight drift. Exit **`Close(t+1)`**, Rank 1 contract inside delivery month only, 1 lot (`50 MWh`), same-contract (`.over("ticker")`).
- **Forecast & Calibration (`2024-Q1 → 2026-Q4`, 12 untouched 3m blocks):** `R² = +0.662`, `MAE = ₹314.5`, `Dir = 78.9%`, **`2026 ex-cal res_R² = +0.424`** (Stage 1 `XGB +0.367`, `10s-MLP +0.389`, `XGB+NN +0.414` → Stage 2B `+0.424`), `CRPS = ₹228.8`, **`80%/50%` coverage = `79.6%/48.6%`**, `ρ(σ, |err|) = +0.217`.

### MCX Rank 1 Backtest (`10:00 IST → Close(t+1)`, Real L1 Bid/Ask, 10k Sign-Perm)
| Rule | n | Net ₹ | WR% | PF | t-stat | MaxDD ₹ | Pos Q | L6M ₹ | L3M ₹ | `p_sign` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`P≥0.70 (\|μ\|≥250)`** | 78 | **+₹279,872** | **67.9%** | **3.45** | **+3.44** | −₹21,442 | **6/6** | +₹187,999 | +₹85,344 | **<0.0001** |
| **`P≥0.75 (\|μ\|≥250)`** | 77 | **+₹278,931** | **67.5%** | **3.44** | **+3.43** | −₹21,442 | **6/6** | +₹187,059 | +₹84,403 | **0.0004** |
| `P≥0.85 (\|μ\|≥250)` | 56 | +₹201,912 | 69.6% | 3.47 | +3.23 | −₹21,427 | 6/6 | +₹104,400 | +₹35,374 | 0.0005 |
| `\|μ/σ\|≥0.7 (\|μ\|≥250)` | 62 | +₹218,095 | 69.4% | 3.37 | +3.40 | −₹21,427 | 6/6 | +₹117,539 | +₹45,249 | 0.0002 |
| `\|μ/σ\|≥0.8 (\|μ\|≥250)` | 54 | +₹197,074 | 68.5% | 3.41 | +3.16 | −₹21,427 | 6/6 | +₹103,385 | +₹34,359 | 0.0018 |

*Interactive daily-MTM curve:* [reports/stage2b_10seed_pnl_curve.html](../../reports/stage2b_10seed_pnl_curve.html) · *Detailed Stage 2B ablation & docs:* [reports/stage2b_iterations_10seed.md](../../reports/stage2b_iterations_10seed.md), [reports/s2v2_xgb_nn_then_cfm.md](../../reports/s2v2_xgb_nn_then_cfm.md), [reports/prevruns_weather_lift.md](../../reports/prevruns_weather_lift.md).

---

## Earlier Baseline — `11:45 IST` `XGB + Ridge` (Pre-CFM, Pre-Weather)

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
