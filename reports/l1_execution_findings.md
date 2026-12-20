# L1 Order Book Microstructure & Passive Execution Study — MCX `ELECDMBL`

**Script:** [scripts/l1_execution_study.py](../scripts/l1_execution_study.py) (Polars + NumPy + JAX `float64`, zero pandas, zero external network calls, 2.5s runtime).  
**Sample:** All 373 `TickData/` daily zips (`2025-07-10` → `2026-12-18`), Rank 1 (front-month) `ELECDMBL`.

---

## Executive Summary

1. **Standalone L1 microstructure alpha is REAL statistically, DEAD economically at short horizons.**
   - Cont–Kukanov–Stoikov `OFI` (`1m`–`5m`) and Lee–Ready signed trade flow (`STF`) achieve strong, regime-stable Spearman ICs (`+0.11` to `+0.16` at `1m`–`5m`, decaying to `+0.03` at `4h`).
   - **Yet EVERY standalone L1 signal loses money net of real bid-ask spreads and fees (`₹1.804/MWh` RT fee).** Unconditional taker net PnL is **`−₹4.80` to `−₹7.37/MWh`** across all features and horizons (non-overlapping `t = −165` to `−2.5`). Even idealized **zero-spread mid-to-mid** maker PnL is negative unconditionally (`−₹0.04` to `−₹2.24/MWh`).
   - Passive limit entry on top-decile L1 signals (`|sig| >= p90`) gets crushed by **adverse selection** (`−₹1.76` to `−₹5.68/MWh` at `+5m` post-fill), yielding `−₹5.01` to `−₹11.34/MWh` net.
2. **Where L1 data actually adds value:**
   - **Volatility / liquidity regime sizing:** Absolute `spread` predicts future `|Δmid|` with Spearman IC **`+0.27` (1m) → `+0.31` (5m) → `+0.29` (15m) → `+0.25` (60m) → `+0.24` (4h)**; `|OFI_5m|` and `|STF_5m|` hit **`+0.20` to `+0.24`**.
   - **Execution optimization for Strategy 1 (`14:00 IST` D-1 DAM `|Δ1d| ≥ ₹300`):** Exact baseline reproduced (**`n=85`, `+₹1,64,250`, `DD −₹17,684`, `Sharpe +2.36`**). Passive waiting at best bid/ask for 30m actually **loses `−₹300`** due to severe winner's curse (missed runaway trades earn **`+₹3,586/lot`** vs **`+₹1,063/lot`** on filled trades at 60m).
   - **Winning execution rule:** **Pennying `+1 tick inside` (`spread ≥ ₹2`) with a short `15m` timeout** (`Penny +1t Strict 15m`) captures **68% of the theoretical mid-entry ceiling** (**`+₹6,700`**, **`+₹1.58/MWh`**, paired **`t = +2.63`**), raising Strategy 1 from **`+₹1,64,250` → `+₹1,70,950`** (`Sharpe +2.36 → +2.47`, `MaxDD −₹17,684 → −₹17,284`, `PF 2.28 → 2.37`). In **2026** (wider spread regime, `n=66`), it saves **`+₹2.02/MWh` (`+₹6,650`)**; in 2025 (`₹2` spread), it breaks even (`+₹50`).

---

## Data Audit & Causal Feature Design

| Metric | Value |
|---|---:|
| Zip archives scanned | 373 (`2025-07-10` → `2026-12-18`) |
| Rank 1 raw ticks | 588,414 |
| Valid L1 quote ticks (`Bid>0, Ask≥Bid, Qty>0`) | 582,341 (**98.97%**) |
| Trade ticks (`LTQ > 0`) | 203,829 |
| Anomalies (`crossed` / `locked` / `zero_qty`) | `0` / `1` / `0` |
| Active 1-min bars (`09:05–23:25 IST`) | 95,994 |
| Raw valid-tick spread (mean / med / p75 / p90) | `₹8.15` / `₹5.00` / `₹11.00` / `₹19.00`/MWh |

**Causal microstructure notes:**
- **Exact mathematical identity verified:** `max|micro_dev / spread − 0.5 × OBI| = 4.52e-13`. Because `micro_dev = 0.5 × spread × OBI`, `microprice − mid` is simply **spread-weighted OBI** (which amplifies tail exposure to wide-spread ticks!).
- **Post-trade book bias avoided:** Raw trade rows (`LTQ > 0`) in GFDL ticks already show the *post-trade* L1 snapshot. Lee–Ready signed trade flow therefore compares `LTP` against the **strictly previous valid quote `mid`** (tick-rule `sign(ΔLTP)` fallback on ties).
- **OFI (Cont–Kukanov–Stoikov 2014):** `e_b − e_a` computed across consecutive valid L1 ticks per contract day, rolled causally over `[t − W, t]` for `W ∈ {1m, 5m, 15m, 60m}` via prefix sums + `searchsorted`.

---

## Test A — Standalone L1 Alpha Viability (1-min Bar Grid)

### Horizon Move vs Actual Round-Trip Friction
| Horizon | `n_bars` | `n_nonov` | med `\|Δmid\|` | mean `\|Δmid\|` | p90 `\|Δmid\|` | med Spread | RT Cost* |
|---|---:|---:|---:|---:|---:|---:|---:|
| `1m` | 48,398 | 48,398 | ₹1.00 | ₹3.03 | ₹7.50 | ₹3.00 | **₹9.80** |
| `5m` | 61,037 | 12,207 | ₹3.00 | ₹6.45 | ₹16.00 | ₹3.00 | **₹9.80** |
| `15m` | 77,285 | 5,152 | ₹5.00 | ₹9.97 | ₹24.00 | ₹3.00 | **₹8.80** |
| `60m` | 81,898 | 1,364 | ₹9.50 | ₹18.47 | ₹45.00 | ₹3.00 | **₹8.80** |
| `4h` | 70,098 | 292 | ₹18.50 | ₹34.76 | ₹85.00 | ₹3.00 | **₹8.80** |

*\*`RT Cost = median(entry_spread + exit_spread) + ₹1.804/MWh`. Active 1-min bar median spread (`₹3.00`) is tighter than raw tick-weighted median (`₹5.00`) because quieter/wider-spread hours generate fewer active bars or higher quote-update churn.*

### Full-Sample Feature IC & Net PnL (`₹/MWh`, `FEE_RT = ₹1.804/MWh`)

#### Horizon = `1m` (`n = 48,398`)
| Feature | Spear IC | Pears IC | Hit% | MidG (₹) | MkNet* (₹) | TkNet (₹) | `t_no`† | Top10% Mid | Top10% Tk |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `micro_dev` | +0.1094 | +0.0388 | 45.7 | +0.30 | −1.50 | −6.36 | −143.78 | +0.97 | −15.19 |
| `obi` | +0.1196 | +0.0357 | 45.7 | +0.30 | −1.50 | −6.36 | −143.78 | +0.68 | −5.50 |
| `ofi_1m` | **+0.1589** | **+0.1022** | 44.2 | +0.72 | −1.08 | −6.61 | −143.19 | +1.50 | −6.16 |
| `ofi_5m` | +0.1358 | +0.0786 | 43.5 | +0.57 | −1.24 | −6.71 | −148.94 | +0.92 | −6.84 |
| `ofi_15m` | +0.1009 | +0.0613 | 42.2 | +0.44 | −1.37 | −6.81 | −152.87 | +0.73 | −6.71 |
| `ofi_60m` | +0.0621 | +0.0380 | 40.8 | +0.29 | −1.51 | −6.94 | −158.06 | +0.35 | −6.95 |
| `stf_5m` | +0.1237 | +0.0669 | 43.8 | +0.55 | −1.26 | −6.72 | −150.66 | +0.60 | −7.68 |
| `stf_15m` | +0.0887 | +0.0482 | 42.2 | +0.42 | −1.39 | −6.84 | −153.84 | +0.53 | −7.40 |
| `doi_15m` | −0.0229 | −0.0130 | 37.8 | −0.08 | −1.89 | −7.37 | −159.60 | −0.43 | −7.85 |

#### Horizon = `5m` (`n = 61,037`)
| Feature | Spear IC | Pears IC | Hit% | MidG (₹) | MkNet* (₹) | TkNet (₹) | `t_no`† | Top10% Mid | Top10% Tk |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `micro_dev` | +0.0312 | +0.0249 | 48.2 | +0.21 | −1.60 | −6.28 | −81.79 | +0.92 | −12.89 |
| `obi` | +0.0335 | +0.0110 | 48.2 | +0.21 | −1.60 | −6.28 | −81.79 | +0.59 | −5.33 |
| `ofi_1m` | **+0.1391** | **+0.0933** | 50.5 | +1.29 | −0.51 | −5.75 | −73.82 | +2.61 | −4.73 |
| `ofi_5m` | +0.1185 | +0.0707 | 50.0 | +1.14 | −0.66 | −5.86 | −77.36 | +1.33 | −6.16 |
| `ofi_15m` | +0.0909 | +0.0589 | 48.9 | +0.97 | −0.83 | −6.02 | −80.88 | +1.23 | −5.96 |
| `stf_5m` | +0.1064 | +0.0704 | 49.7 | +1.02 | −0.78 | −5.97 | −80.23 | +1.36 | −6.43 |
| `stf_15m` | +0.0827 | +0.0500 | 48.5 | +0.92 | −0.88 | −6.07 | −82.47 | +1.05 | −6.54 |
| `doi_15m` | −0.0320 | −0.0207 | 44.0 | −0.23 | −2.03 | −7.23 | −88.67 | −0.82 | −7.89 |

#### Horizon = `15m` (`n = 77,285`) & `60m` (`n = 81,898`) & `4h` (`n = 70,098`) — Key Features
| Horizon | Feature | Spear IC | Pears IC | Hit% | MidG (₹) | MkNet* (₹) | TkNet (₹) | `t_no`† | Top10% Mid | Top10% Tk |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `15m` | `obi` | +0.0088 | +0.0009 | 48.8 | +0.06 | −1.74 | −6.27 | −44.22 | +0.51 | −5.24 |
| `15m` | `ofi_1m` | +0.0975 | +0.0689 | 51.3 | +1.42 | −0.39 | −5.40 | −39.20 | +3.07 | −4.22 |
| `15m` | `ofi_5m` | +0.0813 | +0.0613 | 50.8 | +1.43 | −0.37 | −5.36 | −38.30 | +1.72 | −5.65 |
| `15m` | `ofi_15m` | +0.0618 | +0.0604 | 50.1 | +1.43 | −0.37 | −5.33 | −39.79 | +1.76 | −5.45 |
| `15m` | `stf_5m` | +0.0710 | +0.0564 | 50.2 | +1.24 | −0.56 | −5.53 | −40.05 | +1.89 | −5.79 |
| `15m` | `doi_15m` | −0.0310 | −0.0292 | 46.6 | −0.44 | −2.24 | −7.23 | −44.23 | −1.79 | −8.79 |
| `60m` | `obi` | +0.0024 | −0.0001 | 49.3 | +0.07 | −1.74 | −6.10 | −14.03 | +0.83 | −4.74 |
| `60m` | `ofi_1m` | +0.0574 | +0.0491 | 51.1 | +1.70 | −0.11 | −4.90 | −12.72 | +3.72 | −3.15 |
| `60m` | `ofi_5m` | +0.0517 | +0.0530 | 50.8 | +1.71 | −0.09 | −4.87 | −12.44 | +2.91 | −4.16 |
| `60m` | `ofi_15m` | +0.0358 | +0.0542 | 49.9 | +1.74 | −0.06 | −4.82 | −11.44 | +4.12 | −2.74 |
| `60m` | `ofi_norm_15m` | +0.0337 | +0.0571 | 49.9 | +1.74 | −0.06 | −4.82 | −11.44 | **+4.40** | −3.74 |
| `60m` | `stf_15m` | +0.0339 | +0.0460 | 49.6 | +1.76 | −0.04 | −4.80 | −12.52 | +3.16 | −3.95 |
| `4h` | `ofi_1m` | +0.0332 | +0.0195 | 50.7 | +1.28 | −0.53 | −5.12 | −3.67 | +2.61 | −4.04 |
| `4h` | `stf_5m` | +0.0330 | +0.0269 | 50.5 | +1.29 | −0.51 | −5.07 | −3.85 | +4.29 | −2.77 |
| `4h` | `stf_15m` | +0.0316 | +0.0258 | 50.4 | +1.38 | −0.42 | −4.98 | −2.74 | +4.03 | −2.88 |

*\*`MkNet` = idealized mid-to-mid minus ₹1.804/MWh fee (theoretical zero-spread ceiling).*  
*†`t_no` = t-stat of real taker net PnL on strictly non-overlapping `h`-spaced observations.*

**Why `Top10% Tk` of `micro_dev` is `−₹15.19/MWh` at `1m`:** Because `micro_dev = 0.5 × spread × OBI`, extreme `|micro_dev|` mechanically selects the widest-spread snapshots!

### Regime Stability (`2025` vs `2026-H1` vs `2026-H2`)
- **Signal ICs hold across all 3 regimes:** e.g. `ofi_5m` at `5m` stays `+0.1384` (2025, `₹2` med spread) → `+0.1372` (`2026-H1`, `₹4`) → `+0.0990` (`2026-H2`, `₹4`).
- **Taker friction doubled with spreads:** `ofi_5m` `5m` `TkNet` worsened from `−₹3.57` (2025) → `−₹6.17` (`2026-H1`) → `−₹7.17` (`2026-H2`).
- Only one tiny idealized mid-to-mid pocket cleared `₹1.804` fee unconditionally: `60m` `ofi_5m` in `2026-H2` (`+₹0.21`) and `stf_15m` in `2026-H1`/`H2` (`+₹0.50` / `+₹0.10`), **still losing `−₹4.61` to `−₹6.13/MWh` as a taker**.

### Realistic Passive-Entry + Taker-Exit Check (Top 10% `|sig|`, Non-Overlapping, No Chase)
Waiting up to `min(h/2, 5m)` at best bid/ask (strict print-through or opposing quote touch; skip if unfilled), exiting taker at `+h`:

| Horizon | Feature | `n_sig` | Fill% | AdvSel `5m` (₹) | `Net_MkEn` (₹) | `Net_TkAll` (₹) | `t_MkEn` |
|---|---|---:|---:|---:|---:|---:|---:|
| `1m` | `ofi_1m` | 3,772 | 11.5 | −1.76 | −7.01 | −6.01 | −13.06 |
| `5m` | `obi` | 5,180 | 16.7 | −5.40 | −9.58 | −5.23 | −20.27 |
| `5m` | `ofi_1m` | 3,381 | 28.3 | −2.38 | −7.36 | −4.61 | −13.00 |
| `15m` | `ofi_1m` | 3,018 | 33.9 | −2.85 | −6.21 | −4.31 | −7.55 |
| `60m` | `ofi_1m` | 1,853 | 30.7 | −2.95 | −5.01 | −3.65 | −2.62 |
| `60m` | `ofi_5m` | 1,219 | 43.0 | −4.03 | −7.98 | −4.98 | −4.01 |

**Key takeaway:** On standalone short-horizon signals, passive entry actually **performs *worse* than taking** because you only get filled when the signal *fails* immediately!

### Volatility / Regime Prediction Check (Spearman IC vs Future `|Δmid|`)
| Feature | `1m` | `5m` | `15m` | `60m` | `4h` |
|---|---:|---:|---:|---:|---:|
| `spread` (absolute) | **+0.2709** | **+0.3094** | **+0.2935** | **+0.2475** | **+0.2398** |
| `spread_rel_60m` | −0.0007 | −0.0379 | −0.0782 | −0.1208 | −0.1458 |
| `\|ofi_5m\|` | +0.2005 | +0.2398 | +0.2180 | +0.1765 | +0.1279 |
| `\|ofi_15m\|` | +0.1742 | +0.2277 | +0.2231 | +0.1881 | +0.1396 |
| `\|stf_5m\|` | +0.2077 | +0.2361 | +0.2142 | +0.1715 | +0.1171 |
| `\|stf_15m\|` | +0.1923 | +0.2340 | +0.2214 | +0.1837 | +0.1297 |
| `\|doi_60m\|` | +0.1047 | +0.1447 | +0.1549 | +0.1515 | +0.1161 |

*Note:* Absolute `spread` flags high-volatility regimes, whereas a *temporary* spike in `spread_rel_60m` marks quiet liquidity lulls (negative IC at `15m`–`4h`).

---

## Test B — Passive Limit Execution for Strategy 1 (`14:00 IST` D-1 DAM `|Δ1d| ≥ ₹300`)

**Matched Baseline:** `n = 85` non-overlapping 1-lot (`50 MWh`) trades, Rank 1 in delivery month, `2025-07-10` → `2026-12-18`, exact MCX RT fee formula. Two additional days had quotes only in `14:30–15:30` (excluded for exact baseline parity).
- **14:00 Entry state:** spread mean **`₹4.65`**, med **`₹3.00`**, p90 **`₹7.60`**, max **`₹25.0`** (`LONG n=43`: med `₹4.0`, mean `₹5.44`; `SHORT n=42`: med `₹3.0`, mean `₹3.83`).
- **Baseline diagnostic correlation with trade gross PnL:** `corr(side·OBI, gross) = +0.146`, `corr(side·micro_dev, gross) = +0.158`, `corr(side·OFI_5m, gross) = −0.071`.
- **Total theoretical entry half-spread prize:** **`₹9,875`** (`+₹2.32/MWh`, `+₹116/trade`) vs **`₹1,64,250`** total directional PnL.

### 1. Passive Limit Entry Simulation (Exit Fixed at `t+1` Close Taker)
| Variant | Fill% | Med TTF (m) | Sav Filled (₹) | Sav Missed (₹) | Sav All (₹) | `t_sav` | Net PnL (₹) | ΔPnL (₹) | Max DD (₹) | Sharpe | WR% | PF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive `14:00` Taker (base) | 0.0 | — | — | 0.00 | 0.00 | 0.00 | **+164,250** | 0 | **−17,684** | +2.36 | 62.4 | 2.28 |
| Ideal `14:00` Mid-Entry (ceiling) | 100.0 | 0.0 | +2.32 | — | +2.32 | +8.78 | +174,125 | +9,875 | −17,109 | +2.50 | 62.4 | 2.39 |
| Passive Strict `15m` | 42.4 | 3.4 | +5.47 | −2.22 | +1.04 | +1.43 | +168,650 | +4,400 | −17,184 | +2.43 | 62.4 | 2.35 |
| Passive Queue `15m` | 47.1 | 3.4 | +5.15 | −2.40 | +1.15 | +1.59 | +169,150 | +4,900 | −17,184 | +2.44 | 63.5 | 2.36 |
| Passive Touch `15m` *(optimistic)* | 60.0 | 2.2 | +4.75 | −2.65 | +1.79 | +2.51 | +171,850 | +7,600 | −17,184 | +2.48 | 63.5 | 2.39 |
| Passive Strict `30m` | 55.3 | 4.7 | +4.94 | −6.26 | **−0.07** | −0.06 | +163,950 | **−300** | −17,334 | +2.39 | 62.4 | 2.32 |
| Passive Queue `30m` | 57.6 | 4.7 | +4.84 | −6.50 | +0.04 | +0.03 | +164,400 | +150 | −17,334 | +2.39 | 63.5 | 2.33 |
| Passive Touch `30m` *(optimistic)* | 72.9 | 3.0 | +4.52 | −8.87 | +0.89 | +0.75 | +168,050 | +3,800 | −17,334 | +2.44 | 63.5 | 2.37 |
| Passive Strict `60m` | 64.7 | 6.8 | +4.60 | −7.23 | +0.42 | +0.39 | +166,050 | +1,800 | −17,584 | +2.41 | 62.4 | 2.35 |
| Passive Queue `60m` | 67.1 | 5.7 | +4.53 | −7.57 | +0.54 | +0.50 | +166,550 | +2,300 | −17,584 | +2.42 | 63.5 | 2.35 |
| Passive Touch `60m` *(optimistic)* | 80.0 | 4.3 | +4.37 | −10.35 | +1.42 | +1.33 | +170,300 | +6,050 | −17,584 | +2.47 | 63.5 | 2.39 |
| **Penny `+1t` Strict `15m`** | **61.2** | **1.9** | **+3.90** | **−2.09** | **+1.58** | **+2.63** | **+170,950** | **+6,700** | **−17,284** | **+2.47** | **62.4** | **2.37** |
| Penny `+1t` Strict `30m` | 72.9 | 2.8 | +3.66 | −5.74 | +1.12 | +1.49 | +169,000 | +4,750 | −17,484 | +2.45 | 62.4 | 2.36 |
| Penny `+1t` Strict `60m` | 81.2 | 3.4 | +3.48 | −7.50 | +1.41 | +1.91 | +170,250 | +6,000 | −17,784 | +2.46 | 62.4 | 2.38 |
| Mid-Peg Strict `30m` | 77.6 | 1.7 | +2.68 | −5.00 | +0.96 | +1.88 | +168,350 | +4,100 | −17,684 | +2.43 | 62.4 | 2.35 |
| Mid-Peg Strict `60m` | 84.7 | 2.1 | +2.58 | −8.23 | +0.93 | +1.48 | +168,200 | +3,950 | −17,984 | +2.42 | 62.4 | 2.35 |

**Fill-rule validation (`60m` window):**
- `Strict`: 37 print-through, 18 opposing-quote, 30 timeout fallback (**64.7%** filled).
- `Queue`: 31 print-through, 15 queue-cleared, 11 opposing-quote, 28 timeout fallback (**67.1%** filled — closely validates `Strict`!).
- `Touch` *(over-optimistic)*: 49 exact-touch, 18 print-through, 1 opposing-quote, 17 timeout fallback (**80.0%** filled — inflates savings by `+₹4,250`!).

### 2. Adverse Selection & Winner's Curse (Strict Passive Limit Entry)
*Reference — Naive `14:00` mid drift (ALL `n=85`): `+5m = −₹0.72`, `+15m = −₹0.56`, `+60m = +₹2.06/MWh`.*

| Variant | Slice | `n` | Fill% | Sav All (₹) | AS `+5m` (₹) | AS `+15m` (₹) | AS `+60m` (₹) | Filled Avg PnL (₹) | Missed Avg PnL (₹) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Strict `15m` | ALL | 85 | 42.4 | +1.04 | −3.33 | −1.16 | +2.12 | +1,710 | +2,185 |
| Strict `15m` | LONG | 43 | 48.8 | +1.79 | −6.60 | −6.26 | +2.11 | +1,978 | +1,113 |
| Strict `15m` | SHORT | 42 | 35.7 | +0.26 | +1.23 | +5.30 | +2.14 | +1,336 | +3,059 |
| Strict `15m` | 2025 | 19 | 31.6 | −1.37 | −2.50 | −0.50 | +5.17 | +2,465 | +2,526 |
| Strict `15m` | 2026 | 66 | 45.5 | +1.73 | −3.50 | −1.30 | +1.44 | +1,559 | +2,062 |
| Strict `60m` | ALL | 85 | 64.7 | +0.42 | −2.99 | −2.15 | +1.44 | **+1,063** | **+3,586** |
| Strict `60m` | LONG | 43 | 72.1 | +0.33 | −5.31 | −5.11 | +1.64 | +977 | +2,715 |
| Strict `60m` | SHORT | 42 | 57.1 | +0.52 | −0.19 | +1.33 | +1.15 | +1,175 | +4,167 |
| Strict `60m` | 2025 | 19 | 57.9 | −3.05 | −1.73 | −1.36 | +3.41 | +2,451 | +2,383 |
| Strict `60m` | 2026 | 66 | 66.7 | +1.42 | −3.32 | −2.37 | +0.85 | +716 | +4,023 |

**`Penny +1t Strict 15m` regime split:**
| Slice | `n` | Fill% | Sav Filled (₹) | Sav Missed (₹) | Sav All (₹) | ΔPnL (₹) |
|---|---:|---:|---:|---:|---:|---:|
| ALL | 85 | 61.2 | +3.90 | −2.09 | +1.58 | **+6,700** |
| LONG | 43 | 62.8 | +5.00 | −2.00 | +2.40 | +5,150 |
| SHORT | 42 | 59.5 | +2.72 | −2.18 | +0.74 | +1,550 |
| 2025 | 19 | 52.6 | +1.30 | −1.33 | +0.05 | +50 |
| 2026 | 66 | 63.6 | +4.52 | −2.38 | +2.02 | **+6,650** |

### 3. OBI / Microprice Conditioned Entry & Passive Exit Bonus (Strict Fill Rule)
| Variant | Fill% | Chased% | Sav All (₹) | `t_sav` | Net PnL (₹) | ΔPnL (₹) | Max DD (₹) | Sharpe | WR% | PF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `OBI-Urg >= +0.20 / P60` | 41.2 | 34.1 | +0.00 | +0.00 | +164,250 | 0 | −17,784 | +2.39 | 62.4 | 2.33 |
| `OBI-Urg >= +0.35 / P60` | 49.4 | 23.5 | +0.33 | +0.31 | +165,650 | +1,400 | −17,784 | +2.41 | 62.4 | 2.34 |
| `OBI-Urg >= +0.50 / P60` | 52.9 | 18.8 | +0.47 | +0.44 | +166,250 | +2,000 | −17,784 | +2.42 | 62.4 | 2.35 |
| `mDev-Urg >= +0.5 / P60` | 48.2 | 24.7 | −0.02 | −0.02 | +164,150 | −100 | −17,784 | +2.39 | 62.4 | 2.33 |
| `mDev-Urg >= +1.5 / P60` | 62.4 | 4.7 | +0.15 | +0.15 | +164,900 | +650 | −17,584 | +2.40 | 62.4 | 2.34 |
| `P60 + Chase OBI >= 0.40` | 23.5 | 71.8 | +0.84 | +1.70 | +167,801 | +3,550 | −17,634 | +2.41 | 62.4 | 2.32 |
| **`P60 + Chase OBI >= 0.60`** | **38.8** | **56.5** | **+1.19** | **+1.87** | **+169,300** | **+5,050** | −17,884 | **+2.45** | 62.4 | **2.36** |
| `Wait Taker OBI <= 0.00` | 100.0 | 0.0 | +0.34 | +0.84 | +165,700 | +1,450 | −17,634 | +2.38 | 62.4 | 2.29 |
| `Wait Taker OBI <= -0.25` | 100.0 | 0.0 | −0.19 | −0.20 | +163,451 | −800 | −17,734 | +2.33 | 62.4 | 2.24 |
| `Cross <= ₹2 / P60 if > ₹2` | 41.2 | 34.1 | +0.75 | +0.76 | +167,450 | +3,200 | −17,584 | +2.42 | 62.4 | 2.35 |
| `P30 Entry + P30 Exit` *(exFill 62.4%)* | 55.3 | 0.0 | +0.22 | +0.16 | +165,201 | +950 | **−16,209** | +2.47 | 64.7 | 2.36 |
| **`P60 Entry + P60 Exit`** *(exFill 68.2%)* | 64.7 | 0.0 | +0.81 | +0.50 | +167,700 | +3,450 | **−16,384** | **+2.54** | **65.9** | **2.41** |
| `Taker Entry + P60 Exit` *(exFill 68.2%)* | 0.0 | 0.0 | +0.39 | +0.27 | +165,900 | +1,650 | −16,484 | +2.48 | 64.7 | 2.34 |

---

## Practical Deployment Recommendations

1. **Do NOT build standalone sub-hour L1 directional trading strategies on `ELECDMBL`.** Even with strong ICs (`OFI` `+0.16` at `1m`), the `₹5–₹8/MWh` spread + `₹1.804/MWh` fee dominates short-horizon moves.
2. **Use `spread` & `|OFI_5m|` / `|STF_5m|` for risk/volatility sizing**, not direction.
3. **For Strategy 1 execution (and similar fundamental multi-hour/multi-day entries):**
   - Replace blind `14:00` market/taker orders with **`Penny +1 tick inside` (`spread ≥ ₹2`) with a hard `15m` timeout** (or dynamic cancel-and-chase if opposing pressure collapses and `side × OBI ≥ +0.60`). Never leave a passive order sitting passively for `30m–60m` without a chase trigger — missed runaway winners are the most expensive mistake.
   - Add a **passive exit window (`30m–60m` before `23:30 IST` on `t+1`)** — it doesn't chase a directional shock, so it smoothly trims drawdown (`−₹17.7k → −₹16.4k`) and lifts Sharpe (`+2.36 → +2.54`).
   - Treat passive execution as a **clean execution boost (`~+₹1.5–₹2.0/MWh` in 2026)**, not a strategy substitute: directional alpha (`+₹38.65/MWh` net/trade) dwarfs entry half-spread savings (`+₹2.32/MWh` max ceiling).
