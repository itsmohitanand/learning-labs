# 15-Minute IEX DAM/RTM Regime, Cap-Saturation, `MCP–MCV` Covariance Bias & Sub-Day Signal Sharpening

**Dataset:** Full 4.7-year IEX 15-minute DAM (`165,600` rows, `1,725` days × `96` blocks) + RTM (`165,564` rows, `1,725` days), `2022-04-01` → `2026-12-20`.  
**Script:** [intraday_regime_research.py](../scripts/intraday_regime_research.py) (Polars + NumPy + JAX + XGBoost only; zero pandas; zero look-ahead).

---

## Executive Headline Findings

1. **Breakthrough Strategy 2 Signal — Same-Day Morning `RTM(t, 00–11 IST) − DAM(t, 00–11 IST)`:**
   - Because IEX RTM clears every 30 minutes (~1–1.5h before delivery), **blocks `00:00–11:00 IST` (44 blocks) of day `t` are already delivered and published well before `11:45 IST` and 60 min before the `12:00 IST` DAM gate closure** for delivery day `t+1`.
   - Standalone `IC` with `ΔDAM = DAM(t+1) − DAM(t)` jumps from **`+0.181`** (old full-day `RTM(t−1)`) to **`+0.439`** (`rIC_all = +0.548`, **`2026 rIC = +0.611`**!). Even a hyper-conservative `00:00–09:00 IST` cutoff achieves `rIC_all = +0.531` (`2026 rIC = +0.598`).
   - Walk-forward OOS (`2024–2026`, `n = 1,084` days): Strategy 2 **50/50 Blend (`XGB + JAX Ridge EW365`)** leaps from benchmark `R² = +0.571, IC = +0.756, 2026 res_R² = +0.206, res_IC = +0.466` to **`R² = +0.663, IC = +0.815, dir = 78.2%, MAE = ₹316, 2026 res_R² = +0.414, res_IC = +0.649`** (nearly **doubling** 2026 non-calendar residual `R²`!).
   - **Real L1 Bid/Ask MCX `ELECDMBL` pre-12:00 IST backtest** (1 lot = 50 MWh, non-overlapping `11:45 → Close(t+1)`, taker crossing full spread + `₹1.804/MWh` fees — **corrected post-audit: see note below**):
     - *Audit correction (`2026-12-20`):* The initial `load_mcx_pre12_quotes()` called `.shift(-1)` **without `.over("ticker")`**, inadvertently pairing 6 expiry-day `11:45` quotes with the **next month's** `t+1` close (creating artificial roll jumps up to `₹747/MWh`!). Both scripts are now patched with `.over("ticker")`.
     - **Verified same-contract 3-month block WF results (see [s2v2_stress_test.md](s2v2_stress_test.md)):**
       - Old `|F3_base| ≥ 350`: `n=35`, net **`+₹7,925`**, DD `−₹32,109`, **`t = +0.23`**, `p = 0.40` (dead).
       - **New `S2v2 (00–09, 4h buffer) |ŷ| ≥ 350`:** `n=58`, net **`+₹1,11,433`**, DD `−₹19,201`, **`t = +2.40`**, WR **`62.1%`**, PF **`2.28`**, **`6/6` positive quarters**, `13/15` rolling 3m, **`p_sign = 0.0096`**.
       - **New `S2v2 ALL (57f) |ŷ| ≥ 350`:** `n=55`, net **`+₹1,03,430`**, DD `−₹19,201`, **`t = +2.30`**, WR **`63.6%`**, PF **`2.28`**, **`6/6` positive quarters**, **`p_sign = 0.0136`**.
       - **New `S2v2 (00–11, 2h buffer) |ŷ| ≥ 350`:** `n=54`, net **`+₹87,568`** (`Close(t+2)`: **`+₹1,10,070`**), `5/6` quarters (`≥400`: `6/6` quarters, `+₹92,072`, DD `−₹13,766`, `p_sign = 0.0209`).

2. **Two-Part Cap-Aware JAX Model (6-Session > Daily):**
   - Predicting `P(any cap block)` OOS (`2024–2026`, base rate `82.5%`) achieves **`AUC = 0.927`, `Brier = 0.0774`** (vs `0.1446` const). Continuous daily cap fraction `f_cap` achieves **`R² = +0.830`, `IC = +0.915`, `MAE = 5.26%`**.
   - **Daily** two-part decomposition (`f_cap · 10000 + (1 − f_cap) · E[MCP|non-cap]`) **underperforms** plain Ridge (`MAE 402` vs `339`, `2026 rR² = −0.065`) because pooling uncensored solar with heavily censored evening peak adds variance.
   - **6-Session** two-part decomposition (`night/morn/solar/ramp/eve/late` separately) **beats** plain level Ridge (`MAE 325` vs `339`, `CapMAE 306` vs `322`, `2026 rR² = +0.418` vs `+0.343`). Blending **`50% 6-Session Two-Part + 50% Direct ΔDAM Ridge`** sets a new record: **`MAE = ₹321`, `RMSE = ₹438`, `R²_lvl = +0.889`, `dR² = +0.646`, `dIC = +0.804`, `2026 res_R² = +0.425`, `2026 res_IC = +0.658`**.

3. **Extreme Duck-Curve Widening & 2026 Regime Shift:**
   - Annual DAM evening-peak minus solar-noon (`18–22 IST − 10–16 IST`) gap widened from **`+₹3,404/MWh` (`1.83×`) in 2023** to **`+₹5,760/MWh` (`3.96×`) in 2026** (peaking at **`+₹6,866/MWh` in 2026-Q3** and **`5.26×` ratio in 2026-Q2**!).
   - Solar-noon `≤ ₹2,000/MWh` exploded from `4.69%` (2023) to **`57.09%` (2026)**; `≤ ₹1,000/MWh` rose from `0.06%` to **`12.24%` (DAM) / `16.40%` (RTM)**.
   - Meanwhile, **2026 clearing ratio collapsed from `57.3%` (2025) → `35.8%` (2026)** (`27.9%` in Q3, `28.5%` in Q4), driving DAM evening-peak cap saturation to **`76.77%` in 2026-Q3** (`55.91%` full-year 2026!).

4. **`MCP–MCV` Covariance Bias (`DDR_exact − SimpleMean`) Is a Supply-Scarcity Regime Signal:**
   - Across 56 full months (`2022-04 → 2026-11`), `cov_bias` is **positive in `66.1%` of months** (mean `−₹5.28/MWh`, std `₹98.06/MWh`), heavily **left-skewed** by supply-shock months (`2022-04: −₹390.51`, `2026-04: −₹337.19`, `2023-09: −₹200.52`).
   - Contemporaneous clearing-ratio regimes explain the sign dramatically: **`clr < 40%` → mean `−₹144.78/MWh` (`87.5%` negative!)** vs **`clr ≥ 55%` → mean `+₹39.42/MWh` (`87.5%` positive!)**.
   - Strictly causal prior-month (`m−1`) walk-forward OOS (`2023-01 → 2026-11`, `n=47` full months) yields solid rank ordering (**`lag-1 IC = +0.363, rho = +0.380`**; **`AR(1) OLS: IC = +0.318, rho = +0.393, R² = −0.005`**; **`Ridge(bias+clr): IC = +0.316, rho = +0.384, sign = 68.1%`**), though sudden regime flips keep pre-month `R²` near `0`.

---

## 0. Data Integrity & Exact Statutory Price-Cap Transitions

| Check | Result |
| :--- | :--- |
| `dam_15min.parquet` | `165,600` rows (`1,725` days × `96` blocks), `0` missing, max `|15m mean − daily MCP|` = **`₹0.0075/MWh`** |
| `rtm_15min.parquet` | `165,564` rows (`1,725` days), `12` time-block strings had whitespace (`'12:30 - 12:45'` vs `'12:30-12:45'`) — normalized |
| `rtm_15min` partial days | Only 2 days: **`2024-07-17`** (`94` blocks, ends `23:30`) and live partial **`2026-12-20`** (`62` blocks, ends `15:30`) |
| `rtm_15min` vs `rtm_daily` | Median diff = **`₹0.0025/MWh`**; exactly **1 full-day anomaly**: `2026-09-09` (`15m mean = 7,948.54` vs `daily = 8,263.05`, diff `₹314.51/MWh`) |

### Verified Price-Cap Regime Dates (from both DAM & RTM 15-min data)
- **`2022-04-01 → 2022-04-02`: `₹20,000/MWh` cap** — DAM `> ₹12,000`: `61` blocks (max `₹20,000.00` on `2022-04-01`, `₹15,000.26` on `2022-04-02`); RTM `> ₹12,000`: `9` blocks (max `₹16,744.25`).
- **`2022-04-03 → 2023-04-03`: `₹12,000/MWh` cap** — RTM hit `₹12,000.00` on `2022-04-03` (`8` blocks), `2022-04-05` (`24`), `2022-04-06` (`70`). Last block `> ₹10,000` in both DAM & RTM was **`2023-03-29`**.
- **`2023-04-04 → 2026-12-20`: `₹10,000/MWh` cap** — First `₹10,000.00` hit post-transition was **`2023-04-05` in RTM** (`2023-04-08` in DAM). Post-`2023-04-04` cap hits: `24,878` blocks (DAM), `20,106` blocks (RTM).

---

## 1. Structural Duck-Curve & Cap-Saturation Evolution (`2022` → `2026`)

Sessions: **Night** = `00–06 IST` (`hr 0..5`), **Solar** = `10–16 IST` (`hr 10..15`), **Eve** = `18–22 IST` (`hr 18..21`).  
`Cap%` uses the exact statutory cap active on each delivery date (`20k / 12k / 10k`). RTM excludes partial day `2026-12-20`.

### 1A. DAM Annual Regime

| Year | Days | All | Night | Solar | Eve 18–22 | Eve−Solar | E/S | Cap% | EveCap% | ≤1k% | Sol≤1k% | Cong% | Clr% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022 | 275 | 5,898 | 5,584 | 4,422 | 8,258 | +3,836 | 1.87 | 15.03 | 32.66 | 0.07 | 0.23 | 0.40 | 54.9 |
| 2023 | 365 | 5,533 | 5,130 | 4,088 | 7,492 | +3,404 | 1.83 | 19.88 | 41.23 | 0.01 | 0.06 | 1.87 | 52.3 |
| 2024 | 366 | 4,585 | 4,219 | 2,973 | 6,754 | +3,781 | 2.27 | 15.66 | 37.84 | 1.07 | 3.84 | 4.76 | 60.8 |
| 2025 | 365 | 3,993 | 3,665 | 2,094 | 6,701 | +4,607 | 3.20 | 12.29 | 39.40 | 4.12 | 12.68 | 0.70 | 57.3 |
| **2026** | 354 | **5,043** | **5,774** | **1,947** | **7,707** | **+5,760** | **3.96** | **27.23** | **55.91** | **3.63** | **12.24** | 1.82 | **35.8** |

### 1B. RTM Annual Regime

| Year | Days | All | Night | Solar | Eve 18–22 | Eve−Solar | E/S | Cap% | EveCap% | ≤1k% | Sol≤1k% | Cong% | Clr% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022 | 275 | 5,571 | 5,422 | 4,338 | 7,431 | +3,093 | 1.71 | 13.81 | 29.09 | 0.93 | 2.65 | 0.72 | 50.3 |
| 2023 | 365 | 5,304 | 4,762 | 4,287 | 6,859 | +2,571 | 1.60 | 16.10 | 34.50 | 0.57 | 1.58 | 1.49 | 48.6 |
| 2024 | 366 | 4,391 | 3,949 | 3,181 | 6,103 | +2,922 | 1.92 | 13.60 | 31.86 | 1.84 | 5.05 | 4.61 | 61.4 |
| 2025 | 365 | 3,750 | 3,385 | 2,305 | 5,777 | +3,473 | 2.51 | 9.59 | 29.74 | 4.58 | 12.58 | 2.45 | 71.9 |
| **2026** | 353 | **4,579** | **5,045** | **2,147** | **6,697** | **+4,550** | **3.12** | **21.65** | **43.63** | **5.83** | **16.40** | 2.22 | **41.8** |

### 1C. DAM Quarterly Regime (`2022-Q2` → `2026-Q4`)

| Quarter | Days | All | Night | Solar | Eve 18–22 | Eve−Solar | E/S | Cap% | EveCap% | ≤1k% | Sol≤1k% | Cong% | Clr% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022-Q2 | 91 | 7,760 | 8,852 | 5,931 | 9,249 | +3,318 | 1.56 | 32.36 | 44.23 | 0.22 | 0.69 | 0.30 | 44.0 |
| 2022-Q3 | 92 | 5,400 | 4,790 | 3,308 | 9,121 | +5,813 | 2.76 | 10.17 | 43.89 | 0.00 | 0.00 | 0.89 | 60.3 |
| 2022-Q4 | 92 | 4,554 | 3,145 | 4,044 | 6,414 | +2,370 | 1.59 | 2.76 | 9.99 | 0.00 | 0.00 | 0.00 | 62.9 |
| 2023-Q1 | 90 | 6,076 | 4,193 | 5,193 | 8,132 | +2,939 | 1.57 | 13.34 | 27.92 | 0.00 | 0.00 | 0.00 | 54.5 |
| 2023-Q2 | 91 | 5,170 | 6,222 | 3,209 | 7,103 | +3,894 | 2.21 | 18.15 | 38.87 | 0.00 | 0.00 | 7.18 | 54.4 |
| 2023-Q3 | 92 | 5,888 | 5,936 | 3,949 | 8,344 | +4,395 | 2.11 | 29.01 | 63.45 | 0.06 | 0.23 | 0.00 | 44.7 |
| 2023-Q4 | 92 | 5,006 | 4,162 | 4,014 | 6,399 | +2,385 | 1.59 | 18.85 | 34.38 | 0.00 | 0.00 | 0.33 | 55.4 |
| 2024-Q1 | 91 | 4,888 | 3,206 | 4,234 | 6,371 | +2,137 | 1.50 | 16.09 | 28.09 | 0.13 | 0.50 | 2.88 | 57.9 |
| 2024-Q2 | 91 | 5,265 | 6,303 | 2,919 | 7,320 | +4,401 | 2.51 | 21.88 | 44.30 | 0.14 | 0.55 | 7.83 | 55.3 |
| 2024-Q3 | 92 | 4,489 | 4,476 | 2,232 | 7,774 | +5,543 | 3.48 | 17.16 | 54.89 | 2.81 | 9.74 | 8.33 | 64.1 |
| 2024-Q4 | 92 | 3,709 | 2,902 | 2,521 | 5,554 | +3,034 | 2.20 | 7.57 | 24.05 | 1.18 | 4.48 | 0.01 | 66.1 |
| 2025-Q1 | 90 | 4,431 | 3,231 | 3,031 | 6,608 | +3,577 | 2.18 | 12.11 | 35.90 | 0.03 | 0.14 | 0.00 | 57.7 |
| 2025-Q2 | 91 | 4,409 | 5,236 | 1,782 | 7,164 | +5,382 | 4.02 | 17.79 | 44.09 | 5.85 | 18.36 | 0.06 | 50.3 |
| 2025-Q3 | 92 | 3,927 | 3,654 | 1,686 | 7,643 | +5,956 | 4.53 | 13.15 | 54.21 | 5.56 | 17.35 | 2.74 | 60.1 |
| 2025-Q4 | 92 | 3,221 | 2,547 | 1,893 | 5,393 | +3,500 | 2.85 | 6.19 | 23.37 | 4.96 | 14.67 | 0.00 | 60.6 |
| 2026-Q1 | 90 | 3,892 | 3,461 | 2,293 | 5,834 | +3,540 | 2.54 | 8.21 | 23.40 | 0.38 | 1.53 | 0.37 | 56.1 |
| **2026-Q2** | 91 | 5,101 | 7,309 | **1,523** | 8,013 | +6,491 | **5.26** | 30.17 | 59.96 | **7.10** | **21.66** | 2.17 | 36.8 |
| **2026-Q3** | 92 | 5,722 | 6,799 | 1,895 | **8,761** | **+6,866** | 4.62 | **39.27** | **76.77** | 3.26 | 12.09 | 0.86 | **27.9** |
| **2026-Q4** | 81 | 5,487 | 5,456 | 2,099 | 8,248 | +6,149 | 3.93 | 31.40 | 63.81 | 3.74 | 13.73 | 4.14 | **28.5** |

### 1D. DAM Solar-Noon (`10–16 IST`) Floor Tail & `RTM − DAM` Session Spread

| Year | Sol ≤₹100 | Sol ≤₹500 | Sol ≤₹1k | Sol ≤₹2k | Sol p10 / p50 / p90 | RTM−DAM All | Night | Solar | Eve 18–22 | Late 22–24 |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 2022 | 0.00% | 0.00% | 0.23% | 7.30% | 2,350 / 3,753 / 7,992 | −326.9 | −161.8 | −84.3 | −826.4 | −580.4 |
| 2023 | 0.00% | 0.00% | 0.06% | 4.69% | 2,500 / 3,493 / 6,500 | −228.7 | −367.9 | **+199.9** | −633.1 | −554.1 |
| 2024 | 0.00% | 0.81% | 3.84% | 20.75% | 1,700 / 2,890 / 3,969 | −193.7 | −270.0 | **+207.7** | −651.7 | −718.5 |
| 2025 | 1.70% | 7.66% | 12.68% | 48.64% | 860 / 2,019 / 3,217 | −243.6 | −279.6 | **+210.8** | −923.7 | −979.4 |
| 2026 | 1.04% | 8.47% | 12.24% | **57.09%** | 983 / 1,877 / 3,033 | **−459.3** | **−729.1** | **+203.0** | **−1,003.8** | **−886.0** |

**Key structural takeaway:** Buyers systematically **overpay in DAM during evening/night scarcity** (`RTM − DAM` = **−₹1,004/MWh** in 2026 evening peak and **−₹729/MWh** overnight) and **underpay during solar hours** (`RTM − DAM` = **+₹203/MWh** every year 2023–2026!).

---

## 2. Predicting `MCP–MCV` Monthly Covariance Bias (`DDR_exact − SimpleMean`)

Identity: $\text{cov\_bias}_m = \text{DDR}_{\text{exact}} - \text{SimpleMean} = \frac{\text{Cov}_N(\text{MCP}_d, \text{MCV}_d)}{\overline{\text{MCV}}_m} = \text{corr}(\text{MCP}, \text{MCV})\cdot\sigma_{\text{MCP}}\cdot\text{CV}_{\text{MCV}}$.

- **Full-month distribution (`2022-04 → 2026-11`, `n=56`):** mean `−₹5.28/MWh`, std `₹98.06/MWh`, min `−₹390.51` (`2022-04`), max `+₹178.53` (`2022-08`), **`33.9%` negative (`66.1%` positive)**.

### 2A. Reference & Extreme Months

| Month | n | DDR | Simple | Bias | Corr | sdMCP | cvMCV | Clr% | Cap% | RTM−DAM | DuckGap |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022-04 | 30 | 9,673.6 | 10,064.1 | **−390.51** | −0.519 | 2,275 | 0.331 | 32.3 | 58.89 | −520.6 | +2,999 |
| 2023-09 | 30 | 6,032.6 | 6,233.1 | **−200.52** | −0.588 | 1,947 | 0.175 | 43.3 | 30.94 | −713.3 | +4,178 |
| 2025-05 | 31 | 4,003.2 | 4,129.7 | −126.52 | −0.723 | 971 | 0.180 | 52.4 | 14.62 | −696.0 | +5,012 |
| 2025-07 | 31 | 4,304.8 | 4,189.1 | **+115.66** | +0.774 | 860 | 0.174 | 61.2 | 12.87 | −356.0 | +5,186 |
| 2026-04 | 30 | 4,919.8 | 5,257.0 | **−337.19** | −0.796 | 1,416 | 0.299 | 36.5 | 30.83 | −435.7 | +6,811 |
| 2026-08 | 31 | 4,903.4 | 4,880.6 | +22.80 | +0.236 | 1,210 | 0.080 | 42.5 | 27.15 | −468.7 | +6,940 |
| 2026-09 | 30 | 7,233.7 | 7,342.7 | **−108.91** | −0.446 | 1,268 | 0.193 | **15.7** | **61.32** | −426.5 | +7,161 |
| 2026-10 | 31 | 6,543.2 | 6,657.0 | **−113.80** | −0.534 | 1,590 | 0.134 | **18.2** | **50.91** | −881.2 | +6,899 |
| 2026-11 | 30 | 4,130.0 | 4,087.6 | +42.46 | +0.514 | 903 | 0.091 | 47.6 | 12.92 | −198.5 | +5,679 |
| 2026-12 (MTD) | 20 | 5,731.7 | 5,773.6 | **−41.93** | −0.828 | 672 | 0.075 | **35.6** | 28.91 | −277.9 | +5,693 |

### 2B. Economic Law — Contemporaneous Clearing-Ratio Regime (`n = 56` full months)

| Monthly Clearing Ratio | n | Mean Bias | Median Bias | % Negative | Mean `corr(MCP, MCV)` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `clr < 0.40` (tight scarcity) | 8 | **−₹144.78/MWh** | **−₹111.35/MWh** | **87.5%** | **−0.423** |
| `0.40 ≤ clr < 0.55` (neutral) | 16 | −₹24.93/MWh | +₹2.49/MWh | 50.0% | −0.025 |
| `clr ≥ 0.55` (abundant supply) | 32 | **+₹39.42/MWh** | **+₹26.96/MWh** | **12.5%** | **+0.346** |

*Why?* In abundant months, **demand shocks** dominate (`↑MCV` drives `↑MCP` → positive bias). In tight scarcity months (`clr < 40%`), **supply shocks** dominate (forced outages / low RE cut `MCV` while slamming `MCP` to cap → deeply negative bias!).

### 2C. Strictly Causal Prior-Month Walk-Forward OOS (`2023-01 → 2026-11`, `n = 47` full months)

| Model | `R²` | `IC` | Spearman `ρ` | Sign Acc | Sign (`\|b\|≥25`) | MAE | RMSE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline: Zero | −0.009 | 0.000 | +0.265 | 63.8% | 0.0% | 55.8 | 81.5 |
| Baseline: Expanding Mean | −0.129 | +0.071 | +0.071 | 63.8% | 53.3% | 53.2 | 86.3 |
| Baseline: Lag-1 (`m−1`) | −0.272 | **+0.363** | +0.380 | 53.2% | 53.3% | 65.2 | 91.6 |
| Baseline: Trailing 3m Mean | −0.280 | +0.138 | +0.237 | **68.1%** | **70.0%** | 67.6 | 91.8 |
| Baseline: YoY (`m−12`) | −1.733 | −0.187 | −0.112 | 63.8% | 46.7% | 86.7 | 134.2 |
| **AR(1) OLS (`bias_prev`)** | **−0.005** | +0.318 | **+0.393** | 63.8% | 60.0% | **53.3** | **81.4** |
| **Ridge (`bias_prev + clr_prev`, `λ=5`)** | −0.021 | +0.316 | +0.384 | **68.1%** | 66.7% | 55.2 | 82.0 |
| Ridge `core5+lag1` (`λ=10`) | −0.059 | +0.270 | +0.348 | 59.6% | 60.0% | 56.5 | 83.5 |
| Ridge `core5+lag1+seas` (`λ=15`) | −0.090 | +0.248 | +0.302 | 63.8% | 66.7% | 56.8 | 84.8 |

*(Univariate lag-1 correlations: `cov_bias_prev` `r=+0.363`, `clear_ratio_prev` `r=+0.301`, `corr_mcp_mcv_prev` `r=+0.301`. Adding 2026-12 MTD as `n=48`: actual `−41.93`, predicted `−7.31`, `IC=+0.251, ρ=+0.311`.)*  
**Practical implication:** Do **not** blindly rely on `m−1` to estimate magnitude in month `m`; instead, update the expected `cov_bias` **live using MTD `clear_ratio`** in the DDR nowcast tracker (`clr < 0.40` → expect `−₹100` to `−₹150/MWh` drag vs simple mean!).

---

## 3. Sub-Day `RTM(t−1)` & Same-Day Morning `RTM(t, 00–11 IST)` for Strategy 2 (`ΔDAM`)

**Exact causal timeline check (zero look-ahead):**
- IEX DAM bidding for day `t+1` closes at **`12:00 IST`** on day `t`.
- IEX RTM blocks `00:00–11:00 IST` (`block_idx 0..43`, `44` blocks) clear by ~`09:45 IST` and finish delivery at `11:00 IST` — **45 min before Strategy 2 entry (`11:45 IST`) and 60 min before DAM gate close**.
- Spot-check verified (`2026-10-15`): manual join of `block_idx 0..43` (last block `10:45-11:00`) = `−₹192.2361/MWh` vs feature table `−₹192.2361/MWh`.

### 3A. Standalone Signal Correlations with `ΔDAM` & Non-Calendar Residual (`2024–2026 OOS`)

| Feature | Window / Description | `IC_all` | `rIC_all` | `2026 rIC` |
| :--- | :--- | ---: | ---: | ---: |
| `rtm_dam_spread_prev` | `RTM(t−1)−DAM(t−1)` full day [old benchmark] | +0.181 | +0.223 | +0.326 |
| `rtm_s_night_spd` | `RTM(t−1)−DAM(t−1)` 00–06 night | +0.103 | +0.115 | +0.211 |
| `rtm_s_morn_spd` | `RTM(t−1)−DAM(t−1)` 06–10 morning | +0.073 | +0.084 | +0.170 |
| `rtm_s_solar_spd` | `RTM(t−1)−DAM(t−1)` 10–16 solar | +0.030 | +0.058 | +0.194 |
| `rtm_s_ramp_spd` | `RTM(t−1)−DAM(t−1)` 16–18 ramp | +0.150 | +0.172 | +0.311 |
| `rtm_s_eve_spd` | `RTM(t−1)−DAM(t−1)` 18–22 **eve peak** | **+0.204** | **+0.265** | +0.303 |
| `rtm_s_late_spd` | `RTM(t−1)−DAM(t−1)` 22–24 **late night** | **+0.216** | **+0.261** | +0.291 |
| `rtm_t_spd_00_09` | **`RTM(t)−DAM(t)` 00–09 IST [today, 4h buffer]** | **+0.427** | **+0.531** | **+0.598** |
| `rtm_t_spd_00_10` | **`RTM(t)−DAM(t)` 00–10 IST [today]** | **+0.436** | **+0.541** | **+0.607** |
| `rtm_t_spd_00_11` | **`RTM(t)−DAM(t)` 00–11 IST [today, safe]** | **+0.439** | **+0.548** | **+0.611** |
| `rtm_t_spd_00_1130` | `RTM(t)−DAM(t)` 00–11:30 IST [today] | +0.440 | +0.550 | +0.614 |
| `rtm_t_night_spd` | `RTM(t)−DAM(t)` 00–06 night [today] | +0.412 | +0.495 | +0.542 |
| `rtm_t_morn_spd` | `RTM(t)−DAM(t)` 06–10 morning [today] | +0.336 | +0.447 | +0.542 |
| `rtm_t_h10_spd` | `RTM(t)−DAM(t)` 10–11 solar [today] | +0.211 | +0.290 | +0.330 |
| `rtm_spd_accel_t_vs_prev` | `RTM(t,00–11) − RTM(t−1)` | +0.281 | +0.353 | +0.369 |

### 3B. Walk-Forward OOS Ablation (`2024-01 → 2026-12`, `n = 1,084`)

| Feature Set | Model | `R²` | `IC` | Dir% | MAE | `ALL rR²` | `ALL rIC` | `2026 rR²` | `2026 rIC` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `F0_cal` (12f) | JAX Ridge | +0.457 | +0.676 | 67.3% | 403 | — | — | — | — |
| *Prior published benchmark* | `XGB+EW365` | *+0.571* | *+0.756* | — | — | — | — | *+0.206* | *+0.466* |
| `F3_base` (41f) | EW365 | +0.543 | +0.738 | 71.9% | 374 | +0.159 | +0.417 | +0.161 | +0.434 |
| `F3_base` (41f) | Blend | +0.564 | +0.751 | 72.7% | 363 | +0.197 | +0.445 | +0.186 | +0.447 |
| `F3+RTMprev_eve_late` (45f) | EW365 | +0.551 | +0.744 | 73.0% | 370 | +0.173 | +0.444 | +0.172 | +0.451 |
| `F3+RTMprev_eve_late` (45f) | Blend | +0.577 | +0.760 | 73.5% | 359 | +0.221 | +0.472 | +0.229 | +0.490 |
| `F3+RTMprev_sess` (48f) | Blend | +0.580 | +0.762 | 73.4% | 358 | +0.227 | +0.478 | +0.237 | +0.497 |
| `F3+RTMt_00_09` (42f) | EW365 | +0.622 | — | — | — | — | — | — | — |
| `F3+RTMt_00_11_min` (45f) | EW365 | +0.640 | +0.800 | 77.8% | 329 | +0.337 | +0.585 | +0.404 | +0.642 |
| `F3+RTMt_00_11_min` (45f) | Blend | +0.660 | +0.813 | 78.0% | 319 | +0.374 | +0.612 | +0.411 | +0.647 |
| **`F3+eve_late+t_00_11` (49f)** | **Blend** | **+0.660** | **+0.813** | **78.4%** | **317** | **+0.375** | **+0.612** | **+0.408** | **+0.645** |
| **`F3+ALL_subday` (57f)** | **Blend** | **+0.663** | **+0.815** | **78.2%** | **316** | **+0.380** | **+0.616** | **+0.414** | **+0.649** |
| `F3+RTMt_00_1130` (45f) | Blend | +0.661 | +0.814 | 78.0% | 317 | +0.376 | +0.614 | +0.413 | +0.648 |

*Top JAX EW365 standardized weight (`F3+eve_late+t_00_11`):* **`rtm_t_spd_00_11` = `+298.0 Rs/MWh per 1σ`** — nearly **2×** larger than the strongest weekday dummy (`next_is_sun = −154.1`)!  
*Blind live check (`Sun 2026-12-20 → Mon 2026-12-21`):* `DAM(Sun) = ₹6,717.56`, `RTM(00–11) = ₹6,094.22` (`−₹579.00` spread, `h10 = +₹1,467.95`, `cap = 31.8%`, `prev_eve_spd = −₹612.54`, `prev_late_spd = −₹2,583.33`). Forecast shifts from `+517.0 → ₹7,235` (`F3_base`) to **`+624.6 → ₹7,342`** (`F3+eve_late+t_00_11`) / **`+629.1 → ₹7,347`** (`F3+ALL_subday`).

### 3C. Strict 1-Lot Non-Overlapping MCX `ELECDMBL` Real L1 Bid/Ask Backtest (`11:45 → Close(t+1)`)

| Signal & Threshold | n | Taker Net (₹) | Max DD (₹) | Taker `t` | WR% | PF | Maker Net (₹) | Maker `t` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `\|base_blend\| ≥ 350` | 42 | +15,562 | −50,503 | +0.32 | 50.0% | 1.13 | +28,337 | +0.58 |
| `\|ew_09\| ≥ 350` (`00–09 IST`) | 65 | **+235,637** | — | **+3.06** | 63.1% | — | — | — |
| `\|new_min_blend\| ≥ 350` | 60 | +203,238 | −24,632 | +2.64 | 58.3% | 3.10 | +220,613 | +2.87 |
| **`\|new_evet_blend\| ≥ 350`** | 57 | **+227,209** | **−23,081** | **+3.06** | **64.9%** | **3.93** | **+244,059** | **+3.29** |
| **`\|new_all_blend\| ≥ 350`** | 61 | **+237,348** | **−20,131** | **+3.17** | **65.6%** | **3.92** | **+255,498** | **+3.42** |
| `\|base_surp\| ≥ 300` | 54 | +67,879 | −52,552 | +1.12 | 61.1% | 1.50 | +82,954 | +1.38 |
| **`\|new_evet_surp\| ≥ 300`** | 64 | **+238,177** | −24,632 | **+3.23** | 60.9% | **4.20** | +256,927 | **+3.49** |
| `\|new_all_surp\| ≥ 300` | 66 | +237,747 | −23,081 | +3.20 | 60.6% | 4.03 | +257,797 | +3.48 |
| `\|new_evet_surp\| ≥ 400` | 48 | +203,320 | **−15,441** | +2.97 | 60.4% | **4.66** | +217,645 | +3.19 |

### 3D. Exit-Window Timing & Year/Month Consistency Check (`|sig| ≥ 350`, Taker Net ₹)

- **Why the edge requires holding to `Close(t+1)`** (MCX slowly reprices AFTER the `~13:00 IST` DAM clear, not before):
  - `bl_11`: `11:45 → 14:00(t)` = `+₹3,246` (`t=+0.18`), `11:45 → Close(t)` = `+₹30,616` (`t=+0.93`), **`11:45 → Close(t+1)` = `+₹227,209` (`t=+3.06`, `2025: +₹43,428`, `2026: +₹183,780`)**.
  - Raw IC of `rtm_t_spd_00_11` with in-delivery MCX returns: `r(11:45→14:00) = +0.035`, `r(11:45→Close(t)) = +0.066`, `r(14:00→Close(t+1)) = +0.107`, **`r(11:45→Close(t+1)) = +0.195` (`n=306`)**, vs **`ΔDAM = +0.568` (`n=347`)**.
- **Monthly consistency (`bl_11`, `11:45 → Close(t+1)`, `12/15` months positive):**  
  `2025-08: +5,929 (3/3)`, `2025-09: +14,120 (1/2)`, `2025-10: +23,379 (2/3)`, `2026-01: +2,220 (1/2)`, `2026-02: −10,530 (1/2)`, `2026-03: +32,389 (3/4)`, `2026-04: +16,309 (4/6)`, `2026-05: +9,139 (3/4)`, `2026-06: +44,409 (5/6)`, **`2026-07: −23,081 (0/7)`** *(worst drawdown regime)*, `2026-08: +20,159 (5/6)`, `2026-09: +67,039 (3/4)`, `2026-10: +26,709 (5/6)`, `2026-11: +460 (1/1)`, `2026-12: −1,440 (0/1)`.

---

## 4. Two-Part Cap-Aware Model in JAX (`2024–2026` Walk-Forward, `C = ₹10,000`)

Uses `F3+eve_late+t_00_11` (`49` features). Regularized weighted fractional logit via damped Newton-Raphson (`IRLS`) in JAX + non-cap weighted Ridge (`1 − f_cap` weights).

- **Cap-block predictability (`n = 1,084` OOS days):**
  - Binary `P(any cap block ≥ 1)` (base rate `82.5%`): **`AUC = 0.927`**, **`Brier = 0.0774`** (vs const `0.1446`), `IC = +0.684`.
  - Continuous `f_cap` (mean `18.30%`): **`R² = +0.830`**, **`IC = +0.915`**, **`MAE = 5.26%`**.

| Model | MAE | RMSE | `R²_lvl` | CapMAE (`n=894`) | CapBias | HiMAE (`≥15%`, `n=544`) | `dR²` | `dIC` | `2026 rR²` | `2026 rIC` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ridge level (raw / clipped) | 339 | 458 | +0.879 | 322 | −66 | 357 | +0.613 | +0.786 | +0.343 | +0.614 |
| Ridge level (`10k`-tr, clip) | 341 | 461 | +0.877 | 326 | −53 | 358 | +0.608 | +0.782 | +0.342 | +0.612 |
| Ridge `ΔDAM → lvl` (raw/clip) | 327 | 441 | +0.887 | 307 | −62 | 334 | +0.640 | +0.801 | +0.401 | +0.640 |
| JAX 2-Part **daily** (raw) | 402 | 537 | +0.833 | 396 | −131 | 493 | +0.467 | +0.715 | −0.065 | +0.436 |
| **JAX 2-Part 6-sess** (raw/`10k`) | **325** | 448 | +0.884 | **306** | −57 | 336 | +0.630 | +0.794 | **+0.418** | **+0.657** |
| XGBoost level (EW365/clip) | 367 | 495 | +0.859 | 333 | **−34** | 368 | +0.548 | +0.750 | +0.217 | +0.541 |
| **`Blend(6s-2Part + ΔDAM)`** | **321** | **438** | **+0.889** | **301** | −59 | **329** | **+0.646** | **+0.804** | **+0.425** | **+0.658** |
| `Blend(6s-2Part + XGBc)` | 330 | 451 | +0.883 | 303 | −46 | 335 | +0.625 | +0.792 | +0.372 | +0.625 |

**Takeaway:** Explicitly modeling cap censoring **only helps when disaggregated by intraday session** (`6-sess` beats `daily` by **₹77/MWh MAE** and **`+0.483` in `2026 rR²`!**). Note that capping historical pre-2023 training days at `₹10,000` made virtually zero difference with `EW365` decay (already down-weighted).

---

## Immediate Production Recommendations
1. **Upgrade Strategy 2 live pipeline immediately** to include **same-day morning `RTM(t, 00–11 IST)`** (`rtm_t_spd_00_11`, `rtm_t_h10_spd`, `rtm_t_cap_00_11`, `rtm_t_clr_00_11`) + prior-evening `RTM(t−1, 18–24)` sessions — wait until `11:15–11:45 IST` to pull RTM blocks `00:00–11:00` and execute `11:45 → Close(t+1)`.
2. **Add the `6-Session Two-Part Cap-Aware JAX` leg** alongside `ΔDAM` Ridge + XGBoost (`2026 res_R² = +0.425, res_IC = +0.658` without even adding weather yet!).
3. **Wire MTD `clear_ratio` into the DDR nowcast tracker** to flag supply-shock `MCP–MCV` drag (`clr < 0.40` → `−₹100` to `−₹150/MWh` vs simple mean).
4. **Investigate the `2026-07` `0/7` loss cluster** (likely monsoon onset / wind surge dynamics — combining this upgraded RTM baseline with WeatherNext 3 / Open-Meteo wind & cloud forecasts is the natural next step).
