# Futures Project — MCX Electricity Futures (India)

## Goal
Explore profitable trading strategies for MCX Electricity Futures (`ELECDMBL`, Base Load) in India by combining:
1. **Fundamental data** (IEX DAM prices, weather forecasts, grid/fuel fundamentals) to forecast the monthly underlying and take larger directional / relative-value bets.
2. **Tick / L1 order book data** (`TickData/`, `ELECDMBL` futures) to estimate short-term price uncertainty, liquidity/spread friction, and micro-alpha.
3. **Stat-arb & horizon discovery**: First priority is identifying the **fee-viable tradeable horizon** — finding where expected edge clears bid-ask spread + exchange/tax fees.

## Engineering Rules, Tech Stack & Repo Layout
- **Environment:** Managed with `uv` (`pyproject.toml` + `.venv`). Installed: `polars 2.2.0`, `numpy 2.5.5`, `jax 0.12.1`, `scipy 1.18.1`.
- **NO `pandas`** and avoid slow/inefficient Python row loops. Vectorize everything in Polars/NumPy/JAX and cache processed datasets as Parquet.
- **Repository Structure:**
  - **`prod/`** — Clean, modular production codebase for winning strategy **`MorningPulse`** (`ELECDMBL_MorningPulse_v1`) powered by **`DeltaDAMModel`** (50/50 Raw + Rank-Gauss PIT-CFM mixture):
    - `prod/quant/models/` — Reusable ML blocks (`RegularizedXGBModel`, `JaxMLPRegressor`, `JaxEWRidgeModel`, `JaxResidualCFM`, `RankGaussTransform`, `WinsorizeTransform`, `IdentityTransform`).
    - `prod/quant/` — `features.py` (53f), `composite.py` (`DeltaDAMModel`), `validation.py` (CRPS/NLL/Brier/PIT/DM HAC), `strategy.py` (`MorningPulse`), `backtest.py`, `train_and_eval.py`.
    - `prod/tech/` — `config.py`, `costs.py`, `data_feeds.py`, `execution.py` (`RiskGuard`, `PaperExecutionEngine`, `BrokerAdapter`), `runner.py`.
    - `prod/datasets/` — `builder.py` (atomic cached parquet datasets + manifest audit).
    - `prod/jobs/training/` (`download_training_data.py`, `build_training_dataset.py`, `train_model.py`) & `prod/jobs/local/` (`job_1000_morning_entry.py`, `job_1200_auction_check.py`, `job_1400_dam_refresh.py`) + `crontab.example`.
  - **`analysis/`** — Archived exploratory research (`analysis/scripts/`, `analysis/reports/`, `analysis/strategies/`).

## Data Inventory
### 1. IEX Day-Ahead Market (DAM)
- **Source:** `https://www.iexindia.com/market-data/day-ahead-market/market-snapshot` (SSR Next.js RSC `reportData.records` payload — no browser automation or anti-bot bypass required).
- **Scraper:** [scripts/fetch_iex_dam.py](scripts/fetch_iex_dam.py) (stdlib-only, chunked, re-runnable).
- **Daily (`data/iex/dam_daily.{csv,parquet}`):** `2022-04-01` → `2026-12-20` (1,725 rows, 0 missing, 0 nulls). Columns: `date, purchase_bid_mwh, sell_bid_mwh, mcv_mwh, final_scheduled_volume_mwh, mcp_rs_mwh, weighted_mcp_rs_mwh`.
- **15-min (`data/iex/dam_15min.{csv,parquet}`):** `2022-04-01` → `2026-12-20` (**165,600 rows** = 1,725 days × 96 blocks, 0 missing, 0 nulls). Cross-check to daily: max MCP error `₹0.0075/MWh`.
- **Complementary IEX segments (`scripts/fetch_iex_segments.py`):**
  - `rtm_daily.{csv,parquet}` (`2022-04-01 → 2026-12-20`, 1,725 rows) + `rtm_15min.{csv,parquet}` (**165,564 rows**; 1 partial live day `2026-12-20` 62 blks, 1 anomaly `2026-09-09`).
  - `gdam_daily.{csv,parquet}` (1,725 rows; hydro/wind/RE breakdown), `hpdam_daily.{csv,parquet}` (1,380 rows; 178 non-null), `tam/trade-details_2026_12.parquet` (4,229 rows) + `tam/tam_weekly.parquet` (6 rows).
- **Grid-India Daily PSP (`scripts/fetch_grid_india_psp.py`, `scripts/parse_grid_india_psp.py`):** 81 real `.xls` (`2026-10-01 → 2026-12-19`, `bad=0`) → empirical RLDC weights (`psp_empirical_weights.json`: Load `WR=33.5%, SR=27.1%, NR=26.9%, ER=11.3%, NER=1.2%`).
- **Weather Data (`data/weather/`):**
  - `open_meteo_historical/rldc_daily.parquet` (31,032 rows, `2022-04-01 → 2026-12-19`) — **ERA5 ground truth ONLY (banned as signal!).**
  - `open_meteo_archived_forecasts/rldc_prevruns_daily.parquet` (**31,032 rows** = 18 hubs × 1,724 days, `2022-04-01 → 2026-12-19`, **100% complete**, zero errors, `t2m_fcst_d1` 98.9% non-null, `precip/wind/sw` full `2024–2026` — strictly zero-lookahead!).
  - `weathernext3/wn3_res_0p05_latest.parquet` (6,480 rows, 18 hubs × 360h, `2026-12-20T00:00Z`, pure `zarr + obstore` ADC auth, zero `xarray`/`pandas`).
  - `noaa_cfsv2/cfsv2_24h_rldc_monthly.parquet` (**5,130 rows × 32 cols**, 57/57 months `2022-04 → 2026-12`, true **24H diurnal mean** `*.avrg.grib.grb2` — **replaces `00Z`**: L0 `TMP r_anom=+0.614`, `HDD_18=+0.438`, `DSWRF=+0.434`, `DDR←TMP_anom r=+0.406 (p=0.0063)`, `DDR←PRATE_anom L0 r=−0.492 (p=0.0007) / L1 −0.465 (p=0.0017)`, `DirAcc 67.4%`). Old `00Z` kept in `backfill/` / `cfsv2_rldc_monthly.parquet`.
  - `ecmwf_seas5/rldc_seas5_daily_latest.parquet` (3,294 rows, `2026-12-20 → 2027-06-20`).
- **Validation/EDA Script:** [scripts/analyze_dam_and_ticks.py](scripts/analyze_dam_and_ticks.py).

### 2. MCX Electricity Futures Tick Data (`TickData/`)
- 373 daily zip archives spanning `2025-07-10` → `2026-12-18` (`ELECDMBL` front/2nd/3rd month contracts; cached daily summary: `data/mcx/daily_summary.parquet`, 1,081 rows).
- Schema: `Ticker, Date, Time, LTP, BuyPrice, BuyQty, SellPrice, SellQty, LTQ, OpenInterest` (L1 top-of-book + trades + OI).

### 3. Short-Range Weather (0–15 days): Google WeatherNext 3
- **Flagship:** `weathernext_3_0_0` (1-hr steps, 360h / 15-day lead on 00/06/12/18 UTC runs; `0.05°` T2m/Td2m, `0.1°` wind/solar/precip; precomputed `_mean, _p10, _p25, _p50, _p75, _p90`).
- **Action needed:** Approved for `itsmohitanand@gmail.com` (`gcloud` + ADC authenticated). `res_0p05` live fetch works cleanly via pure `zarr + obstore` (no `xarray`/`pandas`).
- **Recommended zero-cost fast path:** `gs://weathernext_3_0_0_statistics/zarr/predictions.zarr` (**Requester Pays OFF**) via `xarray` + `zarr` + `obstore` (`chunks=None, consolidated=True`).
  - **No full-globe download:** Zarr v3 sharding uses **45×45 inner chunks** (~4.5°×4.5° at 0.1°); HTTP byte-range reads pull only targeted India hubs (~1 chunk/hub).
  - **Skip BigQuery** for backfills (1 TiB/mo free tier, easy to overshoot) and avoid `weathernext_3_0_0_ensembles` (Requester Pays ON in `us-east1`).
  - **Earth Engine** free tier (150 EECU-hrs/mo) is great for non-commercial exploration, but forbids commercial trading use.
- **Target India RLDC Hubs:**
  - NRLDC: Delhi (`28.61, 77.21`), Lucknow (`26.85, 80.95`), Chandigarh (`30.90, 75.86`), Bhadla Solar (`27.53, 71.91`), Fatehgarh (`26.92, 70.90`).
  - WRLDC: Mumbai (`19.08, 72.88`), Ahmedabad (`23.02, 72.57`), Pune (`18.52, 73.86`), Khavda Hybrid (`24.11, 69.35`), Rewa Solar (`24.53, 81.41`).
  - SRLDC: Bengaluru (`12.97, 77.59`), Chennai (`13.08, 80.27`), Hyderabad (`17.39, 78.49`), Pavagada (`14.12, 77.27`), Muppandal Wind (`8.25, 77.55`).
  - ERLDC: Kolkata (`22.57, 88.36`), Patna (`25.59, 85.14`). NERLDC: Guwahati (`26.14, 91.74`).

### 4. Medium/Seasonal Weather (60–90 days) & India Power Fundamentals
1. **NOAA CFSv2 (`s3://noaa-cfs-pds`):** Free, unsigned anonymous S3, **4×/day updates**, **9-month forecast** (`GRIB2`). Best for tracking intra-month forecast revisions.
2. **ECMWF SEAS5 / C3S (`seasonal-monthly-single-levels`):** Free, CC-BY 4.0, **1–6 month lead** + hindcasts since 1993 for bias correction (`cdsapi`).
3. **IEX Complementary Segments (`iexindia.com`):** **TAM** (weekly & monthly/any-day contracts up to 90d out — direct physical forward benchmark!), **RTM** (RTM–DAM spread), **GDAM**, **HPDAM**.
4. **Grid-India Daily PSP (`.xlsx` since ~2023):** `https://grid-india.in/en/reports/daily-psp-report` (peak demand, shortages, outages, fuel-wise gen).
5. **CEA/NPP Daily Coal Stock & LGBR:** `https://npp.gov.in/reports/generation/daily-fuel-reports`, `https://cea.nic.in/load-generation-balance-report/?lang=en`.
6. **CWC Weekly Reservoir Storage (Thu PDF):** `https://cwc.gov.in/reservoir-level-storage-bulletin` (critical hydro buffer).
- *Deprioritize:* ECMWF S2S DB (research-only + 3-week lag), `api.imd.gov.in` (short-range/static IP only).

## Verified Contract Specs, DDR Formula & Cost Model (`ELECDMBL`)
- **Launch:** July 10, 2025 (`MCX/TRD/332/2025`, `MCXCCL/C&S/134/2025`). Cash-settled monthly futures.
- **Lot size:** **50 MWh** (₹2,50,000 notional at ₹5,000/MWh). **Tick:** ₹1/MWh (₹50/lot).
- **Trading hours:** Mon–Fri 9:00 AM–11:30 PM IST (11:55 PM US DST). Expiry day closes at 12:00 PM IST.
- **DPR:** 6% → 15m cool-off → 9% max. **Margin:** min 10% SPAN + ~1–1.25% ELM (effective ~15–30% in volatile months).
- **EXACT VERIFIED Settlement Formula (DDR) — 9/9 published MCXCCL DDRs matched to ₹0 error!**
  $$\text{DDR} = \text{round}\!\left(\frac{\sum_{d \in \text{month}} \text{DailyAvgMCP}_d \cdot \text{DailyMCV}_d}{\sum_{d \in \text{month}} \text{DailyMCV}_d}\right)$$
  - *Critical trap avoided:* It is **NOT** 15-min block VWAP (off by up to **₹2,344/MWh** in Sep 2026!) and **NOT** simple average of daily MCP (off by **-₹337/MWh** in Apr 2026 due to negative daily `MCP`–`MCV` covariance!).
  - Verified exact matches: `2025-12` 3932 (3932.39), `2026-02` 3595 (3595.14), `2026-03` 4134 (4133.71), `2026-04` 4920 (4919.79), `2026-06` 5168 (5168.28), `2026-07` 4963 (4963.08), `2026-08` 4903 (4903.44), `2026-09` 7234 (7233.74), `2026-10` 6543 (6543.20).
- **Round-trip explicit fees (at ₹5,000/MWh, 1 lot = 50 MWh):**
  - Brokerage (₹20/order): ₹0.800/MWh | MCX (₹2.10/lakh): ₹0.210 | SEBI: ₹0.010 | GST (18%): ₹0.184 | CTT (0.01% sell): ₹0.500 | Stamp (0.002% buy): ₹0.100
  - **Total explicit RT fee:** **₹1.804/MWh (3.61 bps, ₹90.18/lot)** for 1 lot retail; **₹0.954/MWh (1.91 bps)** for 10 lots; **₹0.860/MWh (1.72 bps)** statutory floor.
  - **Spread dominates:** 2026-Q3/Q4 median front-month spread is **₹5–₹8/MWh (~10–15 bps)**. Crossing 1 full spread RT + fees ≈ **₹6.8–₹9.8/MWh (13.6–19.6 bps)**!

## Open Findings Log
- **Daily IEX DAM dynamics (JAX, 2022–2026):** Mean `₹4,964/MWh`, std `₹1,691`, daily `|ΔMCP|` mean **`₹595/MWh`**, log-return std **`18.46%/day`**. Strong lag-1 mean reversion (ACF **`-0.226`**) and strong weekly seasonality (ACF lag 7 **`+0.447`**, lag 14 **`+0.465`**).
- **Liquidity evolution (`ELECDMBL` front month):** Avg lots/day `1,532` (2025-Q3) → `1,987` (2026-Q3) → `1,051` (2026-Q4). Median spread widened from `₹2.0/MWh` (4.7 bps, 2025-Q3) to `₹5.0` (2026-Q3) and **`₹8.0/MWh` (15.1 bps, 2026-Q4)**.
- **Viable Horizon Reality Check (front-month `|Δmid|` vs ₹6.8–₹9.8/MWh RT taker cost):**
  - `1 min`: median **`₹3.0/MWh`** (mean `₹6.5`) — **unviable** for takers.
  - `5 min`: median **`₹6.5/MWh`** (mean `₹12.6`) — marginal/negative net of taker cost.
  - `15 min`: median **`₹10.5/MWh`** (mean `₹20.1`) — razor thin unless high-conviction/maker.
  - `60 min`: median **`₹20.0/MWh`** (mean `₹35.3`) — starting to clear friction cleanly.
  - `Daily H-L`: avg **`₹195–₹207/MWh`** (2026-H2) — **~20–30×** RT taker friction! Sweet spot is **multi-hour to multi-day / delivery-month convergence** (or passive market-making inside the spread).

## Verified Winning Strategies & 3-Month Walk-Forward Summary (`2025-Q3 → 2026-Q4`, Real Bid/Ask, 1 Lot = 50 MWh)
Full interactive dashboard: [reports/master_research_dashboard.html](reports/master_research_dashboard.html).
Full reports: [walkforward_3m_results.md](reports/walkforward_3m_results.md), [s2v2_stress_test.md](reports/s2v2_stress_test.md), [intraday_regime_findings.md](reports/intraday_regime_findings.md), [l1_execution_findings.md](reports/l1_execution_findings.md), [cfsv2_findings.md](reports/cfsv2_findings.md), [robustness_and_portfolio.md](reports/robustness_and_portfolio.md).

1. **Strategy 1 — D-1 DAM Drift (`14:00 IST`, Rank 1 delivery month):**
   - `DAM≥300 Close(t+1) Penny+1t` (`15m` passive, `+₹1.58/MWh` saved, `t=+2.63`): **+₹1,71,650**, **6/6 pos Q**, **15/15 (100%) roll 3m**, D-Sh **`+2.24`**, MaxDD **`−₹17,537`**.
   - `DAM≥300 Close(t+2)` taker: **+₹2,87,330**, **6/6 pos Q**, **15/15 (100%) roll 3m**, D-Sh **`+2.71`**, MaxDD **`−₹32,344`**.
   - `WF-Adaptive Combo Close(t+1)`: **+₹1,67,598**, **6/6 pos Q**, **15/15 (100%) roll 3m**, D-Sh **`+2.49`**, MaxDD **`−₹17,558`**.
   - *Rule:* Only works **inside the delivery month** on Rank 1; fails on Rank 2/3 & roll days.
2. **Strategy 2v2 — Pre-10:00 IST `ΔDAM` + Morning `RTM(t, 00–09 IST)` + `prevruns` Weather + JAX Flow Matching:**
   - **Shock & timing discovery:** `11:30–11:50 IST` (`+₹32/MWh` in 2026, `ρ=+0.548, p=2.9e-15` vs unpublished `ΔDAM`) is informed `DAM` auction bidding flow. Moving entry from `11:55 → 10:00 IST` (using `RTM 00–09` cleared `~07:45 IST`) captures **both** the auction rush and overnight drift.
   - **Real 4.7-yr `RTM(00–09)` congestion signal:** `cong>0` (`n=131`) drops ex-DOW `ΔDAM` by **`−₹180/MWh` (`t=−2.55, p=0.0119`)** (`≥4`: `−₹213/MWh`).
   - **🏆 PRODUCTION CHAMPION — Stage 2B `50/50 Mixture` (`Raw 2B + Rank-Gauss PIT-CFM`, `2,560` pooled samples/day; selected by proper scoring rules on `n=1,084` untouched days!):**
     - **Proper Scoring (`2024-Q1 → 2026-Q4`, `12/12` untouched 3m blocks):** **`R²=+0.664, res_R²=+0.383, 2026 res_R²=+0.428, RMSE=₹426.5, MAE=₹313.9, IC=+0.798, Dir=79.2%`** | **`CRPS=₹228.1`** *(beats Rank-Gauss alone: DM `t=−2.25, p=0.0243`)*, **`NLL=7.425, Brier=0.1416, LogLoss=0.4324, 50/80% cov=47.8/79.2%, PIT KS=0.032 (p=0.227)`**.
     - **Secondary MCX Daily-MTM (`10:00 → P1`, 1-day hold, 10k sign-perm):**
       - `|μ|·P(win)≥190` *(1-param)*: `n=77`, **`+₹3,04,762`, D-Sh `+3.11`, DD `−₹25,219`, WR `68.8%`, PF `3.70`, `t=+3.67`, `6/6` Q, `p<0.0001`!**
       - `|μ|/√σ≥11.5` *(1-param)*: `n=79`, **`+₹3,01,735`, D-Sh `+3.07`, DD `−₹25,219`, WR `67.1%`, PF `3.59`, `t=+3.61`, `6/6` Q, `p=0.0002`!**
       - `P≥0.70 (|μ|≥250)`: `n=75`, **`+₹2,94,482`, D-Sh `+3.00`, DD `−₹25,219`, WR `68.0%`, PF `3.58`, `t=+3.54`, `6/6` Q, `p=0.0003`!**
     - *Raw 2B benchmark (`10s-MLP + 10s-CFM Student-t df=5`, `1,280s`, `PIT KS p=0.350`):* `R²=+0.662, 2026 res_R²=+0.424, CRPS=₹228.8`, `P≥0.70 (|μ|≥250)`: `+₹2,79,872 (D-Sh +2.92, DD −₹25,219, 6/6 Q, p<0.0001)`. Uniform `Q[1..1000]` rejected (`R²=+0.598, CRPS=₹247.9`).
     - *Interactive curves & reports:* [stage2b_mixture_pnl_curve.html](reports/stage2b_mixture_pnl_curve.html), [stage2b_10seed_pnl_curve.html](reports/stage2b_10seed_pnl_curve.html), [stage2b_iterations_10seed.md](reports/stage2b_iterations_10seed.md), [s2v2_xgb_nn_then_cfm.md](reports/s2v2_xgb_nn_then_cfm.md), [decay_check_3m_6m.html](reports/decay_check_3m_6m.html), [intramonth_pnl_profile.html](reports/intramonth_pnl_profile.html), [prevruns_weather_lift.md](reports/prevruns_weather_lift.md).
   - *Audit catch:* Fixed `.shift(-1)` missing `.over("ticker")` bug in pre-12 scripts (eliminated `+₹111k` spurious expiry-roll jumps!). Old `F3_base` without morning RTM is dead (`+₹7,575, t=+0.22`).
3. **Strategy 3 — BOM Regime Anchoring (`Day 1–5 → Expiry`, `n=16` comp + live `2026-12`):**
   - `D1/14d Base`: Comp16 **+₹3,03,119** (D-Sh `+2.19`, `14/14` roll 3m); **All17 incl. live `2026-12` (`−₹46,755`)** = **+₹2,56,363** (D-Sh `+1.74`, MaxDD `−₹85,878`, `14/15` roll 3m). With **`SL ₹350`**: cuts live Dec loss to `−₹18,317`, MaxDD **`−₹57,439`** (`+₹2,19,906`).
   - `D5/14d Base`: Comp16 **+₹2,10,097** (D-Sh `+1.91`); **All17 incl. live `2026-12` (`−₹29,283`)** = **+₹1,80,814** (D-Sh `+1.56`, MaxDD `−₹71,831`, `13/15` roll 3m).
4. **Combined 3-Strategy Daily-MTM Portfolio (`S2v2 + S1-t+2 + S3 D5`, 3 Lots, Incl. Live `2026-12`!):**
   - Daily-MTM `corr(S2v2, S3 D5) = −0.097`, `corr(S1-Penny, S3 D5) = −0.021`.
   - **`S2v2 (1) + S1-t+2 (1) + S3 D5 (1)`:** Comp16 **`+₹5,81,632` (D-Sh `+3.34`)** | All17 **`+₹5,55,712` (D-Sh `+3.08`, MaxDD `−₹52,644`, 6/6 pos Q, 15/15 = 100% pos roll 3m, worst 3m `+₹18,457`!)**.
   - **`S1-t+2 (1) + S3 D5 (1)` (2L):** All17 **`+₹4,68,144` (D-Sh `+2.86`, MaxDD `−₹58,566`, 15/15 = 100% pos roll 3m!)**.
5. **Killed / Demoted Ideas:** Standalone L1 (`OFI/OBI/micro/STF`, `−₹5 to −₹7/MWh` taker), S4 MeanRev (`−₹130k, 0/6 Q, t=−2.91`), S4b Mom (`76%` from single `2026-Q4` quarter!), naive `1/rem_days` S2 sizing, DoW/overnight/expiry-week rules, CFSv2 binary `D5` gate.

## Next Build Steps
1. Finish & parse **NOAA CFSv2 true 24-hour mean** (`backfill_24h/` → `cfsv2_24h_rldc_monthly.parquet`) to test `DSWRF` + diurnal `T2m` vs `00Z`.
2. Resume **Open-Meteo `previous-runs` `2025–2026`** hourly chunks gently after IP cooldown and plug into `S2v2` (`00–09/11 IST` + archived weather!).
3. Parse **CWC Weekly Reservoir PDFs** (hydro buffer) & expand **Grid-India Daily PSP** backfill beyond `2026-10..12` (FY-aware `_fileDate`).
4. Paper-trade / live-score `S2v2` + `S1 (Penny+1t)` + `S3 (SL ₹350)` starting Monday `2026-12-21` (blind DAM prediction: **S2v2 `+₹625 → ₹7,342/MWh`** vs Sun `₹6,718`).
