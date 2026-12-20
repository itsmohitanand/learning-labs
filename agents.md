# Futures Project — MCX Electricity Futures (India)

## Goal
Explore profitable trading strategies for MCX Electricity Futures (`ELECDMBL`, Base Load) in India by combining:
1. **Fundamental data** (IEX DAM prices, weather forecasts, grid/fuel fundamentals) to forecast the monthly underlying and take larger directional / relative-value bets.
2. **Tick / L1 order book data** (`TickData/`, `ELECDMBL` futures) to estimate short-term price uncertainty, liquidity/spread friction, and micro-alpha.
3. **Stat-arb & horizon discovery**: First priority is identifying the **fee-viable tradeable horizon** — finding where expected edge clears bid-ask spread + exchange/tax fees.

## Engineering Rules & Tech Stack
- **Environment:** Managed with `uv` (`pyproject.toml` + `.venv`). Installed: `polars 2.2.0`, `numpy 2.5.5`, `jax 0.12.1`, `scipy 1.18.1`.
- **NO `pandas`** and avoid slow/inefficient Python row loops. Vectorize everything in Polars/NumPy/JAX and cache processed datasets as Parquet.

## Data Inventory
### 1. IEX Day-Ahead Market (DAM)
- **Source:** `https://www.iexindia.com/market-data/day-ahead-market/market-snapshot` (SSR Next.js RSC `reportData.records` payload — no browser automation or anti-bot bypass required).
- **Scraper:** [scripts/fetch_iex_dam.py](scripts/fetch_iex_dam.py) (stdlib-only, chunked, re-runnable).
- **Daily (`data/iex/dam_daily.{csv,parquet}`):** `2022-04-01` → `2026-12-20` (1,725 rows, 0 missing, 0 nulls). Columns: `date, purchase_bid_mwh, sell_bid_mwh, mcv_mwh, final_scheduled_volume_mwh, mcp_rs_mwh, weighted_mcp_rs_mwh`.
- **15-min (`data/iex/dam_15min.{csv,parquet}`):** `2025-07-01` → `2026-12-20` (51,648 rows = 538 days × 96 blocks, 0 missing, 0 nulls; 862 congested blocks = 1.67%). Cross-check to daily: max MCP error `₹0.007/MWh`.
- **Validation/EDA Script:** [scripts/analyze_dam_and_ticks.py](scripts/analyze_dam_and_ticks.py).

### 2. MCX Electricity Futures Tick Data (`TickData/`)
- 373 daily zip archives spanning `2025-07-10` → `2026-12-18` (`ELECDMBL` front/2nd/3rd month contracts; cached daily summary: `data/mcx/daily_summary.parquet`, 1,081 rows).
- Schema: `Ticker, Date, Time, LTP, BuyPrice, BuyQty, SellPrice, SellQty, LTQ, OpenInterest` (L1 top-of-book + trades + OI).

### 3. Short-Range Weather (0–15 days): Google WeatherNext 3
- **Flagship:** `weathernext_3_0_0` (1-hr steps, 360h / 15-day lead on 00/06/12/18 UTC runs; `0.05°` T2m/Td2m, `0.1°` wind/solar/precip; precomputed `_mean, _p10, _p25, _p50, _p75, _p90`).
- **Action needed:** Submit WeatherNext Data Request form (`itsmohitanand@gmail.com`, ~5–7 business days approval).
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

## Next Build Steps
1. Build **nowcast DDR tracker**: exact realized-so-far `(Σ MCP_d·MCV_d) / (Σ MCV_d)` vs live `ELECDMBL` price each trading day (check mispricing & negative `MCP–MCV` covariance bias!).
2. Scrape complementary IEX segments (`RTM`, `GDAM`, `HPDAM`, `TAM`) and ingest **NOAA CFSv2** (`s3://noaa-cfs-pds`) + **Grid-India Daily PSP** (`.xlsx`).
3. Build **JAX/NumPy seasonal + weather + fundamental underlying model** (with weekly seasonality, lag-1 AR, CDD/precip/coal/hydro) + **L1 order book features** (microprice, OBI, OFI) for entry timing / volatility sizing.
4. Once WeatherNext 3 Gmail approval arrives, hook up `gs://weathernext_3_0_0_statistics/zarr/predictions.zarr` (`obstore` + `xarray`) over the RLDC hubs for 0–15 day repricing.
