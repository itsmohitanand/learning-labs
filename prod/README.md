# `prod/` — Production Trading System (`ELECDMBL` / `MorningPulse`)

Clean, modular, **zero-`pandas`** production package (Polars + NumPy + JAX + XGBoost + SciPy) split into **`quant/`** (predictors, models, execution strategy, validation, backtest), **`datasets/`**, **`tech/`** (config, data feeds, exact fees, ExCom, live feed, GCS sync, runner), **`dashboard/`**, **`deploy/`**, and **`jobs/`** (thin CLI entrypoints).

## Strategy & Model Naming
- **Winning Strategy:** **`MorningPulse`** (`ELECDMBL_MorningPulse_v1`) — pre-`10:00 IST` Rank 1 delivery-month `ELECDMBL` trade exploiting morning `RTM(t, 00:00–09:00 IST)` surprise + weather forecasts before the `11:30–11:50 IST` DAM auction rush and overnight drift.
  - Default execution rule: enter 1 lot (`50 MWh`) at `10:00 IST` in `sign(μ)` when **`|μ| · P(win) ≥ 190`**, flat, and inside delivery month; re-check at `10:00 IST` each morning (extend hold if `|μ| · P ≥ 190` agrees, exit at `10:00` if it disagrees, else exit `Close(t+1)` or DDR on expiry).
  - Quarterly walk-forward (`n = 73` trades, real L1 Bid/Ask, exact fees): **`+₹3,34,496`**, `Daily Sharpe = 3.54`, `WR = 65.8%`, `PF = 4.09`, `MaxDD = -₹24,202`, `6/6` positive quarters.
- **Primary Model (`prod_models/latest.pkl`):** **`DeltaDAMCFM`** — 50/50 Mixture (`Raw` + `RankGaussTransform`, `2,560` pooled samples/day, `EW 730d`, `Holiday_55f`, `refit_full=False`):
  - Stage 1: `RegularizedXGBModel` + 10-seed `JaxMLPRegressor`
  - Stage 2B: 10-seed `JaxResidualCFM` (Student-$t$ `df=5` base noise, `16` Heun ODE steps) conditioned on `z_t = [y_xgb, y_nn, |y_xgb - y_nn|, vol14_ddam, d15_cap_frac]`.
  - Proper scoring (`n = 1,085` OOF days): `R² = 0.702`, `res_R² = 0.408`, `CRPS = 216.1`, `NLL = 7.378`, `50/80% cov = 49.8% / 82.3%`, `PIT KS = 0.030 (p = 0.274)`.

## Package Layout
```text
prod/
├── dashboard/                 # Vue 3 Light/Dark live PnL, DDR, Posterior & GCS Data UI
│   ├── index.html
│   └── server.py              # Thread-safe StateProvider + BasicAuth HTTP server
├── datasets/                  # Dataset construction, validation & atomic parquet caching
│   └── builder.py             # build_and_save_training_dataset, build_live_feature_row, build_and_save_mcx_panel
├── deploy/                    # Hetzner systemd units, Caddyfile & setup_hetzner.sh
│   ├── mcx-data-refresh.timer # 07:50, 14:05, 15:10, 15:55, 23:45 IST (02:20, 08:35, 09:40, 10:25, 18:15 UTC)
│   ├── mcx-morning-signal.timer # Mon-Fri 09:10 IST signal_<date>.json (+09:20/09:30/09:40 retries)
│   ├── mcx-autotrade-*.timer  # Mon-Fri 09:28 (MorningPulse), 15:25 (DAM15), 23:00 IST (exit, then OJ) — LIVE orders
│   ├── push_model.sh          # Copy gitignored prod_models/latest.pkl to Hetzner (run after each retrain)
│   └── ...
├── jobs/                      # Thin CLI entrypoints only (all logic lives in modules)
│   ├── training/              # download_training_data, build_training_dataset, train_monthly_model, build_oof_scatter, ...
│   └── local/                 # job_1000_morning_entry (signal), job_autotrade, job_dhan_token_refresh, job_live_mcx_feed,
│                              # job_refresh_all_data, job_explain_signal, job_log_live_pnl, job_sync_inputs_gcs, ...
├── quant/
│   ├── predictors/            # Reusable architectures & transforms (base, xgb, mlp, ridge, cfm, transforms)
│   ├── models/                # Composite models (delta_dam.py -> DeltaDAMModel, DeltaDAMConfig)
│   ├── execution_strategy/    # Execution strategies (morning_pulse.py -> MorningPulseStrategy)
│   ├── features.py            # Exact 55-feature builder (strictly <= 09:00 IST, fail-closed live check)
│   ├── walkforward.py         # Calendar-aligned walk-forward (weekly / monthly / quarterly)
│   ├── validation.py          # Proper scoring (CRPS, NLL, Brier, PIT KS, DM HAC) + Mon-Fri metrics
│   ├── backtest.py            # Real L1 Bid/Ask MCX backtester, exact fees, daily-MTM, Expiry->DDR
│   └── train_and_eval.py      # Walk-forward train, validate & backtest (--save-model also saves this month's model)
└── tech/
    ├── config.py              # Paths (MODEL_ARTIFACT_DIR -> prod_models/), ELECDMBL specs, fees, limits
    ├── costs.py               # Exact statutory + brokerage fee calculator (single source of truth)
    ├── data_feeds.py          # IEX / PSP-weighted weather / MCX L1 loaders + readiness checks
    ├── data_refresh.py        # Incremental & historical IEX + Open-Meteo refresh
    ├── dhan_token.py          # Rolling 24h DhanHQ access token renewal
    ├── excom.py               # Fail-closed DhanHQ order/quote wrapper + audit log
    ├── autotrade/             # Live auto-trader: rules.py, state.py, orders.py, daily.py
    ├── gcs_sync.py            # Raw model inputs & orders -> GCS archive
    ├── live_feed.py           # Real-time DhanHQ MarketFeed -> NDJSONL -> Parquet + GCS
    ├── notify.py              # Telegram alerts (TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID in .env)
    ├── runner.py              # MorningPulse signal -> data/prod_runs/signal_<date>.json
    └── scrapers/              # fetch_iex_dam.py, fetch_iex_segments.py, fetch_openmeteo_prevruns.py
```

## What to Run in Prod

### 1. Offline Training Pipeline (Quarterly or Monthly Retrain)
```bash
# Step 1: Refresh IEX (DAM/RTM/GDAM) & Open-Meteo previous-runs forecasts
uv run python -m prod.jobs.training.download_training_data --only all

# Step 2: Build & validate cached 55-feature training parquet (+ MCX Rank 1 panel)
uv run python -m prod.jobs.training.build_training_dataset --with-mcx

# Step 3: Walk-forward validate & backtest, then save this month's model (latest.pkl -> it) and ship it
uv run python -m prod.quant.train_and_eval --freq monthly
uv run python -m prod.jobs.training.train_monthly_model --use-cached-s1
bash prod/deploy/push_model.sh
```

### 2. Daily on Hetzner (systemd timers, Mon–Fri IST — all automatic)
- 07:50 / 14:05 / 15:10 / 15:55 / 23:45 — data refresh (IEX DAM/RTM/GDAM + Open-Meteo).
- 09:10 (+retries to 09:40) — MorningPulse signal, `data/prod_runs/signal_<date>.json`.
- 23:05 — OvernightJump signal, `data/prod_runs/oj_signal_<date>.json`. Fail-closed: refreshes IEX until 23:12, then
  BLOCKED/ERROR (with reason, alert, dashboard) unless DAM today + tomorrow, 92 RTM blocks, a real 09:00-09:30 price
  (live feed, else Dhan 1-min candles) and all 66 inputs are present. Stores inputs + exact TreeSHAP.
- Auto-trader (`prod/tech/autotrade/`), real orders, ONE lot, one position at a time:
  - 09:28 MorningPulse first (enter / extend / early exit). An OJ or DAM15 lot is kept as MP's trade if MP fires the same
    side and contract, else exited by 09:40.
  - DAM15 (job starts 15:25): yesterday's DAM15 lot exits at 15:30 (held another day if today's signal agrees). If flat,
    tomorrow's IEX DAM is fetched from 15:55; only if it is out by 16:00 and |DAM(t+1) - DAM(t)| >= ₹500 -> enter that way
    at 16:00 (front contract). A fetch at 18:00 records tomorrow's DAM for the dashboard either way (no trading on it).
    Times: `D15_*` in `daily.py`.
  - 23:00 MorningPulse exit; if OJ fires the same side and contract the lot is handed to OJ (no orders). Flat -> OJ
    enters ~23:20 if |forecast| >= ₹15, exits 09:30.
  - Stop: `touch data/prod_runs/KILL_SWITCH`. Weekday holidays: signals still computed, no orders.
- Check it: `uv run python -m prod.jobs.local.job_autotrade status`; log in `data/prod_runs/autotrade_log.jsonl`.
- A model from an earlier month is still used (with a reminder); push new ones each month: `train_monthly_model`,
  `uv run python -m prod.jobs.training.train_oj_monthly`, then `bash prod/deploy/push_model.sh` (sends both).

### Live PnL log (dashboard "Cumulative PnL")
- Every ELECDMBL fill (Dhan trade history + today's trade book, with itemised charges) is kept in
  `data/prod_runs/live_trades.parquet`; the dashboard refreshes it every 5 min (or when position / order count changes)
  and shows cumulative net = FIFO realised + open MTM − fees, which persists after a position is closed.
- Manual snapshot: `uv run python -m prod.jobs.local.job_log_live_pnl` (appends `data/prod_runs/live_pnl_snapshots.jsonl`).

### Month-aligned production model
- The model used in month M is fitted only on days before the 1st of M (same window as the monthly walk-forward fold for M):
  `uv run python -m prod.jobs.training.train_monthly_model` -> `prod_models/morning_pulse_monthly_<YYYY-MM>.pkl`, `latest.pkl` -> it.
- Run on the 1st of each month, then `bash prod/deploy/push_model.sh` to ship it to Hetzner.

### Dashboard "Predicted vs Actual ΔDAM" history
- **Past days:** `prod/dashboard/oof_scatter.json` (committed) = walk-forward OOF μ vs ΔDAM(d)=MCP(d+1)−MCP(d).
  Rebuilt by every `train_and_eval` run, or alone with `uv run python -m prod.jobs.training.build_oof_scatter --use-cached-s1` (~30s).
  Commit + push the refreshed JSON so Hetzner picks it up.
- **New days:** the dashboard appends each `data/prod_runs/signal_<date>.json` once the next day's DAM is published.
  On Hetzner these come from `mcx-morning-signal.timer` (the signal only), which needs `prod/deploy/push_model.sh` run once per retrain.

### 3. Daily on the Mac: fundamentals data store (research inputs, not used by live trading yet)
Several sources keep only a short history or post files that later disappear, so they are downloaded every day and
kept as raw files under `data/fundamentals/` (gitignored), with parquet tables rebuilt from the raw files.
- **Job:** `prod/jobs/local/fetch_fundamentals_daily.sh`, scheduled at 09:15 and 19:30 IST by launchd
  (`prod/deploy/local/com.learninglabs.fundamentals.plist`; a missed run happens once when the Mac wakes).
  Log: `data/logs/fundamentals_<YYYYMMDD>.log`. Every step skips what is already complete, so gaps fill on the next run.
- **Install / check / remove:**
  `cp prod/deploy/local/com.learninglabs.fundamentals.plist ~/Library/LaunchAgents/ && launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.learninglabs.fundamentals.plist`;
  `launchctl print gui/$(id -u)/com.learninglabs.fundamentals`; run now: `launchctl kickstart gui/$(id -u)/com.learninglabs.fundamentals`;
  remove: `launchctl bootout gui/$(id -u)/com.learninglabs.fundamentals`.

| Source | Script | Stored | History | When it is out |
|---|---|---|---|---|
| NPP generation mix (thermal/gas/hydro/nuclear/solar/wind MW) + demand met, ~3-min | `prod.tech.scrapers.fetch_power_fundamentals` | `npp_genmix/raw/<date>.json`, `npp_genmix.parquet`, `npp_daily.parquet` | from 2025-10-01 | live; a day is complete after midnight (partial days are re-fetched) |
| Grid-India week-ahead all-India demand forecast (15-min, read from the PDF's vector chart) | same | `grid_india_dfc/raw/*.pdf`, `demand_forecast.parquet`, `catalog.parquet` | files from ~2025 (older ones 404) | Thu/Fri afternoon for next Mon–Sun |
| Grid-India daily PSP report (energy met, solar/wind/hydro MU, peak, shortage by region and state) | same + `prod.tech.scrapers.parse_grid_india_psp` | `grid_india_psp/<YYYY_MM>/*.xls`, `psp_regional_daily.parquet`, `psp_state_daily.parquet` | 2022 (pdf), xls from 2023 | next morning |
| CEA daily outage report (coal/lignite/nuclear units out, forced/planned MW) | `prod.tech.outages` | `cea_outage/raw/`, `outage_units.parquet`, `outage_daily.parquet` | from 2022-04 | D+1, ~16:00–18:00 IST |
| IEX DAM aggregate demand/supply curves (10 price bands, per 15-min block) | `prod.tech.scrapers.fetch_iex_curves --days 3` | `data/iex/dam_curves.parquet` | from 2022-04 (backfilled 2025-12 on, 11 blocks/day) | with the DAM result, ~13:00–15:00 IST for tomorrow |

- Backfill everything (one-off): `uv run python -m prod.tech.scrapers.fetch_power_fundamentals --npp-start 2025-10-01 --fy 2026-27 2025-26 2024-25 2023-24 2022-23`.
- `parse_grid_india_psp` does **not** rewrite `grid_india_psp/psp_empirical_weights.json`: production weather features weight the hubs with it.

## Reusing Individual Predictors in Another Strategy
```python
from prod.quant.predictors import RegularizedXGBModel, JaxMLPRegressor, JaxResidualCFM, RankGaussTransform

tf = RankGaussTransform().fit(y_tr)
xgb = RegularizedXGBModel().fit(X_tr, tf.forward(y_tr), sample_weight=w)
mlp = JaxMLPRegressor(n_ens=10).fit(X_tr, tf.forward(y_tr), sample_weight=w)
cfm = JaxResidualCFM(n_ens=10, heavy_df=5.0).fit(Z_tr, resid_tr, sample_weight=w)
```
