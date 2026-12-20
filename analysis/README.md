# `analysis/` — Archived Research & Reports

Contains all exploratory research scripts, ablations, backtest studies, and generated HTML dashboards moved cleanly from the repository root (`git mv`) to keep `prod/` focused on live-ready code.

- `analysis/scripts/` — Historical scrapers, feature tests, weather studies, Stage 2B ablations, and dashboard generators.
- `analysis/reports/` — Markdown findings reports and interactive HTML dashboards (notably `master_research_dashboard.html`, `stage2b_mixture_pnl_curve.html`, `decay_check_3m_6m.html`, `intramonth_pnl_profile.html`).
- `analysis/strategies/` — Strategy research notes (`strategy_01_d1_dam_drift`, `strategy_02_morning_rtm_delta_dam`, `strategy_03_bom_regime_anchor`).

For the clean, modular production codebase (reusable ML building blocks, `DeltaDAMModel`, **`MorningPulse`** strategy, validation, backtest, and live execution layer), see [`../prod/`](../prod/).

*Note: Archived scripts in `analysis/scripts/` reference `Path(__file__).resolve().parent.parent` for `data/` — update that to `parents[2]` if re-running an archived script directly.*
