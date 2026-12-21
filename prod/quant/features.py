"""Exact 55-feature builder for DeltaDAMModel / MorningPulse (Polars only, zero lookahead).

Every feature on date `t` is strictly known before 10:00 AM IST on day `t`:
  - Morning RTM(t, 00:00-09:00 IST, block_idx <= 35): cleared ~07:45 IST (2h+ safety buffer).
  - Previous-day DAM/RTM/GDAM shapes & evening/late RTM(t-1): published on day `t-1`.
  - Open-Meteo `previous-runs` d+1 forecasts shifted causally to forecast issued on day `t`.
"""

from __future__ import annotations

import datetime as dt
import numpy as np
import polars as pl

WEATHER_COLS: list[str] = ["df_cdd24_d1", "df_hdd18_d1", "df_wind_d1", "wx_t2m_rev17"]

INDIA_HOLIDAYS: frozenset[dt.date] = frozenset({
    # 2022
    dt.date(2022, 1, 26), dt.date(2022, 3, 18), dt.date(2022, 4, 15), dt.date(2022, 5, 1),
    dt.date(2022, 5, 3), dt.date(2022, 8, 15), dt.date(2022, 10, 2), dt.date(2022, 10, 5),
    dt.date(2022, 10, 24), dt.date(2022, 11, 8), dt.date(2022, 12, 25),
    # 2023
    dt.date(2023, 1, 26), dt.date(2023, 3, 8), dt.date(2023, 4, 7), dt.date(2023, 4, 22),
    dt.date(2023, 5, 1), dt.date(2023, 8, 15), dt.date(2023, 10, 2), dt.date(2023, 10, 24),
    dt.date(2023, 11, 12), dt.date(2023, 11, 27), dt.date(2023, 12, 25),
    # 2024
    dt.date(2024, 1, 26), dt.date(2024, 3, 25), dt.date(2024, 3, 29), dt.date(2024, 4, 11),
    dt.date(2024, 5, 1), dt.date(2024, 8, 15), dt.date(2024, 10, 2), dt.date(2024, 10, 12),
    dt.date(2024, 10, 31), dt.date(2024, 11, 1), dt.date(2024, 11, 15), dt.date(2024, 12, 25),
    # 2025
    dt.date(2025, 1, 26), dt.date(2025, 3, 14), dt.date(2025, 3, 31), dt.date(2025, 4, 18),
    dt.date(2025, 5, 1), dt.date(2025, 8, 15), dt.date(2025, 10, 2), dt.date(2025, 10, 20),
    dt.date(2025, 10, 21), dt.date(2025, 11, 5), dt.date(2025, 12, 25),
    # 2026
    dt.date(2026, 1, 26), dt.date(2026, 3, 4), dt.date(2026, 3, 21), dt.date(2026, 4, 3),
    dt.date(2026, 5, 1), dt.date(2026, 8, 15), dt.date(2026, 10, 2), dt.date(2026, 10, 20),
    dt.date(2026, 11, 8), dt.date(2026, 11, 24), dt.date(2026, 12, 25),
    # 2027
    dt.date(2027, 1, 26), dt.date(2027, 3, 22), dt.date(2027, 3, 26), dt.date(2027, 5, 1),
    dt.date(2027, 8, 15), dt.date(2027, 10, 2), dt.date(2027, 10, 29), dt.date(2027, 12, 25),
})

CALENDAR_COLS: list[str] = [
    "dow_next_1", "dow_next_2", "dow_next_3", "dow_next_4", "dow_next_5", "dow_next_6",
    "next_is_sat", "next_is_sun", "t_is_sat", "t_is_sun",
    "t_is_holiday", "next_is_holiday", "sin_doy", "cos_doy",
]

FEATURE_COLS_53: list[str] = CALENDAR_COLS + [
    # DAM momentum & mean reversion (7)
    "dam_chg_1d", "dam_chg_2d", "dam_chg_7d", "dam_wk_lag_diff",
    "dam_vs_ma7", "dam_vs_ma14", "mcp_rs_mwh",
    # DAM daily tightness (4)
    "duck_gap", "clear_ratio", "bid_imbalance", "mcv_vs_ma7",
    # DAM 15-min shape (10)
    "d15_cap_frac", "d15_floor_frac", "d15_solar_mcp", "d15_eve_mcp",
    "d15_night_mcp", "d15_intra_std", "d15_cong_cnt",
    "d15_eve_minus_solar", "d15_end_minus_start", "wk_lag_cap_diff",
    # Prior-day RTM & GDAM (8)
    "rtm_dam_spread_prev", "rtm_dam_vol_ratio_prev", "rtm_cap_prev", "rtm_es_prev",
    "gdam_dam_spread", "gdam_wind_share", "gdam_re_share", "gdam_hydro_share",
    # Prior-day evening/late RTM sessions (4)
    "rtm_s_eve_spd", "rtm_s_late_spd", "rtm_s_eve_cap", "rtm_s_late_cap",
    # Same-day morning RTM(t, 00:00-09:00 IST) surprise & congestion (4)
    "rtm_t_spd_00_09", "rtm_t_night_spd", "rtm_t_morn_spd", "rtm_t_cong_00_09",
    # Lean4 Open-Meteo previous-runs archived forecasts (4, PSP-weighted)
    "df_cdd24_d1", "df_hdd18_d1", "df_wind_d1", "wx_t2m_rev17",
]


def _agg_shape(df: pl.DataFrame, prefix: str) -> pl.DataFrame:
    return (
        df.group_by("date")
        .agg(
            (pl.col("mcp_rs_mwh") >= 9999.0).mean().alias(f"{prefix}_cap_frac"),
            (pl.col("mcp_rs_mwh") <= 1000.0).mean().alias(f"{prefix}_floor_frac"),
            pl.col("mcp_rs_mwh").filter((pl.col("hr") >= 10) & (pl.col("hr") <= 15)).mean().alias(f"{prefix}_solar_mcp"),
            pl.col("mcp_rs_mwh").filter((pl.col("hr") >= 18) & (pl.col("hr") <= 22)).mean().alias(f"{prefix}_eve_mcp"),
            pl.col("mcp_rs_mwh").filter((pl.col("hr") >= 0) & (pl.col("hr") <= 5)).mean().alias(f"{prefix}_night_mcp"),
            pl.col("mcp_rs_mwh").std().alias(f"{prefix}_intra_std"),
            (pl.col("congestion") == "YES").sum().cast(pl.Float64).alias(f"{prefix}_cong_cnt"),
            pl.col("mcp_rs_mwh").filter(pl.col("hr") == 23).mean().alias(f"{prefix}_h23_mcp"),
            pl.col("mcp_rs_mwh").filter(pl.col("hr") == 0).mean().alias(f"{prefix}_h00_mcp"),
        )
        .with_columns(
            (pl.col(f"{prefix}_eve_mcp") - pl.col(f"{prefix}_solar_mcp")).alias(f"{prefix}_eve_minus_solar"),
            (pl.col(f"{prefix}_h23_mcp") - pl.col(f"{prefix}_h00_mcp")).alias(f"{prefix}_end_minus_start"),
        )
        .sort("date")
    )


def build_feature_table(
    iex: dict[str, pl.DataFrame],
    weather: pl.DataFrame,
    *,
    require_target: bool = True,
    live_date: dt.date | None = None,
) -> tuple[pl.DataFrame, list[str], list[str]]:
    """Return `(df, feature_cols_53, calendar_cols)` ready for DeltaDAMModel."""
    dam15 = iex["dam_15min"]
    rtm15 = iex["rtm_15min"]
    dam_d = iex["dam_daily"].sort("date")
    rtm_d = iex["rtm_daily"].sort("date")
    gdam_d = iex["gdam_daily"].sort("date")

    d15 = _agg_shape(dam15, "d15")
    r15 = _agg_shape(rtm15, "r15")

    blk = (
        dam15.select(
            "date", "block_idx", "hr",
            pl.col("mcp_rs_mwh").alias("d_mcp"),
            pl.col("mcv_mw").alias("d_mcv"),
            pl.col("purchase_bid_mw").alias("d_pb"),
            pl.col("is_cap").cast(pl.Float64).alias("d_cap"),
        )
        .join(
            rtm15.select(
                "date", "block_idx",
                pl.col("mcp_rs_mwh").alias("r_mcp"),
                pl.col("mcv_mw").alias("r_mcv"),
                pl.col("purchase_bid_mw").alias("r_pb"),
                pl.col("is_cap").cast(pl.Float64).alias("r_cap"),
                pl.col("is_cong").cast(pl.Float64).alias("r_cong"),
            ),
            on=["date", "block_idx"],
            how="left",
        )
        .with_columns((pl.col("r_mcp") - pl.col("d_mcp")).alias("rd_spd"))
    )

    # Prior-day evening & late sessions shifted +1 day (strictly t-1 -> t)
    r_prev_sess = (
        blk.group_by("date")
        .agg(
            pl.col("rd_spd").filter((pl.col("hr") >= 18) & (pl.col("hr") <= 21)).mean().alias("rtm_s_eve_spd"),
            pl.col("r_cap").filter((pl.col("hr") >= 18) & (pl.col("hr") <= 21)).mean().alias("rtm_s_eve_cap"),
            pl.col("rd_spd").filter((pl.col("hr") >= 22) & (pl.col("hr") <= 23)).mean().alias("rtm_s_late_spd"),
            pl.col("r_cap").filter((pl.col("hr") >= 22) & (pl.col("hr") <= 23)).mean().alias("rtm_s_late_cap"),
        )
        .with_columns((pl.col("date") + pl.duration(days=1)).alias("date"))
        .sort("date")
    )

    # Same-day morning RTM(t, 00:00-09:00 IST, block_idx <= 35)
    r_same_morn = (
        blk.group_by("date")
        .agg(
            pl.col("rd_spd").filter(pl.col("block_idx") <= 35).mean().alias("rtm_t_spd_00_09"),
            pl.col("rd_spd").filter((pl.col("hr") >= 0) & (pl.col("hr") <= 5)).mean().alias("rtm_t_night_spd"),
            pl.col("rd_spd").filter((pl.col("hr") >= 6) & (pl.col("hr") <= 9)).mean().alias("rtm_t_morn_spd"),
            pl.col("r_cong").filter(pl.col("block_idx") <= 35).sum().cast(pl.Float64).alias("rtm_t_cong_00_09"),
        )
        .sort("date")
    )

    df = (
        dam_d.join(d15, on="date", how="left")
        .join(
            gdam_d.select(
                "date",
                pl.col("mcp_rs_mwh").alias("gdam_mcp"),
                pl.col("wind_mcv_mwh").alias("gdam_wind_mcv"),
                pl.col("other_re_mcv_mwh").alias("gdam_re_mcv"),
                pl.col("hydro_mcv_mwh").alias("gdam_hydro_mcv"),
            ),
            on="date",
            how="left",
        )
        .join(
            rtm_d.select(
                (pl.col("date") + pl.duration(days=1)).alias("date"),
                pl.col("mcp_rs_mwh").alias("rtm_mcp_prev"),
                pl.col("mcv_mwh").alias("rtm_mcv_prev"),
            ),
            on="date",
            how="left",
        )
        .join(
            r15.select(
                (pl.col("date") + pl.duration(days=1)).alias("date"),
                pl.col("r15_cap_frac").alias("rtm_cap_prev"),
                pl.col("r15_eve_minus_solar").alias("rtm_es_prev"),
            ),
            on="date",
            how="left",
        )
        .join(r_prev_sess, on="date", how="left")
        .join(r_same_morn, on="date", how="left")
        .join(weather, on="date", how="left")
        .sort("date")
    )

    df = df.with_columns(
        pl.col("mcp_rs_mwh").shift(-1).alias("dam_next"),
        (pl.col("mcp_rs_mwh").shift(-1) - pl.col("mcp_rs_mwh")).alias("target_delta_dam"),
        (pl.col("date") + pl.duration(days=1)).dt.weekday().alias("dow_next"),
        (pl.col("date") + pl.duration(days=1)).dt.ordinal_day().alias("doy_next"),
        (pl.col("mcp_rs_mwh") - pl.col("mcp_rs_mwh").shift(1)).alias("dam_chg_1d"),
        (pl.col("mcp_rs_mwh") - pl.col("mcp_rs_mwh").shift(2)).alias("dam_chg_2d"),
        (pl.col("mcp_rs_mwh") - pl.col("mcp_rs_mwh").shift(7)).alias("dam_chg_7d"),
        (pl.col("mcp_rs_mwh").shift(6) - pl.col("mcp_rs_mwh").shift(7)).alias("dam_wk_lag_diff"),
        (pl.col("mcp_rs_mwh") - pl.col("mcp_rs_mwh").rolling_mean(7)).alias("dam_vs_ma7"),
        (pl.col("mcp_rs_mwh") - pl.col("mcp_rs_mwh").rolling_mean(14)).alias("dam_vs_ma14"),
        (pl.col("mcp_rs_mwh") - pl.col("weighted_mcp_rs_mwh")).alias("duck_gap"),
        (pl.col("mcv_mwh") / (pl.col("purchase_bid_mwh") + 1.0)).alias("clear_ratio"),
        ((pl.col("purchase_bid_mwh") - pl.col("sell_bid_mwh")) / (pl.col("purchase_bid_mwh") + pl.col("sell_bid_mwh") + 1.0)).alias("bid_imbalance"),
        (pl.col("mcv_mwh") / (pl.col("mcv_mwh").rolling_mean(7) + 1.0) - 1.0).alias("mcv_vs_ma7"),
        (pl.col("rtm_mcp_prev") - pl.col("mcp_rs_mwh").shift(1)).alias("rtm_dam_spread_prev"),
        (pl.col("rtm_mcv_prev") / (pl.col("mcv_mwh").shift(1) + 1.0)).alias("rtm_dam_vol_ratio_prev"),
        (pl.col("gdam_mcp") - pl.col("mcp_rs_mwh")).alias("gdam_dam_spread"),
        (pl.col("gdam_wind_mcv") / (pl.col("mcv_mwh") + 1.0)).alias("gdam_wind_share"),
        (pl.col("gdam_re_mcv") / (pl.col("mcv_mwh") + 1.0)).alias("gdam_re_share"),
        (pl.col("gdam_hydro_mcv") / (pl.col("mcv_mwh") + 1.0)).alias("gdam_hydro_share"),
        (pl.col("d15_cap_frac").shift(6) - pl.col("d15_cap_frac").shift(7)).alias("wk_lag_cap_diff"),
        ((pl.col("date") + pl.duration(days=1)).dt.weekday() == 6).cast(pl.Float64).alias("next_is_sat"),
        ((pl.col("date") + pl.duration(days=1)).dt.weekday() == 7).cast(pl.Float64).alias("next_is_sun"),
        (pl.col("date").dt.weekday() == 6).cast(pl.Float64).alias("t_is_sat"),
        (pl.col("date").dt.weekday() == 7).cast(pl.Float64).alias("t_is_sun"),
        pl.col("date").is_in(sorted(INDIA_HOLIDAYS)).cast(pl.Float64).alias("t_is_holiday"),
        (pl.col("date") + pl.duration(days=1)).is_in(sorted(INDIA_HOLIDAYS)).cast(pl.Float64).alias("next_is_holiday"),
    ).with_columns(
        pl.col("dam_chg_1d").rolling_std(window_size=14, min_samples=5).fill_null(500.0).alias("vol14_ddam"),
        (2.0 * np.pi * pl.col("doy_next") / 365.25).sin().alias("sin_doy"),
        (2.0 * np.pi * pl.col("doy_next") / 365.25).cos().alias("cos_doy"),
        *[(pl.col("dow_next") == w).cast(pl.Float64).alias(f"dow_next_{w}") for w in range(1, 7)],
    )

    if require_target:
        df = df.filter(pl.col("target_delta_dam").is_finite() & pl.col("dam_vs_ma14").is_finite())
    else:
        df = df.filter(pl.col("dam_vs_ma14").is_finite())

    if live_date is not None:
        live_row = df.filter(pl.col("date") == live_date)
        if live_row.is_empty():
            raise ValueError(f"Missing feature row for live_date={live_date}")
        for c in WEATHER_COLS + ["rtm_t_spd_00_09"]:
            val = live_row[c][0]
            if val is None or not np.isfinite(float(val)):
                raise ValueError(f"Missing/NaN required live input '{c}' on {live_date} (fail-closed)")

    for c in FEATURE_COLS_53 + ["d15_cap_frac", "vol14_ddam"]:
        df = df.with_columns(pl.col(c).fill_null(0.0).fill_nan(0.0))

    return df, list(FEATURE_COLS_53), list(CALENDAR_COLS)
