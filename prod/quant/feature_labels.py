"""Readable names for the MorningPulse features, and groups of one-hot columns shown as one fact.

Used by the SHAP explanation (dashboard card, local plots). t = today (the trade date), t+1 = tomorrow, the
delivery day being forecast. A group's attribution is the sum of its members' (Shapley values are additive).
"""

from __future__ import annotations

import datetime as dt

LABELS: dict[str, str] = {
    # calendar
    "t_is_holiday": "Today is a holiday",
    "next_is_holiday": "Tomorrow is a holiday",
    # DAM momentum
    "dam_chg_1d": "DAM change, last 1 day",
    "dam_chg_2d": "DAM change, last 2 days",
    "dam_chg_7d": "DAM change, last 7 days",
    "dam_wk_lag_diff": "DAM change a week ago (t-6 vs t-7)",
    "dam_vs_ma7": "DAM vs 7-day average",
    "dam_vs_ma14": "DAM vs 14-day average",
    "mcp_rs_mwh": "Today's DAM price level",
    # DAM tightness
    "duck_gap": "DAM simple avg minus volume-weighted",
    "clear_ratio": "DAM cleared volume / buy bids",
    "bid_imbalance": "DAM buy-sell bid imbalance",
    "mcv_vs_ma7": "DAM cleared volume vs 7-day average",
    # DAM 15-min shape
    "d15_cap_frac": "DAM share of blocks at price cap",
    "d15_floor_frac": "DAM share of blocks at floor",
    "d15_solar_mcp": "DAM solar-hours price (10-16h)",
    "d15_eve_mcp": "DAM evening price (18-23h)",
    "d15_night_mcp": "DAM night price (0-6h)",
    "d15_intra_std": "DAM intraday price spread (std)",
    "d15_cong_cnt": "DAM congested blocks",
    "d15_eve_minus_solar": "DAM evening minus solar price",
    "d15_end_minus_start": "DAM 23h minus 0h price",
    "wk_lag_cap_diff": "Change in cap share a week ago",
    # prior-day RTM / GDAM
    "rtm_dam_spread_prev": "Yesterday RTM minus DAM",
    "rtm_dam_vol_ratio_prev": "Yesterday RTM / DAM volume",
    "rtm_cap_prev": "Yesterday RTM share at cap",
    "rtm_es_prev": "Yesterday RTM evening minus solar",
    "gdam_dam_spread": "Green DAM minus DAM",
    "gdam_wind_share": "Green DAM wind share",
    "gdam_re_share": "Green DAM solar/RE share",
    "gdam_hydro_share": "Green DAM hydro share",
    "rtm_s_eve_spd": "Yesterday evening RTM-DAM (18-21h)",
    "rtm_s_late_spd": "Yesterday late RTM-DAM (22-23h)",
    "rtm_s_eve_cap": "Yesterday evening RTM at cap",
    "rtm_s_late_cap": "Yesterday late RTM at cap",
    # same-day morning RTM
    "rtm_t_spd_00_09": "This morning RTM-DAM (0-9h)",
    "rtm_t_night_spd": "This morning RTM-DAM, night (0-6h)",
    "rtm_t_morn_spd": "This morning RTM-DAM, early (6-10h)",
    "rtm_t_cong_00_09": "This morning RTM congested blocks",
    # weather forecasts for tomorrow (load-weighted)
    "df_cdd24_d1": "Tomorrow cooling demand (CDD24)",
    "df_hdd18_d1": "Tomorrow heating demand (HDD18)",
    "df_wind_d1": "Tomorrow wind speed forecast",
    "wx_t2m_rev17": "Temperature forecast revision",
    # CFM-only input
    "vol14_ddam": "Recent DAM volatility (14 days)",
}

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

# group label -> member columns (one-hot calendar columns that together state one fact)
GROUPS: dict[str, list[str]] = {
    "Tomorrow's weekday": ["dow_next_1", "dow_next_2", "dow_next_3", "dow_next_4", "dow_next_5", "dow_next_6",
                           "next_is_sat", "next_is_sun"],
    "Today's weekday": ["t_is_sat", "t_is_sun"],
    "Season (day of year)": ["sin_doy", "cos_doy"],
}


def label(feature: str) -> str:
    return LABELS.get(feature, feature)


def display_value(name: str, values: dict[str, float], trade_date: dt.date | None = None) -> str:
    """Short human value for a feature or group (today's value)."""
    if name == "Tomorrow's weekday" and trade_date is not None:
        return WEEKDAYS[(trade_date + dt.timedelta(days=1)).weekday()]
    if name == "Today's weekday" and trade_date is not None:
        return WEEKDAYS[trade_date.weekday()]
    if name == "Season (day of year)" and trade_date is not None:
        return trade_date.strftime("%d %b")
    v = values.get(name)
    if v is None:
        return ""
    if name in ("t_is_holiday", "next_is_holiday"):
        return "yes" if v >= 0.5 else "no"
    if name.endswith(("_frac", "_share", "_cap", "_prev")) and abs(v) <= 1.0 and "spread" not in name:
        return f"{100 * v:.0f}%"
    if abs(v) >= 100:
        return f"{v:,.0f}"
    return f"{v:.2f}"
