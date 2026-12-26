#!/usr/bin/env python3
"""Parse downloaded Grid-India (NLDC) Daily PSP .xls reports into clean Parquet tables.

Uses xlrd + Polars ONLY (no pandas).
Outputs under data/fundamentals/grid_india_psp/:
- psp_regional_daily.parquet : NR/WR/SR/ER/NER/TOTAL energy met, shortages, hydro, wind, solar, peak MW
- psp_state_daily.parquet    : state-level Energy Met (MU), Drawal Schedule (MU), OD/UD, Shortage

Run: uv run python -m prod.tech.scrapers.parse_grid_india_psp
It does NOT rewrite psp_empirical_weights.json: production weather features weight the hubs with that file, so it
stays as it is (the weights it would compute are only printed).
"""

from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path

import polars as pl
import xlrd

from prod.tech.config import PSP_DIR  # noqa: E402


def to_float(v) -> float | None:
    if v is None:
        return None
    s = str(v).strip().replace(",", "")
    if s in ("", "-", "--", "NA", "N/A", "NIL"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def parse_report_date_from_name(name: str) -> dt.date | None:
    # e.g. 19.12.26_NLDC_PSP_500.xls -> 2026-12-19 (the delivery day!)
    m = re.match(r"(\d{2})\.(\d{2})\.(\d{2})_", name)
    if not m:
        return None
    dd, mm, yy = map(int, m.groups())
    return dt.date(2000 + yy, mm, dd)


def parse_one_xls(path: Path) -> tuple[list[dict], list[dict]]:
    rdate = parse_report_date_from_name(path.name)
    if rdate is None:
        return [], []
    wb = xlrd.open_workbook(str(path), on_demand=True)
    if "MOP_E" not in wb.sheet_names():
        return [], []
    sh = wb.sheet_by_name("MOP_E")

    reg_rows: list[dict] = []
    state_rows: list[dict] = []

    # 1. Section A: Power Supply Position (find header row with NR, WR, SR, ER, NER, TOTAL)
    reg_cols: dict[str, int] = {}
    sec_a_start = None
    for r in range(min(15, sh.nrows)):
        row_u = [str(sh.cell_value(r, c)).strip().upper() for c in range(sh.ncols)]
        if "NR" in row_u and "WR" in row_u and "SR" in row_u and "TOTAL" in row_u:
            for lbl in ("NR", "WR", "SR", "ER", "NER", "TOTAL"):
                if lbl in row_u:
                    reg_cols[lbl] = row_u.index(lbl)
            sec_a_start = r + 1
            break

    if sec_a_start is not None:
        metric_map = {
            "energy met": "energy_met_mu",
            "hydro gen": "hydro_mu",
            "wind gen": "wind_mu",
            "solar gen": "solar_mu",
            "energy shortage": "energy_shortage_mu",
            "maximum demand met": "peak_demand_mw",
            "demand met (mw) during eve": "eve_demand_met_mw",
            "shortage (mw) during eve": "eve_shortage_mw",
        }
        per_reg = {k: {"date": rdate, "region": k} for k in reg_cols}
        for r in range(sec_a_start, min(sec_a_start + 12, sh.nrows)):
            lbl = str(sh.cell_value(r, 0)).strip().lower()
            if not lbl:
                lbl = str(sh.cell_value(r, 1)).strip().lower()
            matched = None
            for pat, cname in metric_map.items():
                if pat in lbl:
                    matched = cname
                    break
            if matched is None:
                continue
            for reg, cidx in reg_cols.items():
                per_reg[reg][matched] = to_float(sh.cell_value(r, cidx))
        reg_rows.extend(per_reg.values())

    # 2. Section C: State-wise Energy Met / Drawal Schedule
    sec_c_hdr = None
    for r in range(15, min(35, sh.nrows)):
        row_s = " ".join(str(sh.cell_value(r, c)).strip().lower() for c in range(sh.ncols))
        if "region" in row_s and "states" in row_s:
            sec_c_hdr = r
            break

    if sec_c_hdr is not None:
        cur_region = ""
        for r in range(sec_c_hdr + 1, min(sh.nrows, sec_c_hdr + 48)):
            c0 = str(sh.cell_value(r, 0)).strip()
            c1 = str(sh.cell_value(r, 1)).strip()
            if not c1 or c0.lower().startswith(("d.", "note", "source")):
                if c0.lower().startswith(("d.", "note", "total")):
                    break
                continue
            if c0 in ("NR", "WR", "SR", "ER", "NER"):
                cur_region = c0
            state = c1.replace("*", "").strip()
            if state.lower() in ("total", "states", ""):
                continue
            em = to_float(sh.cell_value(r, 4)) if sh.ncols > 4 else None
            ds = to_float(sh.cell_value(r, 5)) if sh.ncols > 5 else None
            od = to_float(sh.cell_value(r, 6)) if sh.ncols > 6 else None
            es = to_float(sh.cell_value(r, 8)) if sh.ncols > 8 else None
            if em is not None:
                state_rows.append(
                    {
                        "date": rdate,
                        "region": cur_region,
                        "state": state,
                        "energy_met_mu": em,
                        "drawal_sched_mu": ds,
                        "od_ud_mu": od,
                        "energy_shortage_mu": es,
                    }
                )
    return reg_rows, state_rows


def main() -> int:
    xls_files = sorted(PSP_DIR.rglob("*.xls"))
    print(f"Parsing {len(xls_files)} Grid-India Daily PSP .xls files...")
    all_reg, all_st = [], []
    bad = 0
    for f in xls_files:
        try:
            rr, sr = parse_one_xls(f)
            all_reg.extend(rr)
            all_st.extend(sr)
        except Exception as exc:  # noqa: BLE001
            bad += 1
            print(f"  WARN {f.name}: {exc}")

    reg_df = pl.DataFrame(all_reg, infer_schema_length=None).unique(subset=["date", "region"], keep="last").sort(["date", "region"])
    st_df = pl.DataFrame(all_st, infer_schema_length=None).unique(subset=["date", "state"], keep="last").sort(["date", "state"])
    reg_df.write_parquet(PSP_DIR / "psp_regional_daily.parquet")
    st_df.write_parquet(PSP_DIR / "psp_state_daily.parquet")
    print(f"Saved psp_regional_daily.parquet: {reg_df.height} rows ({reg_df['date'].min()} -> {reg_df['date'].max()}), bad={bad}")
    print(f"Saved psp_state_daily.parquet:    {st_df.height} rows, states={st_df['state'].n_unique()}")

    # Compute exact empirical Energy Met shares per RLDC region!
    reg_sh = (
        reg_df.filter(pl.col("region") != "TOTAL")
        .group_by("region")
        .agg(
            pl.col("energy_met_mu").mean().round(1).alias("avg_energy_mu"),
            pl.col("hydro_mu").mean().round(1).alias("avg_hydro_mu"),
            pl.col("wind_mu").mean().round(1).alias("avg_wind_mu"),
            pl.col("solar_mu").mean().round(1).alias("avg_solar_mu"),
            pl.col("energy_shortage_mu").mean().round(2).alias("avg_short_mu"),
        )
        .with_columns((pl.col("avg_energy_mu") / pl.col("avg_energy_mu").sum()).round(4).alias("load_share"))
        .sort("load_share", descending=True)
    )
    print("\n=== EMPIRICAL RLDC SHARES FROM ACTUAL GRID-INDIA PSP (2026-10 -> 2026-12) ===")
    print(reg_sh)

    # Top 15 states by Energy Met share
    st_sh = (
        st_df.group_by(["region", "state"])
        .agg(
            pl.col("energy_met_mu").mean().round(1).alias("avg_mu"),
            pl.col("drawal_sched_mu").mean().round(1).alias("avg_drawal_mu"),
        )
        .with_columns((pl.col("avg_mu") / pl.col("avg_mu").sum()).round(4).alias("state_share"))
        .sort("state_share", descending=True)
    )
    print("\n=== TOP 15 STATES BY ACTUAL ENERGY MET SHARE ===")
    print(st_sh.head(15))

    # Map empirical RLDC & state shares directly onto our 11 demand hubs!
    # Also compute exact wind & solar regional shares for renewable hub weighting!
    reg_dict = {r["region"]: float(r["load_share"]) for r in reg_sh.iter_rows(named=True)}
    wind_tot = float(reg_sh["avg_wind_mu"].sum())
    sol_tot = float(reg_sh["avg_solar_mu"].sum())
    wind_sh = {r["region"]: round(float(r["avg_wind_mu"] or 0) / wind_tot, 4) for r in reg_sh.iter_rows(named=True)}
    sol_sh = {r["region"]: round(float(r["avg_solar_mu"] or 0) / sol_tot, 4) for r in reg_sh.iter_rows(named=True)}

    out_json = {
        "period": f"{reg_df['date'].min()} -> {reg_df['date'].max()}",
        "n_days": int(reg_df["date"].n_unique()),
        "rldc_load_share": reg_dict,
        "rldc_solar_share": sol_sh,
        "rldc_wind_share": wind_sh,
        "state_avg_energy_mu": {r["state"]: float(r["avg_mu"]) for r in st_sh.iter_rows(named=True)},
    }
    print("weights (not written):", json.dumps(out_json)[:300])
    print("\nWind shares by RLDC :", wind_sh)
    print("Solar shares by RLDC:", sol_sh)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
