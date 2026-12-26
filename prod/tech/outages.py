"""CEA Daily Outage Report (coal, lignite and nuclear units; Sub-Report-10 on npp.gov.in) -> unit-level outages and
national daily features, zero lookahead.

The report "as on" day D lists every unit out at the end of D with the MW under planned, forced (major/minor) and
other maintenance, the outage start, the expected return and the reason (RSD / low schedule = economic shutdown,
listed with 0 MW). It goes online on D+1, usually 15:30-18:30 IST; the HTTP Last-Modified is kept as its publish time
so a feature row only sees reports that were online at its cutoff:
  MorningPulse (09:30 on t) -> report for t-2 (published t-1);  OvernightJump (23:05 on t) -> report for t-1.
Layout differs over the years (columns move), so columns are found by their header text, never by position.

  uv run python -m prod.tech.outages            # fetch new reports + rebuild outage_daily.parquet
"""

from __future__ import annotations

import argparse
import datetime as dt
import email.utils
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl

from prod.tech.config import DATA_DIR

OUT_DIR = DATA_DIR / "fundamentals" / "cea_outage"
RAW_DIR = OUT_DIR / "raw"
MANIFEST_PATH = OUT_DIR / "manifest.parquet"
UNITS_PATH = OUT_DIR / "outage_units.parquet"
DAILY_PATH = OUT_DIR / "outage_daily.parquet"
BASE_URL = "https://npp.gov.in/public-reports/cea/daily/dgr"
FIRST_DATE = dt.date(2022, 4, 1)
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
REGIONS = ("Northern", "Western", "Southern", "Eastern", "North Eastern", "North-Eastern")

OUTAGE_FEATURE_COLS: list[str] = [
    "out_forced_mw",      # forced (major + minor) MW out at the end of the report day
    "out_planned_mw",     # planned maintenance MW out
    "out_forced_chg1",    # forced MW vs the previous report
    "out_total_chg7",     # planned + forced MW vs 7 reports earlier
    "out_rsd_units",      # units on economic shutdown (reserve shutdown / low schedule): weak demand
    "out_new_forced_mw",  # forced MW that went out on the report day itself (fresh trips)
]

_MANIFEST_SCHEMA = {"report_date": pl.Date, "status": pl.Int32, "last_modified_utc": pl.Datetime("us", "UTC"), "size": pl.Int64}


def _url(d: dt.date) -> str:
    return f"{BASE_URL}/{d:%d-%m-%Y}/dgr10-{d:%Y-%m-%d}.xls"


def _get(d: dt.date) -> dict:
    """Fetch one day's report (or only its headers if it is on disk already); Last-Modified = publish time."""
    out = RAW_DIR / f"dgr10-{d:%Y-%m-%d}.xls"
    for attempt in range(3):
        try:
            head = urllib.request.Request(_url(d), method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(head, timeout=20) as r:
                lm, size = r.headers.get("Last-Modified"), int(r.headers.get("Content-Length") or -1)
            if not (out.exists() and out.stat().st_size == size):
                with urllib.request.urlopen(urllib.request.Request(_url(d), headers={"User-Agent": "Mozilla/5.0"}), timeout=30) as r:
                    body = r.read()
                tmp = out.with_suffix(".part")
                tmp.write_bytes(body)
                tmp.replace(out)
                size = len(body)
            return {"report_date": d, "status": 200, "last_modified_utc": email.utils.parsedate_to_datetime(lm) if lm else None, "size": size}
        except urllib.error.HTTPError as e:
            if e.code == 404:
                break
            time.sleep(2.0 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(2.0 * (attempt + 1))
    return {"report_date": d, "status": 404, "last_modified_utc": None, "size": 0}


def fetch_reports(start: dt.date = FIRST_DATE, end: dt.date | None = None, workers: int = 3, recheck_days: int = 10) -> pl.DataFrame:
    """Fetch missing reports into RAW_DIR (manifest saved every 50 dates). Re-runnable: done dates are skipped."""
    end = end or dt.date.today()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    man = pl.read_parquet(MANIFEST_PATH) if MANIFEST_PATH.exists() else pl.DataFrame(schema=_MANIFEST_SCHEMA)
    have = set(man.filter(pl.col("status") == 200)["report_date"].to_list())
    old_404 = set(man.filter((pl.col("status") != 200) & (pl.col("report_date") < end - dt.timedelta(days=recheck_days)))["report_date"].to_list())
    todo = [start + dt.timedelta(days=i) for i in range((end - start).days + 1)]
    todo = [d for d in todo if d not in have and d not in old_404]
    if not todo:
        return man
    print(f"Fetching {len(todo)} CEA outage reports ({todo[0]} -> {todo[-1]}) ...", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for k in range(0, len(todo), 50):
            chunk = todo[k:k + 50]
            new = pl.DataFrame(list(ex.map(_get, chunk)), schema=_MANIFEST_SCHEMA)
            man = pl.concat([man.filter(~pl.col("report_date").is_in(chunk)), new]).sort("report_date")
            tmp = MANIFEST_PATH.with_suffix(".tmp")
            man.write_parquet(tmp)
            tmp.replace(MANIFEST_PATH)
            print(f"  {min(k + 50, len(todo))}/{len(todo)} up to {chunk[-1]} ok={int((new['status'] == 200).sum())} [{time.time() - t0:.0f}s]", flush=True)
    return man


def _num(v: object) -> float:
    try:
        return float(str(v).strip().replace(",", "")) if v is not None and str(v).strip() else 0.0
    except ValueError:
        return 0.0


def _ts(v: object) -> dt.datetime | None:
    try:
        return dt.datetime.strptime(str(v).strip(), "%d/%m/%Y %H:%M")
    except (ValueError, TypeError):
        return None


def parse_report(path: Path, report_date: dt.date) -> list[dict]:
    """Unit rows of one report: state, station, unit, MW by category, start, expected return, reason, region."""
    df = pl.read_excel(path, engine="calamine", has_header=False, infer_schema_length=0)
    rows = df.rows()
    hdr_i = next(i for i, r in enumerate(rows) if any(c and "Planned Maintenance" in str(c) for c in r))
    hdr = [str(c or "").strip().lower() for c in rows[hdr_i]]

    def col(*keys: str) -> int:
        return next(i for i, h in enumerate(hdr) if all(k in h for k in keys))

    c_state, c_stn, c_unit = col("state"), col("power station"), col("unit")
    c_pl, c_fmaj, c_fmin, c_oth = col("planned"), col("forced", "major"), col("forced", "minor"), col("others")
    c_start, c_ret, c_why = col("date", "maintenance"), col("expected"), col("reason")
    region, out = None, []
    for r in rows[hdr_i + 1:]:
        first = str(r[0] or "").strip()
        if first in REGIONS:
            region = first.replace("-", " ")
            continue
        stn, unit = r[c_stn], r[c_unit]
        if region is None or not stn or unit is None or first.lower().startswith("total") or not re.match(r"^\s*\d", str(unit)):
            continue  # (region None: the column-number row under the header)
        why = str(r[c_why] or "").strip()
        key = (str(stn).strip(), str(unit).strip(), _ts(r[c_start]))
        if out and (out[-1]["station"], out[-1]["unit"], out[-1]["out_since"]) == key:  # long reason wrapped onto a repeat row
            out[-1]["reason"] = f"{out[-1]['reason']} {why}".strip()
            out[-1]["is_rsd"] = bool(re.search(r"RSD|LOW SCHEDULE|RESERVE SHUT|NO SCHEDULE|LOW DEMAND", out[-1]["reason"].upper()))
            continue
        out.append({
            "report_date": report_date, "region": region, "state": first, "station": str(stn).strip(), "unit": str(unit).strip(),
            "planned_mw": _num(r[c_pl]), "forced_major_mw": _num(r[c_fmaj]), "forced_minor_mw": _num(r[c_fmin]), "other_mw": _num(r[c_oth]),
            "out_since": _ts(r[c_start]), "expected_return": _ts(r[c_ret]), "reason": why,
            "is_rsd": bool(re.search(r"RSD|LOW SCHEDULE|RESERVE SHUT|NO SCHEDULE|LOW DEMAND", why.upper())),
        })
    return out


def build() -> pl.DataFrame:
    """Parse every downloaded report -> outage_units.parquet and the national daily table outage_daily.parquet."""
    man = pl.read_parquet(MANIFEST_PATH).filter(pl.col("status") == 200)
    units, bad = [], []
    for d in man["report_date"].to_list():
        try:
            units += parse_report(RAW_DIR / f"dgr10-{d:%Y-%m-%d}.xls", d)
        except Exception as exc:  # noqa: BLE001
            bad.append((d, str(exc)[:80]))
    if bad:
        print(f"unparsed reports: {len(bad)} e.g. {bad[:3]}", flush=True)
    u = pl.DataFrame(units)
    u.write_parquet(UNITS_PATH)
    daily = (
        u.with_columns(
            (pl.col("forced_major_mw") + pl.col("forced_minor_mw")).alias("forced_mw"),
            (pl.col("out_since").dt.date() == pl.col("report_date")).alias("_new"),
        )
        .group_by("report_date")
        .agg(
            pl.col("forced_mw").sum().alias("out_forced_mw"),
            pl.col("planned_mw").sum().alias("out_planned_mw"),
            pl.col("is_rsd").sum().cast(pl.Float64).alias("out_rsd_units"),
            pl.col("forced_mw").filter(pl.col("_new")).sum().alias("out_new_forced_mw"),
            pl.len().alias("units_listed"),
        )
        .join(man.select("report_date", "last_modified_utc"), on="report_date", how="left")
        .sort("report_date")
        .with_columns(
            (pl.col("out_forced_mw") - pl.col("out_forced_mw").shift(1)).alias("out_forced_chg1"),
            ((pl.col("out_forced_mw") + pl.col("out_planned_mw")) - (pl.col("out_forced_mw") + pl.col("out_planned_mw")).shift(7)).alias("out_total_chg7"),
            pl.col("last_modified_utc").dt.convert_time_zone("Asia/Kolkata").dt.replace_time_zone(None).alias("published_ist"),
        )
    )
    daily.write_parquet(DAILY_PATH)
    return daily


def outage_features(dates: pl.Series | list[dt.date], cutoff: dt.time = dt.time(9, 30), day_offset: int = 0) -> pl.DataFrame:
    """Features per date t from the newest report published by `cutoff` IST on day t - day_offset (zero lookahead).

    MorningPulse: cutoff 09:30, offset 0 (the t-2 report).  OvernightJump: cutoff 23:05, offset 0 (the t-1 report)."""
    rep = pl.read_parquet(DAILY_PATH).filter(pl.col("published_ist").is_not_null()).sort("published_ist")
    rep = rep.with_columns(pl.col("report_date").cum_max().alias("_newest")).filter(pl.col("report_date") == pl.col("_newest"))
    d = pl.DataFrame({"date": pl.Series(dates).cast(pl.Date)}).with_columns(
        (pl.col("date").cast(pl.Datetime("us")) - pl.duration(days=day_offset) + pl.duration(hours=cutoff.hour, minutes=cutoff.minute)).alias("cutoff")
    ).sort("cutoff")
    return (d.join_asof(rep.select("published_ist", "report_date", *OUTAGE_FEATURE_COLS), left_on="cutoff", right_on="published_ist", strategy="backward")
            .with_columns((pl.col("date") - pl.col("report_date")).dt.total_days().alias("outage_report_age_days"))
            .drop("cutoff", "published_ist").sort("date"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--start", type=str, default=None)
    args = ap.parse_args()
    fetch_reports(dt.date.fromisoformat(args.start) if args.start else FIRST_DATE)
    daily = build()
    print(daily.tail(5).select("report_date", "published_ist", "out_forced_mw", "out_planned_mw", "out_rsd_units", "out_new_forced_mw"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
