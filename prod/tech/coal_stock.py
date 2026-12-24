"""CEA Daily Coal Stock Report (hosted on npp.gov.in) -> national coal-stock features, zero lookahead.

Each report is "as on" day D (plant-wise stock, daily requirement, receipt & consumption) and is published on
D+1 (sometimes D+2), usually 14:00-18:00 IST. The HTTP Last-Modified of each file is kept as its publish time,
so a feature row only sees reports that were actually online at its cutoff.

MorningPulse cutoff: the prediction at 10:00 IST on day t uses the 18:00 IST snapshot of day t-1, i.e. the
latest report whose publish time <= (t-1) 18:00 IST.

  uv run python -m prod.tech.coal_stock            # fetch new reports + rebuild coal_daily.parquet
"""

from __future__ import annotations

import argparse
import datetime as dt
import email.utils
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl

from prod.tech.config import DATA_DIR

COAL_DIR = DATA_DIR / "fundamentals" / "coal_stock"
RAW_DIR = COAL_DIR / "raw"
MANIFEST_PATH = COAL_DIR / "manifest.parquet"
DAILY_PATH = COAL_DIR / "coal_daily.parquet"
BASE_URL = "https://npp.gov.in/public-reports/cea/daily/fuel"
FIRST_DATE = dt.date(2022, 4, 1)
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
SNAPSHOT_TIME = dt.time(18, 0)  # 6 pm IST on day t-1 feeds the 10:00 prediction on day t

COAL_FEATURE_COLS: list[str] = [
    "coal_days_cover",   # national stock / daily requirement (days)
    "coal_days_chg7",    # change in days of cover vs 7 reports earlier
    "coal_pct_norm",     # stock / normative stock requirement
    "coal_crit_share",   # capacity share of plants flagged critical
    "coal_cons_vs_ma7",  # day's coal consumption vs its 7-report mean - 1 (thermal-burn proxy)
    "coal_net_flow_kt",  # receipt - consumption of the day ('000 t)
]

_MANIFEST_SCHEMA = {"report_date": pl.Date, "ext": pl.String, "status": pl.Int32, "last_modified_utc": pl.Datetime("us", "UTC"), "size": pl.Int64}


def _url(d: dt.date, ext: str) -> str:
    return f"{BASE_URL}/{d:%d-%m-%Y}/dailyCoal1-{d:%Y-%m-%d}.{ext}"


XLS_FROM = dt.date(2024, 6, 1)  # .xlsx before ~June 2024, .xls (JasperReports) after


def _get(d: dt.date) -> dict:
    """Fetch one day's report (or just its headers if already on disk); its Last-Modified is the publish time."""
    exts = ("xls", "xlsx") if d >= XLS_FROM else ("xlsx", "xls")
    for ext in exts:
        out = RAW_DIR / f"dailyCoal1-{d:%Y-%m-%d}.{ext}"
        for attempt in range(3):
            try:
                head = urllib.request.Request(_url(d, ext), method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(head, timeout=20) as r:
                    lm, size = r.headers.get("Last-Modified"), int(r.headers.get("Content-Length") or -1)
                if not (out.exists() and out.stat().st_size == size):  # missing or partial -> download
                    req = urllib.request.Request(_url(d, ext), headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=30) as r:
                        body = r.read()
                    tmp = out.with_suffix(out.suffix + ".part")
                    tmp.write_bytes(body)
                    tmp.replace(out)
                    size = len(body)
                return {"report_date": d, "ext": ext, "status": 200,
                        "last_modified_utc": email.utils.parsedate_to_datetime(lm) if lm else None, "size": size}
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    break
                time.sleep(2.0 * (attempt + 1))
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                time.sleep(2.0 * (attempt + 1))
    return {"report_date": d, "ext": None, "status": 404, "last_modified_utc": None, "size": 0}


def _save_manifest(man: pl.DataFrame) -> None:
    tmp = MANIFEST_PATH.with_suffix(".tmp")
    man.sort("report_date").write_parquet(tmp)
    tmp.replace(MANIFEST_PATH)


def fetch_reports(start: dt.date = FIRST_DATE, end: dt.date | None = None, workers: int = 6, recheck_days: int = 10) -> pl.DataFrame:
    """Fetch missing reports into RAW_DIR, saving the manifest every 50 dates. Re-runnable: done dates are skipped."""
    end = end or dt.date.today()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    man = pl.read_parquet(MANIFEST_PATH) if MANIFEST_PATH.exists() else pl.DataFrame(schema=_MANIFEST_SCHEMA)
    have = set(man.filter(pl.col("status") == 200)["report_date"].to_list())
    stale_404 = set(man.filter((pl.col("status") != 200) & (pl.col("report_date") < end - dt.timedelta(days=recheck_days)))["report_date"].to_list())
    todo = [start + dt.timedelta(days=i) for i in range((end - start).days + 1)]
    todo = [d for d in todo if d not in have and d not in stale_404]
    if not todo:
        return man
    print(f"Fetching {len(todo)} CEA daily coal reports ({todo[0]} -> {todo[-1]}) ...", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for k in range(0, len(todo), 50):
            chunk = todo[k:k + 50]
            new = pl.DataFrame(list(ex.map(_get, chunk)), schema=_MANIFEST_SCHEMA)
            man = pl.concat([man.filter(~pl.col("report_date").is_in(chunk)), new])
            _save_manifest(man)
            print(f"  {min(k + 50, len(todo))}/{len(todo)} up to {chunk[-1]} ok={int((new['status'] == 200).sum())} [{time.time() - t0:.0f}s]", flush=True)
    return man.sort("report_date")


def _num(v: object) -> float | None:
    if v is None:
        return None
    s = str(v).strip().replace(",", "").rstrip("%")
    try:
        return float(s)
    except ValueError:
        return None


def parse_report(path: Path) -> dict:
    """National totals from the plant rows of one report (columns located by header text; both file formats)."""
    df = pl.read_excel(path, engine="calamine", has_header=False, infer_schema_length=0)
    rows = df.rows()
    h = next(i for i, r in enumerate(rows) if any(v and "capacity" in str(v).lower() for v in r))
    hdr = [str(v or "").lower() for v in rows[h]]

    def col(pred) -> int:
        return next(j for j, t in enumerate(hdr) if pred(t))

    c_cap = col(lambda t: "capacity" in t)
    c_name = col(lambda t: "name of thermal" in t)
    c_req = col(lambda t: "requirement" in t and "normative" not in t)
    # "Normative Stock Required (In '000 Tonnes)" or "(TT)" (thousand tonnes) in late-2025+ layouts
    c_norm = col(lambda t: t.startswith("normative") and ("000" in t or "(tt)" in t))
    c_crit = col(lambda t: "critical" in t and "reason" not in t)
    c_rcpt = col(lambda t: "receipt" in t)
    c_cons = col(lambda t: "consumption" in t)
    # Actual stock: the "Total" sub-column of the Indigenous/Import/Total split (1-2 rows under the header, from
    # late Apr 2022), else the single "Actual Stock" column (early Apr 2022)
    c_act = col(lambda t: t.startswith("actual stock"))
    c_stock = next((j for r in rows[h + 1:h + 4] for j, v in enumerate(r)
                    if j >= c_act and str(v or "").strip().lower() == "total"), c_act)

    cap = req = norm = stock = rcpt = cons = crit_cap = 0.0
    n = 0
    for r in rows[h + 2:]:
        serial, c, name = _num(r[0]), _num(r[c_cap]), r[c_name]
        if serial is None or serial != int(serial) or not c or c <= 0 or not name or not str(name).strip() or _num(name) is not None:
            continue  # subtotal / summary / header rows, and the column-number row (1, 2, 3, ...) under the header
        n += 1
        cap += c
        req += _num(r[c_req]) or 0.0
        norm += _num(r[c_norm]) or 0.0
        stock += _num(r[c_stock]) or 0.0
        rcpt += _num(r[c_rcpt]) or 0.0
        cons += _num(r[c_cons]) or 0.0
        if r[c_crit] is not None and "*" in str(r[c_crit]):
            crit_cap += c
    # The report's own grand total: the "ALL PLANTS" summary row lists capacity, daily requirement, stock in order
    rep_cap = rep_stock = None
    for r in rows[h + 2:]:
        k = next((j for j, v in enumerate(r) if v is not None and str(v).strip().upper() == "ALL PLANTS"), None)
        if k is not None:
            nums = [x for x in (_num(v) for v in r[k + 1:]) if x is not None]
            if len(nums) >= 3:
                rep_cap, rep_stock = nums[0], nums[2]
            break
    return {"n_plants": n, "capacity_mw": cap, "daily_req_kt": req, "normative_kt": norm, "stock_kt": stock,
            "receipt_kt": rcpt, "consumption_kt": cons, "critical_cap_mw": crit_cap,
            "report_capacity_mw": rep_cap, "report_stock_kt": rep_stock}


def build_coal_daily() -> pl.DataFrame:
    """Parse every downloaded report -> one row per report date with its publish time (IST, naive)."""
    man = pl.read_parquet(MANIFEST_PATH).filter(pl.col("status") == 200).sort("report_date")
    rows = []
    for d, ext, lm in man.select("report_date", "ext", "last_modified_utc").iter_rows():
        try:
            rec = parse_report(RAW_DIR / f"dailyCoal1-{d:%Y-%m-%d}.{ext}")
        except Exception as exc:  # a malformed file is skipped, not fatal
            print(f"  parse failed {d}: {exc}", flush=True)
            continue
        if rec["n_plants"] < 100 or rec["daily_req_kt"] <= 0:
            print(f"  implausible report {d}: {rec}", flush=True)
            continue
        if rec["report_stock_kt"] is not None and abs(rec["stock_kt"] - rec["report_stock_kt"]) > 0.5:
            print(f"  {d}: plant-row stock {rec['stock_kt']:.2f} != report total {rec['report_stock_kt']:.2f} kt", flush=True)
        rec["report_date"] = d
        rec["published_ist"] = lm.astimezone(IST).replace(tzinfo=None) if lm else None
        rows.append(rec)
    out = pl.DataFrame(rows).with_columns(pl.col("published_ist").cast(pl.Datetime("us"))).sort("report_date")
    tmp = DAILY_PATH.with_suffix(".tmp")
    out.write_parquet(tmp)
    tmp.replace(DAILY_PATH)
    return out


def coal_features(dates: pl.Series | list[dt.date], daily: pl.DataFrame | None = None) -> pl.DataFrame:
    """Coal features per trade date t from the latest report published by 18:00 IST on t-1 (zero lookahead)."""
    daily = daily if daily is not None else pl.read_parquet(DAILY_PATH)
    rep = (
        daily.filter(pl.col("published_ist").is_not_null())
        .sort("report_date")
        .with_columns(
            (pl.col("stock_kt") / pl.col("daily_req_kt")).alias("coal_days_cover"),
            (pl.col("stock_kt") / pl.col("normative_kt")).alias("coal_pct_norm"),
            (pl.col("critical_cap_mw") / pl.col("capacity_mw")).alias("coal_crit_share"),
            (pl.col("consumption_kt") / pl.col("consumption_kt").rolling_mean(7) - 1.0).alias("coal_cons_vs_ma7"),
            (pl.col("receipt_kt") - pl.col("consumption_kt")).alias("coal_net_flow_kt"),
        )
        .with_columns((pl.col("coal_days_cover") - pl.col("coal_days_cover").shift(7)).alias("coal_days_chg7"))
        # a report becomes usable once published; if a later-dated report was published earlier, keep the newest date
        .sort("published_ist")
        .with_columns(pl.col("report_date").cum_max().alias("_newest"))
        .filter(pl.col("report_date") == pl.col("_newest"))
        .select("published_ist", "report_date", *COAL_FEATURE_COLS)
    )
    d = pl.DataFrame({"date": pl.Series(dates).cast(pl.Date)}).with_columns(
        (pl.col("date").cast(pl.Datetime("us")) - pl.duration(days=1) + pl.duration(hours=SNAPSHOT_TIME.hour, minutes=SNAPSHOT_TIME.minute)).alias("cutoff")
    ).sort("cutoff")
    out = d.join_asof(rep, left_on="cutoff", right_on="published_ist", strategy="backward")
    return out.with_columns((pl.col("date") - pl.col("report_date")).dt.total_days().alias("coal_report_age_days")).drop("cutoff", "published_ist").sort("date")


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch CEA daily coal stock reports and rebuild coal_daily.parquet")
    ap.add_argument("--start", default=FIRST_DATE.isoformat())
    ap.add_argument("--no-fetch", action="store_true", help="Only re-parse downloaded files")
    args = ap.parse_args()
    if not args.no_fetch:
        fetch_reports(dt.date.fromisoformat(args.start))
    daily = build_coal_daily()
    print(f"coal_daily: {daily.height} reports {daily['report_date'].min()} -> {daily['report_date'].max()} -> {DAILY_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
