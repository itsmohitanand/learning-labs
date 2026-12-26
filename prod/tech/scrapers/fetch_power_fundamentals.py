"""Daily fetch of public India power fundamentals (raw files kept; parquet rebuilt from them).

Sources
  NPP generation mix  GET npp.gov.in/dashBoard/demandmet2chartdata?date=YYYY-MM-DD   (thermal/gas/hydro/nuclear/solar/wind MW,
                      ~3-min, from 2025-10-01) and demandmet1chartdata (all-India demand met). The server sometimes returns a
                      partial or empty day: a day is kept as complete only when both series reach 23:00 IST; others are re-fetched.
  Grid-India files    POST webapi.grid-india.in/api/v1/file {_source: grdw, _type, _fileDate: FY "2026-27", _month: "00"}
                      -> webcdn.grid-india.in/<FilePath>.
      DEMAND_FORECAST   weekly all-India demand forecast PDF (Mon-Sun, out Thu/Fri). The chart is vector (matplotlib), so the
                        15-min curve is read back exactly from the PDF paths. Files before ~2025 (uploads/ paths) return 404.
      DAILY_PSP_REPORT  daily power supply position (xls from 2023, pdf in 2022). Downloaded only; parsed elsewhere.

Outputs (data/fundamentals/)
  npp_genmix/raw/YYYY-MM-DD.json, npp_genmix/npp_genmix.parquet (ts, series, mw), npp_genmix/npp_daily.parquet
  grid_india_dfc/raw/*.pdf, grid_india_dfc/demand_forecast.parquet (week_start, ts, block, demand_mw, published, title)
  grid_india_psp/YYYY_MM/*.xls|pdf, grid_india_psp/catalog.parquet

Usage
  uv run python -m prod.tech.scrapers.fetch_power_fundamentals                 # daily: last 7 days + gaps, current FY files
  uv run python -m prod.tech.scrapers.fetch_power_fundamentals --npp-start 2025-10-01 --fy 2025-26 2026-27   # backfill
"""

from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import polars as pl

from prod.tech.config import DATA_DIR, PSP_DIR

FUND_DIR = DATA_DIR / "fundamentals"
NPP_DIR = FUND_DIR / "npp_genmix"
DFC_DIR = FUND_DIR / "grid_india_dfc"
NPP_START = dt.date(2025, 10, 1)
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
UA = {"User-Agent": "Mozilla/5.0 (research data fetch)"}
GI_API = "https://webapi.grid-india.in/api/v1/file"
GI_CDN = "https://webcdn.grid-india.in/"


def _get(url: str, data: bytes | None = None, headers: dict | None = None, timeout: float = 60.0) -> bytes:
    req = urllib.request.Request(url, data=data, headers={**UA, **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _today_ist() -> dt.date:
    return dt.datetime.now(IST).date()


# ----------------------------------------------------------------------------------------------------------- NPP
def _npp_series(endpoint: str, day: dt.date) -> list[dict]:
    raw = _get(f"https://npp.gov.in/dashBoard/{endpoint}?date={day.isoformat()}", headers={"X-Requested-With": "XMLHttpRequest"})
    rows = json.loads(raw or b"[]")
    return [r for r in rows if dt.datetime.fromtimestamp(r["updated_on"] / 1000, IST).date() == day]


def _npp_complete(rec: dict, day: dt.date) -> bool:
    if day >= _today_ist():
        return False
    for key in ("genmix", "demand"):
        rows = rec.get(key) or []
        if not rows or dt.datetime.fromtimestamp(max(r["updated_on"] for r in rows) / 1000, IST).hour < 23:
            return False
    return True


def fetch_npp(start: dt.date, end: dt.date, delay: float = 1.0, tries: int = 3) -> tuple[int, int]:
    """Fetch every day in [start, end] not yet stored complete. Returns (complete, incomplete)."""
    (NPP_DIR / "raw").mkdir(parents=True, exist_ok=True)
    done = bad = 0
    day = start
    while day <= end:
        path = NPP_DIR / "raw" / f"{day.isoformat()}.json"
        old = json.loads(path.read_text()) if path.exists() else None
        if old and old.get("complete"):
            day += dt.timedelta(days=1)
            continue
        best = old
        for _ in range(tries):
            try:
                rec = {"genmix": _npp_series("demandmet2chartdata", day), "demand": _npp_series("demandmet1chartdata", day)}
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                print(f"  npp {day}: {exc}", flush=True)
                time.sleep(delay * 3)
                continue
            n = len(rec["genmix"]) + len(rec["demand"])
            if best is None or n > len(best.get("genmix", [])) + len(best.get("demand", [])):
                best = rec
            time.sleep(delay)
            if _npp_complete(rec, day):
                break
        if best is not None:
            best["complete"] = _npp_complete(best, day)
            best["fetched_at"] = dt.datetime.now(IST).isoformat(timespec="seconds")
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(best))
            tmp.replace(path)
            done += best["complete"]
            bad += not best["complete"]
        day += dt.timedelta(days=1)
    return done, bad


def build_npp() -> pl.DataFrame | None:
    rows = []
    for path in sorted((NPP_DIR / "raw").glob("*.json")):
        rec = json.loads(path.read_text())
        for r in rec.get("genmix", []):
            rows.append((r["updated_on"], r["name_of_data"].replace(" GENERATION", "").lower(), float(r["value_of_data"])))
        for r in rec.get("demand", []):
            rows.append((r["updated_on"], "demand", float(r["value_of_data"])))
    if not rows:
        return None
    long = (
        pl.DataFrame(rows, schema=["ms", "series", "mw"], orient="row")
        .with_columns(pl.from_epoch("ms", time_unit="ms").dt.replace_time_zone("UTC").dt.convert_time_zone("Asia/Kolkata")
                      .dt.replace_time_zone(None).alias("ts"))
        .unique(["ts", "series"]).sort("series", "ts").select("ts", "series", "mw")
    )
    long.write_parquet(NPP_DIR / "npp_genmix.parquet")
    # daily: time-weighted mean MW (energy MU = mean*24/1000), peak, evening 18-23h mean, coverage hours
    d = (
        long.with_columns(pl.col("ts").dt.date().alias("date"), pl.col("ts").dt.hour().alias("h"))
        .group_by("date", "series")
        .agg(pl.col("mw").mean().alias("mean"), pl.col("mw").max().alias("max"),
             pl.col("mw").filter(pl.col("h").is_between(18, 22)).mean().alias("eve"),
             pl.col("h").n_unique().alias("hours"))
    )
    wide = d.pivot(on="series", index="date", values=["mean", "max", "eve", "hours"]).sort("date")
    wide.write_parquet(NPP_DIR / "npp_daily.parquet")
    return wide


# ---------------------------------------------------------------------------------------------------- Grid-India
def fy_of(day: dt.date) -> str:
    y = day.year if day.month >= 4 else day.year - 1
    return f"{y}-{str(y + 1)[2:]}"


def gi_list(file_type: str, fy: str) -> list[dict]:
    body = json.dumps({"_source": "grdw", "_type": file_type, "_fileDate": fy, "_month": "00"}).encode()
    data = json.loads(_get(GI_API, data=body, headers={"Content-Type": "application/json"}))
    return [r for r in (data.get("retData") or []) if str(r.get("FilePath", "")).lower().endswith((".pdf", ".xls", ".xlsx"))]


def _gi_download(rec: dict, dest: Path, delay: float) -> str:
    if dest.exists() and dest.stat().st_size > 0:
        return "have"
    try:
        blob = _get(GI_CDN + rec["FilePath"])
    except urllib.error.HTTPError as exc:
        return f"http {exc.code}"
    except OSError as exc:  # URLError, timeouts, connection resets: skip, the next run retries
        return f"err {exc}"
    finally:
        time.sleep(delay)
    if blob[:5] not in (b"%PDF-", b"\xd0\xcf\x11\xe0\xa1") and blob[:2] != b"PK":
        return "not a file"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(blob)
    tmp.replace(dest)
    return "new"


def fetch_grid_india(fys: list[str], delay: float = 0.5) -> dict:
    stats: dict[str, dict] = {}
    cat_rows = []
    for ftype in ("DEMAND_FORECAST", "DAILY_PSP_REPORT"):
        st = stats.setdefault(ftype, {})
        for fy in fys:
            try:
                recs = gi_list(ftype, fy)
            except (OSError, json.JSONDecodeError) as exc:
                print(f"  list {ftype} {fy} failed: {exc}", flush=True)
                continue
            def stem(r: dict) -> str:
                return re.sub(r"(_\d+)?\.(pdf|xlsx?)$", "", urllib.parse.unquote(r["FilePath"].rsplit("/", 1)[-1]).strip(), flags=re.I)
            have_xls = {stem(r) for r in recs if r["FilePath"].lower().endswith((".xls", ".xlsx"))}
            for rec in recs:
                name = urllib.parse.unquote(rec["FilePath"].rsplit("/", 1)[-1]).strip()
                if ftype == "DEMAND_FORECAST":
                    dest = DFC_DIR / "raw" / name.replace(" ", "_")
                else:
                    m = re.match(r"(\d\d)\.(\d\d)\.(\d\d)", name)
                    if not m:
                        continue
                    if name.lower().endswith(".pdf") and stem(rec) in have_xls:  # prefer the xls when both exist
                        continue
                    dest = PSP_DIR / f"20{m.group(3)}_{m.group(2)}" / name
                res = _gi_download(rec, dest, delay)
                key = res.split()[0] if not res.startswith("http") else res
                st[key] = st.get(key, 0) + 1
                cat_rows.append({"file_type": ftype, "fy": fy, "title": rec.get("Title_"), "file_path": rec["FilePath"],
                                 "published": rec.get("Field2"), "local": str(dest.relative_to(DATA_DIR)) if dest.exists() else None,
                                 "status": res})
    if cat_rows:
        cat = pl.DataFrame(cat_rows)
        for ftype, sub in cat.group_by("file_type"):
            out = (DFC_DIR if ftype[0] == "DEMAND_FORECAST" else PSP_DIR) / "catalog.parquet"
            if out.exists():
                sub = pl.concat([pl.read_parquet(out).filter(~pl.col("file_path").is_in(sub["file_path"])), sub], how="diagonal_relaxed")
            sub.sort("file_path").write_parquet(out)
    return stats


# ------------------------------------------------------------------------------------- weekly demand forecast PDF
_MONTHS = {m: i + 1 for i, m in enumerate("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split())}


def _path_points(obj, raw) -> np.ndarray:
    a, b, c, d, e, f = obj.get_matrix().get()
    out = []
    for i in range(raw.FPDFPath_CountSegments(obj.raw)):
        seg = raw.FPDFPath_GetPathSegment(obj.raw, i)
        x, y = ctypes.c_float(), ctypes.c_float()
        raw.FPDFPathSegment_GetPoint(seg, x, y)
        out.append((a * x.value + c * y.value + e, b * x.value + d * y.value + f))
    return np.asarray(out)


def parse_forecast_pdf(path: Path) -> pl.DataFrame:
    """15-min all-India demand forecast for the 7 days of one weekly PDF, read from the vector chart."""
    import pypdfium2 as pdfium
    import pypdfium2.raw as raw

    m = re.search(r"(\d{1,2})-([A-Za-z]{3})-(\d{4})_to_(\d{1,2})-([A-Za-z]{3})-(\d{4})", path.name)
    if not m:
        raise ValueError(f"no week in file name: {path.name}")
    start = dt.date(int(m.group(3)), _MONTHS[m.group(2).title()], int(m.group(1)))
    pdf = pdfium.PdfDocument(str(path))
    page = max((pdf[i] for i in range(len(pdf))),  # the chart page: the one with the most drawn paths
               key=lambda pg: sum(o.type == raw.FPDF_PAGEOBJ_PATH for o in pg.get_objects(max_depth=5)))
    objs = list(page.get_objects(max_depth=5))
    tp = page.get_textpage()
    yticks = []
    for o in objs:
        if o.type == raw.FPDF_PAGEOBJ_TEXT:
            n = raw.FPDFTextObj_GetText(o.raw, tp.raw, None, 0)
            buf = (ctypes.c_ushort * max(n, 1))()
            raw.FPDFTextObj_GetText(o.raw, tp.raw, buf, n)
            t = bytes(buf).decode("utf-16-le", "ignore").rstrip("\x00").strip()
            if re.fullmatch(r"\d{5,6}", t):
                left, bottom, right, top = o.get_bounds()
                yticks.append((float(t), (bottom + top) / 2))
    paths = [o for o in objs if o.type == raw.FPDF_PAGEOBJ_PATH]
    pts = [_path_points(o, raw) for o in paths]
    # gridlines: 2-point paths, horizontal (same y) or vertical (same x)
    hgrid = sorted({round(p[0, 1], 2) for p in pts if len(p) == 2 and abs(p[0, 1] - p[1, 1]) < 0.01 and abs(p[0, 0] - p[1, 0]) > 100})
    # day ticks: the short vertical marks under the x axis (the long verticals include the plot frame)
    vgrid = sorted({round(p[0, 0], 2) for p in pts if len(p) == 2 and abs(p[0, 0] - p[1, 0]) < 0.01 and 1 < abs(p[0, 1] - p[1, 1]) < 10})
    if len(yticks) < 2:
        raise ValueError("y axis labels not found")
    def snap(y: float) -> float:  # a label sits on its gridline; older Excel charts have no gridline paths
        g = min(hgrid, key=lambda g: abs(g - y)) if hgrid else y
        return g if abs(g - y) < 6 else y
    ty = np.array([(v, snap(y)) for v, y in yticks])
    slope, icpt = np.polyfit(ty[:, 1], ty[:, 0], 1)  # MW per point
    # the forecast line: the red stroked path with the most points
    def is_red(o) -> bool:
        r, g, b, a = (ctypes.c_uint() for _ in range(4))
        raw.FPDFPageObj_GetStrokeColor(o.raw, r, g, b, a)
        return r.value > 180 and g.value < 80 and b.value < 80
    line = max((p for o, p in zip(paths, pts) if is_red(o) and len(p) > 100), key=len, default=None)
    if line is None:
        raise ValueError("forecast line not found")
    x0 = vgrid[0] if vgrid else line[:, 0].min()
    day_w = float(np.median(np.diff(vgrid))) if len(vgrid) >= 3 else (line[:, 0].max() - line[:, 0].min()) / 7
    xs = x0 + np.arange(7 * 96) / 96 * day_w
    order = np.argsort(line[:, 0])
    lx, ly = line[order, 0], line[order, 1] * slope + icpt
    mw = np.interp(xs, lx, ly)
    mw[(xs < lx[0] - day_w / 96) | (xs > lx[-1] + day_w / 96)] = np.nan  # more than one block beyond the drawn line
    ts = [dt.datetime.combine(start, dt.time()) + dt.timedelta(minutes=15 * i) for i in range(7 * 96)]
    return pl.DataFrame({"week_start": [start] * len(ts), "ts": ts, "block": [i % 96 for i in range(len(ts))], "demand_mw": mw})


def build_forecasts() -> pl.DataFrame | None:
    cat_path = DFC_DIR / "catalog.parquet"
    pub = {}
    if cat_path.exists():
        for r in pl.read_parquet(cat_path).iter_rows(named=True):
            if r["local"]:
                pub[Path(r["local"]).name] = (r["published"], r["title"])
    frames = []
    for path in sorted((DFC_DIR / "raw").glob("*.pdf")):
        try:
            df = parse_forecast_pdf(path)
        except Exception as exc:  # noqa: BLE001 - one bad file must not stop the rest
            print(f"  forecast parse failed {path.name}: {exc}", flush=True)
            continue
        p, title = pub.get(path.name, (None, None))
        frames.append(df.with_columns(pl.lit(p).alias("published"), pl.lit(title).alias("title")))
    if not frames:
        return None
    out = pl.concat(frames).with_columns(pl.col("published").str.to_date("%Y-%m-%d", strict=False)).sort("week_start", "ts")
    out.write_parquet(DFC_DIR / "demand_forecast.parquet")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npp-start", type=dt.date.fromisoformat, help="first NPP day (default: 7 days ago; gaps are always retried)")
    ap.add_argument("--npp-end", type=dt.date.fromisoformat)
    ap.add_argument("--fy", nargs="*", help='Grid-India financial years, e.g. 2025-26 2026-27 (default: current, plus last in April)')
    ap.add_argument("--skip-npp", action="store_true")
    ap.add_argument("--skip-grid-india", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    today = _today_ist()
    if not a.skip_npp:
        end = a.npp_end or today - dt.timedelta(days=1)
        start = a.npp_start or today - dt.timedelta(days=7)
        gaps = [dt.date.fromisoformat(p.stem) for p in (NPP_DIR / "raw").glob("*.json") if not json.loads(p.read_text()).get("complete")]
        start = min([start, *[g for g in gaps if g >= NPP_START]])
        ok, bad = fetch_npp(max(start, NPP_START), end)
        wide = build_npp()
        print(f"NPP {start}..{end}: complete {ok}, incomplete {bad}; table {wide.height if wide is not None else 0} days [{time.time() - t0:.0f}s]", flush=True)
    if not a.skip_grid_india:
        fys = a.fy or sorted({fy_of(today), fy_of(today - dt.timedelta(days=45))})
        st = fetch_grid_india(fys)
        fc = build_forecasts()
        print(f"Grid-India {fys}: {st}; forecast weeks {fc['week_start'].n_unique() if fc is not None else 0} [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
