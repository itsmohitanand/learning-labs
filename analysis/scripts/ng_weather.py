"""Natural gas vs US weather-forecast revisions: can the daily change in forecast US heating demand predict MCX NG?

Data
  * MCX NATURALGAS continuous front month, daily OHLC (Dhan historical, expiry_code 0 and 1 for roll detection), 2022->.
  * Open-Meteo previous-runs (archived forecasts, zero lookahead), 15 US gas-heating cities, temperature_2m_previous_day1..7.
    Gas-weighted HDD (65F) per target day and forecast lead.
Signal (issued on day t, from model runs during t UTC):
  R_t = sum_{k=1..6} [HDD(target t+k, issued t) - HDD(target t+k, issued t-1)]     (cold revision > 0 = bullish)
Tests
  * contemporaneous: R_t vs close(t-1)->close(t) MCX move  (does the market react to it at all?)
  * tradeable: R_t vs close(t)->close(t+1) and close(t+1)->close(t+2)  (MCX close 23:30 IST; runs up to 18Z t are out by then
    except the 18Z run ~04:00 IST: close(t) entry is slightly early, close(t+1) is safe)
  * winter (Nov-Mar) vs summer, a simple sign rule with costs.

  uv run python -m analysis.scripts.ng_weather
"""

from __future__ import annotations

import datetime as dt
import io
import json
import time
import urllib.parse
import urllib.request

import numpy as np
import polars as pl

from prod.tech.config import DATA_DIR

OUT = DATA_DIR / "weather" / "us_gas"
# city, lat, lon, weight (rough residential/commercial gas-heating weight: metro population in the gas-heating belt)
CITIES = [("Chicago", 41.88, -87.63, 9.5), ("NewYork", 40.71, -74.01, 19.5), ("Boston", 42.36, -71.06, 4.9),
          ("Philadelphia", 39.95, -75.17, 6.2), ("Detroit", 42.33, -83.05, 4.3), ("Minneapolis", 44.98, -93.27, 3.7),
          ("Columbus", 39.96, -83.00, 2.1), ("Pittsburgh", 40.44, -79.99, 2.4), ("Washington", 38.91, -77.04, 6.3),
          ("Indianapolis", 39.77, -86.16, 2.1), ("Milwaukee", 43.04, -87.91, 1.6), ("Cleveland", 41.50, -81.69, 2.1),
          ("Atlanta", 33.75, -84.39, 3.0), ("Dallas", 32.78, -96.80, 3.0), ("Denver", 39.74, -104.99, 2.0)]
LEADS = range(1, 8)


def fetch_weather(start="2022-01-01", end=None) -> pl.DataFrame:
    path = OUT / "us_prevruns_hdd.parquet"
    if path.exists():
        return pl.read_parquet(path)
    end = end or (dt.date.today() - dt.timedelta(days=1)).isoformat()
    frames = []
    for name, lat, lon, w in CITIES:
        q = urllib.parse.urlencode({"latitude": lat, "longitude": lon, "start_date": start, "end_date": end, "timezone": "UTC",
                                    "temperature_unit": "fahrenheit",
                                    "hourly": ",".join(f"temperature_2m_previous_day{k}" for k in LEADS)})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(f"https://previous-runs-api.open-meteo.com/v1/forecast?{q}", timeout=120) as r:
                    js = json.loads(r.read())
                break
            except Exception as exc:  # noqa: BLE001
                print(f"  {name}: {exc}; retry"); time.sleep(20 * (attempt + 1))
        else:
            raise RuntimeError(f"weather fetch failed for {name}")
        h = pl.DataFrame({"t": js["hourly"]["time"], **{f"k{k}": js["hourly"][f"temperature_2m_previous_day{k}"] for k in LEADS}},
                         schema_overrides={f"k{k}": pl.Float64 for k in LEADS})
        d = (h.with_columns(pl.col("t").str.slice(0, 10).str.to_date().alias("target"))
             .group_by("target").agg([pl.col(f"k{k}").mean() for k in LEADS])
             .with_columns(pl.lit(name).alias("city"), pl.lit(w).alias("w")))
        frames.append(d)
        print(f"  {name}: {d.height} days", flush=True)
        time.sleep(3)
    W = pl.concat(frames)
    # gas-weighted HDD per target day and lead
    out = W.group_by("target").agg([((65 - pl.col(f"k{k}")).clip(lower_bound=0) * pl.col("w")).sum().truediv(pl.col("w").sum()).alias(f"hdd{k}")
                                    for k in LEADS]).sort("target")
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_parquet(path)
    return out


def fetch_ng() -> pl.DataFrame:
    path = OUT / "mcx_ng_continuous.parquet"
    if path.exists():
        return pl.read_parquet(path)
    from prod.tech.excom import SCRIP_MASTER_URL, DhanExCom
    raw = urllib.request.urlopen(urllib.request.Request(SCRIP_MASTER_URL, headers={"User-Agent": "Mozilla/5.0"}), timeout=60).read()
    sm = pl.read_csv(io.BytesIO(raw), infer_schema_length=1000, ignore_errors=True)
    sid = str(sm.filter((pl.col("SEM_EXM_EXCH_ID") == "MCX") & pl.col("SEM_TRADING_SYMBOL").str.starts_with("NATURALGAS-")
                        & pl.col("SEM_TRADING_SYMBOL").str.ends_with("-FUT")).sort("SEM_EXPIRY_DATE")["SEM_SMST_SECURITY_ID"][0])
    cl = DhanExCom()._client
    out = []
    for ec in (0, 1):
        d = cl.historical_daily_data(sid, "MCX_COMM", "FUTCOM", "2022-01-01", dt.date.today().isoformat(), expiry_code=ec)["data"]
        out.append(pl.DataFrame({"ts": d["timestamp"], f"o{ec}": d["open"], f"c{ec}": d["close"], f"v{ec}": d["volume"]}))
    ng = (out[0].join(out[1], on="ts").with_columns(pl.from_epoch(pl.col("ts").cast(pl.Int64), time_unit="s")
          .dt.replace_time_zone("UTC").dt.convert_time_zone("Asia/Kolkata").dt.date().alias("day")).drop("ts").sort("day"))
    ng.write_parquet(path)
    return ng


def main() -> None:
    print("fetching / loading data")
    W = fetch_weather()
    ng = fetch_ng()
    # roll-safe daily log returns of the front contract: on a roll day the front series jumps to the old 2nd month
    ng = ng.with_columns(pl.col("c0").shift(1).alias("p0"), pl.col("c1").shift(1).alias("p1"))
    roll = ((pl.col("c0") - pl.col("p0")) - (pl.col("c1") - pl.col("p1"))).abs() > 0.5 * (pl.col("p1") - pl.col("p0")).abs().clip(lower_bound=1.0)
    ng = ng.with_columns(roll.alias("roll")).with_columns(
        pl.when(pl.col("roll")).then((pl.col("c0") / pl.col("p1")).log()).otherwise((pl.col("c0") / pl.col("p0")).log()).alias("ret"),
        (pl.col("c0") / pl.col("o0")).log().alias("ret_oc"))
    print(f"MCX NG {ng.height} days {ng['day'].min()} -> {ng['day'].max()}, roll days detected {int(ng['roll'].sum())}, daily vol {ng['ret'].std() * 100:.2f}%")

    # revision issued on day t: forecast for t+k issued t (= previous_day k at target t+k) minus issued t-1 (previous_day k+1)
    Wt = W.with_columns(pl.col("target").alias("t"))
    parts = []
    for k in range(1, 7):
        parts.append(W.select((pl.col("target") - pl.duration(days=k)).alias("issue"), (pl.col(f"hdd{k}") - pl.col(f"hdd{k + 1}")).alias(f"r{k}")))
    R = parts[0]
    for p in parts[1:]:
        R = R.join(p, on="issue", how="inner")
    R = R.with_columns(pl.sum_horizontal([f"r{k}" for k in range(1, 7)]).alias("R")).select("issue", "R").sort("issue")
    print(f"revision series {R.height} days {R['issue'].min()} -> {R['issue'].max()}, sd {R['R'].std():.2f} HDD")

    # align: for each MCX day t, R issued on the previous calendar day(s) up to t-1 (sum over weekend/holiday gaps)
    days = ng["day"].to_list()
    rmap = dict(zip(R["issue"].to_list(), R["R"].to_list()))
    def rev_between(a: dt.date, b: dt.date) -> float | None:   # sum of R issued on days a..b inclusive
        vals = [rmap.get(a + dt.timedelta(days=i)) for i in range((b - a).days + 1)]
        vals = [v for v in vals if v is not None]
        return float(np.sum(vals)) if vals else None
    rows = []
    for i in range(1, len(days) - 2):
        t, tp = days[i], days[i - 1]
        rows.append({"day": t, "R_same": rev_between(tp, t - dt.timedelta(days=1)) ,   # issued after the previous close day up to t-1
                     "R_t": rev_between(tp + dt.timedelta(days=1), t),                # issued on the days since the last session, incl. t
                     "ret_t": ng["ret"][i], "ret_t1": ng["ret"][i + 1], "ret_t2": ng["ret"][i + 2]})
    D = pl.DataFrame(rows).drop_nulls().with_columns(pl.col("day").dt.month().is_in([11, 12, 1, 2, 3]).alias("winter"))
    print(f"aligned {D.height} days ({int(D['winter'].sum())} winter)\n")

    def corr(df, a, b):
        return float(np.corrcoef(df[a].to_numpy(), df[b].to_numpy())[0, 1])
    for name, sub in (("all", D), ("winter Nov-Mar", D.filter(pl.col("winter"))), ("summer Apr-Oct", D.filter(~pl.col("winter")))):
        n = sub.height
        print(f"{name:16s} n={n:4d}  corr(R issued t, move close t-1 -> t)  {corr(sub, 'R_t', 'ret_t'):+.3f}  [market reaction, partly same-day]")
        print(f"{'':16s}         corr(R issued t, move close t -> t+1)  {corr(sub, 'R_t', 'ret_t1'):+.3f}  [tradeable at close t]")
        print(f"{'':16s}         corr(R issued t, move close t+1 -> t+2) {corr(sub, 'R_t', 'ret_t2'):+.3f}  [safely tradeable]")
        print(f"{'':16s}         (1/sqrt(n) = {1 / np.sqrt(n):.3f} is the noise level)")

    # simple rule: winter, |R| above its expanding 70th percentile, follow sign for 1 day from close t; cost 0.10% round trip
    print("\nRule: winter only, |R| above expanding 70th percentile, trade sign(R) close t -> close t+1, cost 0.10% round trip")
    Wd = D.filter(pl.col("winter")).sort("day")
    a = np.abs(Wd["R_t"].to_numpy()); thr = np.array([np.quantile(a[:i], 0.7) if i >= 60 else np.inf for i in range(len(a))])
    side = np.sign(Wd["R_t"].to_numpy()) * (a > thr)
    for lag, col in ((1, "ret_t1"), (2, "ret_t2")):
        pnl = side * Wd[col].to_numpy() - np.abs(side) * 0.0010
        tr = side != 0
        yr = Wd["day"].dt.year().to_numpy()
        by = {int(y): round(float(pnl[(yr == y) & tr].sum()) * 100, 1) for y in np.unique(yr[tr])}
        print(f"  entry lag {lag}: trades {int(tr.sum())}, mean {pnl[tr].mean() * 1e4:+.1f} bp/trade, hit {np.mean(pnl[tr] > 0) * 100:.0f}%, "
              f"t {pnl[tr].mean() / (pnl[tr].std() / np.sqrt(tr.sum())):+.2f}, total {pnl[tr].sum() * 100:+.1f}% | by year {by}")


if __name__ == "__main__":
    main()
