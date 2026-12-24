"""Local only: run the MorningPulse SHAP explanation with N seeds and plot the spread (research).

Each seed changes the SHAP sampling (random permutations and the 64 background days); the model is fixed.
Bars: mean contribution to mu over seeds; whiskers: ±1 sd across seeds; dots: each seed's value.
Writes data/datasets/shap_seeds_<date>.{json,html} (self-contained SVG, no plotting dependency).

  uv run python -m analysis.scripts.shap_seed_plot [--date 2026-12-24] [--seeds 10] [--pairs 100]
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import time

import numpy as np
import polars as pl

from prod.quant.explain import explain_forecast
from prod.quant.features import build_feature_table
from prod.quant.models import DeltaDAMModel
from prod.tech.config import DATA_DIR, IEX_DIR, MODEL_ARTIFACT_DIR, PSP_DIR, WEATHER_DIR
from prod.tech.data_feeds import load_iex_bundle, load_psp_weighted_weather


def render(day: dt.date, runs: list[dict], top: int = 16) -> str:
    names = [d["name"] for d in runs[0]["display"]]
    vals = {n: np.array([next(d["mu"] for d in r["display"] if d["name"] == n) for r in runs]) for n in names}
    pv = {n: np.array([next(d["p_up"] for d in r["display"] if d["name"] == n) for r in runs]) for n in names}
    shown = {n: next(d["value"] for d in runs[0]["display"] if d["name"] == n) for n in names}
    order = sorted(names, key=lambda n: -abs(vals[n].mean()))
    rest = order[top:]
    order = order[:top]
    rest_sum = np.sum([vals[n] for n in rest], axis=0) if rest else np.zeros(len(runs))
    raw = max(abs(vals[n].mean()) + vals[n].std() for n in order) * 1.08
    step = next(st for st in (25, 50, 100, 150, 200, 250, 500, 1000) if raw / 4 <= st)
    lim = 4 * step
    w_label, w_plot, w_num, row_h, top_pad = 330, 560, 200, 30, 70
    width = w_label + w_plot + w_num + 20
    height = top_pad + row_h * (len(order) + 1) + 70
    x0 = w_label + w_plot / 2
    sx = (w_plot / 2) / lim
    mu = runs[0]["mu"]
    base = np.array([r["base_mu"] for r in runs])
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" font-family="-apple-system,Segoe UI,sans-serif" font-size="13">',
           f'<rect width="{width}" height="{height}" fill="#fff"/>',
           f'<text x="16" y="26" font-size="16" font-weight="700">Why the forecast for {day + dt.timedelta(days=1):%a %d %b} is {mu:+,.0f} ₹/MWh (ΔDAM vs {day:%d %b})</text>',
           f'<text x="16" y="48" fill="#555">Average day {base.mean():+,.0f} (seed spread ±{base.std():.0f}) → today {mu:+,.0f}. SHAP over the whole model (XGBoost + NN → CFM), '
           f'{len(runs)} seeds × {runs[0]["n_permutations"]} permutations, 64 background days each.</text>']
    for k in range(-4, 5):
        v = lim * k / 4
        x = x0 + v * sx
        out.append(f'<line x1="{x:.1f}" y1="{top_pad - 8}" x2="{x:.1f}" y2="{height - 50}" stroke="{"#999" if k == 0 else "#eee"}"/>')
        out.append(f'<text x="{x:.1f}" y="{height - 34}" text-anchor="middle" fill="#777" font-size="11">{v:+,.0f}</text>')
    out.append(f'<text x="{x0:.1f}" y="{height - 14}" text-anchor="middle" fill="#555" font-size="12">contribution to predicted ΔDAM (₹/MWh) · red pushes down, green up</text>')
    rows = [(n, vals[n], shown[n], pv[n]) for n in order] + [(f"Other {len(rest)} features", rest_sum, "", None)]
    for i, (n, v, sv, p) in enumerate(rows):
        y = top_pad + i * row_h
        m, sd = v.mean(), v.std()
        col = "#cf222e" if m < 0 else "#1a7f37"
        out.append(f'<text x="{w_label - 10}" y="{y + 18}" text-anchor="end">{html.escape(n)}'
                   f'{(" <tspan fill=\'#777\'>(" + html.escape(str(sv)) + ")</tspan>") if sv else ""}</text>')
        xa, xb = sorted((x0, x0 + m * sx))
        out.append(f'<rect x="{xa:.1f}" y="{y + 7}" width="{max(xb - xa, 1):.1f}" height="15" fill="{col}" opacity="{0.35 if n.startswith("Other") else 0.8}" rx="2"/>')
        out.append(f'<line x1="{x0 + (m - sd) * sx:.1f}" y1="{y + 14.5}" x2="{x0 + (m + sd) * sx:.1f}" y2="{y + 14.5}" stroke="#111" stroke-width="1.6"/>')
        for e in (m - sd, m + sd):
            out.append(f'<line x1="{x0 + e * sx:.1f}" y1="{y + 9}" x2="{x0 + e * sx:.1f}" y2="{y + 20}" stroke="#111" stroke-width="1.6"/>')
        for s in v:
            out.append(f'<circle cx="{x0 + s * sx:.1f}" cy="{y + 14.5}" r="2.4" fill="#111" opacity="0.45"/>')
        ptxt = f" · P(up) {100 * p.mean():+.1f} pts" if p is not None else ""
        out.append(f'<text x="{w_label + w_plot + 12}" y="{y + 18}" fill="{col}" font-weight="600">{m:+,.0f}</text>'
                   f'<text x="{w_label + w_plot + 62}" y="{y + 18}" fill="#777" font-size="11">±{sd:.0f}{ptxt}</text>')
    out.append("</svg>")
    return "<!DOCTYPE html><html><head><meta charset='utf-8'><title>SHAP seeds</title></head><body style='margin:0'>" + "".join(out) + "</body></html>"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="2026-12-24")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--pairs", type=int, default=100)
    args = ap.parse_args()
    day = dt.date.fromisoformat(args.date)
    model = DeltaDAMModel.load(MODEL_ARTIFACT_DIR / "latest.pkl")
    df, fc, _ = build_feature_table(load_iex_bundle(IEX_DIR), load_psp_weighted_weather(WEATHER_DIR, PSP_DIR),
                                    require_target=False, live_date=day)
    row = df.filter(pl.col("date") == day)
    m0 = day.replace(day=1)
    hist = df.filter((pl.col("date") < m0) & (pl.col("date") >= m0.replace(year=m0.year - 1)))
    runs = []
    t0 = time.time()
    for seed in range(args.seeds):
        r = explain_forecast(model, fc, row.select(fc).to_numpy()[0], float(row["vol14_ddam"][0]),
                             hist.select(fc).to_numpy(), hist["vol14_ddam"].to_numpy(),
                             n_pairs=args.pairs, seed=seed, trade_date=day)
        runs.append(r)
        top = r["display"][0]
        print(f"seed {seed}: base {r['base_mu']:+.1f}, top {top['name']} {top['mu']:+.1f} [{time.time() - t0:.0f}s]", flush=True)
    out = DATA_DIR / "datasets" / f"shap_seeds_{day.isoformat()}"
    out.with_suffix(".json").write_text(json.dumps([{k: v for k, v in r.items() if k != "features"} for r in runs], indent=1))
    out.with_suffix(".html").write_text(render(day, runs), encoding="utf-8")
    print(f"wrote {out}.html / .json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
