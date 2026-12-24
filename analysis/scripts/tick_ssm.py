"""Tick SSM: the last 100 trade-seconds (everything in the tick data) -> mid move over the next 10/60/120/240/360 min.

Each sequence step = one second with at least one trade, front ELECDMBL contract (next one on its expiry day):
  open/high/low/close of the traded price in that second, volume, buy/sell-signed volume, trade count,
  best bid/ask, bid/ask quantity, spread, open interest and its change, seconds since the previous step.
Prices are relative to the latest close (₹/MWh / 10), quantities log1p. Plus a few context inputs at t
(time of day, staleness, spread, book imbalance, mid - last close, move since the open).
Decision points every 3 minutes, 09:30-23:00 IST; a horizon that runs past the day's last quote is masked.

Model: input projection -> 2 diagonal linear-recurrent layers (h_t = a*h_{t-1} + (1-a)*W x_t, jax.lax.associative_scan)
with gated output + residual + layer norm -> last state ++ context -> MLP -> 5 outputs (targets scaled per horizon).
Monthly walk-forward from 2025-11; early stopping on the last 15% of each training window.

  uv run python -m analysis.scripts.tick_ssm
"""

from __future__ import annotations

import datetime as dt
import time

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl

from analysis.scripts.tick_shock import load_front_ticks
from prod.quant.predictors.mlp import adamw_init, adamw_step, layer_norm
from prod.tech.costs import exact_rt_fee_rs

L, STEP = 100, 180
HORIZONS = [10, 60, 120, 240, 360]  # minutes
T0, T1, LAST = 9 * 3600 + 30 * 60, 23 * 3600, 23 * 3600 + 29 * 60
D_MODEL, N_LAYERS, EPOCHS, BS, LR = 64, 2, 12, 512, 1e-3


def build_day(d: pl.DataFrame):
    q = d.filter((pl.col("BuyPrice") > 0) & (pl.col("SellPrice") >= pl.col("BuyPrice"))).sort("seq")
    if q.height < 300:
        return None
    tr = q.filter(pl.col("LTQ") > 0).with_columns(
        pl.when(pl.col("LTP") >= pl.col("SellPrice")).then(1.0).when(pl.col("LTP") <= pl.col("BuyPrice")).then(-1.0).otherwise(0.0).alias("sgn"))
    sec = tr.group_by("ts", maintain_order=True).agg(
        pl.col("LTP").first().alias("o"), pl.col("LTP").max().alias("h"), pl.col("LTP").min().alias("l"), pl.col("LTP").last().alias("c"),
        pl.col("LTQ").sum().alias("v"), (pl.col("LTQ") * pl.col("sgn")).sum().alias("sv"), pl.len().alias("n"),
        pl.col("BuyPrice").last().alias("b"), pl.col("SellPrice").last().alias("a"),
        pl.col("BuyQty").last().alias("bq"), pl.col("SellQty").last().alias("aq"), pl.col("OpenInterest").last().alias("oi")).sort("ts")
    if sec.height < L + 5:
        return None
    S = {c: sec[c].to_numpy().astype(np.float64) for c in sec.columns}
    qt, bid, ask = q["ts"].to_numpy(), q["BuyPrice"].to_numpy(), q["SellPrice"].to_numpy()
    bq, aq = q["BuyQty"].to_numpy(), q["SellQty"].to_numpy()
    mid = (bid + ask) / 2
    open_mid = mid[min(np.searchsorted(qt, 9 * 3600 + 60), len(mid) - 1)]
    ts = S["ts"]
    ts_dec = np.arange(T0, T1 + 1, STEP)
    i = np.searchsorted(ts, ts_dec, side="right") - 1
    k = np.searchsorted(qt, ts_dec, side="right") - 1
    ok = (i >= L - 1) & (k >= 0) & (ts_dec - ts[np.maximum(i, 0)] <= 1800)
    ts_dec, i, k = ts_dec[ok], i[ok], k[ok]
    if len(i) == 0:
        return None
    W = i[:, None] + np.arange(-L + 1, 1)[None, :]            # (N, L) step indices
    c_last = S["c"][i][:, None]
    rel = lambda x: (x[W] - c_last) / 10.0
    gap = np.diff(ts, prepend=ts[0])
    doi = np.diff(S["oi"], prepend=S["oi"][0])
    seq = np.stack([rel(S["o"]), rel(S["h"]), rel(S["l"]), rel(S["c"]), np.log1p(S["v"][W]), S["sv"][W] / np.maximum(S["v"][W], 1),
                    np.log1p(S["n"][W]), rel(S["b"]), rel(S["a"]), np.log1p(S["bq"][W]), np.log1p(S["aq"][W]),
                    (S["a"] - S["b"])[W] / 10.0, (S["oi"][W] - S["oi"][i][:, None]) / 100.0, doi[W] / 10.0, np.log1p(gap[W])], axis=-1)
    ctx = np.stack([(ts_dec - 16 * 3600) / 14400.0, np.log1p(ts_dec - ts[i]), (ask[k] - bid[k]) / 10.0,
                    (bq[k] - aq[k]) / np.maximum(bq[k] + aq[k], 1), (mid[k] - S["c"][i]) / 10.0, (mid[k] - open_mid) / 50.0], axis=-1)
    Y, M, B2, A2 = (np.zeros((len(i), len(HORIZONS))) for _ in range(4))
    for j, hm in enumerate(HORIZONS):
        te = ts_dec + hm * 60
        k2 = np.searchsorted(qt, te, side="right") - 1
        valid = te <= min(qt[-1], LAST)
        Y[:, j], M[:, j], B2[:, j], A2[:, j] = np.where(valid, mid[k2] - mid[k], 0), valid, bid[k2], ask[k2]
    return seq.astype(np.float32), ctx.astype(np.float32), Y, M, ts_dec, bid[k], ask[k], B2, A2


def build_dataset():
    ticks = load_front_ticks()
    parts, days = [], []
    for (day,), d in ticks.group_by("day", maintain_order=True):
        r = build_day(d)
        if r is not None:
            parts.append(r); days.append(np.full(len(r[0]), np.datetime64(day, "D")))
    cat = lambda j: np.concatenate([p[j] for p in parts])
    return {"seq": cat(0), "ctx": cat(1), "y": cat(2), "m": cat(3), "t": cat(4), "bid": cat(5), "ask": cat(6),
            "bid2": cat(7), "ask2": cat(8), "day": np.concatenate(days)}


# ---------------------------------------------------------------- model

def init_params(key, f_in: int, c_in: int) -> dict:
    ks = iter(jax.random.split(key, 32))
    g = lambda m, n, s=1.0: jax.random.normal(next(ks), (m, n)) * s / np.sqrt(m)
    p = {"w_in": g(f_in, D_MODEL), "b_in": jnp.zeros(D_MODEL)}
    for l in range(N_LAYERS):
        p[f"nu{l}"] = jnp.linspace(-2.0, 3.0, D_MODEL)          # a = sigmoid(nu): memories from ~1 to ~20 steps
        p[f"wx{l}"] = g(D_MODEL, D_MODEL)
        p[f"wg{l}"] = g(D_MODEL, 2 * D_MODEL)
        p[f"bg{l}"] = jnp.zeros(2 * D_MODEL)
    p["w1"], p["b1"] = g(D_MODEL + c_in, 64), jnp.zeros(64)
    p["w2"], p["b2"] = g(64, len(HORIZONS), 0.1), jnp.zeros(len(HORIZONS))
    return p


def forward(p: dict, seq: jnp.ndarray, ctx: jnp.ndarray) -> jnp.ndarray:
    x = seq @ p["w_in"] + p["b_in"]                            # (B, L, D)
    for l in range(N_LAYERS):
        a = jax.nn.sigmoid(p[f"nu{l}"])                         # (D,)
        u = (1 - a) * (layer_norm(x) @ p[f"wx{l}"])
        A = jnp.broadcast_to(a, u.shape)
        _, h = jax.lax.associative_scan(lambda e1, e2: (e1[0] * e2[0], e2[0] * e1[1] + e2[1]), (A, u), axis=1)
        gl = h @ p[f"wg{l}"] + p[f"bg{l}"]
        x = x + gl[..., :D_MODEL] * jax.nn.sigmoid(gl[..., D_MODEL:])
    z = jnp.concatenate([layer_norm(x[:, -1]), ctx], axis=-1)
    return jax.nn.gelu(z @ p["w1"] + p["b1"]) @ p["w2"] + p["b2"]


def loss_fn(p, seq, ctx, y, m):
    r = forward(p, seq, ctx) - y
    hub = jnp.where(jnp.abs(r) < 1.0, 0.5 * r * r, jnp.abs(r) - 0.5)
    return jnp.sum(hub * m) / jnp.maximum(jnp.sum(m), 1.0)


@jax.jit
def train_step(p, mo, ve, seq, ctx, y, m, step, lr):
    l, g = jax.value_and_grad(loss_fn)(p, seq, ctx, y, m)
    p, mo, ve = adamw_step(p, g, mo, ve, step, lr, 1e-4)
    return p, mo, ve, l


predict = jax.jit(forward)
val_loss = jax.jit(loss_fn)


def fit_predict(D, tr, te, seed=0):
    ysd = np.array([D["y"][tr][D["m"][tr][:, j] > 0, j].std() for j in range(len(HORIZONS))])
    idx = np.nonzero(tr)[0]
    cut = int(len(idx) * 0.85)
    fit_i, val_i = idx[:cut], idx[cut:]
    ys = (D["y"] / ysd).astype(np.float32)
    p = init_params(jax.random.PRNGKey(seed), D["seq"].shape[-1], D["ctx"].shape[-1])
    mo, ve = adamw_init(p)
    rng, step, best, best_p = np.random.default_rng(seed), 0, np.inf, p
    vargs = (D["seq"][val_i], D["ctx"][val_i], ys[val_i], D["m"][val_i].astype(np.float32))
    for ep in range(EPOCHS):
        perm = rng.permutation(fit_i)
        for b in range(0, len(perm) - BS + 1, BS):
            j = np.sort(perm[b:b + BS]); step += 1
            p, mo, ve, _ = train_step(p, mo, ve, D["seq"][j], D["ctx"][j], ys[j], D["m"][j].astype(np.float32), step, LR)
        vl = float(val_loss(p, *vargs))
        if vl < best:
            best, best_p = vl, p
    te_i = np.nonzero(te)[0]
    out = np.concatenate([np.asarray(predict(best_p, D["seq"][te_i[s:s + 4096]], D["ctx"][te_i[s:s + 4096]]))
                          for s in range(0, len(te_i), 4096)])
    return out * ysd


def trade(D, rows, pred, j, thr):
    """One position at a time per horizon; signal holds HORIZONS[j] minutes; cross the spread in and out, fees."""
    pnl, busy, day = [], -1, None
    for r, pv in zip(rows, pred):
        if D["day"][r] != day:
            day, busy = D["day"][r], -1
        if not D["m"][r, j] or abs(pv) < thr or D["t"][r] < busy:
            continue
        s = np.sign(pv)
        ent, ex = (D["ask"][r], D["bid2"][r, j]) if s > 0 else (D["bid"][r], D["ask2"][r, j])
        pnl.append((day, s * (ex - ent) * 50 - exact_rt_fee_rs(min(ent, ex), max(ent, ex))))
        busy = D["t"][r] + HORIZONS[j] * 60
    return pnl


def main() -> None:
    t0 = time.time()
    D = build_dataset()
    print(f"dataset: {len(D['y'])} sequences x {L} steps x {D['seq'].shape[-1]} inputs (+{D['ctx'].shape[-1]} context), "
          f"{np.unique(D['day']).size} days, built in {time.time() - t0:.0f}s")
    start, last = dt.date(2025, 11, 1), D["day"].max().astype(dt.date)
    pred = np.full(D["y"].shape, np.nan)
    m, fold_times = start, []
    while m <= last:
        nx = dt.date(m.year + m.month // 12, m.month % 12 + 1, 1)
        tr, te = D["day"] < np.datetime64(m), (D["day"] >= np.datetime64(m)) & (D["day"] < np.datetime64(nx))
        if te.any():
            t1 = time.time()
            pred[te] = fit_predict(D, tr, te)
            fold_times.append(time.time() - t1)
            print(f"  fold {m:%Y-%m}: train {tr.sum()} seqs, {fold_times[-1]:.0f}s", flush=True)
        m = nx
    ok = np.isfinite(pred[:, 0])
    rows = np.nonzero(ok)[0]
    print(f"\ntraining: {len(fold_times)} monthly folds, {np.mean(fold_times):.0f}s per fold, {sum(fold_times) / 60:.1f} min total\n")
    for j, hm in enumerate(HORIZONS):
        mk = ok & (D["m"][:, j] > 0)
        y, p = D["y"][mk, j], pred[mk, j]
        big = np.abs(y) >= np.quantile(np.abs(y), 0.9)
        topp = np.abs(p) >= np.quantile(np.abs(p), 0.9)
        hit = lambda k: np.mean(np.sign(p[k]) == np.sign(y[k])) * 100
        print(f"{hm:3d} min: n {mk.sum():6d}  mean|move| ₹{np.abs(y).mean():5.1f}  corr {np.corrcoef(p, y)[0, 1]:+.3f}  "
              f"hit {hit(np.ones_like(y, bool)):4.1f}%  hit on top-10% moves {hit(big):4.1f}%  hit on top-10% forecasts {hit(topp):4.1f}%")
        r_j = rows[D["m"][rows, j] > 0]
        for q in (0.8, 0.95):
            thr = np.quantile(np.abs(pred[r_j, j]), q)
            T = trade(D, r_j, pred[r_j, j], j, thr)
            if T:
                v = np.array([x[1] for x in T])
                print(f"         trade top {100 - q * 100:.0f}% forecasts (|pred|>=₹{thr:.1f}): {len(v)} trades, net ₹{v.sum():,.0f}, "
                      f"per trade ₹{v.mean():,.0f}, win {np.mean(v > 0) * 100:.0f}%")


if __name__ == "__main__":
    main()
