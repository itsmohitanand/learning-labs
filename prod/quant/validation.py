"""Expanding 3-month walk-forward validation & proper scoring rules (CRPS/NLL/Brier/PIT/DM HAC)."""

from __future__ import annotations

import datetime as dt

import numpy as np
from scipy import stats


def qtr_label(d: dt.date) -> str:
    return f"{d.year}-Q{(d.month - 1) // 3 + 1}"


def qtr_bounds(label: str) -> tuple[dt.date, dt.date]:
    yr = int(label[:4])
    q = int(label[-1])
    m0 = (q - 1) * 3 + 1
    start = dt.date(yr, m0, 1)
    end = dt.date(yr, 12, 31) if q == 4 else dt.date(yr, m0 + 3, 1) - dt.timedelta(days=1)
    return start, end


def per_day_crps(samples: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """Exact empirical CRPS per observation via sorted-sample identity `O(M log M)`."""
    n, m = samples.shape
    out = np.empty(n, dtype=np.float64)
    idx = np.arange(m, dtype=np.float64)
    wt = (2.0 * idx - m + 1.0) / (m * m)
    for i in range(n):
        xs = np.sort(samples[i])
        out[i] = float(np.mean(np.abs(xs - y_true[i])) - np.dot(wt, xs))
    return out


def newey_west_dm(loss_diff: np.ndarray, lag: int = 5) -> tuple[float, float, float]:
    """Paired Diebold-Mariano test with Newey-West HAC variance (`loss_diff < 0` => B better)."""
    n = len(loss_diff)
    mu = float(np.mean(loss_diff))
    dc = loss_diff - mu
    var = float(np.dot(dc, dc)) / n
    for k in range(1, lag + 1):
        w = 1.0 - k / (lag + 1.0)
        var += 2.0 * w * float(np.dot(dc[k:], dc[:-k])) / n
    se = np.sqrt(max(var, 1e-12) / n)
    t_stat = mu / se
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(t_stat))))
    return mu, t_stat, p_val


def score_distribution(
    name: str,
    samples: np.ndarray,
    y_true: np.ndarray,
    y_cal: np.ndarray,
    dates: list[dt.date],
) -> tuple[dict, dict]:
    """Compute comprehensive proper scoring rules, calibration, and sharpness metrics."""
    mu = samples.mean(axis=1)
    sd = samples.std(axis=1)
    crps_v = per_day_crps(samples, y_true)
    se_v = (y_true - mu) ** 2
    ae_v = np.abs(y_true - mu)
    m26 = np.array([d.year == 2026 for d in dates])

    r2 = 1.0 - float(se_v.sum()) / (float(np.sum((y_true - y_true.mean()) ** 2)) + 1e-9)
    ry, rp = y_true - y_cal, mu - y_cal
    r2_res = 1.0 - float(np.sum((ry - rp) ** 2)) / (float(np.sum((ry - ry.mean()) ** 2)) + 1e-9)
    r2_26 = 1.0 - float(np.sum((ry[m26] - rp[m26]) ** 2)) / (float(np.sum((ry[m26] - ry[m26].mean()) ** 2)) + 1e-9)

    p_pos = np.clip((samples > 0.0).mean(axis=1), 1e-4, 1.0 - 1e-4)
    y_bin = (y_true > 0.0).astype(np.float64)
    brier_v = (p_pos - y_bin) ** 2
    logloss_v = -(y_bin * np.log(p_pos) + (1.0 - y_bin) * np.log(1.0 - p_pos))

    q025, q05, q10, q25, q75, q90, q95, q975 = np.percentile(samples, [2.5, 5, 10, 25, 75, 90, 95, 97.5], axis=1)
    pit = (samples <= y_true[:, None]).mean(axis=1)
    ks_stat, ks_p = stats.kstest(pit, "uniform")

    # Silverman Gaussian KDE negative log-likelihood
    h = np.maximum(1.06 * sd * (samples.shape[1] ** -0.2), 15.0)
    nll_v = np.empty(len(y_true), dtype=np.float64)
    for i in range(len(y_true)):
        z = (y_true[i] - samples[i]) / h[i]
        mv = float(np.max(-0.5 * z * z))
        nll_v[i] = -(mv + np.log(np.mean(np.exp(-0.5 * z * z - mv)) + 1e-300) - np.log(h[i] * np.sqrt(2.0 * np.pi)))

    m_wk = np.array([d.isoweekday() <= 5 for d in dates])
    r2_wk = 1.0 - float(se_v[m_wk].sum()) / (float(np.sum((y_true[m_wk] - y_true[m_wk].mean()) ** 2)) + 1e-9)
    r2_res_wk = 1.0 - float(np.sum((ry[m_wk] - rp[m_wk]) ** 2)) / (float(np.sum((ry[m_wk] - ry[m_wk].mean()) ** 2)) + 1e-9)
    dir_wk = float(np.mean(np.sign(y_true[m_wk]) == np.sign(mu[m_wk])) * 100.0)

    summary = {
        "name": name,
        "n": int(len(y_true)),
        "r2": round(r2, 3),
        "r2_res": round(r2_res, 3),
        "r2_26": round(r2_26, 3),
        "r2_wk": round(r2_wk, 3),
        "r2_res_wk": round(r2_res_wk, 3),
        "dir_wk": round(dir_wk, 1),
        "rmse": round(float(np.sqrt(se_v.mean())), 1),
        "mae": round(float(ae_v.mean()), 1),
        "ic": round(float(stats.spearmanr(y_true, mu).statistic), 3),
        "dir": round(float(np.mean(np.sign(y_true) == np.sign(mu)) * 100.0), 1),
        "crps": round(float(crps_v.mean()), 1),
        "nll": round(float(nll_v.mean()), 3),
        "brier": round(float(brier_v.mean()), 4),
        "logloss": round(float(logloss_v.mean()), 4),
        "c50": round(float(np.mean((y_true >= q25) & (y_true <= q75)) * 100.0), 1),
        "c80": round(float(np.mean((y_true >= q10) & (y_true <= q90)) * 100.0), 1),
        "c90": round(float(np.mean((y_true >= q05) & (y_true <= q95)) * 100.0), 1),
        "c95": round(float(np.mean((y_true >= q025) & (y_true <= q975)) * 100.0), 1),
        "ks_stat": round(float(ks_stat), 3),
        "ks_p": round(float(ks_p), 3),
        "rho": round(float(stats.spearmanr(sd, ae_v).statistic), 3),
    }
    vectors = {"crps": crps_v, "ae": ae_v, "se": se_v, "nll": nll_v, "brier": brier_v, "pit": pit}
    return summary, vectors
