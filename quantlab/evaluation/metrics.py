"""Standard evaluation metrics used by the canonical stack."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm, skew, kurtosis


def max_drawdown(nav) -> float:
    a = np.asarray(nav, dtype=float); peak = np.maximum.accumulate(a)
    return float(np.min(a / np.where(peak > 0, peak, np.nan) - 1.0)) if len(a) else float("nan")


def sharpe(returns, annualization: int = 12, rf: float = 0.0) -> float:
    r = np.asarray(returns, dtype=float); r = r[np.isfinite(r)]
    if len(r) < 2: return float("nan")
    s = r.std(ddof=1)
    return float((r.mean() - rf) / s * np.sqrt(annualization)) if s > 0 else float("nan")


def newey_west_t(x, lag: int = 5) -> float:
    a = np.asarray(x, dtype=float); a = a[np.isfinite(a)]; n = len(a)
    if n < 4: return float("nan")
    mu = a.mean(); e = a - mu; g0 = e @ e / n; s = g0
    for k in range(1, min(lag, n - 2) + 1):
        s += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return float(mu / np.sqrt(max(s, 1e-18) / n))


def _expected_max_sr(n_trials: int) -> float:
    """Approx expected max per-period Sharpe under null (Bailey & López de Prado)."""
    n = max(int(n_trials), 1)
    if n == 1: return 0.0
    g = 0.5772156649
    return float((1 - g) * norm.ppf(1 - 1 / n) + g * norm.ppf(1 - 1 / (n * np.e)))


def deflated_sharpe_ratio(returns, n_trials: int = 1, sr_benchmark: float = 0.0) -> dict:
    """Deflated Sharpe probability (per-period SR; non-annualized)."""
    r = np.asarray(returns, dtype=float); r = r[np.isfinite(r)]; T = len(r)
    if T < 4: return {"dsr": float("nan"), "sr": float("nan"), "sr0": float("nan"), "n_trials": n_trials}
    sd = r.std(ddof=1)
    if sd <= 0: return {"dsr": float("nan"), "sr": 0.0, "sr0": float("nan"), "n_trials": n_trials}
    sr = r.mean() / sd; g3 = float(skew(r)); g4 = float(kurtosis(r, fisher=True) + 3.0)
    sr0 = max(float(sr_benchmark), _expected_max_sr(n_trials))
    denom = np.sqrt(max(1 - g3 * sr + (g4 - 1) / 4.0 * sr * sr, 1e-12))
    z = (sr - sr0) * np.sqrt(T - 1) / denom
    return {"dsr": float(norm.cdf(z)), "sr": float(sr), "sr_annualized": float(sr * np.sqrt(12)), "sr0": float(sr0),
            "n_trials": int(n_trials), "T": int(T), "skew": g3, "kurtosis": g4,
            "note": "DSR>0.95 is a screening threshold, not proof; requires pre-registered trials count"}
