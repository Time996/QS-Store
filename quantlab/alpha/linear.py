"""Qlib-style baseline: cross-sectional industry-neutral paper features -> Ridge alpha.

No tree/TCN here: first a transparent linear baseline on fullA_v2 only.
Features (paper-grounded, audited data version):
  value: EP, BP; quality: ROE, gross margin, OCF yield;
  reversal: ret_20; low-risk: vol_20, range_20; liquidity: turn_20, amount_ratio_20, amihud_20;
  trend: high_250_gap, mom_12_1, rsi_14; medium return: ret_60; price position: close_pos.
"""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from ..core.paths import LAKE

FEATURES = ["ep_ttm", "bp", "roe_ttm", "gross_margin", "ocf_yield", "ret_20", "vol_20", "range_20", "turn_20",
            "high_250_gap", "mom_12_1", "rsi_14", "amihud_20", "amount_ratio_20", "ret_60", "close_pos"]
PANEL = LAKE / "factors" / "fullA_v2" / "factor_panel.parquet"


def load_monthly_panel(panel=None, start: str = "2020-01-01", end: str = "2026-10-31") -> pd.DataFrame:
    panel = panel or PANEL
    con = duckdb.connect()
    d = con.execute(f"""
        SELECT date, code, eligible_ic, industry, amount_20, fwd_20, ret_250, ret_20,
               ep_ttm, bp, roe_ttm, gross_margin, ocf_yield, vol_20, range_20, turn_20,
               high_250_gap, rsi_14, amihud_20, amount_ratio_20, ret_60, close_pos
        FROM read_parquet('{panel.as_posix()}')
        WHERE date BETWEEN '{start}' AND '{end}'
    """).df(); con.close()
    d["code"] = d["code"].astype(str); d["mom_12_1"] = d["ret_250"] - d["ret_20"]
    return d


def prepare_features(df: pd.DataFrame, label_col: str = "fwd_20") -> pd.DataFrame:
    """Per-date winsorize 1/99 -> industry demean -> standardize; target = per-date demeaned fwd_20."""
    out = df.copy()
    for col in FEATURES:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    for dt, g in out.groupby("date", sort=False):
        idx = g.index
        for col in FEATURES:
            x = g[col].astype(float)
            lo, hi = x.quantile(0.01), x.quantile(0.99)
            if np.isfinite(lo) and np.isfinite(hi): x = x.clip(lo, hi)
            med = x.median(); x = x.fillna(med if np.isfinite(med) else 0.0)
            ind = g["industry"].fillna("未分类").astype(str)
            x = x - x.groupby(ind).transform("mean")
            s = x.std()
            out.loc[idx, col] = (x / s if np.isfinite(s) and s > 1e-12 else x * 0.0).fillna(0.0)
        if label_col in g.columns:
            y = pd.to_numeric(g[label_col], errors="coerce"); lo, hi = y.quantile(0.01), y.quantile(0.99)
            if np.isfinite(lo) and np.isfinite(hi): y = y.clip(lo, hi)
            out.loc[idx, "_y"] = y - y.mean()
    return out


def fit_ridge(X: np.ndarray, y: np.ndarray, lam: float = 30.0) -> np.ndarray:
    X = np.asarray(X, dtype=float); y = np.asarray(y, dtype=float)
    m = np.isfinite(y); X = X[m]; y = y[m]
    Xb = np.column_stack([np.ones(len(X)), X]); reg = np.eye(Xb.shape[1]) * lam; reg[0, 0] = 0.0
    return np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ y)


def predict_ridge(beta: np.ndarray, X: np.ndarray) -> np.ndarray:
    Xb = np.column_stack([np.ones(len(X)), np.asarray(X, dtype=float)])
    return Xb @ beta
