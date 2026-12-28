"""Constrained long-only mean-variance optimizer (SLSQP).

max  alpha'w - risk_aversion * w'Σw - cost_aversion * ||w-w0||_1
s.t. sum(w)=1, 0<=w<=max_weight, industry weight<=industry_cap,
     one-way turnover = 0.5*||w-w0||_1 <= turnover_cap,
     short sale forbidden; no leverage.

alpha is expected monthly return (decimal). Σ is monthly covariance from
quantlab.risk.BarraLiteModel (or compatible object).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize


@dataclass
class OptimizationResult:
    weights: pd.Series
    success: bool
    message: str
    diagnostics: dict


def _covariance(risk, codes: list[str]) -> np.ndarray:
    B = risk.exposure.reindex(codes)
    if B.isna().any().any(): B = B.fillna(0.0)
    Bv = B.to_numpy(dtype=float)
    spec = risk.specific_var.reindex(codes).fillna(risk.specific_var.median()).fillna(1e-6).to_numpy(dtype=float)
    return Bv @ risk.factor_cov @ Bv.T + np.diag(spec)


def _project_feasible(w: np.ndarray, ind: np.ndarray, max_weight: float, industry_cap: float) -> np.ndarray:
    """Make a long-only portfolio satisfy sum=1, box and industry caps (iterative waterfill)."""
    w = np.clip(np.asarray(w, dtype=float), 0.0, max_weight)
    names = sorted(set(ind))
    for _ in range(100):
        changed = False
        for nm in names:
            idx = np.where(ind == nm)[0]; s = w[idx].sum()
            if s > industry_cap + 1e-12:
                w[idx] *= industry_cap / s; changed = True
        if not changed: break
    for _ in range(100):
        short = 1.0 - w.sum()
        if short <= 1e-12: break
        rooms = {}
        for nm in names:
            idx = np.where(ind == nm)[0]
            room = min(industry_cap - w[idx].sum(), (max_weight - w[idx]).clip(min=0).sum())
            rooms[nm] = max(0.0, float(room))
        total = sum(rooms.values())
        if total <= 1e-12: break
        for nm, room in rooms.items():
            if room <= 1e-12: continue
            idx = np.where(ind == nm)[0]; room_i = (max_weight - w[idx]).clip(min=0)
            if room_i.sum() <= 1e-12: continue
            w[idx] += min(short * room / total, room) * room_i / room_i.sum()
    return w


def _feasible_start(a: np.ndarray, ind: np.ndarray, max_weight: float, industry_cap: float) -> np.ndarray:
    w = np.zeros(len(a)); names = sorted(set(ind))
    for k in np.argsort(-a):
        nm = ind[k]; idx = np.where(ind == nm)[0]
        room = min(max_weight, industry_cap - w[idx].sum(), 1.0 - w.sum())
        if room > 1e-12: w[k] += room
        if w.sum() >= 1.0 - 1e-12: break
    return w


def optimize(alpha: pd.Series, risk, current: pd.Series | None = None, max_weight: float = 0.05,
             industry_cap: float = 0.30, turnover_cap: float = 0.20, risk_aversion: float = 1.0,
             cost_aversion: float = 0.0, max_iter: int = 300) -> OptimizationResult:
    alpha = pd.Series(alpha, dtype=float).dropna()
    alpha = alpha[alpha.index.isin(risk.exposure.index)]
    if len(alpha) < 5: raise ValueError("universe too small (<5)")
    codes = alpha.index.tolist(); a = alpha.to_numpy(dtype=float); n = len(codes)
    cov = _covariance(risk, codes); ind = risk.industry.reindex(codes).fillna("未分类").astype(str).to_numpy()
    industries = sorted(set(ind))
    if current is None:
        w0 = _feasible_start(a, ind, max_weight, industry_cap)
    else:
        w0 = pd.Series(current, dtype=float).reindex(codes).fillna(0.0).to_numpy(dtype=float)
        s0 = w0.sum(); w0 = w0 / s0 if s0 > 1e-12 else _feasible_start(a, ind, max_weight, industry_cap)
        w0 = _project_feasible(w0, ind, max_weight, industry_cap)
    x0 = np.concatenate([w0, np.abs(w0 - w0)])
    # variables = [w (n), u (n)]; u_i >= |w_i - w0_i|
    bounds = [(0.0, max_weight)] * n + [(0.0, 2.0 * turnover_cap + 1e-9)] * n
    constraints = [{"type": "eq", "fun": lambda x: x[:n].sum() - 1.0}]
    for k in range(n):
        constraints.append({"type": "ineq", "fun": lambda x, k=k: x[n + k] - (x[k] - w0[k])})
        constraints.append({"type": "ineq", "fun": lambda x, k=k: x[n + k] - (w0[k] - x[k])})
    constraints.append({"type": "ineq", "fun": lambda x: 2.0 * turnover_cap - x[n:].sum()})
    for name in industries:
        idx = np.where(ind == name)[0]
        constraints.append({"type": "ineq", "fun": lambda x, idx=idx: industry_cap - x[:n][idx].sum()})
    def objective(x):
        w = x[:n]; u = x[n:]
        return float(-a @ w + risk_aversion * (w @ cov @ w) + cost_aversion * u.sum())
    res = minimize(objective, x0, method="SLSQP", bounds=bounds, constraints=constraints, options={"maxiter": max_iter, "ftol": 1e-9, "disp": False})
    if not res.success:
        # retry from a diversified feasible start (if current was infeasible / ill-conditioned)
        alt = _feasible_start(a, ind, max_weight, min(industry_cap, 1.0 / max(1, len(industries))))
        x0b = np.concatenate([alt, np.zeros(n)])
        res2 = minimize(objective, x0b, method="SLSQP", bounds=bounds, constraints=constraints, options={"maxiter": max(max_iter, 600), "ftol": 1e-9, "disp": False})
        if res2.success or res2.fun < res.fun: res = res2; w0 = alt
    w = res.x[:n].copy(); w[w < 1e-5] = 0.0
    if w.sum() > 0: w = w / w.sum()
    ws = pd.Series(w, index=codes); turnover = float(0.5 * np.abs(ws.to_numpy() - w0).sum())
    iw = pd.Series(w, index=codes).groupby(ind).sum().sort_values(ascending=False)
    diag = {"success": bool(res.success), "message": str(res.message), "solver": "SLSQP", "n_universe": n,
            "n_holdings": int((ws > 0).sum()), "expected_alpha_monthly": round(float(a @ ws.to_numpy()), 6),
            "expected_vol_annual": round(float(np.sqrt(max(ws.to_numpy() @ cov @ ws.to_numpy(), 0.0)) * np.sqrt(12.0)), 5),
            "one_way_turnover": round(turnover, 4), "turnover_cap": turnover_cap, "max_weight": max_weight,
            "industry_cap": industry_cap, "risk_aversion": risk_aversion, "cost_aversion": cost_aversion,
            "max_holding_weight": round(float(ws.max()), 4), "max_industry_weight": round(float(iw.max()), 4),
            "industry_weights": {str(k): round(float(v), 4) for k, v in iw.items()},
            "objective": round(float(res.fun), 6)}
    return OptimizationResult(ws, bool(res.success), str(res.message), diag)
