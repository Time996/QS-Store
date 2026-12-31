"""Use market structure as an indicator-evaluation lens, and evaluate the state
indicators themselves.

This closes the loop left by a pure dashboard:

1. factor IC (industry/size neutral) is sliced by market-structure states;
2. existing L4 strategy returns are sliced by concentration and breadth states;
3. wealth state indicators are tested as candidate signals with rank IC and BH
   FDR, explicitly as exploratory evidence (not an alpha promotion).

All slices are descriptive/exploratory: regimes are not randomly assigned,
windows overlap, and the same history has been inspected.  They must not be
reported as causal or out-of-sample evidence.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import ROOT
from .context import CONTEXT_COLUMNS, attach_context, context_summary, monthly_returns

STATE_DIMS = ("hhi_mcap_state", "hhi_amt20_state", "breadth_state")


def add_breadth_state(panel: pd.DataFrame) -> pd.DataFrame:
    """Define broad/narrow months as EW > CW (breadth expansion) or not."""
    d = panel.copy()
    if "month_ew" not in d or "month_cw" not in d:
        raise KeyError("month_ew and month_cw are required for breadth_state")
    d["breadth_state"] = np.where(d["month_ew"].astype(float) > d["month_cw"].astype(float), "broad", "narrow")
    return d


def factor_ic_by_state(pit_monthly: pd.DataFrame, monthly_panel: pd.DataFrame) -> pd.DataFrame:
    """Mean industry/size-neutral factor IC by market-structure state."""
    if "date" not in pit_monthly or "factor" not in pit_monthly or "ic_neutral" not in pit_monthly:
        raise KeyError("pit_monthly needs date, factor, ic_neutral")
    p = pit_monthly.copy()
    p["ym"] = pd.to_datetime(p["date"]).dt.to_period("M").astype(str)
    panel = add_breadth_state(monthly_panel)
    cols = ["ym"] + list(STATE_DIMS)
    m = p.merge(panel[cols], on="ym", how="inner").dropna(subset=["ic_neutral"])
    rows = []
    for dim in STATE_DIMS:
        for (factor, state), g in m.groupby(["factor", dim], sort=True):
            ic = pd.to_numeric(g["ic_neutral"], errors="coerce").dropna()
            if len(ic) == 0:
                continue
            sd = float(ic.std(ddof=1)) if len(ic) > 1 else float("nan")
            t = float(ic.mean() / (sd / np.sqrt(len(ic)))) if sd and np.isfinite(sd) and sd > 0 else float("nan")
            rows.append({
                "state_dim": dim, "state": state, "factor": factor, "n": int(len(ic)),
                "mean_ic_neutral": float(ic.mean()), "ic_positive_ratio": float((ic > 0).mean()),
                "ic_std": sd, "t_nominal": t,
            })
    return pd.DataFrame(rows)


def strategy_returns_by_state(l4_execution: pd.DataFrame, monthly_panel: pd.DataFrame) -> pd.DataFrame:
    """Existing L4 monthly returns sliced by concentration and breadth states."""
    m = monthly_returns(l4_execution)
    ctx = attach_context(m, add_breadth_state(monthly_panel))
    # attach_context only copies CONTEXT_COLUMNS; add the derived breadth state.
    if "breadth_state" not in ctx.columns:
        ctx = ctx.merge(add_breadth_state(monthly_panel)[["ym", "breadth_state"]], on="ym", how="left")
    outs = []
    for dim in STATE_DIMS:
        s = context_summary(ctx, state_col=dim)
        if len(s):
            s.insert(0, "state_dim", dim)
            outs.append(s)
    return pd.concat(outs, ignore_index=True) if outs else pd.DataFrame(
        columns=["state_dim", "factor", "state", "n", "mean_ret", "mean_excess_ew", "mean_excess_cw", "hit_rate_vs_ew"]
    )


def _bh(pvals: list[float]) -> list[float]:
    """Benjamini-Hochberg adjusted p-values (NaN-safe)."""
    arr = np.asarray(pvals, dtype=float)
    out = np.full(len(arr), np.nan)
    finite = np.where(np.isfinite(arr))[0]
    if len(finite) == 0:
        return out.tolist()
    order = finite[np.argsort(arr[finite])]
    m = len(order)
    prev = 1.0
    for rank in range(m, 0, -1):
        idx = order[rank - 1]
        prev = min(prev, float(arr[idx]) * m / rank)
        out[idx] = prev
    return out.tolist()


def _block_bootstrap_spearman(x, y, block: int = 6, reps: int = 999, seed: int = 19) -> float:
    """Two-sided moving-block-bootstrap p-value for rank correlation.

    Adjacent months overlap and are serially dependent; the nominal p-value of a
    rank correlation overstates independent information.  Ranks are computed on
    the full sample and contiguous blocks of paired observations are resampled.
    This is a diagnostic, not a formal proof of significance/non-significance.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    if n < 20 or block < 2 or reps <= 0:
        return float("nan")
    xr = stats.rankdata(x)
    yr = stats.rankdata(y)
    xr = (xr - xr.mean()) / (xr.std() or 1.0)
    yr = (yr - yr.mean()) / (yr.std() or 1.0)
    obs = float(np.mean(xr * yr))
    rng = np.random.default_rng(seed)
    nblocks = int(np.ceil(n / block))
    starts = rng.integers(0, max(1, n - block + 1), size=(reps, nblocks))
    offsets = np.arange(block)
    idx = (starts[:, :, None] + offsets[None, None, :]).reshape(reps, -1)[:, :n]
    boots = np.mean(xr[idx] * yr[idx], axis=1)
    p = 2.0 * min(float((boots >= obs).mean()), float((boots <= obs).mean()))
    return float(min(1.0, p))


def state_indicator_ic(
    monthly_panel: pd.DataFrame,
    indicators=("hhi_mcap", "hhi_amt20", "hhi_mcap_d1", "hhi_mcap_d3", "hhi_amt20_d1", "hhi_amt20_d3"),
    outcomes=("fwd1m_cw", "fwd1m_ew", "fwd1m_ew_minus_cw", "fwd1m_upratio",
              "fwd3m_cw", "fwd3m_ew", "fwd3m_ew_minus_cw", "fwd3m_upratio",
              "fwd6m_cw", "fwd6m_ew", "fwd6m_ew_minus_cw", "fwd6m_upratio"),
    min_n: int = 10,
    bootstrap_reps: int = 999,
) -> pd.DataFrame:
    """Exploratory rank IC of state indicators vs forward market outcomes."""
    rows = []
    for ind in indicators:
        if ind not in monthly_panel:
            continue
        for out in outcomes:
            if out not in monthly_panel:
                continue
            pair = monthly_panel[[ind, out]].apply(pd.to_numeric, errors="coerce").dropna()
            if len(pair) < min_n or pair[ind].nunique() < 2 or pair[out].nunique() < 2:
                continue
            rho, p = stats.spearmanr(pair[ind], pair[out])
            rho, p = float(rho), float(p)
            t = rho * np.sqrt((len(pair) - 2) / max(1e-12, 1 - rho * rho)) if abs(rho) < 1 else float("nan")
            rows.append({"indicator": ind, "outcome": out, "n": int(len(pair)), "spearman_ic": rho,
                         "t_nominal": float(t), "p_value": p,
                         "boot_p_block6": _block_bootstrap_spearman(pair[ind], pair[out], block=6, reps=bootstrap_reps)})
    if not rows:
        return pd.DataFrame(columns=["indicator", "outcome", "n", "spearman_ic", "t_nominal", "p_value", "boot_p_block6", "p_bh"])
    out = pd.DataFrame(rows)
    out["p_bh"] = _bh(out["p_value"].tolist())
    return out.sort_values(["indicator", "outcome"]).reset_index(drop=True)


def build_indicator_eval(root: Path = ROOT) -> dict:
    """Compute all three indicator-evaluation tables and write them to reports/wealth."""
    root = Path(root)
    out_dir = root / "reports" / "wealth"
    out_dir.mkdir(parents=True, exist_ok=True)
    monthly_path = out_dir / "industry_concentration_monthly.csv"
    pit_path = root / "reports" / "factorlab" / "pit_monthly.csv"
    l4_path = root / "reports" / "factorlab" / "l4_execution.csv"
    monthly = pd.read_csv(monthly_path, dtype={"ym": str}) if monthly_path.exists() else pd.DataFrame()
    factor_state = pd.DataFrame()
    strategy_state = pd.DataFrame()
    indicator_ic = pd.DataFrame()
    if len(monthly):
        if pit_path.exists():
            factor_state = factor_ic_by_state(pd.read_csv(pit_path), monthly)
        if l4_path.exists():
            strategy_state = strategy_returns_by_state(pd.read_csv(l4_path), monthly)
        indicator_ic = state_indicator_ic(monthly)
    factor_state.to_csv(out_dir / "factor_ic_by_state.csv", index=False, encoding="utf-8-sig")
    strategy_state.to_csv(out_dir / "strategy_by_state.csv", index=False, encoding="utf-8-sig")
    indicator_ic.to_csv(out_dir / "state_indicator_ic.csv", index=False, encoding="utf-8-sig")
    return {"factor_ic_by_state": factor_state, "strategy_by_state": strategy_state, "state_indicator_ic": indicator_ic}
