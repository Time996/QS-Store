"""Attach market-structure context to existing strategy returns.

This is the evaluation-layer hook: a strategy keeps its own return series, and
the wealth layer supplies market breadth, concentration state and flip flags for
the same month.  It does not modify strategy rules or promote any candidate.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import OUT, ROOT

L4_EXECUTION = ROOT / "reports" / "factorlab" / "l4_execution.csv"

CONTEXT_COLUMNS = [
    "hhi_mcap", "hhi_mcap_pct36", "hhi_mcap_state", "hhi_mcap_d1", "hhi_mcap_d3",
    "hhi_mcap_watch_down", "hhi_mcap_confirmed_down",
    "hhi_amt20", "hhi_amt20_pct36", "hhi_amt20_state", "hhi_amt20_d1", "hhi_amt20_d3",
    "hhi_amt20_watch_down", "hhi_amt20_confirmed_down",
    "top1_industry", "month_cw", "month_ew", "month_median", "month_up_ratio",
    "month_top10_contrib", "month_top10_share", "partial",
]


def monthly_returns(nav: pd.DataFrame, date_col: str = "date", nav_col: str = "nav", factor_col: str = "factor") -> pd.DataFrame:
    """Last-observation monthly strategy returns from a daily NAV table."""
    required = {date_col, nav_col, factor_col}
    missing = required - set(nav.columns)
    if missing:
        raise KeyError(f"missing columns: {sorted(missing)}")
    d = nav.copy()
    d[date_col] = pd.to_datetime(d[date_col])
    d = d.sort_values([factor_col, date_col])
    d["ym"] = d[date_col].dt.to_period("M").astype(str)
    last = d.groupby([factor_col, "ym"], as_index=False).tail(1).copy()
    last["ret"] = last.groupby(factor_col)[nav_col].pct_change()
    return last[["ym", factor_col, nav_col, "ret", date_col]].rename(columns={factor_col: "factor", nav_col: "nav"})


def attach_context(strategy_monthly: pd.DataFrame, monthly_panel: pd.DataFrame) -> pd.DataFrame:
    """Merge strategy monthly returns with the wealth monthly panel."""
    need = {"ym", "factor", "ret"}
    missing = need - set(strategy_monthly.columns)
    if missing:
        raise KeyError(f"missing strategy columns: {sorted(missing)}")
    panel = monthly_panel.copy()
    if "ym" not in panel.columns:
        panel = panel.reset_index().rename(columns={"index": "ym"})
    cols = ["ym"] + [c for c in CONTEXT_COLUMNS if c in panel.columns]
    merged = strategy_monthly.merge(panel[cols], on="ym", how="left")
    merged["excess_ew"] = merged["ret"] - merged["month_ew"]
    merged["excess_cw"] = merged["ret"] - merged["month_cw"]
    merged["excess_median"] = merged["ret"] - merged["month_median"]
    return merged


def context_summary(context: pd.DataFrame, state_col: str = "hhi_mcap_state", exclude_partial: bool = True) -> pd.DataFrame:
    """Descriptive strategy performance slices by a market-structure state."""
    if state_col not in context.columns:
        raise KeyError(state_col)
    d = context.copy()
    if exclude_partial and "partial" in d.columns:
        d = d[~d["partial"].fillna(False).astype(bool)]
    d = d[d["ret"].notna() & d[state_col].notna()]
    if d.empty:
        return pd.DataFrame(columns=["factor", "state", "n", "mean_ret", "mean_excess_ew", "mean_excess_cw", "hit_rate_vs_ew"])
    rows = []
    for (factor, state), g in d.groupby(["factor", state_col], sort=True):
        rows.append({
            "factor": factor, "state": state, "n": int(len(g)),
            "mean_ret": float(g["ret"].mean()),
            "mean_excess_ew": float(g["excess_ew"].mean()),
            "mean_excess_cw": float(g["excess_cw"].mean()),
            "hit_rate_vs_ew": float((g["excess_ew"] > 0).mean()),
        })
    return pd.DataFrame(rows)


def build_strategy_context(root: Path = ROOT, nav_path: Path | None = None, panel_path: Path | None = None) -> dict:
    """Build context CSV(s) for existing L4 candidates (descriptive only)."""
    root = Path(root)
    nav_path = L4_EXECUTION if nav_path is None else Path(nav_path)
    panel_path = root / "reports" / "wealth" / "industry_concentration_monthly.csv" if panel_path is None else Path(panel_path)
    out_dir = root / "reports" / "wealth"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not nav_path.exists() or not panel_path.exists():
        ctx = pd.DataFrame()
        summary = pd.DataFrame()
    else:
        nav = pd.read_csv(nav_path)
        panel = pd.read_csv(panel_path, dtype={"ym": str})
        ctx = attach_context(monthly_returns(nav), panel)
        summary = context_summary(ctx)
    ctx.to_csv(out_dir / "strategy_context.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(out_dir / "strategy_context_summary.csv", index=False, encoding="utf-8-sig")
    return {"context": ctx, "summary": summary}
