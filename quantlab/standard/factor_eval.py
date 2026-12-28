"""Canonical factor evaluation (monthly / or daily rank IC + decile long-short + turnover).

Usage:
  python -X utf8 -m quantlab.standard.factor_eval --factor ep_ttm bp range_20 --neutralize industry
  python -X utf8 -m quantlab.standard.factor_eval --source user --factor Alpha42 --neutralize industry

This is the ONLY standardized factor evaluation entry point for new research.
It does NOT use OOS as a tuning set and does NOT claim OOS significance.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
LAKE = ROOT / "data_lake"
# fullA_v2 (2026-12-24 TTM fix). fullA_v1 is invalid for TTM fields (ep_ttm/roe_ttm/ocf_*).
PANEL = LAKE / "factors" / "fullA_v2" / "factor_panel.parquet"
UPARTS = LAKE / "factors" / "user_alpha_v1" / "parts" / "*.parquet"


def _month_ends(dates):
    s = pd.Series(pd.to_datetime(dates))
    return s.groupby(s.dt.to_period("M")).max().dt.strftime("%Y-%m-%d").tolist()


def _winsor(s, lo=0.01, hi=0.99):
    a, b = s.quantile(lo), s.quantile(hi)
    return s.clip(a, b) if np.isfinite(a) and np.isfinite(b) else s


def _residual(g, col, has_industry, size_proxy):
    y = _winsor(g[col].astype(float)).to_numpy()
    if not np.isfinite(y).all():
        m = np.isfinite(y); y = y[m]; g = g.iloc[m]
    if len(y) < 100:
        return pd.Series(dtype=float)
    parts = [np.ones(len(g))]
    if has_industry:
        ind = pd.get_dummies(g["industry"].astype(str)).to_numpy(dtype=float)[:, 1:]
        parts.append(ind)
    if size_proxy:
        x = np.log1p(pd.to_numeric(g["amount_20"], errors="coerce").fillna(g["amount_20"].median()).clip(lower=0)).to_numpy()
        if np.std(x) > 0: parts.append((x - x.mean()) / x.std())
    X = np.column_stack(parts)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    return pd.Series(y - X @ beta, index=g.index)


def evaluate(factor: str, source: str = "self", label: str = "fwd_20", start: str | None = None, end: str | None = None,
             neutralize: str = "industry", freq: str = "month", panel: Path | None = None) -> dict:
    panel = Path(panel) if panel else PANEL
    con = duckdb.connect()
    cols = ["date", "code", "eligible_ic", "industry", "amount_20", label]
    if source == "self":
        q = f"SELECT {', '.join(cols)}, {factor} AS factor FROM read_parquet('{panel.as_posix()}')"
    else:
        q = f"""SELECT p.date, p.code, p.eligible_ic, p.industry, p.amount_20, p.{label}, u.{factor} AS factor
                FROM read_parquet('{panel.as_posix()}') p JOIN read_parquet('{UPARTS.as_posix()}') u
                ON p.date=u.date AND p.code=u.code"""
    d = con.execute(q).df(); con.close()
    if start: d = d[d.date >= start]
    if end: d = d[d.date <= end]
    d = d[(d.eligible_ic == 1) & np.isfinite(d[label]) & np.isfinite(d["factor"]) & (d["factor"] != 0)].copy()
    d[factor] = d["factor"]; d["value"] = d["factor"]
    dates = sorted(d.date.unique().tolist())
    sig = _month_ends(dates) if freq == "month" else dates
    d = d[d.date.isin(sig)]
    has_ind = neutralize in ("industry", "industry_size_proxy") and "industry" in d.columns
    size_proxy = neutralize == "industry_size_proxy"
    per = []
    ics = []
    top_sets = {}; top_rets = {}; bot_rets = {}
    for dt, g in d.groupby("date"):
        if len(g) < 200: continue
        g = g.copy()
        if has_ind:
            # residualize rank-space value on industry (+ size proxy); cross-sectional, per date only (causal)
            g["_res"] = _residual(g, "value", True, size_proxy)
            g = g[np.isfinite(g["_res"])].copy(); g["score"] = g["_res"].rank(pct=True)
        else:
            g["score"] = g["value"].rank(pct=True)
        if len(g) < 200: continue
        ic = spearmanr(g["score"], g[label]).statistic; ics.append(float(ic))
        g["decile"] = pd.qcut(g["score"].rank(method="first"), 10, labels=False) + 1
        means = g.groupby("decile")[label].mean()
        top = g[g.decile == 10].code.tolist(); top_sets[dt] = set(top)
        top_rets[dt] = float(means.get(10, np.nan)); bot_rets[dt] = float(means.get(1, np.nan))
        per.append({"date": dt, "n": int(len(g)), "ic": round(ic, 5), "top_decile": top_rets[dt], "bottom_decile": bot_rets[dt]})
    n = len(ics); ic_mean = float(np.mean(ics)) if n else np.nan; ic_std = float(np.std(ics, ddof=1)) if n > 1 else np.nan
    icir = ic_mean / ic_std if n > 1 and ic_std > 0 else np.nan
    t = ic_mean / ic_std * np.sqrt(n) if n > 1 and ic_std > 0 else np.nan
    # Newey-West t (lag=5) on IC series
    nw_t = np.nan
    if n > 6:
        x = np.asarray(ics) - ic_mean; lag = min(5, n - 2); g0 = (x @ x) / n; s = g0
        for k in range(1, lag + 1):
            gk = (x[k:] @ x[:-k]) / n; s += 2 * (1 - k / (lag + 1)) * gk
        nw_t = float(ic_mean / np.sqrt(max(s, 1e-18) / n))
    spread = np.array([top_rets[d] - bot_rets[d] for d in top_sets]); turn = []
    prev = None
    for dt in sig:
        if dt not in top_sets: continue
        if prev is not None and len(prev) and len(top_sets[dt]): turn.append(0.5 * len(prev ^ top_sets[dt]) / max(len(prev), 1))
        prev = top_sets[dt]
    years = pd.Series(ics, index=pd.to_datetime([p["date"] for p in per])).groupby(lambda x: x.year).mean().round(4).to_dict() if per else {}
    avg_n_val = round(float(np.mean([p["n"] for p in per])), 1) if per else None
    return {"factor": factor, "source": source, "label": label, "freq": freq, "neutralize": neutralize,
            "start": min(dates) if dates else None, "end": max(dates) if dates else None,
            "n_periods": n, "avg_n": avg_n_val,
            "ic_mean": round(ic_mean, 5) if n else None, "ic_std": round(ic_std, 5) if n else None,
            "icir": round(float(icir), 3) if n > 1 else None, "t_stat": round(float(t), 2) if n > 1 else None,
            "newey_west_t": round(nw_t, 2) if np.isfinite(nw_t) else None,
            "positive_rate": round(float(np.mean(np.asarray(ics) > 0)), 3) if n else None,
            "long_short_mean": round(float(np.mean(spread)), 5) if len(spread) else None,
            "long_short_t": round(float(np.mean(spread) / np.std(spread, ddof=1) * np.sqrt(len(spread))), 2) if len(spread) > 1 and np.std(spread, ddof=1) > 0 else None,
            "top_decile_mean": round(float(np.mean(list(top_rets.values()))), 5) if top_rets else None,
            "top_decile_turnover": round(float(np.mean(turn)), 3) if turn else None,
            "ic_by_year": {str(k): float(v) for k, v in years.items()},
            "note": "research evaluation only; full-sample unless a walk-forward/OOS flag is later added; no multiple-testing adjustment; no OOS claim"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--factor", nargs="+", required=True)
    ap.add_argument("--source", choices=["self", "user"], default="self")
    ap.add_argument("--label", default="fwd_20")
    ap.add_argument("--start", default=None); ap.add_argument("--end", default=None)
    ap.add_argument("--neutralize", choices=["none", "industry", "industry_size_proxy"], default="industry")
    ap.add_argument("--freq", choices=["month", "day"], default="month")
    ap.add_argument("--panel", default=None, help="optional factor panel parquet (default fullA_v2, TTM-fixed)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(); results = []
    for f in a.factor:
        r = evaluate(f, a.source, a.label, a.start, a.end, a.neutralize, a.freq, a.panel); results.append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "ic_by_year"}, ensure_ascii=False))
    if a.out:
        Path(a.out).write_text(json.dumps(results if len(results) > 1 else results[0], ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
