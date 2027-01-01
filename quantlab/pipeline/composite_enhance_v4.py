"""Systematic composite enhancement strategy v4: hierarchical, annual/quarterly.

This is a research rebuild after the TTM/PIT invalidations.  It is deliberately
not a whitelist or production strategy.

Perception hierarchy (整体感知 -> 分层感知):

  L0 institutional/supply context (G/H/F/B): external data mostly missing;
      reported as limitations, never replaced with fabricated signals.
  L1 market state (A): HS300 trend (vs MA200) + full-A breadth (share with
      close > MA20) -> risk_on / neutral / defensive; controls exposure.
  L2 factor family (B/E): PIT-safe price-volume + financial factors selected
      from a fixed candidate pool using training-window industry-neutral IC,
      conditional on the current market state; signs are estimated, never
      hand-picked.  Only families with a factor passing BH-FDR q<=0.10 are
      used (global family-best fallback if none pass); selection/weights are
      refreshed annually or quarterly.
  L3 stock / industry (A/E): composite score, top-300 float-mcap large-cap
      proxy, top-50 float-mcap weighted (5% single-name cap, 20% industry cap),
      signal-day-close execution (not strict T+1); holding-period returns are
      exact total returns compounding daily fwd_1 from signal close to period
      end, and the equal-weight top-300 proxy is the selection benchmark.
  L4 execution/cost (F): 7.5bp buy / 12.5bp sell, 2x cost stress, turnover.
  L5 evaluation (E): 2021-2022 training; 2023 validation segment (design
      contaminated); 2024-2026 post-hoc; no clean OOS; block-bootstrap
      p-values; trial registry.

Rebalance/update modes:
  * annual                  — annual selection + annual rebalance (hold 12m)
  * annual_update_quarterly — annual selection fixed for the year + quarterly
                              rebalance/state check (hold 3m)
  * quarterly               — quarterly selection + quarterly rebalance (hold 3m)
All modes use state-conditioned factor selection (only families with an
FDR-passing factor are represented unless the global fallback triggers) and a
fixed risk overlay (0.5/0.75/1.0 exposure by state).  Base (no overlay)
versions are reported alongside; no mode is promoted to production.
"""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import norm

from ..core import RunContext
from ..core.paths import LAKE, REPORTS, ROOT
from ..evaluation.metrics import deflated_sharpe_ratio, max_drawdown, sharpe

# Optional override for repaired-panel sensitivity studies.  Defaults are the
# published fullA_v2 panel; no existing report changes unless the environment
# variables are explicitly set before import.
PANEL = Path(os.environ.get("QL_FULLA_PANEL", str(LAKE / "factors" / "fullA_v2" / "factor_panel.parquet")))
FLOAT_MCAP = Path(os.environ.get("QL_FULLA_FLOAT_MCAP", str(LAKE / "factors" / "fullA_v2" / "float_mcap.parquet")))
LEGACY_DB = ROOT / "data" / "quant.db"
OUT_JSON = REPORTS / "composite_enhance_v4.json"
OUT_TRADES = REPORTS / "composite_enhance_v4_trades.csv"
OUT_SELECTIONS = REPORTS / "composite_enhance_v4_selections.csv"

FACTORS = [
    "ret_1", "ret_5", "ret_20", "ret_60", "ret_120", "ret_250",
    "vol_20", "vol_60", "downside_vol_20", "rsi_14",
    "ma20_gap", "ma60_gap", "ma200_gap", "rsv_20", "high_250_gap", "range_20",
    "close_pos", "upper_wick", "lower_wick", "turn_20", "turn_ratio_5_20",
    "amount_20", "amount_ratio_20", "amihud_20",
    "ep_ttm", "bp", "roe_ttm", "ocf_yield", "ocf_to_eps",
    "gross_margin", "revenue_yoy", "net_profit_yoy",
]

TRAIN_MONTHS = 24
MIN_IC_PERIODS = 12
MIN_STATE_PERIODS = 8
MAX_FACTORS = 8
MIN_ABS_IC = 0.01
MIN_ABS_T = 1.0
FACTOR_CORR_CAP = 0.85
UNIVERSE_TOP = 300
UNIVERSE_COL = "float_mcap"
HOLD_N = 50
MAX_INDUSTRY_WEIGHT = 0.20
MAX_STOCK_WEIGHT = 0.05
COST_BUY = 0.00075
COST_SELL = 0.00125
RISK_FREE = 0.015
STATE_EXPOSURE = {"risk_on": 1.0, "neutral": 0.75, "defensive": 0.5}
TRIALS = 6  # 3 update/rebalance modes x base/overlay; research-trial count for DSR caveat

FAMILIES = {
    "value": ["ep_ttm", "bp", "ocf_yield", "ocf_to_eps"],
    "quality_growth": ["roe_ttm", "gross_margin", "revenue_yoy", "net_profit_yoy"],
    "low_risk": ["vol_20", "vol_60", "downside_vol_20", "range_20", "rsi_14", "high_250_gap", "rsv_20"],
    "trend_reversal": ["ret_1", "ret_5", "ret_20", "ret_60", "ret_120", "ret_250",
                       "ma20_gap", "ma60_gap", "ma200_gap", "close_pos", "upper_wick", "lower_wick"],
    "liquidity": ["amount_20", "amount_ratio_20", "turn_20", "turn_ratio_5_20", "amihud_20"],
}
FACTOR_FAMILY = {f: fam for fam, fs in FAMILIES.items() for f in fs}


def _bh(pvals) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    if len(p) == 0:
        return np.array([], dtype=float)
    order = np.argsort(p)
    q = np.empty(len(p), dtype=float)
    prev = 1.0
    for rank, idx in enumerate(order[::-1], start=1):
        rank_from_small = len(p) - rank + 1
        prev = min(prev, float(p[idx]) * len(p) / max(1, rank_from_small))
        q[idx] = min(1.0, prev)
    # q is already indexed by the original position (q[idx] was written above);
    # do NOT permute it again with out[order] = q, which silently scrambles q.
    return q


def _month_ends(con, panel: Path = PANEL) -> list[str]:
    dates = pd.Series(pd.to_datetime([str(r[0]) for r in con.execute(
        f"SELECT DISTINCT date FROM read_parquet('{panel.as_posix()}') ORDER BY date"
    ).fetchall()]))
    return dates.groupby(dates.dt.to_period("M")).max().dt.strftime("%Y-%m-%d").tolist()


def _industry_map(con, panel: Path = PANEL) -> pd.DataFrame:
    """Static latest-known industry per stock (same idea as A-layer, 128 SW-like)."""
    return con.execute(f"""
        SELECT code, arg_max(trim(industry), date) AS industry
        FROM read_parquet('{panel.as_posix()}')
        WHERE industry IS NOT NULL AND trim(industry) <> ''
        GROUP BY code
    """).df()


def _load_monthly(panel: Path = PANEL):
    con = duckdb.connect()
    try:
        me = _month_ends(con, panel)
        ind = _industry_map(con, panel)
        con.register("indmap", ind)
        con.register("me", pd.DataFrame({"date": me}))
        cols = ",".join("f." + c for c in FACTORS)
        d = con.execute(f"""
            SELECT f.date, f.code, f.eligible_ic, f.amount_20, f.fwd_20,
                   m.industry, {cols}
            FROM read_parquet('{panel.as_posix()}') f
            JOIN me USING (date)
            JOIN indmap m USING (code)
            WHERE f.eligible_ic = 1
        """).df()
        fm = con.execute(f"""
            SELECT date, code, float_mcap FROM read_parquet('{FLOAT_MCAP.as_posix()}')
            WHERE date IN (SELECT date FROM me)
        """).df()
        d = d.merge(fm, on=["date", "code"], how="left")
        # Forward returns must NOT be filtered by eligible_ic: a stock held at
        # the signal date still earns its future return even if it becomes
        # ineligible at a later month-end (limit-up, ST, suspension, etc.).
        fwd = con.execute(f"""
            SELECT f.date, f.code, f.fwd_20
            FROM read_parquet('{panel.as_posix()}') f
            JOIN me USING (date)
        """).df()
        # month-end full-A breadth: share of eligible stocks with close > MA20
        breadth = con.execute(f"""
            SELECT date, avg(CASE WHEN eligible_ic=1 THEN
                       CASE WHEN ma20_gap > 0 THEN 1.0 ELSE 0.0 END END) AS breadth20
            FROM read_parquet('{panel.as_posix()}') f JOIN me USING (date)
            GROUP BY 1 ORDER BY 1
        """).df()
    finally:
        con.close()
    return d, me, ind, breadth, fwd


def _hs300_state(month_ends: list[str]) -> pd.DataFrame:
    con = sqlite3.connect(str(LEGACY_DB))
    try:
        ix = pd.read_sql_query("SELECT date, close FROM index_daily WHERE index_code='000300' ORDER BY date", con)
    finally:
        con.close()
    ix["date"] = pd.to_datetime(ix["date"])
    ix["close"] = pd.to_numeric(ix["close"], errors="coerce")
    ix["ma200"] = ix["close"].rolling(200, min_periods=120).mean()
    ix = ix.set_index("date").sort_index()
    rows = []
    for dt in month_ends:
        ts = pd.Timestamp(dt)
        avail = ix.loc[:ts]
        if len(avail) == 0:
            continue
        last = avail.iloc[-1]
        rows.append({"date": dt, "hs300_close": float(last["close"]),
                     "hs300_ma200": float(last["ma200"]) if pd.notna(last["ma200"]) else np.nan})
    return pd.DataFrame(rows)


def _state_labels(panel_monthly: pd.DataFrame, me: list[str], breadth: pd.DataFrame) -> pd.DataFrame:
    hs = _hs300_state(me)
    x = hs.merge(breadth, on="date", how="inner")
    def label(r):
        if pd.isna(r["hs300_ma200"]) or pd.isna(r["breadth20"]):
            return "neutral"
        trend = r["hs300_close"] >= r["hs300_ma200"]
        br = r["breadth20"] >= 0.35
        if trend and br:
            return "risk_on"
        if (not trend) and (not br):
            return "defensive"
        return "neutral"
    x["state"] = x.apply(label, axis=1)
    return x


def _prepare_monthly_ic(d: pd.DataFrame, fwd_col: str = "fwd_20",
                        industry_neutral: bool = True) -> tuple[pd.DataFrame, dict]:
    """Monthly industry-neutral rank IC table for every candidate factor."""
    records = []
    for dt, g in d.groupby("date", sort=True):
        if len(g) < 100:
            continue
        y = pd.to_numeric(g[fwd_col], errors="coerce")
        ok_y = y.notna()
        if ok_y.sum() < 80:
            continue
        yr = y[ok_y].rank(pct=True)
        ind = g.loc[ok_y, "industry"].astype(str)
        for f in FACTORS:
            x = pd.to_numeric(g.loc[ok_y, f], errors="coerce")
            ok = x.notna()
            if ok.sum() < max(80, int(0.5 * ok_y.sum())):
                continue
            xr = x[ok].rank(pct=True)
            if industry_neutral:
                xr = xr - xr.groupby(ind[ok]).transform("mean")
            if xr.std() < 1e-12:
                continue
            ic = float(xr.corr(yr[ok]))
            if np.isfinite(ic):
                records.append({"date": dt, "factor": f, "ic": ic, "n": int(ok.sum())})
    ic = pd.DataFrame(records)
    return ic, {}


def _select_factors(ic: pd.DataFrame, train_dates: list[str], state: str,
                    states: pd.DataFrame, factor_returns: pd.DataFrame,
                    family_balanced: bool = True, families: dict | None = None,
                    per_family: int = 1) -> tuple[list[dict], dict]:
    """Select signed factors from trailing monthly IC, conditioned on current state.

    Uses only ``train_dates`` (strictly before the signal date).  Signs and
    weights are estimated; no factor direction is hard-coded.
    """
    train = ic[ic["date"].isin(train_dates)].copy()
    if train.empty:
        return [], {"n_train": 0, "n_state": 0}
    st = states.set_index("date")["state"].to_dict()
    train["state"] = train["date"].map(st)
    all_stats = []
    for f in FACTORS:
        x = train[train["factor"] == f]
        if len(x) < MIN_IC_PERIODS:
            continue
        all_mean = float(x["ic"].mean())
        all_std = float(x["ic"].std(ddof=1))
        t_all = all_mean / all_std * np.sqrt(len(x)) if all_std > 0 else np.nan
        xs = x[x["state"] == state]
        n_state = len(xs)
        if n_state >= MIN_STATE_PERIODS:
            state_mean = float(xs["ic"].mean())
            state_std = float(xs["ic"].std(ddof=1))
            sigma = state_std if state_std > 0 else all_std
            score = 0.7 * state_mean + 0.3 * all_mean
            t_stat = score / sigma * np.sqrt(n_state) if sigma > 0 else np.nan
            effective_n = n_state
            used_state = True
        else:
            state_mean = np.nan
            score = all_mean
            t_stat = t_all
            effective_n = len(x)
            used_state = False
        all_stats.append({
            "factor": f, "mean_ic": all_mean, "t_all": t_all, "n_all": len(x),
            "state_mean_ic": state_mean, "n_state": n_state, "score": score,
            "t_score": t_stat, "used_state": used_state, "n_effective": effective_n,
        })
    stats = pd.DataFrame(all_stats)
    fams = families or FAMILIES
    allowed = {f for fs in fams.values() for f in fs}
    if families:
        stats = stats[stats["factor"].isin(allowed)].copy()
    if stats.empty:
        return [], {"n_train": len(train_dates), "n_state": 0}
    stats["p_value"] = 2.0 * (1.0 - norm.cdf(stats["t_score"].abs()))
    stats["q_bh"] = _bh(stats["p_value"].fillna(1.0).to_numpy())
    min_eff = np.where(stats["used_state"], MIN_STATE_PERIODS, MIN_IC_PERIODS)
    # Keep each comparison explicit: Python's bitwise ``&`` binds tighter than
    # ``>=``, so an unparenthesised mix would silently turn the FDR screen into
    # a different boolean expression.  This mask is the actual q<=0.10 gate.
    fdr_ok = (
        (stats["score"].abs().to_numpy() >= MIN_ABS_IC)
        & (stats["t_score"].abs().to_numpy() >= MIN_ABS_T)
        & (stats["n_effective"].to_numpy() >= min_eff)
        & (stats["q_bh"].to_numpy() <= 0.10)
    )
    strict = stats[fdr_ok].copy()
    fdr_fallback = bool(strict.empty)
    eligible = strict if not fdr_fallback else stats[stats["n_effective"].to_numpy() >= min_eff].copy()
    if family_balanced:
        # Two-level selection: family -> best factor in family; equal family weights.
        selected = []
        for fam, fs in fams.items():
            sub = eligible[eligible["factor"].isin(fs)]
            if sub.empty:
                continue
            sub = sub.sort_values("t_score", key=lambda s: s.abs(), ascending=False)
            for f in sub["factor"].head(max(1, per_family)).tolist():
                selected.append(f)
        # require at least two families; otherwise fall back to all-factor scan
        if len(selected) >= 2:
            out = []
            for f in selected:
                row = stats[stats["factor"] == f].iloc[0]
                out.append({
                    "factor": f, "family": FACTOR_FAMILY.get(f), "sign": int(np.sign(row["score"]) or 1),
                    "weight": 1.0 / len(selected), "ic": float(row["score"]),
                    "ic_all": float(row["mean_ic"]),
                    "ic_state": (None if pd.isna(row["state_mean_ic"]) else float(row["state_mean_ic"])),
                    "t": float(row["t_score"]), "n": int(row["n_effective"]), "used_state": bool(row["used_state"]),
                    "q_bh": float(row["q_bh"]),
                })
            return out, {"n_train": len(train_dates), "n_state": int(train.loc[train["state"] == state, "date"].nunique()),
                         "method": "family_best_equal_fallback" if fdr_fallback else "family_best_equal",
                         "fdr_fallback": fdr_fallback, "n_fdr_pass": int(len(strict))}
    eligible = eligible.sort_values("t_score", key=lambda s: s.abs(), ascending=False)
    # correlation pruning: monthly IC-series correlation over the training window
    pivot = train.pivot_table(index="date", columns="factor", values="ic")
    corr = pivot.corr()
    selected = []
    for _, row in eligible.iterrows():
        f = row["factor"]
        if any(abs(corr.loc[f, s]) > FACTOR_CORR_CAP for s in selected if f in corr.index and s in corr.columns):
            continue
        selected.append(f)
        if len(selected) >= MAX_FACTORS:
            break
    if not selected:
        selected = eligible["factor"].head(5).tolist()
    out = []
    for f in selected:
        row = stats[stats["factor"] == f].iloc[0]
        out.append({
            "factor": f, "family": FACTOR_FAMILY.get(f), "sign": int(np.sign(row["score"]) or 1),
            "weight": 1.0 / len(selected), "ic": float(row["score"]),
            "ic_all": float(row["mean_ic"]), "ic_state": (None if pd.isna(row["state_mean_ic"]) else float(row["state_mean_ic"])),
            "t": float(row["t_score"]), "n": int(row["n_effective"]), "used_state": bool(row["used_state"]),
            "q_bh": float(row["q_bh"]),
        })
    return out, {"n_train": len(train_dates), "n_state": int(train.loc[train["state"] == state, "date"].nunique()),
                 "method": "top_abs_t_corr_cap_fallback" if fdr_fallback else "top_abs_t_corr_cap",
                 "fdr_fallback": fdr_fallback, "n_fdr_pass": int(len(strict))}


def _score_and_select(d: pd.DataFrame, signal_date: str, selected: list[dict],
                      universe_top: int = UNIVERSE_TOP, hold_n: int = HOLD_N,
                      universe_col: str = "amount_20", neutralize_industry: bool = True,
                      apply_caps: bool = True, max_stock_weight: float = MAX_STOCK_WEIGHT,
                      max_industry_weight: float = MAX_INDUSTRY_WEIGHT) -> tuple[pd.DataFrame, pd.DataFrame]:
    g = d[d["date"] == signal_date].copy()
    if g.empty or not selected:
        return g, pd.DataFrame()
    fs = [s["factor"] for s in selected]
    z = pd.DataFrame(index=g.index)
    for s in selected:
        f = s["factor"]
        x = pd.to_numeric(g[f], errors="coerce")
        r = x.rank(pct=True)
        if neutralize_industry:
            r = r - r.groupby(g["industry"]).transform("mean")
        z[f] = r * s["sign"] * s.get("weight", 1.0)
    g["score"] = z.sum(axis=1, min_count=max(1, len(selected) // 2))
    g = g[g["score"].notna()].copy()
    # liquid universe; score ranking within top amount_20 names
    amount = pd.to_numeric(g[universe_col], errors="coerce")
    g["universe_col_num"] = amount
    g = g.sort_values(["universe_col_num", "score"], ascending=[False, False])
    pool = g.head(universe_top).copy()
    pool = pool.sort_values(["score", "universe_col_num"], ascending=[False, False])
    max_ind = max(1, int(np.floor(max_industry_weight * hold_n)))
    picks, ind_count = [], {}
    for r in pool.itertuples():
        ind = str(r.industry)
        if ind_count.get(ind, 0) >= max_ind:
            continue
        picks.append(r.code)
        ind_count[ind] = ind_count.get(ind, 0) + 1
        if len(picks) >= hold_n:
            break
    # if industry cap prevented filling hold_n, fill from remaining pool (rare)
    if len(picks) < hold_n:
        for r in pool.itertuples():
            if r.code not in picks:
                picks.append(r.code)
            if len(picks) >= hold_n:
                break
    out = pool[pool["code"].isin(picks)].copy()
    # Float-mcap weights with single-stock and industry caps (benchmark-like
    # enhancement rather than an unintended equal-weight small-cap portfolio).
    mcap = pd.to_numeric(out.get("float_mcap"), errors="coerce")
    if (not apply_caps) and mcap is not None and mcap.notna().sum() >= max(5, int(0.5 * len(out))) and mcap.fillna(0).sum() > 0:
        w = mcap.fillna(0.0).to_numpy(dtype=float)
        out["weight"] = w / w.sum()
    elif mcap is None or mcap.notna().sum() < max(5, int(0.5 * len(out))) or mcap.fillna(0).sum() <= 0:
        out["weight"] = 1.0 / max(1, len(out))
    else:
        w = mcap.fillna(0.0).to_numpy(dtype=float)
        w = w / w.sum()
        inds = out["industry"].astype(str).to_numpy()
        for _ in range(100):
            changed = False
            over = w > max_stock_weight + 1e-12
            if over.any():
                excess = float((w[over] - max_stock_weight).sum())
                w[over] = max_stock_weight
                free = w < max_stock_weight - 1e-9
                if free.any():
                    w[free] += excess * w[free] / w[free].sum()
                    changed = True
            sums = pd.Series(w).groupby(inds).sum()
            over_ind = sums[sums > max_industry_weight + 1e-12]
            if len(over_ind):
                for ind, tot in over_ind.items():
                    mask = inds == ind
                    w[mask] *= max_industry_weight / tot
                excess = 1.0 - float(w.sum())
                free = ~pd.Series(inds).isin(over_ind.index).to_numpy()
                if excess > 1e-12 and free.any():
                    w[free] += excess * w[free] / w[free].sum()
                    changed = True
            if not changed:
                break
        if w.sum() <= 0 or not np.isfinite(w).all():
            w = np.full(len(out), 1.0 / len(out))
        w = np.clip(w, 0.0, None)
        w = w / w.sum()
        out["weight"] = w
    out["industry_cap"] = max_ind
    return pool, out


_TOTAL_RETURN_INDEX_CACHE: dict[str, pd.DataFrame] = {}


def _load_total_return_index(panel: Path = PANEL, start: str = "2022-12-01") -> pd.DataFrame:
    """Daily total-return price index at close, built from unfiltered fwd_1.

    The backtest needs the return of the *actual* holding interval
    (signal-date close to period-end close).  Monthly ``fwd_20`` is a
    20-trading-day label, not a calendar-month return; compounding it across
    months drops month-end days and, in short months, reaches into the next
    month.  This index compounds every daily fwd_1 in the interval instead, so
    the interval return is exact total return (including dividends/splits as
    encoded in fwd_1) and has no post-period leakage.

    Index rows are trading dates; values are a total-return price level at the
    close.  An interval return is ``index[end] / index[signal] - 1``.
    """
    key = f"{panel}|{start}"
    cached = _TOTAL_RETURN_INDEX_CACHE.get(key)
    if cached is not None:
        return cached
    con = duckdb.connect()
    try:
        df = con.execute(f"""
            SELECT date, code, fwd_1 FROM read_parquet('{panel.as_posix()}')
            WHERE date >= '{start}' AND date <= '2026-12-31'
        """).df()
    finally:
        con.close()
    df["date"] = df["date"].astype(str)
    px = df.pivot(index="date", columns="code", values="fwd_1").sort_index()
    cum = (1.0 + px.fillna(0.0)).cumprod()
    base = cum.shift(1)
    if len(base):
        base.iloc[0] = 1.0
    base = base.ffill().fillna(1.0)
    _TOTAL_RETURN_INDEX_CACHE[key] = base
    return base


def _period_returns(d: pd.DataFrame, signal_date: str, picks: list[str],
                    weights: dict | None, month_ends: list[str], hold_months: int,
                    universe_top: int = UNIVERSE_TOP, universe_col: str = UNIVERSE_COL,
                    fwd_panel: pd.DataFrame | None = None,
                    total_return_index: pd.DataFrame | None = None) -> tuple[dict, dict]:
    """Exact holding-period total returns for stocks/pool/HS300.

    Stock and equal-weight-pool returns compound daily ``fwd_1`` from the
    signal-date close to the period-end close (see
    :func:`_load_total_return_index`).  ``fwd_20`` remains the label for factor
    IC/selection, but it is no longer chained into a fake multi-month return.
    ``fwd_panel`` is accepted for backward compatibility and ignored here.
    """
    i = month_ends.index(signal_date)
    if i + hold_months >= len(month_ends):
        raise ValueError("not enough forward months")
    end_date = month_ends[i + hold_months]
    g = d[d["date"] == signal_date].copy()
    base = total_return_index if total_return_index is not None else _load_total_return_index()
    if signal_date not in base.index or end_date not in base.index:
        raise ValueError(f"total-return index missing {signal_date} or {end_date}")

    def interval(codes: list[str]) -> pd.Series:
        if not codes:
            return pd.Series(dtype=float)
        sub = base.reindex(columns=list(codes)).loc[[signal_date, end_date]]
        r = sub.iloc[1].astype(float) / sub.iloc[0].astype(float) - 1.0
        return r.replace([np.inf, -np.inf], np.nan)

    stock_r = interval(picks)
    missing = int(stock_r.isna().sum()) if len(stock_r) else 0
    stock_r = stock_r.fillna(0.0)
    if weights:
        w = pd.Series({c: float(weights.get(c, 0.0)) for c in picks}, dtype=float)
        w = w / w.sum() if w.sum() > 0 else pd.Series(1.0 / max(1, len(picks)), index=picks)
        gross = float((w * stock_r.reindex(w.index)).sum()) if len(w) else 0.0
    else:
        gross = float(stock_r.mean()) if len(stock_r) else 0.0
    pool_codes = g.sort_values(universe_col, ascending=False).head(universe_top)["code"].tolist()
    pool_r = interval(pool_codes).fillna(0.0)
    pool = float(pool_r.mean()) if len(pool_r) else 0.0
    # HS300 close-to-close over same period
    con = sqlite3.connect(str(LEGACY_DB))
    try:
        ix = pd.read_sql_query("SELECT date, close FROM index_daily WHERE index_code='000300' ORDER BY date", con)
    finally:
        con.close()
    ix["date"] = ix["date"].astype(str)
    m = ix.set_index("date")["close"].astype(float)
    hs = float(m.get(end_date, np.nan) / m.get(signal_date, np.nan) - 1.0) if signal_date in m.index and end_date in m.index else np.nan
    return {"gross": gross, "pool": pool, "hs300": hs, "missing_fwd": missing,
            "end_date": end_date, "n_picks": len(picks)}, {"return_by_code": stock_r.to_dict()}


def _turnover_cost(old: dict[str, float] | list[str], new: dict[str, float] | list[str]) -> tuple[float, float]:
    if isinstance(old, dict):
        ow = old
    else:
        ow = {c: 1.0 / len(old) for c in old} if old else {}
    if isinstance(new, dict):
        nw = new
    else:
        nw = {c: 1.0 / len(new) for c in new} if new else {}
    keys = set(ow) | set(nw)
    buy = sum(max(0.0, nw.get(c, 0.0) - ow.get(c, 0.0)) for c in keys)
    sell = sum(max(0.0, ow.get(c, 0.0) - nw.get(c, 0.0)) for c in keys)
    return float(buy + sell), float(buy * COST_BUY + sell * COST_SELL)


def _metrics(rows: pd.DataFrame, ppy: int, *, cost_mult: float = 1.0) -> dict:
    if rows.empty:
        return {}
    net = rows["net"].to_numpy(dtype=float) if cost_mult == 1.0 else rows["net_stress2"].to_numpy(dtype=float)
    hs = rows["hs300"].fillna(0.0).to_numpy(dtype=float)
    pool = rows["pool"].fillna(0.0).to_numpy(dtype=float)
    nav = np.cumprod(1.0 + net)
    total = float(nav[-1] - 1.0)
    years = len(net) / ppy
    cagr = float(nav[-1] ** (1.0 / years) - 1.0) if years > 0 else np.nan
    vol = float(np.std(net, ddof=1) * np.sqrt(ppy)) if len(net) > 1 else np.nan
    ex_hs = net - hs
    ex_pool = net - pool
    def stats(ex):
        m, s = float(np.mean(ex)), float(np.std(ex, ddof=1)) if len(ex) > 1 else np.nan
        return {"mean": m, "t": m / s * np.sqrt(len(ex)) if s and s > 0 else None,
                "ir": m / s * np.sqrt(ppy) if s and s > 0 else None,
                "win": float((ex > 0).mean()) if len(ex) else None}
    h, p = stats(ex_hs), stats(ex_pool)
    return {
        "periods": len(net), "total": round(total, 4), "cagr": round(cagr, 4),
        "vol": round(vol, 4) if np.isfinite(vol) else None,
        "sharpe": round(float((np.mean(net) * ppy - RISK_FREE) / vol), 2) if vol and vol > 0 else None,
        "mdd": round(float(max_drawdown(nav)), 4),
        "hs300_total": round(float(np.prod(1 + hs) - 1), 4),
        "pool_total": round(float(np.prod(1 + pool) - 1), 4),
        "excess_hs_mean": round(h["mean"], 4), "excess_hs_t": round(h["t"], 2) if h["t"] is not None else None,
        "excess_hs_ir": round(h["ir"], 2) if h["ir"] is not None else None, "win_vs_hs": round(h["win"], 3) if h["win"] is not None else None,
        "excess_pool_mean": round(p["mean"], 4), "excess_pool_t": round(p["t"], 2) if p["t"] is not None else None,
        "excess_pool_ir": round(p["ir"], 2) if p["ir"] is not None else None, "win_vs_pool": round(p["win"], 3) if p["win"] is not None else None,
        "avg_turnover": round(float(rows["turnover"].mean()), 3),
        "total_cost": round(float(rows["cost"].sum()), 4),
        "total_cost_stress2": round(float(rows["cost"].sum()) * 2, 4),
        "avg_exposure": round(float(rows["exposure"].mean()), 3),
    }


def _block_bootstrap_p(ex, block: int, reps: int = 1999, seed: int = 20270101):
    x = np.asarray(ex, dtype=float)
    if len(x) < 8 or not np.isfinite(x).all():
        return None
    rng = np.random.default_rng(seed)
    n = len(x)
    means = []
    for _ in range(reps):
        nb = int(np.ceil(n / block))
        starts = rng.integers(0, n, size=nb)
        idx = np.concatenate([(int(s) + np.arange(block)) % n for s in starts])[:n]
        means.append(float(np.mean(x[idx])))
    means = np.asarray(means)
    return float(2.0 * min(np.mean(means >= 0), np.mean(means <= 0)))


def _run_variant(d, month_ends, states, ic, fwd_panel, *, mode: str, overlay: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Backtest one mode; factor selection strictly uses dates before signal."""
    if mode == "annual":
        sigs = [m for m in month_ends if m[5:7] == "12" and "2022-01-01" <= m <= "2025-12-31"]
        hold = 12
        ppy = 1
    elif mode in ("quarterly", "annual_update_quarterly"):
        sigs = [m for m in month_ends if m[5:7] in ("03", "06", "09", "12") and "2022-12-01" <= m <= "2026-09-30"]
        hold = 3
        ppy = 4
    else:
        raise ValueError(mode)
    state_map = states.set_index("date").to_dict("index")
    rows, selections = [], []
    old: dict[str, float] = {}
    sel_cache: dict[str, tuple[list[dict], dict, str]] = {}
    for sig in sigs:
        i = month_ends.index(sig)
        if i + hold >= len(month_ends):
            continue
        if mode == "annual_update_quarterly":
            if sig[5:7] == "12":
                sel_date = sig
            else:
                prior_dec = [m for m in month_ends if m[5:7] == "12" and m < sig]
                sel_date = prior_dec[-1] if prior_dec else sig
        else:
            sel_date = sig
        state = state_map.get(sig, {}).get("state", "neutral")
        state_sel = state_map.get(sel_date, {}).get("state", "neutral")
        if sel_date not in sel_cache:
            j = month_ends.index(sel_date)
            before = [m for m in month_ends[:j] if m < sel_date]
            train_dates = before[-TRAIN_MONTHS:]
            sel, meta = _select_factors(ic, train_dates, state_sel, states, pd.DataFrame())
            sel_cache[sel_date] = (sel, meta, state_sel)
        selected, sel_meta, state_sel = sel_cache[sel_date]
        if not selected:
            continue
        pool, picks_df = _score_and_select(d, sig, selected,
                                           universe_top=UNIVERSE_TOP, hold_n=HOLD_N,
                                           universe_col=UNIVERSE_COL)
        if picks_df.empty:
            continue
        picks = picks_df["code"].tolist()
        weights = dict(zip(picks_df["code"].astype(str), picks_df["weight"].astype(float)))
        rets, _ = _period_returns(d, sig, picks, weights, month_ends, hold,
                                  universe_top=UNIVERSE_TOP, universe_col=UNIVERSE_COL,
                                  fwd_panel=fwd_panel)
        turnover, cost = _turnover_cost(old, weights)
        exposure = STATE_EXPOSURE.get(state, 0.75) if overlay else 1.0
        gross = rets["gross"]
        net_eq = (1.0 + gross) * (1.0 - cost) - 1.0
        net = exposure * net_eq
        net_stress = exposure * ((1.0 + gross) * (1.0 - 2.0 * cost) - 1.0)
        end_date = rets["end_date"]
        return_year = str(end_date[:4])
        period = return_year if mode == "annual" else f"{return_year}Q{(int(end_date[5:7]) - 1) // 3 + 1}"
        rows.append({
            "mode": mode, "signal_date": sig, "selection_date": sel_date, "end_date": end_date,
            "period": period, "return_year": return_year, "state": state, "selection_state": state_sel,
            "overlay": bool(overlay), "exposure": exposure, "n_picks": len(picks),
            "gross": gross, "turnover": turnover, "cost": cost, "net": net,
            "net_stress2": net_stress, "pool": rets["pool"], "hs300": rets["hs300"],
            "missing_fwd": rets["missing_fwd"], "n_factors": len(selected),
            "max_weight": float(max(weights.values())) if weights else None,
            "factors": "|".join(f"{x['factor']}:{x['sign']}" for x in selected),
        })
        selections.append({
            "mode": mode, "overlay": bool(overlay), "signal_date": sig, "selection_date": sel_date,
            "state": state, "selection_state": state_sel,
            "n_train_months": len(train_dates), "n_state_months": sel_meta["n_state"],
            "selection_fdr_fallback": bool(sel_meta.get("fdr_fallback", False)),
            "selection_n_fdr_pass": int(sel_meta.get("n_fdr_pass", len(selected))),
            "selected": selected, "n_factors": len(selected), "picks": picks, "holdings": len(picks),
            "weights": weights,
            "exposure": exposure, "turnover": turnover, "cost": cost,
        })
        old = weights
    return pd.DataFrame(rows), pd.DataFrame(selections)


def main() -> int:
    d, me, ind, breadth, fwd_panel = _load_monthly()
    states = _state_labels(d, me, breadth)
    ic, _ = _prepare_monthly_ic(d)
    print(f"[v4] monthly rows={len(d):,} dates={d.date.nunique()} states={states.state.value_counts().to_dict()} "
          f"ic_rows={len(ic):,}", flush=True)
    variants = {}
    all_rows, all_sels = [], []
    for mode in ("annual", "annual_update_quarterly", "quarterly"):
        for overlay in (False, True):
            name = f"{mode}_{'enhanced' if overlay else 'base'}"
            r, s = _run_variant(d, me, states, ic, fwd_panel, mode=mode, overlay=overlay)
            variants[name] = {"mode": mode, "overlay": overlay, "rows": r, "selections": s}
            if not r.empty:
                all_rows.append(r); all_sels.append(s)
    if not all_rows:
        raise RuntimeError("no variant produced rows")
    trades = pd.concat(all_rows, ignore_index=True)
    sels = pd.concat(all_sels, ignore_index=True)
    trades.to_csv(OUT_TRADES, index=False, encoding="utf-8-sig")
    # selections contain list/dict columns; flatten selected into JSON strings for CSV
    sels_csv = sels.copy()
    sels_csv["selected"] = sels_csv["selected"].apply(lambda x: json.dumps(x, ensure_ascii=False))
    sels_csv["picks"] = sels_csv["picks"].apply(lambda x: "|".join(x))
    sels_csv["weights"] = sels_csv["weights"].apply(lambda x: json.dumps(x, ensure_ascii=False))
    sels_csv.to_csv(OUT_SELECTIONS, index=False, encoding="utf-8-sig")

    results = {}
    for name, v in variants.items():
        r = v["rows"]
        if r.empty:
            continue
        ppy = 1 if v["mode"] == "annual" else 4
        val = r[r["return_year"] == "2023"]
        post = r[r["return_year"].astype(int) >= 2024]
        allm = r
        out = {"mode": v["mode"], "overlay": v["overlay"],
               "val_2023": _metrics(val, ppy), "posthoc_2024_2026": _metrics(post, ppy),
               "all": _metrics(allm, ppy),
               "cost_stress2_all": _metrics(allm, ppy, cost_mult=2.0),
               "yearly": {}}
        for y, g in r.groupby("return_year"):
            out["yearly"][str(y)] = round(float(np.prod(1 + g["net"]) - 1), 4)
        # block bootstrap of quarterly excess returns (annual n=4 is too small)
        if v["mode"] in ("quarterly", "annual_update_quarterly"):
            out["boot_p_excess_hs"] = _block_bootstrap_p((r["net"] - r["hs300"]).to_numpy(), block=4)
            out["boot_p_excess_pool"] = _block_bootstrap_p((r["net"] - r["pool"]).to_numpy(), block=4)
        # DSR is only a trial-counted screening hint; n_trials=6 (3 modes x base/overlay)
        dsr = deflated_sharpe_ratio(r["net"].to_numpy(), n_trials=TRIALS)
        out["dsr"] = round(float(dsr.get("dsr", np.nan)), 3) if np.isfinite(dsr.get("dsr", np.nan)) else None
        out["dsr_note"] = f"n_trials={TRIALS} (annual/quarterly x base/overlay); factor-selection trials not included; not clean OOS"
        results[name] = out
    # selection change summary
    sel_summary = {}
    for name, v in variants.items():
        s = v["selections"]
        if s.empty:
            continue
        changes = int((s["factors"].diff().fillna("") != "").sum()) if "factors" in s else None
        counts = s["n_factors"].value_counts().sort_index().to_dict() if "n_factors" in s else {}
        sel_summary[name] = {"rebalances": int(len(s)),
                             "factor_counts": {str(k): int(v2) for k, v2 in counts.items()},
                             "fdr_fallback_rebalances": int(s["selection_fdr_fallback"].sum()) if "selection_fdr_fallback" in s else None,
                             "fdr_pass_counts": {str(k): int(v2) for k, v2 in s["selection_n_fdr_pass"].value_counts().sort_index().items()} if "selection_n_fdr_pass" in s else None,
                             "states": s["state"].value_counts().to_dict() if "state" in s else {}}
    payload = {
        "schema": "composite_enhance_v4",
        "generated_at": pd.Timestamp.now(tz="Asia/Shanghai").isoformat(timespec="seconds"),
        "data_version": "fullA_v2 (strict PIT notice-date rebuild 2027-01-01)",
        "design": {
            "candidate_factors": FACTORS,
            "factor_selection": "trailing 24m industry-neutral rank IC, sign estimated; state-conditioned 70/30 blend where >=8 same-state months; up to one best factor per family; only factors passing BH-FDR q<=0.10, |IC|>=0.01 and |t|>=1.0 are used; if no factor passes, fall back to family-best; selected factor count can therefore be 2-5",
            "fdr_rule": "BH-FDR q<=0.10 is computed across the candidate factors in each selection window; families without a passing factor contribute nothing unless the global fallback triggers",
            "state": "HS300 close vs MA200 and full-A breadth20 (>=0.35): risk_on / neutral / defensive",
            "exposure": {"base": "1.0 all states", "enhanced": STATE_EXPOSURE},
            "universe": f"eligible_ic=1, top {UNIVERSE_TOP} by float_mcap (large-cap proxy; not official HS300 constituents)",
            "portfolio": f"top {HOLD_N} by composite from top {UNIVERSE_TOP} float_mcap; float-mcap weighted, single-name cap {int(MAX_STOCK_WEIGHT*100)}%, industry cap {int(MAX_INDUSTRY_WEIGHT*100)}%; at most floor(50*industry_cap)=10 stocks per industry",
            "rebalance_modes": {
                "annual": "year-end selection; hold 12 months; annual rebalance",
                "annual_update_quarterly": "year-end selection fixed for the year; quarterly rebalance (3-month hold), state check each quarter",
                "quarterly": "quarter-end selection; hold 3 months; quarterly rebalance",
            },
            "cost": "buy 7.5bp / sell 12.5bp; 2x stress; no impact/capacity; turnover/cost computed from adjacent target weights (no intra-period drift, no final liquidation); execution at signal-day close (not strict T+1); holding-period returns compound daily fwd_1 over the exact interval (total return; no post-period leakage); HS300 compared at month-end closes; missing stock-period returns filled 0",
            "train": "2021-01..2022-11 for first signal; trailing 24m before each signal; 2023 validation segment (design-contaminated); 2024-2026 post-hoc; no clean OOS",
            "trial_count": TRIALS,
            "mdd_definition": "mdd is the max drawdown of period-end NAV points (quarterly mode: 16 quarter-end points); it understates intra-period drawdown and is not a daily MDD",
            "primary_mode": "annual_update_quarterly was the original design main candidate (annual factor selection + quarterly rebalance); after fixing FDR/BH/forward-return bugs it is NOT the sample-best - quarterly/base has higher return and lower period-end drawdown. All six variants are reported; no mode is promoted to production.",
        },
        "layer_absorption": {
            "A market state": "HS300 trend + full-A breadth20 used for state/exposure and state-conditioned factor selection; HHI/breadth context reported elsewhere; not a hard-coded stock factor",
            "B valuation": "PIT-safe bp/ep_ttm/ocf_yield in candidate pool; ERP not used (10Y/rf data missing)",
            "C investor returns": "not used for selection; no account-level data",
            "D macro/policy": "no M2/ETF-flow data; not used",
            "E evaluation": "walk-forward selection, 2023 validation segment (design-contaminated), post-hoc 2024-2026, block bootstrap, cost stress, DSR caveat, trial count",
            "F execution/fairness": "signal-day-close execution using exact interval total returns (not strict T+1), 7.5/12.5bp cost, 2x cost stress, turnover; no intraday capacity/impact; no fairness/microstructure data",
            "G capital liquidity": "data missing (0/4); used only as qualitative context; not a signal",
            "H supply/four forces": "data missing (0/6); external observations only; not a signal",
        },
        "variants": results,
        "selection_summary": sel_summary,
        "caveats": [
            "RESEARCH ONLY; no whitelist, no production, not a validated strategy.",
            "2024-2026 is repeatedly observed post-hoc, not clean OOS; 2023 is a time-ordered validation segment but the design was chosen after inspecting the full sample; 2021-2022 is training.",
            "Execution is at signal-day close (not strict T+1); holding-period returns compound daily unfiltered fwd_1 over the exact signal-to-end interval (total return), so the old month-end fwd_20 chain no longer drops month-end days or reaches into the next month; HS300 is compared at month-end closes; no limit-up/suspension/impact/capacity; cost is linear.",
            "Factor IC/selection still uses the monthly fwd_20 label (20 trading-day forward return), which is a label choice and not the portfolio return calculation. A held stock keeps earning its future return even if it becomes ineligible later; genuinely missing stock-period returns are filled with 0 and recorded as missing_fwd.",
            "FDR q<=0.10 is now enforced with explicit parentheses; corrected results select 2-5 factors (2024 selected 3, with 5 candidates passing) and differ from the earlier buggy run.",
            "mdd is period-end NAV drawdown only (16 quarterly points in quarterly mode); it understates intra-period drawdown. Monthly-path MDD is reported for v5, not for v4.",
            "Static latest industry labels use full-sample classification (a future-information approximation); industry caps and attribution are approximate.",
            "Turnover/cost use adjacent target weights, not drifted actual holdings, and ignore final liquidation; the reported cost is an approximation.",
            "Factor selection uses PIT-safe fullA_v2 factors; financial coverage in 2019-2020 is weak; strategy starts 2023.",
            "Industry is static latest-known (128 SW-like), not historical PIT; industry caps approximate.",
            "Annual mode has only 4 periods (2023-2026); metrics are illustrative, not significant.",
            "Top300 float_mcap is a large-cap proxy, not the official HS300 constituent history; HS300 price index is a reference, not an investable replicated benchmark. Pool EW is the same top300 proxy.",
            "Only 16 quarterly periods; the 2023 validation segment is small and design-contaminated (hybrid base 2023 was negative); 2024 contributes most of the gain; no clean future OOS.",
            "G/H/C/D layers lack data; they are disclosed, not fabricated into signals.",
        ],
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    ctx = RunContext.create(
        "composite_enhance_v4",
        config={"design": payload["design"], "variants": list(results)},
        seeds=[], data_versions={"fullA_v2": "strict PIT rebuild 2027-01-01"},
        notes="hierarchical composite enhancement rebuild; annual/quarterly; research only",
    )
    ctx.add_artifact(OUT_JSON, "result")
    ctx.add_artifact(OUT_TRADES, "trades")
    ctx.add_artifact(OUT_SELECTIONS, "selections")
    ctx.finalize(metrics={k: (v.get("all", {}) or {}).get("cagr") for k, v in results.items()})
    print(json.dumps({k: {x: v.get(x) for x in ("val_2023", "posthoc_2024_2026", "all", "yearly", "boot_p_excess_hs", "boot_p_excess_pool")}
                      for k, v in results.items()}, ensure_ascii=False, indent=2))
    print("saved", OUT_JSON)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
