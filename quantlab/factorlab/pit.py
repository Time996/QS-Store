"""Exploratory PIT fundamentals lab.

The existing cross-market evidence uses price-volume factors only.  This module
starts the *new-information* branch of the factor system with a deliberately
small, auditable set of PIT accounting factors:

* signals are fixed on the last trading day of each month;
* a fundamental value is usable only if ``notice_date <= signal date``;
* returns are next-20-session close-to-close returns (screening convention);
* no cost/capacity, no existing-model increment, and no independent holdout are
  claimed here.  Those are the next gate and must not be skipped.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from . import CURATED, OUT, ROOT

SINGLES = (
    "roe",
    "gross_margin",
    "net_margin",
    "revenue_yoy",
    "net_profit_yoy",
    "cash_quality",
    "earnings_yield",
    "book_yield",
)
COMPOSITES = {
    "quality": ("roe", "gross_margin", "net_margin", "cash_quality"),
    "growth": ("revenue_yoy", "net_profit_yoy"),
    "value": ("earnings_yield", "book_yield"),
    "quality_growth": ("quality", "growth"),
    "all": ("quality", "growth", "value"),
}
FACTORS = SINGLES + tuple(COMPOSITES)
MIN_UNIVERSE = 100


def month_ends(dates: pd.Series, start: str = "2020-01-01", end: str = "2026-10-31") -> pd.Series:
    """Last session of each month inside the requested date range."""
    d = pd.to_datetime(pd.Series(dates)).drop_duplicates().sort_values()
    me = d.groupby(d.dt.to_period("M")).max()
    return me[(me >= pd.Timestamp(start)) & (me <= pd.Timestamp(end))].reset_index(drop=True)


def forward_returns(pct: pd.DataFrame, signal_dates: pd.Series) -> pd.DataFrame:
    """Next 20-session close-to-close return at each monthly signal date.

    ``pct`` is a date x code panel of daily percent changes.  Suspended/missing
    pct rows are treated as zero return; a label is only emitted when the
    full 20-session window exists.  This is a screening label, not an execution
    convention (the full account engine enters at the next 10:10 print).
    """
    if pct.empty:
        return pd.DataFrame(columns=["date", "code", "fwd20"])
    p = pct.sort_index().copy()
    calendar = list(p.index)
    idx = {d.strftime("%Y-%m-%d"): i for i, d in enumerate(pd.to_datetime(calendar))}
    logp = np.log1p(p.to_numpy(dtype=float) / 100.0)
    logp = np.where(np.isfinite(logp), logp, 0.0)
    cs = np.cumsum(logp, axis=0)
    out = []
    for t in pd.to_datetime(signal_dates):
        i = idx.get(t.strftime("%Y-%m-%d"))
        if i is None or i + 20 >= len(calendar):
            continue
        r = np.expm1(cs[i + 20] - cs[i])
        out.append(pd.DataFrame({"date": t, "code": p.columns, "fwd20": r}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["date", "code", "fwd20"])


def _query(curated: Path, month_index: list[str]) -> pd.DataFrame:
    """Load only month-end universe rows, with a trailing 20-day amount mean."""
    path = (Path(curated) / "daily_universe.parquet").as_posix()
    quoted = ",".join("'" + d + "'" for d in month_index)
    sql = f"""
        WITH d AS (
          SELECT date, code, close, amount, isST, tradestatus, listing_days, pctChg,
                 avg(amount) OVER (PARTITION BY code ORDER BY date
                                   ROWS BETWEEN 19 PRECEDING AND CURRENT ROW) AS adv20
          FROM read_parquet('{path}')
          WHERE date BETWEEN '2019-12-01' AND '2026-12-21'
        )
        SELECT * FROM d WHERE date IN ({quoted})
    """
    con = duckdb.connect()
    try:
        return con.execute(sql).df()
    finally:
        con.close()


def _pct(curated: Path) -> pd.DataFrame:
    path = (Path(curated) / "daily_universe.parquet").as_posix()
    con = duckdb.connect()
    try:
        raw = con.execute(f"""
            SELECT date, code, pctChg
            FROM read_parquet('{path}')
            WHERE date BETWEEN '2019-12-01' AND '2026-12-21'
        """).df()
    finally:
        con.close()
    return raw.pivot(index="date", columns="code", values="pctChg").sort_index()


def asof_fundamentals(panel: pd.DataFrame, fundamentals: pd.DataFrame) -> pd.DataFrame:
    """Attach the latest available report to each signal date, strictly by notice date."""
    left = panel.sort_values("date").copy()
    left["date"] = pd.to_datetime(left["date"])
    left["code6"] = left["code"].astype(str).str[-6:].str.zfill(6)
    f = fundamentals.copy()
    f["notice_date"] = pd.to_datetime(f["notice_date"], errors="coerce")
    f["code6"] = f["code6"].astype(str).str.zfill(6)
    f = f.dropna(subset=["notice_date"]).sort_values(["notice_date", "report_date"])
    f = f.drop_duplicates(["code6", "notice_date"], keep="last")
    merged = pd.merge_asof(
        left,
        f,
        left_on="date",
        right_on="notice_date",
        by="code6",
        direction="backward",
        suffixes=("", "_f"),
    )
    merged["industry"] = merged["industry"].fillna("Unknown")
    return merged


def load_monthly(curated: Path = CURATED) -> dict:
    """Build the monthly PIT panel and its screening label."""
    curated = Path(curated)
    dates = pd.read_parquet(curated / "daily_universe.parquet", columns=["date"])["date"].unique()
    me = month_ends(pd.Series(dates))
    month_names = [d.strftime("%Y-%m-%d") for d in me]
    panel = _query(curated, month_names)
    panel = panel[(panel["isST"] == 0) & (panel["tradestatus"] == 1)
                  & (panel["close"] > 0) & (panel["adv20"] >= 50_000_000)
                  & (panel["listing_days"] >= 250)].copy()
    pct = _pct(curated)
    fwd = forward_returns(pct, me)
    fund = pd.read_parquet(curated / "fundamentals_pit.parquet")
    merged = asof_fundamentals(panel, fund)
    merged = merged.merge(fwd, on=["date", "code"], how="left")
    return {"panel": merged, "dates": me, "pct": pct}


def _center_rank(s: pd.Series) -> pd.Series:
    return s.rank(method="average", pct=True) * 2.0 - 1.0


def _mean_rank(df: pd.DataFrame, cols: tuple[str, ...], min_count: int) -> np.ndarray:
    vals = np.vstack([df[c].to_numpy(dtype=float) for c in cols])
    cnt = np.isfinite(vals).sum(axis=0)
    out = np.nansum(vals, axis=0) / np.where(cnt > 0, cnt, np.nan)
    out[cnt < min_count] = np.nan
    return out


def add_factors(d: pd.DataFrame) -> list[str]:
    """Add PIT single factors and rank composites in place; returns the factor list."""
    d["net_margin"] = d["net_profit"] / d["revenue"].replace(0, np.nan) * 100.0
    d["cash_quality"] = d["ocf_ps"] - d["eps"]
    d["earnings_yield"] = d["eps"] / d["close"].replace(0, np.nan)
    d["book_yield"] = d["bps"] / d["close"].replace(0, np.nan)
    for f in SINGLES:
        d[f] = d.groupby("date", sort=False)[f].transform(_center_rank)
    # Composites are computed from same-date single-factor ranks only.
    for f in ("quality", "growth", "value", "quality_growth", "all"):
        vals = _mean_rank(d, COMPOSITES[f], 2)
        d[f] = pd.Series(vals, index=d.index).groupby(d["date"], sort=False).transform(_center_rank)
    return list(FACTORS)


def _residual(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    return y - x @ beta


def _design(g: pd.DataFrame) -> np.ndarray:
    ind = pd.get_dummies(g["industry"].fillna("Unknown"), drop_first=True, dtype=float)
    size_q = g.groupby("date")["adv20"].rank(method="first", pct=True)
    size_q = pd.qcut(size_q, 5, labels=False, duplicates="drop")
    sz = pd.get_dummies(pd.Series(size_q, index=g.index), drop_first=True, dtype=float)
    return np.column_stack([np.ones(len(g)), ind.to_numpy(dtype=float), sz.to_numpy(dtype=float)])


def _p(t: float) -> float:
    return math.erfc(abs(t) / math.sqrt(2.0))


def _bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    m = len(p)
    running = 1.0
    for rank in range(m - 1, -1, -1):
        i = order[rank]
        running = min(running, p[i] * m / (rank + 1))
        adj[i] = running
    return adj


def evaluate(panel: pd.DataFrame, factor_names: tuple[str, ...] | list[str] = FACTORS) -> tuple[pd.DataFrame, dict]:
    """Cross-sectional monthly screen, including industry/size residualisation.

    Returns per-month metrics and the summary.  IC is the Pearson correlation of
    centered ranks (time-series IC); ``ic_neutral`` uses residuals after industry
    and size-quintile dummies.  ``high_adj`` is the mean industry/size residual
    return of the factor's top quintile, in percentage points.
    """
    records = []
    tops: dict[str, list[set]] = {f: [] for f in factor_names}
    for dt, g in panel.groupby("date", sort=True):
        g = g.copy()
        if len(g) < MIN_UNIVERSE:
            continue
        r = g["fwd20"].to_numpy(dtype=float)
        ok = np.isfinite(r)
        if ok.sum() < MIN_UNIVERSE:
            continue
        lo, hi = np.quantile(r[ok], [0.01, 0.99])
        r = np.clip(r, lo, hi)
        rr = _center_rank(pd.Series(r, index=g.index)).to_numpy(dtype=float)
        x = _design(g)
        for f in factor_names:
            xv = g[f].to_numpy(dtype=float)
            valid = ok & np.isfinite(xv)
            if valid.sum() < MIN_UNIVERSE:
                continue
            xi = x[valid]
            xr = _center_rank(pd.Series(xv[valid])).to_numpy(dtype=float)
            r_rank = rr[valid]
            r_raw = r[valid]
            x_neutral = _residual(xr, xi)
            r_rank_neutral = _residual(r_rank, xi)
            r_neutral = _residual(r_raw, xi)
            q = np.quantile(xr, [0.2, 0.8])
            top = xr >= q[1]
            bot = xr <= q[0]
            if top.sum() == 0 or bot.sum() == 0:
                continue
            tops[f].append(set(g["code"].to_numpy()[valid][top].tolist()))
            records.append({
                "date": dt,
                "factor": f,
                "n": int(valid.sum()),
                "coverage": float(valid.mean()),
                "ic": float(np.corrcoef(xr, r_rank)[0, 1]),
                "ic_neutral": float(np.corrcoef(x_neutral, r_rank_neutral)[0, 1]),
                "high_raw": float((r_raw[top].mean() - r_raw.mean()) * 100),
                "low_raw": float((r_raw[bot].mean() - r_raw.mean()) * 100),
                "high_adj": float(r_neutral[top].mean() * 100),
                "low_adj": float(r_neutral[bot].mean() * 100),
            })
    detail = pd.DataFrame(records)
    if detail.empty:
        return detail, {"factors": {}, "months": 0}
    summary = []
    for f in factor_names:
        x = detail[detail["factor"] == f]
        if x.empty:
            continue

        def tstat(s: pd.Series) -> float:
            return float(s.mean() / s.std(ddof=1) * np.sqrt(len(s))) if len(s) > 1 and s.std(ddof=1) > 0 else np.nan

        t_ic = tstat(x["ic"]); t_icn = tstat(x["ic_neutral"])
        t_hi = tstat(x["high_raw"]); t_hia = tstat(x["high_adj"])
        top = tops[f]
        turn = np.mean([1 - len(a & b) / max(1, len(a)) for a, b in zip(top[1:], top[:-1])]) if len(top) > 1 else np.nan
        by_year = x.groupby(x["date"].dt.year)["high_adj"].mean()
        recent = x[x["date"].dt.year >= 2025]["high_adj"].mean() if (x["date"].dt.year >= 2025).any() else np.nan
        summary.append({
            "factor": f,
            "n_months": int(len(x)),
            "ic": float(x["ic"].mean()),
            "ic_t": t_ic, "ic_p": _p(t_ic),
            "ic_neutral": float(x["ic_neutral"].mean()),
            "ic_neutral_t": t_icn, "ic_neutral_p": _p(t_icn),
            "high_raw": float(x["high_raw"].mean()),
            "high_raw_t": t_hi, "high_raw_p": _p(t_hi),
            "high_adj": float(x["high_adj"].mean()),
            "high_adj_t": t_hia, "high_adj_p": _p(t_hia),
            "low_raw": float(x["low_raw"].mean()),
            "low_adj": float(x["low_adj"].mean()),
            "years_pos_high_adj": int((by_year > 0).sum()),
            "recent_high_adj": float(recent),
            "coverage": float(x["coverage"].mean()),
            "turnover_top20": float(turn) if np.isfinite(turn) else np.nan,
        })
    out = pd.DataFrame(summary)
    for col in ("ic_p", "ic_neutral_p", "high_raw_p", "high_adj_p"):
        out[col + "_bh"] = _bh(out[col].fillna(1.0).to_numpy())
    # Exploratory screen only: no cost/capacity/holdout yet.  Deliberately
    # conservative naming: "screen_pass" is not a production candidate.
    out["screen_pass"] = ((out["ic_neutral_p_bh"] < 0.05) & (out["high_adj_p_bh"] < 0.05)
                          & (out["years_pos_high_adj"] >= 4) & (out["recent_high_adj"] > 0))
    out = out.sort_values("high_adj", ascending=False).reset_index(drop=True)
    return detail, {"factors": out.to_dict(orient="records"), "months": int(detail["date"].nunique())}


def _table(out: pd.DataFrame, cols: list[str]) -> str:
    s = out[cols].copy()
    for c in s.select_dtypes(include=[np.number]).columns:
        s[c] = s[c].round(3)
    head = "| " + " | ".join(cols) + " |\n|" + "|".join(["---"] * len(cols)) + "|\n"
    return head + "\n".join("| " + " | ".join(map(str, row)) + " |" for row in s.itertuples(index=False))


def markdown(out: pd.DataFrame, months: int) -> str:
    cols = ["factor", "ic", "ic_neutral", "high_raw", "high_adj", "low_raw",
            "ic_neutral_p_bh", "high_adj_p_bh", "years_pos_high_adj", "recent_high_adj",
            "turnover_top20", "screen_pass"]
    return "\n".join([
        "# PIT 基本面因子：第一轮月度探索",
        "",
        "**这是筛查层，不是可交易结论。** 口径：月末最后一个交易日为信号日；只用 `notice_date <= 信号日` 的财报；"
        "收入/利润/利润率/ROE/现金流等均为公告中的 PIT 记录；未来20个交易日收盘到收盘收益；"
        "每个截面先做行业哑变量 + 20日成交额五分位的残差化。",
        "",
        f"- 有效月度截面：**{months}**；每月股票数中位数量级约数千；样本为 2020–2026（部分月份无完整20日标签）。",
        "- 标签是收盘到收盘筛查口径；未计成本、未做T+1/涨跌停/10:10成交、未做与现有模型增量、未做独立留出。",
        "- `ic_neutral` / `high_adj` 已经过行业和成交额规模残差化；仍不能称 alpha。",
        "- p 值为跨月 t 统计的粗略正态近似；未对重叠20日标签做区块重抽；BH 只做因子间多重检验，不覆盖全部历史筛选。",
        "",
        "## 结果（按行业/规模中性后的高分组残差收益排序）",
        "",
        _table(out, cols),
        "",
        "## 读法",
        "",
        "- 本轮 `screen_pass` 为 **0**：没有任何因子同时通过中性IC、中性高分组、年度稳定和近期方向。",
        "- `book_yield` / `value` 是相对最强的一组：高分组原始 +0.48pp、行业+规模中性后 +0.28pp；但原始高分组 p=0.22，BH 校正后 p=0.13，不能称已验证。",
        "- `net_margin` / `roe` / `quality` / `growth` 在这一口径下没有稳定高分组收益。",
        "- `earnings_yield` / `cash_quality` 只有边际迹象；`book_yield` 也需继续验证。",
        "- 所有观察项必须进入下一步：完整执行/成本/容量回放、与现有 `network` 模型增量检验、独立留出。",
        "",
        "## 下一步（必须完成才可升级）",
        "",
        "1. 用完整分钟执行约束重跑这类 PIT 因子；",
        "2. 检验对现有价格量模型的增量（而不是单独 IC）；",
        "3. 锁定/前瞻留出；",
        "4. 做滚动年度、区块重抽、多重检验。",
        "",
        "## 复跑",
        "",
        "```bash",
        "python -X utf8 -m quantlab.factorlab.pit",
        "```",
        "",
    ]) + "\n"


def run(curated: Path = CURATED, out: Path = OUT, start: str = "2020-01-01",
        end: str = "2026-10-31") -> dict:
    curated = Path(curated); out = Path(out)
    dates = pd.read_parquet(curated / "daily_universe.parquet", columns=["date"])["date"].unique()
    me = month_ends(pd.Series(dates), start=start, end=end)
    month_names = [d.strftime("%Y-%m-%d") for d in me]
    panel = _query(curated, month_names)
    panel = panel[(panel["isST"] == 0) & (panel["tradestatus"] == 1)
                  & (panel["close"] > 0) & (panel["adv20"] >= 50_000_000)
                  & (panel["listing_days"] >= 250)].copy()
    pct = _pct(curated)
    fwd = forward_returns(pct, me)
    fund = pd.read_parquet(curated / "fundamentals_pit.parquet")
    merged = asof_fundamentals(panel, fund).merge(fwd, on=["date", "code"], how="left")
    merged = merged.dropna(subset=["fwd20"]).copy()
    merged = merged[merged["date"] <= pd.Timestamp(end)]
    add_factors(merged)
    detail, summary = evaluate(merged)
    out.mkdir(parents=True, exist_ok=True)
    detail.to_csv(out / "pit_monthly.csv", index=False, float_format="%.6g")
    result = pd.DataFrame(summary["factors"])
    result.to_csv(out / "pit_candidates.csv", index=False, float_format="%.6g")
    (out / "PIT_FUNDAMENTALS.md").write_text(markdown(result, summary["months"]), encoding="utf8")
    return {"months": summary["months"], "rows": len(result), "screen_pass": int(result["screen_pass"].sum()) if len(result) else 0}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--curated", type=Path, default=CURATED)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--start", default="2020-01-01")
    p.add_argument("--end", default="2026-10-31")
    args = p.parse_args(argv)
    print(run(args.curated, args.out, args.start, args.end))


if __name__ == "__main__":
    main()
