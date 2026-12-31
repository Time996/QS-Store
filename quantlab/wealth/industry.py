"""Industry concentration, breadth and reversal evaluation.

Definitions
-----------
* Universe: ``factor_panel.eligible_base == 1``, non-missing industry, positive
  volume/turnover/close.  This is a market-wide tradable A-share universe, not
  the smaller IC universe.
* Industry label: the A layer uses a time-invariant approximation per stock —
  its latest known PIT industry (128 SW-like categories), falling back to the
  Baostock/CSRC snapshot when no PIT industry exists.  ``fullA_v2.industry`` is
  tied to financial-report availability; under strict disclosure dates it is
  null for most 2019-2020 rows, which used to collapse the early A-layer
  universe to one stock.  Historical classification changes are not replayed,
  so early HHI levels are approximate; coverage and fallback share are written
  to ``industry_coverage_month_end.csv`` and checked monthly.
* Free-float market cap is rebuilt from daily bars as
  ``close * volume / (turn / 100)``.  The archived ``float_mcap.parquet`` is
  scoped to ``eligible_ic == 1``; on days with many limit-up stocks it covers
  only part of the market and must not be used for market concentration.
* ``HHI_mcap``: sum of squared industry free-float market-cap shares at a
  month-end close.  ``HHI_amt20``: sum of squared industry shares of trailing
  20-session turnover amount.
* State: trailing 36-month percentile (at least 24 months) high >= 80%, low
  <= 20%.  A "watch down" reversal is a high state with a negative 3-month
  change; "confirmed down" additionally requires a negative 1-month change.
  Watch/confirmed up are the mirror image.
* "Leadership flip" is separate: a change in the top industry by market cap, or
  a change in the best-performing industry among the prior month's ten largest
  industries, plus their month-over-month return-rank correlation.  It is not
  an industry-concentration reversal.

Forward outcomes start after the signal close and use the next 21/63/126
trading sessions.  They are descriptive only; event counts are small and no
significance, execution or incremental claim is made.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from . import CURATED, DAILY_BARS, END, FACTOR_PANEL, FLOAT_MCAP, OUT, START

HORIZONS = (1, 3, 6)
DAYS_PER_MONTH = 21
TOP_N = 10
MIN_STOCKS_PER_INDUSTRY = 10


def _normalise(shares: pd.Series) -> pd.Series:
    s = pd.to_numeric(pd.Series(shares), errors="coerce").dropna()
    s = s[s > 0]
    if s.empty:
        raise ValueError("shares must contain positive values")
    return s / s.sum()


def hhi(shares: pd.Series) -> float:
    s = _normalise(shares)
    return float((s * s).sum())


def cr(shares: pd.Series, n: int = 3) -> float:
    s = _normalise(shares)
    return float(s.nlargest(n).sum())


def breadth_metrics(weights, returns, top_n: int = TOP_N) -> dict:
    """Cap-weighted, equal-weighted and median return plus TopN contribution.

    ``weights`` are beginning-of-period weights (e.g. prior month-end).  The
    TopN contribution is in return points: sum(top weights * top returns) /
    sum(all weights).  ``top_n_share`` divides by the cap-weighted return and
    may exceed 1 or be negative when the rest of the market offsets the leaders.
    """
    w = pd.to_numeric(pd.Series(weights), errors="coerce")
    r = pd.to_numeric(pd.Series(returns), errors="coerce")
    if len(w) != len(r):
        raise ValueError("weights and returns must have the same length")
    mask = w.notna() & r.notna() & np.isfinite(w.to_numpy(dtype=float)) & np.isfinite(r.to_numpy(dtype=float)) & (w > 0)
    w = w[mask].to_numpy(dtype=float)
    r = r[mask].to_numpy(dtype=float)
    if len(w) == 0:
        raise ValueError("no valid weight/return pairs")
    total = float(w.sum())
    top = np.argsort(-w)[:top_n]
    cw = float((w * r).sum() / total)
    contrib = float((w[top] * r[top]).sum() / total)
    return {
        "n": int(len(w)),
        "ret_cw": cw,
        "ret_ew": float(r.mean()),
        "median_ret": float(np.median(r)),
        "up_ratio": float((r > 0).mean()),
        "top_n_contrib": contrib,
        "top_n_share": contrib / cw if abs(cw) > 1e-12 else float("nan"),
    }


def concentration_monthly(industry: pd.DataFrame) -> pd.DataFrame:
    """Month-end HHI/CR3/Top1 from an industry-level month-end table.

    Required columns: ``ym, date, industry, mcap, amount, n``.
    """
    required = {"ym", "date", "industry", "mcap", "amount", "n"}
    missing = required - set(industry.columns)
    if missing:
        raise KeyError(f"missing columns: {sorted(missing)}")
    rows = []
    for ym, x in industry.groupby("ym", sort=True):
        weights = x["mcap"] / x["mcap"].sum()
        top = x.loc[x["mcap"].idxmax()]
        rows.append({
            "ym": str(ym),
            "date": str(x["date"].iloc[0]),
            "hhi_mcap": float((weights * weights).sum()),
            "cr3_mcap": float(weights.nlargest(3).sum()),
            "top1_mcap": float(weights.max()),
            "top1_industry": str(top["industry"]),
            "n_stock": int(x["n"].sum()),
            "mcap_total": float(x["mcap"].sum()),
            "hhi_amt1": hhi(x["amount"]),
        })
    return pd.DataFrame(rows).set_index("ym")


def amount_hhi20(amounts: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Trailing 20-session industry turnover HHI and top industry by amount.

    Required columns: ``date, industry, amount``.  Returns date-indexed Series.
    """
    required = {"date", "industry", "amount"}
    missing = required - set(amounts.columns)
    if missing:
        raise KeyError(f"missing columns: {sorted(missing)}")
    pivot = amounts.pivot_table(index="date", columns="industry", values="amount", aggfunc="sum").fillna(0.0).sort_index()
    rolling = pivot.rolling(20, min_periods=15).sum()
    shares = rolling.div(rolling.sum(axis=1).replace(0.0, np.nan), axis=0)
    h = (shares * shares).sum(axis=1, min_count=1)
    top = shares.dropna(how="all").idxmax(axis=1).reindex(shares.index)
    h.name = "hhi_amt20"
    top.name = "top1_amt20_industry"
    return h, top


def add_concentration_state(
    monthly: pd.DataFrame,
    column: str,
    window: int = 36,
    min_periods: int = 24,
    high: float = 0.8,
    low: float = 0.2,
) -> pd.DataFrame:
    """Add trailing-percentile state and 1m/3m reversal flags for one series."""
    if column not in monthly.columns:
        raise KeyError(column)
    out = monthly.copy()
    s = pd.to_numeric(out[column], errors="coerce").astype(float)
    out[f"{column}_pct36"] = s.rolling(window, min_periods=min_periods).apply(
        lambda a: float((a[-1] >= a).mean()), raw=True
    )
    out[f"{column}_d1"] = s / s.shift(1) - 1.0
    out[f"{column}_d3"] = s / s.shift(3) - 1.0
    hi = out[f"{column}_pct36"] >= high
    lo = out[f"{column}_pct36"] <= low
    state = pd.Series("mid", index=out.index, dtype="object")
    state[hi] = "high"
    state[lo] = "low"
    out[f"{column}_state"] = state
    out[f"{column}_watch_down"] = (hi & (out[f"{column}_d3"] < 0)).fillna(False).astype(bool)
    out[f"{column}_watch_up"] = (lo & (out[f"{column}_d3"] > 0)).fillna(False).astype(bool)
    out[f"{column}_confirmed_down"] = (out[f"{column}_watch_down"] & (out[f"{column}_d1"] < 0)).astype(bool)
    out[f"{column}_confirmed_up"] = (out[f"{column}_watch_up"] & (out[f"{column}_d1"] > 0)).astype(bool)
    return out


def forward_outcomes(
    daily: pd.DataFrame,
    signal_dates,
    horizons: tuple[int, ...] = HORIZONS,
    days_per_month: int = DAYS_PER_MONTH,
) -> pd.DataFrame:
    """Forward market returns/breadth from sessions strictly after each signal close."""
    df = daily.sort_values("date").reset_index(drop=True)
    dates = pd.to_datetime(df["date"])
    index = {d: i for i, d in enumerate(dates)}
    cw = pd.to_numeric(df["cw"], errors="coerce").to_numpy(dtype=float)
    ew = pd.to_numeric(df["ew"], errors="coerce").to_numpy(dtype=float)
    up = pd.to_numeric(df["up_ratio"], errors="coerce").to_numpy(dtype=float)
    signals = pd.to_datetime(pd.Series(signal_dates))
    result = {}
    for h in horizons:
        n = int(h * days_per_month)
        vals = []
        for dt in signals:
            i = index.get(dt)
            if i is None or i + n >= len(df):
                vals.append((np.nan, np.nan, np.nan, np.nan))
                continue
            c = float(np.prod(1.0 + cw[i + 1:i + 1 + n]) - 1.0)
            e = float(np.prod(1.0 + ew[i + 1:i + 1 + n]) - 1.0)
            vals.append((c, e, e - c, float(np.mean(up[i + 1:i + 1 + n]))))
        arr = np.asarray(vals, dtype=float)
        result[f"fwd{h}m_cw"] = arr[:, 0]
        result[f"fwd{h}m_ew"] = arr[:, 1]
        result[f"fwd{h}m_ew_minus_cw"] = arr[:, 2]
        result[f"fwd{h}m_upratio"] = arr[:, 3]
    out = pd.DataFrame(result, index=signals.to_numpy())
    out.index.name = "date"
    return out


def monthly_breadth(stocks: pd.DataFrame, min_days: int = 10, top_n: int = TOP_N) -> pd.DataFrame:
    """Month-level CW/EW/median/up-ratio/TopN contribution from stock returns.

    Required columns: ``ym, ret, w_prev, nd``.  Stocks need at least ``min_days``
    observations and a positive prior-month-end weight.
    """
    rows = []
    for ym, g in stocks.groupby("ym", sort=True):
        g = g[(g["nd"] >= min_days) & (g["w_prev"] > 0)]
        if g.empty:
            continue
        m = breadth_metrics(g["w_prev"], g["ret"], top_n=top_n)
        rows.append({
            "ym": str(ym),
            "n": m["n"],
            "ret_cw": m["ret_cw"],
            "ret_ew": m["ret_ew"],
            "median_ret": m["median_ret"],
            "up_ratio": m["up_ratio"],
            f"top{top_n}_contrib": m["top_n_contrib"],
            f"top{top_n}_share": m["top_n_share"],
        })
    return pd.DataFrame(rows).set_index("ym")


def leadership_metrics(industry: pd.DataFrame, min_stocks: int = MIN_STOCKS_PER_INDUSTRY) -> pd.DataFrame:
    """Structural top-industry changes and month-to-month return leadership flips.

    Return leadership is measured among the prior month's ten largest industries
    (so that tiny industries cannot become the "leading" industry by default).
    """
    w = industry.pivot_table(index="ym", columns="industry", values="w_mcap", aggfunc="sum").sort_index()
    n = industry.pivot_table(index="ym", columns="industry", values="n", aggfunc="sum").reindex_like(w)
    ret = industry.pivot_table(index="ym", columns="industry", values="ret", aggfunc="first").reindex_like(w)
    top1m = w.idxmax(axis=1)
    changed = top1m.ne(top1m.shift())
    if len(changed):
        changed.iloc[0] = False
    top3 = [set(x.nlargest(3).index) for _, x in w.iterrows()]
    turnover = [0.0]
    for prev, cur in zip(top3[:-1], top3[1:]):
        turnover.append(len(prev - cur) / 3.0)
    prior_top10 = w.shift(1).rank(axis=1, ascending=False) <= 10
    masked = ret.where((n >= min_stocks) & prior_top10)
    top1r = masked.dropna(how="all").idxmax(axis=1).reindex(w.index)
    ret_changed = top1r.ne(top1r.shift())
    if len(ret_changed):
        ret_changed.iloc[0] = False
    ranks = masked.rank(axis=1, method="average")
    rank_corr = [np.nan]
    for i in range(1, len(ranks)):
        pair = pd.concat([ranks.iloc[i], ranks.iloc[i - 1]], axis=1).dropna()
        rank_corr.append(float(pair.iloc[:, 0].corr(pair.iloc[:, 1])) if len(pair) >= 5 else np.nan)
    return pd.DataFrame({
        "top1_mcap_industry": top1m,
        "top1_mcap_changed": changed.astype(bool),
        "top3_mcap_turnover": turnover,
        "top1_ret_industry": top1r,
        "top1_ret_changed": ret_changed.astype(bool),
        "ret_rank_corr_1m": rank_corr,
    }, index=w.index)


def industry_map_sql(panel: Path, snapshot: Path) -> str:
    """Time-invariant industry map: latest PIT industry per code, CSRC fallback."""
    snap_glob = (Path(snapshot) / "*.parquet").as_posix()
    return f"""
        WITH pit AS (
            SELECT code, arg_max(trim(industry), date) AS industry
            FROM read_parquet('{panel.as_posix()}')
            WHERE industry IS NOT NULL AND trim(industry) <> ''
            GROUP BY code
        ), csrc AS (
            SELECT code, arg_max(trim(industry), update_date) AS industry
            FROM read_parquet('{snap_glob}')
            WHERE industry IS NOT NULL AND trim(industry) <> ''
            GROUP BY code
        )
        SELECT COALESCE(pit.code, csrc.code) AS code,
               COALESCE(pit.industry, csrc.industry) AS industry,
               CASE WHEN pit.industry IS NOT NULL THEN 'sw_latest' ELSE 'csrc_fallback' END AS industry_source
        FROM pit FULL OUTER JOIN csrc ON pit.code = csrc.code
        WHERE COALESCE(pit.industry, csrc.industry) IS NOT NULL
    """


def _sqlbase(panel: Path, bars: Path, start: str, end: str) -> str:
    return f"""
        SELECT f.date, f.code, m.industry, m.industry_source, f.pctChg, f.amount,
               CASE WHEN b.turn > 0 AND b.volume > 0 AND b.close > 0
                    THEN b.close * b.volume / (b.turn / 100.0) END AS fm
        FROM read_parquet('{panel.as_posix()}') f
        JOIN read_parquet('{bars.as_posix()}') b ON f.date = b.date AND f.code = b.code
        JOIN indmap m ON m.code = f.code
        WHERE f.eligible_base = 1
          AND m.industry IS NOT NULL AND trim(m.industry) <> ''
          AND f.date BETWEEN '{start}' AND '{end}'
    """


def collect(
    panel: Path = FACTOR_PANEL,
    bars: Path = DAILY_BARS,
    old_float: Path = FLOAT_MCAP,
    start: str = START,
    end: str = END,
    industry_snapshot: Path | None = None,
) -> dict:
    """Build daily breadth, industry concentration and monthly state tables."""
    con = duckdb.connect()
    try:
        con.execute("PRAGMA threads=8")
        snapshot = Path(industry_snapshot) if industry_snapshot is not None else CURATED / "industry_snapshot"
        con.execute(f"CREATE TEMP TABLE indmap AS {industry_map_sql(panel, snapshot)}")
        con.execute(f"CREATE TEMP TABLE base AS {_sqlbase(panel, bars, start, end)}")
        con.execute("CREATE TEMP TABLE d AS SELECT *, lag(fm) OVER (PARTITION BY code ORDER BY date) AS prev_fm FROM base")
        con.execute("CREATE TEMP TABLE me AS SELECT substr(date, 1, 7) AS ym, max(date) AS d FROM base GROUP BY 1")
        industry_coverage = con.execute(f"""
            WITH univ AS (
                SELECT substr(date, 1, 7) AS ym, count(*) AS universe_n
                FROM read_parquet('{panel.as_posix()}') u
                WHERE eligible_base = 1 AND date BETWEEN '{start}' AND '{end}'
                  AND date IN (SELECT d FROM me)
                GROUP BY 1
            ), mapped AS (
                SELECT substr(date, 1, 7) AS ym, count(*) AS mapped_n,
                       count(*) FILTER (WHERE industry_source = 'csrc_fallback') AS fallback_n
                FROM base WHERE date IN (SELECT d FROM me)
                GROUP BY 1
            )
            SELECT u.ym, u.universe_n, coalesce(m.mapped_n, 0) AS mapped_n,
                   coalesce(m.fallback_n, 0) AS fallback_n
            FROM univ u LEFT JOIN mapped m USING (ym) ORDER BY u.ym
        """).df()
        industry_coverage["coverage"] = industry_coverage["mapped_n"] / industry_coverage["universe_n"].where(industry_coverage["universe_n"] > 0)
        industry_coverage["fallback_share"] = industry_coverage["fallback_n"] / industry_coverage["mapped_n"].where(industry_coverage["mapped_n"] > 0)
        industry_coverage["sample_ok"] = (industry_coverage["coverage"] >= 0.8) & (industry_coverage["mapped_n"] >= 1000)

        industry = con.execute("""
            WITH day AS (
              SELECT b.date, substr(b.date, 1, 7) AS ym, b.industry, b.fm, b.amount, b.code
              FROM base b JOIN me ON b.date = me.d
            ), ind AS (
              SELECT ym, date, industry, sum(fm) AS mcap, sum(amount) AS amount, count(*) AS n
              FROM day GROUP BY 1, 2, 3
            ), tot AS (
              SELECT ym, sum(mcap) AS tm, sum(amount) AS ta FROM ind GROUP BY 1
            )
            SELECT i.*, i.mcap / t.tm AS w_mcap, i.amount / t.ta AS w_amt
            FROM ind i JOIN tot t USING (ym)
            ORDER BY i.ym, i.mcap DESC
        """).df()
        amounts = con.execute("SELECT date, industry, sum(amount) AS amount FROM base GROUP BY 1, 2 ORDER BY 1, 2").df()
        daily_ind = con.execute("""
            SELECT date, industry, sum(prev_fm * (pctChg / 100.0)) / sum(prev_fm) AS ret
            FROM d
            WHERE pctChg IS NOT NULL AND prev_fm > 0
            GROUP BY 1, 2
        """).df()
        industry_returns = con.execute("""
            SELECT substr(date, 1, 7) AS ym, industry, exp(sum(ln(1 + ret))) - 1 AS ret
            FROM daily_ind GROUP BY 1, 2
        """).df()
        industry = industry.merge(industry_returns, on=["ym", "industry"], how="left")

        daily = con.execute("""
            WITH d10 AS (
                SELECT *, row_number() OVER (PARTITION BY date ORDER BY prev_fm DESC, code) AS rk
                FROM d WHERE pctChg IS NOT NULL AND prev_fm > 0
            )
            SELECT date,
                   count(*) AS n,
                   sum(prev_fm * (pctChg / 100.0)) / nullif(sum(prev_fm), 0) AS cw,
                   avg(pctChg / 100.0) AS ew,
                   median(pctChg / 100.0) AS median_ret,
                   avg(CASE WHEN pctChg > 0 THEN 1.0 ELSE 0.0 END) AS up_ratio,
                   sum(CASE WHEN rk <= 10 THEN prev_fm * (pctChg / 100.0) ELSE 0 END)
                     / nullif(sum(prev_fm), 0) AS top10_contrib
            FROM d10 GROUP BY 1 ORDER BY 1
        """).df()
        daily["top10_share"] = daily["top10_contrib"] / daily["cw"].where(daily["cw"] != 0)
        stock_monthly = con.execute("""
            SELECT substr(date, 1, 7) AS ym, code, industry,
                   exp(sum(ln(1 + pctChg / 100.0))) - 1 AS ret,
                   count(*) FILTER (WHERE pctChg IS NOT NULL) AS nd
            FROM base
            WHERE pctChg IS NOT NULL AND pctChg > -100
            GROUP BY 1, 2, 3
        """).df()
        month_end_stock = con.execute("""
            SELECT substr(b.date, 1, 7) AS ym, b.code, b.industry, b.fm
            FROM base b JOIN me ON b.date = me.d
        """).df()
        coverage = con.execute(f"""
            WITH b AS (SELECT date, count(*) AS rebuilt_n FROM base GROUP BY 1),
                 o AS (SELECT date, count(*) AS old_n FROM read_parquet('{old_float.as_posix()}') GROUP BY 1)
            SELECT b.date, b.rebuilt_n, coalesce(o.old_n, 0) AS old_n
            FROM b LEFT JOIN o USING (date)
            ORDER BY b.date
        """).df()
        worst_month = None
        month_end_stock["ym_next"] = (pd.PeriodIndex(month_end_stock["ym"], freq="M") + 1).astype(str)
        stock_monthly = stock_monthly.merge(
            month_end_stock[["ym_next", "code", "fm"]].rename(columns={"ym_next": "ym", "fm": "w_prev"}),
            on=["ym", "code"], how="left",
        )
        stock_monthly = stock_monthly[stock_monthly["w_prev"] > 0]
        mb = monthly_breadth(stock_monthly)

        h20, top_amt20 = amount_hhi20(amounts)
        m = concentration_monthly(industry)
        m["hhi_amt20"] = h20.reindex(m["date"]).to_numpy()
        m["top1_amt20_industry"] = top_amt20.reindex(m["date"]).to_numpy()
        m = m.join(industry_coverage.set_index("ym"))
        invalid = ~m["sample_ok"].fillna(False).astype(bool)
        for col in ("hhi_mcap", "cr3_mcap", "top1_mcap", "hhi_amt20"):
            if col in m:
                m.loc[invalid, col] = np.nan
        m = add_concentration_state(m, "hhi_mcap")
        m = add_concentration_state(m, "hhi_amt20")
        m = m.join(leadership_metrics(industry))

        fut = forward_outcomes(daily, m["date"])
        for c in fut.columns:
            m[c] = fut.reindex(pd.to_datetime(m["date"]))[c].to_numpy()
        m = m.join(mb.rename(columns={
            "ret_cw": "month_cw", "ret_ew": "month_ew", "median_ret": "month_median",
            "up_ratio": "month_up_ratio", f"top{TOP_N}_contrib": f"month_top{TOP_N}_contrib",
            f"top{TOP_N}_share": f"month_top{TOP_N}_share", "n": "month_n",
        }))
        last_date = pd.Timestamp(daily["date"].max())
        partial = (m["date"] == last_date.strftime("%Y-%m-%d")) & (last_date.day < last_date.days_in_month)
        m["partial"] = partial.astype(bool)
        mb["partial"] = mb.index.to_series().map(
            lambda ym: bool(pd.Timestamp(last_date).day < pd.Timestamp(last_date).days_in_month and pd.Period(str(ym), "M") == pd.Period(last_date, "M"))
        ).to_numpy()

        coverage["old_share"] = coverage["old_n"] / coverage["rebuilt_n"]
        coverage["is_month_end"] = coverage["date"].isin(m["date"])
        month_audit = coverage[coverage["is_month_end"]].copy()
        worst = month_audit.sort_values("old_share").iloc[0] if len(month_audit) else None
        if worst is not None:
            date = str(worst["date"])
            old_frame = con.execute(f"""
                SELECT b.industry, sum(m.float_mcap) AS mcap
                FROM base b JOIN read_parquet('{old_float.as_posix()}') m
                  ON b.date = m.date AND b.code = m.code
                WHERE b.date = '{date}' AND m.float_mcap > 0
                GROUP BY 1
            """).df()
            old_hhi = hhi(old_frame["mcap"]) if len(old_frame) else float("nan")
            new_hhi = float(m.loc[m["date"] == date, "hhi_mcap"].iloc[0])
            worst_month = {
                "date": date, "rebuilt_n": int(worst["rebuilt_n"]), "old_n": int(worst["old_n"]),
                "old_share": float(worst["old_share"]), "old_hhi": old_hhi, "rebuilt_hhi": new_hhi,
            }

        return {
            "industry": industry,
            "monthly": m,
            "monthly_breadth": mb,
            "daily": daily,
            "coverage_audit": month_audit.reset_index(drop=True),
            "industry_coverage": industry_coverage,
            "worst_coverage": worst_month,
        }
    finally:
        con.close()


def write_outputs(data: dict, out_dir: Path = OUT) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data["monthly"].to_csv(out / "industry_concentration_monthly.csv", index_label="ym", encoding="utf-8-sig")
    data["industry"].to_csv(out / "industry_monthly.csv", index=False, encoding="utf-8-sig")
    data["monthly_breadth"].to_csv(out / "market_breadth_monthly.csv", index_label="ym", encoding="utf-8-sig")
    data["daily"].to_csv(out / "market_breadth_daily.csv", index=False, encoding="utf-8-sig")
    data["coverage_audit"].to_csv(out / "float_mcap_coverage_month_end.csv", index=False, encoding="utf-8-sig")
    data["industry_coverage"].to_csv(out / "industry_coverage_month_end.csv", index=False, encoding="utf-8-sig")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build industry concentration / breadth evaluation tables")
    parser.add_argument("--start", default=START)
    parser.add_argument("--end", default=END)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    data = collect(start=args.start, end=args.end)
    write_outputs(data, args.out)
    m = data["monthly"]
    last = m.iloc[-1]
    print("latest", m.index[-1], "date", last["date"], "HHI_mcap", round(float(last["hhi_mcap"]), 4),
          "state", last["hhi_mcap_state"], "pct36", round(float(last["hhi_mcap_pct36"]), 3),
          "HHI_amt20", round(float(last["hhi_amt20"]), 4), "state", last["hhi_amt20_state"])
    if data["worst_coverage"]:
        print("worst float_mcap coverage month-end", data["worst_coverage"])
    print("saved to", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
