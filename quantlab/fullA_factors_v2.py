"""Build the first full-A factor panel (2019-2026), PIT-merged financials.

Outputs: data_lake/factors/fullA_v2/factor_panel.parquet (+ manifest / README).
All factors use only information available at t; fwd_* are labels for IC/backtests.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .config import load_settings
from .utils import now_iso, write_json


def point_in_time_reports(raw: pd.DataFrame) -> pd.DataFrame:
    """Replay disclosures, not reporting periods. Never backdate a revision."""
    f = raw.copy()
    period = pd.to_datetime(f["report_date"], errors="raise").dt.normalize()
    effective = pd.to_datetime(f["effective_date"], errors="raise").dt.normalize()
    if "notice_date" in f:
        # Recheck old caches whose dates were capped at statutory deadlines.
        notice = pd.to_datetime(f["notice_date"], errors="coerce").dt.normalize()
        first = notice + pd.Timedelta(days=1)
        effective = effective.where(effective >= first, first).where(notice >= period)
    f["report_date"] = period
    f["effective_date"] = effective
    f = f.loc[effective.notna() & (effective >= period)].copy()
    if not f.report_date.dt.is_quarter_end.all() or f["code6"].isna().any():
        raise ValueError("Invalid report quarter or stock")
    values = ["eps", "net_profit", "revenue", "ocf_ps"]
    meta = ["quarter", "industry", "bps", "roe", "gross_margin", "revenue_yoy", "net_profit_yoy"]
    keys = ["code6", "effective_date", "report_date"]
    f = f[keys + meta + values].drop_duplicates().sort_values(keys)
    if f.duplicated(keys).any():
        raise ValueError("Conflicting same-day financial versions")
    amounts = f[values].to_numpy(dtype=float, na_value=np.nan)
    # Update all reports announced together before computing this day's snapshot.
    events = list(f[keys].itertuples(index=False, name=None))
    selected, days, ttm = [], [], []
    unavailable = np.full(len(values), np.nan)
    history = {}
    for i, (code, stamp, report) in enumerate(events):
        if i == 0 or events[i-1][0] != code:
            history = {}
        history[(report.year, report.quarter)] = i
        if i+1 < len(events) and events[i+1][:2] == (code, stamp):
            continue
        year, q = max(history)
        current = history[(year, q)]
        result = amounts[current]
        if q != 4:
            annual = history.get((year-1, 4))
            prior = history.get((year-1, q))
            if annual is None or prior is None:
                result = unavailable
            else:
                result = amounts[annual] + result - amounts[prior]
        days.append(stamp)
        selected.append(current)
        ttm.append(result)
    out = f.iloc[selected][keys + meta].reset_index(drop=True)
    out["effective_date"] = pd.DatetimeIndex(days).strftime("%Y-%m-%d")
    out["report_date"] = out["report_date"].dt.strftime("%Y-%m-%d")
    out[[name + "_ttm" for name in values]] = np.asarray(ttm).reshape(-1, len(values))
    return out


def _ttm_financials(lake: Path) -> pd.DataFrame:
    return point_in_time_reports(pd.read_parquet(lake / "curated" / "fundamentals_pit.parquet"))


RETURN_POLICY = "explicit_halts_and_contiguous_returns_v1"


def _return_sql(n: int, *, forward: bool) -> str:
    """Compare two log-index levels only within the same uninterrupted chain."""
    edge, name = ("lead", "fwd") if forward else ("lag", "ret")
    other = f"{edge}(log_tr,{n}) OVER w"
    delta = f"{other} - log_tr" if forward else f"log_tr - {other}"
    return (f"CASE WHEN breaks = {edge}(breaks,{n}) OVER w "
            f"THEN exp({delta}) - 1 END AS {name}_{n}")


def build_price_factors(con: duckdb.DuckDBPyConnection) -> None:
    """Build both panel versions' price factors from the joined daily table d0."""
    # A skipped market session or unknown return increments breaks. The current
    # close can still anchor a new interval. The empty log prefix is just its origin.
    con.execute("""
        CREATE OR REPLACE TABLE px AS
        WITH calendar AS (
            SELECT date, row_number() OVER (ORDER BY date) AS day_no FROM d0 GROUP BY date
        ), clean AS (
            SELECT d0.* REPLACE (
                CASE WHEN pctChg IS NULL AND tradestatus = 0 AND volume = 0 AND amount = 0 THEN 0.0
                     WHEN isfinite(pctChg) AND pctChg > -100 THEN pctChg
                END AS pctChg
            ), day_no
            FROM d0 JOIN calendar USING (date)
        )
        SELECT *,
               CASE WHEN lag(day_no) OVER seq = day_no THEN error('Duplicate full-A code and date')
                    ELSE day_no - count(pctChg) OVER seq END AS breaks,
               coalesce(sum(ln(1.0 + pctChg/100.0)) OVER seq, 0.0) AS log_tr
        FROM clean
        WINDOW seq AS (PARTITION BY code ORDER BY day_no ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
    """)
    trailing = ",\n          ".join(_return_sql(n, forward=False) for n in (1, 5, 20, 60, 120, 250))
    labels = ",\n          ".join(_return_sql(n, forward=True) for n in (1, 5, 20))
    con.execute(f"""
        CREATE OR REPLACE TABLE fac AS
        SELECT *,
          right(code, 6) AS code6,
          {trailing},
          CASE WHEN count(pctChg) OVER w19 >= 20 THEN stddev_samp(pctChg) OVER w19 * sqrt(252) END AS vol_20,
          CASE WHEN count(pctChg) OVER w59 >= 60 THEN stddev_samp(pctChg) OVER w59 * sqrt(252) END AS vol_60,
          CASE WHEN count(pctChg) OVER w19 >= 20 THEN sqrt(avg(power(greatest(-pctChg,0),2)) OVER w19) * sqrt(252) END AS downside_vol_20,
          CASE WHEN count(pctChg) OVER w13 >= 14 AND avg(greatest(-pctChg,0)) OVER w13 > 0
               THEN 100 * avg(greatest(pctChg,0)) OVER w13 / (avg(greatest(pctChg,0)) OVER w13 + avg(greatest(-pctChg,0)) OVER w13) END AS rsi_14,
          CASE WHEN count(close) OVER w19 >= 20 THEN close / avg(close) OVER w19 - 1 END AS ma20_gap,
          CASE WHEN count(close) OVER w59 >= 60 THEN close / avg(close) OVER w59 - 1 END AS ma60_gap,
          CASE WHEN count(close) OVER w199 >= 200 THEN close / avg(close) OVER w199 - 1 END AS ma200_gap,
          CASE WHEN count(close) OVER w19 >= 20 THEN (close - min(low) OVER w19) / nullif(max(high) OVER w19 - min(low) OVER w19, 0) END AS rsv_20,
          CASE WHEN count(high) OVER w249 >= 250 THEN close / nullif(max(high) OVER w249, 0) - 1 END AS high_250_gap,
          CASE WHEN count(high) OVER w19 >= 20 THEN avg((high - low) / nullif(preclose,0)) OVER w19 END AS range_20,
          CASE WHEN high > low THEN (close - low) / (high - low) END AS close_pos,
          (high - greatest(open, close)) / nullif(preclose,0) AS upper_wick,
          (least(open, close) - low) / nullif(preclose,0) AS lower_wick,
          CASE WHEN count(turn) OVER w19 >= 20 THEN avg(turn) OVER w19 END AS turn_20,
          CASE WHEN count(turn) OVER w19 >= 20 AND avg(turn) OVER w19 > 0
               THEN avg(turn) OVER w4 / avg(turn) OVER w19 END AS turn_ratio_5_20,
          CASE WHEN count(amount) OVER w19 >= 20 THEN ln(1 + avg(amount) OVER w19) END AS amount_20,
          CASE WHEN count(amount) OVER w19 >= 20 AND avg(amount) OVER w19 > 0 THEN amount / avg(amount) OVER w19 END AS amount_ratio_20,
          CASE WHEN count(amount) OVER w19 = 20 AND count(pctChg) OVER w19 = 20
               THEN avg(abs(pctChg/100.0) / nullif(amount,0)) OVER w19 * 1e9 END AS amihud_20,
          {labels},
          -- The T+1 return interval starts at the next close. Its own incoming
          -- change is outside the interval, but both dates must be present.
          CASE WHEN lead(day_no,2) OVER w = day_no + 2
                    AND isfinite(lead(close,1) OVER w) AND lead(close,1) OVER w > 0
                    AND isfinite(lead(close,2) OVER w) AND lead(close,2) OVER w > 0
               THEN lead(pctChg,2) OVER w / 100.0 END AS fwd_t1
        FROM px
        WINDOW w AS (PARTITION BY code ORDER BY day_no),
               w4 AS (PARTITION BY code ORDER BY day_no RANGE BETWEEN 4 PRECEDING AND CURRENT ROW),
               w13 AS (PARTITION BY code ORDER BY day_no RANGE BETWEEN 13 PRECEDING AND CURRENT ROW),
               w19 AS (PARTITION BY code ORDER BY day_no RANGE BETWEEN 19 PRECEDING AND CURRENT ROW),
               w59 AS (PARTITION BY code ORDER BY day_no RANGE BETWEEN 59 PRECEDING AND CURRENT ROW),
               w199 AS (PARTITION BY code ORDER BY day_no RANGE BETWEEN 199 PRECEDING AND CURRENT ROW),
               w249 AS (PARTITION BY code ORDER BY day_no RANGE BETWEEN 249 PRECEDING AND CURRENT ROW)
    """)


def main() -> int:
    s = load_settings()
    repo = Path(s["paths"].root)
    lake = repo / "data_lake"
    t0 = time.time()
    con = duckdb.connect()
    con.execute("SET threads=8")
    con.execute("SET memory_limit='10GB'")
    bars = (lake / "curated" / "daily_bars.parquet").as_posix()
    uni = (lake / "curated" / "daily_universe.parquet").as_posix()
    con.execute(f"""
        CREATE OR REPLACE TABLE d0 AS
        SELECT b.date, b.code, b.open, b.high, b.low, b.close, b.preclose, b.volume, b.amount,
               b.turn, b.tradestatus, b.pctChg, b.isST, COALESCE(b.source,'baostock') AS source,
               u.eligible_ic, u.eligible_base, u.listing_days, u.is_st_eff, u.st_source
        FROM read_parquet('{bars}') b
        JOIN read_parquet('{uni}') u USING (date, code)
    """)
    build_price_factors(con)
    n_rows = con.execute("select count(*) from fac").fetchall()[0][0]
    print(f"[factors] price-volume done rows={n_rows} elapsed={time.time()-t0:.0f}s", flush=True)
    fin = _ttm_financials(lake)
    con.register("finp", fin)
    con.execute("""
        CREATE OR REPLACE TABLE fp AS
        SELECT f.*, finp.report_date AS fin_report_date, finp.quarter AS fin_quarter,
               finp.industry, finp.bps, finp.gross_margin, finp.revenue_yoy, finp.net_profit_yoy,
               finp.eps_ttm, finp.ocf_ps_ttm,
               CASE WHEN f.close > 0 THEN finp.eps_ttm / f.close END AS ep_ttm,
               CASE WHEN f.close > 0 THEN finp.bps / f.close END AS bp,
               CASE WHEN finp.bps > 0 THEN finp.eps_ttm / finp.bps * 100 END AS roe_ttm,
               CASE WHEN f.close > 0 THEN finp.ocf_ps_ttm / f.close END AS ocf_yield,
               CASE WHEN finp.eps_ttm > 0 THEN finp.ocf_ps_ttm / finp.eps_ttm END AS ocf_to_eps
        FROM fac f
        ASOF LEFT JOIN finp ON f.code6 = finp.code6 AND f.date >= finp.effective_date
    """)
    cols = [
        "date", "code", "close", "amount", "turn", "pctChg", "eligible_ic", "eligible_base", "listing_days",
        "is_st_eff", "source", "ret_1", "ret_5", "ret_20", "ret_60", "ret_120", "ret_250",
        "vol_20", "vol_60", "downside_vol_20", "rsi_14", "ma20_gap", "ma60_gap", "ma200_gap", "rsv_20",
        "high_250_gap", "range_20", "close_pos", "upper_wick", "lower_wick", "turn_20", "turn_ratio_5_20",
        "amount_20", "amount_ratio_20", "amihud_20", "ep_ttm", "bp", "roe_ttm", "ocf_yield", "ocf_to_eps",
        "gross_margin", "revenue_yoy", "net_profit_yoy", "industry",
        "fwd_1", "fwd_5", "fwd_20", "fwd_t1",
    ]
    sel = ", ".join(cols)
    out_dir = lake / "factors" / "fullA_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "factor_panel.parquet"
    con.execute(f"COPY (SELECT {sel} FROM fp ORDER BY code, date) TO '{out.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    stats = con.execute(f"""
        SELECT count(*) AS rows, count(DISTINCT code) AS codes, count(DISTINCT date) AS n_days, min(date) AS min_date, max(date) AS max_date,
               avg(CASE WHEN eligible_ic=1 THEN 1.0 ELSE 0 END) eligible_ratio,
               avg(CASE WHEN is_st_eff=1 THEN 1.0 ELSE 0 END) st_ratio
        FROM read_parquet('{out.as_posix()}')
    """).fetchone()
    n_fin = con.execute(f"SELECT count(*) FROM read_parquet('{out.as_posix()}') WHERE ep_ttm IS NOT NULL").fetchone()[0]
    fcols = cols[11:43]
    payload = {"generated_at": now_iso(), "rows": int(stats[0]), "codes": int(stats[1]), "days": int(stats[2]),
               "min_date": str(stats[3]), "max_date": str(stats[4]), "eligible_ratio": round(float(stats[5]), 4),
               "st_ratio": round(float(stats[6]), 4), "financial_rows": int(n_fin),
               "ttm_status": "fixed", "release_policy": "as_of_latest_known_v2", "factors": fcols, "labels": ["fwd_1", "fwd_5", "fwd_20", "fwd_t1"],
               "return_policy": RETURN_POLICY,
               "notes": [
                   "Price-volume factors computed from full-A daily bars; Sina-sourced rows have approximate isST.",
                   "ASOF uses releases available through the previous calendar day. Latest-notice feeds can omit original values.",
                   "Financial TTM uses latest annual + current cumulative - prior-year same-quarter cumulative; 2019 Q1-Q3 TTM NaN (2018 annual not fetched); 2019Q4 onwards available.",
                   "Unknown TTM components stay missing until all three reports have arrived.",
                   "fwd_t1 = close[t+2]/close[t+1]-1 (T+1 execution reference); fwd_1 = close[t+1]/close[t]-1 (IC convention).",
               ]}
    write_json(out_dir / "manifest.json", payload)
    print(json.dumps({k: payload[k] for k in ("rows", "codes", "days", "eligible_ratio", "financial_rows")}, ensure_ascii=False))
    print("elapsed", round(time.time() - t0, 1), "saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
