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


def _ttm_financials(lake: Path) -> pd.DataFrame:
    f = pd.read_parquet(lake / "curated" / "fundamentals_pit.parquet")
    f["report_date"] = pd.to_datetime(f["report_date"])
    f["effective_date"] = pd.to_datetime(f["effective_date"])
    f["year"] = f["report_date"].dt.year
    f["q"] = f["report_date"].dt.quarter
    f = f.sort_values(["code6", "report_date"]).reset_index(drop=True)
    vals = ["eps", "net_profit", "revenue", "ocf_ps"]
    # TTM fix (2026-12-24): for Q1-Q3 use PRIOR-YEAR annual (year-1); using current-year
    # annual was a lookahead (that annual report is not known until the following year).
    annual = f[f["q"] == 4][["code6", "year"] + vals].rename(columns={c: c + "_annual" for c in vals})
    annual["year"] = annual["year"] + 1  # merge as prior-year annual for the next year's Q1-Q3
    prevq = f[["code6", "year", "q"] + vals].copy()
    prevq["year"] = prevq["year"] + 1
    prevq = prevq.rename(columns={c: c + "_prevq" for c in vals})
    m = f.merge(annual, on=["code6", "year"], how="left").merge(prevq, on=["code6", "year", "q"], how="left")
    for c in vals:
        arr = m[c + "_annual"] + m[c] - m[c + "_prevq"]
        m[c + "_ttm"] = np.where(m["q"] == 4, m[c], arr)
    cols = ["code6", "report_date", "effective_date", "quarter", "industry", "bps", "roe", "gross_margin",
            "revenue_yoy", "net_profit_yoy", "eps_ttm", "net_profit_ttm", "revenue_ttm", "ocf_ps_ttm"]
    out = m[cols].copy()
    out["effective_date"] = out["effective_date"].dt.strftime("%Y-%m-%d")
    out["report_date"] = out["report_date"].dt.strftime("%Y-%m-%d")
    out = out.sort_values(["code6", "effective_date", "report_date"]).reset_index(drop=True)
    # annual and Q1 both capped to the same statutory deadline (e.g. 04-30) can tie;
    # keep the latest report period deterministically (Q1 over prior annual).
    out = out.drop_duplicates(["code6", "effective_date"], keep="last").reset_index(drop=True)
    return out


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
    con.execute("""
        CREATE OR REPLACE TABLE px AS
        SELECT *,
          exp(sum(ln(greatest(1 + pctChg/100.0, 0.000001))) OVER (
                PARTITION BY code ORDER BY date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)) AS tr
        FROM d0
    """)
    con.execute("""
        CREATE OR REPLACE TABLE fac AS
        SELECT *,
          right(code, 6) AS code6,
          tr/lag(tr,1) OVER w - 1 AS ret_1,
          tr/lag(tr,5) OVER w - 1 AS ret_5,
          tr/lag(tr,20) OVER w - 1 AS ret_20,
          tr/lag(tr,60) OVER w - 1 AS ret_60,
          tr/lag(tr,120) OVER w - 1 AS ret_120,
          tr/lag(tr,250) OVER w - 1 AS ret_250,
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
          CASE WHEN count(amount) OVER w19 >= 20 THEN avg(abs(pctChg/100.0) / nullif(amount,0)) OVER w19 * 1e9 END AS amihud_20,
          lead(tr,1) OVER w / tr - 1 AS fwd_1,
          lead(tr,5) OVER w / tr - 1 AS fwd_5,
          lead(tr,20) OVER w / tr - 1 AS fwd_20,
          lead(tr,2) OVER w / lead(tr,1) OVER w - 1 AS fwd_t1
        FROM px
        WINDOW w AS (PARTITION BY code ORDER BY date),
               w4 AS (PARTITION BY code ORDER BY date ROWS BETWEEN 4 PRECEDING AND CURRENT ROW),
               w13 AS (PARTITION BY code ORDER BY date ROWS BETWEEN 13 PRECEDING AND CURRENT ROW),
               w19 AS (PARTITION BY code ORDER BY date ROWS BETWEEN 19 PRECEDING AND CURRENT ROW),
               w59 AS (PARTITION BY code ORDER BY date ROWS BETWEEN 59 PRECEDING AND CURRENT ROW),
               w199 AS (PARTITION BY code ORDER BY date ROWS BETWEEN 199 PRECEDING AND CURRENT ROW),
               w249 AS (PARTITION BY code ORDER BY date ROWS BETWEEN 249 PRECEDING AND CURRENT ROW)
    """)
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
               "factors": fcols, "labels": ["fwd_1", "fwd_5", "fwd_20", "fwd_t1"],
               "notes": [
                   "Price-volume factors computed from full-A daily bars; Sina-sourced rows have approximate isST.",
                   "PIT merged via ASOF on effective_date=min(notice,legal_deadline); values may include restatements.",
                   "Financial TTM uses latest annual + current cumulative - prior-year same-quarter cumulative; 2019 Q1-Q3 TTM NaN (2018 annual not fetched); 2019Q4 onwards available.",
                   "Financial factors available only after first effective annual report (2020-04-30 onward for most).",
                   "fwd_t1 = close[t+2]/close[t+1]-1 (T+1 execution reference); fwd_1 = close[t+1]/close[t]-1 (IC convention).",
               ]}
    write_json(out_dir / "manifest.json", payload)
    print(json.dumps({k: payload[k] for k in ("rows", "codes", "days", "eligible_ratio", "financial_rows")}, ensure_ascii=False))
    print("elapsed", round(time.time() - t0, 1), "saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
