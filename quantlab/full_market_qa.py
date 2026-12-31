"""Full-A daily data QA and point-in-time investable-universe flags (2019-2026)."""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd

from .config import load_settings
from .utils import now_iso, write_json


def main() -> int:
    s = load_settings()
    repo = Path(s["paths"].root)
    lake = repo / "data_lake"
    bars = (lake / "curated" / "daily_bars.parquet").as_posix()
    basic_path = next((lake / "curated" / "stock_basic").glob("*.parquet")).as_posix()
    con = duckdb.connect()
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE b AS
        SELECT * REPLACE (COALESCE(source, 'baostock') AS source)
        FROM read_parquet('{bars}')
    """)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE bi AS
        SELECT code, name, ipo_date, out_date, is_delisted
        FROM read_parquet('{basic_path}')
    """)
    # basic counts
    counts = con.execute("""
        SELECT count(*) AS rows, count(DISTINCT code) AS codes, min(date) AS min_date, max(date) AS max_date,
               count(DISTINCT date) AS days FROM b
    """).fetchone()
    src = con.execute("SELECT source, count(*) rows, count(DISTINCT code) codes FROM b GROUP BY 1 ORDER BY 1").df()
    per_year = con.execute("""
        SELECT substr(date,1,4) AS year, count(*) rows, count(DISTINCT code) codes, count(DISTINCT date) AS n_days
        FROM b GROUP BY 1 ORDER BY 1
    """).df()
    # quality checks
    qa = con.execute("""
        SELECT
          count(*) FILTER (WHERE high < low) AS high_lt_low,
          count(*) FILTER (WHERE close > high * 1.0001 OR close < low * 0.9999) AS close_outside,
          count(*) FILTER (WHERE open > high * 1.0001 OR open < low * 0.9999) AS open_outside,
          count(*) FILTER (WHERE close <= 0 OR open <= 0) AS nonpositive_price,
          count(*) FILTER (WHERE volume < 0 OR amount < 0) AS negative_volume_amount,
          count(*) FILTER (WHERE pctChg IS NULL OR pctChg = 0 AND close <> preclose) AS pct_issue,
          count(*) FILTER (WHERE abs(pctChg) > 35) AS abs_pct_gt_35,
          count(*) FILTER (WHERE tradestatus = 0) AS suspended_rows,
          count(*) FILTER (WHERE isST = 1) AS isst_rows
        FROM b
    """).df().to_dict(orient="records")[0]
    dup = con.execute("SELECT count(*) FROM (SELECT code,date,count(*) c FROM b GROUP BY 1,2 HAVING c>1)").fetchone()[0]
    # universe flags
    ipo = con.execute("""
        SELECT count(*) AS n, count(*) FILTER (WHERE ipo_date IS NULL) AS null_ipo FROM bi
    """).fetchone()
    # date-diff in DuckDB: date strings yyyy-mm-dd; use DATE '...' cast
    con.execute("""
        CREATE OR REPLACE TEMP TABLE uni_tmp AS
        WITH x AS (
          SELECT b.date, b.code, b.source, b.isST, b.tradestatus, b.amount, b.pctChg, b.close, b.high, b.low, b.preclose,
                 bi.name, CAST(bi.ipo_date AS DATE) AS ipo_date, CAST(bi.out_date AS DATE) AS out_date,
                 date_diff('day', CAST(bi.ipo_date AS DATE), CAST(b.date AS DATE)) AS listing_days
          FROM b JOIN bi USING (code)
        )
        SELECT *,
          CASE WHEN source LIKE 'sina%' AND (name LIKE '%ST%' OR name LIKE '%退%') THEN 1 ELSE isST END AS is_st_eff,
          CASE WHEN source LIKE 'sina%' THEN 'current_name_approx' ELSE 'baostock' END AS st_source,
          CASE WHEN tradestatus=1 AND amount > 0 AND high >= low AND close > 0 THEN 1 ELSE 0 END AS eligible_base,
          CASE WHEN tradestatus=1 AND amount >= 1e7 AND high >= low AND close > 0 AND pctChg < 9.5
                    AND listing_days >= 120
                    AND NOT (source LIKE 'sina%' AND (name LIKE '%ST%' OR name LIKE '%退%'))
                    AND COALESCE(isST,0)=0 THEN 1 ELSE 0 END AS eligible_ic
        FROM x
    """)
    out_uni = lake / "curated" / "daily_universe.parquet"
    con.execute(f"COPY (SELECT * FROM uni_tmp ORDER BY code, date) TO '{out_uni.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    con.execute("DROP TABLE IF EXISTS uni_tmp")
    elig = con.execute(f"""
        SELECT count(*) rows, count(DISTINCT code) codes,
               min(date) min_date, max(date) max_date,
               avg(CASE WHEN eligible_ic=1 THEN 1.0 ELSE 0 END) AS coverage_ratio
        FROM read_parquet('{out_uni.as_posix()}')
    """).fetchone()
    per_year_elig = con.execute(f"""
        SELECT substr(date,1,4) AS year, count(*) AS rows, count(DISTINCT code) AS codes,
               count(*) FILTER (WHERE eligible_ic=1) AS eligible_rows,
               count(DISTINCT code) FILTER (WHERE eligible_ic=1) AS eligible_codes,
               round(avg(eligible_ic)*100,1) AS pct
        FROM read_parquet('{out_uni.as_posix()}') GROUP BY 1 ORDER BY 1
    """).df()
    # missing eligible codes via set difference
    basic = pd.concat([pd.read_parquet(p) for p in (lake / "curated" / "stock_basic").glob("*.parquet")], ignore_index=True)
    basic["ipo"] = pd.to_datetime(basic["ipo_date"], errors="coerce")
    basic["od"] = pd.to_datetime(basic["out_date"], errors="coerce")
    max_date = str(counts[3])
    exp = basic[(basic["ipo"] <= pd.Timestamp(max_date)) & ((basic["od"].isna()) | (basic["od"] >= pd.Timestamp("2019-01-01")))]
    got = set(con.execute("SELECT DISTINCT code FROM b").df().code)
    miss = exp[~exp.code.isin(got)][["code", "name", "out_date"]].to_dict(orient="records")
    payload = {
        "generated_at": now_iso(), "rows": int(counts[0]), "codes": int(counts[1]),
        "min_date": str(counts[2]), "max_date": str(counts[3]), "days": int(counts[4]),
        "expected_codes": int(len(exp)), "missing_codes": len(miss), "missing_list": miss,
        "duplicates": int(dup), "sources": src.to_dict(orient="records"),
        "per_year": per_year.to_dict(orient="records"), "quality": qa,
        "universe": {"rows": int(elig[0]), "codes": int(elig[1]), "min_date": str(elig[2]), "max_date": str(elig[3]),
                     "eligible_ratio": round(float(elig[4]), 4)},
        "eligible_per_year": per_year_elig.to_dict(orient="records"),
        "definitions": {
            "eligible_base": "tradestatus=1 & amount>0 & high>=low & close>0",
            "eligible_ic": "eligible_base & amount>=1000万 & pctChg<9.5 & listing_days>=120 & not ST (Sina missing ST history uses current name approximation)",
            "isST": "Baostock historical isST for Baostock rows; current-name ST/*ST/退 approximation for Sina rows — flagged st_source=current_name_approx",
        },
    }
    write_json(lake / "meta" / "daily_qa.json", payload)
    report = lake / f"QA_{max_date}.md"
    lines = [
        f"# 全A日线数据质量报告（{payload['min_date']} ~ {payload['max_date']}）", "",
        f"- 生成：{payload['generated_at']}",
        f"- 行数：**{payload['rows']:,}**；股票：**{payload['codes']:,}**；交易日：**{payload['days']}**；日期：{payload['min_date']} ~ {payload['max_date']}",
        f"- 应有股票池：{payload['expected_codes']:,}；缺失：**{payload['missing_codes']}**"
        + ("（全部为退市股，Sina不提供历史，待Baostock解封/其他源补）" if payload["missing_codes"] else ""),
        f"- 重复主键：{payload['duplicates']}；quality：`{json.dumps(qa, ensure_ascii=False)}`", "",
        "## 来源", "", "| source | rows | codes |", "|---|---:|---:|",
    ]
    for r in src.to_dict(orient="records"):
        lines.append(f"| {r['source']} | {r['rows']:,} | {r['codes']:,} |")
    lines += ["", "## 年度覆盖", "", "| year | rows | codes | trading days |", "|---|---:|---:|---:|"]
    for r in per_year.to_dict(orient="records"):
        lines.append(f"| {r['year']} | {r['rows']:,} | {r['codes']:,} | {r['n_days']} |")
    lines += ["", "## 可投/IC研究池（eligible_ic）", "", "| year | eligible rows | eligible codes | pct of rows |", "|---|---:|---:|---:|"]
    for r in per_year_elig.to_dict(orient="records"):
        lines.append(f"| {r['year']} | {r['eligible_rows']:,} | {r['eligible_codes']:,} | {r['pct']}% |")
    lines += ["", f"## 缺失的退市股（{len(miss)}只）", ""]
    if miss:
        lines += ["| code | name | out_date |", "|---|---|---|"]
        for r in miss:
            lines.append(f"| {r['code']} | {r['name']} | {r['out_date']} |")
    else:
        lines.append("无。")
    lines += ["", "> eligible_ic 只是研究池初筛口径，不含次日可买性检查（次日涨跌停/停牌需在回测中另加）。Sina 行 isST 为当前名称近似，非真实历史ST；不能把全A结果当作无偏产品级回测。"]
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("rows", "codes", "days", "expected_codes", "missing_codes", "duplicates", "quality")}, ensure_ascii=False, indent=2))
    print("universe", payload["universe"])
    print("eligible per year", per_year_elig.to_dict(orient="records"))
    print("saved", report, out_uni)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
