"""Full-A PIT fundamental factors from completed balance/cashflow/dividend data.

Independent research layer; does not alter the frozen 691-factor or 50-strategy
scorecards.  Pre-registered in ``docs/基本面数据补全_预注册.md``.

Usage
-----
python -X utf8 -m quantlab.pipeline.pit_fill --stage audit
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from ..core.paths import LAKE, REPORTS
from . import frontier_factors as ff

PROTOCOL = "docs/基本面数据补全_预注册.md"
CURATED = LAKE / "curated"
OUT_DIR = LAKE / "factors" / "pit_fill_v1"
OUT_JSON = REPORTS / "pit_fill_study.json"
OUT_AUDIT = REPORTS / "pit_fill_audit.csv"
OUT_IC = REPORTS / "pit_fill_monthly_ic.csv"
OUT_COVERAGE = REPORTS / "pit_fill_coverage.csv"
OUT_CORR = REPORTS / "pit_fill_novelty.csv"
OUT_TOP = REPORTS / "pit_fill_top_matches.csv"
TRUNCATION_CUTOFF = "2023-06-30"

FACTOR_META = [
    {
        "name": "asset_growth", "group": "基本面/PIT", "label": "总资产同比增速",
        "literature": "Cooper, Gulen & Schill (2008) 资产扩张/投资异象",
        "formula": "total_assets_t / total_assets_{same quarter prior year} - 1; both effective_date <= t",
        "expected_sign": -1,
    },
    {
        "name": "accruals", "group": "基本面/PIT", "label": "总资产应计（YTD）",
        "literature": "Sloan (1996) 应计异象；总资产应计方向",
        "formula": "(net_profit - ocf_cum) / total_assets; same report_date, YTD cashflow, effective dates <= t",
        "expected_sign": -1,
    },
    {
        "name": "debt_ratio", "group": "基本面/PIT", "label": "资产负债率",
        "literature": "杠杆/财务困境；方向探索（不先验设定）",
        "formula": "total_liabilities / total_assets; effective_date <= t",
        "expected_sign": 0,
    },
    {
        "name": "dividend_yield", "group": "基本面/PIT", "label": "过去12个月已实施现金股息率",
        "literature": "股利收益率/价值与派现溢价；A股需检验",
        "formula": "sum(cash_per_share for implemented events with t-365 < ex_date <= t) / close_t",
        "expected_sign": 1,
    },
    {
        "name": "payout_ratio", "group": "基本面/PIT", "label": "年度现金分红支付率",
        "literature": "派现政策/盈余质量；方向探索（不先验设定）",
        "formula": "implemented annual cash dividend / annual net_profit; latest annual report effective_date <= t; 0 if no implemented annual dividend",
        "expected_sign": 0,
    },
]
FACTOR_NAMES = [m["name"] for m in FACTOR_META]
EXPECTED = {m["name"]: m["expected_sign"] for m in FACTOR_META}


def _max_date(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    out = pd.to_datetime(df[cols[0]], errors="coerce")
    for c in cols[1:]:
        out = out.combine(pd.to_datetime(df[c], errors="coerce"), max)
    return out.dt.strftime("%Y-%m-%d")


def load_report_tables() -> dict[str, pd.DataFrame]:
    """Build as-of report tables from local curated PIT snapshots."""
    fund = pd.read_parquet(CURATED / "fundamentals_pit.parquet")
    bal = pd.read_parquet(CURATED / "balance_pit.parquet")
    cash = pd.read_parquet(CURATED / "cashflow_pit.parquet")
    div = pd.read_parquet(CURATED / "dividend_events.parquet")
    for df in (fund, bal, cash, div):
        df["code6"] = df["code6"].astype(str).str.zfill(6)
        if "report_date" in df:
            df["report_date"] = pd.to_datetime(df["report_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    fund["effective_date"] = pd.to_datetime(fund["effective_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    bal["effective_date"] = pd.to_datetime(bal["effective_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    cash["effective_date"] = pd.to_datetime(cash["effective_date"], errors="coerce").dt.strftime("%Y-%m-%d")

    # Asset growth: current report vs exact same quarter prior year, both effective by the date.
    bs = bal[["code6", "report_date", "effective_date", "total_assets"]].dropna(subset=["report_date"]).copy()
    prev = bs.copy()
    prev["next_date"] = (pd.to_datetime(prev["report_date"]) + pd.DateOffset(years=1)).dt.strftime("%Y-%m-%d")
    prev = prev.rename(columns={"report_date": "prev_date", "effective_date": "eff_prev",
                                "total_assets": "assets_prev"})
    m = bs.merge(prev[["code6", "next_date", "assets_prev", "eff_prev"]],
                 left_on=["code6", "report_date"], right_on=["code6", "next_date"], how="left")
    m["effective"] = _max_date(m, ["effective_date", "eff_prev"])
    m["value"] = np.where((m["total_assets"] > 0) & (m["assets_prev"] > 0),
                          m["total_assets"] / m["assets_prev"] - 1.0, np.nan)
    asset_growth = m[["code6", "report_date", "effective", "value"]].dropna(
        subset=["effective", "value"]).rename(columns={"effective": "effective_date"})

    # Accruals: same report period, YTD net profit and operating cash flow, total assets.
    yj = fund[["code6", "report_date", "effective_date", "net_profit"]].copy()
    cf = cash[["code6", "report_date", "effective_date", "ocf_cum"]].rename(
        columns={"effective_date": "effective_cf"})
    bz = bal[["code6", "report_date", "effective_date", "total_assets"]].rename(
        columns={"effective_date": "effective_bs"})
    m = yj.merge(cf, on=["code6", "report_date"], how="inner").merge(
        bz, on=["code6", "report_date"], how="inner")
    m["effective"] = _max_date(m, ["effective_date", "effective_cf", "effective_bs"])
    m["value"] = np.where(m["total_assets"] > 0,
                          (m["net_profit"] - m["ocf_cum"]) / m["total_assets"], np.nan)
    accruals = m[["code6", "report_date", "effective", "value"]].dropna(
        subset=["effective", "value"]).rename(columns={"effective": "effective_date"})

    # Debt ratio: total liabilities / total assets.
    m = bal[["code6", "report_date", "effective_date", "total_liabilities", "total_assets"]].copy()
    m["value"] = np.where(m["total_assets"] > 0, m["total_liabilities"] / m["total_assets"], np.nan)
    debt = m[["code6", "report_date", "effective_date", "value"]].dropna(
        subset=["effective_date", "value"])

    # Payout: annual report dividends; no implemented annual dividend -> 0 for positive profit.
    annual = fund[fund["report_date"].str.endswith("12-31")][
        ["code6", "report_date", "effective_date", "net_profit"]].copy()
    d = div.copy()
    d["total_dividend"] = d["cash_per_share"] * d["total_shares"]
    d = d[d["total_shares"].fillna(0) > 0]
    g = d.groupby(["code6", "report_date"], as_index=False).agg(
        total_dividend=("total_dividend", lambda x: x.sum(min_count=1)),
        last_ex=("ex_date", "max"))
    m = annual.merge(g, on=["code6", "report_date"], how="left")
    m["total_dividend"] = m["total_dividend"].fillna(0.0)
    m["payout"] = np.where(m["net_profit"] > 0, m["total_dividend"] / m["net_profit"], np.nan)
    m["last_ex"] = pd.to_datetime(m["last_ex"], errors="coerce")
    m["effective"] = _max_date(m, ["effective_date", "last_ex"])
    payout = m[["code6", "report_date", "effective", "payout"]].dropna(
        subset=["effective", "payout"]).rename(columns={"effective": "effective_date", "payout": "value"})

    return {"asset_growth": asset_growth, "accruals": accruals, "debt_ratio": debt,
            "payout_ratio": payout, "dividend_events": div}


def load_closes(dates: list[str]) -> pd.DataFrame:
    path = LAKE / "curated" / "daily_bars.parquet"
    con = duckdb.connect()
    try:
        con.execute("SET threads=4")
        q = f"""
            SELECT date, code, close
            FROM read_parquet('{path.as_posix()}')
            WHERE date BETWEEN '2020-01-01' AND '2026-11-30' AND close > 0
        """
        df = con.execute(q).df()
    finally:
        con.close()
    df = df[df["date"].isin(set(dates))].copy()
    return df.reset_index(drop=True)


def load_codes() -> tuple[list[str], dict[str, str]]:
    path = LAKE / "curated" / "daily_bars.parquet"
    con = duckdb.connect()
    try:
        codes = [r[0] for r in con.execute(
            f"SELECT DISTINCT code FROM read_parquet('{path.as_posix()}') ORDER BY code").fetchall()]
    finally:
        con.close()
    mapping = {c: c.split(".")[-1].zfill(6) for c in codes}
    return codes, mapping


def _asof(table: pd.DataFrame, t: str) -> pd.DataFrame:
    sub = table[table["effective_date"] <= t].sort_values(["code6", "report_date"])
    return sub.drop_duplicates("code6", keep="last")[["code6", "value"]]


def build_monthly_panel(tables: dict[str, pd.DataFrame], dates: list[str], codes: list[str],
                        code_to_6: dict[str, str], closes: pd.DataFrame) -> pd.DataFrame:
    """Build point-in-time monthly panel for the four report factors + dividend yield."""
    code6_to_code = {v: k for k, v in code_to_6.items()}
    base = pd.DataFrame({"code": codes, "code6": [code_to_6[c] for c in codes]})
    parts = []
    events = tables["dividend_events"][["code6", "ex_date", "cash_per_share"]].copy()
    events["ex_date"] = pd.to_datetime(events["ex_date"], errors="coerce")
    events = events.dropna(subset=["ex_date"])
    for t in dates:
        t0 = pd.Timestamp(t)
        day = base.copy()
        for name in ("asset_growth", "accruals", "debt_ratio", "payout_ratio"):
            v = _asof(tables[name], t).rename(columns={"value": name})
            day = day.merge(v, on="code6", how="left")
        # trailing 12-month implemented cash dividends, divided by month-end close
        window = events[(events["ex_date"] > t0 - pd.Timedelta(days=365)) & (events["ex_date"] <= t0)]
        if len(window):
            divsum = window.groupby("code6", as_index=False)["cash_per_share"].sum().rename(
                columns={"cash_per_share": "cash_12m"})
            day = day.merge(divsum, on="code6", how="left")
        else:
            day["cash_12m"] = np.nan
        day["cash_12m"] = day["cash_12m"].fillna(0.0)
        px = closes[closes["date"] == t][["code", "close"]]
        day = day.merge(px, on="code", how="left")
        day["dividend_yield"] = np.where(day["close"] > 0, day["cash_12m"] / day["close"], np.nan)
        day.insert(0, "date", t)
        parts.append(day[["date", "code", *FACTOR_NAMES]])
    return pd.concat(parts, ignore_index=True).sort_values(["date", "code"]).reset_index(drop=True)


def run_audit(force: bool = False) -> int:
    t0 = time.time()
    d = ff._load_repair_panel()
    dates = sorted(d["date"].unique())
    codes, code_to_6 = load_codes()
    closes = load_closes(dates)
    tables = load_report_tables()
    panel = build_monthly_panel(tables, dates, codes, code_to_6, closes)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(OUT_DIR / "monthly.parquet", index=False)
    # merge into eligible repair panel
    merged = d.merge(panel[["date", "code", *FACTOR_NAMES]], on=["date", "code"],
                     how="left", validate="one_to_one")
    if len(merged) != len(d):
        raise ValueError("pit_fill merge changed row count")
    months = ff.audit._months(merged)
    print(f"[pit-fill] rows={len(merged)} months={len(months)} matched_any={merged[FACTOR_NAMES].notna().any(axis=1).mean():.3f} "
          f"elapsed={time.time() - t0:.1f}s", flush=True)

    # Causality check: rebuild with every source row after cutoff removed.
    cutoff = TRUNCATION_CUTOFF
    tables_tr = {}
    for k, v in tables.items():
        if k == "dividend_events":
            v2 = v.copy()
            v2 = v2[pd.to_datetime(v2["ex_date"], errors="coerce") <= pd.Timestamp(cutoff)]
            tables_tr[k] = v2
        else:
            tables_tr[k] = v[v["effective_date"] <= cutoff].copy()
    dates_tr = [t for t in dates if t <= cutoff]
    panel_tr = build_monthly_panel(tables_tr, dates_tr, codes, code_to_6,
                                   closes[closes["date"] <= cutoff])
    common = panel[panel["date"] <= cutoff].merge(
        panel_tr, on=["date", "code"], how="outer", suffixes=("_full", "_trunc"), indicator=True)
    max_diff = 0.0
    nan_mismatch = 0
    for c in FACTOR_NAMES:
        x = common[f"{c}_full"].to_numpy(dtype=float)
        y = common[f"{c}_trunc"].to_numpy(dtype=float)
        nan_mismatch += int((np.isnan(x) != np.isnan(y)).sum())
        both = np.isfinite(x) & np.isfinite(y)
        if both.any():
            max_diff = max(max_diff, float(np.max(np.abs(x[both] - y[both]))))
    trunc_ok = bool(max_diff <= 1e-8 and nan_mismatch == 0
                    and (common["_merge"] == "both").all())
    trunc = {"cutoff": cutoff, "rows_compared": int(len(common)), "max_abs_diff": max_diff,
             "nan_mismatch": nan_mismatch, "allclose_1e-8": trunc_ok,
             "method": "rebuild factor panel after deleting all report rows with effective_date > cutoff and all events with ex_date > cutoff"}
    if not trunc_ok:
        raise RuntimeError(f"pit_fill truncation mismatch: {trunc}")

    nov = ff._novelty_scan(merged, months, FACTOR_NAMES)
    nov_map = {n: {"summary": nov[n]["summary"]} for n in FACTOR_NAMES}
    top30, top30_names = ff._top30_controls()
    extra30 = ff._load_named_factors(merged, top30_names)
    proj_base = ff._projection(merged, months)
    proj_ext = ff._projection(merged, months, extra=extra30)
    records, ic_df = ff._eval_columns(merged, FACTOR_NAMES, EXPECTED, months, proj_base, proj_ext, nov_map)
    meta = {m["name"]: m for m in FACTOR_META}
    for r in records:
        m = meta[r["factor"]]
        r.update({"group": m["group"], "label": m["label"], "formula": m["formula"],
                  "literature": m["literature"]})

    audit_df = pd.DataFrame(records)
    audit_df.to_csv(OUT_AUDIT, index=False, encoding="utf-8-sig", lineterminator="\n")
    ic_df.to_csv(OUT_IC, index=False, encoding="utf-8-sig", lineterminator="\n")
    coverage = audit_df[["factor", "coverage_full", "coverage_early", "coverage_late", "n_full",
                         "mean_ic_full", "t_full", "q_full", "rating"]].copy()
    coverage.to_csv(OUT_COVERAGE, index=False, encoding="utf-8-sig", lineterminator="\n")
    corr_rows, top_rows = [], []
    for n in FACTOR_NAMES:
        pairs = nov[n]["pairs"]
        for p in pairs:
            corr_rows.append({"factor": n, **p})
        for rank, p in enumerate(pairs[:5], start=1):
            top_rows.append({"factor": n, "rank": rank, **p})
    pd.DataFrame(corr_rows).to_csv(OUT_CORR, index=False, encoding="utf-8-sig", lineterminator="\n")
    pd.DataFrame(top_rows).to_csv(OUT_TOP, index=False, encoding="utf-8-sig", lineterminator="\n")

    counts = {k: sum(1 for r in records if r["rating"] == k) for k in ("A", "B", "C", "D")}
    raw_meta = json.loads((LAKE / "meta" / "pit_finance_ext.json").read_text(encoding="utf-8")) if (
        LAKE / "meta" / "pit_finance_ext.json").exists() else {}
    study = {
        "schema": "pit_fill_study_v1",
        "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "protocol": PROTOCOL,
        "scope": "independent data-completion layer; does not change frozen 691-factor/50-strategy counts, v6, whitelist or promotion",
        "data_sources": raw_meta,
        "factor_meta": FACTOR_META,
        "controls": {
            "baseline": list(ff.v4.FACTORS) + ["float_mcap"],
            "extended": list(ff.v4.FACTORS) + ["float_mcap"] + top30_names,
            "top30": top30[["factor", "source", "incremental_ic_full", "incremental_t"]].to_dict("records"),
        },
        "data_quality": {
            "n_eligible_rows": int(len(merged)), "n_months": int(len(months)),
            "sample_start": str(merged["date"].min()), "sample_end": str(merged["date"].max()),
            "matched_any_share": round(float(merged[FACTOR_NAMES].notna().any(axis=1).mean()), 4),
            "truncation": trunc,
            "raw_meta": raw_meta,
            "remaining_gaps": [
                "SUE / analyst consensus: no analyst forecast history; not built",
                "true historical free-float shares / float_mktcap: only existing float_mcap proxy; not built",
                "historical PIT industry: only current snapshot; not built",
                "delisted universe: ~44 delisted names still not covered",
                "strict first-release PIT: Eastmoney notice dates may reflect restatements; not first-release",
                "accruals: YTD cumulative total-asset accruals, not annualized / not Sloan annual exact",
                "payout_ratio: annual report only; no interim dividends; non-payers set to 0 for positive profit",
                "dividend_yield: realized trailing 12m ex-date cash dividends, not announced/forward yield",
            ],
        },
        "rating_rubric": {
            "G1": "coverage>=0.80, |IC|>=0.01, |t|>=2, BH q<=0.10, block p<=0.10, sign-consistent rate>=0.55, early/late same sign (BH across 5)",
            "G2a": "oriented incremental IC vs existing32+size >0, t>=2, mean |corr existing32|<=0.85",
            "G2b": "oriented incremental IC vs existing32+size+top30 >0, t>=2",
            "novelty": "max over 691 existing factors of mean |monthly rank corr|<=0.85 and max single-month |corr|<=0.98",
            "A": "G1+sign_confirmed+G2a+G2b+novelty", "B": "G1+sign_confirmed+G2a but not A",
            "C": "G1 but not A/B", "D": "fails G1", "S": 0, "G3_full": False,
        },
        "summary": {
            "n_factors": len(records), "rating_counts": counts,
            "A_factors": [r["factor"] for r in records if r["rating"] == "A"],
            "B_factors": [r["factor"] for r in records if r["rating"] == "B"],
            "C_factors": [r["factor"] for r in records if r["rating"] == "C"],
            "D_factors": [r["factor"] for r in records if r["rating"] == "D"],
            "g1_pass_count": sum(1 for r in records if r["g1_pass"]),
            "g2a_pass_count": sum(1 for r in records if r["g2a_pass"]),
            "g2b_pass_count": sum(1 for r in records if r["g2b_pass"]),
            "novelty_pass_count": sum(1 for r in records if r["novelty_pass"]),
            "sign_confirmed_count": sum(1 for r in records if r["sign_confirmed"]),
            "no_promotion": True, "p4_full": 0, "whitelist_active": [],
            "factor_count_unchanged": 691, "strategy_count_unchanged": 50,
        },
        "factor_scorecard": records,
        "novelty": {n: nov[n]["summary"] for n in FACTOR_NAMES},
        "caveats": [
            "data completion layer only; no strategy/portfolio test and no promotion",
            "Eastmoney notices can be restatements; not strict first-release PIT",
            "accruals is YTD total-asset accrual, not annualized; payout is annual-report-only",
            "dividend_yield uses realized ex-date cash dividends; no forward/announced yield",
            "SUE, true float_mktcap, historical PIT industry and delisted universe remain missing",
            "5 frontier-factor BH tests only; no correction of full factor-mining history",
        ],
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    ff._write_json(OUT_JSON, study)
    print(f"[pit-fill] A={counts['A']} B={counts['B']} C={counts['C']} D={counts['D']} "
          f"elapsed={time.time() - t0:.1f}s", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["audit"], default="audit")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    if args.stage == "audit":
        return run_audit(force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
