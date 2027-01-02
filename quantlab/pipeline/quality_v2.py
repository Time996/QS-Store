"""Quality / profitability / investment-decomposition factors to strengthen the
current strongest v6 value+low_risk cluster.  Pre-registered in
``docs/质量因子强化_预注册.md``.  RESEARCH ONLY; separate layer; no promotion.

Stages
------
python -X utf8 -m quantlab.pipeline.quality_v2 --stage audit
python -X utf8 -m quantlab.pipeline.quality_v2 --stage portfolio
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..core.paths import LAKE, REPORTS
from . import frontier_factors as ff

PROTOCOL = "docs/质量因子强化_预注册.md"
CURATED = LAKE / "curated"
OUT_DIR = LAKE / "factors" / "quality_v2"
OUT_JSON = REPORTS / "quality_v2_study.json"
OUT_AUDIT = REPORTS / "quality_v2_audit.csv"
OUT_IC = REPORTS / "quality_v2_monthly_ic.csv"
OUT_COVERAGE = REPORTS / "quality_v2_coverage.csv"
OUT_NOVELTY = REPORTS / "quality_v2_novelty.csv"
OUT_TOP = REPORTS / "quality_v2_top_matches.csv"

PORT_JSON = REPORTS / "quality_v2_portfolio_study.json"
PORT_RESULTS = REPORTS / "quality_v2_portfolio_results.csv"
PORT_PICKS = REPORTS / "quality_v2_portfolio_picks.csv"
PORT_TRADES = REPORTS / "quality_v2_portfolio_trades.csv"

QUALITY_META = [
    {"name": "gross_profitability", "group": "质量/盈利", "label": "毛利润/总资产",
     "literature": "Novy-Marx (2013, JFE) gross profitability premium",
     "formula": "revenue * (gross_margin/100) / total_assets; latest effective report",
     "expected_sign": 1},
    {"name": "roa", "group": "质量/盈利", "label": "总资产收益率",
     "literature": "Fama & French (2015, JFE) profitability",
     "formula": "net_profit / total_assets; latest effective report", "expected_sign": 1},
    {"name": "cfo_to_assets", "group": "质量/盈利", "label": "经营现金流/总资产",
     "literature": "Fama & French (2015, JFE) profitability; cash-profitability proxy",
     "formula": "ocf_cum / total_assets; latest effective report", "expected_sign": 1},
    {"name": "gross_margin_change", "group": "质量/盈利", "label": "毛利率同比变化",
     "literature": "Piotroski (2000, JAR) fundamental quality signal",
     "formula": "gross_margin_t - gross_margin_{same quarter prior year}", "expected_sign": 1},
    {"name": "inventory_growth", "group": "投资分解", "label": "存货增长/上年总资产",
     "literature": "Cooper, Gulen & Ion (2024, JFE) INVT; Thomas & Zhang (2002, RAS)",
     "formula": "(inventory_t - inventory_{same quarter prior year}) / total_assets_{same quarter prior year}",
     "expected_sign": -1},
    {"name": "receivables_growth", "group": "投资分解", "label": "应收账款增长/上年总资产",
     "literature": "Cooper, Gulen & Ion (2024, JFE) AREC",
     "formula": "(receivables_t - receivables_{same quarter prior year}) / total_assets_{same quarter prior year}",
     "expected_sign": -1},
]
QUALITY_NAMES = [m["name"] for m in QUALITY_META]
EXPECTED = {m["name"]: m["expected_sign"] for m in QUALITY_META}
ALL_NAMES = ["accruals", *QUALITY_NAMES]
ALL_SIGNS = {"accruals": -1, **EXPECTED}


def _max_date(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    out = pd.to_datetime(df[cols[0]], errors="coerce")
    for c in cols[1:]:
        out = out.combine(pd.to_datetime(df[c], errors="coerce"), max)
    return out.dt.strftime("%Y-%m-%d")


def load_quality_tables() -> dict[str, pd.DataFrame]:
    fund = pd.read_parquet(CURATED / "fundamentals_pit.parquet")
    bal = pd.read_parquet(CURATED / "balance_pit.parquet")
    cash = pd.read_parquet(CURATED / "cashflow_pit.parquet")
    for df in (fund, bal, cash):
        df["code6"] = df["code6"].astype(str).str.zfill(6)
        df["report_date"] = pd.to_datetime(df["report_date"], errors="coerce").dt.strftime("%Y-%m-%d")
        df["effective_date"] = pd.to_datetime(df["effective_date"], errors="coerce").dt.strftime("%Y-%m-%d")

    fund_cols = fund[["code6", "report_date", "effective_date", "revenue", "gross_margin", "net_profit"]].copy()
    bal_cols = bal[["code6", "report_date", "effective_date", "total_assets", "inventory", "receivables"]].copy()
    # GP/A, ROA, CFO/A
    m = fund_cols.merge(bal_cols, on=["code6", "report_date"], how="inner", suffixes=("_f", "_b"))
    m["effective"] = _max_date(m, ["effective_date_f", "effective_date_b"])
    out = {}
    m_gpa = m.copy()
    m_gpa["value"] = np.where(m_gpa["total_assets"] > 0,
                              m_gpa["revenue"] * (m_gpa["gross_margin"] / 100.0) / m_gpa["total_assets"], np.nan)
    out["gross_profitability"] = m_gpa[["code6", "report_date", "effective", "value"]].dropna(
        subset=["effective", "value"]).rename(columns={"effective": "effective_date"})
    m_roa = m.copy()
    m_roa["value"] = np.where(m_roa["total_assets"] > 0, m_roa["net_profit"] / m_roa["total_assets"], np.nan)
    out["roa"] = m_roa[["code6", "report_date", "effective", "value"]].dropna(
        subset=["effective", "value"]).rename(columns={"effective": "effective_date"})
    cf = cash[["code6", "report_date", "effective_date", "ocf_cum"]].rename(
        columns={"effective_date": "effective_cf"})
    m_cfo = fund_cols[["code6", "report_date"]].merge(bal_cols, on=["code6", "report_date"], how="inner").merge(
        cf, on=["code6", "report_date"], how="inner")
    m_cfo["effective"] = _max_date(m_cfo, ["effective_date", "effective_cf"])
    m_cfo["value"] = np.where(m_cfo["total_assets"] > 0, m_cfo["ocf_cum"] / m_cfo["total_assets"], np.nan)
    out["cfo_to_assets"] = m_cfo[["code6", "report_date", "effective", "value"]].dropna(
        subset=["effective", "value"]).rename(columns={"effective": "effective_date"})

    # Gross margin change (same quarter prior year)
    gm = fund[["code6", "report_date", "effective_date", "gross_margin"]].copy()
    prev = gm.copy()
    prev["next_date"] = (pd.to_datetime(prev["report_date"]) + pd.DateOffset(years=1)).dt.strftime("%Y-%m-%d")
    prev = prev.rename(columns={"effective_date": "eff_prev", "gross_margin": "gm_prev"})
    m = gm.merge(prev[["code6", "next_date", "eff_prev", "gm_prev"]],
                 left_on=["code6", "report_date"], right_on=["code6", "next_date"], how="left")
    m["effective"] = _max_date(m, ["effective_date", "eff_prev"])
    m["value"] = m["gross_margin"] - m["gm_prev"]
    out["gross_margin_change"] = m[["code6", "report_date", "effective", "value"]].dropna(
        subset=["effective", "value"]).rename(columns={"effective": "effective_date"})

    # Inventory / receivables growth scaled by prior-year total assets (Cooper et al. 2024).
    for name, field in (("inventory_growth", "inventory"), ("receivables_growth", "receivables")):
        b = bal_cols[["code6", "report_date", "effective_date", "total_assets", field]].copy()
        p = b.copy()
        p["next_date"] = (pd.to_datetime(p["report_date"]) + pd.DateOffset(years=1)).dt.strftime("%Y-%m-%d")
        p = p.rename(columns={"effective_date": "eff_prev", "total_assets": "ta_prev", field: "x_prev"})
        m = b.merge(p[["code6", "next_date", "eff_prev", "ta_prev", "x_prev"]],
                    left_on=["code6", "report_date"], right_on=["code6", "next_date"], how="left")
        m["effective"] = _max_date(m, ["effective_date", "eff_prev"])
        m["value"] = np.where(m["ta_prev"] > 0, (m[field] - m["x_prev"]) / m["ta_prev"], np.nan)
        out[name] = m[["code6", "report_date", "effective", "value"]].dropna(
            subset=["effective", "value"]).rename(columns={"effective": "effective_date"})
    return out


def load_codes() -> tuple[list[str], dict[str, str]]:
    path = LAKE / "curated" / "daily_bars.parquet"
    import duckdb
    con = duckdb.connect()
    try:
        codes = [r[0] for r in con.execute(
            f"SELECT DISTINCT code FROM read_parquet('{path.as_posix()}') ORDER BY code").fetchall()]
    finally:
        con.close()
    return codes, {c: c.split(".")[-1].zfill(6) for c in codes}


def _asof(table: pd.DataFrame, t: str) -> pd.DataFrame:
    sub = table[table["effective_date"] <= t].sort_values(["code6", "report_date"])
    return sub.drop_duplicates("code6", keep="last")[["code6", "value"]]


def build_quality_panel(tables: dict[str, pd.DataFrame], dates: list[str],
                        codes: list[str], code_to_6: dict[str, str]) -> pd.DataFrame:
    base = pd.DataFrame({"code": codes, "code6": [code_to_6[c] for c in codes]})
    parts = []
    for t in dates:
        day = base.copy()
        for name in QUALITY_NAMES:
            day = day.merge(_asof(tables[name], t).rename(columns={"value": name}), on="code6", how="left")
        day.insert(0, "date", t)
        parts.append(day[["date", "code", *QUALITY_NAMES]])
    return pd.concat(parts, ignore_index=True).sort_values(["date", "code"]).reset_index(drop=True)


def _load_d_with_quality(panel: pd.DataFrame | None = None) -> pd.DataFrame:
    from . import pit_fill
    d = ff._load_repair_panel()
    if panel is None:
        dates = sorted(d["date"].unique())
        codes, mapping = load_codes()
        panel = build_quality_panel(load_quality_tables(), dates, codes, mapping)
    d = d.merge(panel, on=["date", "code"], how="left", validate="one_to_one")
    # accruals from completed PIT layer
    p = LAKE / "factors" / "pit_fill_v1" / "monthly.parquet"
    acc = pd.read_parquet(p, columns=["date", "code", "accruals"])
    d = d.merge(acc, on=["date", "code"], how="left", validate="one_to_one")
    return d


def _meta_post(records: list[dict]) -> None:
    meta = {m["name"]: m for m in QUALITY_META}
    for r in records:
        m = meta[r["factor"]]
        r.update({"group": m["group"], "label": m["label"], "formula": m["formula"],
                  "literature": m["literature"]})


def _truncation(tables: dict[str, pd.DataFrame], dates: list[str], codes: list[str],
                code_to_6: dict[str, str], cutoff: str = "2023-06-30") -> dict:
    tables_tr = {k: v[v["effective_date"] <= cutoff].copy() for k, v in tables.items()}
    dates_tr = [t for t in dates if t <= cutoff]
    full = build_quality_panel(tables, dates, codes, code_to_6)
    trunc = build_quality_panel(tables_tr, dates_tr, codes, code_to_6)
    common = full[full["date"] <= cutoff].merge(
        trunc, on=["date", "code"], how="outer", suffixes=("_full", "_trunc"), indicator=True)
    max_diff, nan_mismatch = 0.0, 0
    for c in QUALITY_NAMES:
        x = common[f"{c}_full"].to_numpy(dtype=float)
        y = common[f"{c}_trunc"].to_numpy(dtype=float)
        nan_mismatch += int((np.isnan(x) != np.isnan(y)).sum())
        both = np.isfinite(x) & np.isfinite(y)
        if both.any():
            max_diff = max(max_diff, float(np.max(np.abs(x[both] - y[both]))))
    ok = bool(max_diff <= 1e-8 and nan_mismatch == 0 and (common["_merge"] == "both").all())
    if not ok:
        raise RuntimeError(f"quality truncation mismatch: {max_diff} {nan_mismatch}")
    return {"cutoff": cutoff, "rows_compared": int(len(common)), "max_abs_diff": max_diff,
            "nan_mismatch": nan_mismatch, "allclose_1e-8": ok}


def run_audit(force: bool = False) -> int:
    t0 = time.time()
    d = _load_d_with_quality()
    months = ff.audit._months(d)
    d["F_quality"] = ff.build_composite(d, ALL_NAMES, ALL_SIGNS, 5)
    nov = ff._novelty_scan(d, months, [*QUALITY_NAMES, "F_quality"])
    nov_map = {n: {"summary": nov[n]["summary"]} for n in QUALITY_NAMES}
    base, top30_names = ff._top30_controls()
    extra30 = ff._load_named_factors(d, top30_names)
    proj_base = ff._projection(d, months)
    proj_ext = ff._projection(d, months, extra=extra30)
    rec6, ic6 = ff._eval_columns(d, QUALITY_NAMES, EXPECTED, months, proj_base, proj_ext, nov_map)
    _meta_post(rec6)
    rec_fq, ic_fq = ff._eval_columns(d, ["F_quality"], {"F_quality": 1}, months, proj_base, proj_ext,
                                     {"F_quality": {"summary": nov["F_quality"]["summary"]}})
    print(f"[quality-v2] rows={len(d)} months={len(months)} elapsed={time.time() - t0:.1f}s", flush=True)
    # Truncation check only needs the source tables, not re-reading all 691 factors.
    codes, mapping = load_codes()
    trunc = _truncation(load_quality_tables(), sorted(d["date"].unique()), codes, mapping)
    print(f"[quality-v2] truncation ok={trunc['allclose_1e-8']} elapsed={time.time() - t0:.1f}s", flush=True)

    audit_df = pd.DataFrame(rec6)
    audit_df.to_csv(OUT_AUDIT, index=False, encoding="utf-8-sig", lineterminator="\n")
    pd.concat([ic6.assign(kind="factor"), ic_fq.assign(kind="composite")], ignore_index=True).to_csv(
        OUT_IC, index=False, encoding="utf-8-sig", lineterminator="\n")
    cov = audit_df[["factor", "coverage_full", "coverage_early", "coverage_late", "n_full",
                    "mean_ic_full", "t_full", "q_full", "rating"]].copy()
    cov.to_csv(OUT_COVERAGE, index=False, encoding="utf-8-sig", lineterminator="\n")
    rows, tops = [], []
    for n in QUALITY_NAMES:
        for p in nov[n]["pairs"]:
            rows.append({"factor": n, **p})
        for rank, p in enumerate(nov[n]["pairs"][:5], start=1):
            tops.append({"factor": n, "rank": rank, **p})
    pd.DataFrame(rows).to_csv(OUT_NOVELTY, index=False, encoding="utf-8-sig", lineterminator="\n")
    pd.DataFrame(tops).to_csv(OUT_TOP, index=False, encoding="utf-8-sig", lineterminator="\n")
    counts = {k: sum(1 for r in rec6 if r["rating"] == k) for k in ("A", "B", "C", "D")}
    study = {
        "schema": "quality_v2_study_v1", "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "protocol": PROTOCOL,
        "scope": "independent top-journal quality/profitability/investment layer; strengthens the v6 value+low_risk cluster; does not change 691/50 counts, v6, whitelist or promotion",
        "factor_meta": QUALITY_META,
        "controls": {"baseline": list(ff.v4.FACTORS) + ["float_mcap"],
                     "extended": list(ff.v4.FACTORS) + ["float_mcap"] + top30_names,
                     "top30": base[["factor", "source", "incremental_ic_full", "incremental_t"]].to_dict("records")},
        "data_quality": {"n_eligible_rows": int(len(d)), "n_months": int(len(months)),
                         "sample_start": str(d["date"].min()), "sample_end": str(d["date"].max()),
                         "truncation": trunc, "data_source": "pit_fill_v1 balance/cashflow/fundamentals + accruals"},
        "summary": {"n_factors": len(rec6), "rating_counts": counts,
                    "A_factors": [r["factor"] for r in rec6 if r["rating"] == "A"],
                    "B_factors": [r["factor"] for r in rec6 if r["rating"] == "B"],
                    "C_factors": [r["factor"] for r in rec6 if r["rating"] == "C"],
                    "D_factors": [r["factor"] for r in rec6 if r["rating"] == "D"],
                    "g1_pass_count": sum(1 for r in rec6 if r["g1_pass"]),
                    "g2a_pass_count": sum(1 for r in rec6 if r["g2a_pass"]),
                    "g2b_pass_count": sum(1 for r in rec6 if r["g2b_pass"]),
                    "novelty_pass_count": sum(1 for r in rec6 if r["novelty_pass"]),
                    "sign_confirmed_count": sum(1 for r in rec6 if r["sign_confirmed"]),
                    "F_quality_rating": rec_fq[0]["rating"], "F_quality": rec_fq[0],
                    "no_promotion": True, "p4_full": 0, "whitelist_active": [],
                    "factor_count_unchanged": 691, "strategy_count_unchanged": 50},
        "factor_scorecard": rec6, "F_quality": {"names": ALL_NAMES, "signs": ALL_SIGNS,
                                                "min_finite": 5, "record": rec_fq[0]},
        "novelty": {n: nov[n]["summary"] for n in [*QUALITY_NAMES, "F_quality"]},
        "caveats": ["factor layer only; no strategy test in this JSON (portfolio is separate)",
                    "GP/A uses revenue*gross_margin; gross_margin may be negative; not exact COGS",
                    "ROA/CFO/A use performance-snapshot net profit and YTD OCF; not annual OP",
                    "INVT/AREC are quarterly same-quarter growth scaled by prior-year total assets",
                    "Eastmoney notices may be restatements; not strict first-release PIT",
                    "F_quality is an equal-weight pre-registered composite, not an optimized factor",
                    "SUE, true float_mktcap, historical PIT industry and delisted universe remain missing"],
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    ff._write_json(OUT_JSON, study)
    print(f"[quality-v2] A={counts['A']} B={counts['B']} C={counts['C']} D={counts['D']} "
          f"F_quality={rec_fq[0]['rating']} elapsed={time.time() - t0:.1f}s", flush=True)
    return 0


def _dsr_versions(net: np.ndarray, se) -> dict:
    out = {}
    for label, n in (("n_trials_4", 4), ("n_trials_126", 126)):
        try:
            r = se.deflated_sharpe_ratio(net, n_trials=n)
            v = r.get("dsr", np.nan)
            out[label] = round(float(v), 3) if np.isfinite(v) else None
        except Exception:
            out[label] = None
    return out


def run_portfolio(force: bool = False) -> int:
    from . import signal_enhance as se
    from .signal_enhance_monthly import win_stats
    t0 = time.time()
    d, me = se.load_monthly_panel()
    # build quality panel for the portfolio's dates/codes (same eligibility as se panel)
    dates = sorted(d["date"].unique())
    codes = sorted(d["code"].unique())
    code_to_6 = {c: c.split(".")[-1].zfill(6) for c in codes}
    panel = build_quality_panel(load_quality_tables(), dates, codes, code_to_6)
    d = d.merge(panel, on=["date", "code"], how="left", validate="one_to_one")
    acc = pd.read_parquet(LAKE / "factors" / "pit_fill_v1" / "monthly.parquet",
                          columns=["date", "code", "accruals"])
    d = d.merge(acc, on=["date", "code"], how="left", validate="one_to_one")
    d["F_quality"] = ff.build_composite(d, ALL_NAMES, ALL_SIGNS, 5)
    signal_dates = se._signals(me, "monthly")
    old_defaults = ff.v4._load_total_return_index.__defaults__
    ff.v4._load_total_return_index.__defaults__ = (se.REPAIR_PANEL, "2022-12-01")
    ff.v4._TOTAL_RETURN_INDEX_CACHE.clear()
    try:
        v6_sel = se.selections_from_v6_csv(se.V6_REPAIRED_SELECTIONS, cycle="monthly")
        published = json.loads(se.V6_REPAIRED_JSON.read_text(encoding="utf-8"))
        v6_frames, v6_bench = {}, {}
        for profile in ("high", "balanced"):
            fr, base = se.backtest_selections(d, me, v6_sel[profile], ppy=12, horizon_months=1)
            v6_frames[profile] = fr
            v6_bench[profile] = {"annual": float(base["all"]["cagr"]), "sharpe": float(base["all"]["sharpe"]),
                                 "mdd": float(base["all"]["mdd"]), "yearly": base["yearly"],
                                 "stress2_annual": float(base["cost_stress2_all"]["cagr"]),
                                 "win_stats": win_stats(fr, ppy=12),
                                 "concentration": se._concentration(v6_sel[profile], d)}
        selected_maps = {p: ff._v6_selected_profile(se, p) for p in ("high", "balanced")}
        benchmarks = {}
        for p in ("high", "balanced"):
            ref = float(published["variants"][f"monthly_{p}"]["all"]["cagr"])
            benchmarks[p] = {"ours_cagr": round(v6_bench[p]["annual"], 6),
                             "published": round(ref, 6), "abs_diff": round(abs(v6_bench[p]["annual"] - ref), 8)}
        w0 = {}
        for p in ("high", "balanced"):
            sel0 = ff._build_frontier_selections(d, signal_dates, selected_maps[p], 0.0, p,
                                                 pure=False, factor_col="F_quality")
            fr0, base0 = se.backtest_selections(d, me, sel0, ppy=12, horizon_months=1)
            picks_same = all(set(a) == set(b) for a, b in zip(sel0["picks"], v6_sel[p]["picks"]))
            max_w = max((max(abs(float(a.get(c, 0)) - float(b.get(c, 0))) for c in set(a) | set(b))
                         for a, b in zip(sel0["weights"], v6_sel[p]["weights"])), default=0.0)
            pair = fr0[["signal_date", "net"]].merge(v6_frames[p][["signal_date", "net"]],
                                                     on="signal_date", suffixes=("_0", "_v6"))
            max_net = float(np.max(np.abs(pair["net_0"] - pair["net_v6"]))) if len(pair) else np.nan
            ref = benchmarks[p]["published"]
            w0[p] = {"picks_same_all_48": bool(picks_same), "max_weight_diff": round(float(max_w), 10),
                     "max_abs_net_diff": round(max_net, 10), "zero_cagr": round(float(base0["all"]["cagr"]), 6),
                     "published": round(ref, 6), "abs_diff": round(abs(float(base0["all"]["cagr"]) - ref), 8)}
            if not (picks_same and max_w < 1e-6 and abs(float(base0["all"]["cagr"]) - ref) < 1e-6):
                raise RuntimeError(f"v6 w=0 mismatch {p}: {w0[p]}")
        accounts, comparisons, rows, picks_rows, trade_rows = {}, {}, [], [], []
        for w in (0.10, 0.20):
            for p in ("high", "balanced"):
                key = f"Q{int(round(w * 100)):02d}_{p}"
                sel = ff._build_frontier_selections(d, signal_dates, selected_maps[p], w, p,
                                                    pure=False, factor_col="F_quality")
                fr, base = se.backtest_selections(d, me, sel, ppy=12, horizon_months=1)
                ws = win_stats(fr, ppy=12)
                conc = se._concentration(sel, d)
                dsr = _dsr_versions(fr["net"].to_numpy(dtype=float), se)
                pair = fr[["signal_date", "net"]].merge(v6_frames[p][["signal_date", "net"]],
                                                        on="signal_date", suffixes=("_new", "_v6"))
                diff = (pair["net_new"] - pair["net_v6"]).to_numpy(dtype=float)
                sd = float(np.std(diff, ddof=1)) if len(diff) > 1 else np.nan
                tstat = float(diff.mean() / sd * np.sqrt(len(diff))) if np.isfinite(sd) and sd > 0 else None
                comparisons[key] = {"benchmark": f"v6_monthly_{p}", "periods": int(len(diff)),
                                    "annual_new": round(float(base["all"]["cagr"]), 6),
                                    "annual_benchmark": round(v6_bench[p]["annual"], 6),
                                    "annual_diff_pp": round((float(base["all"]["cagr"]) - v6_bench[p]["annual"]) * 100, 3),
                                    "sharpe_new": round(float(base["all"]["sharpe"]), 4),
                                    "sharpe_benchmark": round(v6_bench[p]["sharpe"], 4),
                                    "sharpe_diff": round(float(base["all"]["sharpe"]) - v6_bench[p]["sharpe"], 4),
                                    "monthly_diff_t": round(tstat, 3) if tstat is not None else None,
                                    "win_rate_vs_v6": round(float((diff > 0).mean()), 4),
                                    "primary": key == "Q10_high", "secondary": key == "Q10_balanced"}
                rows.append({"strategy": key, "kind": "quality_tilt", "weight": w, "profile": p,
                             "annual": round(float(base["all"]["cagr"]), 6),
                             "sharpe": round(float(base["all"]["sharpe"]), 4),
                             "mdd": round(float(base["all"]["mdd"]), 6),
                             "stress2_annual": round(float(base["cost_stress2_all"]["cagr"]), 6),
                             "win_rate": ws.get("win_rate"), "profit_factor": ws.get("profit_factor"),
                             "avg_turnover": base["all"].get("avg_turnover"),
                             "total_cost": base["all"].get("total_cost"),
                             "bank_avg_weight": conc.get("bank_avg_weight"),
                             "financial_avg_weight": conc.get("financial_avg_weight"),
                             "dsr_4": dsr.get("n_trials_4"), "dsr_126": dsr.get("n_trials_126"),
                             "vs_v6_annual_pp": comparisons[key]["annual_diff_pp"]})
                for r in sel.itertuples():
                    picks_rows.append({"strategy": key, "signal_date": str(r.signal_date),
                                       "picks": "|".join(r.picks),
                                       "weights": json.dumps(r.weights, ensure_ascii=False),
                                       "n_picks": len(r.picks)})
                x = fr.copy(); x.insert(0, "strategy", key); trade_rows.append(x)
        for p in ("high", "balanced"):
            x = v6_frames[p].copy(); x.insert(0, "strategy", f"v6_monthly_{p}"); trade_rows.append(x)
            rows.append({"strategy": f"v6_monthly_{p}", "kind": "v6_baseline", "weight": 0.0, "profile": p,
                         "annual": round(v6_bench[p]["annual"], 6), "sharpe": round(v6_bench[p]["sharpe"], 4),
                         "mdd": round(v6_bench[p]["mdd"], 6),
                         "stress2_annual": round(v6_bench[p]["stress2_annual"], 6),
                         "win_rate": v6_bench[p]["win_stats"].get("win_rate"),
                         "profit_factor": v6_bench[p]["win_stats"].get("profit_factor"),
                         "avg_turnover": None, "total_cost": None,
                         "bank_avg_weight": v6_bench[p]["concentration"].get("bank_avg_weight"),
                         "financial_avg_weight": v6_bench[p]["concentration"].get("financial_avg_weight"),
                         "dsr_4": None, "dsr_126": None, "vs_v6_annual_pp": 0.0})
        prim, sec = comparisons["Q10_high"], comparisons["Q10_balanced"]
        study = {
            "schema": "quality_v2_portfolio_study_v1", "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
            "protocol": PROTOCOL,
            "scope": "v6 monthly x top-journal quality/profitability/investment tilt; daily-close research approximation; separate from 50-strategy scorecard; no P4, no promotion",
            "design": {"tilt": "(1-w)*rank(v6_score)+w*rank(F_quality); missing F_quality=0.5; v6 score excluded if missing",
                       "primary": "Q10_high vs v6_monthly_high", "secondary": "Q10_balanced vs v6_monthly_balanced",
                       "weights": [0.10, 0.20], "trial_accounting": {"new_accounts": 4, "new_trials": 4,
                                                                     "conservative_trials": 126,
                                                                     "breakdown": "v6 70 + ML 24 + signal 8+8 + hybrid 6 + frontier 6 + quality 4"},
                       "primary_success_rule": "net CAGR > v6 and Sharpe > v6; no post-hoc weight change"},
            "v6_benchmark_check": benchmarks, "v6_reconstruction_check_w0": w0,
            "v6_benchmarks": {f"v6_monthly_{p}": v6_bench[p] for p in ("high", "balanced")},
            "accounts": {k: {"annual": comparisons[k]["annual_new"], "sharpe": comparisons[k]["sharpe_new"]}
                         for k in comparisons}, "comparisons": comparisons,
            "summary": {"new_accounts": 4, "primary": "Q10_high", "primary_annual": prim["annual_new"],
                        "primary_benchmark_annual": prim["annual_benchmark"],
                        "primary_annual_diff_pp": prim["annual_diff_pp"],
                        "primary_sharpe": prim["sharpe_new"], "primary_benchmark_sharpe": prim["sharpe_benchmark"],
                        "primary_pass": bool(prim["annual_diff_pp"] > 0 and prim["sharpe_diff"] > 0),
                        "secondary_annual_diff_pp": sec["annual_diff_pp"],
                        "secondary_pass": bool(sec["annual_diff_pp"] > 0 and sec["sharpe_diff"] > 0),
                        "no_promotion": True, "p4_full": 0, "in_50_scorecard": False, "whitelist_active": []},
            "caveats": ["daily-close only; no minute P4; no 2027 OOS",
                        "F_quality is an equal-weight pre-registered composite of 7 quality/profitability/investment factors; not optimized",
                        "v6 monthly baseline is 25.14%/19.04% daily-close; minute v6 28.95%/21.33% is separate",
                        "no post-hoc weight/factor changes; no promotion"],
            "elapsed_seconds": round(time.time() - t0, 2),
        }
        PORT_RESULTS.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(PORT_RESULTS, index=False, encoding="utf-8-sig", lineterminator="\n")
        pd.DataFrame(picks_rows).to_csv(PORT_PICKS, index=False, encoding="utf-8-sig", lineterminator="\n")
        pd.concat(trade_rows, ignore_index=True).to_csv(PORT_TRADES, index=False, encoding="utf-8-sig", lineterminator="\n")
        ff._write_json(PORT_JSON, study)
        print(f"[quality-v2-portfolio] Q10_high={prim['annual_new']*100:.2f}% vs v6={prim['annual_benchmark']*100:.2f}% "
              f"diff={prim['annual_diff_pp']:+.2f}pp pass={study['summary']['primary_pass']} elapsed={time.time() - t0:.1f}s", flush=True)
        return 0
    finally:
        ff.v4._load_total_return_index.__defaults__ = old_defaults
        ff.v4._TOTAL_RETURN_INDEX_CACHE.clear()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["audit", "portfolio", "all"], default="all")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    if args.stage in ("audit", "all"):
        run_audit(force=args.force)
    if args.stage in ("portfolio", "all"):
        run_portfolio(force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
