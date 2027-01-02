"""Accrual signal enhancements: TTM, annual, per-share and sales-scaled.

Pre-registered in ``docs/accrual信号增强_预注册.md``.  Same-sample exploratory;
no promotion, no change to v6/691/50.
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

PROTOCOL = "docs/accrual信号增强_预注册.md"
CURATED = LAKE / "curated"
OUT_JSON = REPORTS / "accrual_enhance_study.json"
OUT_AUDIT = REPORTS / "accrual_enhance_audit.csv"
OUT_IC = REPORTS / "accrual_enhance_monthly_ic.csv"
OUT_COVERAGE = REPORTS / "accrual_enhance_coverage.csv"
OUT_NOVELTY = REPORTS / "accrual_enhance_novelty.csv"
OUT_TOP = REPORTS / "accrual_enhance_top_matches.csv"
PORT_JSON = REPORTS / "accrual_enhance_portfolio_study.json"
PORT_RESULTS = REPORTS / "accrual_enhance_portfolio_results.csv"
PORT_PICKS = REPORTS / "accrual_enhance_portfolio_picks.csv"
PORT_TRADES = REPORTS / "accrual_enhance_portfolio_trades.csv"

META = [
    {"name": "accruals_ttm", "group": "应计增强", "label": "TTM 总资产应计",
     "literature": "Sloan (1996); 12-month accrual quality",
     "formula": "(sum last 4 single-quarter net_profit - sum last 4 single-quarter ocf) / total_assets",
     "expected_sign": -1},
    {"name": "accruals_annual", "group": "应计增强", "label": "年度总资产应计(平均资产)",
     "literature": "Sloan (1996) annual accrual anomaly",
     "formula": "(annual net_profit - annual ocf) / average(total_assets_t, total_assets_{t-4q})",
     "expected_sign": -1},
    {"name": "accruals_ps", "group": "应计增强", "label": "每股应计/账面价值",
     "literature": "per-share accrual proxy; avoids cash-flow notice lag",
     "formula": "(eps - ocf_ps) / bps; same performance report", "expected_sign": -1},
    {"name": "accruals_sales", "group": "应计增强", "label": "应计/营业收入",
     "literature": "revenue-scaled accrual robustness (not Sloan asset-scaled)",
     "formula": "(net_profit - ocf_cum) / revenue", "expected_sign": -1},
]
NAMES = [m["name"] for m in META]
EXPECTED = {m["name"]: m["expected_sign"] for m in META}


def _norm(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df["report_date"] = pd.to_datetime(df["report_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    df["effective_date"] = pd.to_datetime(df["effective_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    return df


def _max_date(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    out = pd.to_datetime(df[cols[0]], errors="coerce")
    for c in cols[1:]:
        out = out.combine(pd.to_datetime(df[c], errors="coerce"), max)
    return out.dt.strftime("%Y-%m-%d")


def _period_end(ts: pd.Series, shift: int = 0) -> pd.Series:
    p = pd.PeriodIndex(pd.to_datetime(ts), freq="Q") + shift
    return pd.Series(p.to_timestamp(how="end").normalize().strftime("%Y-%m-%d"), index=ts.index)


def load_tables() -> dict[str, pd.DataFrame]:
    fund = _norm(pd.read_parquet(
        CURATED / "fundamentals_pit.parquet",
        columns=["code6", "report_date", "effective_date", "net_profit", "revenue",
                 "eps", "ocf_ps", "bps"]))
    bal = _norm(pd.read_parquet(
        CURATED / "balance_pit.parquet",
        columns=["code6", "report_date", "effective_date", "total_assets"]))
    cash = _norm(pd.read_parquet(
        CURATED / "cashflow_pit.parquet",
        columns=["code6", "report_date", "effective_date", "ocf_cum"]))
    ytd = fund[["code6", "report_date", "effective_date", "net_profit"]].merge(
        cash[["code6", "report_date", "effective_date", "ocf_cum"]],
        on=["code6", "report_date"], how="inner", suffixes=("_yj", "_cf"))
    ytd["eff"] = _max_date(ytd, ["effective_date_yj", "effective_date_cf"])
    ytd = ytd.dropna(subset=["report_date", "eff"])
    ytd["report_date"] = pd.to_datetime(ytd["report_date"]).dt.strftime("%Y-%m-%d")

    # Per-share accrual (performance report only, timely).
    ps = fund[["code6", "report_date", "effective_date", "eps", "ocf_ps", "bps"]].copy()
    ps["value"] = np.where(ps["bps"] > 0, (ps["eps"] - ps["ocf_ps"]) / ps["bps"], np.nan)
    accruals_ps = ps[["code6", "report_date", "effective_date", "value"]].dropna(
        subset=["effective_date", "value"]).rename(columns={"effective_date": "effective_date"})

    # Sales-scaled accruals.
    m = ytd.merge(fund[["code6", "report_date", "revenue"]], on=["code6", "report_date"], how="left")
    m["value"] = np.where(m["revenue"] > 0, (m["net_profit"] - m["ocf_cum"]) / m["revenue"], np.nan)
    sales = m[["code6", "report_date", "eff", "value"]].dropna(subset=["eff", "value"]).rename(
        columns={"eff": "effective_date"})

    # Annual accruals with average total assets.
    annual = ytd[ytd["report_date"].str.endswith("12-31")].copy()
    b = bal[["code6", "report_date", "effective_date", "total_assets"]].copy()
    b_prev = b.copy()
    b_prev["next_date"] = _period_end(b_prev["report_date"], 4)
    b_prev = b_prev.rename(columns={"effective_date": "eff_bs_prev", "total_assets": "assets_prev"})
    annual = annual.merge(b[["code6", "report_date", "effective_date", "total_assets"]],
                           on=["code6", "report_date"], how="left")
    annual = annual.merge(b_prev[["code6", "next_date", "eff_bs_prev", "assets_prev"]],
                          left_on=["code6", "report_date"], right_on=["code6", "next_date"], how="left")
    annual["eff"] = _max_date(annual, ["eff", "effective_date", "eff_bs_prev"])
    annual["avg_assets"] = (annual["total_assets"] + annual["assets_prev"]) / 2.0
    annual["value"] = np.where(annual["avg_assets"] > 0,
                               (annual["net_profit"] - annual["ocf_cum"]) / annual["avg_assets"], np.nan)
    accruals_annual = annual[["code6", "report_date", "eff", "value"]].dropna(
        subset=["eff", "value"]).rename(columns={"eff": "effective_date"})

    # TTM accruals: quarterly flows = YTD differences; sum last 4 consecutive quarters.
    ytd["p_end"] = _period_end(ytd["report_date"], 0)
    prev = ytd[["code6", "p_end", "net_profit", "ocf_cum", "eff"]].copy()
    prev["next_p"] = _period_end(prev["p_end"], 1)
    prev = prev.rename(columns={"net_profit": "np_prev", "ocf_cum": "ocf_prev", "eff": "eff_prev"})
    q = ytd.merge(prev[["code6", "next_p", "np_prev", "ocf_prev", "eff_prev"]],
                  left_on=["code6", "p_end"], right_on=["code6", "next_p"], how="left")
    is_q1 = q["report_date"].str.endswith("03-31")
    q["flow_np"] = np.where(is_q1, q["net_profit"], q["net_profit"] - q["np_prev"])
    q["flow_ocf"] = np.where(is_q1, q["ocf_cum"], q["ocf_cum"] - q["ocf_prev"])
    q["eff_flow"] = np.where(is_q1, q["eff"], _max_date(q, ["eff", "eff_prev"]))
    q["p_end"] = pd.to_datetime(q["p_end"])
    flows = q[["code6", "p_end", "flow_np", "flow_ocf", "eff_flow"]].dropna(
        subset=["flow_np", "flow_ocf", "eff_flow"]).copy()
    flows["p_end"] = flows["p_end"].dt.strftime("%Y-%m-%d")
    # Build f0..f3 by period-end matching.
    base = flows[["code6", "p_end", "flow_np", "flow_ocf", "eff_flow"]].copy()
    merged = base.copy()
    for k in range(1, 4):
        f = flows.copy()
        f["p_end"] = _period_end(f["p_end"], k)
        f = f.rename(columns={"flow_np": f"np{k}", "flow_ocf": f"ocf{k}", "eff_flow": f"eff{k}"})
        merged = merged.merge(f, on=["code6", "p_end"], how="left")
    required = ["flow_np", "flow_ocf"] + [f"np{k}" for k in range(1, 4)] + [f"ocf{k}" for k in range(1, 4)]
    merged["ttm_np"] = merged[required[:1] + [f"np{k}" for k in range(1, 4)]].sum(axis=1, min_count=4)
    merged["ttm_ocf"] = merged[required[1:2] + [f"ocf{k}" for k in range(1, 4)]].sum(axis=1, min_count=4)
    merged["ttm_eff"] = _max_date(merged, ["eff_flow"] + [f"eff{k}" for k in range(1, 4)])
    ttm = merged.merge(b[["code6", "report_date", "effective_date", "total_assets"]],
                       left_on=["code6", "p_end"], right_on=["code6", "report_date"], how="left")
    ttm["value"] = np.where(ttm["total_assets"] > 0,
                            (ttm["ttm_np"] - ttm["ttm_ocf"]) / ttm["total_assets"], np.nan)
    ttm["effective"] = _max_date(ttm, ["ttm_eff", "effective_date"])
    ttm_out = ttm[["code6", "p_end", "effective", "value"]].dropna(
        subset=["effective", "value"]).rename(columns={"p_end": "report_date", "effective": "effective_date"})
    return {"accruals_ttm": ttm_out, "accruals_annual": accruals_annual,
            "accruals_ps": accruals_ps, "accruals_sales": sales}


def load_codes() -> tuple[list[str], dict[str, str]]:
    import duckdb
    path = LAKE / "curated" / "daily_bars.parquet"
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


def build_panel(tables: dict[str, pd.DataFrame], dates: list[str], codes: list[str],
                mapping: dict[str, str]) -> pd.DataFrame:
    base = pd.DataFrame({"code": codes, "code6": [mapping[c] for c in codes]})
    parts = []
    for t in dates:
        day = base.copy()
        for name in NAMES:
            day = day.merge(_asof(tables[name], t).rename(columns={"value": name}), on="code6", how="left")
        day.insert(0, "date", t)
        parts.append(day[["date", "code", *NAMES]])
    return pd.concat(parts, ignore_index=True).sort_values(["date", "code"]).reset_index(drop=True)


def _truncation(tables: dict[str, pd.DataFrame], dates: list[str], codes: list[str],
                mapping: dict[str, str], cutoff: str = "2023-06-30") -> dict:
    full = build_panel(tables, dates, codes, mapping)
    tr = build_panel({k: v[v["effective_date"] <= cutoff] for k, v in tables.items()},
                     [d for d in dates if d <= cutoff], codes, mapping)
    common = full[full["date"] <= cutoff].merge(tr, on=["date", "code"], how="outer",
                                                suffixes=("_full", "_tr"), indicator=True)
    md, nm = 0.0, 0
    for c in NAMES:
        x = common[f"{c}_full"].to_numpy(dtype=float)
        y = common[f"{c}_tr"].to_numpy(dtype=float)
        nm += int((np.isnan(x) != np.isnan(y)).sum())
        both = np.isfinite(x) & np.isfinite(y)
        if both.any():
            md = max(md, float(np.max(np.abs(x[both] - y[both]))))
    if not (md <= 1e-8 and nm == 0 and (common["_merge"] == "both").all()):
        raise RuntimeError(f"truncation mismatch {md} {nm}")
    return {"cutoff": cutoff, "rows_compared": int(len(common)), "max_abs_diff": md,
            "nan_mismatch": nm, "allclose_1e-8": True}


def _meta_post(records: list[dict]) -> None:
    meta = {m["name"]: m for m in META}
    for r in records:
        m = meta[r["factor"]]
        r.update({"group": m["group"], "label": m["label"], "formula": m["formula"],
                  "literature": m["literature"]})


def run_audit(force: bool = False) -> int:
    t0 = time.time()
    d = ff._load_repair_panel()
    dates = sorted(d["date"].unique())
    codes, mapping = load_codes()
    tables = load_tables()
    panel = build_panel(tables, dates, codes, mapping)
    d = d.merge(panel, on=["date", "code"], how="left", validate="one_to_one")
    months = ff.audit._months(d)
    nov = ff._novelty_scan(d, months, NAMES)
    nov_map = {n: {"summary": nov[n]["summary"]} for n in NAMES}
    base, top30_names = ff._top30_controls()
    extra30 = ff._load_named_factors(d, top30_names)
    proj_base = ff._projection(d, months)
    proj_ext = ff._projection(d, months, extra=extra30)
    rec, ic = ff._eval_columns(d, NAMES, EXPECTED, months, proj_base, proj_ext, nov_map)
    _meta_post(rec)
    trunc = _truncation(tables, dates, codes, mapping)
    audit = pd.DataFrame(rec)
    audit.to_csv(OUT_AUDIT, index=False, encoding="utf-8-sig", lineterminator="\n")
    ic.to_csv(OUT_IC, index=False, encoding="utf-8-sig", lineterminator="\n")
    audit[["factor", "coverage_full", "coverage_early", "coverage_late", "n_full",
           "mean_ic_full", "t_full", "q_full", "rating"]].to_csv(
        OUT_COVERAGE, index=False, encoding="utf-8-sig", lineterminator="\n")
    corr_rows, top_rows = [], []
    for n in NAMES:
        for p in nov[n]["pairs"]:
            corr_rows.append({"factor": n, **p})
        for rank, p in enumerate(nov[n]["pairs"][:5], start=1):
            top_rows.append({"factor": n, "rank": rank, **p})
    pd.DataFrame(corr_rows).to_csv(OUT_NOVELTY, index=False, encoding="utf-8-sig", lineterminator="\n")
    pd.DataFrame(top_rows).to_csv(OUT_TOP, index=False, encoding="utf-8-sig", lineterminator="\n")
    counts = {k: sum(1 for r in rec if r["rating"] == k) for k in ("A", "B", "C", "D")}
    study = {
        "schema": "accrual_enhance_study_v1", "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "protocol": PROTOCOL, "scope": "accrual signal enhancement; separate research layer; no change to v6/691/50/whitelist; same-sample exploratory",
        "factor_meta": META,
        "data_quality": {"n_eligible_rows": int(len(d)), "n_months": int(len(months)),
                         "sample_start": str(d["date"].min()), "sample_end": str(d["date"].max()),
                         "truncation": trunc},
        "summary": {"n_factors": len(rec), "rating_counts": counts,
                    "A_factors": [r["factor"] for r in rec if r["rating"] == "A"],
                    "B_factors": [r["factor"] for r in rec if r["rating"] == "B"],
                    "C_factors": [r["factor"] for r in rec if r["rating"] == "C"],
                    "D_factors": [r["factor"] for r in rec if r["rating"] == "D"],
                    "g1_pass_count": sum(1 for r in rec if r["g1_pass"]),
                    "g2a_pass_count": sum(1 for r in rec if r["g2a_pass"]),
                    "g2b_pass_count": sum(1 for r in rec if r["g2b_pass"]),
                    "novelty_pass_count": sum(1 for r in rec if r["novelty_pass"]),
                    "sign_confirmed_count": sum(1 for r in rec if r["sign_confirmed"]),
                    "no_promotion": True, "p4_full": 0, "whitelist_active": [],
                    "factor_count_unchanged": 691, "strategy_count_unchanged": 50},
        "factor_scorecard": rec, "novelty": {n: nov[n]["summary"] for n in NAMES},
        "caveats": ["accrual enhancements are alternative accounting constructions; all sample-in",
                    "TTM/annual use cashflow notice dates, which can be restatement dates; effective dates may be late",
                    "accruals_ps is per-share accrual/book equity, not Sloan total-asset accrual",
                    "accruals_sales uses revenue denominator; not standard Sloan and weak for banks",
                    "same-sample exploratory; no OOS, no P4, no promotion"],
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    ff._write_json(OUT_JSON, study)
    print(f"[accrual-enhance] A={counts['A']} B={counts['B']} C={counts['C']} D={counts['D']} "
          f"truncation={trunc['allclose_1e-8']} elapsed={time.time() - t0:.1f}s", flush=True)
    return 0


def _dsr(net: np.ndarray) -> dict:
    from . import signal_enhance as se
    out = {}
    for label, n in (("n_trials_4", 4), ("n_trials_134", 134)):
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
    dates = sorted(d["date"].unique())
    codes = sorted(d["code"].unique())
    mapping = {c: c.split(".")[-1].zfill(6) for c in codes}
    panel = build_panel(load_tables(), dates, codes, mapping)
    d = d.merge(panel, on=["date", "code"], how="left", validate="one_to_one")
    signal_dates = se._signals(me, "monthly")
    old = ff.v4._load_total_return_index.__defaults__
    ff.v4._load_total_return_index.__defaults__ = (se.REPAIR_PANEL, "2022-12-01")
    ff.v4._TOTAL_RETURN_INDEX_CACHE.clear()
    try:
        v6_sel = se.selections_from_v6_csv(se.V6_REPAIRED_SELECTIONS, cycle="monthly")
        published = json.loads(se.V6_REPAIRED_JSON.read_text(encoding="utf-8"))
        fr, base = se.backtest_selections(d, me, v6_sel["high"], ppy=12, horizon_months=1)
        v6 = {"annual": float(base["all"]["cagr"]), "sharpe": float(base["all"]["sharpe"]),
              "mdd": float(base["all"]["mdd"]), "stress2": float(base["cost_stress2_all"]["cagr"]),
              "win": win_stats(fr, ppy=12)}
        maps = ff._v6_selected_profile(se, "high")
        ref = float(published["variants"]["monthly_high"]["all"]["cagr"])
        w0 = {}
        for col in NAMES:
            sel0 = ff._build_frontier_selections(d, signal_dates, maps, 0.0, "high", factor_col=col)
            f0, b0 = se.backtest_selections(d, me, sel0, ppy=12, horizon_months=1)
            same = all(set(a) == set(b) for a, b in zip(sel0["picks"], v6_sel["high"]["picks"]))
            mw = max((max(abs(float(a.get(c, 0)) - float(b.get(c, 0))) for c in set(a) | set(b))
                      for a, b in zip(sel0["weights"], v6_sel["high"]["weights"])), default=0.0)
            w0[col] = {"picks_same_all_48": bool(same), "max_weight_diff": round(float(mw), 10),
                       "zero_cagr": round(float(b0["all"]["cagr"]), 6), "published": round(ref, 6),
                       "abs_diff": round(abs(float(b0["all"]["cagr"]) - ref), 8)}
            if not (same and mw < 1e-6 and abs(float(b0["all"]["cagr"]) - ref) < 1e-6):
                raise RuntimeError(f"w0 mismatch {col}: {w0[col]}")
        rows, comps, picks_rows, trade_rows = [], {}, [], []
        for col in NAMES:
            key = {"accruals_ttm": "TTM10_high", "accruals_annual": "Annual10_high",
                   "accruals_ps": "PS10_high", "accruals_sales": "Sales10_high"}[col]
            sel = ff._build_frontier_selections(d, signal_dates, maps, 0.10, "high", factor_col=col)
            f, b = se.backtest_selections(d, me, sel, ppy=12, horizon_months=1)
            ws = win_stats(f, ppy=12)
            pair = f[["signal_date", "net"]].merge(fr[["signal_date", "net"]], on="signal_date",
                                                   suffixes=("_new", "_v6"))
            diff = (pair["net_new"] - pair["net_v6"]).to_numpy(dtype=float)
            sd = float(np.std(diff, ddof=1)) if len(diff) > 1 else np.nan
            tstat = float(diff.mean() / sd * np.sqrt(len(diff))) if np.isfinite(sd) and sd > 0 else None
            conc = se._concentration(sel, d)
            comps[key] = {"annual_new": round(float(b["all"]["cagr"]), 6),
                          "annual_benchmark": round(v6["annual"], 6),
                          "annual_diff_pp": round((float(b["all"]["cagr"]) - v6["annual"]) * 100, 3),
                          "sharpe_new": round(float(b["all"]["sharpe"]), 4),
                          "sharpe_benchmark": round(v6["sharpe"], 4),
                          "sharpe_diff": round(float(b["all"]["sharpe"]) - v6["sharpe"], 4),
                          "monthly_diff_t": round(tstat, 3) if tstat is not None else None,
                          "win_rate_vs_v6": round(float((diff > 0).mean()), 4),
                          "primary": col == "accruals_ttm", "secondary": col == "accruals_annual"}
            dsr = _dsr(f["net"].to_numpy(dtype=float))
            rows.append({"strategy": key, "kind": "accrual_enhance_tilt", "weight": 0.10,
                         "annual": round(float(b["all"]["cagr"]), 6),
                         "sharpe": round(float(b["all"]["sharpe"]), 4),
                         "mdd": round(float(b["all"]["mdd"]), 6),
                         "stress2_annual": round(float(b["cost_stress2_all"]["cagr"]), 6),
                         "win_rate": ws.get("win_rate"), "profit_factor": ws.get("profit_factor"),
                         "avg_turnover": b["all"].get("avg_turnover"),
                         "total_cost": b["all"].get("total_cost"),
                         "bank_avg_weight": conc.get("bank_avg_weight"),
                         "financial_avg_weight": conc.get("financial_avg_weight"),
                         "dsr_4": dsr.get("n_trials_4"), "dsr_134": dsr.get("n_trials_134"),
                         "vs_v6_annual_pp": comps[key]["annual_diff_pp"]})
            for r in sel.itertuples():
                picks_rows.append({"strategy": key, "signal_date": str(r.signal_date),
                                   "picks": "|".join(r.picks),
                                   "weights": json.dumps(r.weights, ensure_ascii=False),
                                   "n_picks": len(r.picks)})
            x = f.copy(); x.insert(0, "strategy", key); trade_rows.append(x)
        x = fr.copy(); x.insert(0, "strategy", "v6_monthly_high"); trade_rows.append(x)
        rows.append({"strategy": "v6_monthly_high", "kind": "v6_baseline", "weight": 0.0,
                     "annual": round(v6["annual"], 6), "sharpe": round(v6["sharpe"], 4),
                     "mdd": round(v6["mdd"], 6), "stress2_annual": round(v6["stress2"], 6),
                     "win_rate": v6["win"].get("win_rate"), "profit_factor": v6["win"].get("profit_factor"),
                     "avg_turnover": None, "total_cost": None, "bank_avg_weight": None,
                     "financial_avg_weight": None, "dsr_4": None, "dsr_134": None,
                     "vs_v6_annual_pp": 0.0})
        prim, sec = comps["TTM10_high"], comps["Annual10_high"]
        study = {"schema": "accrual_enhance_portfolio_study_v1",
                 "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"), "protocol": PROTOCOL,
                 "scope": "v6 monthly high + 10% accrual enhancement tilt; same-sample exploratory; no promotion",
                 "design": {"profile": "high", "weight": 0.10,
                            "primary": "TTM10_high vs v6_monthly_high",
                            "secondary": "Annual10_high vs v6_monthly_high",
                            "accounts": ["TTM10_high", "Annual10_high", "PS10_high", "Sales10_high"],
                            "trial_accounting": {"new_accounts": 4, "new_trials": 4, "conservative_trials": 134}},
                 "v6_benchmarks": {"v6_monthly_high": v6}, "v6_reconstruction_check_w0": w0,
                 "comparisons": comps,
                 "summary": {"primary": "TTM10_high", "primary_annual": prim["annual_new"],
                             "primary_benchmark": prim["annual_benchmark"],
                             "primary_annual_diff_pp": prim["annual_diff_pp"],
                             "primary_sharpe": prim["sharpe_new"],
                             "primary_benchmark_sharpe": prim["sharpe_benchmark"],
                             "primary_pass": bool(prim["annual_diff_pp"] > 0 and prim["sharpe_diff"] > 0),
                             "secondary": "Annual10_high", "secondary_annual_diff_pp": sec["annual_diff_pp"],
                             "secondary_pass": bool(sec["annual_diff_pp"] > 0 and sec["sharpe_diff"] > 0),
                             "exploratory_same_sample": True, "no_promotion": True, "p4_full": 0,
                             "in_50_scorecard": False, "whitelist_active": []},
                 "caveats": ["same-sample exploratory; no OOS, no P4, no promotion",
                             "TTM/annual cashflow notice dates may be restatements; PIT can be late",
                             "accruals_ps/sales are alternative proxies, not Sloan total-asset accrual",
                             "only high profile and w=10%; no balanced/w=20% to avoid post-hoc search"],
                 "elapsed_seconds": round(time.time() - t0, 2)}
        PORT_RESULTS.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(PORT_RESULTS, index=False, encoding="utf-8-sig", lineterminator="\n")
        pd.DataFrame(picks_rows).to_csv(PORT_PICKS, index=False, encoding="utf-8-sig", lineterminator="\n")
        pd.concat(trade_rows, ignore_index=True).to_csv(PORT_TRADES, index=False, encoding="utf-8-sig", lineterminator="\n")
        ff._write_json(PORT_JSON, study)
        print(f"[accrual-enhance-portfolio] TTM10_high={prim['annual_new']*100:.2f}% vs v6={prim['annual_benchmark']*100:.2f}% "
              f"diff={prim['annual_diff_pp']:+.2f}pp pass={study['summary']['primary_pass']} "
              f"Annual={sec['annual_new']*100:.2f}% diff={sec['annual_diff_pp']:+.2f}pp "
              f"elapsed={time.time() - t0:.1f}s", flush=True)
        return 0
    finally:
        ff.v4._load_total_return_index.__defaults__ = old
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
