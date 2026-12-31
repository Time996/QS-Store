"""Data contracts and readiness for the wealth / institutional evaluation layer.

The local data lake intentionally contains no invented risk-free, A-H, account
or enforcement series.  Inputs are dropped into ``data_lake/wealth/`` when
available and are checked against these contracts; until then the dependent
layer reports "data missing" rather than a fabricated number.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import ROOT


WEALTH_INPUTS = {
    "risk_free_10y": {
        "layer": "B", "path": "data_lake/wealth/cn10y.parquet",
        "columns": ["date", "yield_10y"], "unit": "decimal yield (0.025 = 2.5%)",
        "desc": "China 10Y government bond yield, month-end or daily",
    },
    "equity_total_return": {
        "layer": "B", "path": "data_lake/wealth/equity_total_return.parquet",
        "columns": ["date", "index", "total_return"], "unit": "simple return in decimal",
        "desc": "Broad-market total-return series including dividends",
    },
    "csi300_earnings": {
        "layer": "B", "path": "data_lake/wealth/csi300_earnings.parquet",
        "columns": ["date", "earnings_ttm", "market_cap", "payout", "growth_expectation"], "unit": "CNY / decimal",
        "desc": "PIT-safe aggregate TTM earnings and valuation inputs; use original announcement dates",
    },
    "ah_pairs": {
        "layer": "B", "path": "data_lake/wealth/ah_pairs.parquet",
        "columns": ["date", "code", "industry", "a_price", "h_price", "cny_per_hkd", "a_shares", "h_shares"],
        "unit": "A in CNY, H in HKD, FX CNY/HKD",
        "desc": "Same-company A-H pairs for institutional/segmentation proxy; controls still required",
    },
    "cn_us_matched": {
        "layer": "B", "path": "data_lake/wealth/cn_us_matched.parquet",
        "columns": ["date", "industry", "country", "pe", "pb", "roe", "growth"],
        "unit": "multiple / decimal", "desc": "Industry-matched China-US valuation panel; not a clean institutional measure",
    },
    "enforcement_events": {
        "layer": "B", "path": "data_lake/wealth/enforcement_events.parquet",
        "columns": ["date", "code", "event_type", "amount", "status"],
        "unit": "date / amount", "desc": "De facto enforcement, compensation, litigation, delisting events",
    },
    "fund_flows": {
        "layer": "C", "path": "data_lake/wealth/fund_flows.parquet",
        "columns": ["date", "fund", "contribution", "nav"],
        "unit": "contribution negative = investor pays in; nav per unit",
        "desc": "Fund/ETF investor cash flows for MWR versus TWR",
    },
    "account_returns": {
        "layer": "C", "path": "data_lake/wealth/account_returns.parquet",
        "columns": ["date", "account_id", "return"],
        "unit": "simple return in decimal; anonymised accounts",
        "desc": "Account-level return distribution (median, profit ratio); not inferable from prices",
    },
    "etf_flows": {
        "layer": "D", "path": "data_lake/wealth/etf_flows.parquet",
        "columns": ["date", "code", "shares", "nav", "flow"],
        "unit": "shares / CNY", "desc": "Broad-based ETF shares, flows and holders for policy/event analysis",
    },
    "m2": {
        "layer": "D", "path": "data_lake/wealth/m2.parquet",
        "columns": ["date", "m2"],
        "unit": "CNY (or index level, documented)", "desc": "M2 / social financing and resident asset data",
    },
}


def _parquet_columns(path: Path) -> list[str]:
    try:
        import pyarrow.parquet as pq
        return list(pq.ParquetFile(path).schema_arrow.names)
    except Exception:
        import pandas as pd
        return list(pd.read_parquet(path).columns)


def data_readiness(root: Path = ROOT, inputs: dict | None = None) -> dict:
    """Check whether expected input files exist and match their column contracts."""
    inputs = WEALTH_INPUTS if inputs is None else inputs
    rows = []
    for key, spec in inputs.items():
        path = Path(root) / spec["path"]
        row = {"key": key, "layer": spec["layer"], "path": spec["path"], "desc": spec["desc"],
               "required": list(spec["columns"]), "exists": path.exists(), "status": "missing", "missing_columns": []}
        if path.exists():
            if path.stat().st_size == 0:
                row["status"] = "empty"
            else:
                try:
                    cols = _parquet_columns(path)
                    miss = [c for c in spec["columns"] if c not in cols]
                    row["missing_columns"] = miss
                    row["status"] = "ready" if not miss else "schema_mismatch"
                except Exception as e:
                    row["status"] = "unreadable"
                    row["error"] = str(e)[:160]
        rows.append(row)
    by_layer = {}
    for layer in ("B", "C", "D"):
        part = [r for r in rows if r["layer"] == layer]
        ready = [r for r in part if r["status"] == "ready"]
        by_layer[layer] = {"ready": len(ready), "total": len(part),
                           "status": "ready" if part and len(ready) == len(part) else ("partial" if ready else "missing")}
    return {"schema": "wealth_inputs_v1", "root": str(Path(root)), "inputs": rows, "by_layer": by_layer,
            "ready": all(r["status"] == "ready" for r in rows)}


def layer_status(root: Path = ROOT) -> dict:
    """Status of the four wealth layers; generated for the dashboard / JSON."""
    root = Path(root)
    readiness = data_readiness(root)
    monthly_path = root / "reports" / "wealth" / "industry_concentration_monthly.csv"
    latest = None
    if monthly_path.exists():
        try:
            import pandas as pd
            m = pd.read_csv(monthly_path, dtype={"ym": str, "date": str})
            if len(m):
                r = m.iloc[-1]
                latest = {
                    "ym": str(r.get("ym")), "date": str(r.get("date")),
                    "hhi_mcap": float(r.get("hhi_mcap")), "hhi_mcap_state": str(r.get("hhi_mcap_state")),
                    "hhi_mcap_pct36": float(r.get("hhi_mcap_pct36")),
                    "hhi_amt20": float(r.get("hhi_amt20")), "hhi_amt20_state": str(r.get("hhi_amt20_state")),
                    "hhi_amt20_pct36": float(r.get("hhi_amt20_pct36")),
                }
        except Exception:
            latest = None
    b_ready = readiness["by_layer"]["B"]["ready"]
    c_ready = readiness["by_layer"]["C"]["ready"]
    d_ready = readiness["by_layer"]["D"]["ready"]
    return {
        "schema": "wealth_layer_status_v1",
        "asof": latest.get("date") if latest else None,
        "market_structure": {
            "status": "implemented", "layer": "A",
            "tools": ["industry.collect", "industry.concentration_monthly", "industry.amount_hhi20",
                      "industry.add_concentration_state", "industry.leadership_metrics", "industry.breadth_metrics",
                      "context.attach_context", "indicator_eval.build_indicator_eval"],
            "report": "reports/wealth/INDUSTRY_CONCENTRATION.md", "dashboard": "wealth.html",
            "latest": latest,
        },
        "erp_institutional": {
            "status": "tools_ready_data_missing" if b_ready == 0 else ("partial" if readiness["by_layer"]["B"]["status"] != "ready" else "ready"),
            "layer": "B", "tools": ["erp.stock_bond_spread", "erp.spread_bridge", "erp.ey_bridge", "institutional.a_h_premium"],
            "inputs_ready": f"{b_ready}/{readiness['by_layer']['B']['total']}",
            "verdict": "制度改革在推进；制度性风险溢价持续下降尚未获证实；2026 年股债利差走阔（外部观察，未入库）。",
            "alpha_status": "valuation_or_regime_candidate_only_after_gates",
        },
        "investor_returns": {
            "status": "tools_ready_data_missing" if c_ready == 0 else ("partial" if readiness["by_layer"]["C"]["status"] != "ready" else "ready"),
            "layer": "C", "tools": ["investor.money_weighted_return", "investor.time_weighted_return",
                                     "investor.behavior_gap", "investor.return_distribution"],
            "inputs_ready": f"{c_ready}/{readiness['by_layer']['C']['total']}",
            "alpha_status": "outcome_evaluation_only",
        },
        "macro_policy": {
            "status": "design_only" if d_ready == 0 else ("partial" if readiness["by_layer"]["D"]["status"] != "ready" else "ready"),
            "layer": "D", "tools": [], "inputs_ready": f"{d_ready}/{readiness['by_layer']['D']['total']}",
            "alpha_status": "macro_event_policy_only",
        },
        "readiness": readiness,
        "governance": {
            "alpha_layer": False, "factor_whitelist_allowed": False, "production_changed": False,
            "whitelist_note": "财富/制度风险层只做评价、监测与制度研究；不进入 alpha 候选或生产白名单。",
        },
    }


def write_status(root: Path = ROOT) -> Path:
    out = Path(root) / "reports" / "wealth" / "layer_status.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(layer_status(root), ensure_ascii=False, indent=2), encoding="utf-8")
    return out
