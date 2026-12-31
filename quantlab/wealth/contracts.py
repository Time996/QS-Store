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
    "order_messages": {
        "layer": "F", "path": "data_lake/wealth/order_messages.parquet",
        "columns": ["date", "time", "code", "event_type", "order_id", "participant_id", "price", "volume", "latency_ms"],
        "unit": "time/timestamp; event_type includes new/cancel/trade and failed attempts",
        "desc": "Order-level message data including failed attempts/cancels; required for latency-arbitrage measurement",
    },
    "route_latency": {
        "layer": "F", "path": "data_lake/wealth/route_latency.parquet",
        "columns": ["date", "participant", "route", "venue", "p50_ms", "p90_ms", "p99_ms", "n"],
        "unit": "milliseconds", "desc": "End-to-end latency distribution by participant/route; not just WAN minimum",
    },
    "exchange_access": {
        "layer": "F", "path": "data_lake/wealth/exchange_access.parquet",
        "columns": ["date", "service", "participant", "fee_bps", "latency_floor_ms", "colocation"],
        "unit": "bps / ms / bool", "desc": "Exchange colocation, exclusive gateways, value-added data and fees",
    },
    "retail_execution": {
        "layer": "F", "path": "data_lake/wealth/retail_execution.parquet",
        "columns": ["date", "code", "order_size", "effective_spread_bps", "price_impact_bps", "fill_rate"],
        "unit": "bps / ratio", "desc": "Ordinary-investor execution costs, ideally by account size/order size",
    },
    "reform_events": {
        "layer": "F", "path": "data_lake/wealth/reform_events.parquet",
        "columns": ["date", "event_type", "source", "status", "description"],
        "unit": "date / source / status", "desc": "2024-2026 program-trading and colocation/network reforms; distinguish official vs media",
    },
    "insurance_balance_sheet": {
        "layer": "G", "path": "data_lake/wealth/insurance_balance_sheet.parquet",
        "columns": ["date", "total_assets", "stock_balance", "equity_fund_balance", "bond_balance",
                    "long_term_equity", "bank_deposit", "other"],
        "unit": "CNY; document statistical scope (life+property vs broader)",
        "desc": "Insurance funds allocation; balance changes include price/accounting, not net buying",
    },
    "long_term_capital_flows": {
        "layer": "G", "path": "data_lake/wealth/long_term_capital_flows.parquet",
        "columns": ["date", "institution_type", "equity_holding", "net_purchase", "liability_duration_years",
                    "assessment_period_years", "turnover"],
        "unit": "CNY / years / ratio", "desc": "Long-term institutions: stock, net purchase and patience quality inputs",
    },
    "corporate_payout": {
        "layer": "G", "path": "data_lake/wealth/corporate_payout.parquet",
        "columns": ["date", "dividends", "buybacks", "equity_issuance", "total_market_cap"],
        "unit": "CNY", "desc": "Cash dividends, buybacks, equity issuance and total market cap for net cash return",
    },
    "capital_policy_events": {
        "layer": "G", "path": "data_lake/wealth/capital_policy_events.parquet",
        "columns": ["date", "policy_type", "source", "status", "description"],
        "unit": "date / source / status", "desc": "30% new-premium policy, long-term assessment, solvency/accounting changes; distinguish aim vs implementation",
    },
    "ipo_issuance": {
        "layer": "H", "path": "data_lake/wealth/ipo_issuance.parquet",
        "columns": ["date", "code", "proceeds", "shares", "price", "status"],
        "unit": "CNY / shares / CNY per share",
        "desc": "IPO approvals, listings and proceeds; distinguish approved vs completed and pace",
    },
    "share_reductions": {
        "layer": "H", "path": "data_lake/wealth/share_reductions.parquet",
        "columns": ["date", "code", "holder", "planned_amount", "completed_amount", "method", "status"],
        "unit": "CNY", "desc": "Important-shareholder reduction plans and completed sales; gross vs net labelled",
    },
    "refinancing": {
        "layer": "H", "path": "data_lake/wealth/refinancing.parquet",
        "columns": ["date", "code", "type", "amount", "shares", "price", "status"],
        "unit": "CNY / shares", "desc": "Seasoned equity, placements, rights, convertibles; amounts and timing",
    },
    "share_unlocks": {
        "layer": "H", "path": "data_lake/wealth/share_unlocks.parquet",
        "columns": ["date", "code", "shares", "ratio", "holder_type"],
        "unit": "shares / ratio", "desc": "Lockup expiry schedule; potential supply overhang",
    },
    "reverse_mechanisms": {
        "layer": "H", "path": "data_lake/wealth/reverse_mechanisms.parquet",
        "columns": ["date", "mechanism_type", "code", "balance", "volume", "status"],
        "unit": "CNY / shares / type", "desc": "Separate short-selling/securities-lending from delisting; 'reverse mechanism' is ambiguous",
    },
    "supply_policy_events": {
        "layer": "H", "path": "data_lake/wealth/supply_policy_events.parquet",
        "columns": ["date", "policy_type", "source", "status", "description"],
        "unit": "date / source / status", "desc": "IPO/reduction/refinancing/short-selling policy changes; distinguish official vs media",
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
    for layer in ("B", "C", "D", "F", "G", "H"):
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
                    "industry_coverage": float(r.get("coverage")) if pd.notna(r.get("coverage")) else None,
                    "industry_fallback_share": float(r.get("fallback_share")) if pd.notna(r.get("fallback_share")) else None,
                    "sample_ok": bool(r.get("sample_ok")) if pd.notna(r.get("sample_ok")) else None,
                }
        except Exception:
            latest = None
    b_ready = readiness["by_layer"]["B"]["ready"]
    c_ready = readiness["by_layer"]["C"]["ready"]
    d_ready = readiness["by_layer"]["D"]["ready"]
    f_ready = readiness["by_layer"]["F"]["ready"]
    g_ready = readiness["by_layer"]["G"]["ready"]
    h_ready = readiness["by_layer"]["H"]["ready"]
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
            "industry_method": "static_latest_industry_approx",
            "industry_note": "每只股票取最新可得 PIT 行业（128 类），缺失用 Baostock/证监会快照补；历史分类变更不回溯。逐月覆盖率/补充占比/sample_ok 见 reports/wealth/industry_coverage_month_end.csv。",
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
        "market_fairness": {
            "status": "tools_ready_data_missing" if f_ready == 0 else ("partial" if readiness["by_layer"]["F"]["status"] != "ready" else "ready"),
            "layer": "F",
            "tools": ["fairness.quoted_spread_bps", "fairness.effective_spread_bps", "fairness.price_impact_bps",
                      "fairness.cancel_to_trade_ratio", "fairness.latency_percentiles", "fairness.latency_gap_ms"],
            "inputs_ready": f"{f_ready}/{readiness['by_layer']['F']['total']}",
            "verdict": "2024–2026 程序化交易与 2026 主机托管/广域网调整已有规则/媒体报道；本地无消息级、端到端时延与零售执行数据，无法确认公平性已改善或时延套利占比下降。",
            "alpha_status": "market_quality_policy_only",
        },
        "capital_liquidity": {
            "status": "tools_ready_data_missing" if g_ready == 0 else ("partial" if readiness["by_layer"]["G"]["status"] != "ready" else "ready"),
            "layer": "G",
            "tools": ["capital.long_term_equity_share", "capital.net_buy_to_m2_increment",
                      "capital.net_cash_return", "capital.implied_net_buy"],
            "inputs_ready": f"{g_ready}/{readiness['by_layer']['G']['total']}",
            "verdict": "货币流动性≠资本流动性。保险资金余额/占比只是存量线索：余额增长含价格变动，不等于净买入；长期资金≠耐心资本，需看净买入、负债久期、考核周期、会计与偿付能力。不能用 M2 或险资余额直接推出估值中枢上移。",
            "alpha_status": "macro_capital_structure_only",
        },
        "supply_balance": {
            "status": "tools_ready_data_missing" if h_ready == 0 else ("partial" if readiness["by_layer"]["H"]["status"] != "ready" else "ready"),
            "layer": "H",
            "tools": ["supply.net_equity_supply", "supply.net_supply_ratio", "supply.unlock_overhang", "supply.short_balance_ratio"],
            "inputs_ready": f"{h_ready}/{readiness['by_layer']['H']['total']}",
            "verdict": "IPO、减持、增发/再融资、解禁与反向机制属于供给端约束；'尚未大规模推进'是政策状态，不是永久支撑。2026 年 IPO 募资同比明显增长，需用实际发行/减持/再融资/解禁/融券与政策事件核验，并与 G 层长期资金和 B/C 层回报/制度信用一起看。",
            "alpha_status": "supply_demand_policy_only",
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
