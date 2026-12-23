from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

import pandas as pd
from jinja2 import Environment, FileSystemLoader

from .config import load_settings
from .db import connect
from .fullmarket import FM_FACTOR_META
from .reference_strategy import load_pit_fundamentals
from .scoring import FACTOR_META
from .utils import now_iso, to_native, write_json
from .alpha101 import compute_alpha101_library
from .alpha158 import compute_alpha158_library
from .classic_factors import compute_classic_library


FAMILY_LABELS = {
    "quality": "基本面质量",
    "valuation": "估值性价比",
    "trend": "趋势动量",
    "flow": "资金情绪",
    "risk": "风险质量",
    "macro": "宏观环境",
}

DIRECTION = {
    "pe_ttm": -1, "pb": -1, "ps_ttm": -1,
    "vol_60": -1, "downside_dev_60": -1, "max_drawdown_120": -1,
}

FACTOR_DOCS: dict[str, dict[str, str]] = {
    "roe_annualized": {
        "formula": "最近公告期加权ROE × 4 / 报告季度数(q=1..4)",
        "meaning": "股东资本回报率；单季年化仅作横截面近似",
        "data": "最新财报(加权ROE、报告期)；公告日对齐",
    },
    "net_profit_yoy": {
        "formula": "最新报告期累计归母净利润同比增速(%)",
        "meaning": "盈利增长；高增可能来自低基数/周期高点",
        "data": "最新财报(归母净利润同比)", 
    },
    "revenue_yoy": {
        "formula": "最新报告期累计营业收入同比增速(%)",
        "meaning": "收入增长；与利润增速配合看增长质量",
        "data": "最新财报(营收同比)",
    },
    "gross_margin": {
        "formula": "最新报告期累计销售毛利率(%)",
        "meaning": "产品定价权/成本优势；金融类公司常缺失",
        "data": "最新财报(毛利率)",
    },
    "ocf_to_profit_ttm": {
        "formula": "最近四个季度经营现金流净额 ÷ 归母净利润(TTM)；净利≤0不计算",
        "meaning": "利润的现金含量（核心观察项）",
        "data": "最近四期财报(经营现金流、归母净利润)",
    },
    "ocf_to_profit_ytd": {
        "formula": "最新报告期每股经营现金流 ÷ 基本每股收益(YTD)；EPS≤0不计算",
        "meaning": "全市场评分用的当季累计现金含量（与TTM口径不同）",
        "data": "最新财报(每股经营现金流、基本EPS)",
    },
    "pe_ttm": {
        "formula": "核心：当前PE(TTM)在自身近1260交易日的分位(越低越便宜/得分越高)；全市场：当日行业中性横截面分位(反向；PE≤0记0)",
        "meaning": "相对估值/便宜程度；不同池不可直接比较",
        "data": "核心估值表 / 全市场当日估值快照",
    },
    "pb": {
        "formula": "核心：当前PB(MRQ)在自身近1260交易日的分位；全市场：当日行业中性横截面分位(反向；≤0记0)",
        "meaning": "市净率相对估值；适合重资产/金融，但对轻资产不完整",
        "data": "核心估值表 / 全市场当日估值快照",
    },
    "ps_ttm": {
        "formula": "核心：当前PS(TTM)在自身近1260交易日的分位；全市场：当日行业中性横截面分位(反向；≤0记0)",
        "meaning": "市销率相对估值；亏损公司也可用",
        "data": "核心估值表 / 全市场当日估值快照",
    },
    "ret_20": {
        "formula": "总收益价格指数20个交易日涨跌幅(%)",
        "meaning": "短期动量/反转；在核心池与全市场候选池内分别排名",
        "data": "总收益价格指数(未复权价+公司行动+分红再投)",
    },
    "ret_60": {
        "formula": "总收益价格指数60个交易日涨跌幅(%)",
        "meaning": "中期动量",
        "data": "总收益价格指数",
    },
    "ret_120": {
        "formula": "总收益价格指数120个交易日涨跌幅(%)",
        "meaning": "中长期动量",
        "data": "总收益价格指数",
    },
    "ma200_gap": {
        "formula": "总收益价格指数 ÷ 200日移动平均 − 1",
        "meaning": "长期趋势位置",
        "data": "总收益价格指数",
    },
    "amount_20d": {
        "formula": "近20交易日日均成交额（亿元）",
        "meaning": "流动性/资金关注；也用于准入门槛",
        "data": "成交额（核心实际值缓存 / 候选回退估算）",
    },
    "volume_ratio_5_60": {
        "formula": "近5日均量 ÷ 近60日均量",
        "meaning": "短期量能相对放大",
        "data": "成交量",
    },
    "amount_change_5_20": {
        "formula": "近5日均成交额 ÷ 近20日均成交额 − 1",
        "meaning": "资金关注度变化",
        "data": "成交额",
    },
    "obv_pressure_20": {
        "formula": "近20日带符号成交量之和 ÷ 20日总成交量（约[-1,1]）",
        "meaning": "量价方向能量(OBV变体)，不是真实主力资金",
        "data": "收盘价、成交量",
    },
    "shares_chg_5d": {
        "formula": "最新ETF份额 ÷ 5交易日前份额 − 1；异常跳变(>100%)作缺失",
        "meaning": "ETF份额短期申赎/资金流代理（仅核心ETF）",
        "data": "交易所ETF份额",
    },
    "shares_chg_20d": {
        "formula": "最新ETF份额 ÷ 20交易日前份额 − 1；异常跳变作缺失",
        "meaning": "ETF份额中期资金流代理（仅核心ETF）",
        "data": "交易所ETF份额",
    },
    "vol_60": {
        "formula": "60日年化波动率 = 日收益标准差 × √252",
        "meaning": "波动风险（反向）",
        "data": "总收益价格指数",
    },
    "downside_dev_60": {
        "formula": "60日下行波动率 = 仅负收益均方根 × √252",
        "meaning": "下行风险（反向）",
        "data": "总收益价格指数",
    },
    "max_drawdown_120": {
        "formula": "近120交易日窗口内最大峰谷回撤幅度（正值）",
        "meaning": "尾部回撤风险（反向）",
        "data": "总收益价格指数",
    },
    "regime_score": {
        "formula": "沪深300趋势30% + 60日动量25% + 观察池60日均线宽度25% + 波动率安全20%",
        "meaning": "核心市场环境0–100分；全市场宏观维度同日同分",
        "data": "沪深300、观察池价格与宽度",
    },
}


def _core_factor_weights(core_cfg: dict[str, Any]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = defaultdict(dict)
    dims = core_cfg["dimensions"]
    for atype in ("stock", "etf"):
        for dim, dim_w in core_cfg["asset_types"][atype]["weights"].items():
            for factor, spec in dims[dim]["factors"].items():
                out[factor][atype] = round(float(dim_w) * float(spec["weight"]) * 100.0, 2)
    return out


def _fm_factor_weights(fm_cfg: dict[str, Any]) -> dict[str, dict[str, float]]:
    sc = fm_cfg["scoring"]
    out: dict[str, dict[str, float]] = defaultdict(dict)
    for atype in ("stock", "etf"):
        dim_w = sc["stock_weights" if atype == "stock" else "etf_weights"]
        for factor, fw in sc.get("quality_factors", {}).items():
            if "quality" in dim_w and atype == "stock":
                out[factor][atype] = round(float(dim_w["quality"]) * float(fw) * 100.0, 2)
        for factor, fw in sc.get("valuation_factors", {}).items():
            if "valuation" in dim_w and atype == "stock":
                out[factor][atype] = round(float(dim_w["valuation"]) * float(fw) * 100.0, 2)
        for key in ("trend_factors", "flow_stock_factors", "flow_etf_factors", "risk_factors"):
            if key == "flow_stock_factors" and atype != "stock":
                continue
            if key == "flow_etf_factors" and atype != "etf":
                continue
            dim = {"trend_factors": "trend", "flow_stock_factors": "flow", "flow_etf_factors": "flow", "risk_factors": "risk"}[key]
            for factor, fw in sc.get(key, {}).items():
                out[factor][atype] = round(float(dim_w.get(dim, 0.0)) * float(fw) * 100.0, 2)
        out["regime_score"][atype] = round(float(dim_w.get("macro", 0.0)) * 100.0, 2)
    return out


def _load_core_factor_ic(report_data: dict[str, Any]) -> tuple[dict[tuple[str, str], dict[str, Any]], list[dict[str, Any]]]:
    ic = report_data.get("factor_ic", {})
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for row in ic.get("factor_rows", []):
        key = (str(row.get("factor")), str(row.get("asset_type")))
        out[key] = {
            "mean_ic": row.get("mean_ic"),
            "ic_ir": row.get("ic_ir"),
            "t_stat": row.get("t_stat"),
            "positive_ratio": row.get("positive_ratio"),
            "n_obs": row.get("n_obs"),
            "avg_names": row.get("avg_names"),
        }
    dim_rows = list(ic.get("rows", []))
    return out, dim_rows


def _load_core_factor_coverage(root: Path) -> dict[tuple[str, str], dict[str, Any]]:
    path = root / "reports" / "factors_latest.csv"
    out: dict[tuple[str, str], dict[str, Any]] = {}
    if not path.exists():
        return out
    df = pd.read_csv(path)
    if df.empty:
        return out
    for (factor, asset_type), grp in df.groupby(["factor", "asset_type"]):
        raw = pd.to_numeric(grp["raw_value"], errors="coerce")
        out[(str(factor), str(asset_type))] = {
            "n": int(len(grp)),
            "coverage_pct": round(float(raw.notna().mean() * 100.0), 1),
            "median_raw": round(float(raw.median()), 4) if raw.notna().any() else None,
        }
    return out


def build_library(
    root: str | Path | None = None,
    *,
    as_of: str = "2026-12-21",
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    settings = load_settings(root)
    paths = settings["paths"]
    repo = paths.root
    reports = paths.reports_dir
    strategy_cfg = json.loads((repo / "config" / "strategy.json").read_text(encoding="utf-8"))
    fm_cfg = json.loads((repo / "config" / "fullmarket.json").read_text(encoding="utf-8"))
    report_data = json.loads((reports / "report_data.json").read_text(encoding="utf-8"))
    fm_summary = json.loads((reports / "full_market_summary.json").read_text(encoding="utf-8"))
    ref_analysis = json.loads((reports / "reference_analysis.json").read_text(encoding="utf-8"))
    ref_strategy_path = reports / "reference_strategy.json"
    ref_strategy = (
        json.loads(ref_strategy_path.read_text(encoding="utf-8"))
        if ref_strategy_path.exists()
        else None
    )
    ref_pit = load_pit_fundamentals(root)
    core_w = _core_factor_weights(strategy_cfg["scoring"])
    fm_w = _fm_factor_weights(fm_cfg)
    ic_map, dim_ic_rows = _load_core_factor_ic(report_data)
    cov_map = _load_core_factor_coverage(repo)
    literature = json.loads((repo / "config" / "factor_literature.json").read_text(encoding="utf-8"))
    family_literature = {
        "quality": ["ff1993", "ff2015", "novymarx2013", "sloan1996"],
        "valuation": ["ff1992", "ff1993", "ff2015", "asness2013"],
        "trend": ["jt1993", "carhart1997", "asness2013", "jegadeesh1990"],
        "flow": ["amihud2002", "datar1998"],
        "risk": ["ang2006", "bali2011", "frazzini2014"],
        "macro": ["harvey2016"],
        "formulaic": ["kakushadze2016", "harvey2016", "mclean2016"],
        "alpha158": ["qlib2020", "gu2020", "harvey2016"],
    }

    # Reference strategy uses PIT versions of these five fundamental fields.
    reference_role = {
        "revenue_yoy": "PIT GQ门槛 + 成长分(0.5)",
        "net_profit_yoy": "PIT GQ门槛 + 成长分(0.5)",
        "roe_annualized": "PIT GQ门槛 + 质量分(0.5×1/3)",
        "gross_margin": "PIT GQ门槛 + 质量分(0.5×1/3)",
        "ocf_to_profit_ytd": "质量分(0.5×1/3)；OCF/利润<0.6仅观察，不是准入门槛",
    }
    family_of = {
        "quality": ["roe_annualized", "net_profit_yoy", "revenue_yoy", "gross_margin", "ocf_to_profit_ttm", "ocf_to_profit_ytd"],
        "valuation": ["pe_ttm", "pb", "ps_ttm"],
        "trend": ["ret_20", "ret_60", "ret_120", "ma200_gap"],
        "flow": ["amount_20d", "volume_ratio_5_60", "amount_change_5_20", "obv_pressure_20", "shares_chg_5d", "shares_chg_20d"],
        "risk": ["vol_60", "downside_dev_60", "max_drawdown_120"],
        "macro": ["regime_score"],
    }
    factor_family = {f: fam for fam, fs in family_of.items() for f in fs}
    ordered_ids = [f for fam in family_of.values() for f in fam if f in set(FACTOR_META) | set(FM_FACTOR_META)]
    all_factor_ids = list(dict.fromkeys(ordered_ids + list(FACTOR_META) + list(FM_FACTOR_META)))
    factors: list[dict[str, Any]] = []
    for idx, fid in enumerate(all_factor_ids):
        meta = FM_FACTOR_META.get(fid) or FACTOR_META.get(fid) or {}
        fam = factor_family.get(fid, "other")
        docs = FACTOR_DOCS.get(fid, {})
        cw = core_w.get(fid, {})
        fw = fm_w.get(fid, {})
        stock_ic = ic_map.get((fid, "stock"))
        etf_ic = ic_map.get((fid, "etf"))
        core_cov_s = cov_map.get((fid, "stock"))
        core_cov_e = cov_map.get((fid, "etf"))
        factors.append(
            {
                "id": fid,
                "code": f"F{101 + idx}",
                "label": meta.get("label", fid),
                "family": fam,
                "family_label": FAMILY_LABELS.get(fam, "其他"),
                "direction": -1 if DIRECTION.get(fid, 1) < 0 else 1,
                "direction_label": "反向（越低越好）" if DIRECTION.get(fid, 1) < 0 else "正向（越高越好）",
                "kind": {
                    "pe_ttm": "time_series（核心）/ 行业中性横截面（全市场）",
                    "pb": "time_series（核心）/ 行业中性横截面（全市场）",
                    "ps_ttm": "time_series（核心）/ 行业中性横截面（全市场）",
                    "regime_score": "市场级宏观变量",
                    "shares_chg_5d": "ETF专属",
                    "shares_chg_20d": "ETF专属",
                }.get(fid, "横截面 / 候选池内再排名"),
                "formula": docs.get("formula", meta.get("hint", "")),
                "meaning": docs.get("meaning", ""),
                "data_fields": docs.get("data", ""),
                "hint": meta.get("hint", ""),
                "fmt": meta.get("fmt", ""),
                "core_stock_pct": cw.get("stock", 0.0),
                "core_etf_pct": cw.get("etf", 0.0),
                "fullmarket_stock_pct": fw.get("stock", 0.0),
                "fullmarket_etf_pct": fw.get("etf", 0.0),
                "in_core_stock": cw.get("stock", 0) > 0,
                "in_core_etf": cw.get("etf", 0) > 0,
                "in_fullmarket_stock": fw.get("stock", 0) > 0,
                "in_fullmarket_etf": fw.get("etf", 0) > 0,
                "reference_role": reference_role.get(fid, ""),
                "literature_ids": family_literature.get(fam, []),
                "status": "已启用（核心评分/全市场扫描；参考策略PIT口径另列）" if (
                    cw.get("stock", 0) + cw.get("etf", 0) + fw.get("stock", 0) + fw.get("etf", 0) > 0
                ) else "候选",
                "ic_stock": stock_ic,
                "ic_etf": etf_ic,
                "core_coverage_stock": core_cov_s,
                "core_coverage_etf": core_cov_e,
            }
        )
    alpha_payload = compute_alpha101_library(repo, as_of=as_of, use_cache=True, log=log)
    alpha_factors = alpha_payload.get("factors", [])
    alpha_factors = [{**x, "literature_ids": x.get("literature_ids") or family_literature["formulaic"]} for x in alpha_factors]
    factors.extend(alpha_factors)
    alpha158_payload = compute_alpha158_library(repo, as_of=as_of, use_cache=True, log=log)
    alpha158_factors = alpha158_payload.get("factors", [])
    alpha158_factors = [{**x, "literature_ids": x.get("literature_ids") or family_literature["alpha158"]} for x in alpha158_factors]
    factors.extend(alpha158_factors)
    classic_payload = compute_classic_library(repo, as_of=as_of, use_cache=True, log=log)
    classic_factors = classic_payload.get("factors", [])
    factors.extend(classic_factors)
    # Sort: family order, then pool weight descending
    fam_order = {k: i for i, k in enumerate(FAMILY_LABELS)}
    fam_order.update({"alpha158": 6, "classic": 7, "formulaic": 8})
    factors.sort(
        key=lambda x: (
            fam_order.get(x["family"], 9),
            0 if x["family"] in ("alpha158", "formulaic", "classic") else -(x["core_stock_pct"] + x["core_etf_pct"] + x["fullmarket_stock_pct"] + x["fullmarket_etf_pct"]),
            x.get("code", "") if x["family"] in ("alpha158", "formulaic", "classic") else x["label"],
        )
    )
    families = []
    for fam, label in FAMILY_LABELS.items():
        ids = [x["id"] for x in factors if x["family"] == fam]
        if not ids:
            continue
        families.append(
            {
                "key": fam,
                "label": label,
                "n": len(ids),
                "factors": ids,
                "literature_ids": family_literature.get(fam, []),
                "description": {
                    "quality": "盈利、成长、毛利率与现金含量；核心用TTM现金含量，全市场用YTD。",
                    "valuation": "PE/PB/PS相对便宜程度；核心用自身历史分位，全市场用行业中性横截面分位。",
                    "trend": "总收益价格指数的多周期动量与长期均线位置。",
                    "flow": "成交额、量比、OBV与ETF份额变化；不是真实主力/北向资金。",
                    "risk": "波动率、下行波动与120日最大回撤；越高越稳健得分越高（反向因子）。",
                    "macro": "市场环境0–100分；宏观维度作为共同项，不区分个股。",
                }[fam],
            }
        )
    if alpha158_factors:
        families.append(
            {
                "key": "alpha158",
                "label": "Qlib Alpha158（量价特征集）",
                "n": len(alpha158_factors),
                "factors": [x["id"] for x in alpha158_factors],
                "literature_ids": family_literature["alpha158"],
                "description": "Microsoft Qlib Alpha158 的158个公开量价特征（9 K线+4价格结构+29算子×5窗口）；本地近似复现，方向中性、仅IC诊断、未进入评分权重。",
            }
        )
    if classic_factors:
        classic_lit = sorted({lid for x in classic_factors for lid in (x.get("literature_ids") or [])})
        families.append(
            {
                "key": "classic",
                "label": "文献经典因子（可解释扩展）",
                "n": len(classic_factors),
                "factors": [x["id"] for x in classic_factors],
                "literature_ids": classic_lit,
                "description": "来自Fama-French、Jegadeesh-Titman、Carhart、Sloan、Novy-Marx、Amihud、Ang、Bali、Frazzini-Pedersen、Datar等文献的简化实现：动量/反转/MAX/Beta/IVOL/Amihud/规模/EP/BP/SP/应计/净利率/OCF率/负债率/股息率/换手；仅IC诊断，未入评分。",
            }
        )
    if alpha_factors:
        families.append(
            {
                "key": "formulaic",
                "label": "公式化Alpha（101系列）",
                "n": len(alpha_factors),
                "factors": [x["id"] for x in alpha_factors],
                "literature_ids": family_literature["formulaic"],
                "description": "WorldQuant 101 Formulaic Alphas 的22个公开公式子集，本地近似复现：总收益调整OHLC、vwap≈成交额/成交量、adv20=20日均量；未做行业/市值中性化与decay_linear。仅IC诊断，尚未接入评分权重。",
            }
        )

    # ---- strategy catalog ----
    strategies: list[dict[str, Any]] = []
    core_strats = report_data.get("strategies", {})
    core_meta = strategy_cfg["backtest"]["strategies"]
    for key in ("etf_rotation", "stock_multifactor"):
        s = core_strats[key]
        cfg = core_meta[key]
        m = s["metrics"]["full"]
        oo = s["metrics"].get("out_of_sample", {})
        latest_names = [h["name"] for h in report_data.get("model_portfolios", {}).get(key, {}).get("holdings", [])]
        strategies.append(
            {
                "id": key,
                "name": s["label"],
                "type": "核心回测策略",
                "status": "已回测（核心56观察池）",
                "asset_type": cfg["asset_type"],
                "universe": "核心观察池（27只个股 / 29只ETF）" if cfg["asset_type"] == "stock" else "核心ETF观察池（29只）",
                "frequency": "周频信号（周五收盘），下一交易日收盘执行",
                "selection": f"综合分≥{cfg['min_score']:.0f}，取前{cfg['top_n']}名；等权，单只上限{cfg['max_weight']*100:.0f}%；×市场环境仓位系数",
                "weighting": "等权，单只上限",
                "risk_control": "市场环境评分决定风险预算；单只上限；现金不计息",
                "backtest": {
                    "period": f"{s['equity'][0]['date']} ~ {s['equity'][-1]['date']}",
                    "total_return": m.get("total_return"),
                    "cagr": m.get("cagr"),
                    "max_drawdown": m.get("max_drawdown"),
                    "sharpe": m.get("sharpe"),
                    "annual_turnover": m.get("annual_turnover"),
                    "out_of_sample_total_return": oo.get("total_return"),
                },
                "current_holdings": latest_names,
                "files": ["reports/report_data.json", "reports/研究日报.xlsx", "reports/backtest_summary.csv", f"reports/backtest_{key}_equity.csv"],
                "notes": "核心固定观察池存在事后选择/幸存者偏差；回测不使用未来数据，但样本外不是预注册前瞻验证。",
            }
        )
    # fullmarket scan (not a backtested strategy)
    f = fm_summary
    funnel = f["funnel"]
    strategies.append(
        {
            "id": "fullmarket_scan",
            "name": "全市场扫描（分层漏斗）",
            "type": "筛选器（非回测策略）",
            "status": "快照扫描；无全市场历史回测/IC",
            "asset_type": "stock+etf",
            "universe": f"全A股 {funnel['stock']['total']} + 全市场ETF {funnel['etf']['total']}（深度候选 {funnel['stock']['deep_selected']} + {funnel['etf']['deep_selected']}）",
            "frequency": "按日快照同步；非实时（实时在 realtime.html）",
            "selection": "硬过滤(ST/上市/停牌/成交额) → 股票质量+估值行业中性初筛(Top120∪核心池)/ETF成交额Top80∪核心池 → 历史校验 → 最终评分",
            "weighting": f"股票 质量{fm_cfg['scoring']['stock_weights']['quality']:.0%}/估值{fm_cfg['scoring']['stock_weights']['valuation']:.0%}/趋势{fm_cfg['scoring']['stock_weights']['trend']:.0%}/资金{fm_cfg['scoring']['stock_weights']['flow']:.0%}/风险{fm_cfg['scoring']['stock_weights']['risk']:.0%}/宏观{fm_cfg['scoring']['stock_weights']['macro']:.0%}；ETF 趋势40/资金25/风险20/宏观15",
            "risk_control": "仅研究排序；无组合/仓位/回测；存在漏斗选择偏差、质量/估值与趋势/资金/风险参照系混用等已披露局限",
            "backtest": None,
            "current_holdings": [x["name"] for x in f["stocks"][:5]] + [x["name"] for x in f["etfs"][:5]],
            "files": ["reports/full_market.html", "reports/full_market_summary.json", "reports/全市场扫描.xlsx"],
            "notes": "Top榜不是全市场综合分排名：深度评分仅覆盖226只候选。",
        }
    )
    if ref_strategy:
        rs = ref_strategy
        sm = rs["metrics"]["strategy"]
        strategies.append(
            {
                "id": "reference_strategy",
                "name": rs["meta"]["title"],
                "type": "研究回测策略（参考池）",
                "status": "已回测（85只参考池；存在选择偏差）",
                "asset_type": "stock",
                "universe": "一舟轻渡_两个组合历史/当前出现过的85只A股（非全市场）",
                "frequency": "月末最后交易日信号，下一交易日收盘执行",
                "selection": "PIT高增长高质量（营收≥15%、净利≥20%、ROE年化≥15%、毛利率≥20%）+20日日均成交额≥5000万 → 成长质量分前10、同行业≤3只",
                "weighting": "基准约10%/只、单只≤12%、同行业最多3只；持有带90–110%，上沿外减至基准、下沿外补至基准；近20日涨>20%不追高；不再GQ/跌出Top10退出",
                "risk_control": "成本：佣金2.5bp+滑点5bp（买卖）+印花税5bp（卖）；现金0收益；不做杠杆/做空；无自动下单",
                "backtest": {
                    "period": f"{rs['equity'][0]['date']} ~ {rs['equity'][-1]['date']}",
                    "total_return": sm.get("total_return"),
                    "cagr": sm.get("cagr"),
                    "max_drawdown": sm.get("max_drawdown"),
                    "sharpe": sm.get("sharpe"),
                    "annual_turnover": sm.get("annual_turnover"),
                    "beta": sm.get("beta"),
                    "alpha": sm.get("alpha"),
                },
                "current_holdings": [x["name"] for x in rs["current_signal"]["selected"]],
                "files": ["reports/reference_strategy.html", "reports/reference_strategy.json", "reports/reference_strategy_holdings.csv", "reports/reference_strategy_trades.csv"],
                "notes": "参考池选择偏差、仅约1.8年、AI/科技强市、最大回撤约−46%、Beta约1.93；不是全市场策略，不构成投资建议。",
            }
        )
    # reference PIT analysis as a research method (not a live strategy)
    strategies.append(
        {
            "id": "reference_pit_adjustment",
            "name": "参考组合 PIT 调仓复盘",
            "type": "研究方法 / 规则来源",
            "status": "描述性分析；非独立交易策略",
            "asset_type": "stock",
            "universe": "两个雪球参考组合历史/当前持仓（85只）",
            "frequency": "逐笔调仓事件 + 月度权重快照",
            "selection": "按公告日早于调仓日的最近一期财报分类为GQ/growth_only/quality_only/neither；|Δ目标权重|≥1pp为有意义调仓",
            "weighting": "不直接产生买卖信号；用于提炼“小回撤加仓、涨多减仓、财报降级复核”规则",
            "risk_control": "样本短、重叠、描述性；不证明因果。",
            "backtest": None,
            "current_holdings": [],
            "files": ["docs/历史调仓系统分析.md", "reports/reference_adjustment_analysis.json", "reports/reference_adjustment_trades.csv"],
            "notes": "该复盘结论已系统化为 reference_strategy；不是实盘策略。",
        }
    )
    # sort strategies by type order
    strategies.sort(key=lambda x: {"核心回测策略": 0, "筛选器（非回测策略）": 1, "研究回测策略（参考池）": 2, "研究方法 / 规则来源": 3}.get(x["type"], 9))

    # IC dimension summary (not factor-level) for reference.
    dim_ic = [
        {
            "asset_type": r.get("asset_type"),
            "label": r.get("label"),
            "mean_ic": r.get("mean_ic"),
            "ic_ir": r.get("ic_ir"),
            "t_stat": r.get("t_stat"),
            "n_obs": r.get("n_obs"),
        }
        for r in dim_ic_rows
    ]
    payload = to_native(
        {
            "meta": {
                "title": "因子库与策略库",
                "subtitle": "可复用的因子/维度/策略注册表 · 权重来自当前配置 · IC来自核心56观察池最新诊断",
                "as_of": as_of,
                "generated_at": now_iso(),
                "n_factors": len(factors),
                "n_builtin_factors": len(all_factor_ids),
                "n_formulaic_factors": len(alpha_factors),
                "n_alpha158_factors": len(alpha158_factors),
                "n_classic_factors": len(classic_factors),
                "n_families": len(families),
                "n_strategies": len(strategies),
                "n_literature": len(literature),
                "alpha101_meta": alpha_payload.get("meta", {}),
                "alpha158_meta": alpha158_payload.get("meta", {}),
                "classic_meta": classic_payload.get("meta", {}),
                "ic_window": {
                    "frequency": report_data.get("factor_ic", {}).get("frequency"),
                    "start": report_data.get("factor_ic", {}).get("start"),
                    "end": report_data.get("factor_ic", {}).get("end"),
                    "horizon_days": report_data.get("factor_ic", {}).get("horizon_days"),
                    "notes": "因子IC仅核心56观察池、周频；统计上大多接近0；不是因子有效性保证。Alpha101与Alpha158用同一窗口（约304周）；全市场候选/参考策略未计算IC。",
                },
                "disclaimer": "因子库描述的是当前配置与实现，不等于因子有效或可盈利；历史IC/回测不构成未来收益保证。Alpha101/Alpha158仅为开源方法/公开论文公式的本地近似复现、未接入评分权重；未做多重检验/样本外验证。文献记录为研究线索，不代表已复现其结论。",
            },
            "families": families,
            "factors": factors,
            "strategies": strategies,
            "literature": literature,
            "dimension_ic": dim_ic,
            "how_to_use": [
                "按 family 筛选因子族（质量/估值/趋势/资金/风险/宏观/Qlib Alpha158/公式化Alpha/文献经典），查看方向、公式、核心与全市场权重。",
                "core_*_pct 是核心56观察池中该因子在综合分里的权重贡献（维度权重×因子权重）；fullmarket_*_pct 是全市场扫描的权重。两套权重口径不同，不可直接比较。",
                "ic_stock/ic_etf 是核心观察池的周频未来5日Rank IC均值；|t|<2 表示统计上不显著；没有全市场IC。",
                "Qlib Alpha158（Q158-001–Q158-158）是公开量价特征集：方向中性、仅IC诊断、未入评分；与Qlib原实现存在复权/样本/预处理差异。",
                "公式化Alpha（WQ001–WQ101，22个）来自 WorldQuant 101 Formulaic Alphas 公开公式子集；IC为本地近似实现的首轮诊断，未进入任何评分权重；stock/ETF IC方向相反时尤其不要直接使用。",
                "文献记录（literature）给出经典论文/开源项目、核心结论、与本库因子的映射和局限；可用 literature_ids 从因子/因子族跳到文献。",
                "文献经典因子（LIT-01–LIT-16）为简化实现：价格/风险/流动性覆盖核心56，PIT财务/估值覆盖27只个股；仅IC诊断，未入评分。",
                "strategy 库列出当前已有回测策略与筛选器；要复现请运行对应 CLI 命令（见 README）。",
                "新增因子需同时改评分实现、元数据、权重配置与测试；本库目前是只读注册表，不是任意拖拽组合因子平台。",
            ],
            "research_gaps": [
                "尚未接入：分析师预期/一致预期、业绩预告、新闻舆情、北向资金、龙虎榜、融资融券、股东户数、股权质押、ESG等数据。",
                "尚未复现：Alpha191（GTJA）、Alpha360（Qlib原始窗口特征）、Fama-French SMB/HML/RMW/CMA组合、BAB、Sloan应计、Bali MAX日收益、Amihud非流动性等独立多空回测。",
                "当前仅单因子IC（核心56池、周频5日、约304周）；未做行业/市值中性化、多重检验校正、IC衰减/换手/成本后检验、样本外与滚动验证。",
            ],
            "pit_factors_note": "参考策略使用点时点(PIT)财报版本：公告日严格早于信号日；季度ROE=WEIGHTAVG_ROE×4/q；因子定义与核心/全市场口径不同，属于独立研究框架。",
        }
    )
    write_json(reports / "library.json", payload)
    factor_rows_csv = []
    for x in factors:
        factor_rows_csv.append(
            {
                "id": x["id"], "code": x.get("code"), "label": x["label"], "family": x["family"], "family_label": x["family_label"],
                "status": x.get("status"), "source": x.get("source", ""),
                "literature_ids": "、".join(x.get("literature_ids") or []),
                "direction": x["direction"], "kind": x["kind"], "formula": x["formula"], "meaning": x["meaning"],
                "core_stock_pct": x["core_stock_pct"], "core_etf_pct": x["core_etf_pct"],
                "fullmarket_stock_pct": x["fullmarket_stock_pct"], "fullmarket_etf_pct": x["fullmarket_etf_pct"],
                "reference_role": x["reference_role"],
                "ic_stock_mean": (x["ic_stock"] or {}).get("mean_ic"), "ic_etf_mean": (x["ic_etf"] or {}).get("mean_ic"),
                "ic_stock_ir": (x["ic_stock"] or {}).get("ic_ir"), "ic_etf_ir": (x["ic_etf"] or {}).get("ic_ir"),
                "ic_stock_t": (x["ic_stock"] or {}).get("t_stat"), "ic_etf_t": (x["ic_etf"] or {}).get("t_stat"),
                "ic_n_obs": (x["ic_stock"] or x["ic_etf"] or {}).get("n_obs"),
                "core_coverage_stock_pct": (x.get("core_coverage_stock") or {}).get("coverage_pct"),
                "core_coverage_etf_pct": (x.get("core_coverage_etf") or {}).get("coverage_pct"),
            }
        )
    pd.DataFrame(factor_rows_csv).to_csv(reports / "factor_library.csv", index=False, encoding="utf-8-sig")
    strategy_rows_csv = []
    for s in strategies:
        bt = s.get("backtest") or {}
        strategy_rows_csv.append(
            {
                "id": s["id"], "name": s["name"], "type": s["type"], "status": s["status"],
                "asset_type": s["asset_type"], "universe": s["universe"], "frequency": s["frequency"],
                "selection": s["selection"], "weighting": s["weighting"], "risk_control": s["risk_control"],
                "period": bt.get("period"), "total_return": bt.get("total_return"), "cagr": bt.get("cagr"),
                "max_drawdown": bt.get("max_drawdown"), "sharpe": bt.get("sharpe"),
                "annual_turnover": bt.get("annual_turnover"),
                "current_holdings": "、".join(s.get("current_holdings") or []),
                "files": "; ".join(s.get("files") or []), "notes": s.get("notes", ""),
            }
        )
    pd.DataFrame(strategy_rows_csv).to_csv(reports / "strategy_library.csv", index=False, encoding="utf-8-sig")
    log(f"[library] 因子 {len(factors)} 个（{len(families)} 族）；策略/筛选器 {len(strategies)} 个")
    return payload


def print_library_summary(payload: dict[str, Any]) -> None:
    print("=" * 78)
    print(payload["meta"]["title"])
    print("=" * 78)
    print(
        f"因子 {payload['meta']['n_factors']} 个 / {payload['meta']['n_families']} 族 / "
        f"文献 {payload['meta'].get('n_literature', 0)} 条；策略/筛选器 {payload['meta']['n_strategies']} 个"
    )
    for fam in payload["families"]:
        shown = fam["factors"][:8]
        tail = " …" if fam["n"] > len(shown) else ""
        print(f"  {fam['label']}（{fam['n']}）：{'、'.join(shown)}{tail}")
    print("策略：")
    for s in payload["strategies"]:
        print(f"  - {s['name']}｜{s['type']}｜{s['status']}")
    print("=" * 78)


def render_library(payload: dict[str, Any], root: str | Path | None = None) -> Path:
    settings = load_settings(root)
    paths = settings["paths"]
    template_path = paths.templates_dir / "library.html.j2"
    if not template_path.exists():
        raise FileNotFoundError(f"缺少因子库模板：{template_path}")
    env = Environment(loader=FileSystemLoader(str(paths.templates_dir)), autoescape=True)
    template = env.get_template("library.html.j2")
    report_json = json.dumps(
        payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("</", "<\\/")
    html = template.render(report_json=report_json)
    output = paths.reports_dir / "library.html"
    output.write_text(html, encoding="utf-8")
    return output
