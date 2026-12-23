from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path
from typing import Any

import pandas as pd
from jinja2 import Environment, FileSystemLoader

from . import __version__
from .backtest import run_backtest
from .config import load_settings
from .db import connect
from .diagnostics import compute_factor_ic
from .excel_report import build_excel_report
from .health import build_data_health
from .scoring import FACTOR_META, FactorModel, load_market_frames
from .utils import now_iso, pct_text, to_native, write_json


META_KEYS_FOR_MD = [
    "total_return",
    "cagr",
    "ann_vol",
    "sharpe",
    "sortino",
    "max_drawdown",
    "calmar",
    "alpha",
    "beta",
    "information_ratio",
    "annual_turnover",
]


def _sanitized_settings(settings: dict[str, Any]) -> dict[str, Any]:
    return {
        "universe": settings["universe"],
        "strategy": settings["strategy"],
    }


def _build_methodology(
    settings: dict[str, Any], backtest_cfg: dict[str, Any]
) -> dict[str, Any]:
    strategy = settings["strategy"]
    scoring = strategy["scoring"]
    regime_cfg = strategy["regime"]
    type_rows: list[dict[str, Any]] = []
    for asset_type, type_spec in scoring["asset_types"].items():
        dims: list[dict[str, Any]] = []
        for dim, dim_weight in type_spec["weights"].items():
            dim_spec = scoring["dimensions"][dim]
            factors = []
            for factor, fspec in dim_spec["factors"].items():
                factors.append(
                    {
                        "name": factor,
                        "label": FACTOR_META.get(factor, {}).get("label", factor),
                        "weight": float(fspec["weight"]),
                        "direction": int(fspec.get("direction", 1)),
                        "kind": fspec.get("kind", "cross_section"),
                        "hint": FACTOR_META.get(factor, {}).get("hint", ""),
                    }
                )
            dims.append(
                {
                    "key": dim,
                    "label": dim_spec["label"],
                    "weight": float(dim_weight),
                    "factors": factors,
                }
            )
        type_rows.append(
            {
                "asset_type": asset_type,
                "label": type_spec["label"],
                "weight": float(sum(type_spec["weights"].values())),
                "dimensions": dims,
            }
        )
    return {
        "intro": (
            "平台将多维证据压缩成可解释的 0–100 分：先计算每个原始因子并做"
            "方向一致的横截面或时间序列打分，再按维度与资产类型权重合成综合分。"
            "分数只表达在当前观察池内的相对位置，不是预期收益预测。"
        ),
        "data_sources": [
            {
                "name": "本地 ETF 研究库",
                "detail": "复用 A股ETF研究/etf-market.sqlite 中的 ETF 日线回退数据与历史份额（亿份）。",
            },
            {
                "name": "东方财富公开接口",
                "detail": "数据中心：业绩报表、资产负债表、现金流量表、历史估值；push2his：可用时提供未复权原始日线（含除权日调整涨跌幅、实际成交额）与指数日线。",
            },
            {
                "name": "腾讯行情备用源",
                "detail": "仅使用腾讯未复权原始价与成交量（加算前复权序列已知失真、不采用）；成交额优先沿用已缓存的东方财富实际值，其余按收盘价×成交量×100估算。",
            },
            {
                "name": "新浪财经复权事件",
                "detail": "东方财富行情不可用时，与腾讯原始价配套：个股取 qfq.js 的乘数前复权因子，ETF 取 hfq.js 的份额折算因子 s 与累计现金分红 u，合成总收益价格指数和日涨跌幅。",
            },
            {
                "name": "沪深交易所 ETF 份额",
                "detail": "上交所、深交所公开披露接口；每次同步刷新最近约 25 个交易日的份额。",
            },
        ],
        "dimensions": type_rows,
        "regime": {
            "description": (
                "市场环境评分由沪深300趋势、60日动量、观察池均线宽度与波动率安全度"
                "加权合成。权重、阈值和仓位系数来自 config/strategy.json，"
                "不随回测表现调参。"
            ),
            "weights": regime_cfg["weights"],
            "thresholds": regime_cfg["thresholds"],
            "exposure_map": regime_cfg["exposure"],
            "labels": regime_cfg.get("labels", {}),
        },
        "rules": [
            "行情表保存未复权原始价与日涨跌幅（pct_chg）。东方财富可用时取其除权日已调整的官方涨跌幅；备用链路下由腾讯未复权价与新浪复权事件合成总收益指数后得到日涨跌幅。",
            "平台用日涨跌幅链式累乘构建总收益价格指数，供趋势、波动、回测与基准使用，避免加算前复权造成的负价与收益失真。",
            "成交额类因子优先使用东方财富实际成交额；备用链路下沿用已缓存的实际值，其余日期为未复权收盘价×成交量×100的估算值，不使用复权价推算。",
            "财报因子严格按公告日对齐：仅当交易日 > 公告日时才可见；TTM 现金流/净利润由累计报表推导。",
            "估值因子使用 PE(TTM)、PB(MRQ)、PS(TTM) 相对自身过去约5年（1260个交易日，至少500个观测）的滚动分位；非正估值按低分处理。",
            "资金维度：个股使用成交额水平、量比、成交额变化与量价能量作为代理；ETF 额外使用份额5日/20日变化。",
            "因子横截面打分为观察池内、同资产类型、满足200日历史与日均成交额门槛的标的之间的百分位。",
            "维度内缺失因子按可用权重归一；维度覆盖率<50%则该维度缺失，综合覆盖率<75%则不评级。",
            f"评分达到阈值 {scoring.get('score_threshold', 60)} 才可进入研究组合；"
            f"回测策略在满足阈值的标的中取综合分前 N 名，等权并受单票上限约束。",
            f"目标仓位 = 环境系数（进攻{regime_cfg['exposure']['risk_on']:.0%} / 均衡{regime_cfg['exposure']['neutral']:.0%} / 防御{regime_cfg['exposure']['risk_off']:.0%}）× 入选标的权重；现金收益按 0% 计。",
            f"回测：每周最后一个交易日收盘计算信号，下一交易日收盘执行；基准为 {settings['universe']['benchmark']['name']}（{settings['universe']['benchmark']['symbol']}）按总收益价格指数买入持有。",
            f"成本：佣金 {backtest_cfg['commission_bps']}bp + 滑点 {backtest_cfg['slippage_bps']}bp（买卖双边按成交额）；个股卖出另计印花税 {backtest_cfg['stock_stamp_duty_bps_sell']}bp；ETF 无印花税。",
            f"年化按252个交易日；无风险利率 {backtest_cfg['risk_free_rate']:.1%} 仅用于 Sharpe、Sortino 与 alpha，现金不计息。",
        ],
        "limitations": [
            "观察池是固定的人工名单，含事后选择与幸存者偏差；回测结果不代表可复制的真实业绩。",
            "评分权重为事先设定的启发式权重，未做行业中性化、市值中性化或权重优化。",
            "未模拟涨跌停无法成交、停牌、申赎限制、最低佣金、冲击成本、盘口滑点与税费差异；零股按分数份额处理。",
            "ETF 份额可能存在披露时滞或异常跳变；备用链路下的部分成交额为估算值。新浪复权事件若对个别标的不完整，收益可能未完全反映分红或份额折算。",
            "财务指标采用累计值/单季年化近似，TTM 派生依赖历史报告齐全；未处理追溯重述与不同会计准则细节。",
            "单次历史回测与 IC 诊断不是样本外业绩证明；结果对起点、区间和样本池敏感。",
            "市场环境仅使用价格/宽度/波动等市场内生变量，不包含完整宏观经济、政策与信用周期。",
            "本系统仅用于研究与教育，不构成任何证券买卖建议或收益承诺。",
        ],
        "disclaimer": (
            "研究用途，不构成投资建议。历史回测不代表未来表现，市场有风险，决策需独立判断。"
        ),
    }


def _assemble_payload(
    settings: dict[str, Any],
    model: FactorModel,
    health: dict[str, Any],
    generated_at: str,
) -> dict[str, Any]:
    universe = settings["universe"]
    strategy = settings["strategy"]
    backtest_cfg = strategy["backtest"]
    scoring = strategy["scoring"]
    latest = model.latest_date
    snapshot = model.snapshot(latest)
    used_factors = {
        factor
        for type_spec in scoring["asset_types"].values()
        for dim in type_spec["weights"]
        for factor in scoring["dimensions"][dim]["factors"]
    }
    snapshot["factor_meta"] = {
        name: FACTOR_META[name] for name in FACTOR_META if name in used_factors
    }
    snapshot["dimension_order"] = {
        asset_type: list(type_spec["weights"].keys())
        for asset_type, type_spec in scoring["asset_types"].items()
    }
    candidate_by_symbol = {c["symbol"]: c for c in snapshot["candidates"]}

    model_portfolios: dict[str, Any] = {}
    for key, spec in backtest_cfg["strategies"].items():
        weights, meta = model.target_weights(latest, spec)
        holdings = []
        for symbol, weight in weights.items():
            if weight <= 1e-12:
                continue
            candidate = candidate_by_symbol[symbol]
            holdings.append(
                {
                    "symbol": symbol,
                    "name": candidate["name"],
                    "group": candidate["group"],
                    "composite": candidate["composite"],
                    "weight": float(weight),
                    "tags": candidate["tags"],
                    "dimensions": candidate["dimensions"],
                }
            )
        holdings.sort(key=lambda item: -item["weight"])
        model_portfolios[key] = {
            "key": key,
            "label": spec.get("label", key),
            "asset_type": spec["asset_type"],
            "rule": meta["rule"],
            "regime_label_cn": meta["regime_label_cn"],
            "risk_budget_exposure": meta["risk_budget_exposure"],
            "invested_weight": meta["invested_weight"],
            "cash_weight": meta["cash_weight"],
            "holdings": holdings,
        }

    regime_current = model.regime_at(latest)
    regime_cfg = strategy["regime"]
    hist_start = pd.Timestamp(backtest_cfg.get("start_date", "2021-01-04"))
    hist = model.regime.loc[model.regime.index >= max(hist_start, model.dates[0])]
    regime_history: list[dict[str, Any]] = []
    for stamp, row in hist.iterrows():
        regime_history.append(
            {
                "date": stamp.strftime("%Y-%m-%d"),
                "score": None if pd.isna(row["score"]) else float(row["score"]),
                "label": str(row["label"]),
                "label_cn": str(row["label_cn"]),
                "exposure": None if pd.isna(row["exposure"]) else float(row["exposure"]),
                "trend200": None if pd.isna(row["trend200"]) else float(row["trend200"]),
                "mom60": None if pd.isna(row["mom60"]) else float(row["mom60"]),
                "breadth60": None if pd.isna(row["breadth60"]) else float(row["breadth60"]),
                "vol20": None if pd.isna(row["vol20"]) else float(row["vol20"]),
            }
        )
    regime_payload = {
        "current": regime_current,
        "history": regime_history,
        "weights": regime_cfg["weights"],
        "thresholds": regime_cfg["thresholds"],
        "exposure_map": regime_cfg["exposure"],
        "component_labels": {
            "trend200": "沪深300趋势",
            "mom60": "沪深300 60日动量",
            "breadth60": "观察池60日均线宽度",
            "vol20": "波动率安全度",
        },
    }

    strategies: dict[str, Any] = {}
    for key, spec in backtest_cfg["strategies"].items():
        strategies[key] = run_backtest(model, key, spec, backtest_cfg)

    factor_ic = compute_factor_ic(
        model, backtest_cfg, start=backtest_cfg["start_date"], end=latest
    )
    report_cfg = strategy.get("report", {})
    disclaimer = report_cfg.get(
        "disclaimer",
        "研究用途，不构成投资建议。历史回测不代表未来表现。",
    )
    meta = {
        "title": report_cfg.get("title", "系统量化研究平台"),
        "subtitle": report_cfg.get(
            "subtitle", "多维评分 · 市场状态 · 规则化回测 · 风险归因"
        ),
        "as_of": snapshot["date"],
        "generated_at": generated_at,
        "benchmark_name": universe["benchmark"]["name"],
        "benchmark_symbol": universe["benchmark"]["symbol"],
        "n_stocks": len(model.stock_symbols),
        "n_etfs": len(model.etf_symbols),
        "start_date": backtest_cfg["start_date"],
        "oos_start": backtest_cfg["out_of_sample_start"],
        "disclaimer": disclaimer,
        "version": __version__,
        "price_sources": health.get("price_sources", ""),
        "n_rated": sum(1 for c in snapshot["candidates"] if c["composite"] is not None),
    }
    methodology = _build_methodology(settings, backtest_cfg)
    methodology["disclaimer"] = disclaimer

    return to_native(
        {
            "meta": meta,
            "regime": regime_payload,
            "snapshot": snapshot,
            "model_portfolios": model_portfolios,
            "strategies": strategies,
            "factor_ic": factor_ic,
            "data_health": health,
            "methodology": methodology,
        }
    )


def _export_csvs(payload: dict[str, Any], reports_dir: Path) -> None:
    snapshot = payload["snapshot"]
    candidates = snapshot["candidates"]
    dim_keys = []
    for asset_type in ("stock", "etf"):
        for c in candidates:
            if c["asset_type"] == asset_type:
                for dim in c["dimensions"]:
                    if dim["key"] not in dim_keys:
                        dim_keys.append(dim["key"])
    score_rows: list[dict[str, Any]] = []
    factor_rows: list[dict[str, Any]] = []
    for c in candidates:
        dim_map = {d["key"]: d for d in c["dimensions"]}
        row: dict[str, Any] = {
            "symbol": c["symbol"],
            "name": c["name"],
            "asset_type": c["asset_type"],
            "group": c["group"],
            "eligible": c["eligible"],
            "rank_in_type": c["rank"],
            "rating": c["rating"],
            "composite": c["composite"],
            "coverage": c["coverage"],
            "tags": "；".join(c["tags"]),
            "flags": "；".join(c["flags"]),
        }
        for dim in dim_keys:
            item = dim_map.get(dim)
            row[f"dim_{dim}_score"] = item["score"] if item else None
            row[f"dim_{dim}_weight"] = item["weight"] if item else None
            row[f"dim_{dim}_contribution"] = item["contribution"] if item else None
        score_rows.append(row)
        for factor_name, fdata in c["factors"].items():
            factor_meta = snapshot["factor_meta"].get(factor_name, {})
            factor_rows.append(
                {
                    "symbol": c["symbol"],
                    "name": c["name"],
                    "asset_type": c["asset_type"],
                    "factor": factor_name,
                    "factor_label": factor_meta.get("label", factor_name),
                    "dimension": fdata["dimension"],
                    "factor_weight": fdata["weight"],
                    "raw_value": fdata["raw"],
                    "factor_score": fdata["score"],
                    "hint": factor_meta.get("hint", ""),
                }
            )
    pd.DataFrame(score_rows).to_csv(
        reports_dir / "scores_latest.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(factor_rows).to_csv(
        reports_dir / "factors_latest.csv", index=False, encoding="utf-8-sig"
    )

    factor_ic = payload["factor_ic"]
    all_rows: list[dict[str, Any]] = []
    for row in factor_ic.get("rows", []):
        all_rows.append({"level": "dimension", "factor": "", **row})
    for row in factor_ic.get("factor_rows", []):
        all_rows.append(row)
    pd.DataFrame(all_rows).to_csv(
        reports_dir / "factor_ic.csv", index=False, encoding="utf-8-sig"
    )

    portfolio_rows: list[dict[str, Any]] = []
    for key, portfolio in payload["model_portfolios"].items():
        for holding in portfolio["holdings"]:
            portfolio_rows.append(
                {
                    "sleeve": key,
                    "sleeve_label": portfolio["label"],
                    "asset_type": portfolio["asset_type"],
                    "symbol": holding["symbol"],
                    "name": holding["name"],
                    "group": holding["group"],
                    "composite": holding["composite"],
                    "weight": holding["weight"],
                    "tags": "；".join(holding["tags"]),
                }
            )
    pd.DataFrame(portfolio_rows).to_csv(
        reports_dir / "model_portfolios.csv", index=False, encoding="utf-8-sig"
    )

    summary_rows: list[dict[str, Any]] = []
    for key, result in payload["strategies"].items():
        for period in result["metrics"]:
            for series_name, block in (
                ("strategy", result["metrics"][period]),
                ("benchmark", result["benchmark_metrics"].get(period, {})),
            ):
                summary_rows.append(
                    {
                        "strategy": key,
                        "label": result["label"],
                        "asset_type": result["asset_type"],
                        "period": period,
                        "series": series_name,
                        **block,
                    }
                )
        equity_df = pd.DataFrame(result["equity"])
        equity_df.to_csv(
            reports_dir / f"backtest_{key}_equity.csv",
            index=False,
            encoding="utf-8-sig",
        )
        pd.DataFrame(result["trades"]).to_csv(
            reports_dir / f"backtest_{key}_trades.csv",
            index=False,
            encoding="utf-8-sig",
        )
    pd.DataFrame(summary_rows).to_csv(
        reports_dir / "backtest_summary.csv", index=False, encoding="utf-8-sig"
    )


def _render_markdown(payload: dict[str, Any], reports_dir: Path) -> None:
    meta = payload["meta"]
    regime = payload["regime"]
    current = regime["current"]
    snapshot = payload["snapshot"]
    lines: list[str] = []
    lines.append(f"# {meta['title']} · 研究日报")
    lines.append("")
    lines.append(
        f"**数据截止：{meta['as_of']}** ｜ 生成时间：{meta['generated_at']} ｜ "
        f"观察池：{meta['n_stocks']} 只个股 + {meta['n_etfs']} 只 ETF ｜ "
        f"报告版本：{meta['version']}"
    )
    lines.append("")
    lines.append(f"> {meta['disclaimer']}")
    lines.append("")
    lines.append("## 一、市场环境")
    lines.append("")
    lines.append(
        f"- 环境评分：**{current['score']:.1f} / 100**"
        if current["score"] is not None
        else "- 环境评分：—"
    )
    lines.append(
        f"- 状态判定：**{current['label_cn']}**；风险预算仓位系数：**{pct_text(current['exposure'], 0)}**"
    )
    lines.append("")
    lines.append("| 分项 | 得分 | 含义 |")
    lines.append("|---|---:|---|")
    for key in ("trend200", "mom60", "breadth60", "vol20"):
        label = regime["component_labels"][key]
        value = current.get(key)
        lines.append(f"| {label} | {value:.1f} | 滚动历史分位 / 观察池宽度 |" if value is not None else f"| {label} | — | — |")
    lines.append("")
    lines.append("## 二、多维综合评分")
    lines.append("")
    for asset_type, label in (("etf", "ETF 综合评分 Top 8"), ("stock", "个股综合评分 Top 8")):
        subset = [
            c for c in snapshot["candidates"]
            if c["asset_type"] == asset_type and c["composite"] is not None
        ][:8]
        lines.append(f"### {label}")
        lines.append("")
        if asset_type == "etf":
            lines.append("| # | 代码 | 名称 | 主题 | 综合分 | 评级 | 趋势 | 资金 | 风险 | 环境 | 标签 |")
            lines.append("|---:|---|---|---|---:|---|---:|---:|---:|---:|---|")
            for c in subset:
                dims = {d["key"]: d["score"] for d in c["dimensions"]}
                vals = [dims.get(k) for k in ("trend", "flow_etf", "risk", "macro")]
                lines.append(
                    f"| {c['rank']} | {c['symbol']} | {c['name']} | {c['group']} | "
                    f"{c['composite']:.1f} | {c['rating']} | "
                    + " | ".join("—" if v is None else f"{v:.0f}" for v in vals)
                    + f" | {'、'.join(c['tags'])} |"
                )
        else:
            lines.append("| # | 代码 | 名称 | 行业 | 综合分 | 评级 | 质量 | 估值 | 趋势 | 资金 | 风险 | 环境 | 标签 |")
            lines.append("|---:|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|")
            for c in subset:
                dims = {d["key"]: d["score"] for d in c["dimensions"]}
                vals = [dims.get(k) for k in ("quality", "valuation", "trend", "flow_stock", "risk", "macro")]
                lines.append(
                    f"| {c['rank']} | {c['symbol']} | {c['name']} | {c['group']} | "
                    f"{c['composite']:.1f} | {c['rating']} | "
                    + " | ".join("—" if v is None else f"{v:.0f}" for v in vals)
                    + f" | {'、'.join(c['tags'])} |"
                )
        lines.append("")
    lines.append("## 三、最新研究组合（等权规则 × 环境系数）")
    lines.append("")
    lines.append("以下仅为规则化研究组合，不是个性化投资建议；两份组合若同时参考，可按各 50% 风险预算理解。")
    lines.append("")
    for key, portfolio in payload["model_portfolios"].items():
        lines.append(
            f"### {portfolio['label']}（{portfolio['asset_type'].upper()}）"
        )
        lines.append("")
        lines.append(
            f"规则：{portfolio['rule']}。环境：{portfolio['regime_label_cn']}；"
            f"目标总仓位：{pct_text(portfolio['invested_weight'], 1)}；现金：{pct_text(portfolio['cash_weight'], 1)}。"
        )
        lines.append("")
        lines.append("| 代码 | 名称 | 分组 | 综合分 | 组合权重 | 标签 |")
        lines.append("|---|---|---|---:|---:|---|")
        if portfolio["holdings"]:
            for h in portfolio["holdings"]:
                lines.append(
                    f"| {h['symbol']} | {h['name']} | {h['group']} | "
                    f"{h['composite']:.1f} | {pct_text(h['weight'], 2)} | {'、'.join(h['tags'])} |"
                )
        else:
            lines.append("| — | 暂无满足条件的标的 | — | — | 0.00% | 空仓/现金 |")
        lines.append("")
    lines.append("## 四、策略回测摘要")
    lines.append("")
    lines.append(
        f"固定观察池、每周调仓、T+1 收盘成交；区间 {meta['start_date']} 至 {meta['as_of']}，"
        f"样本外起点 {meta['oos_start']}。成本与规则详见仪表盘“方法与数据”页。"
    )
    lines.append("")
    for key, result in payload["strategies"].items():
        lines.append(f"### {result['label']}")
        lines.append("")
        lines.append("| 指标 | 全样本策略 | 全样本基准 | 样本内策略 | 样本外策略 | 样本外基准 |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        labels = {
            "total_return": "累计收益",
            "cagr": "年化收益(CAGR)",
            "ann_vol": "年化波动",
            "sharpe": "Sharpe",
            "sortino": "Sortino",
            "max_drawdown": "最大回撤",
            "calmar": "Calmar",
            "alpha": "年化Alpha",
            "beta": "Beta",
            "information_ratio": "信息比率",
        }
        for metric, label in labels.items():
            def show(block):
                value = block.get(metric)
                if value is None:
                    return "—"
                if metric in {"sharpe", "sortino", "calmar", "beta", "information_ratio"}:
                    return f"{value:.2f}"
                return pct_text(value, 1)
            full = result["metrics"].get("full", {})
            full_b = result["benchmark_metrics"].get("full", {})
            ins = result["metrics"].get("in_sample", {})
            oos = result["metrics"].get("out_of_sample", {})
            oos_b = result["benchmark_metrics"].get("out_of_sample", {})
            lines.append(
                f"| {label} | {show(full)} | {show(full_b)} | {show(ins)} | {show(oos)} | {show(oos_b)} |"
            )
        lines.append("")
        lines.append("| 年份 | 策略 | 基准 | 超额 | 策略年内最大回撤 |")
        lines.append("|---:|---:|---:|---:|---:|")
        for row in result["yearly"]:
            lines.append(
                f"| {row['year']} | {pct_text(row['strategy'], 1, True)} | "
                f"{pct_text(row['benchmark'], 1, True)} | {pct_text(row['excess'], 1, True)} | "
                f"{pct_text(row['max_drawdown'], 1)} |"
            )
        lines.append("")
    lines.append("## 五、因子 IC 诊断（周频，未来5个交易日收益）")
    lines.append("")
    lines.append("| 资产 | 维度/综合 | 平均 Rank IC | ICIR | t 值(近似) | 正 IC 占比 | 有效周数 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    def fnum(value, digits=2, signed=True):
        if value is None:
            return "—"
        return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"
    for row in payload["factor_ic"]["rows"]:
        lines.append(
            f"| {row['asset_type_label']} | {row['label']} | {fnum(row['mean_ic'], 3)} | "
            f"{fnum(row['ic_ir'])} | {fnum(row['t_stat'])} | "
            f"{pct_text(row['positive_ratio'], 0)} | {row['n_obs']} |"
        )
    lines.append("")
    lines.append("> IC 仅用于因子有效性诊断；观察池小且存在样本选择偏差，t 值未做多重检验校正。")
    lines.append("")
    lines.append("## 六、数据质量与限制")
    lines.append("")
    for check in payload["data_health"]["checks"]:
        lines.append(f"- {'✅' if check['ok'] else '⚠️'} **{check['name']}**：{check['detail']}")
    lines.append("")
    lines.append("**风险与限制：**")
    lines.append("")
    for item in payload["methodology"]["limitations"]:
        lines.append(f"- {item}")
    lines.append("")
    lines.append("完整交互式报告：[dashboard.html](dashboard.html)")
    lines.append("")
    (reports_dir / "研究日报.md").write_text("\n".join(lines), encoding="utf-8")


def _render_dashboard(payload: dict[str, Any], paths, reports_dir: Path) -> None:
    exp_path = reports_dir / "research_experience.json"
    if exp_path.exists():
        try:
            payload = dict(payload)
            payload["research_experience"] = json.loads(exp_path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[build] research_experience.json 读取失败，跳过经验卡：{exc}")
    mc_path = reports_dir / "multi_condition.json"
    if mc_path.exists():
        try:
            payload = payload if isinstance(payload, dict) else dict(payload)
            payload["multi_condition"] = json.loads(mc_path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[build] multi_condition.json 读取失败，跳过多条件卡：{exc}")
    tcn_path = reports_dir / "tcn_strategy.json"
    if tcn_path.exists():
        try:
            payload = payload if isinstance(payload, dict) else dict(payload)
            payload["tcn_strategy"] = json.loads(tcn_path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[build] tcn_strategy.json 读取失败，跳过TCN卡：{exc}")
    tcn2_path = reports_dir / "tcn_strategy_v2.json"
    if tcn2_path.exists():
        try:
            payload = payload if isinstance(payload, dict) else dict(payload)
            payload["tcn_strategy_v2"] = json.loads(tcn2_path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[build] tcn_strategy_v2.json 读取失败，跳过TCN v2卡：{exc}")
    env = Environment(
        loader=FileSystemLoader(str(paths.templates_dir)),
        autoescape=True,
        trim_blocks=False,
        lstrip_blocks=False,
    )
    template = env.get_template("dashboard.html.j2")
    report_json = json.dumps(
        payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("</", "<\\/")
    html = template.render(report_json=report_json)
    (reports_dir / "dashboard.html").write_text(html, encoding="utf-8")


def build_report(
    root: str | Path | None = None,
    *,
    as_of: str | None = None,
    log=print,
) -> dict[str, Any]:
    settings = load_settings(root)
    paths = settings["paths"]
    paths.ensure_directories()
    log(f"[build] 载入行情与财务快照（as_of={as_of or '最新可用'}）…")
    frames = load_market_frames(paths.db_path, settings, as_of=as_of)
    model = FactorModel(settings, frames)
    log(f"[build] 构建因子面板：{len(model.dates)} 个交易日 × {len(model.symbols)} 个标的")
    with closing(connect(paths.db_path)) as conn:
        health = build_data_health(conn, settings, model)
    generated_at = now_iso()
    log("[build] 计算综合评分、研究组合、策略回测与因子 IC…")
    payload = _assemble_payload(settings, model, health, generated_at)

    reports_dir = paths.reports_dir
    write_json(reports_dir / "report_data.json", payload)
    _export_csvs(payload, reports_dir)
    _render_markdown(payload, reports_dir)
    build_excel_report(payload, reports_dir / "研究日报.xlsx")
    _render_dashboard(payload, paths, reports_dir)
    outputs = [
        "dashboard.html",
        "研究日报.xlsx",
        "研究日报.md",
        "report_data.json",
        "scores_latest.csv",
        "factors_latest.csv",
        "factor_ic.csv",
        "model_portfolios.csv",
        "backtest_summary.csv",
    ]
    for key in payload["strategies"]:
        outputs.append(f"backtest_{key}_equity.csv")
        outputs.append(f"backtest_{key}_trades.csv")
    log(f"[build] 完成：{len(outputs)} 个报告文件已写入 {reports_dir}")
    return {
        "as_of": payload["meta"]["as_of"],
        "generated_at": generated_at,
        "reports_dir": str(reports_dir),
        "outputs": outputs,
        "snapshot": payload["snapshot"],
        "regime": payload["regime"]["current"],
        "model_portfolios": payload["model_portfolios"],
        "strategies": {
            key: {
                "label": value["label"],
                "metrics": value["metrics"],
                "benchmark_metrics": value["benchmark_metrics"],
                "summary": value["summary"],
            }
            for key, value in payload["strategies"].items()
        },
        "data_health": payload["data_health"],
    }


def print_report_summary(summary: dict[str, Any]) -> None:
    regime = summary["regime"]
    print("=" * 70)
    print(f"系统量化研究平台 · 数据截止 {summary['as_of']} · 生成 {summary['generated_at']}")
    print(
        f"市场环境：{regime['label_cn']} {regime['score']:.1f}分，"
        f"目标风险预算仓位 {pct_text(regime['exposure'], 0)}"
    )
    for key, portfolio in summary["model_portfolios"].items():
        names = "、".join(h["name"] for h in portfolio["holdings"]) or "空仓"
        print(
            f"研究组合[{portfolio['label']}]：总仓位 {pct_text(portfolio['invested_weight'], 1)}；{names}"
        )
    for key, strategy in summary["strategies"].items():
        full = strategy["metrics"].get("full", {})
        full_b = strategy["benchmark_metrics"].get("full", {})
        oos = strategy["metrics"].get("out_of_sample", {})
        sharpe_value = full.get("sharpe")
        sharpe_text = f"{sharpe_value:.2f}" if sharpe_value is not None else "—"
        print(
            f"回测[{strategy['label']}]：全样本 {pct_text(full.get('total_return'), 1)}，"
            f"CAGR {pct_text(full.get('cagr'), 1)}，最大回撤 {pct_text(full.get('max_drawdown'), 1)}，"
            f"Sharpe {sharpe_text}；基准累计 {pct_text(full_b.get('total_return'), 1)}；"
            f"样本外 {pct_text(oos.get('total_return'), 1)}"
        )
    print(f"报告目录：{summary['reports_dir']}")
    print("=" * 70)
