from __future__ import annotations

import json
import math
from contextlib import closing
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from jinja2 import Environment, FileSystemLoader
from openpyxl import Workbook
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.utils import get_column_letter

from . import __version__
from .config import load_fullmarket_config, load_settings
from .db import connect, init_db
from .excel_report import (
    ALT_FILL,
    BODY_FONT,
    BORDER,
    CENTER,
    HEADER_FILL,
    HEADER_FONT,
    PCT_FMT,
    SCORE_FMT,
    WRAP,
    _section,
    _title,
    _write_table,
)
from .fullmarket import (
    DIMENSION_LABELS,
    FM_FACTOR_META,
    _funnel_summary,
    build_fullmarket_scores,
    fm_get_meta,
    init_fm_db,
)
from .utils import now_iso, pct_text, to_native, write_json


def _num(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _tags(text: Any) -> list[str]:
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return []
    return [part for part in str(text).split("、") if part]


def symbol_text(value: Any) -> str:
    """Normalise a security code to a six-digit string (keeps leading zeros)."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).split(".")[0].strip().zfill(6)


def _regime_payload(
    settings: dict[str, Any], score: float | None, trade_date: str
) -> dict[str, Any]:
    cfg = settings["strategy"]["regime"]
    thresholds = cfg["thresholds"]
    labels = cfg["labels"]
    exposures = cfg["exposure"]
    if score is None:
        label_key = "neutral"
    elif score >= float(thresholds["risk_on"]):
        label_key = "risk_on"
    elif score <= float(thresholds["risk_off"]):
        label_key = "risk_off"
    else:
        label_key = "neutral"
    return {
        "date": trade_date,
        "score": score,
        "label": label_key,
        "label_cn": labels[label_key],
        "exposure": float(exposures[label_key]),
    }


def _market_overview(market: pd.DataFrame) -> dict[str, Any]:
    stocks = market[market["asset_type"] == "stock"].copy()
    for col in ("price", "pct_chg", "amount_cny", "pe_ttm", "pb"):
        stocks[col] = pd.to_numeric(stocks.get(col), errors="coerce")
    active = stocks[stocks["price"].notna() & (stocks["price"] > 0)]
    changes = active["pct_chg"].dropna()
    adv = int((changes > 0).sum())
    dec = int((changes < 0).sum())
    flat = int((changes == 0).sum())
    return {
        "n_stock_quotes": int(len(active)),
        "advancers": adv,
        "decliners": dec,
        "unchanged": flat,
        "up_ratio": float(adv / len(changes)) if len(changes) else None,
        "median_pct_chg": _num(changes.median()) if len(changes) else None,
        "limit_up_approx": int((changes >= 9.5).sum()),
        "limit_down_approx": int((changes <= -9.5).sum()),
        "total_amount_cny": _num(active["amount_cny"].sum()),
        "median_pe_positive": _num(stocks.loc[stocks["pe_ttm"] > 0, "pe_ttm"].median()),
        "median_pb_positive": _num(stocks.loc[stocks["pb"] > 0, "pb"].median()),
    }


def _record_from_row(row: pd.Series, fm_cfg: dict[str, Any]) -> dict[str, Any]:
    asset_type = str(row["asset_type"])
    weights = fm_cfg["scoring"]["stock_weights" if asset_type == "stock" else "etf_weights"]
    coverage = _num(row.get("coverage"))
    dims: list[dict[str, Any]] = []
    for key, weight in weights.items():
        score = _num(row.get(key))
        contribution = (
            score * float(weight) / coverage
            if score is not None and coverage not in (None, 0)
            else None
        )
        dims.append(
            {
                "key": key,
                "label": DIMENSION_LABELS.get(key, key),
                "weight": float(weight),
                "score": score,
                "contribution": contribution,
            }
        )
    factors: dict[str, Any] = {}
    raw_json = row.get("factors_json")
    if isinstance(raw_json, str) and raw_json:
        try:
            factors = json.loads(raw_json)
        except Exception:  # noqa: BLE001
            factors = {}
    return {
        "rank": int(row["rank"]) if pd.notna(row.get("rank")) else None,
        "symbol": str(row["symbol"]),
        "name": str(row["name"]),
        "asset_type": asset_type,
        "industry": str(row.get("industry") or ("A股权益ETF" if asset_type == "etf" else "")),
        "board": str(row.get("board") or ""),
        "exchange": str(row.get("exchange") or ""),
        "listing_date": row.get("listing_date") if pd.notna(row.get("listing_date")) else None,
        "price": _num(row.get("price")),
        "pct_chg": _num(row.get("pct_chg")),
        "amount_cny": _num(row.get("amount_cny")),
        "total_market_cap": _num(row.get("total_market_cap")),
        "pe_ttm": _num(row.get("pe_ttm")),
        "pb": _num(row.get("pb")),
        "ps_ttm": _num(row.get("ps_ttm")),
        "roe_annualized": _num(row.get("roe_annualized")),
        "net_profit_yoy": _num(row.get("net_profit_yoy")),
        "revenue_yoy": _num(row.get("revenue_yoy")),
        "gross_margin": _num(row.get("gross_margin")),
        "ocf_to_profit_ytd": _num(row.get("ocf_to_profit_ytd")),
        "prescreen_rank": int(row["prescreen_rank"]) if pd.notna(row.get("prescreen_rank")) else None,
        "composite": _num(row.get("composite")),
        "coverage": coverage,
        "rating": str(row.get("rating") or "NR"),
        "tags": _tags(row.get("tags")),
        "flags": _tags(row.get("flags")),
        "dimensions": dims,
        "factors": factors,
    }


def _methodology(
    settings: dict[str, Any], fm_cfg: dict[str, Any], funnel: dict[str, Any]
) -> dict[str, Any]:
    sc = fm_cfg["scoring"]
    stock_rules = [
        f"全量名单：沪、深、北交易所官方 A 股名单（{funnel['stock']['total']} 只）；ETF 为新浪 ETF 基金全量列表（{funnel['etf']['total']} 只，去重后）。",
        f"股票动态过滤顺序：ST/风险警示或退市整理 → 上市不足 {fm_cfg['stock']['min_listing_days']} 天 → 停牌/当日无成交 → 当日成交额低于 {fm_cfg['stock']['min_amount_cny']/1e8:.2f} 亿元 → 缺少估值/财报快照。过滤后进入初筛的股票 {funnel['stock']['stage1_eligible']} 只。",
        "股票初筛分 = 质量维度×45% + 估值维度×55%。质量与估值因子均在通过第一层过滤的股票内做行业中性百分位打分（行业有效样本≥5）；缺少财报或估值因子会降低覆盖率，覆盖率不足时不参与排名。",
        f"深度候选 = 初筛前 {fm_cfg['stock']['deep_candidates']} 名 ∪ 核心观察池中通过第一层过滤的个股。对候选同步新浪最近约 {fm_cfg['history']['datalen']} 个交易日历史并合成总收益价格序列，再计算趋势/资金/风险因子。",
        f"深度校验：候选需有 ≥{fm_cfg['stock']['min_history_bars']} 个交易日历史、最新交易日有行情、近20日估算日均成交额 ≥ {fm_cfg['stock']['min_avg_amount_20d_cny']/1e8:.1f} 亿元；不满足者标注“深度校验”原因并退出。",
        f"最终股票综合分 = 质量×{sc['stock_weights']['quality']:.0%} + 估值×{sc['stock_weights']['valuation']:.0%} + 趋势×{sc['stock_weights']['trend']:.0%} + 资金×{sc['stock_weights']['flow']:.0%} + 风险×{sc['stock_weights']['risk']:.0%} + 环境×{sc['stock_weights']['macro']:.0%}；质量/估值沿用全市场初筛分，趋势/资金/风险在深度候选池内再标准化。",
    ]
    etf_rules = [
        "ETF 全部进入全市场名单；先识别非 A 股权益 ETF（债券、货币、商品、海外等关键词）并标注排除原因，不纳入本 A 股模型评分。",
        f"A股权益 ETF 动态过滤：停牌/无成交 → 当日成交额低于 {fm_cfg['etf']['min_amount_cny']/1e8:.1f} 亿元；通过者 {funnel['etf']['stage1_eligible']} 只。",
        f"ETF 深度候选 = 当日成交额前 {fm_cfg['etf']['deep_candidates']} 名 ∪ 核心 ETF 观察池中通过过滤者。深度校验同样要求 ≥{fm_cfg['etf']['min_history_bars']} 个交易日、最新交易日有行情、近20日日均估算成交额 ≥ {fm_cfg['etf']['min_avg_amount_20d_cny']/1e8:.1f} 亿元。",
        f"ETF 最终综合分 = 趋势×{sc['etf_weights']['trend']:.0%} + 资金×{sc['etf_weights']['flow']:.0%} + 风险×{sc['etf_weights']['risk']:.0%} + 环境×{sc['etf_weights']['macro']:.0%}。全市场 ETF 资金维度暂不使用份额变化，改用成交额、量比、成交额变化与量价能量代理。",
        "深度候选历史来自新浪 K 线最近约 1023 个交易日；个股用 qfq 复权因子、ETF 用 hfq 份额因子与累计分红事件还原总收益序列；成交额以未复权收盘价×成交量估算。历史仅用于当前快照因子计算，不用于多年回测。",
    ]
    factor_groups = []
    for key, label, asset_type in (
        ("quality_factors", "基本面质量", "stock"),
        ("valuation_factors", "估值性价比", "stock"),
        ("trend_factors", "趋势动量", "both"),
        ("flow_stock_factors", "资金情绪（个股）", "stock"),
        ("flow_etf_factors", "资金情绪（ETF）", "etf"),
        ("risk_factors", "风险质量", "both"),
    ):
        factors = []
        for name, weight in sc[key].items():
            meta = FM_FACTOR_META.get(name, {})
            factors.append(
                {
                    "name": name,
                    "label": meta.get("label", name),
                    "weight": float(weight),
                    "fmt": meta.get("fmt", "number"),
                    "hint": meta.get("hint", ""),
                }
            )
        factor_groups.append(
            {"key": key, "label": label, "asset_type": asset_type, "factors": factors}
        )
    limitations = [
        "本页是全市场当前快照扫描，不是全市场多年回测；深度评分只覆盖通过初筛与历史校验的候选池，存在漏斗选择偏差，不能把“全市场名单覆盖”理解为对 7000+ 标的都做了历史回测。",
        "股票初筛仅使用最新一份季报/快照的质量与估值；没有使用历史财务修订、历史估值分位或行业估值中枢。初筛权重（45%质量/55%估值）为事先设定的启发式参数。",
        "行业分类来自东方财富行业快照；行业中性仅在行业内有效样本≥5时使用，否则回退全市场百分位。不同行业分类粒度会影响排名。",
        "深度候选仅拉取约最近 1023 个交易日（约4年）的新浪历史；趋势/资金/风险分在该候选池内重新排名，与核心 56 只观察池的分数不可直接比较。",
        "历史成交额为未复权收盘价×成交量估算；候选池内成交额准入门槛也用该估算值。核心观察池沿用已缓存的东方财富实际成交额。",
        "ETF 仅对 A 股权益 ETF 评分；ETF 类别识别基于名称关键词，可能有个别跨市场/商品/债券产品误分。ETF 资金维度没有全市场历史份额数据，使用成交额/量价代理。",
        "未处理停牌复牌细节、涨跌停无法成交、申赎限制、交易费用与冲击成本；本页不给交易指令，仅用于研究排序。",
    ]
    return {
        "intro": "全市场扫描采用“全量名单 → 动态硬过滤 → 质量/估值初筛 → 候选历史深度评分”的分层漏斗，解决对 7000+ 标的逐一拉取历史的高成本问题。",
        "stock_rules": stock_rules,
        "etf_rules": etf_rules,
        "factor_groups": factor_groups,
        "dimension_weights": {
            "stock": [
                {"key": k, "label": DIMENSION_LABELS[k], "weight": float(v)}
                for k, v in sc["stock_weights"].items()
            ],
            "etf": [
                {"key": k, "label": DIMENSION_LABELS[k], "weight": float(v)}
                for k, v in sc["etf_weights"].items()
            ],
        },
        "data_sources": [
            {"name": "沪深北交易所", "detail": "上交所、深交所、北交所官网全量 A 股名单与上市日期（含 ST/退市整理名称）。"},
            {"name": "东方财富数据中心", "detail": "全市场最新交易日估值快照（PE/PB/PS/市值/收盘价）与最新法定报告期业绩快照。"},
            {"name": "腾讯批量行情", "detail": "全市场最新价格、涨跌幅、当日成交额与换手率（qt.gtimg.cn，分批请求）。"},
            {"name": "新浪 ETF 列表 / K 线 / 复权事件", "detail": "全市场 ETF 列表与最新成交；深度候选近 1023 个交易日原始 K 线，个股 qfq.js 因子、ETF hfq.js 份额因子与累计分红。"},
        ],
        "limitations": limitations,
        "disclaimer": "全市场扫描仅供研究与筛选，不构成投资建议或收益承诺。分层漏斗存在样本选择偏差，任何候选均需独立核验。",
    }


def _build_payload(
    conn,
    settings: dict[str, Any],
    fm_cfg: dict[str, Any],
    trade_date: str,
    generated_at: str,
) -> dict[str, Any]:
    market = pd.read_sql_query("SELECT * FROM fm_market", conn)
    market["symbol"] = market["symbol"].astype(str).str.zfill(6)
    scores = pd.read_sql_query(
        "SELECT s.*, m.name, m.industry, m.board, m.exchange, m.listing_date, m.price, "
        "m.pct_chg, m.amount_cny, m.total_market_cap, m.pe_ttm, m.pb, m.ps_ttm, "
        "m.roe_annualized, m.net_profit_yoy, m.revenue_yoy, m.gross_margin, "
        "m.ocf_to_profit_ytd, m.prescreen_rank FROM fm_scores s "
        "JOIN fm_market m ON m.symbol = s.symbol WHERE s.as_of = ? ORDER BY s.asset_type, s.rank",
        conn,
        params=(trade_date,),
    )
    funnel = _funnel_summary(conn)
    for asset_type in ("stock", "etf"):
        sub = scores[scores["asset_type"] == asset_type]
        funnel[asset_type]["scored"] = int(sub["composite"].notna().sum())
    macro_values = pd.to_numeric(scores.get("macro"), errors="coerce").dropna()
    regime_score = _num(macro_values.iloc[0]) if len(macro_values) else None
    regime = _regime_payload(settings, regime_score, trade_date)
    overview = _market_overview(market)
    display_cfg = fm_cfg.get("report", {})
    top_stock_n = int(display_cfg.get("top_stock_display", 25))
    top_etf_n = int(display_cfg.get("top_etf_display", 20))
    stocks = scores[(scores["asset_type"] == "stock") & scores["rank"].notna()].sort_values("rank")
    etfs = scores[(scores["asset_type"] == "etf") & scores["rank"].notna()].sort_values("rank")
    top_stocks = [
        _record_from_row(row, fm_cfg) for _, row in stocks.head(top_stock_n).iterrows()
    ]
    top_etfs = [
        _record_from_row(row, fm_cfg) for _, row in etfs.head(top_etf_n).iterrows()
    ]
    rules_meta = _methodology(settings, fm_cfg, funnel)
    latest_run = fm_get_meta(conn, "last_snapshot_run", "")
    history_errors = int(
        conn.execute(
            "SELECT COUNT(*) FROM fm_sync_log WHERE run_at=? AND dataset='fm_history' AND status='error'",
            (latest_run,),
        ).fetchone()[0]
    )
    stock_rows = market[market["asset_type"] == "stock"]
    fund_cov = int(stock_rows["notice_date"].notna().sum())
    checks = [
        {
            "name": "全市场名单覆盖",
            "ok": len(stock_rows) == funnel["stock"]["total"] and int((market["asset_type"] == "etf").sum()) == funnel["etf"]["total"],
            "detail": f"A 股 {funnel['stock']['total']} 只 + ETF {funnel['etf']['total']} 只 = {len(market)} 只，已与快照逐行合并。",
        },
        {
            "name": "全市场估值覆盖",
            "ok": int(stock_rows["price"].notna().sum()) >= int(0.95 * len(stock_rows)),
            "detail": f"股票快照有效收盘价 {int(stock_rows['price'].notna().sum())}/{len(stock_rows)}；当日成交额字段 {int((pd.to_numeric(stock_rows['amount_cny'], errors='coerce') > 0).sum())}/{len(stock_rows)} 只有效。",
        },
        {
            "name": "最新财报覆盖",
            "ok": fund_cov >= int(0.90 * len(stock_rows)),
            "detail": f"{fund_cov}/{len(stock_rows)} 只股票有 {fm_get_meta(conn, 'last_report_date', '')} 财报快照；缺少者不进入初筛。",
        },
        {
            "name": "候选历史与深度评分",
            "ok": funnel["stock"]["scored"] + funnel["etf"]["scored"] > 0 and funnel["stock"]["scored"] == funnel["stock"]["history_verified"] and funnel["etf"]["scored"] == funnel["etf"]["history_verified"],
            "detail": f"股票：候选 {funnel['stock']['deep_before_history']} → 历史通过 {funnel['stock']['history_verified']} → 评分 {funnel['stock']['scored']}；ETF：候选 {funnel['etf']['deep_before_history']} → 历史通过 {funnel['etf']['history_verified']} → 评分 {funnel['etf']['scored']}。",
        },
        {
            "name": "候选历史抓取日志",
            "ok": history_errors == 0,
            "detail": f"最近快照轮次（{latest_run or '—'}）历史抓取错误 {history_errors} 条；失败标的若未通过校验会退出并显示“深度校验”原因。",
        },
    ]
    notes = [
        f"快照交易日：{trade_date}；最新法定报告期：{fm_get_meta(conn, 'last_report_date', '')}；名单来自交易所官方文件，行情/估值来自公开接口。",
        "“全市场覆盖”指全量名单、快照、动态过滤与初筛覆盖全市场；深度多维评分只对通过漏斗的候选池执行，不是对全部 7338 只标的逐一回测。",
        "股票初筛的质量/估值分数为行业中性分位；最终综合分中的趋势/资金/风险分在深度候选池内重新排名。",
        "候选历史成交额用未复权收盘价×成交量估算；ETF 资金维度不使用份额变化（无全市场历史份额数据）。",
    ]
    meta = {
        "title": display_cfg.get("title", "系统量化研究平台 · 全市场扫描"),
        "subtitle": display_cfg.get("subtitle", "全 A 股 + 全市场 ETF · 动态过滤 · 分层初筛 · 候选深度评分"),
        "as_of": trade_date,
        "generated_at": generated_at,
        "trade_date": trade_date,
        "report_date": fm_get_meta(conn, "last_report_date", ""),
        "n_stock_total": funnel["stock"]["total"],
        "n_etf_total": funnel["etf"]["total"],
        "n_total": len(market),
        "n_stock_scored": funnel["stock"]["scored"],
        "n_etf_scored": funnel["etf"]["scored"],
        "version": __version__,
        "disclaimer": rules_meta["disclaimer"],
    }
    return to_native(
        {
            "meta": meta,
            "regime": regime,
            "market_overview": overview,
            "funnel": funnel,
            "stocks": top_stocks,
            "etfs": top_etfs,
            "candidate_counts": {
                "stock_scored": funnel["stock"]["scored"],
                "etf_scored": funnel["etf"]["scored"],
            },
            "methodology": rules_meta,
            "data_quality": {"checks": checks, "notes": notes, "history_errors": history_errors},
        }
    )


def _export_fm_csvs(
    conn, fm_cfg: dict[str, Any], payload: dict[str, Any], reports_dir: Path, trade_date: str
) -> None:
    market = pd.read_sql_query("SELECT * FROM fm_market", conn)
    market.to_csv(reports_dir / "full_market_universe.csv", index=False, encoding="utf-8-sig")
    scores = pd.read_sql_query(
        "SELECT s.*, m.name, m.industry, m.price, m.pct_chg, m.amount_cny, m.total_market_cap, "
        "m.pe_ttm, m.pb, m.ps_ttm, m.roe_annualized, m.net_profit_yoy, m.revenue_yoy, "
        "m.gross_margin, m.ocf_to_profit_ytd, m.prescreen_rank, m.exchange, m.board "
        "FROM fm_scores s JOIN fm_market m ON m.symbol=s.symbol WHERE s.as_of=? "
        "ORDER BY s.asset_type, s.rank",
        conn,
        params=(trade_date,),
    )
    scores.to_csv(reports_dir / "full_market_scores.csv", index=False, encoding="utf-8-sig")
    rows: list[dict[str, Any]] = []
    for item in payload["stocks"] + payload["etfs"]:
        dims = {d["key"]: d["score"] for d in item["dimensions"]}
        rows.append(
            {
                "asset_type": item["asset_type"],
                "rank": item["rank"],
                "symbol": item["symbol"],
                "name": item["name"],
                "industry": item["industry"],
                "composite": item["composite"],
                "coverage": item["coverage"],
                "rating": item["rating"],
                **{f"dim_{k}": v for k, v in dims.items()},
                "price": item["price"],
                "pct_chg": item["pct_chg"],
                "amount_cny": item["amount_cny"],
                "total_market_cap": item["total_market_cap"],
                "pe_ttm": item["pe_ttm"],
                "pb": item["pb"],
                "tags": "、".join(item["tags"]),
                "flags": "、".join(item["flags"]),
            }
        )
    pd.DataFrame(rows).to_csv(
        reports_dir / "full_market_top.csv", index=False, encoding="utf-8-sig"
    )


def _top_table_rows(items: list[dict[str, Any]], asset_type: str) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for item in items:
        dims = {d["key"]: d["score"] for d in item["dimensions"]}
        if asset_type == "stock":
            rows.append(
                [
                    item["rank"], item["symbol"], item["name"], item["industry"],
                    item["composite"], item["rating"], dims.get("quality"), dims.get("valuation"),
                    dims.get("trend"), dims.get("flow"), dims.get("risk"), dims.get("macro"),
                    item.get("pe_ttm"), item.get("pb"),
                    item.get("roe_annualized"), "、".join(item["tags"]), "、".join(item["flags"]),
                ]
            )
        else:
            rows.append(
                [
                    item["rank"], item["symbol"], item["name"], item["industry"],
                    item["composite"], item["rating"], dims.get("trend"), dims.get("flow"),
                    dims.get("risk"), dims.get("macro"), item.get("price"), item.get("pct_chg"),
                    item.get("amount_cny", 0) / 1e8 if item.get("amount_cny") is not None else None,
                    "、".join(item["tags"]), "、".join(item["flags"]),
                ]
            )
    return rows


def _build_excel(
    payload: dict[str, Any],
    path: Path,
    all_scores: pd.DataFrame | None = None,
) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "扫描总览"
    ws.sheet_view.showGridLines = False
    meta = payload["meta"]
    _title(ws, meta["title"], f"快照交易日 {meta['trade_date']} ｜ 最新报告期 {meta['report_date']} ｜ 生成 {meta['generated_at']} ｜ {meta['disclaimer']}", 9)
    for col, width in {1: 20, 2: 16, 3: 18, 4: 16, 5: 16, 6: 14, 7: 16, 8: 16, 9: 30}.items():
        ws.column_dimensions[get_column_letter(col)].width = width
    row = 4
    row = _section(ws, row, "一、全市场概览", 9)
    ov = payload["market_overview"]
    overview_rows = [
        ["全市场标的", meta["n_total"], "股票", meta["n_stock_total"], "ETF", meta["n_etf_total"], "深度评分", f"股票 {meta['n_stock_scored']} / ETF {meta['n_etf_scored']}"],
        ["上涨家数(股票)", ov["advancers"], "下跌家数", ov["decliners"], "平盘", ov["unchanged"], "上涨占比", f"{ov['up_ratio']*100:.1f}%" if ov["up_ratio"] is not None else "—"],
        ["股票当日成交额(亿元)", round((ov["total_amount_cny"] or 0) / 1e8, 2), "中位涨跌幅", f"{ov['median_pct_chg']:+.2f}%" if ov["median_pct_chg"] is not None else "—", "近似涨停", ov["limit_up_approx"], "近似跌停", ov["limit_down_approx"]],
        ["市场环境", f"{payload['regime']['label_cn']} {payload['regime']['score']:.1f}分" if payload["regime"]["score"] is not None else "—", "环境仓位系数", f"{payload['regime']['exposure']*100:.0f}%", "PE中位(正)", round(ov["median_pe_positive"], 2) if ov["median_pe_positive"] is not None else "—", "PB中位(正)", round(ov["median_pb_positive"], 2) if ov["median_pb_positive"] is not None else "—"],
    ]
    _write_table(ws, row, ["指标", "数值", "指标", "数值", "指标", "数值", "指标", "数值", "备注"], overview_rows, auto_filter=False, freeze=False)
    row += len(overview_rows) + 3

    row = _section(ws, row, "二、动态过滤漏斗", 9)
    fs = payload["funnel"]["stock"]
    fe = payload["funnel"]["etf"]
    funnel_rows = [
        ["全量名单", fs["total"], fe["total"], ""],
        ["剔除 ST / 风险警示 / 退市整理", fs["excluded_st"], "", "股票"],
        ["剔除上市不足 / 缺少上市日期", fs["excluded_age"], "", "股票"],
        ["剔除停牌 / 当日无成交", fs["excluded_suspended"], fe["excluded_suspended"], ""],
        ["剔除当日成交额低于门槛", fs["excluded_liquidity"], fe["excluded_liquidity"], "股票50m / ETF20m"],
        ["剔除缺少财报/估值快照", fs["excluded_missing"], "", "股票"],
        ["剔除非A股权益ETF（债/货币/商品/海外）", "", fe["excluded_non_equity"], "ETF"],
        ["通过第一层过滤", fs["stage1_eligible"], fe["stage1_eligible"], "初筛池 / ETF过滤池"],
        ["进入深度候选（TopN ∪ 核心池）", fs["deep_before_history"], fe["deep_before_history"], "同步候选历史"],
        ["深度校验未通过", fs["excluded_after_history"], fe["excluded_after_history"], "历史不足/最新缺行情/成交额低"],
        ["历史校验通过", fs["history_verified"], fe["history_verified"], ""],
        ["完成深度评分", fs["scored"], fe["scored"], "进入最终排名"],
    ]
    _write_table(ws, row, ["漏斗环节", "股票数", "ETF数", "说明"], funnel_rows, auto_filter=False, freeze=False)
    row += len(funnel_rows) + 3

    row = _section(ws, row, "三、扫描数据质量检查", 9)
    check_rows = [["通过" if c["ok"] else "需关注", c["name"], c["detail"]] for c in payload["data_quality"]["checks"]]
    _write_table(ws, row, ["状态", "检查项", "说明"], check_rows, auto_filter=False, freeze=False)
    row += len(check_rows) + 3
    ws.cell(row, 1, "口径提示：" + "；".join(payload["data_quality"]["notes"][:3])).font = BODY_FONT
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=9)
    ws.cell(row, 1).alignment = WRAP
    ws.row_dimensions[row].height = 45

    ws_s = wb.create_sheet("股票候选Top")
    ws_s.sheet_view.showGridLines = False
    _title(ws_s, f"全市场股票候选 Top {len(payload['stocks'])}", "综合分是深度候选池内相对分数；质量/估值=全市场行业中性分位，趋势/资金/风险=候选池内分位。", 17)
    stock_rows = _top_table_rows(payload["stocks"], "stock")
    last = _write_table(
        ws_s, 4,
        ["排名", "代码", "名称", "行业", "综合分", "评级", "质量", "估值", "趋势", "资金", "风险", "环境", "PE(TTM)", "PB", "ROE年化%", "标签", "风险提示"],
        stock_rows,
        widths={1: 7, 2: 10, 3: 13, 4: 15, 5: 9, 6: 7, 7: 9, 8: 9, 9: 9, 10: 9, 11: 9, 12: 9, 13: 10, 14: 9, 15: 10, 16: 31, 17: 30},
        formats={5: SCORE_FMT, 7: SCORE_FMT, 8: SCORE_FMT, 9: SCORE_FMT, 10: SCORE_FMT, 11: SCORE_FMT, 12: SCORE_FMT, 13: "0.00", 14: "0.00", 15: "0.0"},
    )
    for col in range(5, 13):
        letter = get_column_letter(col)
        ws_s.conditional_formatting.add(f"{letter}5:{letter}{last}", ColorScaleRule(start_type="num", start_value=20, start_color="F8696B", mid_type="num", mid_value=50, mid_color="FFEB84", end_type="num", end_value=80, end_color="63BE7B"))

    ws_e = wb.create_sheet("ETF候选Top")
    ws_e.sheet_view.showGridLines = False
    _title(ws_e, f"全市场 A 股权益 ETF 候选 Top {len(payload['etfs'])}", "已识别并排除债券/货币/商品/海外 ETF；ETF 资金维度使用成交额与量价代理，不含份额变化。", 15)
    etf_rows = _top_table_rows(payload["etfs"], "etf")
    last = _write_table(
        ws_e, 4,
        ["排名", "代码", "名称", "类别", "综合分", "评级", "趋势", "资金", "风险", "环境", "最新价", "当日涨跌%", "成交额(亿元)", "标签", "风险提示"],
        etf_rows,
        widths={1: 7, 2: 10, 3: 19, 4: 14, 5: 9, 6: 7, 7: 9, 8: 9, 9: 9, 10: 9, 11: 9, 12: 10, 13: 12, 14: 31, 15: 24},
        formats={5: SCORE_FMT, 7: SCORE_FMT, 8: SCORE_FMT, 9: SCORE_FMT, 10: SCORE_FMT, 11: "0.000", 12: "0.00", 13: "0.00"},
    )
    for col in range(5, 11):
        letter = get_column_letter(col)
        ws_e.conditional_formatting.add(f"{letter}5:{letter}{last}", ColorScaleRule(start_type="num", start_value=20, start_color="F8696B", mid_type="num", mid_value=50, mid_color="FFEB84", end_type="num", end_value=80, end_color="63BE7B"))

    ws_a = wb.create_sheet("全部深度评分")
    ws_a.sheet_view.showGridLines = False
    _title(ws_a, "全部深度评分候选", "来自 fm_scores；同一 as_of 的完整评分结果，可按资产类型筛选。", 16)
    all_rows: list[list[Any]] = []
    if all_scores is not None and not all_scores.empty:
        for _, row in all_scores.iterrows():
            raw_symbol = row.get("symbol")
            code_text = symbol_text(raw_symbol) if pd.notna(raw_symbol) else ""
            all_rows.append(
                [
                    "股票" if row.get("asset_type") == "stock" else "ETF",
                    row.get("rank"), code_text, row.get("name"),
                    row.get("industry"), row.get("composite"), row.get("rating"),
                    row.get("quality"), row.get("valuation"),
                    row.get("trend"), row.get("flow"), row.get("risk"),
                    row.get("macro"), row.get("coverage"), row.get("tags"),
                    row.get("flags"),
                ]
            )
    else:
        for item in payload["stocks"] + payload["etfs"]:
            dims = {d["key"]: d["score"] for d in item["dimensions"]}
            all_rows.append(
                [
                    "股票" if item["asset_type"] == "stock" else "ETF",
                    item["rank"], item["symbol"], item["name"], item["industry"],
                    item["composite"], item["rating"], item.get("quality"),
                    item.get("valuation") if item["asset_type"] == "stock" else None,
                    dims.get("trend"), dims.get("flow"), dims.get("risk"),
                    dims.get("macro"), item["coverage"],
                    "、".join(item["tags"]), "、".join(item["flags"]),
                ]
            )
    _write_table(
        ws_a, 4,
        ["资产", "排名", "代码", "名称", "行业/类别", "综合分", "评级", "质量", "估值",
         "趋势", "资金", "风险", "环境", "覆盖率", "标签", "风险提示"],
        all_rows,
        formats={6: SCORE_FMT, 8: SCORE_FMT, 9: SCORE_FMT, 10: SCORE_FMT, 11: SCORE_FMT, 12: SCORE_FMT, 13: SCORE_FMT, 14: "0%"},
        auto_filter=True, freeze=True,
    )

    ws_m = wb.create_sheet("方法与限制")
    ws_m.sheet_view.showGridLines = False
    _title(ws_m, "全市场扫描方法与限制", "分层漏斗比全市场历史回测成本低，也带来选择偏差；请结合限制阅读结果。", 4)
    ws_m.column_dimensions["A"].width = 6
    ws_m.column_dimensions["B"].width = 130
    r = 4
    r = _section(ws_m, r, "股票漏斗规则", 4)
    for i, text in enumerate(payload["methodology"]["stock_rules"], 1):
        ws_m.cell(r, 1, f"{i:02d}").font = BODY_FONT
        ws_m.cell(r, 2, text).font = BODY_FONT
        ws_m.cell(r, 2).alignment = WRAP
        ws_m.row_dimensions[r].height = max(20, 15 * (len(text) // 80 + 1))
        r += 1
    r += 1
    r = _section(ws_m, r, "ETF 漏斗规则", 4)
    for i, text in enumerate(payload["methodology"]["etf_rules"], 1):
        ws_m.cell(r, 1, f"E{i:02d}").font = BODY_FONT
        ws_m.cell(r, 2, text).font = BODY_FONT
        ws_m.cell(r, 2).alignment = WRAP
        ws_m.row_dimensions[r].height = max(20, 15 * (len(text) // 80 + 1))
        r += 1
    r += 1
    r = _section(ws_m, r, "局限与免责声明", 4)
    for i, text in enumerate(payload["methodology"]["limitations"], 1):
        ws_m.cell(r, 1, f"L{i:02d}").font = BODY_FONT
        ws_m.cell(r, 2, text).font = BODY_FONT
        ws_m.cell(r, 2).alignment = WRAP
        ws_m.row_dimensions[r].height = max(20, 15 * (len(text) // 80 + 1))
        r += 1
    wb.save(path)


def _render_fm_dashboard(
    payload: dict[str, Any], settings: dict[str, Any], reports_dir: Path
) -> None:
    paths = settings["paths"]
    template_path = paths.templates_dir / "full_market.html.j2"
    if not template_path.exists():
        raise FileNotFoundError(
            f"缺少全市场仪表盘模板：{template_path}；请先创建 full_market.html.j2"
        )
    env = Environment(
        loader=FileSystemLoader(str(paths.templates_dir)), autoescape=True
    )
    template = env.get_template("full_market.html.j2")
    report_json = json.dumps(
        payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("</", "<\\/")
    html = template.render(report_json=report_json)
    (reports_dir / "full_market.html").write_text(html, encoding="utf-8")


def build_fullmarket_report(
    root: str | Path | None = None,
    *,
    as_of: str | None = None,
    log=print,
) -> dict[str, Any]:
    settings = load_settings(root)
    fm_cfg = load_fullmarket_config(root)
    paths = settings["paths"]
    paths.ensure_directories()
    init_db(paths.db_path)
    conn = connect(paths.db_path)
    init_fm_db(conn)
    try:
        trade_date = fm_get_meta(conn, "last_market_as_of")
        if not trade_date:
            raise RuntimeError("尚无全市场快照，请先运行：python -X utf8 -m quantlab fullmarket sync")
        if as_of and str(as_of) != str(trade_date):
            log(f"[fullmarket] 快照交易日为 {trade_date}，忽略 --as-of {as_of}；如需历史快照请重新同步。")
        # Always recompute scoring from stored snapshots & candidate histories.
        build_fullmarket_scores(root=root, as_of=trade_date, log=log)
        conn.close()
        conn = connect(paths.db_path)
        generated_at = now_iso()
        payload = _build_payload(conn, settings, fm_cfg, str(trade_date), generated_at)
        reports_dir = paths.reports_dir
        write_json(reports_dir / "full_market_summary.json", payload)
        _export_fm_csvs(conn, fm_cfg, payload, reports_dir, str(trade_date))
        all_scores = pd.read_csv(
            reports_dir / "full_market_scores.csv", dtype={"symbol": str}
        )
        _build_excel(payload, reports_dir / "全市场扫描.xlsx", all_scores=all_scores)
        _render_fm_dashboard(payload, settings, reports_dir)
        outputs = [
            "full_market.html",
            "全市场扫描.xlsx",
            "full_market_summary.json",
            "full_market_universe.csv",
            "full_market_scores.csv",
            "full_market_top.csv",
        ]
        log(f"[fullmarket] 报告已生成：{', '.join(outputs)}")
        return {
            "as_of": payload["meta"]["as_of"],
            "generated_at": generated_at,
            "reports_dir": str(reports_dir),
            "outputs": outputs,
            "meta": payload["meta"],
            "regime": payload["regime"],
            "market_overview": payload["market_overview"],
            "funnel": payload["funnel"],
            "top_stocks": payload["stocks"][:5],
            "top_etfs": payload["etfs"][:5],
        }
    finally:
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass


def print_fullmarket_summary(summary: dict[str, Any]) -> None:
    meta = summary["meta"]
    print("=" * 78)
    print(f"{meta['title']} · 快照日 {meta['as_of']}")
    print(
        f"全市场：{meta['n_total']} 只（股票 {meta['n_stock_total']} + ETF {meta['n_etf_total']}）；"
        f"深度评分：股票 {meta['n_stock_scored']}、ETF {meta['n_etf_scored']}"
    )
    regime = summary["regime"]
    regime_score_text = f"{regime['score']:.1f}分" if regime.get("score") is not None else "—"
    print(f"市场环境：{regime['label_cn']} {regime_score_text}，规则仓位系数 {regime['exposure']*100:.0f}%")
    print("股票候选前五：" + "、".join(f"{x['name']}({x['composite']:.1f})" for x in summary["top_stocks"]))
    print("ETF 候选前五：" + "、".join(f"{x['name']}({x['composite']:.1f})" for x in summary["top_etfs"]))
    print(f"报告目录：{summary['reports_dir']}")
    print("=" * 78)
