from __future__ import annotations

import json
import math
import sqlite3
import time
from contextlib import closing
from datetime import date
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from .config import (
    load_fullmarket_config,
    load_settings,
    universe_instruments,
)
from .db import connect, init_db
from .providers.eastmoney import EastMoneyClient
from .providers.fullmarket import (
    FullMarketDataError,
    classify_etf,
    fetch_etf_snapshot,
    fetch_performance_snapshot,
    fetch_stock_universe,
    fetch_tencent_quotes,
    fetch_valuation_snapshot,
    is_st_name,
    latest_report_period,
    resolve_latest_trade_date,
)
from .providers.sina import SinaAdjustClient, attach_total_return_pct
from .scoring import FACTOR_META, rolling_max_drawdown
from .utils import now_iso, to_native


FM_SCHEMA = """
CREATE TABLE IF NOT EXISTS fm_market (
    symbol TEXT PRIMARY KEY,
    asset_type TEXT NOT NULL,
    name TEXT,
    exchange TEXT,
    board TEXT,
    industry TEXT,
    listing_date TEXT,
    asset_class TEXT,
    as_of TEXT,
    is_st INTEGER DEFAULT 0,
    price REAL,
    pct_chg REAL,
    amount_cny REAL,
    turnover_rate REAL,
    total_market_cap REAL,
    pe_ttm REAL,
    pb REAL,
    ps_ttm REAL,
    roe_annualized REAL,
    net_profit_yoy REAL,
    revenue_yoy REAL,
    gross_margin REAL,
    ocf_to_profit_ytd REAL,
    report_date TEXT,
    notice_date TEXT,
    exclusion_reason TEXT,
    stage TEXT,
    eligible INTEGER DEFAULT 0,
    prescreen_quality REAL,
    prescreen_value REAL,
    prescreen_score REAL,
    prescreen_rank INTEGER,
    deep_selected INTEGER DEFAULT 0,
    updated_at TEXT
);

CREATE TABLE IF NOT EXISTS fm_history (
    symbol TEXT NOT NULL,
    date TEXT NOT NULL,
    open REAL, high REAL, low REAL,
    close_raw REAL, close_adj REAL,
    volume REAL, amount REAL, pct_chg REAL,
    source TEXT,
    updated_at TEXT,
    PRIMARY KEY (symbol, date)
);

CREATE TABLE IF NOT EXISTS fm_scores (
    symbol TEXT NOT NULL,
    as_of TEXT NOT NULL,
    asset_type TEXT NOT NULL,
    rank INTEGER,
    composite REAL,
    coverage REAL,
    rating TEXT,
    quality REAL,
    valuation REAL,
    trend REAL,
    flow REAL,
    risk REAL,
    macro REAL,
    tags TEXT,
    flags TEXT,
    factors_json TEXT,
    updated_at TEXT,
    PRIMARY KEY (symbol, as_of)
);

CREATE TABLE IF NOT EXISTS fm_sync_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_at TEXT NOT NULL,
    dataset TEXT NOT NULL,
    symbol TEXT,
    status TEXT NOT NULL,
    rows INTEGER NOT NULL DEFAULT 0,
    message TEXT
);

CREATE TABLE IF NOT EXISTS fm_meta (
    key TEXT PRIMARY KEY,
    value TEXT
);

CREATE INDEX IF NOT EXISTS idx_fm_history_date ON fm_history(date);
CREATE INDEX IF NOT EXISTS idx_fm_scores_asof ON fm_scores(as_of);
"""


FM_MARKET_COLUMNS: list[str] = [
    "symbol", "asset_type", "name", "exchange", "board", "industry",
    "listing_date", "asset_class", "as_of", "is_st", "price", "pct_chg",
    "amount_cny", "turnover_rate", "total_market_cap", "pe_ttm", "pb",
    "ps_ttm", "roe_annualized", "net_profit_yoy", "revenue_yoy",
    "gross_margin", "ocf_to_profit_ytd", "report_date", "notice_date",
    "exclusion_reason", "stage", "eligible", "prescreen_quality",
    "prescreen_value", "prescreen_score", "prescreen_rank", "deep_selected",
    "updated_at",
]

FM_HISTORY_COLUMNS: list[str] = [
    "symbol", "date", "open", "high", "low", "close_raw", "close_adj",
    "volume", "amount", "pct_chg", "source", "updated_at",
]

FM_SCORE_COLUMNS: list[str] = [
    "symbol", "as_of", "asset_type", "rank", "composite", "coverage", "rating",
    "quality", "valuation", "trend", "flow", "risk", "macro", "tags", "flags",
    "factors_json", "updated_at",
]

FM_FACTOR_META: dict[str, dict[str, str]] = {
    **FACTOR_META,
    "roe_annualized": {
        "label": "年化加权ROE", "fmt": "pct_points",
        "hint": "最新报告期加权ROE × 4 / 报告季度数，行业中性分位",
    },
    "net_profit_yoy": {
        "label": "归母净利润同比", "fmt": "pct_points",
        "hint": "最新报告期累计归母净利润同比，行业中性分位",
    },
    "revenue_yoy": {
        "label": "营业收入同比", "fmt": "pct_points",
        "hint": "最新报告期累计营业收入同比，行业中性分位",
    },
    "gross_margin": {
        "label": "销售毛利率", "fmt": "pct_points",
        "hint": "最新报告期累计销售毛利率，行业中性分位",
    },
    "ocf_to_profit_ytd": {
        "label": "经营现金流/净利润", "fmt": "ratio",
        "hint": "最新报告期每股经营现金流 ÷ 每股收益（累计口径）",
    },
    "pe_ttm": {
        "label": "PE(TTM)", "fmt": "number",
        "hint": "全市场快照 PE；行业内低估值更优，非正 PE 记 0 分",
    },
    "pb": {
        "label": "PB(MRQ)", "fmt": "number",
        "hint": "全市场快照 PB；行业内低估值更优，非正 PB 记 0 分",
    },
    "ps_ttm": {
        "label": "PS(TTM)", "fmt": "number",
        "hint": "全市场快照 PS；行业内低估值更优，非正 PS 记 0 分",
    },
    "amount_20d": {
        "label": "20日日均成交额(估)", "fmt": "amount",
        "hint": "近20个交易日未复权收盘价×成交量估计的日均成交额；单位亿元",
    },
    "regime_score": {
        "label": "市场环境评分", "fmt": "score",
        "hint": "与核心系统一致的市场状态评分（沪深300趋势/动量/宽度/波动）",
    },
}


DIMENSION_LABELS: dict[str, str] = {
    "quality": "基本面质量",
    "valuation": "估值性价比",
    "trend": "趋势动量",
    "flow": "资金情绪",
    "risk": "风险质量",
    "macro": "宏观环境",
}


def init_fm_db(conn: sqlite3.Connection) -> None:
    conn.executescript(FM_SCHEMA)
    conn.commit()


def _upsert_fm(
    conn: sqlite3.Connection, table: str, rows: list[dict[str, Any]], columns: list[str]
) -> int:
    if not rows:
        return 0
    sql = (
        f"INSERT OR REPLACE INTO {table} ({', '.join(columns)}) "
        f"VALUES ({', '.join(['?'] * len(columns))})"
    )
    payload = [tuple(_clean(row.get(col)) for col in columns) for row in rows]
    conn.executemany(sql, payload)
    return len(payload)


def _clean(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (np.floating, float)) and not math.isfinite(float(value)):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def _fm_log(
    conn: sqlite3.Connection,
    *,
    run_at: str,
    dataset: str,
    symbol: str | None,
    status: str,
    rows: int = 0,
    message: str = "",
) -> None:
    conn.execute(
        "INSERT INTO fm_sync_log(run_at, dataset, symbol, status, rows, message) "
        "VALUES (?,?,?,?,?,?)",
        (run_at, dataset, symbol, status, int(rows), str(message)[:1000]),
    )


def fm_set_meta(conn: sqlite3.Connection, key: str, value: Any) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO fm_meta(key, value) VALUES (?,?)", (key, str(value))
    )


def fm_get_meta(conn: sqlite3.Connection, key: str, default: Any = None) -> Any:
    row = conn.execute("SELECT value FROM fm_meta WHERE key = ?", (key,)).fetchone()
    return row[0] if row else default


# ---------------------------------------------------------------------------
# Cross-sectional scoring helpers
# ---------------------------------------------------------------------------


def _numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)


def neutral_rank_score(
    values: pd.Series,
    groups: pd.Series,
    *,
    direction: int,
    min_group: int = 5,
) -> pd.Series:
    """Industry-neutral percentile score (0–100).

    If an industry has at least ``min_group`` valid names, rank inside that
    industry; otherwise fall back to the overall cross-section. For direction=-1
    (lower is better), non-positive present values (e.g. negative PE) score 0.
    Missing values remain NaN so they reduce factor coverage instead of being
    silently treated as neutral.
    """
    s = _numeric(values).astype(float)
    work = s.where(s > 0) if direction < 0 else s
    out = pd.Series(np.nan, index=s.index, dtype=float)
    valid_all = work.notna()
    nall = int(valid_all.sum())
    if nall > 1:
        ranks = work.rank(method="average")
        z = (ranks - 1.0) / (nall - 1.0)
        out.loc[:] = 100.0 * z if direction > 0 else 100.0 * (1.0 - z)
    elif nall == 1:
        out.loc[valid_all] = 50.0
    group_key = pd.Series(groups, index=s.index).fillna("__未知__").astype(str)
    for _group, positions in group_key.groupby(group_key).groups.items():
        idx = list(positions)
        sub = work.loc[idx]
        n = int(sub.notna().sum())
        if n >= min_group and n > 1:
            ranks = sub.rank(method="average")
            z = (ranks - 1.0) / (n - 1.0)
            out.loc[idx] = 100.0 * z if direction > 0 else 100.0 * (1.0 - z)
    if direction < 0:
        out = out.mask(s.notna() & ~valid_all, 0.0)
    return out.where(s.notna())


def _combine_factor_scores(
    scores: dict[str, pd.Series],
    weights: dict[str, float],
    *,
    min_coverage: float,
) -> tuple[pd.Series, pd.Series]:
    index = next(iter(scores.values())).index
    total = float(sum(weights.values()))
    numerator = pd.Series(0.0, index=index, dtype=float)
    denominator = pd.Series(0.0, index=index, dtype=float)
    for factor, weight in weights.items():
        panel = scores[factor].astype(float)
        numerator = numerator.add(panel.fillna(0.0) * float(weight), fill_value=0.0)
        denominator = denominator.add(panel.notna().astype(float) * float(weight), fill_value=0.0)
    coverage = denominator / total if total else denominator
    score = numerator / denominator.where(denominator > 0)
    score = score.where(coverage >= min_coverage)
    return score, coverage


def add_stock_prescreen_scores(df: pd.DataFrame, fm_cfg: dict[str, Any]) -> pd.DataFrame:
    """Attach full-market, industry-neutral quality/valuation scores to stocks."""
    cfg = fm_cfg["scoring"]
    min_group = int(fm_cfg["stock"].get("industry_min_group", 5))
    min_dim = float(cfg.get("min_dim_coverage", 0.5))
    out = df.copy()
    groups = out["industry"] if "industry" in out.columns else pd.Series("", index=out.index)
    quality_scores: dict[str, pd.Series] = {}
    for factor in cfg["quality_factors"]:
        score = neutral_rank_score(out[factor], groups, direction=1, min_group=min_group)
        quality_scores[factor] = score
        out[f"q_score_{factor}"] = score
    valuation_scores: dict[str, pd.Series] = {}
    for factor in cfg["valuation_factors"]:
        score = neutral_rank_score(out[factor], groups, direction=-1, min_group=min_group)
        valuation_scores[factor] = score
        out[f"v_score_{factor}"] = score
    q_dim, q_cov = _combine_factor_scores(
        quality_scores, cfg["quality_factors"], min_coverage=min_dim
    )
    v_dim, v_cov = _combine_factor_scores(
        valuation_scores, cfg["valuation_factors"], min_coverage=min_dim
    )
    out["prescreen_quality"] = q_dim
    out["prescreen_value"] = v_dim
    out["prescreen_quality_coverage"] = q_cov
    out["prescreen_valuation_coverage"] = v_cov
    pre_weights = fm_cfg["stock"].get("prescreen_weights", {"quality": 0.45, "valuation": 0.55})
    pre_num = q_dim.fillna(0.0) * float(pre_weights.get("quality", 0.45))
    pre_num = pre_num.add(v_dim.fillna(0.0) * float(pre_weights.get("valuation", 0.55)), fill_value=0.0)
    pre_den = q_dim.notna().astype(float) * float(pre_weights.get("quality", 0.45))
    pre_den = pre_den.add(v_dim.notna().astype(float) * float(pre_weights.get("valuation", 0.55)), fill_value=0.0)
    coverage = pre_den / sum(float(v) for v in pre_weights.values())
    pre_score = pre_num / pre_den.where(pre_den > 0)
    out["prescreen_score"] = pre_score.where(coverage >= 0.5)
    out["prescreen_coverage"] = coverage
    return out


# ---------------------------------------------------------------------------
# Full-market snapshot sync
# ---------------------------------------------------------------------------


def _empty_quote_row() -> dict[str, Any]:
    return {
        "quote_name": "",
        "price": np.nan,
        "prev_close": np.nan,
        "open": np.nan,
        "volume_lots": np.nan,
        "pct_chg": np.nan,
        "high": np.nan,
        "low": np.nan,
        "amount_cny": 0.0,
        "turnover_rate": np.nan,
        "pe_ttm": np.nan,
        "total_market_cap_yi": np.nan,
        "pb": np.nan,
    }


def _build_stock_market_frame(
    settings: dict[str, Any],
    fm_cfg: dict[str, Any],
    *,
    stocks: list[dict[str, Any]],
    valuations: pd.DataFrame,
    performance: pd.DataFrame,
    quotes: dict[str, dict[str, Any]],
    missing_quote_symbols: set[str] | None = None,
    trade_date: str,
    report_date: str,
    run_at: str,
) -> pd.DataFrame:
    stocks_df = pd.DataFrame(stocks)
    if stocks_df.empty:
        return stocks_df
    stocks_df["symbol"] = stocks_df["symbol"].astype(str).str.zfill(6)
    val = valuations.copy()
    if not val.empty:
        val = val.rename(
            columns={
                "SECURITY_CODE": "symbol",
                "SECURITY_NAME_ABBR": "val_name",
                "BOARD_NAME": "val_industry",
                "CLOSE_PRICE": "val_price",
                "CHANGE_RATE": "val_pct_chg",
                "TOTAL_MARKET_CAP": "total_market_cap",
                "PE_TTM": "pe_ttm",
                "PB_MRQ": "pb",
                "PS_TTM": "ps_ttm",
            }
        )
        val["symbol"] = val["symbol"].astype(str).str.zfill(6)
        keep = [
            "symbol", "val_name", "val_industry", "val_price", "val_pct_chg",
            "total_market_cap", "pe_ttm", "pb", "ps_ttm",
        ]
        val = val[[c for c in keep if c in val.columns]].drop_duplicates("symbol")
        for col in ("val_price", "val_pct_chg", "total_market_cap", "pe_ttm", "pb", "ps_ttm"):
            if col in val.columns:
                val[col] = pd.to_numeric(val[col], errors="coerce")
    perf = performance.copy()
    if not perf.empty:
        perf = perf.rename(
            columns={
                "SECURITY_CODE": "symbol",
                "NOTICE_DATE": "notice_date",
                "WEIGHTAVG_ROE": "roe_weighted",
                "YSTZ": "revenue_yoy",
                "SJLTZ": "net_profit_yoy",
                "XSMLL": "gross_margin",
                "MGJYXJJE": "ocf_per_share",
                "BASIC_EPS": "eps",
                "PUBLISHNAME": "perf_industry",
            }
        )
        perf["symbol"] = perf["symbol"].astype(str).str.zfill(6)
        perf_cols = [
            "symbol", "notice_date", "roe_weighted", "revenue_yoy",
            "net_profit_yoy", "gross_margin", "ocf_per_share", "eps",
            "perf_industry",
        ]
        perf = perf[[c for c in perf_cols if c in perf.columns]].drop_duplicates("symbol")
        for col in ("roe_weighted", "revenue_yoy", "net_profit_yoy", "gross_margin", "ocf_per_share", "eps"):
            if col in perf.columns:
                perf[col] = pd.to_numeric(perf[col], errors="coerce")
    qdf = pd.DataFrame.from_dict(quotes, orient="index")
    if not qdf.empty:
        qdf.index.name = "symbol"
        qdf = qdf.reset_index()
        qdf = qdf.rename(
            columns={
                "quote_name": "q_name", "price": "q_price", "pct_chg": "q_pct_chg",
                "amount_cny": "q_amount_cny", "turnover_rate": "q_turnover_rate",
                "total_market_cap_yi": "q_mcap_yi", "pb": "q_pb", "pe_ttm": "q_pe_ttm",
            }
        )
        qdf = qdf[
            [
                "symbol", "q_name", "q_price", "q_pct_chg", "q_amount_cny",
                "q_turnover_rate", "q_mcap_yi", "q_pb", "q_pe_ttm",
            ]
        ]
    else:
        qdf = pd.DataFrame(columns=["symbol"])
    df = stocks_df.merge(val, on="symbol", how="left").merge(perf, on="symbol", how="left")
    df = df.merge(qdf, on="symbol", how="left")
    for col in ("q_price", "q_pct_chg", "q_amount_cny", "q_turnover_rate", "q_pb", "q_pe_ttm"):
        if col not in df.columns:
            df[col] = np.nan
    df["name"] = df["name"].astype(str).str.strip()
    official_industry = df["industry"].fillna("").astype(str).str.strip()
    val_industry = df["val_industry"].fillna("").astype(str).str.strip()
    perf_industry = df["perf_industry"].fillna("").astype(str).str.strip()
    df["industry"] = val_industry.where(
        val_industry.ne(""), perf_industry.where(perf_industry.ne(""), official_industry)
    )
    df["is_st"] = (
        df["name"].map(is_st_name)
        | df.get("val_name", pd.Series("", index=df.index)).fillna("").map(is_st_name)
        | df.get("q_name", pd.Series("", index=df.index)).fillna("").map(is_st_name)
    )
    df["listing_date"] = pd.to_datetime(df["listing_date"], errors="coerce")
    df["age_days"] = (pd.Timestamp(trade_date) - df["listing_date"]).dt.days
    df["price"] = pd.to_numeric(df.get("val_price"), errors="coerce")
    df["price"] = df["price"].where(df["price"].notna(), pd.to_numeric(df.get("q_price"), errors="coerce"))
    df["pct_chg"] = pd.to_numeric(df.get("val_pct_chg"), errors="coerce")
    df["pct_chg"] = df["pct_chg"].where(df["pct_chg"].notna(), pd.to_numeric(df.get("q_pct_chg"), errors="coerce"))
    df["amount_cny"] = pd.to_numeric(df.get("q_amount_cny"), errors="coerce").fillna(0.0)
    df["turnover_rate"] = pd.to_numeric(df.get("q_turnover_rate"), errors="coerce")
    q = int(pd.Timestamp(report_date).month // 3)
    df["roe_annualized"] = pd.to_numeric(df.get("roe_weighted"), errors="coerce") * 4.0 / max(q, 1)
    eps = pd.to_numeric(df.get("eps"), errors="coerce")
    ocf_ps = pd.to_numeric(df.get("ocf_per_share"), errors="coerce")
    df["ocf_to_profit_ytd"] = ocf_ps.div(eps.where(eps > 0))
    for col in ("revenue_yoy", "net_profit_yoy", "gross_margin"):
        df[col] = pd.to_numeric(df.get(col), errors="coerce")
    df["report_date"] = report_date if not perf.empty else None
    min_days = int(fm_cfg["stock"]["min_listing_days"])
    min_amount = float(fm_cfg["stock"]["min_amount_cny"])
    missing_quotes = missing_quote_symbols or set()
    reasons: list[str] = []
    for row in df.itertuples(index=False):
        price = getattr(row, "price", np.nan)
        amount = getattr(row, "amount_cny", 0.0)
        if bool(getattr(row, "is_st", False)):
            reasons.append("ST/风险警示或退市整理")
        elif pd.isna(getattr(row, "listing_date", pd.NaT)) or pd.isna(getattr(row, "age_days", np.nan)):
            reasons.append("缺少上市日期")
        elif float(getattr(row, "age_days", 0)) < min_days:
            reasons.append(f"上市不足{min_days}天")
        elif str(getattr(row, "symbol", "")).zfill(6) in missing_quotes:
            reasons.append("行情抓取缺失")
        elif (not pd.notna(price)) or price <= 0 or (not pd.notna(amount)) or amount <= 0 or pd.isna(getattr(row, "q_price", np.nan)):
            reasons.append("停牌/当日无成交")
        elif amount < min_amount:
            reasons.append(f"当日成交额低于{min_amount / 1e8:.2f}亿元")
        elif pd.isna(getattr(row, "val_price", np.nan)):
            reasons.append("缺少行情/估值快照")
        elif pd.isna(getattr(row, "notice_date", None)):
            reasons.append("缺少最新财报")
        else:
            reasons.append("")
    df["exclusion_reason"] = reasons
    df["stage"] = np.where(df["exclusion_reason"].eq(""), "eligible", "excluded")
    df["eligible"] = df["exclusion_reason"].eq("").astype(int)
    df["prescreen_quality"] = np.nan
    df["prescreen_value"] = np.nan
    df["prescreen_score"] = np.nan
    df["prescreen_rank"] = np.nan
    df["deep_selected"] = 0
    df["asset_type"] = "stock"
    df["asset_class"] = "a_share"
    df["board"] = df["board"].fillna("")
    df["as_of"] = trade_date
    df["updated_at"] = run_at
    # Score only stocks that passed the first-stage filters.
    passed_idx = df.index[df["eligible"].eq(1)]
    if len(passed_idx):
        scored = add_stock_prescreen_scores(df.loc[passed_idx].copy(), fm_cfg)
        for col in (
            "prescreen_quality", "prescreen_value", "prescreen_score",
            "q_score_roe_annualized", "q_score_net_profit_yoy",
            "q_score_revenue_yoy", "q_score_gross_margin",
            "q_score_ocf_to_profit_ytd", "v_score_pe_ttm", "v_score_pb",
            "v_score_ps_ttm",
        ):
            if col in scored.columns:
                df.loc[passed_idx, col] = scored[col]
        # No usable quality or valuation factor -> excluded at prescreen.
        bad = df.loc[passed_idx, "prescreen_score"].isna()
        bad_idx = passed_idx[bad.to_numpy()]
        df.loc[bad_idx, "exclusion_reason"] = "缺少可用质量/估值因子"
        df.loc[bad_idx, "stage"] = "excluded"
        df.loc[bad_idx, "eligible"] = 0
    elig = df["eligible"].eq(1) & df["prescreen_score"].notna()
    df.loc[elig, "prescreen_rank"] = (
        df.loc[elig, "prescreen_score"].rank(method="min", ascending=False).astype(int)
    )
    deep_n = int(fm_cfg["stock"].get("deep_candidates", 120))
    ranked = df.loc[elig].sort_values("prescreen_score", ascending=False)
    deep_symbols = set(ranked.head(deep_n)["symbol"].tolist())
    if fm_cfg["stock"].get("include_core_watchlist", True):
        core = set(universe_instruments(settings["universe"]).keys()) & set(
            df.loc[elig, "symbol"].tolist()
        )
        core = {c for c in core if c in set(symbols_for_type_safe(settings, "stock"))}
        deep_symbols |= core
    df["deep_selected"] = df["symbol"].isin(deep_symbols).astype(int)
    df.loc[df["deep_selected"].eq(1), "stage"] = "deep_candidate"
    df["prescreen_score"] = pd.to_numeric(df["prescreen_score"], errors="coerce")
    df["prescreen_rank"] = pd.to_numeric(df["prescreen_rank"], errors="coerce").astype("Int64")
    return df


def symbols_for_type_safe(settings: dict[str, Any], asset_type: str) -> list[str]:
    key = "etfs" if asset_type == "etf" else "stocks"
    return [str(row["symbol"]).zfill(6) for row in settings["universe"].get(key, [])]


def _build_etf_market_frame(
    settings: dict[str, Any],
    fm_cfg: dict[str, Any],
    etfs: list[dict[str, Any]],
    trade_date: str,
    run_at: str,
) -> pd.DataFrame:
    df = pd.DataFrame(etfs).drop_duplicates("symbol").copy()
    if df.empty:
        return df
    df["symbol"] = df["symbol"].astype(str).str.zfill(6)
    df["asset_type"] = "etf"
    df["board"] = "ETF"
    df["industry"] = "A股权益ETF"
    df["listing_date"] = None
    df["is_st"] = False
    df["price"] = pd.to_numeric(df.get("price"), errors="coerce")
    df["pct_chg"] = pd.to_numeric(df.get("pct_chg"), errors="coerce")
    df["amount_cny"] = pd.to_numeric(df.get("amount_cny"), errors="coerce").fillna(0.0)
    df["volume"] = pd.to_numeric(df.get("volume"), errors="coerce")
    rules = fm_cfg.get("etf_exclude", [])
    include_keywords = fm_cfg.get("etf_include_keywords", [])
    classified = df["name"].map(
        lambda n: classify_etf(str(n), rules, include_keywords)
    )
    df["asset_class"] = [item[0] for item in classified]
    class_reasons = [item[1] for item in classified]
    min_amount = float(fm_cfg["etf"]["min_amount_cny"])
    reasons: list[str] = []
    for idx, row in enumerate(df.itertuples(index=False)):
        if row.asset_class != "a_equity":
            reasons.append(class_reasons[idx] or "非A股权益ETF")
        elif not pd.notna(row.price) or float(row.price) <= 0 or not pd.notna(row.amount_cny) or float(row.amount_cny) <= 0:
            reasons.append("停牌/当日无成交")
        elif float(row.amount_cny) < min_amount:
            reasons.append(f"当日成交额低于{min_amount / 1e8:.1f}亿元")
        else:
            reasons.append("")
    df["exclusion_reason"] = reasons
    df["eligible"] = df["exclusion_reason"].eq("").astype(int)
    df["stage"] = np.where(df["eligible"].eq(1), "eligible", "excluded")
    df["prescreen_rank"] = np.nan
    elig = df["eligible"].eq(1)
    df.loc[elig, "prescreen_rank"] = (
        df.loc[elig, "amount_cny"].rank(method="min", ascending=False).astype(int)
    )
    deep_n = int(fm_cfg["etf"].get("deep_candidates", 80))
    ranked = df.loc[elig].sort_values("amount_cny", ascending=False)
    deep_symbols = set(ranked.head(deep_n)["symbol"].tolist())
    if fm_cfg["etf"].get("include_core_watchlist", True):
        core = set(symbols_for_type_safe(settings, "etf")) & set(
            df.loc[elig, "symbol"].tolist()
        )
        deep_symbols |= core
    df["deep_selected"] = df["symbol"].isin(deep_symbols).astype(int)
    df.loc[df["deep_selected"].eq(1), "stage"] = "deep_candidate"
    df["as_of"] = trade_date
    df["updated_at"] = run_at
    df["prescreen_rank"] = pd.to_numeric(df["prescreen_rank"], errors="coerce").astype("Int64")
    for col in (
        "turnover_rate", "total_market_cap", "pe_ttm", "pb", "ps_ttm",
        "roe_annualized", "net_profit_yoy", "revenue_yoy", "gross_margin",
        "ocf_to_profit_ytd", "report_date", "notice_date", "prescreen_quality",
        "prescreen_value", "prescreen_score",
    ):
        if col not in df.columns:
            df[col] = np.nan
    return df


def _funnel_summary(conn: sqlite3.Connection, as_of: str | None = None) -> dict[str, Any]:
    rows = conn.execute(
        "SELECT symbol,asset_type,stage,eligible,deep_selected,exclusion_reason FROM fm_market"
    ).fetchall()
    market = pd.DataFrame([dict(row) for row in rows])
    if market.empty:
        return {}

    def _counts(asset_type: str) -> dict[str, Any]:
        sub = market[market["asset_type"] == asset_type]
        reason = sub["exclusion_reason"].fillna("").astype(str)
        history_reason = reason.str.startswith("深度校验")
        snapshot_reason = reason.where(~history_reason, "")
        out: dict[str, Any] = {
            "total": int(len(sub)),
            "stage1_eligible": int(snapshot_reason.eq("").sum()),
            "deep_selected": int(sub["deep_selected"].fillna(0).astype(int).sum()),
            "excluded_after_history": int(
                (history_reason & sub["deep_selected"].fillna(0).astype(int).eq(0)).sum()
            ),
        }
        out["deep_before_history"] = out["deep_selected"] + out["excluded_after_history"]
        out["history_verified"] = out["deep_selected"]
        if asset_type == "stock":
            out.update(
                {
                    "excluded_st": int(snapshot_reason.str.contains("ST|风险警示|退市整理").sum()),
                    "excluded_age": int(snapshot_reason.str.contains("上市不足|缺少上市日期").sum()),
                    "excluded_suspended": int(snapshot_reason.str.contains("停牌|无成交").sum()),
                    "excluded_liquidity": int(snapshot_reason.str.contains("成交额低于").sum()),
                    "excluded_missing": int(snapshot_reason.str.contains("缺少").sum() - snapshot_reason.str.contains("缺少上市日期").sum()),
                }
            )
        else:
            out.update(
                {
                    "excluded_non_equity": int(snapshot_reason.str.contains("非A股权益ETF").sum()),
                    "excluded_suspended": int(snapshot_reason.str.contains("停牌|无成交").sum()),
                    "excluded_liquidity": int(snapshot_reason.str.contains("成交额低于").sum()),
                }
            )
        return out

    return {"stock": _counts("stock"), "etf": _counts("etf")}


def sync_fullmarket(
    root: str | Path | None = None,
    *,
    as_of: str | None = None,
    refresh_history: bool = False,
    skip_history: bool = False,
    stock_deep: int | None = None,
    etf_deep: int | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Sync the full-market universe, bulk snapshots, funnel and candidate histories."""
    settings = load_settings(root)
    fm_cfg = load_fullmarket_config(root)
    if stock_deep is not None:
        fm_cfg["stock"]["deep_candidates"] = int(stock_deep)
    if etf_deep is not None:
        fm_cfg["etf"]["deep_candidates"] = int(etf_deep)
    paths = settings["paths"]
    paths.ensure_directories()
    init_db(paths.db_path)
    conn = connect(paths.db_path)
    init_fm_db(conn)
    run_at = now_iso()
    as_of = as_of or date.today().isoformat()
    sync_cfg = settings["strategy"].get("sync", {})
    summary: dict[str, Any] = {
        "as_of": as_of,
        "run_at": run_at,
        "warnings": [],
        "failures": [],
    }
    log(f"[fullmarket] 全市场同步开始：{as_of}")
    try:
        em = EastMoneyClient(
            timeout=float(sync_cfg.get("request_timeout_seconds", 25)),
            retries=int(sync_cfg.get("request_retries", 3)),
            pause=0.15,
        )
        trade_date = resolve_latest_trade_date(em, as_of)
        report_date = latest_report_period(trade_date)
        summary["trade_date"] = trade_date
        summary["report_date"] = report_date
        log(f"[fullmarket] 最近交易日 {trade_date}；最新法定报告期 {report_date}")
        log("[fullmarket] 拉取沪深北交易所全量股票名单与新浪 ETF 列表…")
        stocks = fetch_stock_universe(log=log)
        etfs = fetch_etf_snapshot()
        log(f"[fullmarket] ETF 列表 {len(etfs)} 只；拉取全市场估值、财报快照与批量行情…")
        valuations = fetch_valuation_snapshot(em, trade_date)
        performance = fetch_performance_snapshot(em, report_date, trade_date)
        quotes, quote_errors = fetch_tencent_quotes(
            [(s["symbol"], s["exchange"]) for s in stocks]
        )
        if quote_errors:
            summary["warnings"].extend(quote_errors[:20])
        requested_quotes = {str(s["symbol"]).zfill(6) for s in stocks}
        missing_quotes = sorted(requested_quotes - set(quotes))
        if missing_quotes:
            log(f"[fullmarket] 首轮腾讯行情缺失 {len(missing_quotes)} 只，缩小批次补抓一次…")
            exchange_by_symbol = {str(s["symbol"]).zfill(6): s.get("exchange", "") for s in stocks}
            retry_quotes, retry_errors = fetch_tencent_quotes(
                [(symbol, exchange_by_symbol.get(symbol, "")) for symbol in missing_quotes],
                batch_size=100,
                pause=0.35,
                retries=2,
            )
            quotes.update(retry_quotes)
            if retry_errors:
                summary["warnings"].extend(retry_errors[:20])
            missing_quotes = sorted(requested_quotes - set(quotes))
        if missing_quotes:
            failure_text = (
                f"腾讯批量行情缺失 {len(missing_quotes)} 只（"
                + "、".join(missing_quotes[:20])
                + ("…" if len(missing_quotes) > 20 else "")
                + "），这些标的标记为“行情抓取缺失”，不当作停牌"
            )
            summary["failures"].append(failure_text)
            summary["warnings"].append(failure_text)
            log(f"[fullmarket] {failure_text}")
        log(
            f"[fullmarket] 快照：股票 {len(stocks)}，估值 {len(valuations)} 行，"
            f"财报 {len(performance)} 行，腾讯行情 {len(quotes)} 只，ETF {len(etfs)}"
        )
        stock_df = _build_stock_market_frame(
            settings,
            fm_cfg,
            stocks=stocks,
            valuations=valuations,
            performance=performance,
            quotes=quotes,
            missing_quote_symbols=set(missing_quotes),
            trade_date=trade_date,
            report_date=report_date,
            run_at=run_at,
        )
        etf_df = _build_etf_market_frame(settings, fm_cfg, etfs, trade_date, run_at)
        combined = pd.concat([stock_df, etf_df], ignore_index=True, sort=False)
        for col in FM_MARKET_COLUMNS:
            if col not in combined.columns:
                combined[col] = None
        rows = combined[FM_MARKET_COLUMNS].to_dict("records")
        conn.execute("DELETE FROM fm_market")
        written = _upsert_fm(conn, "fm_market", rows, FM_MARKET_COLUMNS)
        for dataset, count in (
            ("universe_stock", len(stocks)),
            ("universe_etf", len(etfs)),
            ("valuation_snapshot", len(valuations)),
            ("performance_snapshot", len(performance)),
            ("quotes_bulk", len(quotes)),
            ("market_snapshot", written),
        ):
            _fm_log(
                conn, run_at=run_at, dataset=dataset, symbol=None, status="ok",
                rows=count, message=f"全市场快照 {trade_date}",
            )
        if missing_quotes:
            _fm_log(
                conn, run_at=run_at, dataset="quotes_bulk", symbol=None,
                status="error", rows=len(missing_quotes),
                message=f"腾讯行情缺失 {len(missing_quotes)} 只：{'、'.join(missing_quotes[:20])}",
            )
        fm_set_meta(conn, "last_market_as_of", trade_date)
        fm_set_meta(conn, "last_report_date", report_date)
        fm_set_meta(conn, "last_snapshot_at", run_at)
        fm_set_meta(conn, "last_snapshot_run", run_at)
        conn.commit()
        funnel = _funnel_summary(conn)
        summary["funnel"] = funnel
        log(
            "[fullmarket] 快照与初筛完成：股票通过 {s}/{st}，ETF 通过 {e}/{et}；"
            "深度候选 股票 {sd}、ETF {ed}".format(
                s=funnel["stock"]["stage1_eligible"], st=funnel["stock"]["total"],
                e=funnel["etf"]["stage1_eligible"], et=funnel["etf"]["total"],
                sd=funnel["stock"]["deep_selected"], ed=funnel["etf"]["deep_selected"],
            )
        )
        if not skip_history:
            hist = sync_candidate_history(
                conn, settings, fm_cfg, run_at=run_at, trade_date=trade_date,
                refresh_history=refresh_history, log=log,
            )
            summary["history"] = hist
            funnel = _funnel_summary(conn)
            summary["funnel"] = funnel
        fm_set_meta(conn, "last_fullmarket_sync_at", run_at)
        fm_set_meta(conn, "last_fullmarket_as_of", trade_date)
        conn.commit()
        summary["funnel"] = _funnel_summary(conn)
        summary["fm_market_rows"] = int(conn.execute("SELECT COUNT(*) FROM fm_market").fetchone()[0])
        summary["fm_history_rows"] = int(conn.execute("SELECT COUNT(*) FROM fm_history").fetchone()[0])
        summary["failures_count"] = len(summary["failures"])
        summary["warnings_count"] = len(summary["warnings"])
        log(
            f"[fullmarket] 同步完成：行情快照 {summary['fm_market_rows']} 行，"
            f"候选历史 {summary['fm_history_rows']} 行"
        )
        return summary
    except Exception as exc:  # noqa: BLE001
        summary["failures"].append(str(exc))
        try:
            _fm_log(
                conn, run_at=run_at, dataset="fullmarket_sync", symbol=None,
                status="error", rows=0, message=str(exc),
            )
            conn.commit()
        except Exception:  # noqa: BLE001
            pass
        raise
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Candidate history sync
# ---------------------------------------------------------------------------


def _history_rows_from_core(
    conn: sqlite3.Connection,
    symbol: str,
    trade_date: str,
    run_at: str,
    datalen: int,
) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT date,open,high,low,close,volume,amount,pct_chg FROM prices_daily "
        "WHERE symbol=? AND date<=? ORDER BY date",
        (symbol, trade_date),
    ).fetchall()
    if not rows:
        return []
    frame = pd.DataFrame([dict(row) for row in rows]).tail(datalen).reset_index(drop=True)
    close = pd.to_numeric(frame["close"], errors="coerce").astype(float)
    pct = pd.to_numeric(frame["pct_chg"], errors="coerce")
    raw_ret = close.pct_change(fill_method=None) * 100.0
    pct = pct.where(pct.notna(), raw_ret)
    growth = (1.0 + pct.fillna(0.0) / 100.0).cumprod()
    adj = close.iloc[0] * growth
    out: list[dict[str, Any]] = []
    for i, row in frame.iterrows():
        out.append(
            {
                "symbol": symbol,
                "date": str(row["date"]),
                "open": row["open"],
                "high": row["high"],
                "low": row["low"],
                "close_raw": close.iloc[i],
                "close_adj": adj.iloc[i],
                "volume": row["volume"],
                "amount": row["amount"],
                "pct_chg": pct.iloc[i] if pd.notna(pct.iloc[i]) else None,
                "source": "core_prices_daily_tr",
                "updated_at": run_at,
            }
        )
    return out


def _history_rows_from_sina(
    sina: SinaAdjustClient,
    symbol: str,
    asset_type: str,
    exchange: str,
    trade_date: str,
    datalen: int,
    run_at: str,
) -> list[dict[str, Any]]:
    raw = sina.kline_bars(symbol, exchange, datalen=datalen)
    raw = [bar for bar in raw if bar["date"] <= trade_date][-datalen:]
    if not raw:
        raise FullMarketDataError(f"新浪历史为空：{symbol}")
    events = sina.fetch_events(symbol, asset_type, exchange)
    bars = attach_total_return_pct(raw, asset_type, events)
    bars = [bar for bar in bars if bar["date"] <= trade_date][-datalen:]
    if not bars:
        raise FullMarketDataError(f"新浪复权后历史为空：{symbol}")
    close_raw = np.asarray([float(bar["close"]) for bar in bars], dtype=float)
    pct = np.asarray(
        [np.nan if bar.get("pct_chg") is None else float(bar["pct_chg"]) for bar in bars],
        dtype=float,
    )
    growth = np.cumprod(1.0 + np.where(np.isfinite(pct), pct, 0.0) / 100.0)
    # Missing pct (only the first bar for a new series) contributes zero return.
    close_adj = close_raw[0] * growth
    source = "sina_kline_qfq" if asset_type == "stock" else "sina_kline_hfq"
    out: list[dict[str, Any]] = []
    for i, bar in enumerate(bars):
        volume = float(bar.get("volume") or 0.0)
        out.append(
            {
                "symbol": symbol,
                "date": str(bar["date"]),
                "open": bar.get("open"),
                "high": bar.get("high"),
                "low": bar.get("low"),
                "close_raw": close_raw[i],
                "close_adj": float(close_adj[i]),
                "volume": volume,
                "amount": float(close_raw[i] * volume),
                "pct_chg": None if not np.isfinite(pct[i]) else float(pct[i]),
                "source": source,
                "updated_at": run_at,
            }
        )
    return out


def sync_candidate_history(
    conn: sqlite3.Connection,
    settings: dict[str, Any],
    fm_cfg: dict[str, Any],
    *,
    run_at: str,
    trade_date: str,
    refresh_history: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Fetch recent candidate histories in a polite batch loop, then verify."""
    hist_cfg = fm_cfg.get("history", {})
    datalen = int(hist_cfg.get("datalen", 1023))
    sina = SinaAdjustClient(
        pause=float(hist_cfg.get("request_pause_seconds", 0.12)),
        retries=3,
        timeout=25,
    )
    deep = conn.execute(
        "SELECT symbol,asset_type,exchange FROM fm_market WHERE deep_selected=1 "
        "ORDER BY asset_type,symbol"
    ).fetchall()
    core_symbols = set(universe_instruments(settings["universe"]).keys())
    fetched = reused = 0
    errors: list[str] = []
    for number, row in enumerate(deep, 1):
        symbol, asset_type, exchange = str(row["symbol"]), str(row["asset_type"]), str(row["exchange"] or "")
        cfg_key = "stock" if asset_type == "stock" else "etf"
        min_bars = int(fm_cfg[cfg_key].get("min_history_bars", 250))
        have = conn.execute(
            "SELECT COUNT(*), MAX(date) FROM fm_history WHERE symbol = ?", (symbol,)
        ).fetchone()
        if not refresh_history and int(have[0] or 0) >= min_bars and have[1] == trade_date:
            reused += 1
            continue
        rows: list[dict[str, Any]] = []
        try:
            if symbol in core_symbols:
                rows = _history_rows_from_core(conn, symbol, trade_date, run_at, datalen)
                if len(rows) < min_bars or rows[-1]["date"] != trade_date:
                    rows = []
            if not rows:
                rows = _history_rows_from_sina(
                    sina, symbol, asset_type, exchange, trade_date, datalen, run_at
                )
            if not rows:
                raise FullMarketDataError("历史记录为空")
            conn.execute("DELETE FROM fm_history WHERE symbol = ?", (symbol,))
            _upsert_fm(conn, "fm_history", rows, FM_HISTORY_COLUMNS)
            _fm_log(
                conn, run_at=run_at, dataset="fm_history", symbol=symbol,
                status="ok", rows=len(rows),
                message=f"{asset_type} 候选历史（{rows[-1]['source']}）",
            )
            fetched += 1
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{symbol}: {str(exc)[:200]}")
            _fm_log(
                conn, run_at=run_at, dataset="fm_history", symbol=symbol,
                status="error", rows=0, message=str(exc),
            )
        conn.commit()
        if number % 20 == 0 or number == len(deep):
            log(
                f"[fullmarket] 候选历史 {number}/{len(deep)}："
                f"抓取 {fetched}，复用 {reused}，失败 {len(errors)}"
            )
    # History verification: enough bars, latest date, 20-day average turnover.
    excluded = 0
    candidates = conn.execute(
        "SELECT symbol,asset_type FROM fm_market WHERE deep_selected=1"
    ).fetchall()
    for row in candidates:
        symbol, asset_type = str(row["symbol"]), str(row["asset_type"])
        cfg_key = "stock" if asset_type == "stock" else "etf"
        min_bars = int(fm_cfg[cfg_key].get("min_history_bars", 250))
        min_avg = float(fm_cfg[cfg_key].get("min_avg_amount_20d_cny", 0))
        stats = conn.execute(
            "SELECT COUNT(*), MAX(date) FROM fm_history WHERE symbol=? AND date<=?",
            (symbol, trade_date),
        ).fetchone()
        reason = None
        if int(stats[0] or 0) < min_bars:
            reason = f"上市不足{min_bars}个交易日或历史不足"
        elif stats[1] != trade_date:
            reason = "最新交易日缺少行情"
        else:
            avg = conn.execute(
                "SELECT AVG(amount) FROM (SELECT amount FROM fm_history "
                "WHERE symbol=? AND date<=? ORDER BY date DESC LIMIT 20)",
                (symbol, trade_date),
            ).fetchone()[0]
            if avg is None or not math.isfinite(float(avg)) or float(avg) < min_avg:
                reason = f"20日日均成交额低于{min_avg / 1e8:.1f}亿元"
        if reason:
            full_reason = f"深度校验：{reason}"
            conn.execute(
                "UPDATE fm_market SET stage='excluded', eligible=0, deep_selected=0, "
                "exclusion_reason=? WHERE symbol=?",
                (full_reason, symbol),
            )
            _fm_log(
                conn, run_at=run_at, dataset="fm_history", symbol=symbol,
                status="excluded", rows=0, message=full_reason,
            )
            excluded += 1
    conn.commit()
    deep_after = int(
        conn.execute(
            "SELECT COUNT(*) FROM fm_market WHERE deep_selected=1"
        ).fetchone()[0]
    )
    return {
        "deep_before": len(deep),
        "fetched": fetched,
        "reused": reused,
        "fetch_errors": len(errors),
        "error_examples": errors[:10],
        "verification_excluded": excluded,
        "deep_after": deep_after,
    }


# ---------------------------------------------------------------------------
# Deep scoring of verified candidates
# ---------------------------------------------------------------------------


def _cross_score(values: pd.Series, direction: int) -> pd.Series:
    s = _numeric(values).astype(float)
    out = pd.Series(np.nan, index=s.index, dtype=float)
    n = int(s.notna().sum())
    if n == 0:
        return out
    if n == 1:
        out.loc[s.notna()] = 50.0
        return out
    ranks = s.rank(method="average")
    z = (ranks - 1.0) / (n - 1.0)
    return 100.0 * z if direction > 0 else 100.0 * (1.0 - z)


def history_factor_snapshot(hist: pd.DataFrame) -> dict[str, float]:
    """Compute latest technical / flow / risk raw factors from a candidate history."""
    frame = hist.sort_values("date").reset_index(drop=True)
    close = pd.to_numeric(frame["close_adj"], errors="coerce").astype(float)
    volume = pd.to_numeric(frame["volume"], errors="coerce").astype(float)
    amount = pd.to_numeric(frame["amount"], errors="coerce").astype(float)
    ret = close.pct_change(fill_method=None)

    def _last(series: pd.Series) -> float:
        if len(series) == 0:
            return float("nan")
        value = series.iloc[-1]
        try:
            return float(value) if pd.notna(value) and math.isfinite(float(value)) else float("nan")
        except (TypeError, ValueError):
            return float("nan")

    amount_20d_series = amount.rolling(20, min_periods=15).mean()
    vol5 = volume.rolling(5, min_periods=3).mean()
    vol60 = volume.rolling(60, min_periods=45).mean()
    amount5 = amount.rolling(5, min_periods=3).mean()
    signed_volume = np.sign(close.diff().fillna(0.0)) * volume
    mdd = rolling_max_drawdown(pd.DataFrame({"c": close}), 120, 100)["c"]
    return {
        "ret_20": _last(close / close.shift(20) - 1.0),
        "ret_60": _last(close / close.shift(60) - 1.0),
        "ret_120": _last(close / close.shift(120) - 1.0),
        "ma200_gap": _last(close / close.rolling(200, min_periods=200).mean() - 1.0),
        "amount_20d": _last(amount_20d_series),
        "volume_ratio_5_60": _last(vol5 / vol60),
        "amount_change_5_20": _last(amount5 / amount_20d_series - 1.0),
        "obv_pressure_20": _last(
            signed_volume.rolling(20, min_periods=15).sum()
            / volume.rolling(20, min_periods=15).sum()
        ),
        "vol_60": _last(ret.rolling(60, min_periods=50).std(ddof=1) * math.sqrt(252)),
        "downside_dev_60": _last(
            ret.clip(upper=0.0).pow(2).rolling(60, min_periods=50).mean().pow(0.5)
            * math.sqrt(252)
        ),
        "max_drawdown_120": _last(mdd),
        "avg_amount_20d": _last(amount_20d_series),
        "last_date": str(frame["date"].iloc[-1]) if len(frame) else "",
        "bars": int(len(frame)),
    }


def _fm_rating(composite: Any, coverage: Any, min_total: float) -> str:
    if composite is None or pd.isna(composite) or coverage is None or pd.isna(coverage) or coverage < min_total:
        return "NR"
    value = float(composite)
    if value >= 70:
        return "A"
    if value >= 60:
        return "B"
    if value >= 50:
        return "C"
    return "D"


def _fm_tags_flags(
    asset_type: str,
    comp: Any,
    dims: dict[str, Any],
    raw: dict[str, Any],
) -> tuple[list[str], list[str]]:
    tags: list[str] = []
    flags: list[str] = []
    if comp is None or pd.isna(comp):
        return tags, ["未评级"]
    if comp >= 70:
        tags.append("全市场优选")
    elif comp >= 60:
        tags.append("候选")
    elif comp < 50:
        flags.append("综合分偏弱")
    for key, high_label, low_label in (
        ("quality", "基本面优", "基本面偏弱"),
        ("valuation", "估值低位", "估值偏高"),
        ("trend", "趋势向上", "趋势偏弱"),
        ("flow", "资金关注", "资金降温"),
        ("risk", "低波稳健", "波动偏高"),
    ):
        value = dims.get(key)
        if value is None or pd.isna(value):
            continue
        if asset_type == "etf" and key == "flow":
            high_label, low_label = "资金活跃", "资金降温"
        if asset_type == "etf" and key in {"quality", "valuation"}:
            continue
        if value >= 70:
            tags.append(high_label)
        elif value <= 30:
            flags.append(low_label)
    if asset_type == "stock":
        profit = raw.get("net_profit_yoy")
        if profit is not None and pd.notna(profit) and float(profit) < 0:
            flags.append("盈利同比下滑")
        pe = raw.get("pe_ttm")
        if pe is not None and pd.notna(pe) and float(pe) <= 0:
            flags.append("PE为负")
    return list(dict.fromkeys(tags))[:4], list(dict.fromkeys(flags))[:4]


def build_fullmarket_scores(
    root: str | Path | None = None,
    *,
    as_of: str | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Compute deep scores for verified full-market candidates as of the stored snapshot."""
    settings = load_settings(root)
    fm_cfg = load_fullmarket_config(root)
    paths = settings["paths"]
    init_db(paths.db_path)
    conn = connect(paths.db_path)
    init_fm_db(conn)
    run_at = now_iso()
    try:
        stored_date = fm_get_meta(conn, "last_market_as_of")
        trade_date = str(stored_date or as_of or date.today().isoformat())
        if as_of and stored_date and str(as_of) != str(stored_date):
            log(
                f"[fullmarket] 提示：当前快照交易日为 {stored_date}，"
                f"忽略 --as-of {as_of}；请先运行 fullmarket sync --as-of 更新快照。"
            )
        log(f"[fullmarket] 深度评分：快照日 {trade_date}")
        market = pd.read_sql_query("SELECT * FROM fm_market", conn)
        if market.empty:
            raise FullMarketDataError("fm_market 为空；请先运行 fullmarket sync")
        deep = (
            market[(market["deep_selected"] == 1) & (market["stage"] != "excluded")]
            .copy()
            .set_index("symbol")
        )
        min_dim = float(fm_cfg["scoring"].get("min_dim_coverage", 0.5))
        min_total = float(fm_cfg["scoring"].get("min_total_coverage", 0.75))
        # Core regime score (same definition as the core watchlist report).
        regime_score: float = float("nan")
        regime_label = "数据不足"
        try:
            from .scoring import build_factor_model

            core_model, _ = build_factor_model(root=root, as_of=trade_date)
            core_latest = pd.Timestamp(core_model.latest_date).strftime("%Y-%m-%d")
            if core_latest != str(trade_date):
                # Never label a stale core regime score as if it were same-day.
                regime_label = f"数据不足（核心行情截至 {core_latest}）"
                log(
                    f"[fullmarket] 核心市场状态最新日期 {core_latest} 与全市场快照日 "
                    f"{trade_date} 不一致，宏观分按缺失处理（不重放旧分数）。"
                )
            else:
                core_current = core_model.regime_at(core_model.latest_date)
                if core_current.get("score") is not None:
                    regime_score = float(core_current["score"])
                regime_label = str(core_current.get("label_cn", "数据不足"))
        except Exception as exc:  # noqa: BLE001
            log(f"[fullmarket] 市场状态读取失败，宏观分按缺失处理：{exc}")
        # Recompute per-factor quality / valuation scores for the stock universe
        # used at snapshot time (rows with a non-null prescreen score).
        stock_base = market[
            (market["asset_type"] == "stock") & market["prescreen_score"].notna()
        ].copy()
        stock_scored = (
            add_stock_prescreen_scores(stock_base, fm_cfg).set_index("symbol")
            if not stock_base.empty
            else pd.DataFrame()
        )
        market_by_symbol = market.set_index("symbol")
        records: list[dict[str, Any]] = []
        excluded_updates: list[tuple[str, str]] = []
        for symbol, row in deep.iterrows():
            asset_type = str(row["asset_type"])
            cfg_key = "stock" if asset_type == "stock" else "etf"
            min_bars = int(fm_cfg[cfg_key].get("min_history_bars", 250))
            min_avg = float(fm_cfg[cfg_key].get("min_avg_amount_20d_cny", 0))
            hist = pd.read_sql_query(
                "SELECT date, close_adj, volume, amount FROM fm_history "
                "WHERE symbol=? AND date<=? ORDER BY date",
                conn,
                params=(symbol, trade_date),
            )
            reason = None
            metrics: dict[str, Any] | None = None
            if len(hist) < min_bars:
                reason = f"上市不足{min_bars}个交易日或历史不足"
            elif str(hist["date"].iloc[-1]) != trade_date:
                reason = "最新交易日缺少行情"
            else:
                metrics = history_factor_snapshot(hist)
                avg = metrics.get("avg_amount_20d", float("nan"))
                if not (pd.notna(avg) and float(avg) >= min_avg):
                    reason = f"20日日均成交额低于{min_avg / 1e8:.1f}亿元"
            if reason is not None or metrics is None:
                excluded_updates.append((symbol, reason or "历史校验失败"))
                continue
            records.append(
                {"symbol": symbol, "asset_type": asset_type, **metrics}
            )
        for symbol, reason in excluded_updates:
            full_reason = f"深度校验：{reason}"
            conn.execute(
                "UPDATE fm_market SET stage='excluded', eligible=0, deep_selected=0, "
                "exclusion_reason=? WHERE symbol=?",
                (full_reason, symbol),
            )
            _fm_log(
                conn, run_at=run_at, dataset="fm_score_verify", symbol=symbol,
                status="excluded", rows=0, message=full_reason,
            )
        conn.execute("DELETE FROM fm_scores WHERE as_of=?", (trade_date,))
        summary: dict[str, Any] = {
            "trade_date": trade_date,
            "regime_score": regime_score if math.isfinite(regime_score) else None,
            "regime_label": regime_label,
            "stock_scored": 0,
            "etf_scored": 0,
            "verification_excluded": len(excluded_updates),
        }
        if not records:
            conn.commit()
            return summary
        hist_df = pd.DataFrame(records).set_index("symbol")
        score_rows: list[dict[str, Any]] = []
        for asset_type, weights_key in (("stock", "stock_weights"), ("etf", "etf_weights")):
            syms = [
                s for s in hist_df.index
                if str(market_by_symbol.at[s, "asset_type"]) == asset_type
            ]
            if not syms:
                continue
            sub = hist_df.loc[syms]
            dim_weights = fm_cfg["scoring"][weights_key]
            dims: dict[str, pd.Series] = {}
            score_maps: dict[str, dict[str, pd.Series]] = {}
            group_weights = {
                "trend": fm_cfg["scoring"]["trend_factors"],
                "flow": fm_cfg["scoring"][
                    "flow_stock_factors" if asset_type == "stock" else "flow_etf_factors"
                ],
                "risk": fm_cfg["scoring"]["risk_factors"],
            }
            for group, weights in group_weights.items():
                factor_scores: dict[str, pd.Series] = {}
                for factor in weights:
                    factor_scores[factor] = _cross_score(
                        sub[factor], -1 if group == "risk" else 1
                    )
                dim_score, _dim_cov = _combine_factor_scores(
                    factor_scores, weights, min_coverage=min_dim
                )
                dims[group] = dim_score
                score_maps[group] = factor_scores
            if asset_type == "stock":
                dims["quality"] = stock_scored["prescreen_quality"].reindex(syms).astype(float)
                dims["valuation"] = stock_scored["prescreen_value"].reindex(syms).astype(float)
            dims["macro"] = pd.Series(regime_score, index=syms, dtype=float)
            composite, coverage = _combine_factor_scores(
                {k: dims[k] for k in dim_weights}, dim_weights, min_coverage=min_total
            )
            ranks: dict[str, int] = {}
            valid_comp = composite.dropna().sort_values(ascending=False)
            for rank, symbol in enumerate(valid_comp.index, 1):
                ranks[str(symbol)] = rank
            for symbol in syms:
                comp = composite.loc[symbol]
                cov = coverage.loc[symbol]
                dim_values = {
                    k: (None if pd.isna(dims[k].loc[symbol]) else float(dims[k].loc[symbol]))
                    for k in dim_weights
                }
                raw_values: dict[str, Any] = {}
                for group, weights in group_weights.items():
                    for factor in weights:
                        raw_values[factor] = (
                            None if pd.isna(sub.loc[symbol, factor]) else float(sub.loc[symbol, factor])
                        )
                if asset_type == "stock":
                    for factor in fm_cfg["scoring"]["quality_factors"]:
                        raw_values[factor] = (
                            None if pd.isna(market_by_symbol.at[symbol, factor])
                            else float(market_by_symbol.at[symbol, factor])
                        )
                    for factor in fm_cfg["scoring"]["valuation_factors"]:
                        raw_values[factor] = (
                            None if pd.isna(market_by_symbol.at[symbol, factor])
                            else float(market_by_symbol.at[symbol, factor])
                        )
                tags, flags = _fm_tags_flags(asset_type, comp, dim_values, raw_values)
                factors_out: dict[str, dict[str, Any]] = {}
                if asset_type == "stock":
                    for factor, weight in fm_cfg["scoring"]["quality_factors"].items():
                        factors_out[factor] = {
                            "raw": raw_values.get(factor),
                            "score": _safe_float(stock_scored.at[symbol, f"q_score_{factor}"])
                            if symbol in stock_scored.index else None,
                            "dimension": "quality", "weight": float(weight),
                            "label": FM_FACTOR_META[factor]["label"],
                            "fmt": FM_FACTOR_META[factor]["fmt"],
                        }
                    for factor, weight in fm_cfg["scoring"]["valuation_factors"].items():
                        factors_out[factor] = {
                            "raw": raw_values.get(factor),
                            "score": _safe_float(stock_scored.at[symbol, f"v_score_{factor}"])
                            if symbol in stock_scored.index else None,
                            "dimension": "valuation", "weight": float(weight),
                            "label": FM_FACTOR_META[factor]["label"],
                            "fmt": FM_FACTOR_META[factor]["fmt"],
                        }
                for group, weights in group_weights.items():
                    for factor, weight in weights.items():
                        factors_out[factor] = {
                            "raw": raw_values.get(factor),
                            "score": _safe_float(score_maps[group][factor].loc[symbol]),
                            "dimension": group, "weight": float(weight),
                            "label": FM_FACTOR_META[factor]["label"],
                            "fmt": FM_FACTOR_META[factor]["fmt"],
                        }
                factors_out["regime_score"] = {
                    "raw": None if not math.isfinite(regime_score) else regime_score,
                    "score": None if not math.isfinite(regime_score) else regime_score,
                    "dimension": "macro", "weight": float(dim_weights.get("macro", 0.0)),
                    "label": FM_FACTOR_META["regime_score"]["label"],
                    "fmt": FM_FACTOR_META["regime_score"]["fmt"],
                }
                dims_out = []
                for key in dim_weights:
                    score_value = None if pd.isna(dims[key].loc[symbol]) else float(dims[key].loc[symbol])
                    dims_out.append(
                        {
                            "key": key,
                            "label": DIMENSION_LABELS[key],
                            "weight": float(dim_weights[key]),
                            "score": score_value,
                            "contribution": (
                                score_value * float(dim_weights[key]) / float(coverage.loc[symbol])
                                if score_value is not None and pd.notna(cov) and float(coverage.loc[symbol]) > 0
                                and pd.notna(comp)
                                else None
                            ),
                        }
                    )
                score_rows.append(
                    {
                        "symbol": symbol,
                        "as_of": trade_date,
                        "asset_type": asset_type,
                        "rank": ranks.get(str(symbol)),
                        "composite": _safe_float(comp),
                        "coverage": _safe_float(cov),
                        "rating": _fm_rating(comp, cov, min_total),
                        **{key: (None if pd.isna(dims[key].loc[symbol]) else float(dims[key].loc[symbol])) for key in ("quality", "valuation", "trend", "flow", "risk", "macro") if key in dims},
                        "tags": "、".join(tags),
                        "flags": "、".join(flags),
                        "factors_json": json.dumps(
                            to_native(factors_out), ensure_ascii=False, allow_nan=False
                        ),
                        "updated_at": run_at,
                    }
                )
                summary[f"{asset_type}_scored"] += 1
        _upsert_fm(conn, "fm_scores", score_rows, FM_SCORE_COLUMNS)
        conn.commit()
        fm_set_meta(conn, "last_scoring_at", run_at)
        fm_set_meta(conn, "last_scoring_as_of", trade_date)
        conn.commit()
        regime_text = f"{regime_score:.1f}" if math.isfinite(regime_score) else "—"
        log(
            f"[fullmarket] 深度评分完成：股票 {summary['stock_scored']} 只，"
            f"ETF {summary['etf_scored']} 只；市场环境 {regime_label} {regime_text}"
        )
        return summary
    finally:
        conn.close()


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None
