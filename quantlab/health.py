from __future__ import annotations

import sqlite3
from datetime import date
from typing import Any

import pandas as pd

from .config import symbols_for_type
from .db import table_counts
from .utils import finite_or_none


MAIN_SYNC_DATASETS = (
    "instruments", "prices_daily", "index_daily", "fundamentals",
    "valuations", "etf_shares",
)


def build_data_health(
    conn: sqlite3.Connection,
    settings: dict[str, Any],
    model=None,
) -> dict[str, Any]:
    universe = settings["universe"]
    stock_codes = symbols_for_type(universe, "stock")
    etf_codes = symbols_for_type(universe, "etf")
    as_of = (
        pd.Timestamp(model.latest_date).strftime("%Y-%m-%d")
        if model is not None
        else str(conn.execute("SELECT MAX(date) FROM index_daily").fetchone()[0] or "")
    )
    counts = table_counts(conn)
    # Report the database state visible at as_of, not future rows.
    for table, date_col in (
        ("prices_daily", "date"),
        ("index_daily", "date"),
        ("valuations", "date"),
        ("etf_shares", "date"),
    ):
        counts[table] = int(
            conn.execute(
                f"SELECT COUNT(*) FROM {table} WHERE {date_col} <= ?", (as_of,)
            ).fetchone()[0]
        )
    counts["fundamentals"] = int(
        conn.execute(
            "SELECT COUNT(*) FROM fundamentals WHERE notice_date <= ?", (as_of,)
        ).fetchone()[0]
    )
    counts["sync_log"] = int(
        conn.execute(
            "SELECT COUNT(*) FROM sync_log WHERE substr(run_at, 1, 10) <= ?", (as_of,)
        ).fetchone()[0]
    )
    checks: list[dict[str, Any]] = []

    def add_check(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    total_equity = len(stock_codes) + len(etf_codes)
    configured_symbols = set(stock_codes).union(etf_codes)
    price_stats = conn.execute(
        "SELECT COUNT(DISTINCT symbol), MIN(date), MAX(date), "
        "SUM(CASE WHEN close IS NULL OR close <= 0 THEN 1 ELSE 0 END), "
        "SUM(CASE WHEN open IS NULL OR high IS NULL OR low IS NULL THEN 1 ELSE 0 END) "
        "FROM prices_daily WHERE date <= ?",
        (as_of,),
    ).fetchone()
    price_symbol_set = {
        str(row[0]).zfill(6)
        for row in conn.execute(
            "SELECT DISTINCT symbol FROM prices_daily WHERE date <= ?", (as_of,)
        ).fetchall()
    }
    price_symbols = len(price_symbol_set.intersection(configured_symbols))
    missing_price_symbols = sorted(configured_symbols - price_symbol_set)
    add_check(
        "行情数据完整",
        price_symbols == total_equity and int(price_stats[3] or 0) == 0,
        f"配置标的 {total_equity} 只，有行情 {price_symbols} 只"
        + (f"（缺少：{'、'.join(missing_price_symbols[:8])}）" if missing_price_symbols else "")
        + "；"
        f"区间 {price_stats[1] or '—'} ~ {price_stats[2] or '—'}；"
        f"非正收盘价 {int(price_stats[3] or 0)} 条，缺失 OHLC {int(price_stats[4] or 0)} 条。",
    )

    index_stats = conn.execute(
        "SELECT COUNT(DISTINCT index_code), MIN(date), MAX(date), COUNT(*) "
        "FROM index_daily WHERE date <= ?",
        (as_of,),
    ).fetchone()
    add_check(
        "市场状态指数",
        int(index_stats[0] or 0) >= 1 and int(index_stats[3] or 0) > 500,
        f"指数 {int(index_stats[0] or 0)} 个，{index_stats[1] or '—'} ~ "
        f"{index_stats[2] or '—'}，共 {int(index_stats[3] or 0)} 行。",
    )

    fund_codes = {
        str(row[0]).zfill(6)
        for row in conn.execute(
            "SELECT DISTINCT symbol FROM fundamentals WHERE notice_date <= ?",
            (as_of,),
        ).fetchall()
    }
    fund_covered = len(fund_codes.intersection(stock_codes))
    bad_notice = int(
        conn.execute(
            "SELECT COUNT(*) FROM fundamentals "
            "WHERE notice_date < report_date AND notice_date <= ?",
            (as_of,),
        ).fetchone()[0]
    )
    add_check(
        "财务数据覆盖",
        fund_covered == len(stock_codes) and bad_notice == 0,
        f"财务覆盖 {fund_covered}/{len(stock_codes)} 只个股；"
        f"公告日早于报告日的异常记录 {bad_notice} 条。",
    )

    val_codes = {
        str(row[0]).zfill(6)
        for row in conn.execute(
            "SELECT DISTINCT symbol FROM valuations WHERE date <= ?", (as_of,)
        ).fetchall()
    }
    val_covered = len(val_codes.intersection(stock_codes))
    val_last = conn.execute(
        "SELECT MAX(date) FROM valuations WHERE date <= ?", (as_of,)
    ).fetchone()[0]
    add_check(
        "历史估值覆盖",
        val_covered == len(stock_codes),
        f"估值覆盖 {val_covered}/{len(stock_codes)} 只个股；最新估值日 {val_last or '—'}。",
    )

    share_codes = {
        str(row[0]).zfill(6)
        for row in conn.execute(
            "SELECT DISTINCT symbol FROM etf_shares WHERE date <= ?", (as_of,)
        ).fetchall()
    }
    share_covered = len(share_codes.intersection(etf_codes))
    share_last = conn.execute(
        "SELECT MAX(date) FROM etf_shares WHERE date <= ?", (as_of,)
    ).fetchone()[0]
    add_check(
        "ETF 份额数据",
        share_covered >= max(1, len(etf_codes) - 2),
        f"份额覆盖 {share_covered}/{len(etf_codes)} 只 ETF；最新份额日 {share_last or '—'}。",
    )

    dataset_marks = ",".join("?" for _ in MAIN_SYNC_DATASETS)
    latest_run = conn.execute(
        f"SELECT MAX(run_at) FROM sync_log WHERE dataset IN ({dataset_marks}) "
        "AND substr(run_at, 1, 10) <= ?",
        (*MAIN_SYNC_DATASETS, as_of),
    ).fetchone()[0]
    error_count = int(
        conn.execute(
            "SELECT COUNT(*) FROM sync_log WHERE run_at = ? AND status = 'error'",
            (latest_run,),
        ).fetchone()[0]
    )
    add_check(
        "最近一次主同步批次",
        error_count == 0,
        f"最近同步于 {latest_run or '—'}；错误日志 {error_count} 条。"
        if error_count
        else f"最近同步于 {latest_run or '—'}；无错误级日志。",
    )

    freshness: list[dict[str, Any]] = []
    stale_codes: list[str] = []
    if model is not None:
        instruments = model.instruments
        last_by_symbol = {
            row[0]: row[1]
            for row in conn.execute(
                "SELECT symbol, MAX(date) FROM prices_daily WHERE date <= ? GROUP BY symbol",
                (as_of,),
            ).fetchall()
        }
        for symbol in model.symbols:
            last_date = last_by_symbol.get(symbol)
            lag_sessions: int | None = None
            if last_date:
                lag_sessions = int((model.dates > pd.Timestamp(last_date)).sum())
            status = (
                "ok"
                if lag_sessions is not None and lag_sessions <= 0
                else "warning"
                if lag_sessions is not None and lag_sessions <= 3
                else "stale"
            )
            if status != "ok":
                stale_codes.append(symbol)
            freshness.append(
                {
                    "asset_type": str(instruments.loc[symbol, "asset_type"]),
                    "symbol": symbol,
                    "name": str(instruments.loc[symbol, "name"]),
                    "last_date": last_date,
                    "lag_sessions": lag_sessions,
                    "status": status,
                }
            )

    failures = [
        dict(row)
        for row in conn.execute(
            "SELECT run_at, dataset, symbol, status, message FROM sync_log "
            "WHERE run_at = ? AND status = 'error' ORDER BY id DESC LIMIT 20",
            (latest_run,),
        ).fetchall()
    ]
    price_sources = conn.execute(
        "SELECT value FROM sync_meta WHERE key = 'price_sources'"
    ).fetchone()
    price_source_text = price_sources[0] if price_sources else "unknown"
    notes = [
        "行情表存储未复权原始价与日涨跌幅（pct_chg）；收益/技术/回测使用按涨跌幅链式累乘的总收益价格指数，避免加算前复权负价与收益失真。",
        "当前行情来源可能为：东方财富原始价+官方涨跌幅；或其不可用时腾讯未复权原始价+新浪复权事件（个股 qfq 因子 / ETF hfq 份额与累计分红）合成的总收益涨跌幅。",
        "成交额优先采用东方财富实际值；备用链路下沿用已有实际成交额缓存，其余按未复权收盘价×成交量×100估算。",
        "个股资金维度采用成交额、量比与量价能量代理，不等同于真实主力资金或北向资金。",
        "ETF 份额为交易所披露口径（亿份），最新份额可能滞后于收盘行情 0~1 个交易日。",
        "观察池为固定的人工名单，回测存在事后选择与幸存者偏差，结果仅用于方法验证。",
        f"当前行情来源：{price_source_text}。",
    ]
    return {
        "as_of": as_of,
        "counts": counts,
        "checks": checks,
        "freshness": freshness,
        "stale_count": len(stale_codes),
        "sync_failures": failures,
        "latest_sync_at": latest_run,
        "price_sources": price_source_text,
        "notes": notes,
    }
