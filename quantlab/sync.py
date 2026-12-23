from __future__ import annotations

import time
from datetime import date
from pathlib import Path
from typing import Any, Callable

from .config import load_settings, symbols_for_type, universe_instruments
from .db import (
    connect,
    init_db,
    log_sync,
    set_meta,
    table_counts,
    upsert_rows,
)
from .providers.eastmoney import DataSourceError, EastMoneyClient
from .providers.local_etf import read_local_etf_prices, read_local_etf_shares
from .providers.sina import SinaAdjustClient, attach_total_return_pct
from .providers.shares import fetch_recent_etf_shares
from .providers.tencent import TencentClient
from .utils import now_iso


def _merge_fundamentals(
    symbol: str,
    perf_rows: list[dict[str, Any]],
    balance_rows: list[dict[str, Any]],
    cash_rows: list[dict[str, Any]],
    updated_at: str,
) -> list[dict[str, Any]]:
    perf_by_date: dict[str, dict[str, Any]] = {}
    for row in perf_rows:
        report_date = row["report_date"]
        previous = perf_by_date.get(report_date)
        if previous is None or row["notice_date"] >= previous["notice_date"]:
            perf_by_date[report_date] = row
    balance_by_date = {row["report_date"]: row for row in balance_rows}
    cash_by_date = {row["report_date"]: row for row in cash_rows}
    merged: list[dict[str, Any]] = []
    for report_date, perf in sorted(perf_by_date.items()):
        row = dict(perf)
        row["debt_ratio"] = balance_by_date.get(report_date, {}).get("debt_ratio")
        row["ocf_cum"] = cash_by_date.get(report_date, {}).get("ocf_cum")
        row["source"] = "eastmoney_datacenter"
        row["updated_at"] = updated_at
        merged.append(row)
    return merged


def _existing_price_rows(conn, symbol: str) -> int:
    return int(
        conn.execute(
            "SELECT COUNT(*) FROM prices_daily WHERE symbol = ?", (symbol,)
        ).fetchone()[0]
    )


def _actual_price_sources(conn) -> str:
    rows = conn.execute(
        "SELECT source FROM prices_daily WHERE source IS NOT NULL "
        "UNION SELECT source FROM index_daily WHERE source IS NOT NULL"
    ).fetchall()
    sources = sorted({str(row[0]) for row in rows if row[0]})
    return ",".join(sources) if sources else "none"


def _apply_cached_amounts(
    conn, symbol: str, bars: list[dict[str, Any]], start: str, end: str
) -> None:
    """Keep the best previously cached turnover values when replacing bars with a fallback source."""
    cached = {
        str(row[0]): row[1]
        for row in conn.execute(
            "SELECT date, amount FROM prices_daily WHERE symbol = ? "
            "AND amount IS NOT NULL AND date >= ? AND date <= ?",
            (symbol, start, end),
        ).fetchall()
        if row[1] is not None
    }
    if not cached:
        return
    for bar in bars:
        if bar.get("date") in cached:
            bar["amount"] = float(cached[bar["date"]])


def _fallback_price_bars(
    symbol: str,
    item: dict[str, Any],
    tencent: TencentClient,
    sina: SinaAdjustClient,
    start: str,
    end: str,
) -> tuple[list[dict[str, Any]], str, str, str]:
    """Build raw Tencent bars and total-return pct_chg from Sina action events.

    Returns (bars, source, adj_type, note). If Sina's event feed fails, falls back
    to raw price returns and labels the degradation explicitly.
    """
    raw_bars = tencent.raw_security_kline(
        symbol, start, end, exchange=item.get("exchange")
    )
    asset_type = item.get("asset_type", "stock")
    try:
        events = sina.fetch_events(symbol, asset_type, item.get("exchange"))
        bars = attach_total_return_pct(raw_bars, asset_type, events)
        source = (
            "tencent_raw_sina_hfq"
            if asset_type == "etf"
            else "tencent_raw_sina_qfq"
        )
        note = (
            "腾讯未复权原始价 + 新浪复权事件合成总收益涨跌幅；"
            "基准/收益不含加算负价问题；成交额默认为估算值"
        )
        return bars, source, "raw", note
    except Exception:  # noqa: BLE001 - degraded fallback must still be explicit
        for bar in raw_bars:
            bar["pct_chg"] = None
        return (
            raw_bars,
            "tencent_ifzq_raw",
            "unadjusted",
            "腾讯未复权原始价（新浪复权事件不可用，收益不含分红再投资）；成交额估算",
        )


def _load_local_etf_fallback(
    conn,
    *,
    local_db: Path,
    etf_codes: list[str],
    as_of: str,
    run_at: str,
    log: Callable[[str], None],
) -> int:
    loaded = 0
    fallback_rows = read_local_etf_prices(local_db, etf_codes)
    for code in etf_codes:
        if _existing_price_rows(conn, code) > 0:
            continue
        rows = [
            row
            for row in fallback_rows
            if row["symbol"] == code and row["date"] <= as_of
        ]
        if rows:
            loaded += upsert_rows(conn, "prices_daily", rows)
            log_sync(
                conn,
                run_at=run_at,
                dataset="prices_daily",
                symbol=code,
                status="fallback",
                rows=len(rows),
                message="本地 ETF 研究库回退：仅收盘价、未复权",
            )
    conn.commit()
    if loaded:
        log(f"[sync] 本地 ETF 行情回退写入 {loaded} 行")
    return loaded


def sync_all(
    root: str | Path | None = None,
    *,
    offline: bool = False,
    as_of: str | None = None,
    refresh_shares: bool | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    settings = load_settings(root)
    paths = settings["paths"]
    paths.ensure_directories()
    universe = settings["universe"]
    strategy = settings["strategy"]
    sync_cfg = strategy.get("sync", {})
    as_of = as_of or date.today().isoformat()
    init_db(paths.db_path)
    conn = connect(paths.db_path)
    run_at = now_iso()
    summary: dict[str, Any] = {
        "as_of": as_of,
        "mode": "offline" if offline else "online",
        "started_at": run_at,
        "counts": {},
        "failures": [],
        "warnings": [],
    }
    failures: list[str] = summary["failures"]
    warnings: list[str] = summary["warnings"]
    instruments = universe_instruments(universe)
    etf_codes = symbols_for_type(universe, "etf")
    stock_codes = symbols_for_type(universe, "stock")
    local_db = Path(
        sync_cfg.get("local_etf_db")
        or (paths.root.parent / "A股ETF研究" / "etf-market.sqlite")
    )
    if refresh_shares is None:
        refresh_shares = bool(sync_cfg.get("refresh_recent_etf_shares", True))

    try:
        # Universe metadata is always refreshed locally.
        upsert_rows(
            conn,
            "instruments",
            [
                {
                    **item,
                    "sector": item.get("sector") or "",
                    "updated_at": run_at,
                }
                for item in instruments.values()
            ],
        )
        log_sync(
            conn,
            run_at=run_at,
            dataset="instruments",
            symbol=None,
            status="ok",
            rows=len(instruments),
            message="配置观察池",
        )
        conn.commit()

        # Reuse the existing local ETF shares database as a historical seed.
        local_shares = read_local_etf_shares(local_db, etf_codes)
        if local_shares:
            written = upsert_rows(conn, "etf_shares", local_shares)
            log_sync(
                conn,
                run_at=run_at,
                dataset="etf_shares",
                symbol=None,
                status="ok",
                rows=written,
                message=f"复用本地 ETF 研究库：{local_db.name}",
            )
            log(f"[sync] 复用本地 ETF 份额 {written} 行")
        else:
            warnings.append("未找到本地 ETF 份额库，ETF 资金维度将使用可用公开数据/降级。")
            log_sync(
                conn,
                run_at=run_at,
                dataset="etf_shares",
                symbol=None,
                status="warn",
                rows=0,
                message="本地 ETF 研究库不可用",
            )
        conn.commit()

        price_start = str(sync_cfg.get("price_start", "2019-01-01"))
        valuation_start = str(sync_cfg.get("valuation_start", "2016-01-01"))
        fundamental_start = str(sync_cfg.get("fundamental_start", "2018-01-01"))
        index_start = str(sync_cfg.get("index_start", "2019-01-01"))

        if offline:
            # Seed an empty database from local research data; never overwrite qfq data.
            _load_local_etf_fallback(
                conn,
                local_db=local_db,
                etf_codes=etf_codes,
                as_of=as_of,
                run_at=run_at,
                log=log,
            )
        else:
            client = EastMoneyClient(
                timeout=float(sync_cfg.get("request_timeout_seconds", 25)),
                retries=int(sync_cfg.get("request_retries", 3)),
                pause=float(sync_cfg.get("request_pause_seconds", 0.12)),
            )
            tencent = TencentClient(
                timeout=float(sync_cfg.get("request_timeout_seconds", 25)),
                retries=int(sync_cfg.get("request_retries", 3)),
                pause=0.05,
                page_size=600,
            )
            sina = SinaAdjustClient(
                timeout=float(sync_cfg.get("request_timeout_seconds", 25)),
                retries=int(sync_cfg.get("request_retries", 3)),
                pause=0.03,
            )
            use_eastmoney_price = True
            consecutive_eastmoney_failures = 0
            raw_fallback_warned = False
            price_source_counts: dict[str, int] = {}

            # 1) Broad market indices used by the regime engine.
            index_total = 0
            for index in universe.get("indices", []):
                code = str(index["code"]).zfill(6)
                try:
                    bars = None
                    source = "eastmoney_push2his"
                    source_note = str(index["name"])
                    if use_eastmoney_price:
                        try:
                            bars = client.kline(
                                index["secid"], index_start, as_of, adjust=0
                            )
                            consecutive_eastmoney_failures = 0
                        except Exception as exc:  # noqa: BLE001
                            consecutive_eastmoney_failures += 1
                            if consecutive_eastmoney_failures >= 2:
                                use_eastmoney_price = False
                                warnings.append(
                                    "东方财富 push2his 行情连接失败，已切换腾讯未复权备用源（不含分红再投资）。"
                                )
                            log_sync(
                                conn,
                                run_at=run_at,
                                dataset="provider",
                                symbol=code,
                                status="warn",
                                rows=0,
                                message=f"东方财富指数行情失败：{str(exc)[:300]}",
                            )
                    if bars is None:
                        bars = tencent.index_kline(
                            code,
                            index_start,
                            as_of,
                            exchange=index.get("exchange"),
                        )
                        source = "tencent_ifzq"
                        source_note = f"{index['name']}（腾讯未复权指数备用源）"
                    price_source_counts[source] = price_source_counts.get(source, 0) + 1
                    rows = [
                        {
                            "index_code": code,
                            "date": bar["date"],
                            "open": bar["open"],
                            "high": bar["high"],
                            "low": bar["low"],
                            "close": bar["close"],
                            "volume": bar["volume"],
                            "amount": bar.get("amount"),
                            "source": source,
                            "updated_at": run_at,
                        }
                        for bar in bars
                    ]
                    conn.execute(
                        "DELETE FROM index_daily WHERE index_code = ? AND date >= ? AND date <= ?",
                        (code, index_start, as_of),
                    )
                    written = upsert_rows(conn, "index_daily", rows)
                    index_total += written
                    log_sync(
                        conn,
                        run_at=run_at,
                        dataset="index_daily",
                        symbol=code,
                        status="ok",
                        rows=written,
                        message=source_note,
                    )
                except Exception as exc:  # noqa: BLE001
                    failures.append(f"index {code}: {exc}")
                    log_sync(
                        conn,
                        run_at=run_at,
                        dataset="index_daily",
                        symbol=code,
                        status="error",
                        rows=0,
                        message=str(exc),
                    )
                conn.commit()
            log(f"[sync] 指数行情 {index_total} 行")

            # 2) ETF and stock qfq daily bars.
            price_total = 0
            for number, (symbol, item) in enumerate(instruments.items(), 1):
                try:
                    bars = None
                    source = "eastmoney_raw"
                    adj_type = "raw"
                    source_note = "未复权原始价 + 除权日涨跌幅（构建总收益指数）；成交额为原始值"
                    if use_eastmoney_price:
                        try:
                            bars = client.kline(
                                EastMoneyClient.secid(symbol),
                                price_start,
                                as_of,
                                adjust=0,
                            )
                            consecutive_eastmoney_failures = 0
                        except Exception as exc:  # noqa: BLE001
                            consecutive_eastmoney_failures += 1
                            if consecutive_eastmoney_failures >= 2:
                                use_eastmoney_price = False
                                if not raw_fallback_warned:
                                    warnings.append(
                                        "东方财富 push2his 行情不可用：回退腾讯未复权原始价；"
                                        "历史收益不含现金分红再投资，仅作为降级快照。"
                                    )
                                    raw_fallback_warned = True
                            log_sync(
                                conn,
                                run_at=run_at,
                                dataset="provider",
                                symbol=symbol,
                                status="warn",
                                rows=0,
                                message=f"东方财富个股/ETF行情失败：{str(exc)[:300]}",
                            )
                    if bars is None:
                        # Never use Tencent's additive qfq series for returns.
                        bars, source, adj_type, source_note = _fallback_price_bars(
                            symbol,
                            item,
                            tencent,
                            sina,
                            price_start,
                            as_of,
                        )
                        _apply_cached_amounts(conn, symbol, bars, price_start, as_of)
                        if not raw_fallback_warned:
                            warnings.append(
                                "东方财富 push2his 行情不可用：降级为腾讯未复权原始价 + "
                                "新浪复权事件合成总收益；若复权事件也不可用则该标的收益不含分红。"
                            )
                            raw_fallback_warned = True
                    price_source_counts[source] = price_source_counts.get(source, 0) + 1
                    rows = [
                        {
                            "symbol": symbol,
                            "date": bar["date"],
                            **bar,
                            "adj_type": adj_type,
                            "source": source,
                            "updated_at": run_at,
                        }
                        for bar in bars
                    ]
                    conn.execute(
                        "DELETE FROM prices_daily WHERE symbol = ? AND date >= ? AND date <= ?",
                        (symbol, price_start, as_of),
                    )
                    written = upsert_rows(conn, "prices_daily", rows)
                    price_total += written
                    log_sync(
                        conn,
                        run_at=run_at,
                        dataset="prices_daily",
                        symbol=symbol,
                        status="ok",
                        rows=written,
                        message=f"{item['name']}：{source_note}",
                    )
                except Exception as exc:  # noqa: BLE001
                    failures.append(f"price {symbol}: {exc}")
                    log_sync(
                        conn,
                        run_at=run_at,
                        dataset="prices_daily",
                        symbol=symbol,
                        status="error",
                        rows=0,
                        message=str(exc),
                    )
                conn.commit()
                if number % 10 == 0 or number == len(instruments):
                    log(f"[sync] 日线行情 {number}/{len(instruments)}")
            if price_total == 0 and etf_codes:
                _load_local_etf_fallback(
                    conn,
                    local_db=local_db,
                    etf_codes=etf_codes,
                    as_of=as_of,
                    run_at=run_at,
                    log=log,
                )
            summary["price_sources"] = price_source_counts
            set_meta(
                conn,
                "price_sources",
                _actual_price_sources(conn),
            )

            # 对未写入完整行情的标的，使用新的限速会话重试一次；优先仍取
            # 东方财富未复权行情（含涨跌幅），只有其仍不可用时才退回腾讯未复权价。
            expected_last = conn.execute(
                "SELECT MAX(date) FROM index_daily WHERE index_code = ?",
                (str(universe.get("regime_index", "000300")).zfill(6),),
            ).fetchone()[0]
            missing_price_symbols: list[str] = []
            for symbol, item in instruments.items():
                row = conn.execute(
                    "SELECT COUNT(*), MAX(date) FROM prices_daily WHERE symbol = ?",
                    (symbol,),
                ).fetchone()
                if int(row[0] or 0) == 0 or (
                    expected_last is not None and (row[1] is None or row[1] < expected_last)
                ):
                    missing_price_symbols.append(symbol)
            if missing_price_symbols:
                log(
                    f"[sync] {len(missing_price_symbols)} 只标的行情不完整，"
                    "使用限速会话重试…"
                )
                time.sleep(2.0)
                retry_em = EastMoneyClient(
                    timeout=float(sync_cfg.get("request_timeout_seconds", 25)),
                    retries=3,
                    pause=0.25,
                )
                slow_tencent = TencentClient(
                    timeout=float(sync_cfg.get("request_timeout_seconds", 25)),
                    retries=5,
                    pause=0.35,
                    page_size=600,
                )
                slow_sina = SinaAdjustClient(
                    timeout=float(sync_cfg.get("request_timeout_seconds", 25)),
                    retries=3,
                    pause=0.05,
                )
                for symbol in missing_price_symbols:
                    item = instruments[symbol]
                    try:
                        source = "eastmoney_raw"
                        adj_type = "raw"
                        note = f"{item['name']}：东方财富限速重试成功（原始价+涨跌幅）"
                        try:
                            bars = retry_em.kline(
                                EastMoneyClient.secid(symbol),
                                price_start,
                                as_of,
                                adjust=0,
                            )
                        except Exception:  # noqa: BLE001
                            bars, source, adj_type, fallback_note = _fallback_price_bars(
                                symbol,
                                item,
                                slow_tencent,
                                slow_sina,
                                price_start,
                                as_of,
                            )
                            _apply_cached_amounts(conn, symbol, bars, price_start, as_of)
                            note = f"{item['name']}：限速重试：{fallback_note}"
                            if not raw_fallback_warned:
                                warnings.append(
                                    "东方财富 push2his 行情不可用：降级为腾讯未复权原始价 + "
                                    "新浪复权事件合成总收益；若复权事件也不可用则该标的收益不含分红。"
                                )
                                raw_fallback_warned = True
                        rows = [
                            {
                                "symbol": symbol,
                                "date": bar["date"],
                                **bar,
                                "adj_type": adj_type,
                                "source": source,
                                "updated_at": run_at,
                            }
                            for bar in bars
                        ]
                        conn.execute(
                            "DELETE FROM prices_daily WHERE symbol = ? AND date >= ? AND date <= ?",
                            (symbol, price_start, as_of),
                        )
                        written = upsert_rows(conn, "prices_daily", rows)
                        price_total += written
                        price_source_counts[source] = (
                            price_source_counts.get(source, 0) + 1
                        )
                        failures[:] = [
                            f for f in failures if not f.startswith(f"price {symbol}:")
                        ]
                        log_sync(
                            conn,
                            run_at=run_at,
                            dataset="prices_daily",
                            symbol=symbol,
                            status="ok",
                            rows=written,
                            message=note,
                        )
                    except Exception as exc:  # noqa: BLE001
                        log_sync(
                            conn,
                            run_at=run_at,
                            dataset="prices_daily",
                            symbol=symbol,
                            status="error",
                            rows=0,
                            message=f"慢速重试仍失败：{exc}",
                        )
                    conn.commit()
                    time.sleep(1.0)
                set_meta(
                    conn,
                    "price_sources",
                    _actual_price_sources(conn),
                )
                conn.commit()

            # 3) Stock fundamentals and historical valuation snapshot.
            for number, symbol in enumerate(stock_codes, 1):
                item = instruments[symbol]
                perf_rows: list[dict[str, Any]] = []
                balance_rows: list[dict[str, Any]] = []
                cash_rows: list[dict[str, Any]] = []
                try:
                    perf_rows = client.performance_reports(
                        symbol, fundamental_start, as_of
                    )
                except Exception as exc:  # noqa: BLE001
                    failures.append(f"performance {symbol}: {exc}")
                    log_sync(
                        conn,
                        run_at=run_at,
                        dataset="fundamentals",
                        symbol=symbol,
                        status="error",
                        rows=0,
                        message=f"业绩报表：{exc}",
                    )
                try:
                    balance_rows = client.balance_reports(
                        symbol, fundamental_start, as_of
                    )
                except Exception as exc:  # noqa: BLE001
                    failures.append(f"balance {symbol}: {exc}")
                    log_sync(
                        conn,
                        run_at=run_at,
                        dataset="fundamentals",
                        symbol=symbol,
                        status="warn",
                        rows=0,
                        message=f"资产负债表：{exc}",
                    )
                try:
                    cash_rows = client.cashflow_reports(
                        symbol, fundamental_start, as_of
                    )
                except Exception as exc:  # noqa: BLE001
                    failures.append(f"cashflow {symbol}: {exc}")
                    log_sync(
                        conn,
                        run_at=run_at,
                        dataset="fundamentals",
                        symbol=symbol,
                        status="warn",
                        rows=0,
                        message=f"现金流量表：{exc}",
                    )
                if perf_rows:
                    rows = _merge_fundamentals(
                        symbol, perf_rows, balance_rows, cash_rows, run_at
                    )
                    written = upsert_rows(conn, "fundamentals", rows)
                    log_sync(
                        conn,
                        run_at=run_at,
                        dataset="fundamentals",
                        symbol=symbol,
                        status="ok",
                        rows=written,
                        message=f"{item['name']}：公告日对齐，最近报告 {rows[-1]['report_date']}",
                    )
                conn.commit()
                try:
                    valuation_rows = client.valuations(
                        symbol, valuation_start, as_of
                    )
                    for row in valuation_rows:
                        row["updated_at"] = run_at
                    written = upsert_rows(conn, "valuations", valuation_rows)
                    log_sync(
                        conn,
                        run_at=run_at,
                        dataset="valuations",
                        symbol=symbol,
                        status="ok",
                        rows=written,
                        message=f"{item['name']}",
                    )
                except Exception as exc:  # noqa: BLE001
                    failures.append(f"valuation {symbol}: {exc}")
                    log_sync(
                        conn,
                        run_at=run_at,
                        dataset="valuations",
                        symbol=symbol,
                        status="error",
                        rows=0,
                        message=str(exc),
                    )
                conn.commit()
                if number % 5 == 0 or number == len(stock_codes):
                    log(f"[sync] 财务与估值 {number}/{len(stock_codes)}")

            # 4) Latest official ETF creation-unit shares for the last N sessions.
            if refresh_shares and etf_codes:
                regime_index = str(universe.get("regime_index", "000300"))
                recent_dates = [
                    row[0]
                    for row in conn.execute(
                        "SELECT date FROM index_daily WHERE index_code = ? "
                        "AND date <= ? ORDER BY date DESC LIMIT 25",
                        (regime_index, as_of),
                    ).fetchall()
                ]
                recent_dates = sorted(recent_dates)
                if recent_dates:
                    try:
                        share_result = fetch_recent_etf_shares(
                            etf_codes,
                            recent_dates,
                            timeout=float(
                                sync_cfg.get("request_timeout_seconds", 25)
                            ),
                        )
                        written = upsert_rows(
                            conn, "etf_shares", share_result.rows
                        )
                        log_sync(
                            conn,
                            run_at=run_at,
                            dataset="etf_shares",
                            symbol=None,
                            status="ok" if not share_result.errors else "warn",
                            rows=written,
                            message=(
                                f"交易所最近 {len(recent_dates)} 个交易日份额刷新；"
                                f"错误 {len(share_result.errors)} 个"
                            ),
                        )
                        for error in share_result.errors[:5]:
                            warnings.append(f"ETF 份额：{error}")
                        log(
                            f"[sync] 交易所最新 ETF 份额 {written} 行"
                            f"（{len(share_result.errors)} 个警告）"
                        )
                    except Exception as exc:  # noqa: BLE001
                        warnings.append(f"ETF 份额刷新失败：{exc}")
                        log_sync(
                            conn,
                            run_at=run_at,
                            dataset="etf_shares",
                            symbol=None,
                            status="warn",
                            rows=0,
                            message=str(exc),
                        )
                    conn.commit()

        set_meta(conn, "last_sync_attempt_at", run_at)
        if not failures:
            set_meta(conn, "last_sync_at", run_at)
        else:
            set_meta(conn, "last_sync_partial_at", run_at)
        set_meta(conn, "last_sync_as_of", as_of)
        set_meta(conn, "last_sync_mode", summary["mode"])
        conn.commit()
        summary["counts"] = table_counts(conn)
        summary["finished_at"] = now_iso()
        summary["failures_count"] = len(failures)
        summary["warnings_count"] = len(warnings)
        return summary
    finally:
        conn.close()


def repair_missing_prices(
    root: str | Path | None = None,
    *,
    as_of: str | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Fill only instruments whose local price history is absent or not current.

    Useful after an interrupted/limited free-interface sync. It does not touch
    fundamentals, valuations, shares or existing complete price histories.
    """
    settings = load_settings(root)
    paths = settings["paths"]
    paths.ensure_directories()
    universe = settings["universe"]
    strategy = settings["strategy"]
    sync_cfg = strategy.get("sync", {})
    as_of = as_of or date.today().isoformat()
    init_db(paths.db_path)
    conn = connect(paths.db_path)
    run_at = now_iso()
    instruments = universe_instruments(universe)
    summary: dict[str, Any] = {
        "as_of": as_of,
        "run_at": run_at,
        "repaired": [],
        "failed": [],
        "rows": 0,
    }
    try:
        regime_index = str(universe.get("regime_index", "000300")).zfill(6)
        expected_last = conn.execute(
            "SELECT MAX(date) FROM index_daily WHERE index_code = ? AND date <= ?",
            (regime_index, as_of),
        ).fetchone()[0]
        missing: list[str] = []
        for symbol in instruments:
            row = conn.execute(
                "SELECT COUNT(*), MAX(date) FROM prices_daily WHERE symbol = ?",
                (symbol,),
            ).fetchone()
            if int(row[0] or 0) == 0 or (
                expected_last is not None and (row[1] is None or row[1] < expected_last)
            ):
                missing.append(symbol)
        if expected_last is None:
            summary["failed"] = list(missing)
            log("[repair] 缺少指数日历，无法判断行情是否完整；请先运行 sync。")
            return summary
        log(f"[repair] 待补全标的 {len(missing)} 只：{'、'.join(missing) or '无'}")
        em_client = EastMoneyClient(
            timeout=float(sync_cfg.get("request_timeout_seconds", 25)),
            retries=int(sync_cfg.get("request_retries", 3)),
            pause=float(sync_cfg.get("request_pause_seconds", 0.12)),
        )
        tencent_client = TencentClient(
            timeout=float(sync_cfg.get("request_timeout_seconds", 25)),
            retries=4,
            pause=0.25,
            page_size=600,
        )
        sina_client = SinaAdjustClient(
            timeout=float(sync_cfg.get("request_timeout_seconds", 25)),
            retries=3,
            pause=0.04,
        )
        price_start = str(sync_cfg.get("price_start", "2019-01-01"))
        for number, symbol in enumerate(missing, 1):
            item = instruments[symbol]
            try:
                source = "eastmoney_raw"
                adj_type = "raw"
                note = f"{item['name']}：repair 补全（原始价+涨跌幅；实际成交额）"
                try:
                    bars = em_client.kline(
                        EastMoneyClient.secid(symbol),
                        price_start,
                        as_of,
                        adjust=0,
                    )
                except Exception:  # noqa: BLE001
                    bars, source, adj_type, fallback_note = _fallback_price_bars(
                        symbol, item, tencent_client, sina_client, price_start, as_of
                    )
                    _apply_cached_amounts(conn, symbol, bars, price_start, as_of)
                    note = f"{item['name']}：repair 补全：{fallback_note}"
                rows = [
                    {
                        "symbol": symbol,
                        "date": bar["date"],
                        **bar,
                        "adj_type": adj_type,
                        "source": source,
                        "updated_at": run_at,
                    }
                    for bar in bars
                ]
                conn.execute(
                    "DELETE FROM prices_daily WHERE symbol = ? AND date >= ? AND date <= ?",
                    (symbol, price_start, as_of),
                )
                written = upsert_rows(conn, "prices_daily", rows)
                summary["rows"] += written
                summary["repaired"].append(symbol)
                log_sync(
                    conn,
                    run_at=run_at,
                    dataset="prices_daily",
                    symbol=symbol,
                    status="ok",
                    rows=written,
                    message=note,
                )
                log(f"[repair] {number}/{len(missing)} {symbol} {item['name']} +{written} 行")
            except Exception as exc:  # noqa: BLE001
                summary["failed"].append(symbol)
                log_sync(
                    conn,
                    run_at=run_at,
                    dataset="prices_daily",
                    symbol=symbol,
                    status="error",
                    rows=0,
                    message=f"repair 失败：{exc}",
                )
                log(f"[repair] {symbol} 失败：{str(exc)[:160]}")
            conn.commit()
            time.sleep(0.5)
        set_meta(conn, "last_price_repair_at", run_at)
        conn.commit()
        summary["missing_after"] = [
            symbol
            for symbol in instruments
            if (
                lambda row: int(row[0] or 0) == 0
                or (row[1] is None or row[1] < expected_last)
            )(
                conn.execute(
                    "SELECT COUNT(*), MAX(date) FROM prices_daily WHERE symbol = ?",
                    (symbol,),
                ).fetchone()
            )
        ]
        summary["counts"] = table_counts(conn)
        return summary
    finally:
        conn.close()


def refresh_prices(
    root: str | Path | None = None,
    *,
    as_of: str | None = None,
    source_mode: str = "auto",
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Refresh only index and instrument price histories, replacing each series atomically.

    Primary source is Eastmoney's multiplicative qfq bars with actual turnover.
    If it fails, the fallback is Tencent's *unadjusted* raw price series, not
    Tencent's additive qfq (which can produce negative/distorted historical prices).
    """
    settings = load_settings(root)
    paths = settings["paths"]
    paths.ensure_directories()
    universe = settings["universe"]
    strategy = settings["strategy"]
    sync_cfg = strategy.get("sync", {})
    as_of = as_of or date.today().isoformat()
    init_db(paths.db_path)
    conn = connect(paths.db_path)
    run_at = now_iso()
    instruments = universe_instruments(universe)
    client = EastMoneyClient(
        timeout=float(sync_cfg.get("request_timeout_seconds", 25)),
        retries=max(4, int(sync_cfg.get("request_retries", 3))),
        # A full refresh issues ~60 sequential requests; use a gentler pace so
        # the free endpoint does not throttle near the end of the run.
        pause=max(0.6, float(sync_cfg.get("request_pause_seconds", 0.12))),
    )
    tencent = TencentClient(
        timeout=float(sync_cfg.get("request_timeout_seconds", 25)),
        retries=int(sync_cfg.get("request_retries", 3)),
        pause=0.15,
        page_size=600,
    )
    sina = SinaAdjustClient(
        timeout=float(sync_cfg.get("request_timeout_seconds", 25)),
        retries=int(sync_cfg.get("request_retries", 3)),
        pause=0.03,
    )
    price_start = str(sync_cfg.get("price_start", "2019-01-01"))
    index_start = str(sync_cfg.get("index_start", "2019-01-01"))
    source_counts: dict[str, int] = {}
    failures: list[str] = []
    summary: dict[str, Any] = {
        "as_of": as_of,
        "run_at": run_at,
        "price_sources": source_counts,
        "failures": failures,
        "rows": 0,
    }
    try:
        for index in universe.get("indices", []):
            code = str(index["code"]).zfill(6)
            try:
                source = "eastmoney_push2his"
                if source_mode == "tencent":
                    bars = tencent.index_kline(
                        code, index_start, as_of, exchange=index.get("exchange")
                    )
                    source = "tencent_ifzq"
                else:
                    try:
                        bars = client.kline(index["secid"], index_start, as_of, adjust=0)
                    except Exception:  # noqa: BLE001
                        bars = tencent.index_kline(
                            code, index_start, as_of, exchange=index.get("exchange")
                        )
                        source = "tencent_ifzq"
                rows = [
                    {
                        "index_code": code,
                        "date": bar["date"],
                        "open": bar["open"],
                        "high": bar["high"],
                        "low": bar["low"],
                        "close": bar["close"],
                        "volume": bar["volume"],
                        "amount": bar.get("amount"),
                        "source": source,
                        "updated_at": run_at,
                    }
                    for bar in bars
                ]
                conn.execute(
                    "DELETE FROM index_daily WHERE index_code = ? AND date >= ? AND date <= ?",
                    (code, index_start, as_of),
                )
                written = upsert_rows(conn, "index_daily", rows)
                summary["rows"] += written
                source_counts[source] = source_counts.get(source, 0) + 1
                log_sync(
                    conn,
                    run_at=run_at,
                    dataset="index_daily",
                    symbol=code,
                    status="ok",
                    rows=written,
                    message=f"{index['name']}：refresh-prices（{source}）",
                )
            except Exception as exc:  # noqa: BLE001
                failures.append(f"index {code}: {exc}")
                log_sync(
                    conn,
                    run_at=run_at,
                    dataset="index_daily",
                    symbol=code,
                    status="error",
                    rows=0,
                    message=str(exc),
                )
            conn.commit()
        log(f"[refresh-prices] 指数 {len(universe.get('indices', []))} 个已处理")

        for number, (symbol, item) in enumerate(instruments.items(), 1):
            try:
                # Carry forward the best turnover values already cached before
                # replacing rows with a fallback-derived series. Earlier syncs
                # seed this cache with Eastmoney actual amounts; only dates that
                # never had an actual value use the Tencent estimate.
                preserved_amounts = {
                    row[0]: row[1]
                    for row in conn.execute(
                        "SELECT date, amount FROM prices_daily WHERE symbol = ? "
                        "AND amount IS NOT NULL "
                        "AND date >= ? AND date <= ?",
                        (symbol, price_start, as_of),
                    ).fetchall()
                }
                if source_mode == "tencent":
                    bars, source, adj_type, note = _fallback_price_bars(
                        symbol, item, tencent, sina, price_start, as_of
                    )
                    for bar in bars:
                        if bar["date"] in preserved_amounts:
                            bar["amount"] = preserved_amounts[bar["date"]]
                    note = f"{note}；成交额沿用已缓存的实际值或估算"
                else:
                    source = "eastmoney_raw"
                    adj_type = "raw"
                    note = "原始价+涨跌幅（用于总收益指数）；成交额为实际值"
                    try:
                        bars = client.kline(
                            EastMoneyClient.secid(symbol), price_start, as_of, adjust=0
                        )
                    except Exception:  # noqa: BLE001
                        bars, source, adj_type, note = _fallback_price_bars(
                            symbol, item, tencent, sina, price_start, as_of
                        )
                        for bar in bars:
                            if bar["date"] in preserved_amounts:
                                bar["amount"] = preserved_amounts[bar["date"]]
                rows = [
                    {
                        "symbol": symbol,
                        "date": bar["date"],
                        **bar,
                        "adj_type": adj_type,
                        "source": source,
                        "updated_at": run_at,
                    }
                    for bar in bars
                ]
                conn.execute(
                    "DELETE FROM prices_daily WHERE symbol = ? AND date >= ? AND date <= ?",
                    (symbol, price_start, as_of),
                )
                written = upsert_rows(conn, "prices_daily", rows)
                summary["rows"] += written
                source_counts[source] = source_counts.get(source, 0) + 1
                log_sync(
                    conn,
                    run_at=run_at,
                    dataset="prices_daily",
                    symbol=symbol,
                    status="ok",
                    rows=written,
                    message=f"{item['name']}：refresh-prices（{note}）",
                )
                log(f"[refresh-prices] {number}/{len(instruments)} {symbol} {item['name']} +{written}")
            except Exception as exc:  # noqa: BLE001
                failures.append(f"price {symbol}: {exc}")
                log_sync(
                    conn,
                    run_at=run_at,
                    dataset="prices_daily",
                    symbol=symbol,
                    status="error",
                    rows=0,
                    message=str(exc),
                )
            conn.commit()
        set_meta(
            conn,
            "price_sources",
            _actual_price_sources(conn),
        )
        set_meta(conn, "last_price_refresh_attempt_at", run_at)
        if not failures:
            set_meta(conn, "last_price_refresh_at", run_at)
        else:
            set_meta(conn, "last_price_refresh_partial_at", run_at)
        conn.commit()
        summary["counts"] = table_counts(conn)
        return summary
    finally:
        conn.close()
