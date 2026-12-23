from __future__ import annotations

import io
import json
import re
import time
import warnings
from datetime import date, timedelta
from typing import Any, Callable, Iterable

import pandas as pd
import requests

from .eastmoney import EastMoneyClient


class FullMarketDataError(RuntimeError):
    pass


def _number(value: Any) -> float | None:
    if value in (None, "", "-", "--"):
        return None
    try:
        number = float(str(value).replace(",", "").replace("%", "").strip())
        return number
    except (TypeError, ValueError):
        return None


def _iso_date(value: Any) -> str | None:
    if value is None:
        return None
    try:
        stamp = pd.to_datetime(value, errors="coerce")
    except Exception:  # noqa: BLE001
        return None
    if pd.isna(stamp):
        return None
    return stamp.strftime("%Y-%m-%d")


def _get_with_retry(
    session: requests.Session,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 25,
    retries: int = 3,
    pause: float = 0.3,
) -> requests.Response:
    last_error: Exception | None = None
    for attempt in range(max(1, retries)):
        try:
            response = session.get(
                url, params=params, headers=headers, timeout=timeout
            )
            response.raise_for_status()
            if pause:
                time.sleep(pause)
            return response
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            time.sleep(min(4.0, 0.8 * (attempt + 1)))
    raise FullMarketDataError(f"请求失败：{url}：{last_error}")


def _post_with_retry(
    session: requests.Session,
    url: str,
    *,
    data: dict[str, Any],
    headers: dict[str, str] | None = None,
    timeout: float = 25,
    retries: int = 3,
    pause: float = 0.15,
) -> requests.Response:
    last_error: Exception | None = None
    for attempt in range(max(1, retries)):
        try:
            response = session.post(
                url, data=data, headers=headers, timeout=timeout
            )
            response.raise_for_status()
            if pause:
                time.sleep(pause)
            return response
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            time.sleep(min(4.0, 0.8 * (attempt + 1)))
    raise FullMarketDataError(f"请求失败：{url}：{last_error}")


def _fetch_sse_stocks(
    session: requests.Session, stock_type: str, board: str
) -> list[dict[str, Any]]:
    params = {
        "STOCK_TYPE": stock_type,
        "REG_PROVINCE": "",
        "CSRC_CODE": "",
        "STOCK_CODE": "",
        "sqlId": "COMMON_SSE_CP_GPJCTPZ_GPLB_GP_L",
        "COMPANY_STATUS": "2,4,5,7,8",
        "type": "inParams",
        "isPagination": "true",
        "pageHelp.cacheSize": "1",
        "pageHelp.beginPage": "1",
        "pageHelp.pageSize": "10000",
        "pageHelp.pageNo": "1",
        "pageHelp.endPage": "1",
    }
    response = _get_with_retry(
        session,
        "https://query.sse.com.cn/sseQuery/commonQuery.do",
        params=params,
        headers={
            "Referer": "https://www.sse.com.cn/assortment/stock/list/share/",
            "User-Agent": "Mozilla/5.0",
        },
    )
    items = (response.json() or {}).get("result") or []
    rows: list[dict[str, Any]] = []
    for item in items:
        code = str(item.get("A_STOCK_CODE") or "").strip().zfill(6)
        if not code.isdigit() or len(code) != 6:
            continue
        rows.append(
            {
                "symbol": code,
                "name": str(item.get("SEC_NAME_CN") or "").strip(),
                "exchange": "SH",
                "board": board,
                "listing_date": _iso_date(item.get("LIST_DATE")),
                "industry": None,
                "asset_type": "stock",
            }
        )
    return rows


def _fetch_szse_stocks(session: requests.Session) -> list[dict[str, Any]]:
    response = _get_with_retry(
        session,
        "https://www.szse.cn/api/report/ShowReport",
        params={
            "SHOWTYPE": "xlsx",
            "CATALOGID": "1110",
            "TABKEY": "tab1",
            "random": "0.6935816432433362",
        },
        headers={"User-Agent": "Mozilla/5.0", "Referer": "https://www.szse.cn/"},
        timeout=30,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        frame = pd.read_excel(io.BytesIO(response.content), dtype={"A股代码": str})
    rows: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        raw_code = str(row.get("A股代码") or "").split(".")[0].strip()
        if not raw_code.isdigit():
            continue
        code = raw_code.zfill(6)
        rows.append(
            {
                "symbol": code,
                "name": re.sub(r"\s+", "", str(row.get("A股简称") or "")).strip(),
                "exchange": "SZ",
                "board": str(row.get("板块") or "").strip(),
                "listing_date": _iso_date(row.get("A股上市日期")),
                "industry": str(row.get("所属行业") or "").strip() or None,
                "asset_type": "stock",
            }
        )
    return rows


def _fetch_bse_stocks(session: requests.Session) -> list[dict[str, Any]]:
    url = "https://www.bse.cn/nqxxController/nqxxCnzq.do"
    payload: dict[str, Any] = {
        "page": "0",
        "typejb": "T",
        "xxfcbj[]": "2",
        "xxzqdm": "",
        "sortfield": "xxzqdm",
        "sorttype": "asc",
    }
    headers = {"User-Agent": "Mozilla/5.0"}
    first = _post_with_retry(session, url, data=payload, headers=headers)
    text = first.text
    parsed = json.loads(text[text.find("[") : -1])
    total_pages = int(parsed[0].get("totalPages") or 1)
    items: list[dict[str, Any]] = list(parsed[0].get("content") or [])
    for page in range(1, total_pages):
        payload["page"] = str(page)
        response = _post_with_retry(session, url, data=payload, headers=headers)
        text = response.text
        parsed = json.loads(text[text.find("[") : -1])
        items.extend(parsed[0].get("content") or [])
    rows: list[dict[str, Any]] = []
    for item in items:
        code = str(item.get("xxzqdm") or "").strip().zfill(6)
        if not code.isdigit():
            continue
        listing = item.get("xxgprq") or item.get("fxssrq")
        rows.append(
            {
                "symbol": code,
                "name": str(item.get("xxzqjc") or "").strip(),
                "exchange": "BJ",
                "board": "北交所",
                "listing_date": _iso_date(str(listing) if listing else None),
                "industry": str(item.get("xxhyzl") or "").strip() or None,
                "asset_type": "stock",
            }
        )
    return rows


def fetch_stock_universe(
    *,
    pause: float = 0.25,
    retries: int = 3,
    timeout: float = 25,
    log: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """All listed A shares from the three official exchange lists (SH/SZ/BJ)."""
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0"})
    rows: list[dict[str, Any]] = []
    for stock_type, board in (("1", "上交所主板"), ("8", "上交所科创板")):
        rows.extend(_fetch_sse_stocks(session, stock_type, board))
        time.sleep(pause)
    rows.extend(_fetch_szse_stocks(session))
    time.sleep(pause)
    rows.extend(_fetch_bse_stocks(session))
    if log:
        log(f"[fullmarket] 交易所股票名单：{len(rows)} 只")
    # Deduplicate defensively by symbol, keeping the first official record.
    unique: dict[str, dict[str, Any]] = {}
    for row in rows:
        unique.setdefault(row["symbol"], row)
    return list(unique.values())


def fetch_etf_snapshot(
    *,
    timeout: float = 25,
    retries: int = 3,
    pause: float = 0.25,
) -> list[dict[str, Any]]:
    """Sina ETF list with latest quote fields (all ETF funds)."""
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": "Mozilla/5.0",
            "Referer": "https://vip.stock.finance.sina.com.cn/",
        }
    )
    url = (
        "https://vip.stock.finance.sina.com.cn/quotes_service/api/jsonp.php/"
        "IO.XSRV2.CallbackList['da_yPT46_Ll7K6WD']/Market_Center.getHQNodeDataSimple"
    )
    response = _get_with_retry(
        session,
        url,
        params={
            "page": "1",
            "num": "5000",
            "sort": "symbol",
            "asc": "0",
            "node": "etf_hq_fund",
            "[object HTMLDivElement]": "qvvne",
        },
        timeout=timeout,
        retries=retries,
        pause=pause,
    )
    text = response.text
    start = text.find("([")
    end = text.rfind("])")
    if start < 0 or end <= start:
        raise FullMarketDataError("新浪 ETF 列表返回格式变化")
    data = json.loads(text[start + 1 : end + 1])
    rows: list[dict[str, Any]] = []
    for item in data:
        raw_symbol = str(item.get("symbol") or "")
        code = str(item.get("code") or raw_symbol[2:]).zfill(6)
        if not code.isdigit():
            continue
        exchange = raw_symbol[:2].upper() if raw_symbol[:2].lower() in {"sh", "sz"} else (
            "SH" if code[0] in {"5", "6"} else "SZ"
        )
        rows.append(
            {
                "symbol": code,
                "name": str(item.get("name") or "").strip(),
                "exchange": exchange,
                "price": _number(item.get("trade")),
                "pct_chg": _number(item.get("changepercent")),
                "volume": _number(item.get("volume")),
                "amount_cny": _number(item.get("amount")),
                "asset_type": "etf",
            }
        )
    return rows


def fetch_tencent_quotes(
    symbols: Iterable[tuple[str, str]],
    *,
    batch_size: int = 400,
    pause: float = 0.25,
    timeout: float = 25,
    retries: int = 3,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Bulk latest quotes for stocks (Tencent qt.gtimg.cn).

    Field indices follow the commonly documented Tencent 88-field quote layout.
    Only fields used by the platform are extracted.
    """
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0", "Referer": "https://gu.qq.com/"})
    items = [(str(symbol).zfill(6), str(exchange).upper()) for symbol, exchange in symbols]
    quotes: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    prefix_map = {"SH": "sh", "SZ": "sz", "BJ": "bj"}
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        prefixed = ",".join(prefix_map.get(ex, "sz") + code for code, ex in batch)
        url = "https://qt.gtimg.cn/q=" + prefixed
        try:
            response = _get_with_retry(
                session, url, timeout=timeout, retries=retries, pause=pause
            )
            text = response.content.decode("gbk", errors="ignore")
            for line in text.split(";"):
                if '="' not in line:
                    continue
                body = line.split('="', 1)[1].rstrip('"').strip()
                parts = body.split("~")
                if len(parts) < 50:
                    continue
                code = str(parts[2]).zfill(6)
                price = _number(parts[3])
                amount_wan = _number(parts[37])
                quotes[code] = {
                    "quote_name": parts[1],
                    "price": price,
                    "prev_close": _number(parts[4]),
                    "open": _number(parts[5]),
                    "volume_lots": _number(parts[6]),
                    "quote_time": parts[30] if len(parts) > 30 else "",
                    "pct_chg": _number(parts[32]),
                    "high": _number(parts[33]),
                    "low": _number(parts[34]),
                    "amount_cny": amount_wan * 10000.0 if amount_wan is not None else 0.0,
                    "turnover_rate": _number(parts[38]),
                    "pe_ttm": _number(parts[39]),
                    "total_market_cap_yi": _number(parts[45]),
                    "pb": _number(parts[46]),
                    "volume_ratio": _number(parts[49]) if len(parts) > 49 else None,
                }
        except Exception as exc:  # noqa: BLE001
            errors.append(f"腾讯批量行情 {start}~{start + len(batch)}: {exc}")
    return quotes, errors


def resolve_latest_trade_date(
    client: EastMoneyClient, as_of: str, lookback_days: int = 15
) -> str:
    as_of_date = date.fromisoformat(as_of)
    url = "https://datacenter-web.eastmoney.com/api/data/v1/get"
    for delta in range(lookback_days + 1):
        candidate = as_of_date - timedelta(days=delta)
        if candidate.weekday() >= 5:
            continue
        payload = client._get_json(  # noqa: SLF001 - shared retrying HTTP client
            url,
            {
                "reportName": "RPT_VALUEANALYSIS_DET",
                "columns": "TRADE_DATE",
                "filter": f"(TRADE_DATE='{candidate.isoformat()}')",
                "pageSize": "1",
                "pageNumber": "1",
                "sortColumns": "TRADE_DATE",
                "sortTypes": "-1",
                "source": "WEB",
                "client": "WEB",
            },
        )
        result = payload.get("result") or {}
        if result.get("data"):
            return candidate.isoformat()
    raise FullMarketDataError(f"截至 {as_of} 的最近 {lookback_days} 天未找到估值快照交易日")


def latest_report_period(as_of: str) -> str:
    """Latest statutory quarterly report period whose filing deadline has passed."""
    current = date.fromisoformat(as_of)
    candidates: list[date] = []
    for year in (current.year - 1, current.year):
        periods = [
            (date(year, 3, 31), date(year, 4, 30)),
            (date(year, 6, 30), date(year, 8, 31)),
            (date(year, 9, 30), date(year, 10, 31)),
            (date(year, 12, 31), date(year + 1, 4, 30)),
        ]
        for period_end, deadline in periods:
            if deadline <= current and period_end <= current:
                candidates.append(period_end)
    if not candidates:
        raise FullMarketDataError(f"无法确定 {as_of} 对应的最新报告期")
    return max(candidates).isoformat()


def fetch_valuation_snapshot(
    client: EastMoneyClient, trade_date: str
) -> pd.DataFrame:
    rows = client._paged_datacenter(  # noqa: SLF001
        report_name="RPT_VALUEANALYSIS_DET",
        columns=(
            "SECURITY_CODE,SECURITY_NAME_ABBR,BOARD_NAME,CLOSE_PRICE,CHANGE_RATE,"
            "TOTAL_MARKET_CAP,PE_TTM,PB_MRQ,PS_TTM,TOTAL_SHARES,FREE_SHARES_A,TRADE_DATE"
        ),
        filter_expr=f"(TRADE_DATE='{trade_date}')",
        sort_columns="TOTAL_MARKET_CAP",
    )
    return pd.DataFrame(rows)


def fetch_performance_snapshot(
    client: EastMoneyClient, report_date: str, as_of: str
) -> pd.DataFrame:
    rows = client._paged_datacenter(  # noqa: SLF001
        report_name="RPT_LICO_FN_CPD",
        columns=(
            "SECURITY_CODE,SECURITY_NAME_ABBR,SECURITY_TYPE,REPORTDATE,NOTICE_DATE,"
            "TOTAL_OPERATE_INCOME,PARENT_NETPROFIT,BASIC_EPS,WEIGHTAVG_ROE,YSTZ,SJLTZ,"
            "BPS,MGJYXJJE,XSMLL,ZXGXL,PUBLISHNAME,TRADE_MARKET"
        ),
        filter_expr=f"(REPORTDATE='{report_date}')",
        sort_columns="TOTAL_OPERATE_INCOME",
    )
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame = frame[frame["SECURITY_TYPE"] == "A股"].copy()
        if "NOTICE_DATE" in frame.columns:
            frame["NOTICE_DATE"] = frame["NOTICE_DATE"].astype(str).str[:10]
            frame = frame[frame["NOTICE_DATE"] <= as_of]
        frame["SECURITY_CODE"] = frame["SECURITY_CODE"].astype(str).str.zfill(6)
        frame = frame.drop_duplicates("SECURITY_CODE", keep="first")
    return frame


def classify_etf(
    name: str,
    exclude_rules: list[dict[str, Any]],
    include_keywords: list[str] | None = None,
) -> tuple[str, str]:
    upper = str(name).upper()
    # Explicit A-share exceptions override broad exclusion keywords. Examples:
    # 富时A50 / 标普A股红利 are A-share indices; cash-flow ETFs are equity, not money funds.
    for keyword in include_keywords or []:
        if str(keyword).upper() in upper:
            return "a_equity", ""
    for rule in exclude_rules:
        keywords = [str(k).upper() for k in rule.get("keywords", [])]
        if any(keyword in upper for keyword in keywords):
            category = str(rule.get("category", "非权益"))
            return f"excluded_{category}", f"非A股权益ETF（{category}）"
    return "a_equity", ""


def is_st_name(name: str) -> bool:
    cleaned = re.sub(r"\s+", "", str(name)).upper()
    return "ST" in cleaned or "退" in cleaned
