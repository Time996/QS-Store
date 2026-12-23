from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import requests


class DataSourceError(RuntimeError):
    pass


def _number(value: Any) -> float | None:
    if value is None or value == "" or value == "-":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _date_only(value: Any) -> str | None:
    if not value:
        return None
    return str(value)[:10]


@dataclass
class EastMoneyClient:
    """东方财富公开行情/数据中心接口的最小客户端。

    接口为免费网页接口，可能调整字段、限流或暂时不可用；所有校验由此客户端承担，
    调用方应将失败写入同步日志并保留上一次成功快照。
    """

    timeout: float = 25.0
    retries: int = 3
    pause: float = 0.12
    session: requests.Session | None = None

    def __post_init__(self) -> None:
        if self.session is None:
            self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
                ),
                "Referer": "https://quote.eastmoney.com/",
                "Accept": "application/json,text/plain,*/*",
            }
        )

    def _get_json(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        last_error: Exception | None = None
        for attempt in range(max(1, self.retries)):
            try:
                response = self.session.get(url, params=params, timeout=self.timeout)
                response.raise_for_status()
                payload = response.json()
                if not isinstance(payload, dict):
                    raise DataSourceError("响应不是 JSON 对象")
                if self.pause:
                    time.sleep(self.pause)
                return payload
            except Exception as exc:  # noqa: BLE001 - network errors need retry
                last_error = exc
                time.sleep(min(4.0, 0.8 * (attempt + 1)))
        raise DataSourceError(f"请求失败（{url}）：{last_error}")

    @staticmethod
    def secid(symbol: str) -> str:
        symbol = str(symbol).zfill(6)
        market = "1" if symbol[0] in {"5", "6", "9"} else "0"
        return f"{market}.{symbol}"

    def kline(
        self,
        secid: str,
        start: str,
        end: str,
        *,
        adjust: int = 1,
    ) -> list[dict[str, Any]]:
        """Fetch daily bars. adjust=1 is forward-adjusted (qfq), 0 is unadjusted."""
        url = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
        params = {
            "secid": secid,
            "klt": "101",
            "fqt": str(adjust),
            "beg": start.replace("-", ""),
            "end": end.replace("-", ""),
            "fields1": "f1,f2,f3,f4,f5,f6",
            "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
        }
        payload = self._get_json(url, params)
        data = payload.get("data")
        if not data:
            raise DataSourceError(f"行情接口无数据：{secid} {start}~{end}")
        rows: list[dict[str, Any]] = []
        for line in data.get("klines") or []:
            parts = str(line).split(",")
            if len(parts) < 11:
                continue
            date = parts[0]
            if date > end:
                continue
            rows.append(
                {
                    "date": date,
                    "open": _number(parts[1]),
                    "close": _number(parts[2]),
                    "high": _number(parts[3]),
                    "low": _number(parts[4]),
                    "volume": _number(parts[5]),
                    "amount": _number(parts[6]),
                    "pct_chg": _number(parts[8]),
                    "turnover_rate": _number(parts[10]),
                }
            )
        if not rows:
            raise DataSourceError(f"行情接口返回空记录：{secid}")
        return rows

    def _paged_datacenter(
        self,
        *,
        report_name: str,
        columns: str,
        filter_expr: str,
        sort_columns: str,
        page_size: int = 500,
    ) -> list[dict[str, Any]]:
        url = "https://datacenter-web.eastmoney.com/api/data/v1/get"
        rows: list[dict[str, Any]] = []
        page = 1
        pages = 1
        while page <= pages:
            params = {
                "reportName": report_name,
                "columns": columns,
                "filter": filter_expr,
                "pageSize": str(page_size),
                "pageNumber": str(page),
                "sortColumns": sort_columns,
                "sortTypes": "-1",
                "source": "WEB",
                "client": "WEB",
            }
            payload = self._get_json(url, params)
            if not payload.get("success", False):
                raise DataSourceError(
                    f"数据中心返回失败：{report_name} {payload.get('message', '')}"
                )
            result = payload.get("result") or {}
            pages = int(result.get("pages") or 0)
            rows.extend(result.get("data") or [])
            if pages <= 0:
                break
            page += 1
        return rows

    def valuations(self, symbol: str, start: str, end: str) -> list[dict[str, Any]]:
        symbol = str(symbol).zfill(6)
        rows = self._paged_datacenter(
            report_name="RPT_VALUEANALYSIS_DET",
            columns=(
                "SECURITY_CODE,TRADE_DATE,PE_TTM,PB_MRQ,PS_TTM,TOTAL_MARKET_CAP"
            ),
            filter_expr=(
                f'(SECURITY_CODE="{symbol}")'
                f"(TRADE_DATE>='{start}')"
            ),
            sort_columns="TRADE_DATE",
        )
        result: list[dict[str, Any]] = []
        for row in rows:
            date = _date_only(row.get("TRADE_DATE"))
            if not date or date > end:
                continue
            result.append(
                {
                    "symbol": symbol,
                    "date": date,
                    "pe_ttm": _number(row.get("PE_TTM")),
                    "pb": _number(row.get("PB_MRQ")),
                    "ps_ttm": _number(row.get("PS_TTM")),
                    "total_market_cap": _number(row.get("TOTAL_MARKET_CAP")),
                    "source": "eastmoney_datacenter",
                }
            )
        return result

    def performance_reports(self, symbol: str, start: str, end: str) -> list[dict[str, Any]]:
        symbol = str(symbol).zfill(6)
        rows = self._paged_datacenter(
            report_name="RPT_LICO_FN_CPD",
            columns=(
                "SECURITY_CODE,SECURITY_NAME_ABBR,REPORTDATE,NOTICE_DATE,"
                "BASIC_EPS,TOTAL_OPERATE_INCOME,PARENT_NETPROFIT,WEIGHTAVG_ROE,"
                "YSTZ,SJLTZ,BPS,MGJYXJJE,XSMLL,ZXGXL,PUBLISHNAME"
            ),
            filter_expr=(
                f'(SECURITY_CODE="{symbol}")'
                f"(REPORTDATE>='{start}')"
            ),
            sort_columns="REPORTDATE",
        )
        result: list[dict[str, Any]] = []
        for row in rows:
            report_date = _date_only(row.get("REPORTDATE"))
            notice_date = _date_only(row.get("NOTICE_DATE"))
            if not report_date or not notice_date or report_date > end or notice_date > end:
                continue
            result.append(
                {
                    "symbol": symbol,
                    "report_date": report_date,
                    "notice_date": notice_date,
                    "revenue_cum": _number(row.get("TOTAL_OPERATE_INCOME")),
                    "net_profit_cum": _number(row.get("PARENT_NETPROFIT")),
                    "roe_weighted": _number(row.get("WEIGHTAVG_ROE")),
                    "rev_yoy": _number(row.get("YSTZ")),
                    "profit_yoy": _number(row.get("SJLTZ")),
                    "gross_margin": _number(row.get("XSMLL")),
                    "eps": _number(row.get("BASIC_EPS")),
                    "bps": _number(row.get("BPS")),
                    "dividend_yield": _number(row.get("ZXGXL")),
                    "industry": row.get("PUBLISHNAME") or "",
                }
            )
        return result

    def balance_reports(self, symbol: str, start: str, end: str) -> list[dict[str, Any]]:
        symbol = str(symbol).zfill(6)
        rows = self._paged_datacenter(
            report_name="RPT_DMSK_FN_BALANCE",
            columns=(
                "SECURITY_CODE,REPORT_DATE,NOTICE_DATE,"
                "DEBT_ASSET_RATIO,TOTAL_ASSETS,TOTAL_LIABILITIES,TOTAL_EQUITY"
            ),
            filter_expr=(
                f'(SECURITY_CODE="{symbol}")'
                f"(REPORT_DATE>='{start}')"
            ),
            sort_columns="REPORT_DATE",
        )
        out: dict[str, dict[str, Any]] = {}
        for row in rows:
            report_date = _date_only(row.get("REPORT_DATE"))
            if not report_date or report_date > end:
                continue
            out[report_date] = {
                "debt_ratio": _number(row.get("DEBT_ASSET_RATIO")),
            }
        return [{"report_date": date, **values} for date, values in out.items()]

    def cashflow_reports(self, symbol: str, start: str, end: str) -> list[dict[str, Any]]:
        symbol = str(symbol).zfill(6)
        rows = self._paged_datacenter(
            report_name="RPT_DMSK_FN_CASHFLOW",
            columns="SECURITY_CODE,REPORT_DATE,NOTICE_DATE,NETCASH_OPERATE",
            filter_expr=(
                f'(SECURITY_CODE="{symbol}")'
                f"(REPORT_DATE>='{start}')"
            ),
            sort_columns="REPORT_DATE",
        )
        out: dict[str, dict[str, Any]] = {}
        for row in rows:
            report_date = _date_only(row.get("REPORT_DATE"))
            if not report_date or report_date > end:
                continue
            out[report_date] = {"ocf_cum": _number(row.get("NETCASH_OPERATE"))}
        return [{"report_date": date, **values} for date, values in out.items()]
