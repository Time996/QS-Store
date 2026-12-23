from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Any

import requests

from ..utils import now_iso


def _parse_number(value: Any) -> float | None:
    try:
        return float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        return None


@dataclass
class ShareFetchResult:
    rows: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


class ExchangeShareClient:
    """上交所/深交所 ETF 份额官方披露接口。

    上交所 TOT_VOL 与深交所 current_size 按照原研究口径除以 10000，统一为“亿份”。
    """

    def __init__(self, timeout: float = 25.0, pause: float = 0.1) -> None:
        self.timeout = timeout
        self.pause = pause
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
                )
            }
        )

    def _get(self, url: str, params: dict[str, Any], referer: str) -> requests.Response:
        response = self.session.get(
            url, params=params, headers={"Referer": referer}, timeout=self.timeout
        )
        response.raise_for_status()
        return response

    def fetch_sse(
        self, codes: list[str], trading_dates: list[str]
    ) -> ShareFetchResult:
        result = ShareFetchResult()
        wanted = set(codes)
        stamp = now_iso()
        for day in trading_dates:
            params = {
                "isPagination": "true",
                "pageHelp.pageSize": "10000",
                "pageHelp.pageNo": "1",
                "pageHelp.beginPage": "1",
                "pageHelp.cacheSize": "1",
                "pageHelp.endPage": "1",
                "sqlId": "COMMON_SSE_ZQPZ_ETFZL_XXPL_ETFGM_SEARCH_L",
                "STAT_DATE": day,
            }
            ok = False
            last_error = ""
            for attempt in range(2):
                try:
                    response = self._get(
                        "https://query.sse.com.cn/commonQuery.do",
                        params,
                        "https://www.sse.com.cn/",
                    )
                    items = response.json().get("result") or []
                    for item in items:
                        code = str(item.get("SEC_CODE", "")).zfill(6)
                        if (
                            code in wanted
                            and _parse_number(item.get("TOT_VOL")) is not None
                            and str(item.get("STAT_DATE")) == day
                        ):
                            result.rows.append(
                                {
                                    "symbol": code,
                                    "date": day,
                                    "shares": float(item["TOT_VOL"]) / 10000.0,
                                    "source": "SSE_official",
                                    "updated_at": stamp,
                                }
                            )
                    ok = True
                    break
                except Exception as exc:  # noqa: BLE001
                    last_error = str(exc)[:160]
                    time.sleep(0.8 * (attempt + 1))
            if not ok:
                result.errors.append(f"SSE {day}: {last_error}")
            if self.pause:
                time.sleep(self.pause)
        return result

    def fetch_szse(
        self,
        codes: list[str],
        trading_dates: list[str],
    ) -> ShareFetchResult:
        result = ShareFetchResult()
        if not trading_dates:
            return result
        start, end = min(trading_dates), max(trading_dates)
        wanted = set(trading_dates)
        stamp = now_iso()
        for code in codes:
            page = 1
            try:
                while True:
                    params = {
                        "SHOWTYPE": "JSON",
                        "CATALOGID": "scsj_fund_jjgm",
                        "TABKEY": "tab1",
                        "jjlb": "ETF",
                        "txtStart": start,
                        "txtEnd": end,
                        "txtDm": code,
                        "PAGENO": str(page),
                        "random": str(random.random()),
                    }
                    response = self._get(
                        "https://www.szse.cn/api/report/ShowReport/data",
                        params,
                        "https://www.szse.cn/market/fund/volume/etf/index.html",
                    )
                    reports = response.json()
                    report = reports[0] if reports else {}
                    for row in report.get("data") or []:
                        day = str(row.get("size_date", ""))
                        size = _parse_number(row.get("current_size"))
                        if (
                            str(row.get("fund_code", "")).zfill(6) == code
                            and day in wanted
                            and size is not None
                        ):
                            result.rows.append(
                                {
                                    "symbol": code,
                                    "date": day,
                                    "shares": size / 10000.0,
                                    "source": "SZSE_official",
                                    "updated_at": stamp,
                                }
                            )
                    page_count = int(
                        (report.get("metadata") or {}).get("pagecount") or 0
                    )
                    if page >= page_count:
                        break
                    page += 1
                if self.pause:
                    time.sleep(self.pause)
            except Exception as exc:  # noqa: BLE001
                result.errors.append(f"SZSE {code}: {str(exc)[:160]}")
        return result


def fetch_recent_etf_shares(
    codes: list[str],
    trading_dates: list[str],
    *,
    timeout: float = 25.0,
) -> ShareFetchResult:
    if not trading_dates:
        return ShareFetchResult()
    client = ExchangeShareClient(timeout=timeout)
    sse_codes = [c for c in codes if c.startswith("5")]
    szse_codes = [c for c in codes if c.startswith("1")]
    combined = ShareFetchResult()
    if sse_codes:
        res = client.fetch_sse(sse_codes, trading_dates)
        combined.rows.extend(res.rows)
        combined.errors.extend(res.errors)
    if szse_codes:
        res = client.fetch_szse(szse_codes, trading_dates)
        combined.rows.extend(res.rows)
        combined.errors.extend(res.errors)
    return combined
