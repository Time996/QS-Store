from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import requests


class TencentDataError(RuntimeError):
    pass


def _float(value: Any) -> float | None:
    if value in (None, "", "-", "--"):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


@dataclass
class TencentClient:
    """腾讯行情备用客户端。

    腾讯接口单次最多约 639 条有效记录，且一次请求 640 条可能丢失最新一天；
    因此这里固定按 600 条向历史方向翻页。其 qfq 序列是加算现金分红构造，
    高股息标的历史价格可能为负、比值收益会失真，故平台不采用其 qfq 计算收益，
    仅提供未复权原始价作为东方财富不可用时的降级备用源。
    """

    timeout: float = 25.0
    retries: int = 3
    pause: float = 0.05
    page_size: int = 600

    def __post_init__(self) -> None:
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
                ),
                "Referer": "https://gu.qq.com/",
            }
        )

    @staticmethod
    def _prefix(symbol: str, exchange: str | None = None) -> str:
        symbol = str(symbol).zfill(6)
        if exchange:
            return "sh" if exchange.upper() == "SH" else "sz"
        return "sh" if symbol[0] in {"5", "6", "9"} else "sz"

    @staticmethod
    def amount_multiplier(symbol: str) -> float:
        """Tencent reports STAR-board (688/689) stock volume in shares, others in lots."""
        code = str(symbol).zfill(6)
        return 1.0 if code.startswith(("688", "689")) else 100.0

    def _get_json(self, url: str) -> dict[str, Any]:
        candidates = [url]
        if url.startswith("https://ifzq.gtimg.cn/"):
            candidates.extend(
                [
                    url.replace(
                        "https://ifzq.gtimg.cn/", "https://web.ifzq.gtimg.cn/"
                    ),
                    url.replace(
                        "https://ifzq.gtimg.cn/",
                        "https://proxy.finance.qq.com/ifzqgtimg/",
                    ),
                ]
            )
        last_error: Exception | None = None
        for attempt in range(max(1, self.retries)):
            for candidate in candidates:
                try:
                    response = self.session.get(candidate, timeout=self.timeout)
                    response.raise_for_status()
                    payload = response.json()
                    if not isinstance(payload, dict):
                        raise TencentDataError("响应不是 JSON 对象")
                    return payload
                except Exception as exc:  # noqa: BLE001
                    last_error = exc
            time.sleep(min(4.0, 0.8 * (attempt + 1)))
        raise TencentDataError(f"腾讯行情请求失败：{last_error}")

    def _fetch_pages(
        self,
        symbol: str,
        start: str,
        end: str,
        *,
        exchange: str | None = None,
        adjust: str = "qfq",
    ) -> list[list[Any]]:
        prefixed = self._prefix(symbol, exchange) + str(symbol).zfill(6)
        cursor = end
        collected: dict[str, list[Any]] = {}
        for _page in range(12):
            url = (
                "https://ifzq.gtimg.cn/appstock/app/fqkline/get"
                f"?param={prefixed},day,{start},{cursor},{self.page_size},{adjust}"
            )
            payload = self._get_json(url)
            data = payload.get("data") or {}
            block = data.get(prefixed) if isinstance(data, dict) else None
            if not isinstance(block, dict):
                break
            rows = block.get("qfqday") or block.get("day") or []
            if not rows:
                break
            added = 0
            for row in rows:
                if not isinstance(row, (list, tuple)) or len(row) < 6:
                    continue
                day = str(row[0])
                if start <= day <= end and day not in collected:
                    collected[day] = [row[0], row[1], row[2], row[3], row[4], row[5]]
                    added += 1
            earliest = min(str(row[0]) for row in rows if isinstance(row, (list, tuple)) and row)
            if earliest <= start or added == 0:
                break
            cursor = (date.fromisoformat(earliest) - timedelta(days=1)).isoformat()
            if self.pause:
                time.sleep(self.pause)
        return [collected[day] for day in sorted(collected)]

    def index_kline(
        self, symbol: str, start: str, end: str, *, exchange: str | None = None
    ) -> list[dict[str, Any]]:
        rows = self._fetch_pages(symbol, start, end, exchange=exchange, adjust="")
        if not rows:
            raise TencentDataError(f"腾讯指数行情为空：{symbol}")
        out: list[dict[str, Any]] = []
        for row in rows:
            day, open_, close, high, low, volume = row[:6]
            out.append(
                {
                    "date": str(day),
                    "open": _float(open_),
                    "close": _float(close),
                    "high": _float(high),
                    "low": _float(low),
                    "volume": _float(volume),
                    "amount": None,
                }
            )
        return out

    def security_kline(
        self,
        symbol: str,
        start: str,
        end: str,
        *,
        exchange: str | None = None,
    ) -> list[dict[str, Any]]:
        qfq_rows = self._fetch_pages(
            symbol, start, end, exchange=exchange, adjust="qfq"
        )
        if not qfq_rows:
            raise TencentDataError(f"腾讯前复权行情为空：{symbol}")
        raw_rows = self._fetch_pages(symbol, start, end, exchange=exchange, adjust="")
        raw_by_date: dict[str, tuple[float | None, float | None]] = {}
        for row in raw_rows:
            raw_by_date[str(row[0])] = (_float(row[2]), _float(row[5]))
        out: list[dict[str, Any]] = []
        for row in qfq_rows:
            day, open_, close, high, low, volume = row[:6]
            raw_close, raw_volume = raw_by_date.get(str(day), (None, None))
            # A-share volume is reported in lots (100 shares); ETFs follow the same unit
            # in this endpoint. Using the unadjusted price keeps the liquidity proxy
            # free from future dividend information embedded in qfq prices.
            amount = (
                raw_close * raw_volume * self.amount_multiplier(symbol)
                if raw_close is not None and raw_volume is not None
                else None
            )
            out.append(
                {
                    "date": str(day),
                    "open": _float(open_),
                    "close": _float(close),
                    "high": _float(high),
                    "low": _float(low),
                    "volume": _float(volume),
                    "amount": amount,
                    "turnover_rate": None,
                }
            )
        return out

    def raw_security_kline(
        self,
        symbol: str,
        start: str,
        end: str,
        *,
        exchange: str | None = None,
    ) -> list[dict[str, Any]]:
        """Unadjusted bars used only as a degraded fallback when Eastmoney is down.

        Tencent's qfq series is constructed additively and can even become negative
        for high-dividend stocks, so it must not be used for return calculations.
        The raw series avoids that distortion; it simply excludes distributions,
        which is disclosed in report_data.json health notes and the methodology.
        """
        rows = self._fetch_pages(symbol, start, end, exchange=exchange, adjust="")
        if not rows:
            raise TencentDataError(f"腾讯未复权行情为空：{symbol}")
        out: list[dict[str, Any]] = []
        for row in rows:
            day, open_, close, high, low, volume = row[:6]
            close_value = _float(close)
            volume_value = _float(volume)
            out.append(
                {
                    "date": str(day),
                    "open": _float(open_),
                    "close": close_value,
                    "high": _float(high),
                    "low": _float(low),
                    "volume": volume_value,
                    "amount": (
                        close_value * volume_value * self.amount_multiplier(symbol)
                        if close_value is not None and volume_value is not None
                        else None
                    ),
                    "turnover_rate": None,
                }
            )
        return out
