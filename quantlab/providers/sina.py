from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import requests


class SinaAdjustError(RuntimeError):
    pass


def _normalize_etf_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse duplicate split-factor rows to the actual ex-date.

    Sina sometimes emits the same new share factor twice: once on the share
    registration date and again on the ex-date (e.g. 510500 on 2022-08-26 and
    2022-08-29). Applying the new factor on the registration date moves the
    whole corporate-action gap one day early and creates a spurious +14%
    return followed by a spurious -13% return. For each factor change, if the
    same new factor is repeated within a short window, use the last date of
    that run. Dividend-only events (unchanged share factor) are untouched.
    """
    ordered = sorted(events, key=lambda e: str(e["date"]))
    out: list[dict[str, Any]] = []
    i = 0
    while i < len(ordered):
        current = ordered[i]
        if i == 0:
            out.append(dict(current))
            i += 1
            continue
        previous_factor = float(ordered[i - 1]["share_factor"])
        current_factor = float(current["share_factor"])
        if abs(current_factor - previous_factor) > 1e-10:
            j = i
            while j + 1 < len(ordered):
                try:
                    gap = (
                        pd.Timestamp(ordered[j + 1]["date"])
                        - pd.Timestamp(ordered[j]["date"])
                    ).days
                except Exception:  # noqa: BLE001
                    gap = 999
                same_factor = abs(float(ordered[j + 1]["share_factor"]) - current_factor) <= 1e-10
                if same_factor and gap <= 7:
                    j += 1
                else:
                    break
            out.append(dict(ordered[j]))
            i = j + 1
        else:
            out.append(dict(current))
            i += 1
    return out


@dataclass
class SinaAdjustClient:
    """Sina corporate-action events used with Tencent raw bars.

    - Stocks: qfq.js exposes a multiplicative front-adjustment factor ``f``;
      total-return price is raw_close / f (f is forward-filled from its event dates).
    - ETFs: hfq.js exposes cumulative share factor ``s`` and cumulative cash
      dividend ``u``; total-return price is raw_close * s + u. This captures both
      share splits/conversions and cash distributions without additive qfq prices.

    These series are requested only when Eastmoney's raw+change-rate feed is
    unavailable. Adjustment events are fetched for the whole history (cheap JSON).
    """

    timeout: float = 20.0
    retries: int = 3
    pause: float = 0.03
    session: requests.Session | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
                ),
                "Referer": "https://finance.sina.com.cn/",
            }
        )

    @staticmethod
    def _prefix(symbol: str, exchange: str | None) -> str:
        symbol = str(symbol).zfill(6)
        if exchange:
            return "sh" if exchange.upper() == "SH" else "sz"
        return "sh" if symbol[0] in {"5", "6", "9"} else "sz"

    def _script_json(self, url: str) -> dict[str, Any]:
        last_error: Exception | None = None
        for attempt in range(max(1, self.retries)):
            try:
                response = self.session.get(url, timeout=self.timeout)
                response.raise_for_status()
                text = response.text
                start = text.find("{")
                end = text.rfind("}")
                if start < 0 or end <= start:
                    raise SinaAdjustError("复权脚本为空或格式变化")
                payload = json.loads(text[start : end + 1])
                if not isinstance(payload, dict):
                    raise SinaAdjustError("复权脚本不是 JSON 对象")
                if self.pause:
                    time.sleep(self.pause)
                return payload
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                time.sleep(min(3.0, 0.6 * (attempt + 1)))
        raise SinaAdjustError(f"新浪复权事件获取失败：{last_error}")

    def stock_qfq_events(
        self, symbol: str, exchange: str | None = None
    ) -> list[tuple[str, float]]:
        prefixed = self._prefix(symbol, exchange) + str(symbol).zfill(6)
        payload = self._script_json(
            f"https://finance.sina.com.cn/realstock/company/{prefixed}/qfq.js"
        )
        events: dict[str, float] = {}
        for row in payload.get("data") or []:
            day = str(row.get("d", ""))
            try:
                factor = float(row.get("f", 1.0) or 1.0)
            except (TypeError, ValueError):
                continue
            if day and factor > 0:
                events[day] = factor
        return sorted(events.items())

    def etf_hfq_events(
        self, symbol: str, exchange: str | None = None
    ) -> list[dict[str, Any]]:
        prefixed = self._prefix(symbol, exchange) + str(symbol).zfill(6)
        payload = self._script_json(
            f"https://finance.sina.com.cn/realstock/company/{prefixed}/hfq.js"
        )
        events: dict[str, dict[str, Any]] = {}
        for row in payload.get("data") or []:
            day = str(row.get("d", ""))
            if not day:
                continue
            try:
                share_factor = float(row.get("s", 1.0) or 1.0)
                cumulative_dividend = float(row.get("u", 0.0) or 0.0)
            except (TypeError, ValueError):
                continue
            if share_factor > 0:
                events[day] = {
                    "date": day,
                    "share_factor": share_factor,
                    "cum_dividend": cumulative_dividend,
                }
        return _normalize_etf_events([events[day] for day in sorted(events)])

    def fetch_events(
        self, symbol: str, asset_type: str, exchange: str | None = None
    ) -> list[Any]:
        if asset_type == "etf":
            return self.etf_hfq_events(symbol, exchange)
        return self.stock_qfq_events(symbol, exchange)

    def kline_bars(
        self,
        symbol: str,
        exchange: str | None = None,
        *,
        datalen: int = 1023,
    ) -> list[dict[str, Any]]:
        """Recent unadjusted daily bars from Sina's public K-line endpoint.

        The endpoint returns at most about 1023 bars (roughly four years), which
        is sufficient for the full-market technical / flow / risk factors (max
        lookback 200 trading days) but not for a multi-year backtest.
        """
        prefixed = self._prefix(symbol, exchange) + str(symbol).zfill(6)
        url = "https://quotes.sina.cn/cn/api/json_v2.php/CN_MarketDataService.getKLineData"
        params = {"symbol": prefixed, "scale": "240", "ma": "no", "datalen": str(datalen)}
        last_error: Exception | None = None
        for attempt in range(max(1, self.retries)):
            try:
                response = self.session.get(url, params=params, timeout=self.timeout)
                response.raise_for_status()
                payload = response.json()
                if not isinstance(payload, list) or not payload:
                    raise SinaAdjustError("新浪 K 线为空或格式变化")
                bars: list[dict[str, Any]] = []
                for row in payload:
                    day = str(row.get("day") or "")[:10]
                    if not day:
                        continue
                    bars.append(
                        {
                            "date": day,
                            "open": float(row.get("open")),
                            "high": float(row.get("high")),
                            "low": float(row.get("low")),
                            "close": float(row.get("close")),
                            "volume": float(row.get("volume")),
                        }
                    )
                bars.sort(key=lambda item: item["date"])
                if self.pause:
                    time.sleep(self.pause)
                return bars
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                time.sleep(min(3.0, 0.7 * (attempt + 1)))
        raise SinaAdjustError(f"新浪 K 线获取失败：{symbol} {last_error}")


def attach_total_return_pct(
    raw_bars: list[dict[str, Any]],
    asset_type: str,
    events: list[Any],
) -> list[dict[str, Any]]:
    """Return a copy of raw bars with pct_chg computed from a multiplicative TR index."""
    if not raw_bars:
        return []
    bars = [dict(bar) for bar in raw_bars]
    frame = pd.DataFrame(bars)
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    raw_close = pd.to_numeric(frame["close"], errors="coerce").astype(float)
    if asset_type == "etf":
        if not events:
            pct = raw_close.pct_change(fill_method=None) * 100.0
        else:
            ev = pd.DataFrame(events)
            ev["date"] = pd.to_datetime(ev["date"])
            ev = ev.sort_values("date").drop_duplicates("date", keep="last")
            union = pd.DatetimeIndex(
                sorted(set(frame["date"]).union(set(ev["date"])))
            )
            share = (
                ev.set_index("date")["share_factor"]
                .reindex(union)
                .ffill()
                .reindex(frame["date"])
                .fillna(1.0)
                .to_numpy(dtype=float)
            )
            cumulative_dividend = (
                ev.set_index("date")["cum_dividend"]
                .reindex(union)
                .ffill()
                .reindex(frame["date"])
                .fillna(0.0)
                .to_numpy(dtype=float)
            )
            raw_array = raw_close.to_numpy(dtype=float)
            # Correct daily total-return factor for ETF corporate actions:
            # (P_t * s_t + increment of cumulative cash dividend) / (P_{t-1} * s_{t-1}).
            # Using cumulative dividends in the base would understate compounding
            # after the first distribution.
            dividend_increment = np.diff(cumulative_dividend, prepend=cumulative_dividend[0])
            previous_share = np.r_[share[0], share[:-1]]
            previous_raw = np.r_[raw_array[0], raw_array[:-1]]
            gross = (raw_array * share + dividend_increment) / (previous_raw * previous_share)
            gross[0] = np.nan
            pct = pd.Series((gross - 1.0) * 100.0, index=frame.index)
    else:
        if not events:
            adjusted = raw_close.copy()
        else:
            ev = pd.DataFrame(events, columns=["date", "factor"])
            ev["date"] = pd.to_datetime(ev["date"])
            ev["factor"] = pd.to_numeric(ev["factor"], errors="coerce")
            ev = ev.dropna().sort_values("date").drop_duplicates("date", keep="last")
            union = pd.DatetimeIndex(
                sorted(set(frame["date"]).union(set(ev["date"])))
            )
            factor_series = (
                ev.set_index("date")["factor"]
                .reindex(union)
                .ffill()
                .reindex(frame["date"])
            )
            # If the provider has no factor row before the first bar, treat it as 1.
            factor_series = factor_series.fillna(1.0).astype(float)
            adjusted = pd.Series(
                raw_close.to_numpy(dtype=float) / factor_series.to_numpy(dtype=float),
                index=frame.index,
            )
    if asset_type != "etf":
        pct = adjusted.pct_change(fill_method=None) * 100.0
    pct = pct.replace([np.inf, -np.inf], np.nan)
    for index, bar in enumerate(frame.to_dict("records")):
        value = pct.iloc[index]
        bars[index]["pct_chg"] = None if pd.isna(value) else float(value)
    return bars
