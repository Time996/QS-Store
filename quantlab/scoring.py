from __future__ import annotations

import math
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import load_settings, symbols_for_type, universe_instruments
from .utils import finite_or_none


FACTOR_META: dict[str, dict[str, str]] = {
    "roe_annualized": {
        "label": "年化加权ROE",
        "fmt": "pct_points",
        "hint": "最近公告的加权ROE × 4 / 报告季度数；单季年化，仅作横截面近似",
    },
    "net_profit_yoy": {
        "label": "归母净利润同比",
        "fmt": "pct_points",
        "hint": "最新报告期累计归母净利润同比增速",
    },
    "revenue_yoy": {
        "label": "营业收入同比",
        "fmt": "pct_points",
        "hint": "最新报告期累计营业收入同比增速",
    },
    "gross_margin": {
        "label": "销售毛利率",
        "fmt": "pct_points",
        "hint": "最新报告期累计销售毛利率；金融类公司可能缺失",
    },
    "ocf_to_profit_ttm": {
        "label": "经营现金流/净利润",
        "fmt": "ratio",
        "hint": "最近四个季度经营现金流净额 ÷ 归母净利润；净利润为负时不计算",
    },
    "pe_ttm": {"label": "PE(TTM)", "fmt": "number", "hint": "当前市盈率相对自身近5年分布的便宜程度"},
    "pb": {"label": "PB(MRQ)", "fmt": "number", "hint": "当前市净率相对自身近5年分布的便宜程度"},
    "ps_ttm": {"label": "PS(TTM)", "fmt": "number", "hint": "当前市销率相对自身近5年分布的便宜程度"},
    "ret_20": {"label": "20日涨跌幅", "fmt": "pct", "hint": "总收益价格指数20个交易日涨跌幅（除权日采用调整后涨跌幅）"},
    "ret_60": {"label": "60日涨跌幅", "fmt": "pct", "hint": "总收益价格指数60个交易日涨跌幅（除权日采用调整后涨跌幅）"},
    "ret_120": {"label": "120日涨跌幅", "fmt": "pct", "hint": "总收益价格指数120个交易日涨跌幅（除权日采用调整后涨跌幅）"},
    "ma200_gap": {"label": "相对200日均线", "fmt": "pct", "hint": "总收益价格指数 / 200日移动平均 - 1"},
    "amount_20d": {"label": "20日日均成交额", "fmt": "amount", "hint": "单位：亿元；同时用于流动性准入门槛"},
    "volume_ratio_5_60": {"label": "量比(5日/60日)", "fmt": "ratio", "hint": "近5日均量 ÷ 近60日均量"},
    "amount_change_5_20": {"label": "成交额变化", "fmt": "pct", "hint": "近5日平均成交额 ÷ 近20日平均成交额 - 1"},
    "obv_pressure_20": {"label": "量价能量(20日)", "fmt": "ratio", "hint": "近20日带符号成交量之和 ÷ 总成交量，范围约[-1,1]"},
    "shares_chg_5d": {"label": "ETF份额5日变化", "fmt": "pct", "hint": "最新份额 / 5个交易日前份额 - 1；异常跳变作缺失"},
    "shares_chg_20d": {"label": "ETF份额20日变化", "fmt": "pct", "hint": "最新份额 / 20个交易日前份额 - 1；异常跳变作缺失"},
    "vol_60": {"label": "60日年化波动率", "fmt": "pct", "hint": "日收益标准差 × √252"},
    "downside_dev_60": {"label": "60日下行波动率", "fmt": "pct", "hint": "仅负收益的均方根 × √252"},
    "max_drawdown_120": {"label": "120日最大回撤", "fmt": "pct", "hint": "近120个交易日窗口内的最大峰谷回撤幅度（正值）"},
    "regime_score": {"label": "市场环境评分", "fmt": "score", "hint": "由沪深300趋势、动量、观察池宽度与波动共同构成的0-100分"},
}


def _quarter(report_date: pd.Timestamp | str) -> int:
    return int(pd.Timestamp(report_date).month // 3) or 4


def compute_quality_events(fundamentals: pd.DataFrame) -> pd.DataFrame:
    """Turn cumulative financial statements into point-in-time quality factors.

    The returned event frame contains all raw report rows plus derived columns.
    Availability is governed by ``notice_date``; callers must apply a strict
    ``date > notice_date`` mapping before using values on a trading date.
    """
    if fundamentals.empty:
        return pd.DataFrame(
            columns=[
                "symbol", "notice_date", "roe_annualized", "net_profit_yoy",
                "revenue_yoy", "gross_margin", "ocf_to_profit_ttm",
            ]
        )
    frame = fundamentals.copy()
    frame["report_date"] = pd.to_datetime(frame["report_date"])
    frame["notice_date"] = pd.to_datetime(frame["notice_date"])
    pieces: list[pd.DataFrame] = []
    for symbol, grp in frame.groupby("symbol", sort=False):
        grp = grp.sort_values("report_date").drop_duplicates("report_date", keep="last").copy()
        by_period: dict[tuple[int, int], dict[str, float]] = {}
        for _, row in grp.iterrows():
            key = (int(row["report_date"].year), _quarter(row["report_date"]))
            by_period[key] = {
                "net_profit_cum": row.get("net_profit_cum"),
                "ocf_cum": row.get("ocf_cum"),
            }
        derived: list[dict[str, float | None]] = []
        for _, row in grp.iterrows():
            year = int(row["report_date"].year)
            quarter = _quarter(row["report_date"])
            roe_raw = row.get("roe_weighted")
            roe_annualized = (
                float(roe_raw) * 4.0 / quarter
                if roe_raw is not None and pd.notna(roe_raw)
                else np.nan
            )
            np_cum = row.get("net_profit_cum")
            ocf_cum = row.get("ocf_cum")
            ttm_np = np.nan
            ttm_ocf = np.nan
            if pd.notna(np_cum) and pd.notna(ocf_cum):
                if quarter == 4:
                    ttm_np = float(np_cum)
                    ttm_ocf = float(ocf_cum)
                else:
                    prev_q4 = by_period.get((year - 1, 4), {})
                    prev_same = by_period.get((year - 1, quarter), {})
                    parts = (
                        prev_q4.get("net_profit_cum"),
                        prev_same.get("net_profit_cum"),
                        prev_q4.get("ocf_cum"),
                        prev_same.get("ocf_cum"),
                    )
                    if all(part is not None and pd.notna(part) for part in parts):
                        ttm_np = (
                            float(np_cum)
                            + float(prev_q4["net_profit_cum"])
                            - float(prev_same["net_profit_cum"])
                        )
                        ttm_ocf = (
                            float(ocf_cum)
                            + float(prev_q4["ocf_cum"])
                            - float(prev_same["ocf_cum"])
                        )
            cash_quality = (
                ttm_ocf / ttm_np
                if pd.notna(ttm_np) and ttm_np > 0 and pd.notna(ttm_ocf)
                else np.nan
            )
            derived.append(
                {
                    "roe_annualized": roe_annualized,
                    "net_profit_yoy": row.get("profit_yoy"),
                    "revenue_yoy": row.get("rev_yoy"),
                    "ocf_to_profit_ttm": cash_quality,
                }
            )
        piece = pd.DataFrame(derived, index=grp.index)
        out = pd.concat([grp, piece], axis=1)
        pieces.append(out)
    result = pd.concat(pieces, ignore_index=True)
    for col in result.columns:
        if col not in {"symbol", "notice_date", "report_date", "industry", "source", "updated_at"}:
            result[col] = pd.to_numeric(result[col], errors="coerce")
    return result


def daily_from_notice_events(
    events: pd.DataFrame,
    dates: pd.DatetimeIndex,
    symbols: list[str],
    factor_names: list[str],
) -> dict[str, pd.DataFrame]:
    """Map notice-date events to daily panels using a strict date > notice_date rule."""
    panels = {
        factor: pd.DataFrame(np.nan, index=dates, columns=symbols, dtype=float)
        for factor in factor_names
    }
    if events.empty:
        return panels
    left = pd.DataFrame({"date": dates})
    for symbol in symbols:
        grp = events.loc[events["symbol"] == symbol].copy()
        if grp.empty:
            continue
        grp["notice_date"] = pd.to_datetime(grp["notice_date"]).dt.normalize()
        grp = grp.sort_values(["notice_date", "report_date"]).drop_duplicates(
            "notice_date", keep="last"
        )
        right = grp[["notice_date", *factor_names]].sort_values("notice_date")
        merged = pd.merge_asof(
            left,
            right,
            left_on="date",
            right_on="notice_date",
            direction="backward",
            allow_exact_matches=False,
        )
        for factor in factor_names:
            panels[factor].loc[:, symbol] = pd.to_numeric(
                merged[factor], errors="coerce"
            ).to_numpy()
    return panels


def _rolling_max_drawdown(values: np.ndarray) -> float:
    clean = values[np.isfinite(values)]
    if len(clean) < 2 or np.any(clean <= 0):
        return np.nan
    peaks = np.maximum.accumulate(clean)
    return float(np.max(1.0 - clean / peaks))


def rolling_max_drawdown(
    close: pd.DataFrame, window: int = 120, min_periods: int = 100
) -> pd.DataFrame:
    """Rolling maximum peak-to-trough drawdown (positive magnitude) per column."""
    return close.rolling(window=window, min_periods=min_periods).apply(
        _rolling_max_drawdown, raw=True
    )


def cross_section_scores(
    raw: pd.DataFrame,
    eligible: pd.DataFrame,
    direction: int,
) -> pd.DataFrame:
    """Rank each row cross-sectionally among eligible names, mapped to 0..100.

    direction=+1 means larger raw value is better; direction=-1 reverses it.
    Rows with fewer than two valid names return NaN (no relative information).
    """
    masked = raw.where(eligible.reindex_like(raw).fillna(False))
    ranks = masked.rank(axis=1, method="average")
    counts = masked.notna().sum(axis=1)
    denom = (counts - 1).where(counts > 1)
    z = ranks.sub(1.0).div(denom, axis=0)
    score = 100.0 * z if direction > 0 else 100.0 * (1.0 - z)
    score = score.where(counts > 1)
    single_mask = masked.notna() & counts.eq(1).to_numpy()[:, None]
    score = score.mask(single_mask, 50.0)
    return score


def _rolling_valuation_score(
    raw: pd.Series, window: int, min_obs: int
) -> pd.Series:
    values = pd.to_numeric(raw, errors="coerce")
    positive = values.where(values > 0)
    pct = positive.rolling(window=window, min_periods=min_obs).rank(pct=True)
    score = 100.0 * (1.0 - pct)
    score = score.mask(values.notna() & (values <= 0), 0.0)
    return score.where(values.notna())


def build_total_return_close(
    close_raw: pd.DataFrame,
    pct_chg: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build a multiplicative total-return price index from raw closes + daily pct_chg.

    Chinese free K-line feeds often publish an *additive* forward-adjusted price
    (subtracting future cash dividends). Such prices can turn negative for
    high-dividend stocks and their ratio returns are distorted. We therefore keep
    unadjusted prices for liquidity/valuation alignment and build a total-return
    index by chaining the exchange's ex-right-adjusted daily percentage change.
    If pct_chg is unavailable for a row, the raw close-to-close return is used.
    Missing calendar rows after listing are treated as zero-return (suspension).
    """
    raw = close_raw.astype(float)
    result = pd.DataFrame(np.nan, index=raw.index, columns=raw.columns, dtype=float)
    for symbol in raw.columns:
        series = raw[symbol].astype(float)
        first = series.first_valid_index()
        if first is None:
            continue
        sliced = series.loc[first:]
        if pct_chg is not None and symbol in pct_chg.columns:
            pct = pd.to_numeric(pct_chg[symbol].reindex(sliced.index), errors="coerce") / 100.0
            growth = 1.0 + pct
        else:
            growth = pd.Series(np.nan, index=sliced.index, dtype=float)
        raw_ratio = sliced / sliced.shift(1)
        growth = growth.where(growth.notna(), raw_ratio)
        if len(growth):
            growth.iloc[0] = 1.0
        # After listing, a missing row means suspension (zero return); before the
        # first valid price the result stays NaN.
        growth = growth.fillna(1.0)
        result.loc[first:, symbol] = float(sliced.iloc[0]) * growth.cumprod()
    return result


def load_market_frames(
    db_path: str | Path,
    settings: dict[str, Any],
    as_of: str | None = None,
) -> dict[str, Any]:
    universe = settings["universe"]
    instruments_cfg = universe_instruments(universe)
    symbols = list(instruments_cfg.keys())
    regime_index = str(universe.get("regime_index", "000300")).zfill(6)
    with closing(sqlite3.connect(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        if as_of is None:
            as_of = str(pd.Timestamp.today().strftime("%Y-%m-%d"))
        as_of = str(pd.Timestamp(as_of).strftime("%Y-%m-%d"))

        index_rows = conn.execute(
            "SELECT index_code, date, close FROM index_daily "
            "WHERE date <= ? ORDER BY date, index_code",
            (as_of,),
        ).fetchall()
        index_df = pd.DataFrame([dict(r) for r in index_rows])
        if not index_df.empty:
            index_df["date"] = pd.to_datetime(index_df["date"])
            index_close = index_df.pivot_table(
                index="date", columns="index_code", values="close", aggfunc="last"
            ).sort_index()
        else:
            index_close = pd.DataFrame()

        price_rows = conn.execute(
            "SELECT symbol, date, open, high, low, close, volume, amount, "
            "turnover_rate, pct_chg, adj_type FROM prices_daily WHERE date <= ? "
            "ORDER BY symbol, date",
            (as_of,),
        ).fetchall()
        prices = pd.DataFrame([dict(r) for r in price_rows])
        if not prices.empty:
            prices["date"] = pd.to_datetime(prices["date"])
            for numeric in (
                "open", "high", "low", "close", "volume", "amount",
                "turnover_rate", "pct_chg",
            ):
                prices[numeric] = pd.to_numeric(prices[numeric], errors="coerce")
            # Raw rows with pct_chg are the canonical input. If legacy additive qfq
            # rows happen to coexist for a date, prefer the non-qfq row.
            prices["_priority"] = np.where(prices["adj_type"] == "qfq", 1, 0)
            prices = (
                prices.sort_values(["symbol", "date", "_priority"])
                .drop_duplicates(["symbol", "date"], keep="first")
                .drop(columns="_priority")
            )
            price_dates = pd.DatetimeIndex(sorted(prices["date"].unique()))
        else:
            price_dates = pd.DatetimeIndex([])

        if not index_close.empty and regime_index in index_close.columns:
            master_dates = pd.DatetimeIndex(
                index_close.index[index_close[regime_index].notna()]
            ).sort_values()
        else:
            master_dates = price_dates.sort_values()
        master_dates = master_dates[master_dates <= pd.Timestamp(as_of)]

        def pivot_price(field: str) -> pd.DataFrame:
            if prices.empty:
                return pd.DataFrame(index=master_dates, columns=symbols, dtype=float)
            tab = prices.pivot_table(
                index="date", columns="symbol", values=field, aggfunc="last"
            )
            return tab.reindex(index=master_dates, columns=symbols)

        close_raw = pivot_price("close")
        amount = pivot_price("amount")
        volume = pivot_price("volume")
        pct_chg = pivot_price("pct_chg")
        index_close = index_close.reindex(master_dates)

        valuation_rows = conn.execute(
            "SELECT symbol, date, pe_ttm, pb, ps_ttm, total_market_cap "
            "FROM valuations WHERE date <= ? ORDER BY date, symbol",
            (as_of,),
        ).fetchall()
        valuations_df = pd.DataFrame([dict(r) for r in valuation_rows])
        valuations: dict[str, pd.DataFrame] = {}
        if not valuations_df.empty:
            valuations_df["date"] = pd.to_datetime(valuations_df["date"])
            for metric in ("pe_ttm", "pb", "ps_ttm", "total_market_cap"):
                valuations_df[metric] = pd.to_numeric(
                    valuations_df[metric], errors="coerce"
                )
                valuations[metric] = (
                    valuations_df.pivot_table(
                        index="date", columns="symbol", values=metric, aggfunc="last"
                    )
                    .reindex(index=master_dates, columns=symbols)
                )
        else:
            for metric in ("pe_ttm", "pb", "ps_ttm"):
                valuations[metric] = pd.DataFrame(
                    index=master_dates, columns=symbols, dtype=float
                )

        share_rows = conn.execute(
            "SELECT symbol, date, shares FROM etf_shares WHERE date <= ? ORDER BY date, symbol",
            (as_of,),
        ).fetchall()
        shares_df = pd.DataFrame([dict(r) for r in share_rows])
        if not shares_df.empty:
            shares_df["date"] = pd.to_datetime(shares_df["date"])
            shares_df["shares"] = pd.to_numeric(shares_df["shares"], errors="coerce")
            shares = shares_df.pivot_table(
                index="date", columns="symbol", values="shares", aggfunc="last"
            ).reindex(index=master_dates, columns=symbols)
        else:
            shares = pd.DataFrame(index=master_dates, columns=symbols, dtype=float)

        fund_rows = conn.execute(
            "SELECT symbol, report_date, notice_date, revenue_cum, net_profit_cum, "
            "roe_weighted, rev_yoy, profit_yoy, gross_margin, eps, bps, ocf_cum, "
            "debt_ratio, dividend_yield, industry FROM fundamentals "
            "WHERE notice_date <= ? AND report_date <= ? ORDER BY symbol, report_date",
            (as_of, as_of),
        ).fetchall()
        fundamentals = pd.DataFrame([dict(r) for r in fund_rows])
        if not fundamentals.empty:
            fundamentals["symbol"] = fundamentals["symbol"].astype(str).str.zfill(6)

    instruments = pd.DataFrame.from_dict(instruments_cfg, orient="index")
    instruments.index.name = "symbol"
    return {
        "as_of": as_of,
        "dates": master_dates,
        "instruments": instruments,
        "close_raw": close_raw,
        "pct_chg": pct_chg,
        "amount": amount,
        "volume": volume,
        "index_close": index_close,
        "valuations": valuations,
        "shares": shares,
        "fundamentals": fundamentals,
    }


class FactorModel:
    """Point-in-time factor panel and multi-dimensional scoring engine."""

    def __init__(
        self,
        settings: dict[str, Any],
        frames: dict[str, Any],
    ) -> None:
        self.settings = settings
        self.universe = settings["universe"]
        self.strategy = settings["strategy"]
        self.scoring = self.strategy["scoring"]
        self.regime_cfg = self.strategy["regime"]
        self._fundamentals_frame = frames.get("fundamentals", pd.DataFrame()).copy()
        self._valuation_raw = frames.get("valuations", {})
        self.instruments: pd.DataFrame = frames["instruments"]
        self.dates: pd.DatetimeIndex = pd.DatetimeIndex(frames["dates"])
        if len(self.dates) == 0:
            raise ValueError("数据库中没有可用交易日。请先运行 sync 或检查 as_of。")
        self.symbols = list(self.instruments.index)
        self.stock_symbols = symbols_for_type(self.universe, "stock")
        self.etf_symbols = symbols_for_type(self.universe, "etf")
        self.asset_symbols = {"stock": self.stock_symbols, "etf": self.etf_symbols}
        self.close_raw = frames["close_raw"].reindex(
            index=self.dates, columns=self.symbols
        )
        pct_frame = frames.get("pct_chg")
        self.pct_chg = (
            pct_frame.reindex(index=self.dates, columns=self.symbols)
            if pct_frame is not None
            else pd.DataFrame(np.nan, index=self.dates, columns=self.symbols, dtype=float)
        )
        self.amount = frames["amount"].reindex(index=self.dates, columns=self.symbols)
        self.volume = frames["volume"].reindex(index=self.dates, columns=self.symbols)
        self.index_close: pd.DataFrame = frames["index_close"].reindex(self.dates)
        self.shares = frames["shares"].reindex(index=self.dates, columns=self.symbols)
        self.close = build_total_return_close(self.close_raw, self.pct_chg).ffill(limit=10)
        self.raw_factors: dict[str, pd.DataFrame] = {}
        self.factor_scores: dict[tuple[str, str], pd.DataFrame] = {}
        self.dim_scores: dict[str, dict[str, pd.DataFrame]] = {}
        self.composite_scores: dict[str, pd.DataFrame] = {}
        self.coverage_scores: dict[str, pd.DataFrame] = {}
        self.eligibility: pd.DataFrame
        self.regime: pd.DataFrame
        self._build()
        valid = self._all_composite().dropna(how="all").index
        valid = valid.intersection(self.regime["score"].dropna().index)
        self.latest_date: pd.Timestamp = (
            valid.max() if len(valid) else self.dates[-1]
        )

    # ------------------------------------------------------------------ build
    def _build(self) -> None:
        min_history = int(self.scoring.get("min_history_days", 200))
        min_amount = float(self.scoring.get("min_avg_amount_20d_cny", 50_000_000))
        self.amount_20d = self.amount.rolling(20, min_periods=15).mean()
        history_days = self.close_raw.notna().cumsum()
        self.eligibility = (
            self.close_raw.notna()
            & (history_days >= min_history)
            & (self.amount_20d >= min_amount)
        )
        self._build_price_factors()
        self._build_share_factors()
        self._build_quality_factors()
        self._build_valuation_factors()
        self._build_regime()
        self._build_scores()

    def _build_price_factors(self) -> None:
        close = self.close
        returns = close.pct_change(fill_method=None)
        self.raw_factors["ret_20"] = close / close.shift(20) - 1.0
        self.raw_factors["ret_60"] = close / close.shift(60) - 1.0
        self.raw_factors["ret_120"] = close / close.shift(120) - 1.0
        ma200 = close.rolling(200, min_periods=200).mean()
        self.raw_factors["ma200_gap"] = close / ma200 - 1.0

        self.raw_factors["amount_20d"] = self.amount_20d
        mean5 = self.volume.rolling(5, min_periods=3).mean()
        mean60 = self.volume.rolling(60, min_periods=45).mean()
        self.raw_factors["volume_ratio_5_60"] = mean5 / mean60
        mean_amount5 = self.amount.rolling(5, min_periods=3).mean()
        self.raw_factors["amount_change_5_20"] = (
            mean_amount5 / self.amount_20d - 1.0
        )
        signed_volume = np.sign(close.diff().fillna(0.0)) * self.volume
        vol20 = self.volume.rolling(20, min_periods=15).sum()
        self.raw_factors["obv_pressure_20"] = (
            signed_volume.rolling(20, min_periods=15).sum() / vol20
        )

        self.raw_factors["vol_60"] = (
            returns.rolling(60, min_periods=50).std(ddof=1) * math.sqrt(252)
        )
        self.raw_factors["downside_dev_60"] = (
            returns.clip(upper=0.0)
            .pow(2)
            .rolling(60, min_periods=50)
            .mean()
            .pow(0.5)
            * math.sqrt(252)
        )
        self.raw_factors["max_drawdown_120"] = rolling_max_drawdown(
            close, window=120, min_periods=100
        )

    def _build_share_factors(self) -> None:
        shares = self.shares.reindex(columns=self.symbols).ffill(limit=10)
        self.shares_filled = shares
        chg5 = shares / shares.shift(5) - 1.0
        chg20 = shares / shares.shift(20) - 1.0
        self.raw_factors["shares_chg_5d"] = chg5.where(chg5.abs() <= 1.0)
        self.raw_factors["shares_chg_20d"] = chg20.where(chg20.abs() <= 1.0)

    def _build_quality_factors(self) -> None:
        events = compute_quality_events(self._fundamentals_frame)
        factor_names = [
            "roe_annualized", "net_profit_yoy", "revenue_yoy",
            "gross_margin", "ocf_to_profit_ttm",
        ]
        panels = daily_from_notice_events(
            events, self.dates, self.stock_symbols, factor_names
        )
        for factor, panel in panels.items():
            full = pd.DataFrame(np.nan, index=self.dates, columns=self.symbols, dtype=float)
            full.loc[:, panel.columns] = panel
            self.raw_factors[factor] = full

    def _build_valuation_factors(self) -> None:
        self.valuation_scores: dict[str, pd.DataFrame] = {}
        window = int(self.scoring.get("valuation_window_days", 1260))
        min_obs = int(self.scoring.get("valuation_min_obs", 500))
        for factor in ("pe_ttm", "pb", "ps_ttm"):
            raw = self.valuation_raw.get(factor)
            if raw is None:
                raw = pd.DataFrame(np.nan, index=self.dates, columns=self.symbols, dtype=float)
            raw = raw.reindex(index=self.dates, columns=self.symbols).ffill(limit=5)
            self.raw_factors[factor] = raw
            score = pd.DataFrame(index=self.dates, columns=self.stock_symbols, dtype=float)
            for symbol in self.stock_symbols:
                score.loc[:, symbol] = _rolling_valuation_score(
                    raw[symbol], window=window, min_obs=min_obs
                )
            self.valuation_scores[factor] = score

    def _build_regime(self) -> None:
        raw_index = str(self.regime_cfg.get("index", "000300"))
        index_code = raw_index.zfill(6) if raw_index.isdigit() else raw_index
        if index_code not in self.index_close.columns:
            raise ValueError(f"缺少市场状态指数 {index_code} 的行情，无法计算环境评分。")
        idx = self.index_close[index_code].astype(float).ffill(limit=5)
        window = int(self.regime_cfg.get("percentile_window_days", 1260))
        min_obs = int(self.regime_cfg.get("percentile_min_obs", 250))

        ma200 = idx.rolling(200, min_periods=200).mean()
        trend_gap = idx / ma200 - 1.0
        trend = 100.0 * trend_gap.rolling(window, min_periods=min_obs).rank(pct=True)
        mom60_raw = idx / idx.shift(60) - 1.0
        mom60 = 100.0 * mom60_raw.rolling(window, min_periods=min_obs).rank(pct=True)
        idx_ret = idx.pct_change(fill_method=None)
        vol20 = idx_ret.rolling(20, min_periods=20).std(ddof=1) * math.sqrt(252)
        vol20_score = 100.0 * (
            1.0 - vol20.rolling(window, min_periods=min_obs).rank(pct=True)
        )

        equity_symbols = self.stock_symbols + self.etf_symbols
        valid_breadth = self.close_raw[equity_symbols].notna().cumsum() >= 60
        ma60 = self.close[equity_symbols].rolling(60, min_periods=60).mean()
        above = (self.close[equity_symbols] > ma60) & valid_breadth
        breadth60 = above.where(valid_breadth).mean(axis=1) * 100.0

        parts = pd.DataFrame(
            {
                "trend200": trend,
                "mom60": mom60,
                "breadth60": breadth60,
                "vol20": vol20_score,
            },
            index=self.dates,
        )
        weights = self.regime_cfg.get("weights", {})
        weight_series = pd.Series(
            {key: float(weights.get(key, 0.0)) for key in parts.columns},
            dtype=float,
        )
        numerator = parts.astype(float).fillna(0.0).mul(weight_series, axis=1).sum(axis=1)
        available_weight = parts.notna().mul(weight_series, axis=1).sum(axis=1)
        score = numerator / available_weight.where(available_weight >= 0.5)

        thresholds = self.regime_cfg.get("thresholds", {})
        risk_on_line = float(thresholds.get("risk_on", 55))
        risk_off_line = float(thresholds.get("risk_off", 45))
        labels = self.regime_cfg.get(
            "labels", {"risk_on": "进攻", "neutral": "均衡", "risk_off": "防御"}
        )
        exposure_map = self.regime_cfg.get(
            "exposure", {"risk_on": 1.0, "neutral": 0.65, "risk_off": 0.25}
        )
        regime_label = pd.Series("unknown", index=self.dates, dtype=object)
        regime_label[score >= risk_on_line] = "risk_on"
        regime_label[(score < risk_on_line) & (score > risk_off_line)] = "neutral"
        regime_label[score <= risk_off_line] = "risk_off"
        regime_label[score.isna()] = "unknown"
        regime_label_cn = regime_label.map(
            {"risk_on": labels["risk_on"], "neutral": labels["neutral"], "risk_off": labels["risk_off"]}
        ).fillna("数据不足")
        exposure = regime_label.map(
            {"risk_on": float(exposure_map["risk_on"]), "neutral": float(exposure_map["neutral"]), "risk_off": float(exposure_map["risk_off"])}
        )
        self.regime = pd.DataFrame(
            {
                "score": score,
                "trend200": trend,
                "mom60": mom60,
                "breadth60": breadth60,
                "vol20": vol20_score,
                "label": regime_label,
                "label_cn": regime_label_cn,
                "exposure": exposure,
            },
            index=self.dates,
        )
        self.regime_components = parts
        self.regime_weights = weight_series.to_dict()

    def _factor_panel(
        self, asset_type: str, factor: str, spec: dict[str, Any]
    ) -> pd.DataFrame:
        cols = self.asset_symbols[asset_type]
        kind = spec.get("kind", "cross_section")
        direction = int(spec.get("direction", 1))
        if kind == "cross_section":
            key = (asset_type, factor)
            if key not in self.factor_scores:
                self.factor_scores[key] = cross_section_scores(
                    self.raw_factors[factor][cols],
                    self.eligibility[cols],
                    direction,
                )
            return self.factor_scores[key]
        if kind == "time_series":
            if asset_type != "stock" or factor not in self.valuation_scores:
                return pd.DataFrame(np.nan, index=self.dates, columns=cols, dtype=float)
            return self.valuation_scores[factor][cols]
        if kind == "direct":
            value = self.regime["score"]
            return pd.DataFrame(
                np.repeat(value.to_numpy()[:, None], len(cols), axis=1),
                index=self.dates,
                columns=cols,
                dtype=float,
            )
        raise ValueError(f"未知因子类型 kind={kind!r}（{factor}）")

    def _build_scores(self) -> None:
        min_dim_coverage = float(self.scoring.get("min_dimension_coverage", 0.5))
        min_total_coverage = float(self.scoring.get("min_total_coverage", 0.75))
        for asset_type, type_spec in self.scoring["asset_types"].items():
            cols = self.asset_symbols[asset_type]
            dims: dict[str, pd.DataFrame] = {}
            for dim, dim_weight in type_spec["weights"].items():
                factor_specs = self.scoring["dimensions"][dim]["factors"]
                total_weight = sum(float(f["weight"]) for f in factor_specs.values())
                numerator = pd.DataFrame(0.0, index=self.dates, columns=cols)
                denominator = pd.DataFrame(0.0, index=self.dates, columns=cols)
                for factor, spec in factor_specs.items():
                    score = self._factor_panel(asset_type, factor, spec)
                    weight = float(spec["weight"])
                    available = score.notna()
                    numerator = numerator.add(score.fillna(0.0) * weight, fill_value=0.0)
                    denominator = denominator.add(
                        available.astype(float) * weight, fill_value=0.0
                    )
                coverage = denominator / total_weight if total_weight else denominator
                dim_score = numerator / denominator.where(denominator > 0)
                dim_score = dim_score.where(coverage >= min_dim_coverage)
                dim_score = dim_score.where(self.eligibility[cols])
                dims[dim] = dim_score

            total_dim_weight = sum(float(w) for w in type_spec["weights"].values())
            numerator = pd.DataFrame(0.0, index=self.dates, columns=cols)
            denominator = pd.DataFrame(0.0, index=self.dates, columns=cols)
            for dim, weight in type_spec["weights"].items():
                panel = dims[dim]
                available = panel.notna()
                numerator = numerator.add(panel.fillna(0.0) * weight, fill_value=0.0)
                denominator = denominator.add(
                    available.astype(float) * weight, fill_value=0.0
                )
            coverage = denominator / total_dim_weight if total_dim_weight else denominator
            composite = numerator / denominator.where(denominator > 0)
            composite = composite.where(coverage >= min_total_coverage)
            composite = composite.where(self.eligibility[cols])
            self.dim_scores[asset_type] = dims
            self.coverage_scores[asset_type] = coverage.where(self.eligibility[cols])
            self.composite_scores[asset_type] = composite

    @property
    def valuation_raw(self) -> dict[str, pd.DataFrame]:
        return self._valuation_raw

    # --------------------------------------------------------------- helpers
    def _all_composite(self) -> pd.DataFrame:
        parts = [
            panel for panel in self.composite_scores.values() if len(panel.columns)
        ]
        if not parts:
            return pd.DataFrame(index=self.dates)
        return pd.concat(parts, axis=1).reindex(columns=self.symbols)

    def regime_at(self, date: pd.Timestamp | str) -> dict[str, Any]:
        stamp = pd.Timestamp(date)
        if stamp not in self.regime.index:
            raise KeyError(f"{stamp:%Y-%m-%d} 不是可用交易日")
        row = self.regime.loc[stamp]
        return {
            "date": f"{stamp:%Y-%m-%d}",
            "score": finite_or_none(row["score"]),
            "trend200": finite_or_none(row["trend200"]),
            "mom60": finite_or_none(row["mom60"]),
            "breadth60": finite_or_none(row["breadth60"]),
            "vol20": finite_or_none(row["vol20"]),
            "label": str(row["label"]),
            "label_cn": str(row["label_cn"]),
            "exposure": finite_or_none(row["exposure"]),
        }

    def target_weights(
        self, date: pd.Timestamp | str, strategy: dict[str, Any]
    ) -> tuple[pd.Series, dict[str, Any]]:
        """Research portfolio target weights at date close (not an order)."""
        stamp = pd.Timestamp(date)
        asset_type = strategy["asset_type"]
        cols = self.asset_symbols[asset_type]
        scores = self.composite_scores[asset_type].loc[stamp, cols].dropna()
        min_score = float(strategy.get("min_score", self.scoring.get("score_threshold", 60)))
        top_n = int(strategy.get("top_n", 5))
        max_weight = float(strategy.get("max_weight", 0.25))
        regime = self.regime.loc[stamp]
        exposure = float(regime["exposure"]) if pd.notna(regime["exposure"]) else 0.0
        candidates = scores[scores >= min_score].sort_values(ascending=False).head(top_n)
        weights = pd.Series(0.0, index=cols, dtype=float)
        if len(candidates) and exposure > 0:
            per_name = min(exposure / len(candidates), max_weight)
            weights.loc[candidates.index] = per_name
        weights = weights.clip(lower=0.0, upper=1.0)
        if weights.sum() > 1.0:
            weights = weights / weights.sum()
        meta = {
            "date": f"{stamp:%Y-%m-%d}",
            "asset_type": asset_type,
            "regime_label": str(regime["label"]),
            "regime_label_cn": str(regime["label_cn"]),
            "regime_score": finite_or_none(regime["score"]),
            "risk_budget_exposure": exposure,
            "invested_weight": finite_or_none(weights.sum()),
            "cash_weight": finite_or_none(1.0 - weights.sum()),
            "selected": list(candidates.index),
            "selected_scores": {
                symbol: finite_or_none(value) for symbol, value in candidates.items()
            },
            "rule": (
                f"综合分≥{min_score:g}，取前{top_n}名；等权×环境仓位系数，"
                f"单标的上限{max_weight:.0%}"
            ),
        }
        return weights, meta

    def snapshot(self, date: pd.Timestamp | str | None = None) -> dict[str, Any]:
        stamp = pd.Timestamp(date) if date is not None else self.latest_date
        if stamp not in self.dates:
            raise KeyError(f"{stamp:%Y-%m-%d} 不在交易日历中")
        regime = self.regime_at(stamp)
        records: list[dict[str, Any]] = []
        for asset_type, type_spec in self.scoring["asset_types"].items():
            dim_weights = type_spec["weights"]
            cols = self.asset_symbols[asset_type]
            for symbol in cols:
                info = self.instruments.loc[symbol]
                comp = self.composite_scores[asset_type].at[stamp, symbol]
                coverage = self.coverage_scores[asset_type].at[stamp, symbol]
                eligible = bool(self.eligibility.at[stamp, symbol])
                dimensions: list[dict[str, Any]] = []
                factors_out: dict[str, dict[str, Any]] = {}
                available_weight = 0.0
                for dim, dim_weight in dim_weights.items():
                    dim_value = self.dim_scores[asset_type][dim].at[stamp, symbol]
                    if pd.notna(dim_value):
                        available_weight += float(dim_weight)
                for dim, dim_weight in dim_weights.items():
                    dim_spec = self.scoring["dimensions"][dim]
                    dim_value = self.dim_scores[asset_type][dim].at[stamp, symbol]
                    contribution = (
                        float(dim_value) * float(dim_weight) / available_weight
                        if pd.notna(dim_value) and available_weight > 0 and pd.notna(comp)
                        else None
                    )
                    dimensions.append(
                        {
                            "key": dim,
                            "label": dim_spec["label"],
                            "weight": float(dim_weight),
                            "score": finite_or_none(dim_value),
                            "contribution": finite_or_none(contribution),
                        }
                    )
                    for factor, fspec in dim_spec["factors"].items():
                        if factor in self.raw_factors:
                            raw = self.raw_factors[factor].at[stamp, symbol]
                        elif fspec.get("kind") == "direct" and factor == "regime_score":
                            raw = self.regime.at[stamp, "score"]
                        else:
                            raw = np.nan
                        factor_score_panel = self._factor_panel(asset_type, factor, fspec)
                        fscore = factor_score_panel.at[stamp, symbol]
                        factors_out[factor] = {
                            "raw": finite_or_none(raw),
                            "score": finite_or_none(fscore),
                            "dimension": dim,
                            "weight": float(fspec["weight"]),
                        }
                tags, flags = self._tags_and_flags(
                    asset_type, comp, dimensions, factors_out
                )
                records.append(
                    {
                        "symbol": symbol,
                        "name": str(info["name"]),
                        "asset_type": asset_type,
                        "group": str(info.get("sector", "")),
                        "eligible": eligible,
                        "composite": finite_or_none(comp),
                        "coverage": finite_or_none(coverage),
                        "rating": _rating(comp, coverage, eligible),
                        "dimensions": dimensions,
                        "factors": factors_out,
                        "tags": tags,
                        "flags": flags,
                    }
                )
        # Rank only rated candidates within each asset type.
        for asset_type in self.asset_symbols:
            subset = [
                r for r in records if r["asset_type"] == asset_type and r["composite"] is not None
            ]
            for rank, record in enumerate(
                sorted(subset, key=lambda r: r["composite"], reverse=True), 1
            ):
                record["rank"] = rank
        for record in records:
            record.setdefault("rank", None)
        records.sort(
            key=lambda r: (
                r["composite"] is None,
                -(r["composite"] or 0.0),
                r["symbol"],
            )
        )
        return {
            "date": f"{stamp:%Y-%m-%d}",
            "regime": regime,
            "candidates": records,
        }

    def _tags_and_flags(
        self,
        asset_type: str,
        comp: Any,
        dimensions: list[dict[str, Any]],
        factors: dict[str, dict[str, Any]],
    ) -> tuple[list[str], list[str]]:
        dims = {d["key"]: d["score"] for d in dimensions}
        tags: list[str] = []
        flags: list[str] = []
        if comp is None or pd.isna(comp):
            flags.append("未评级")
            return tags, flags
        if comp >= 70:
            tags.append("综合优选")
        elif comp >= 60:
            tags.append("候选")
        elif comp < 50:
            flags.append("综合分偏弱")
        quality = dims.get("quality")
        valuation = dims.get("valuation")
        trend = dims.get("trend")
        flow = dims.get("flow_stock", dims.get("flow_etf"))
        risk = dims.get("risk")
        if asset_type == "stock":
            if quality is not None and quality >= 70:
                tags.append("基本面强")
            if valuation is not None and valuation >= 70:
                tags.append("估值低位")
            elif valuation is not None and valuation <= 30:
                flags.append("估值处历史高位")
            if quality is not None and quality < 40:
                flags.append("基本面偏弱")
            profit_yoy = factors.get("net_profit_yoy", {}).get("raw")
            if profit_yoy is not None and profit_yoy < 0:
                flags.append("盈利同比下滑")
            pe = factors.get("pe_ttm", {}).get("raw")
            if pe is not None and pe <= 0:
                flags.append("PE为负")
        if trend is not None:
            if trend >= 70:
                tags.append("趋势向上")
            elif trend <= 30:
                flags.append("趋势偏弱")
        if flow is not None:
            if flow >= 70:
                tags.append("资金关注")
            elif flow <= 30:
                flags.append("资金降温")
        if risk is not None:
            if risk >= 70:
                tags.append("低波稳健")
            elif risk <= 30:
                flags.append("波动偏高")
        shares20 = factors.get("shares_chg_20d", {}).get("raw")
        if asset_type == "etf" and shares20 is not None and shares20 < -0.03:
            flags.append("近20日份额缩减")
        vol = factors.get("vol_60", {}).get("raw")
        if vol is not None and vol > 0.45:
            flags.append("年化波动率高于45%")
        maxdd = factors.get("max_drawdown_120", {}).get("raw")
        if maxdd is not None and maxdd > 0.20:
            flags.append("近120日回撤较深")
        coverage = None
        # coverage is not passed; conservative dedupe and truncation only.
        tags = list(dict.fromkeys(tags))[:4]
        flags = list(dict.fromkeys(flags))[:5]
        return tags, flags


def _rating(composite: Any, coverage: Any, eligible: bool) -> str:
    if not eligible or composite is None or pd.isna(composite):
        return "NR"
    if coverage is not None and pd.notna(coverage) and coverage < 0.75:
        return "NR"
    value = float(composite)
    if value >= 70:
        return "A"
    if value >= 60:
        return "B"
    if value >= 50:
        return "C"
    return "D"


def build_factor_model(
    root: str | Path | None = None,
    *,
    as_of: str | None = None,
) -> tuple[FactorModel, dict[str, Any]]:
    settings = load_settings(root)
    frames = load_market_frames(settings["paths"].db_path, settings, as_of=as_of)
    model = _model_from_frames(settings, frames)
    return model, frames


def _model_from_frames(
    settings: dict[str, Any], frames: dict[str, Any]
) -> FactorModel:
    return FactorModel(settings, frames)
