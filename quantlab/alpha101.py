from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from .config import load_settings
from .scoring import load_market_frames
from .utils import now_iso, to_native, write_json


ALPHA_DEFS: list[dict[str, str]] = [
    {"code": "WQ001", "label": "Alpha#1｜波动/价格动量与5日峰值位置", "formula": "(rank(ts_argmax(signedpower(((returns < 0) ? stddev(returns, 20) : close), 2), 5)) - 0.5)"},
    {"code": "WQ002", "label": "Alpha#2｜量能变化与日内收益的秩相关", "formula": "(-1 * correlation(rank(delta(log(volume), 2)), rank((close - open) / open), 6))"},
    {"code": "WQ003", "label": "Alpha#3｜开盘价与成交量秩相关", "formula": "(-1 * correlation(rank(open), rank(volume), 10))"},
    {"code": "WQ004", "label": "Alpha#4｜低价时序排名", "formula": "(-1 * ts_rank(rank(low), 9))"},
    {"code": "WQ005", "label": "Alpha#5｜开盘偏离VWAP × 收盘偏离VWAP", "formula": "(rank((open - (sum(vwap, 10) / 10))) * (-1 * abs(rank((close - vwap)))))"},
    {"code": "WQ006", "label": "Alpha#6｜开盘价与成交量相关", "formula": "(-1 * correlation(open, volume, 10))"},
    {"code": "WQ007", "label": "Alpha#7｜放量时价格动量的时序排名", "formula": "((adv20 < volume) ? ((-1 * ts_rank(abs(delta(close, 7)), 60)) * sign(delta(close, 7))) : (-1 * 1))"},
    {"code": "WQ008", "label": "Alpha#8｜开盘额与收益乘积的变化", "formula": "(-1 * rank(((sum(open, 5) * sum(returns, 5)) - delay((sum(open, 5) * sum(returns, 5)), 10))))"},
    {"code": "WQ009", "label": "Alpha#9｜5日收盘价变化方向条件", "formula": "((0 < ts_min(delta(close, 1), 5)) ? delta(close, 1) : ((ts_max(delta(close, 1), 5) < 0) ? delta(close, 1) : (-1 * delta(close, 1))))"},
    {"code": "WQ010", "label": "Alpha#10｜4日收盘价变化方向条件", "formula": "rank(((0 < ts_min(delta(close, 1), 4)) ? delta(close, 1) : ((ts_max(delta(close, 1), 4) < 0) ? delta(close, 1) : (-1 * delta(close, 1)))))"},
    {"code": "WQ011", "label": "Alpha#11｜VWAP-收盘极值 × 3日价格变化", "formula": "((rank(ts_max((vwap - close), 3)) + rank(ts_min((vwap - close), 3))) * rank(delta(close, 3)))"},
    {"code": "WQ012", "label": "Alpha#12｜成交量变化方向 × 价格变化", "formula": "(sign(delta(volume, 1)) * (-1 * delta(close, 1)))"},
    {"code": "WQ013", "label": "Alpha#13｜收盘/成交量秩协方差", "formula": "(-1 * rank(covariance(rank(close), rank(volume), 5)))"},
    {"code": "WQ014", "label": "Alpha#14｜收益变化 × 开盘量相关", "formula": "((-1 * rank(delta(returns, 3))) * correlation(open, volume, 10))"},
    {"code": "WQ015", "label": "Alpha#15｜最高价/成交量秩相关求和", "formula": "(-1 * sum(rank(correlation(rank(high), rank(volume), 3)), 3))"},
    {"code": "WQ016", "label": "Alpha#16｜最高价/成交量秩协方差", "formula": "(-1 * rank(covariance(rank(high), rank(volume), 5)))"},
    {"code": "WQ017", "label": "Alpha#17｜收盘时序排名 × 二阶差分 × 量比", "formula": "(((-1 * rank(ts_rank(close, 10))) * rank(delta(delta(close, 1), 1))) * rank(ts_rank((volume / adv20), 5)))"},
    {"code": "WQ018", "label": "Alpha#18｜日内振幅变化 + 开收相关", "formula": "(-1 * rank(((stddev(abs((close - open)), 5) + (close - open)) + correlation(close, open, 10))))"},
    {"code": "WQ020", "label": "Alpha#20｜隔夜跳空缺口乘积", "formula": "(-1 * rank(((open - delay(high, 1)) * (open - delay(close, 1)) * (open - delay(low, 1)))))"},
    {"code": "WQ022", "label": "Alpha#22｜高价量相关变化 × 波动", "formula": "(-1 * (delta(correlation(high, volume, 5), 5) * rank(stddev(close, 20))))"},
    {"code": "WQ023", "label": "Alpha#23｜20日高点下方的2日跌幅", "formula": "(((sum(high, 20) / 20) < high) ? (-1 * delta(high, 2)) : 0)"},
    {"code": "WQ101", "label": "Alpha#101｜日内强弱 (close-open)/(high-low)", "formula": "((close - open) / ((high - low) + .001))"},
]


def _rank(x: pd.DataFrame) -> pd.DataFrame:
    return x.rank(axis=1, pct=True)


def _delay(x: pd.DataFrame, d: int) -> pd.DataFrame:
    return x.shift(d)


def _delta(x: pd.DataFrame, d: int) -> pd.DataFrame:
    return x - x.shift(d)


def _sum(x: pd.DataFrame, d: int) -> pd.DataFrame:
    return x.rolling(d, min_periods=d).sum()


def _std(x: pd.DataFrame, d: int) -> pd.DataFrame:
    return x.rolling(d, min_periods=max(2, d // 2)).std()


def _corr(x: pd.DataFrame, y: pd.DataFrame, d: int) -> pd.DataFrame:
    return x.rolling(d, min_periods=max(3, d)).corr(y)


def _cov(x: pd.DataFrame, y: pd.DataFrame, d: int) -> pd.DataFrame:
    return x.rolling(d, min_periods=max(3, d)).cov(y)


def _ts_min(x: pd.DataFrame, d: int) -> pd.DataFrame:
    return x.rolling(d, min_periods=d).min()


def _ts_max(x: pd.DataFrame, d: int) -> pd.DataFrame:
    return x.rolling(d, min_periods=d).max()


def _ts_rank(x: pd.DataFrame, d: int) -> pd.DataFrame:
    """Vectorised time-series percentile rank of the last finite value.

    Equivalent to ``DataFrame.rolling(d, min_periods=max(2, d//2)).apply``
    with pandas' average rank / pct=True: rank = (#less + (#equal+1)/2) / #finite.
    The rolling-apply version was orders of magnitude slower on a 5,400-stock
    daily panel, which made the full-A Alpha101 rebuild impractical.
    """
    arr_all = x.to_numpy(dtype=float)
    t, n = arr_all.shape
    out = np.full((t, n), np.nan, dtype=float)
    minp = max(2, d // 2)
    # Leading rows shorter than the full window: pandas rolling still emits a
    # value once min_periods is met, using the available observations.
    for i in range(minp - 1, min(t, d - 1)):
        arr = arr_all[: i + 1]
        last = arr[-1]
        finite = np.isfinite(arr)
        cnt = finite.sum(axis=0)
        lt = ((arr < last) & finite).sum(axis=0)
        eq = ((arr == last) & finite).sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            val = (lt + (eq + 1.0) / 2.0) / cnt
        out[i] = np.where(np.isfinite(last) & (cnt >= minp), val, np.nan)
    if t >= d:
        block = 256
        for i in range(0, n, block):
            arr = arr_all[:, i : i + block]
            win = sliding_window_view(arr, d, axis=0)
            last = win[..., -1]
            finite = np.isfinite(win)
            cnt = finite.sum(axis=-1)
            lt = ((win < last[..., None]) & finite).sum(axis=-1)
            eq = ((win == last[..., None]) & finite).sum(axis=-1)
            with np.errstate(divide="ignore", invalid="ignore"):
                val = (lt + (eq + 1.0) / 2.0) / cnt
            val = np.where(np.isfinite(last) & (cnt >= minp), val, np.nan)
            out[d - 1 :, i : i + block] = val
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def _ts_argmax(x: pd.DataFrame, d: int) -> pd.DataFrame:
    """Vectorised 1-based position of the maximum over a full finite window."""
    arr_all = x.to_numpy(dtype=float)
    t, n = arr_all.shape
    out = np.full((t, n), np.nan, dtype=float)
    if t < d:
        return pd.DataFrame(out, index=x.index, columns=x.columns)
    block = 512
    for i in range(0, n, block):
        arr = arr_all[:, i : i + block]
        win = sliding_window_view(arr, d, axis=0)
        finite = np.isfinite(win)
        cnt = finite.sum(axis=-1)
        # argmax of the first occurrence, matching np.nanargmax on all-finite windows.
        val = np.argmax(np.where(finite, win, -np.inf), axis=-1).astype(float) + 1.0
        out[d - 1 :, i : i + block] = np.where(cnt == d, val, np.nan)
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def _signedpower(x: pd.DataFrame, a: float) -> pd.DataFrame:
    return np.sign(x) * np.power(np.abs(x), a)


def _alpha_panel_one(panel: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Compute the selected WorldQuant Alpha101 formulas within one asset class."""
    o, h, l, c = panel["open"], panel["high"], panel["low"], panel["close"]
    v, vwap, adv20, r = panel["volume"], panel["vwap"], panel["adv20"], panel["returns"]
    out: dict[str, pd.DataFrame] = {}
    out["WQ001"] = _rank(_ts_argmax(_signedpower(_std(r, 20).where(r < 0, c), 2.0), 5)) - 0.5
    out["WQ002"] = -_corr(_rank(_delta(np.log(v.where(v > 0)), 2)), _rank((c - o) / o), 6)
    out["WQ003"] = -_corr(_rank(o), _rank(v), 10)
    out["WQ004"] = -_ts_rank(_rank(l), 9)
    out["WQ005"] = _rank(o - _sum(vwap, 10) / 10.0) * (-_rank(c - vwap).abs())
    out["WQ006"] = -_corr(o, v, 10)
    out["WQ007"] = (-_ts_rank(_delta(c, 7).abs(), 60) * np.sign(_delta(c, 7))).where(adv20 < v, -1.0)
    prod = _sum(o, 5) * _sum(r, 5)
    out["WQ008"] = -_rank(prod - _delay(prod, 10))
    d1 = _delta(c, 1)
    cond9 = ((_ts_min(d1, 5) > 0) | (_ts_max(d1, 5) < 0)).astype(float).where(_ts_min(d1, 5).notna() & _ts_max(d1, 5).notna())
    signed9 = d1.where(cond9 > 0, -d1)
    out["WQ009"] = signed9
    cond10 = ((_ts_min(d1, 4) > 0) | (_ts_max(d1, 4) < 0)).astype(float).where(_ts_min(d1, 4).notna() & _ts_max(d1, 4).notna())
    out["WQ010"] = _rank(d1.where(cond10 > 0, -d1))
    out["WQ011"] = (_rank(_ts_max(vwap - c, 3)) + _rank(_ts_min(vwap - c, 3))) * _rank(_delta(c, 3))
    out["WQ012"] = np.sign(_delta(v, 1)) * (-_delta(c, 1))
    out["WQ013"] = -_rank(_cov(_rank(c), _rank(v), 5))
    out["WQ014"] = (-_rank(_delta(r, 3))) * _corr(o, v, 10)
    out["WQ015"] = -_sum(_rank(_corr(_rank(h), _rank(v), 3)), 3)
    out["WQ016"] = -_rank(_cov(_rank(h), _rank(v), 5))
    out["WQ017"] = ((-_rank(_ts_rank(c, 10))) * _rank(_delta(_delta(c, 1), 1))) * _rank(_ts_rank(v / adv20, 5))
    out["WQ018"] = -_rank((_std((c - o).abs(), 5) + (c - o)) + _corr(c, o, 10))
    out["WQ020"] = -_rank((o - _delay(h, 1)) * (o - _delay(c, 1)) * (o - _delay(l, 1)))
    out["WQ022"] = -(_delta(_corr(h, v, 5), 5) * _rank(_std(c, 20)))
    out["WQ023"] = (-_delta(h, 2)).where((_sum(h, 20) / 20.0) < h, 0.0)
    out["WQ101"] = (c - o) / ((h - l) + 0.001)
    return out


def _prepare_panels(frames: dict[str, Any], raw_ohlc: pd.DataFrame) -> tuple[dict[str, dict[str, pd.DataFrame]], pd.DataFrame, pd.DataFrame]:
    close_raw = frames["close_raw"].copy()
    dates = close_raw.index
    symbols = list(close_raw.columns)
    pct = frames["pct_chg"].reindex(index=dates, columns=symbols).astype(float)
    amount = frames["amount"].reindex(index=dates, columns=symbols).astype(float)
    volume = frames["volume"].reindex(index=dates, columns=symbols).astype(float)
    piv_ohlc: dict[str, pd.DataFrame] = {}
    for field in ("open", "high", "low"):
        piv_ohlc[field] = raw_ohlc.pivot_table(index="date", columns="symbol", values=field, aggfunc="last").reindex(index=dates, columns=symbols).astype(float)
    # Total-return index from adjusted daily pct_chg; adjust OHLC/VWAP to the same basis.
    tr_index = (1.0 + pct.fillna(0.0) / 100.0).cumprod()
    factor = tr_index / close_raw.where(close_raw > 0)
    adj = {k: piv_ohlc[k] * factor for k in ("open", "high", "low")}
    adj["close"] = close_raw
    # Infer volume unit: 1 for STAR (688xxx) shares, 100 (lots) for most; ETF also lots.
    ratio = amount / (close_raw * volume).where((close_raw > 0) & (volume > 0))
    med = ratio.median(axis=0, skipna=True)
    unit = pd.Series(np.where(med < 10.0, 1.0, 100.0), index=symbols)
    vol_shares = volume * unit
    vwap_raw = amount / vol_shares.where(vol_shares > 0)
    vwap = vwap_raw * factor
    adv20 = vol_shares.rolling(20, min_periods=20).mean()
    returns = pct / 100.0
    asset_map = dict(zip(frames["instruments"]["symbol"], frames["instruments"]["asset_type"]))
    groups: dict[str, list[str]] = {"stock": [], "etf": []}
    for s in symbols:
        groups.setdefault(asset_map.get(s, "stock"), []).append(s)
    panels: dict[str, dict[str, pd.DataFrame]] = {}
    for atype, cols in groups.items():
        panels[atype] = {
            "open": adj["open"][cols], "high": adj["high"][cols], "low": adj["low"][cols], "close": adj["close"][cols],
            "volume": vol_shares[cols], "vwap": vwap[cols], "adv20": adv20[cols], "returns": returns[cols],
        }
    return panels, factor, tr_index


def _spearman_ic(x: pd.Series, y: pd.Series) -> float | None:
    valid = x.notna() & y.notna() & np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 5:
        return None
    xr = x[valid].rank(pct=True)
    yr = y[valid].rank(pct=True)
    if xr.std() == 0 or yr.std() == 0:
        return None
    return float(xr.corr(yr))


def _evaluate_factor(factor: pd.DataFrame, fwd: pd.DataFrame, week_ends: pd.DatetimeIndex) -> dict[str, Any]:
    ics: list[float] = []
    names: list[int] = []
    for d in week_ends:
        if d not in factor.index or d not in fwd.index:
            continue
        x = factor.loc[d]
        y = fwd.loc[d]
        valid = x.notna() & y.notna() & np.isfinite(x) & np.isfinite(y)
        n = int(valid.sum())
        if n < 5:
            continue
        ic = _spearman_ic(x, y)
        if ic is None or not np.isfinite(ic):
            continue
        ics.append(ic)
        names.append(n)
    if not ics:
        return {"mean_ic": None, "ic_std": None, "ic_ir": None, "t_stat": None, "positive_ratio": None, "n_obs": 0, "avg_names": None}
    arr = np.asarray(ics, dtype=float)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(arr) > 1 else None
    ir = mean / std if std and std > 0 else None
    return {
        "mean_ic": round(mean, 6),
        "ic_std": round(std, 6) if std is not None else None,
        "ic_ir": round(ir, 4) if ir is not None else None,
        "t_stat": round(ir * np.sqrt(len(arr)), 2) if ir is not None else None,
        "positive_ratio": round(float((arr > 0).mean()), 3),
        "n_obs": int(len(arr)),
        "avg_names": round(float(np.mean(names)), 1),
    }


def compute_alpha101_library(
    root: str | Path | None = None,
    *,
    as_of: str = "2026-12-21",
    use_cache: bool = True,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    settings = load_settings(root)
    paths = settings["paths"]
    reports = paths.reports_dir
    cache_path = reports / "alpha101_library.json"
    if use_cache and cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if str(cached.get("meta", {}).get("as_of")) == str(as_of):
                return cached
        except Exception:
            pass
    log("[alpha101] 读取核心56行情并计算22个公式化Alpha（首次约需数十秒）...")
    frames = load_market_frames(paths.db_path, settings, as_of=as_of)
    symbols = list(frames["close_raw"].columns)
    conn = sqlite3.connect(paths.db_path)
    try:
        raw = pd.read_sql_query(
            "SELECT symbol,date,open,high,low FROM prices_daily WHERE date <= ? AND symbol IN (%s)" % ",".join("?" for _ in symbols),
            conn,
            params=[as_of, *symbols],
        )
    finally:
        conn.close()
    raw["date"] = pd.to_datetime(raw["date"])
    panels, factor, tr_index = _prepare_panels(frames, raw)
    close_tr = frames["close_raw"] * factor
    fwd = close_tr.shift(-5) / close_tr - 1.0
    dates = frames["close_raw"].index
    # Weekly last trading day, matching the existing core factor IC cadence.
    week_series = pd.Series(dates, index=dates).groupby(dates.to_period("W-FRI")).max()
    week_ends = pd.DatetimeIndex(week_series.values)
    week_ends = week_ends[(week_ends >= pd.Timestamp("2021-01-04")) & (week_ends <= pd.Timestamp(as_of))]
    all_factors: dict[str, pd.DataFrame] = {}
    ic_rows: list[dict[str, Any]] = []
    for atype, panel in panels.items():
        computed = _alpha_panel_one(panel)
        cols = list(panel["close"].columns)
        for code, val in computed.items():
            all_factors.setdefault(code, pd.DataFrame(index=dates, columns=symbols, dtype=float))
            all_factors[code].loc[:, cols] = val
            ic_rows.append({"code": code, "asset_type": atype, **_evaluate_factor(val, fwd[cols], week_ends)})
    ic_map: dict[str, dict[str, dict[str, Any]]] = {}
    for row in ic_rows:
        ic_map.setdefault(row["code"], {})[row["asset_type"]] = {k: v for k, v in row.items() if k not in ("code", "asset_type")}
    factors = []
    for spec in ALPHA_DEFS:
        code = spec["code"]
        factors.append(
            {
                "id": code.lower(),
                "code": code,
                "label": spec["label"],
                "family": "formulaic",
                "family_label": "公式化Alpha（101系列）",
                "alpha_no": int(code.replace("WQ", "")) if code != "WQ101" else 101,
                "formula": spec["formula"],
                "source": "WorldQuant 101 Formulaic Alphas（公开公式子集，本地近似实现）",
                "direction": 1,
                "direction_label": "候选（方向由IC判断，尚未入评分）",
                "kind": "日频公式化Alpha → 周频5日Rank IC",
                "meaning": "公式化量价Alpha（101 Alphas 系列），不依赖财报；待评估是否纳入评分。",
                "data_fields": "open/high/low/close、volume、amount、pct_chg、total-return close；vwap=amount/volume",
                "hint": spec["formula"],
                "fmt": "number",
                "core_stock_pct": 0.0, "core_etf_pct": 0.0,
                "fullmarket_stock_pct": 0.0, "fullmarket_etf_pct": 0.0,
                "in_core_stock": False, "in_core_etf": False,
                "in_fullmarket_stock": False, "in_fullmarket_etf": False,
                "reference_role": "",
                "status": "候选（仅IC诊断；未入评分权重）",
                "ic_stock": ic_map.get(code, {}).get("stock"),
                "ic_etf": ic_map.get(code, {}).get("etf"),
            }
        )
    payload = to_native(
        {
            "meta": {
                "title": "Alpha101 公式化因子扩展（首批22个）",
                "as_of": as_of,
                "generated_at": now_iso(),
                "n_factors": len(factors),
                "source": "WorldQuant 101 Formulaic Alphas 公开公式（Kakushadze, 2016）子集",
                "method": "本地复现：open/high/low/close 用总收益因子调整；volume 由 amounts/close 推断单位(股/手)；vwap=amount/volume；adv20=20日均成交量(股)。未做行业中性化、市值中性化与decay_linear，未含cap依赖因子；属于研究用近似实现，不保证与论文完全一致。",
                "evaluation": {
                    "frequency": "weekly（每周最后交易日信号）",
                    "start": "2021-01-04",
                    "end": as_of,
                    "horizon_days": 5,
                    "ic": "Spearman Rank IC：当日因子横截面 vs 未来5日总收益；股票/ETF分别计算",
                    "universe": "核心56观察池（27只A股 + 29只ETF）",
                    "caveat": "仅核心观察池、周频、约6年；未做多重检验/样本外切分；多数公式化Alpha在A股/ETF上可能失效或拥挤；仅作候选因子库，未接入综合评分。",
                },
                "formulas": [{"code": s["code"], "label": s["label"], "formula": s["formula"]} for s in ALPHA_DEFS],
            },
            "factors": factors,
            "ic_rows": ic_rows,
        }
    )
    write_json(cache_path, payload)
    pd.DataFrame(ic_rows).to_csv(reports / "alpha101_ic.csv", index=False, encoding="utf-8-sig")
    log(f"[alpha101] 完成：{len(factors)} 个公式化因子，已写入 {cache_path.name}")
    return payload
