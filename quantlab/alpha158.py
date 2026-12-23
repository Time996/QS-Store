from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from .alpha101 import _evaluate_factor, _prepare_panels
from .config import load_settings
from .scoring import load_market_frames
from .utils import now_iso, to_native, write_json


WINDOWS = (5, 10, 20, 30, 60)

BASE_DEFS: list[dict[str, str]] = [
    {"name": "KMID", "subfamily": "kbar", "label": "K线实体 (收-开)/开", "formula": "(CLOSE-OPEN)/OPEN"},
    {"name": "KLEN", "subfamily": "kbar", "label": "K线振幅 (高-低)/开", "formula": "(HIGH-LOW)/OPEN"},
    {"name": "KMID2", "subfamily": "kbar", "label": "实体/振幅", "formula": "(CLOSE-OPEN)/(HIGH-LOW+1e-12)"},
    {"name": "KUP", "subfamily": "kbar", "label": "上影/开盘", "formula": "(HIGH-MAX(OPEN, CLOSE))/OPEN"},
    {"name": "KUP2", "subfamily": "kbar", "label": "上影/振幅", "formula": "(HIGH-MAX(OPEN, CLOSE))/(HIGH-LOW+1e-12)"},
    {"name": "KLOW", "subfamily": "kbar", "label": "下影/开盘", "formula": "(MIN(OPEN, CLOSE)-LOW)/OPEN"},
    {"name": "KLOW2", "subfamily": "kbar", "label": "下影/振幅", "formula": "(MIN(OPEN, CLOSE)-LOW)/(HIGH-LOW+1e-12)"},
    {"name": "KSFT", "subfamily": "kbar", "label": "收盘重心/开盘", "formula": "(2*CLOSE-HIGH-LOW)/OPEN"},
    {"name": "KSFT2", "subfamily": "kbar", "label": "收盘重心/振幅", "formula": "(2*CLOSE-HIGH-LOW)/(HIGH-LOW+1e-12)"},
    {"name": "OPEN0", "subfamily": "price_position", "label": "开盘/收盘", "formula": "OPEN/CLOSE"},
    {"name": "HIGH0", "subfamily": "price_position", "label": "最高/收盘", "formula": "HIGH/CLOSE"},
    {"name": "LOW0", "subfamily": "price_position", "label": "最低/收盘", "formula": "LOW/CLOSE"},
    {"name": "VWAP0", "subfamily": "price_position", "label": "VWAP/收盘", "formula": "VWAP/CLOSE"},
]


def _subfamily(op: str) -> str:
    if op in ("ROC", "MA", "BETA", "RSQR", "RESI"):
        return "trend"
    if op in ("STD", "MAX", "MIN", "QTLU", "QTLD", "RANK", "RSV", "IMAX", "IMIN", "IMXD"):
        return "range"
    if op in ("CORR", "CORD", "CNTP", "CNTN", "CNTD", "SUMP", "SUMN", "SUMD"):
        return "price_volume"
    return "volume"


OP_LABELS = {
    "ROC": "N日反转(REF收盘/现价)", "MA": "N日均价/现价", "STD": "N日收盘波动/现价",
    "BETA": "N日收盘线性斜率/现价", "RSQR": "N日收盘回归R²", "RESI": "N日回归残差/现价",
    "MAX": "N日最高/现价", "MIN": "N日最低/现价", "QTLU": "N日80%分位/现价",
    "QTLD": "N日20%分位/现价", "RANK": "N日收盘时序分位", "RSV": "N日RSV随机指标",
    "IMAX": "N日最高价位置比例", "IMIN": "N日最低价位置比例", "IMXD": "N日高低点位置差",
    "CORR": "收盘与log成交量N日相关", "CORD": "收益与log量变化N日相关",
    "CNTP": "N日上涨占比", "CNTN": "N日下跌占比", "CNTD": "N日涨跌天数占比差",
    "SUMP": "N日上涨幅度占比", "SUMN": "N日下跌幅度占比", "SUMD": "N日涨跌幅度占比差",
    "VMA": "N日均量/当日量", "VSTD": "N日量波动/当日量", "WVMA": "N日收益×成交量加权波动",
    "VSUMP": "N日量增占比", "VSUMN": "N日量减占比", "VSUMD": "N日量增/量减占比差",
}


def _alpha158_defs() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for d in BASE_DEFS:
        out.append({**d})
    for w in WINDOWS:
        for op in OP_LABELS:
            name = f"{op}{w}"
            formula = {
                "ROC": f"REF(CLOSE, {w})/CLOSE",
                "MA": f"MA(CLOSE, {w})/CLOSE",
                "STD": f"STDDEV_SAMPLE(CLOSE, {w})/CLOSE",
                "BETA": f"LINEARREG_SLOPE(CLOSE, {w})/CLOSE",
                "RSQR": f"RSQUARE(CLOSE, {w})",
                "RESI": f"RESI(CLOSE, {w})/CLOSE",
                "MAX": f"HHV(HIGH, {w})/CLOSE",
                "MIN": f"LLV(LOW, {w})/CLOSE",
                "QTLU": f"QUANTILE(CLOSE, {w}, 0.8)/CLOSE",
                "QTLD": f"QUANTILE(CLOSE, {w}, 0.2)/CLOSE",
                "RANK": f"RANK_PCT(CLOSE, {w})",
                "RSV": f"(CLOSE-LLV(LOW, {w}))/(HHV(HIGH, {w})-LLV(LOW, {w})+1e-12)",
                "IMAX": f"(MAXINDEX(HIGH, {w})+1)/{w}",
                "IMIN": f"(MININDEX(LOW, {w})+1)/{w}",
                "IMXD": f"((MAXINDEX(HIGH, {w})+1)-(MININDEX(LOW, {w})+1))/{w}",
                "CORR": f"CORREL(CLOSE, LN(VOLUME+1), {w})",
                "CORD": f"CORREL(CLOSE/REF(CLOSE,1), LN(VOLUME/REF(VOLUME, 1)+1), {w})",
                "CNTP": f"MA(CLOSE>REF(CLOSE, 1), {w})",
                "CNTN": f"MA(CLOSE<REF(CLOSE, 1), {w})",
                "CNTD": f"MA(CLOSE>REF(CLOSE, 1), {w})-MA(CLOSE<REF(CLOSE, 1), {w})",
                "SUMP": f"SUM(MAX(CLOSE-REF(CLOSE, 1), 0), {w})/(SUM(ABS(CLOSE-REF(CLOSE, 1)), {w})+1e-12)",
                "SUMN": f"SUM(MAX(REF(CLOSE, 1)-CLOSE, 0), {w})/(SUM(ABS(CLOSE-REF(CLOSE, 1)), {w})+1e-12)",
                "SUMD": f"(SUM(MAX(CLOSE-REF(CLOSE, 1), 0), {w})-SUM(MAX(REF(CLOSE, 1)-CLOSE, 0), {w}))/(SUM(ABS(CLOSE-REF(CLOSE, 1)), {w})+1e-12)",
                "VMA": f"MA(VOLUME, {w})/(VOLUME+1e-12)",
                "VSTD": f"STDDEV_SAMPLE(VOLUME, {w})/(VOLUME+1e-12)",
                "WVMA": f"STDDEV_SAMPLE(ABS(CLOSE/REF(CLOSE,1)-1)*VOLUME, {w})/(MA(ABS(CLOSE/REF(CLOSE,1)-1)*VOLUME, {w})+1e-12)",
                "VSUMP": f"SUM(MAX(VOLUME-REF(VOLUME, 1), 0), {w})/(SUM(ABS(VOLUME-REF(VOLUME, 1)), {w})+1e-12)",
                "VSUMN": f"SUM(MAX(REF(VOLUME, 1)-VOLUME, 0), {w})/(SUM(ABS(VOLUME-REF(VOLUME, 1)), {w})+1e-12)",
                "VSUMD": f"(SUM(MAX(VOLUME-REF(VOLUME, 1), 0), {w})-SUM(MAX(REF(VOLUME, 1)-VOLUME, 0), {w}))/(SUM(ABS(VOLUME-REF(VOLUME, 1)), {w})+1e-12)",
            }[op]
            out.append(
                {
                    "name": name,
                    "subfamily": _subfamily(op),
                    "label": f"{OP_LABELS[op]} {w}日",
                    "formula": formula,
                }
            )
    assert len(out) == 158, len(out)
    return out


ALPHA158_DEFS = _alpha158_defs()


def _min_periods(w: int) -> int:
    return w


def _rolling_pad(arr: np.ndarray, w: int, fill_nan: bool = True) -> np.ndarray:
    """Pad rolling result array to original length T (result has T-w+1 rows)."""
    out = np.full((arr.shape[0] + w - 1, arr.shape[1]), np.nan, dtype=float)
    out[w - 1 :] = arr
    return out


def _ols_panels(x: pd.DataFrame, w: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    arr = x.to_numpy(dtype=float)
    T, N = arr.shape
    if T < w:
        nan = pd.DataFrame(np.nan, index=x.index, columns=x.columns)
        return nan, nan.copy(), nan.copy()
    sw = sliding_window_view(arr, w, axis=0)  # (T-w+1, N, w)
    t = np.arange(w, dtype=float)
    tm = t.mean()
    denom = ((t - tm) ** 2).sum()
    finite = np.isfinite(sw).all(axis=2) & np.isfinite(sw[..., -1])
    ymean = sw.mean(axis=2)
    slope = ((sw - ymean[..., None]) * (t - tm)).sum(axis=2) / denom
    fitted_last = ymean + slope * (w - 1 - tm)
    resi = sw[..., -1] - fitted_last
    ss_tot = ((sw - ymean[..., None]) ** 2).sum(axis=2)
    fitted = ymean[..., None] + slope[..., None] * (t - tm)
    ss_res = ((sw - fitted) ** 2).sum(axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = np.where(ss_tot > 0, 1.0 - ss_res / ss_tot, np.nan)
    slope = np.where(finite, slope, np.nan)
    r2 = np.where(finite, r2, np.nan)
    resi = np.where(finite, resi, np.nan)
    out = []
    for v in (slope, r2, resi):
        pad = _rolling_pad(v, w)
        out.append(pd.DataFrame(pad, index=x.index, columns=x.columns))
    return out[0], out[1], out[2]


def _rolling_rank_pct(x: pd.DataFrame, w: int) -> pd.DataFrame:
    arr = x.to_numpy(dtype=float)
    T, N = arr.shape
    if T < w:
        return pd.DataFrame(np.nan, index=x.index, columns=x.columns)
    sw = sliding_window_view(arr, w, axis=0)
    last = sw[..., -1]
    finite = np.isfinite(sw).all(axis=2) & np.isfinite(last)
    less = (sw < last[..., None]).sum(axis=2)
    equal = (sw == last[..., None]).sum(axis=2)
    rank = (less + (equal + 1.0) / 2.0) / float(w)
    rank = np.where(finite, rank, np.nan)
    return pd.DataFrame(_rolling_pad(rank, w), index=x.index, columns=x.columns)


def _rolling_idx(x: pd.DataFrame, w: int, kind: str) -> pd.DataFrame:
    arr = x.to_numpy(dtype=float)
    T, N = arr.shape
    if T < w:
        return pd.DataFrame(np.nan, index=x.index, columns=x.columns)
    sw = sliding_window_view(arr, w, axis=0)
    finite = np.isfinite(sw).all(axis=2)
    work = np.where(np.isfinite(sw), sw, -np.inf if kind == "max" else np.inf)
    idx = (np.argmax(work, axis=2) if kind == "max" else np.argmin(work, axis=2)) + 1.0
    idx = np.where(finite, idx, np.nan)
    return pd.DataFrame(_rolling_pad(idx, w), index=x.index, columns=x.columns)


def _alpha158_panel_one(panel: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    o, h, l, c, v, vwap = panel["open"], panel["high"], panel["low"], panel["close"], panel["volume"], panel["vwap"]
    out: dict[str, pd.DataFrame] = {}
    out["KMID"] = (c - o) / o
    out["KLEN"] = (h - l) / o
    out["KMID2"] = (c - o) / (h - l + 1e-12)
    out["KUP"] = (h - np.maximum(o, c)) / o
    out["KUP2"] = (h - np.maximum(o, c)) / (h - l + 1e-12)
    out["KLOW"] = (np.minimum(o, c) - l) / o
    out["KLOW2"] = (np.minimum(o, c) - l) / (h - l + 1e-12)
    out["KSFT"] = (2 * c - h - l) / o
    out["KSFT2"] = (2 * c - h - l) / (h - l + 1e-12)
    out["OPEN0"] = o / c
    out["HIGH0"] = h / c
    out["LOW0"] = l / c
    out["VWAP0"] = vwap / c
    prev_c = c.shift(1)
    prev_v = v.shift(1)
    up = (c > prev_c).astype(float)
    dn = (c < prev_c).astype(float)
    pos = (c - prev_c).clip(lower=0.0)
    neg = (prev_c - c).clip(lower=0.0)
    abschg = (c - prev_c).abs()
    vpos = (v - prev_v).clip(lower=0.0)
    vneg = (prev_v - v).clip(lower=0.0)
    vabschg = (v - prev_v).abs()
    logv = np.log(v + 1.0)
    logvchg = np.log(v / prev_v + 1.0)
    ret = c / prev_c - 1.0
    wret = ret.abs() * v
    for w in WINDOWS:
        mp = _min_periods(w)
        roc = c.shift(w) / c
        ma = c.rolling(w, min_periods=mp).mean() / c
        std = c.rolling(w, min_periods=mp).std(ddof=1) / c
        beta, rsqr, resi = _ols_panels(c, w)
        out[f"ROC{w}"] = roc
        out[f"MA{w}"] = ma
        out[f"STD{w}"] = std
        out[f"BETA{w}"] = beta / c
        out[f"RSQR{w}"] = rsqr
        out[f"RESI{w}"] = resi / c
        out[f"MAX{w}"] = h.rolling(w, min_periods=mp).max() / c
        out[f"MIN{w}"] = l.rolling(w, min_periods=mp).min() / c
        out[f"QTLU{w}"] = c.rolling(w, min_periods=mp).quantile(0.8) / c
        out[f"QTLD{w}"] = c.rolling(w, min_periods=mp).quantile(0.2) / c
        out[f"RANK{w}"] = _rolling_rank_pct(c, w)
        lo = l.rolling(w, min_periods=mp).min()
        hi = h.rolling(w, min_periods=mp).max()
        out[f"RSV{w}"] = (c - lo) / (hi - lo + 1e-12)
        imax = _rolling_idx(h, w, "max")
        imin = _rolling_idx(l, w, "min")
        out[f"IMAX{w}"] = imax / w
        out[f"IMIN{w}"] = imin / w
        out[f"IMXD{w}"] = (imax - imin) / w
        out[f"CORR{w}"] = c.rolling(w, min_periods=mp).corr(logv)
        out[f"CORD{w}"] = (c / prev_c).rolling(w, min_periods=mp).corr(logvchg)
        out[f"CNTP{w}"] = up.rolling(w, min_periods=mp).mean()
        out[f"CNTN{w}"] = dn.rolling(w, min_periods=mp).mean()
        out[f"CNTD{w}"] = out[f"CNTP{w}"] - out[f"CNTN{w}"]
        den = abschg.rolling(w, min_periods=mp).sum() + 1e-12
        out[f"SUMP{w}"] = pos.rolling(w, min_periods=mp).sum() / den
        out[f"SUMN{w}"] = neg.rolling(w, min_periods=mp).sum() / den
        out[f"SUMD{w}"] = out[f"SUMP{w}"] - out[f"SUMN{w}"]
        out[f"VMA{w}"] = v.rolling(w, min_periods=mp).mean() / (v + 1e-12)
        out[f"VSTD{w}"] = v.rolling(w, min_periods=mp).std(ddof=1) / (v + 1e-12)
        out[f"WVMA{w}"] = wret.rolling(w, min_periods=mp).std(ddof=1) / (wret.rolling(w, min_periods=mp).mean() + 1e-12)
        vden = vabschg.rolling(w, min_periods=mp).sum() + 1e-12
        out[f"VSUMP{w}"] = vpos.rolling(w, min_periods=mp).sum() / vden
        out[f"VSUMN{w}"] = vneg.rolling(w, min_periods=mp).sum() / vden
        out[f"VSUMD{w}"] = out[f"VSUMP{w}"] - out[f"VSUMN{w}"]
    return out


def compute_alpha158_library(
    root: str | Path | None = None,
    *,
    as_of: str = "2026-12-21",
    use_cache: bool = True,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    settings = load_settings(root)
    paths = settings["paths"]
    reports = paths.reports_dir
    cache_path = reports / "alpha158_library.json"
    if use_cache and cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if str(cached.get("meta", {}).get("as_of")) == str(as_of):
                return cached
        except Exception:
            pass
    log("[alpha158] 读取核心56行情并计算 Qlib Alpha158 全158因子（首次约需1–2分钟）...")
    frames = load_market_frames(paths.db_path, settings, as_of=as_of)
    symbols = list(frames["close_raw"].columns)
    conn = sqlite3.connect(paths.db_path)
    try:
        raw = pd.read_sql_query(
            "SELECT symbol,date,open,high,low FROM prices_daily WHERE date <= ? AND symbol IN (%s)" % ",".join("?" for _ in symbols),
            conn, params=[as_of, *symbols],
        )
    finally:
        conn.close()
    raw["date"] = pd.to_datetime(raw["date"])
    panels, factor, _ = _prepare_panels(frames, raw)
    close_tr = frames["close_raw"] * factor
    fwd = close_tr.shift(-5) / close_tr - 1.0
    dates = frames["close_raw"].index
    week_series = pd.Series(dates, index=dates).groupby(dates.to_period("W-FRI")).max()
    week_ends = pd.DatetimeIndex(week_series.values)
    week_ends = week_ends[(week_ends >= pd.Timestamp("2021-01-04")) & (week_ends <= pd.Timestamp(as_of))]
    all_vals: dict[str, pd.DataFrame] = {}
    ic_rows: list[dict[str, Any]] = []
    for atype, panel in panels.items():
        computed = _alpha158_panel_one(panel)
        assert len(computed) == 158, len(computed)
        cols = list(panel["close"].columns)
        for name, val in computed.items():
            all_vals.setdefault(name, pd.DataFrame(index=dates, columns=symbols, dtype=float))
            all_vals[name].loc[:, cols] = val
            ic_rows.append({"name": name, "asset_type": atype, **_evaluate_factor(val, fwd[cols], week_ends)})
    ic_map: dict[str, dict[str, dict[str, Any]]] = {}
    for row in ic_rows:
        ic_map.setdefault(row["name"], {})[row["asset_type"]] = {k: v for k, v in row.items() if k not in ("name", "asset_type")}
    factors: list[dict[str, Any]] = []
    for idx, spec in enumerate(ALPHA158_DEFS, 1):
        name = spec["name"]
        factors.append(
            {
                "id": f"q158_{name.lower()}",
                "code": f"Q158-{idx:03d}",
                "name": name,
                "label": f"{name}｜{spec['label']}",
                "family": "alpha158",
                "family_label": "Qlib Alpha158（量价特征集）",
                "subfamily": spec["subfamily"],
                "subfamily_label": {"kbar": "K线形态", "price_position": "价格结构", "trend": "趋势/回归", "range": "区间/分位", "price_volume": "价量统计", "volume": "成交量"}[spec["subfamily"]],
                "formula": spec["formula"],
                "source": "Microsoft Qlib Alpha158 公开因子集（finkit 转写的 Qlib 表达式；本地复现）",
                "direction": 0,
                "direction_label": "中性（特征集，无先验方向；由IC判断）",
                "kind": "日频量价特征 → 周频5日Rank IC",
                "meaning": spec["label"],
                "data_fields": "open/high/low/close（总收益调整）、volume、amount（VWAP=amount/volume）",
                "hint": spec["formula"],
                "fmt": "number",
                "core_stock_pct": 0.0, "core_etf_pct": 0.0,
                "fullmarket_stock_pct": 0.0, "fullmarket_etf_pct": 0.0,
                "in_core_stock": False, "in_core_etf": False,
                "in_fullmarket_stock": False, "in_fullmarket_etf": False,
                "reference_role": "",
                "status": "候选（Qlib Alpha158本地复现；仅IC诊断；未入评分）",
                "literature_ids": ["qlib2020"] + {"trend": ["jt1993"], "range": ["ang2006"], "price_volume": ["amihud2002"], "volume": ["datar1998"]}.get(spec["subfamily"], []),
                "ic_stock": ic_map.get(name, {}).get("stock"),
                "ic_etf": ic_map.get(name, {}).get("etf"),
            }
        )
    payload = to_native(
        {
            "meta": {
                "title": "Qlib Alpha158 全量因子（158个）",
                "as_of": as_of,
                "generated_at": now_iso(),
                "n_factors": 158,
                "source": "Microsoft Qlib Alpha158；表达式表参考 finkit 对 Qlib `Alpha158DL.get_feature_config` 的逐条转写（docs.rs/qx-finkit），本地 pandas/numpy 复现。",
                "structure": "9 K线形态 + 4价格结构 + 29滚动算子×5窗口(5/10/20/30/60)=158。",
                "method": "总收益调整OHLC；volume按成交额/收盘价推断单位(股/手)；VWAP=amount/volume；滚动窗口全窗口最小样本=n；STD用样本标准差(ddof=1)；OLS斜率/R²/残差对时间序号回归；与Qlib原实现近似对齐，但数据频率/复权/停牌处理可能略有差异。",
                "evaluation": {
                    "frequency": "weekly（每周最后交易日）", "start": "2021-01-04", "end": as_of, "horizon_days": 5,
                    "ic": "Spearman Rank IC：当日因子横截面 vs 未来5日总收益；股票(27只)与ETF(29只)分别计算",
                    "universe": "核心56观察池（27只A股+29只ETF）",
                    "caveat": "Alpha158是特征集，无先验方向；周频304期、核心池小；未做多重检验/样本外/行业中性；仅作候选因子地图，未接入评分。",
                },
            },
            "factors": factors,
            "ic_rows": ic_rows,
        }
    )
    write_json(cache_path, payload)
    pd.DataFrame(ic_rows).to_csv(reports / "alpha158_ic.csv", index=False, encoding="utf-8-sig")
    log(f"[alpha158] 完成：158因子，IC行{len(ic_rows)}，已写入 {cache_path.name}")
    return payload
