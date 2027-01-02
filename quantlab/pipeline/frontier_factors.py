"""Frontier factor library v1: overnight/intraday, volume-price and residual-risk factors.

Pre-registered in ``docs/前沿因子库升级_预注册.md``.  RESEARCH ONLY.  This
module intentionally lives beside, not inside, the frozen 691-factor audit:
the 17 frontier factors are a separate research layer, do not change factor
or strategy counts, and are never promotion-ready or whitelisted.

Stages
------
python -X utf8 -m quantlab.pipeline.frontier_factors --stage build
python -X utf8 -m quantlab.pipeline.frontier_factors --stage audit
python -X utf8 -m quantlab.pipeline.frontier_factors --stage portfolio
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from ..core.paths import LAKE, REPORTS
from . import all_factor_audit as audit
from . import composite_enhance_v4 as v4
from .fullA_repair import TARGET_PANEL

PROTOCOL = "docs/前沿因子库升级_预注册.md"
START_DATE = "2019-01-02"
END_DATE = "2026-11-30"
SAMPLE_START = "2020-01-01"
SAMPLE_END = "2026-11-30"
TRUNCATION_DATE = "2023-06-30"
BARS = LAKE / "curated" / "daily_bars.parquet"
FRONTIER_DIR = LAKE / "factors" / "frontier_v1"
FRONTIER_MONTHLY = FRONTIER_DIR / "monthly.parquet"
FRONTIER_MANIFEST = FRONTIER_DIR / "manifest.json"
REPAIR_PANEL = LAKE / "factors" / "fullA_repair_v1" / "factor_panel.parquet"
REPAIR_FLOAT = LAKE / "factors" / "fullA_repair_v1" / "float_mcap.parquet"

OUT_JSON = REPORTS / "frontier_factor_study.json"
OUT_AUDIT = REPORTS / "frontier_factor_audit.csv"
OUT_IC = REPORTS / "frontier_factor_monthly_ic.csv"
OUT_CORR = REPORTS / "frontier_factor_corr.csv"
OUT_PAIR_CORR = REPORTS / "frontier_factor_pairwise_corr.csv"
OUT_MATCHES = REPORTS / "frontier_factor_top_matches.csv"
OUT_CORR_691 = REPORTS / "frontier_factor_corr_691.csv"
OUT_MONTHLY_IC_SERIES = REPORTS / "frontier_factor_monthly_ic_series.csv"

PORT_JSON = REPORTS / "frontier_portfolio_study.json"
PORT_RESULTS = REPORTS / "frontier_portfolio_results.csv"
PORT_PICKS = REPORTS / "frontier_portfolio_picks.csv"
PORT_TRADES = REPORTS / "frontier_portfolio_trades.csv"

MIN_N = 200
MIN_MARKET_STOCKS = 500
WEIGHTS = [0.10, 0.20]
PROFILES = {"high": {"max_stock": 0.20, "max_industry": 0.80},
            "balanced": {"max_stock": 0.10, "max_industry": 0.35}}
TRIALS_NEW = 6
DSR_TRIALS = 122


def _meta(name: str, group: str, label: str, lit: str, formula: str,
          expected_sign: int, note: str = "") -> dict:
    return {"name": name, "group": group, "label": label, "literature": lit,
            "formula": formula, "expected_sign": expected_sign, "note": note}


FACTOR_META = [
    _meta("F_on_minus_id_20", "隔夜/日内", "隔夜减日内收益(20日)",
          "Lou, Polk & Skouras (2019); Qiao & Dam (2020)",
          "mean_20(ON - ID)", 0, "探索性；不进入 F_all"),
    _meta("F_on_var_share_20", "隔夜/日内", "隔夜方差占比(20日)",
          "Lou, Polk & Skouras (2019)",
          "var_20(ON) / (var_20(ON) + var_20(ID))", 0, "探索性；不进入 F_all"),
    _meta("F_on_beta_60", "隔夜/日内", "隔夜 beta(60日)",
          "Hendershott, Livdan & Rösch (2020)",
          "OLS slope of ON on market ON over 60 trading days", 1, ""),
    _meta("F_id_beta_60", "隔夜/日内", "日内 beta(60日)",
          "Hendershott, Livdan & Rösch (2020)",
          "OLS slope of ID on market ID over 60 trading days", -1, ""),
    _meta("F_beta_tug_60", "隔夜/日内", "隔夜-日内 beta 之差(60日)",
          "Hendershott, Livdan & Rösch (2020)",
          "F_on_beta_60 - F_id_beta_60", 1, ""),
    _meta("F_intraday_ret_20", "隔夜/日内", "日内收益(20日)",
          "Wan, Shen & Zhang (2024); Liu, Hou, Zhu & Chen (2024)",
          "mean_20(ID)", -1, "不是资金流 PV_intraday_strength"),
    _meta("F_volume_return_corr_20", "量价", "收益-对数成交量相关(20日)",
          "Llorente, Michaely, Saar & Wang (2002)",
          "corr_20(CC, ln volume)", 1, "弱先验；须与既有量价相关因子去重"),
    _meta("F_lag_volume_beta_20", "量价", "滞后异常成交量斜率(20日)",
          "Llorente, Michaely, Saar & Wang (2002)",
          "OLS slope of CC_t on abnormal_log_volume_{t-1} over 20 days", 1,
          "弱先验；abvol_s = ln(vol_s) - mean(ln vol, s-20..s-1)"),
    _meta("F_high_volume_premium_20", "量价", "高成交量事件溢价(60日)",
          "Gervais, Kaniel & Mingelgrin (2001)",
          "mean 5-day forward return after volume > 1.5x prior 20-day average minus non-event days, 60-day window",
          1, "仅已实现事件；|H|>=3, |L|>=20, |H|+|L|>=40"),
    _meta("F_ivol_market_20", "风险/行为", "市场残差波动(20日)",
          "Ang, Hodrick, Xing & Zhang (2006)",
          "sqrt(SSE/(n-2)) from market model over 20 days", -1,
          "不是总波动 vol_20"),
    _meta("F_iskew_market_60", "风险/行为", "市场残差偏度(60日)",
          "Boyer, Mitton & Vorkink (2010)",
          "residual skewness from market model over 60 days", -1, ""),
    _meta("F_coskew_market_60", "风险/行为", "协偏度(60日)",
          "Harvey & Siddique (2000)",
          "coskewness of market-model residual with squared market return over 60 days", -1, ""),
    _meta("F_downside_beta_60", "风险/行为", "下行 beta(60日)",
          "Ang, Chen & Xing (2006)",
          "OLS slope of stock CC on market CC on market-down days, 60-day window", 1,
          "不是 downside_vol_20"),
    _meta("F_residual_momentum_12_1", "风险/行为", "残差动量(12-1)",
          "Blitz, Huij & Martens (2011)",
          "sum of prior 11 monthly market-model residual returns (skip latest month)", 1,
          "2019-08 起有月度残差，2020-07 前预期缺失"),
    _meta("F_return_skew_20", "风险/行为", "收益偏度(20日)",
          "Bali, Cakici & Whitelaw (2011)",
          "sample skewness of CC over 20 days", -1, ""),
    _meta("F_return_kurt_20", "风险/行为", "收益超额峰度(20日)",
          "Bali, Cakici & Whitelaw (2011) 尾部厚度探索",
          "sample excess kurtosis of CC over 20 days", 0, "探索性；不进入 F_all"),
    _meta("F_jump_ratio_20", "风险/行为", "BNS 跳跃变差占比(20日)",
          "Barndorff-Nielsen & Shephard (2006)",
          "max(RV-BV,0)/RV on log returns over 20 days; BV=(pi/2)*sum |r_t||r_{t-1}|", 0,
          "日频 BNS 代理，不能识别日内跳跃；不进入 F_all"),
]
FACTOR_NAMES = [m["name"] for m in FACTOR_META]
EXPECTED_SIGN = {m["name"]: m["expected_sign"] for m in FACTOR_META}
NONZERO_NAMES = [m["name"] for m in FACTOR_META if m["expected_sign"] != 0]
ZERO_NAMES = [m["name"] for m in FACTOR_META if m["expected_sign"] == 0]


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    raise TypeError(type(obj))


def _write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=_json_default),
                    encoding="utf-8", newline="\n")


# ---------------------------------------------------------------------------
# daily arrays
# ---------------------------------------------------------------------------

def _load_daily_arrays(end_date: str = END_DATE) -> dict:
    """Load valid daily bars once into wide float32 arrays (date x code)."""
    if not BARS.exists():
        raise FileNotFoundError(BARS)
    con = duckdb.connect()
    try:
        con.execute("SET threads=4")
        con.execute("SET memory_limit='1500MB'")
        path = BARS.as_posix()
        dates = [r[0] for r in con.execute(
            "SELECT DISTINCT date FROM read_parquet(?) WHERE date BETWEEN ? AND ? ORDER BY date",
            [path, START_DATE, end_date]).fetchall()]
        codes = [r[0] for r in con.execute(
            """SELECT DISTINCT code FROM read_parquet(?)
               WHERE date BETWEEN ? AND ? AND tradestatus=1 AND isST=0
                 AND open>0 AND high>0 AND low>0 AND close>0 AND preclose>0 AND volume>0
               ORDER BY code""", [path, START_DATE, end_date]).fetchall()]
    finally:
        con.close()
    T, N = len(dates), len(codes)
    if T == 0 or N == 0:
        raise ValueError("no daily dates/codes")
    on = np.full((T, N), np.nan, dtype=np.float32)
    idr = np.full((T, N), np.nan, dtype=np.float32)
    cc = np.full((T, N), np.nan, dtype=np.float32)
    close = np.full((T, N), np.nan, dtype=np.float32)
    vol = np.full((T, N), np.nan, dtype=np.float32)
    di = {d: i for i, d in enumerate(dates)}
    ci = {c: j for j, c in enumerate(codes)}
    con = duckdb.connect()
    try:
        con.execute("SET threads=4")
        con.execute("SET memory_limit='1500MB'")
        q = f"""
            SELECT date, code, open, preclose, close, volume
            FROM read_parquet('{BARS.as_posix()}')
            WHERE date BETWEEN '{START_DATE}' AND '{end_date}'
              AND tradestatus=1 AND isST=0
              AND open>0 AND high>0 AND low>0 AND close>0 AND preclose>0 AND volume>0
        """
        reader = con.sql(q).to_arrow_reader(batch_size=500_000)
        while True:
            try:
                batch = reader.read_next_batch()
            except StopIteration:
                break
            df = batch.to_pandas()
            if df.empty:
                continue
            rows = df["date"].map(di).to_numpy(dtype=np.int64)
            cols = df["code"].map(ci).to_numpy(dtype=np.int64)
            o = df["open"].to_numpy(dtype=np.float64)
            pc = df["preclose"].to_numpy(dtype=np.float64)
            cl = df["close"].to_numpy(dtype=np.float64)
            on[rows, cols] = (o / pc - 1.0).astype(np.float32)
            idr[rows, cols] = (cl / o - 1.0).astype(np.float32)
            cc[rows, cols] = (cl / pc - 1.0).astype(np.float32)
            close[rows, cols] = cl.astype(np.float32)
            vol[rows, cols] = df["volume"].to_numpy(dtype=np.float64).astype(np.float32)
    finally:
        con.close()
    cnt_on = np.isfinite(on).sum(axis=1)
    cnt_id = np.isfinite(idr).sum(axis=1)
    cnt_cc = np.isfinite(cc).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        on_m = np.where(cnt_on >= MIN_MARKET_STOCKS,
                        np.nansum(on, axis=1, dtype=np.float64) / np.maximum(cnt_on, 1), np.nan)
        id_m = np.where(cnt_id >= MIN_MARKET_STOCKS,
                        np.nansum(idr, axis=1, dtype=np.float64) / np.maximum(cnt_id, 1), np.nan)
        cc_m = np.where(cnt_cc >= MIN_MARKET_STOCKS,
                        np.nansum(cc, axis=1, dtype=np.float64) / np.maximum(cnt_cc, 1), np.nan)
    month_end = {}
    for i, d in enumerate(dates):
        month_end[d[:7]] = i
    month_ends = [(m, idx, dates[idx]) for m, idx in sorted(month_end.items())]
    return {"dates": dates, "codes": codes, "on": on, "id": idr, "cc": cc,
            "close": close, "vol": vol, "on_m": on_m, "id_m": id_m, "cc_m": cc_m,
            "month_ends": month_ends, "end_date": end_date}


def _ols_stats(y: np.ndarray, x: np.ndarray, min_obs: int) -> dict:
    """Masked OLS with intercept for shape (W, N); returns betas/alphas/residuals."""
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    m = np.isfinite(y) & np.isfinite(x)
    n = m.sum(axis=0)
    nf = np.maximum(n, 1)
    y0 = np.where(m, y, 0.0)
    x0 = np.where(m, x, 0.0)
    xbar = x0.sum(axis=0) / nf
    ybar = y0.sum(axis=0) / nf
    xc = np.where(m, x - xbar, 0.0)
    yc = np.where(m, y - ybar, 0.0)
    sxx = (xc * xc).sum(axis=0)
    sxy = (xc * yc).sum(axis=0)
    syy = (yc * yc).sum(axis=0)
    ok = (n >= min_obs) & (sxx > 1e-18)
    beta = np.where(ok, sxy / np.where(sxx > 0, sxx, 1.0), np.nan)
    alpha = ybar - beta * xbar
    resid = np.where(m, y - alpha - beta * x, np.nan)
    return {"n": n, "beta": beta, "alpha": alpha, "resid": resid, "sxx": sxx,
            "syy": syy, "mask": m}


def _masked_mean(a: np.ndarray, min_obs: int) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    m = np.isfinite(a)
    n = m.sum(axis=0)
    s = np.where(m, a, 0.0).sum(axis=0)
    return np.where(n >= min_obs, s / np.maximum(n, 1), np.nan)


def _masked_var(a: np.ndarray, min_obs: int) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    m = np.isfinite(a)
    n = m.sum(axis=0)
    nf = np.maximum(n, 1)
    v = np.where(m, a, 0.0)
    mean = v.sum(axis=0) / nf
    dev = np.where(m, a - mean, 0.0)
    ss = (dev * dev).sum(axis=0)
    return np.where((n >= min_obs) & (n > 1), ss / np.maximum(n - 1, 1), np.nan)


def _masked_corr(a: np.ndarray, b: np.ndarray, min_obs: int) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    n = m.sum(axis=0)
    nf = np.maximum(n, 1)
    x = np.where(m, a, 0.0)
    y = np.where(m, b, 0.0)
    xbar = x.sum(axis=0) / nf
    ybar = y.sum(axis=0) / nf
    xc = np.where(m, a - xbar, 0.0)
    yc = np.where(m, b - ybar, 0.0)
    sxx = (xc * xc).sum(axis=0)
    syy = (yc * yc).sum(axis=0)
    sxy = (xc * yc).sum(axis=0)
    den = np.sqrt(sxx * syy)
    return np.where((n >= min_obs) & (den > 1e-18), sxy / np.where(den > 0, den, 1.0), np.nan)


def _sample_skew(a: np.ndarray, min_obs: int = 15) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    m = np.isfinite(a)
    n = m.sum(axis=0).astype(float)
    nf = np.maximum(n, 1)
    v = np.where(m, a, 0.0)
    mean = v.sum(axis=0) / nf
    dev = np.where(m, a - mean, 0.0)
    s3 = (dev ** 3).sum(axis=0)
    s2 = (dev * dev).sum(axis=0) / np.maximum(n - 1, 1)
    s = np.sqrt(np.maximum(s2, 0.0))
    ok = (n >= min_obs) & (n > 2) & (s > 1e-18)
    skew = n / np.maximum((n - 1) * (n - 2), 1) * (s3 / np.maximum(s ** 3, 1e-30))
    return np.where(ok, skew, np.nan)


def _sample_excess_kurt(a: np.ndarray, min_obs: int = 15) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    m = np.isfinite(a)
    n = m.sum(axis=0).astype(float)
    nf = np.maximum(n, 1)
    v = np.where(m, a, 0.0)
    mean = v.sum(axis=0) / nf
    dev = np.where(m, a - mean, 0.0)
    s2 = (dev * dev).sum(axis=0) / np.maximum(n - 1, 1)
    s4 = np.maximum(s2 ** 2, 1e-30)
    s4_sum = (dev ** 4).sum(axis=0)
    ok = (n >= min_obs) & (n > 3) & (s2 > 1e-18)
    t1 = n * (n + 1) / np.maximum((n - 1) * (n - 2) * (n - 3), 1) * s4_sum / s4
    t2 = 3 * (n - 1) ** 2 / np.maximum((n - 2) * (n - 3), 1)
    return np.where(ok, t1 - t2, np.nan)


def _month_residual_returns(daily: dict) -> tuple[np.ndarray, list[tuple[str, int, str]]]:
    """Monthly market-model residual returns for every month-end (2019-01..)."""
    cc = daily["cc"]
    cc_m = daily["cc_m"]
    month_ends = daily["month_ends"]
    N = cc.shape[1]
    out = np.full((len(month_ends), N), np.nan, dtype=np.float64)
    for mi, (_label, idx, _date) in enumerate(month_ends):
        start = max(0, idx - 251)
        fit = _ols_stats(cc[start:idx + 1], cc_m[start:idx + 1][:, None], 150)
        beta = fit["beta"][0]
        alpha = fit["alpha"][0]
        prev = month_ends[mi - 1][1] if mi > 0 else -1
        sub = cc[prev + 1:idx + 1] - alpha - beta * cc_m[prev + 1:idx + 1][:, None]
        m = np.isfinite(sub)
        cnt = m.sum(axis=0)
        vals = np.where(m, sub, 0.0).sum(axis=0)
        out[mi] = np.where((cnt >= 10) & np.isfinite(beta), vals, np.nan)
    return out, month_ends


def _month_slice_factors(win_on: np.ndarray, win_id: np.ndarray, win_cc: np.ndarray,
                         win_vol: np.ndarray, win_close: np.ndarray,
                         m_on: np.ndarray, m_id: np.ndarray, m_cc: np.ndarray) -> tuple[dict, dict]:
    """Compute 16 monthly factors (all except residual momentum) from a 100-day window."""
    # win_* shape (100, N); last row is month-end t.
    out: dict[str, np.ndarray] = {}
    s20 = slice(80, 100)
    s60 = slice(40, 100)

    on20, id20, cc20 = win_on[s20], win_id[s20], win_cc[s20]
    on60, id60, cc60 = win_on[s60], win_id[s60], win_cc[s60]
    out["F_on_minus_id_20"] = _masked_mean(on20 - id20, 15)
    var_on = _masked_var(on20, 15)
    var_id = _masked_var(id20, 15)
    den = var_on + var_id
    out["F_on_var_share_20"] = np.where(np.isfinite(den) & (den > 1e-18),
                                        var_on / np.where(den > 0, den, 1.0), np.nan)
    fit_on = _ols_stats(on60, m_on[s60][:, None], 40)
    fit_id = _ols_stats(id60, m_id[s60][:, None], 40)
    out["F_on_beta_60"] = fit_on["beta"]
    out["F_id_beta_60"] = fit_id["beta"]
    out["F_beta_tug_60"] = fit_on["beta"] - fit_id["beta"]
    out["F_intraday_ret_20"] = _masked_mean(id20, 15)

    logvol20 = np.log(win_vol[s20].astype(np.float64))
    out["F_volume_return_corr_20"] = _masked_corr(cc20, logvol20, 15)

    # B2: abnormal log volume on day s uses the 20 days strictly before s.
    logvol = np.log(win_vol.astype(np.float64))
    abvol = np.full_like(logvol, np.nan, dtype=np.float64)
    for pos in range(20, 100):
        prior = logvol[pos - 20:pos]
        abvol[pos] = logvol[pos] - _masked_mean(prior, 15)
    # target t in 80..99, predictor t-1 in 79..98
    out["F_lag_volume_beta_20"] = _ols_stats(win_cc[80:100], abvol[79:99], 15)["beta"]

    # B3: high-volume event premium, events in positions 40..94 (s+5 <= t).
    high_n = np.zeros(win_cc.shape[1], dtype=np.int32)
    low_n = np.zeros(win_cc.shape[1], dtype=np.int32)
    high_sum = np.zeros(win_cc.shape[1], dtype=np.float64)
    low_sum = np.zeros(win_cc.shape[1], dtype=np.float64)
    w_vol = win_vol.astype(np.float64)
    w_close = win_close.astype(np.float64)
    for pos in range(40, 95):
        prior = w_vol[pos - 20:pos]
        pm = _masked_mean(prior, 15)
        with np.errstate(invalid="ignore", divide="ignore"):
            thr = 1.5 * pm
            high = np.isfinite(w_vol[pos]) & np.isfinite(thr) & (w_vol[pos] > thr)
            nonhigh = np.isfinite(w_vol[pos]) & np.isfinite(thr) & (w_vol[pos] <= thr)
        fwd = w_close[pos + 5] / w_close[pos] - 1.0
        ok = np.isfinite(fwd)
        h = high & ok
        l = nonhigh & ok
        high_n += h.astype(np.int32)
        low_n += l.astype(np.int32)
        high_sum += np.where(h, fwd, 0.0)
        low_sum += np.where(l, fwd, 0.0)
    valid_b3 = (high_n >= 3) & (low_n >= 20) & ((high_n + low_n) >= 40)
    with np.errstate(invalid="ignore", divide="ignore"):
        premium = high_sum / np.maximum(high_n, 1) - low_sum / np.maximum(low_n, 1)
    out["F_high_volume_premium_20"] = np.where(valid_b3, premium, np.nan)

    # C1-C4: market model over 60 days (20 days for IVOL).
    fit20 = _ols_stats(cc20, m_cc[s20][:, None], 15)
    r20 = fit20["resid"]
    n20 = np.isfinite(r20).sum(axis=0)
    ss20 = np.where(np.isfinite(r20), r20, 0.0) ** 2
    sse20 = ss20.sum(axis=0)
    ok20 = (n20 >= 15) & (n20 > 2)
    out["F_ivol_market_20"] = np.where(ok20, np.sqrt(sse20 / np.maximum(n20 - 2, 1)), np.nan)

    fit60 = _ols_stats(cc60, m_cc[s60][:, None], 40)
    r60 = fit60["resid"]
    m60 = np.isfinite(r60)
    n60 = m60.sum(axis=0)
    r60v = np.where(m60, r60, 0.0)
    mean60 = r60v.sum(axis=0) / np.maximum(n60, 1)
    dev60 = np.where(m60, r60 - mean60, 0.0)
    m2 = (dev60 ** 2).sum(axis=0) / np.maximum(n60, 1)
    m3 = (dev60 ** 3).sum(axis=0) / np.maximum(n60, 1)
    sd = np.sqrt(np.maximum(m2, 0.0))
    ok60 = (n60 >= 40) & (m2 > 0)
    out["F_iskew_market_60"] = np.where(ok60, m3 / np.maximum(sd ** 3, 1e-30), np.nan)
    # coskewness: E[e * (m-mean_m)^2] / (sd_e * var_m)
    x60 = m_cc[s60][:, None]
    xmask = m60 & np.isfinite(x60)
    xv = np.where(xmask, x60, 0.0)
    xmean = xv.sum(axis=0) / np.maximum(xmask.sum(axis=0), 1)
    xdev = np.where(xmask, x60 - xmean, 0.0)
    var_m = (xdev ** 2).sum(axis=0) / np.maximum(xmask.sum(axis=0), 1)
    e_dev = np.where(xmask, dev60, 0.0)
    num = (e_dev * xdev ** 2).sum(axis=0) / np.maximum(n60, 1)
    den = sd * var_m
    out["F_coskew_market_60"] = np.where(ok60 & (den > 1e-18) & (var_m > 0),
                                         num / np.where(den > 0, den, 1.0), np.nan)

    # C4: downside beta only on days with market CC < 0.
    xdn = np.where(m_cc[s60][:, None] < 0, m_cc[s60][:, None], np.nan)
    ydn = np.where(m_cc[s60][:, None] < 0, cc60, np.nan)
    out["F_downside_beta_60"] = _ols_stats(ydn, xdn, 10)["beta"]

    out["F_return_skew_20"] = _sample_skew(cc20, 15)
    out["F_return_kurt_20"] = _sample_excess_kurt(cc20, 15)

    # C8: daily BNS jump variation ratio on log returns.
    lr = np.log1p(cc20)
    lrm = np.isfinite(lr)
    nlr = lrm.sum(axis=0)
    rv = (np.where(lrm, lr, 0.0) ** 2).sum(axis=0)
    bv = np.full_like(rv, np.nan)
    prod = np.where(lrm[1:] & lrm[:-1], np.abs(lr[1:]) * np.abs(lr[:-1]), 0.0).sum(axis=0)
    bv = (math.pi / 2.0) * prod
    jv = np.maximum(rv - bv, 0.0)
    out["F_jump_ratio_20"] = np.where((nlr >= 15) & (rv > 1e-18), jv / np.maximum(rv, 1e-30), np.nan)

    diag = {"b3_high_n": high_n, "b3_low_n": low_n, "b3_valid": valid_b3}
    return out, diag


def build_monthly(end_date: str = END_DATE, save: bool = True) -> tuple[pd.DataFrame, dict]:
    """Build causal month-end frontier factor panel for 2020-01..2026-11."""
    t0 = time.time()
    daily = _load_daily_arrays(end_date)
    dates = daily["dates"]
    codes = daily["codes"]
    month_ends = daily["month_ends"]
    N = len(codes)
    # all month-end labels and sample month positions
    sample_months = [(mi, lab, dt) for mi, (lab, idx, dt) in enumerate(month_ends)
                     if (lab >= "2020-01") and (lab <= SAMPLE_END)]
    sample_months = [x for x in sample_months if x[2] <= end_date]
    if not sample_months:
        raise ValueError("no sample months")
    M = len(sample_months)
    factor = np.full((M, N, len(FACTOR_NAMES)), np.nan, dtype=np.float64)

    # C5: monthly residual returns for all month-ends; momentum uses prior 11 months.
    monthly_resid, _ = _month_residual_returns(daily)

    b3_diag = {"valid_counts": [], "high_counts": [], "low_counts": [], "dates": []}
    for mi, (mi_all, lab, dt) in enumerate(sample_months):
        idx = month_ends[mi_all][1]
        if idx < 99:
            continue
        sl = slice(idx - 99, idx + 1)
        win_on = daily["on"][sl].astype(np.float64)
        win_id = daily["id"][sl].astype(np.float64)
        win_cc = daily["cc"][sl].astype(np.float64)
        win_vol = daily["vol"][sl].astype(np.float64)
        win_close = daily["close"][sl].astype(np.float64)
        vals, diag = _month_slice_factors(
            win_on, win_id, win_cc, win_vol, win_close,
            daily["on_m"][sl], daily["id_m"][sl], daily["cc_m"][sl],
        )
        for j, name in enumerate(FACTOR_NAMES):
            if name == "F_residual_momentum_12_1":
                if mi_all >= 11:
                    block = monthly_resid[mi_all - 11:mi_all]
                    ok = np.isfinite(block).all(axis=0)
                    factor[mi, :, j] = np.where(ok, block.sum(axis=0), np.nan)
                continue
            factor[mi, :, j] = vals[name]
        b3_diag["valid_counts"].append(int(diag["b3_valid"].sum()))
        b3_diag["high_counts"].append(int(diag["b3_high_n"].sum()))
        b3_diag["low_counts"].append(int(diag["b3_low_n"].sum()))
        b3_diag["dates"].append(dt)

    # Long frame: only keep rows with at least one finite factor; all codes otherwise.
    any_fin = np.isfinite(factor).any(axis=2)
    recs = {"date": [], "code": []}
    for name in FACTOR_NAMES:
        recs[name] = []
    for mi, (_mia, lab, dt) in enumerate(sample_months):
        keep = any_fin[mi]
        if not keep.any():
            continue
        recs["date"].extend([dt] * int(keep.sum()))
        recs["code"].extend(np.asarray(codes, dtype=object)[keep].tolist())
        for j, name in enumerate(FACTOR_NAMES):
            recs[name].extend(factor[mi, keep, j].tolist())
    frame = pd.DataFrame(recs)
    frame = frame.sort_values(["date", "code"]).reset_index(drop=True)
    meta = {
        "schema": "frontier_factor_panel_v1",
        "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "protocol": PROTOCOL,
        "source_bars": str(BARS),
        "source_start": START_DATE,
        "source_end": end_date,
        "sample_start": "2020-01",
        "sample_end": sample_months[-1][1],
        "n_months": M,
        "n_codes": N,
        "n_rows": int(len(frame)),
        "factors": FACTOR_NAMES,
        "valid_daily_rule": "tradestatus=1, isST=0, OHLC/preclose>0, volume>0; no winsorization",
        "market_proxy": "equal-weight valid A-share non-ST mean; >=500 valid stocks per day",
        "month_end_dates": [dt for _mi, _lab, dt in sample_months],
        "residual_momentum": {
            "monthly_residual_first_available": next(
                (month_ends[i][2] for i in range(len(month_ends))
                 if np.isfinite(monthly_resid[i]).any()), None),
            "rule": "monthly residual from trailing 252-day market model (min 150 obs); factor sums prior 11 monthly residuals (skip latest month)",
        },
        "b3_high_volume_diag": {
            "valid_stock_months": int(sum(b3_diag["valid_counts"])),
            "total_stock_months": int(M * N),
            "min_valid_per_month": int(min(b3_diag["valid_counts"])) if b3_diag["valid_counts"] else None,
            "max_valid_per_month": int(max(b3_diag["valid_counts"])) if b3_diag["valid_counts"] else None,
        },
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    if save:
        FRONTIER_DIR.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(FRONTIER_MONTHLY, index=False)
        _write_json(FRONTIER_MANIFEST, meta)
    return frame, meta


def load_or_build_monthly(force: bool = False) -> tuple[pd.DataFrame, dict]:
    if FRONTIER_MONTHLY.exists() and FRONTIER_MANIFEST.exists() and not force:
        frame = pd.read_parquet(FRONTIER_MONTHLY)
        meta = json.loads(FRONTIER_MANIFEST.read_text(encoding="utf-8"))
        return frame, meta
    return build_monthly(END_DATE, save=True)


# ---------------------------------------------------------------------------
# audit helpers
# ---------------------------------------------------------------------------

def _load_repair_panel() -> pd.DataFrame:
    old = v4.FLOAT_MCAP
    v4.FLOAT_MCAP = REPAIR_FLOAT
    try:
        out = v4._load_monthly(panel=TARGET_PANEL)
    finally:
        v4.FLOAT_MCAP = old
    d = out[0]
    d = d[(d["date"] >= SAMPLE_START) & (d["date"] <= SAMPLE_END)].copy()
    d["date"] = d["date"].astype(str)
    d["code"] = d["code"].astype(str)
    return d.sort_values(["date", "code"]).reset_index(drop=True)


def _top30_controls() -> tuple[pd.DataFrame, list[str]]:
    path = REPORTS / "all_factor_audit_repair_ic.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    a = pd.read_csv(path)
    a["is_existing32"] = a["is_existing32"].astype(bool)
    pool = a[~a["is_existing32"]].copy()
    pool["abs_incremental_ic"] = pd.to_numeric(pool["incremental_ic_full"], errors="coerce").abs()
    top = pool.sort_values(["abs_incremental_ic", "incremental_t"],
                           ascending=[False, False]).head(30).reset_index(drop=True)
    return top, top["factor"].tolist()


def _load_named_factors(d: pd.DataFrame, names: list[str]) -> np.ndarray:
    """Load named factors from the frozen 691 pool in d row order."""
    keys = pd.MultiIndex.from_frame(d[["date", "code"]])
    remaining = list(dict.fromkeys(names))
    found: dict[str, np.ndarray] = {}
    for batch in audit._batches():
        need = [n for n in remaining if n in batch["cols"]]
        if not need:
            continue
        arr, cols = audit._fetch_batch(d, batch, keys)
        for n in need:
            found[n] = arr[:, cols.index(n)]
        remaining = [n for n in remaining if n not in need]
        if not remaining:
            break
    if remaining:
        raise KeyError(f"factors not found in 691 pool: {remaining[:10]}")
    return np.column_stack([found[n] for n in names]).astype(float)


def _projection(d: pd.DataFrame, months: list[dict], extra: np.ndarray | None = None) -> list[dict]:
    """Cross-sectional rank controls and per-month projection matrices."""
    x = d[list(v4.FACTORS) + ["float_mcap"]].to_numpy(dtype=float).copy()
    if extra is not None:
        x = np.column_stack([x, np.asarray(extra, dtype=float)])
    x[~np.isfinite(x)] = np.nan
    out = []
    for m in months:
        rows = m["idx"]
        xr = pd.DataFrame(x[rows]).rank(pct=True, method="average").fillna(0.5).to_numpy(dtype=float)
        sd = xr.std(axis=0, ddof=1)
        xs = (xr - xr.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
        q, _ = np.linalg.qr(np.column_stack([np.ones(len(rows)), xr]), mode="reduced")
        yr = pd.Series(m["y"]).rank(pct=True, method="average").to_numpy(dtype=float)
        out.append({"date": m["date"], "rows": rows, "Q": q, "yr": yr, "Xs": xs})
    return out


def _incremental_ic(arr: np.ndarray, months: list[dict], proj: list[dict],
                    names: list[str]) -> dict[str, dict]:
    vals: dict[str, list[float]] = {n: [] for n in names}
    for pm in proj:
        y = arr[pm["rows"]]
        yr = pd.DataFrame(y).rank(pct=True, method="average").fillna(0.5).to_numpy(dtype=float)
        a = pm["Q"]
        yres = yr - a @ (a.T @ yr)
        y_yres = pm["yr"] - a @ (a.T @ pm["yr"])
        sd_y = float(np.std(y_yres, ddof=1))
        if sd_y <= 0 or len(y) < 2:
            continue
        sd_r = np.std(yres, axis=0, ddof=1)
        ok = sd_r > 0
        ic = np.full(len(names), np.nan, dtype=float)
        if ok.any():
            ic[ok] = ((yres[:, ok] - yres[:, ok].mean(axis=0)) * (y_yres - y_yres.mean())[:, None]).sum(axis=0) / (
                (len(y) - 1) * sd_r[ok] * sd_y)
        for j, n in enumerate(names):
            if np.isfinite(ic[j]):
                vals[n].append(float(ic[j]))
    out = {}
    for n in names:
        a = np.asarray(vals[n], dtype=float)
        if len(a) == 0:
            out[n] = {"mean_ic": None, "t": None, "n": 0}
        else:
            sd = float(np.std(a, ddof=1)) if len(a) > 1 else np.nan
            out[n] = {"mean_ic": round(float(a.mean()), 6), "n": int(len(a)),
                      "t": round(float(a.mean() / sd * np.sqrt(len(a))), 3)
                      if np.isfinite(sd) and sd > 0 else None}
    return out


def _mean_abs_corr32(arr: np.ndarray, months: list[dict], proj: list[dict],
                     names: list[str]) -> dict[str, float | None]:
    vals: dict[str, list[float]] = {n: [] for n in names}
    for pm in proj:
        y = arr[pm["rows"]]
        yr = pd.DataFrame(y).rank(pct=True, method="average").fillna(0.5).to_numpy(dtype=float)
        sd = yr.std(axis=0, ddof=1)
        ok = sd > 0
        if not ok.any():
            continue
        ys = (yr[:, ok] - yr[:, ok].mean(axis=0)) / sd[ok]
        xs = pm["Xs"][:, :len(v4.FACTORS)]
        c = np.abs((ys.T @ xs) / max(1, len(y) - 1))
        for jj, j in enumerate(np.flatnonzero(ok)):
            vals[names[j]].append(float(c[jj].mean()))
    return {n: (round(float(np.mean(v)), 4) if v else None) for n, v in vals.items()}


def _novelty_scan(d: pd.DataFrame, months: list[dict], names: list[str]) -> dict[str, dict]:
    """Correlate candidate columns with all 691 frozen factors, month by month."""
    keys = pd.MultiIndex.from_frame(d[["date", "code"]])
    batches = audit._batches()
    all_existing = [c for b in batches for c in b["cols"]]
    source = {c: b["source"] for b in batches for c in b["cols"]}
    if len(all_existing) != 691 or len(set(all_existing)) != 691:
        raise ValueError(f"expected 691 unique existing factors, got {len(all_existing)}")
    new_arr = d[names].to_numpy(dtype=float)
    prep = []
    for m in months:
        rows = m["idx"]
        y = new_arr[rows]
        yr = pd.DataFrame(y).rank(pct=True, method="average").fillna(0.5).to_numpy(dtype=float)
        sd = yr.std(axis=0, ddof=1)
        # Match the IC coverage rule: correlations are undefined/meaningless in
        # months where a factor is present for only a handful of stocks.  Without
        # this guard a one-observation month can produce a spurious |corr|=1.
        finite = np.isfinite(y).sum(axis=0)
        ok = (sd > 0) & (finite >= np.maximum(MIN_N, int(0.5 * len(rows))))
        ys = np.zeros_like(yr)
        if ok.any():
            ys[:, ok] = (yr[:, ok] - yr[:, ok].mean(axis=0)) / sd[ok]
        prep.append((rows, ys, ok))
    pos = {n: i for i, n in enumerate(all_existing)}
    e_n, k = len(all_existing), len(names)
    pair_sum = np.zeros((e_n, k), dtype=float)
    pair_count = np.zeros((e_n, k), dtype=np.int32)
    pair_max = np.zeros((e_n, k), dtype=float)
    gt85 = np.zeros((e_n, k), dtype=np.int32)
    gt95 = np.zeros((e_n, k), dtype=np.int32)
    for batch in batches:
        arr, cols = audit._fetch_batch(d, batch, keys)
        eidx = np.asarray([pos[c] for c in cols], dtype=np.int32)
        for mi, m in enumerate(months):
            rows, ys, ok_y = prep[mi]
            if not ok_y.any():
                continue
            x = arr[rows]
            xr = pd.DataFrame(x).rank(pct=True, method="average").fillna(0.5).to_numpy(dtype=float)
            sd = xr.std(axis=0, ddof=1)
            ok_x = sd > 0
            if not ok_x.any():
                continue
            xs = (xr[:, ok_x] - xr[:, ok_x].mean(axis=0)) / sd[ok_x]
            c = np.abs((ys[:, ok_y].T @ xs) / max(1, len(rows) - 1))
            for jj, col_i in enumerate(np.flatnonzero(ok_x)):
                row = eidx[col_i]
                vals = c[:, jj]
                pair_sum[row, ok_y] += vals
                pair_count[row, ok_y] += 1
                pair_max[row, ok_y] = np.maximum(pair_max[row, ok_y], vals)
                gt85[row, ok_y] += (vals > 0.85)
                gt95[row, ok_y] += (vals > 0.95)
    out = {}
    for j, name in enumerate(names):
        pairs = []
        for i, ex in enumerate(all_existing):
            cnt = int(pair_count[i, j])
            if cnt <= 0:
                continue
            pairs.append({
                "existing_factor": ex,
                "existing_source": source[ex],
                "mean_abs_corr": round(float(pair_sum[i, j] / cnt), 5),
                "max_abs_corr": round(float(pair_max[i, j]), 5),
                "n_months": cnt,
                "gt085_months": int(gt85[i, j]),
                "gt095_months": int(gt95[i, j]),
            })
        pairs.sort(key=lambda r: (-r["mean_abs_corr"], r["existing_factor"]))
        total_cnt = int(pair_count[:, j].sum())
        max_mean = pairs[0] if pairs else None
        max_single = max((p["max_abs_corr"] for p in pairs), default=None)
        summary = {
            "max_factor_mean_abs_corr_691": max_mean["mean_abs_corr"] if max_mean else None,
            "max_factor_mean_abs_corr_691_name": max_mean["existing_factor"] if max_mean else None,
            "max_single_month_abs_corr_691": max_single,
            "mean_abs_corr_all691": round(float(pair_sum[:, j].sum() / total_cnt), 5) if total_cnt else None,
            "monthly_pairs_gt_085": int(gt85[:, j].sum()),
            "monthly_pairs_gt_095": int(gt95[:, j].sum()),
            "n_existing_factors": len(pairs),
            "n_pair_months": total_cnt,
            "novelty_pass": bool(max_mean is not None and max_mean["mean_abs_corr"] <= 0.85
                                 and max_single is not None and max_single <= 0.98),
            "top5": pairs[:5],
        }
        out[name] = {"summary": summary, "pairs": pairs}
    return out


def _pairwise_corr(d: pd.DataFrame, months: list[dict], names: list[str]) -> pd.DataFrame:
    arr = d[names].to_numpy(dtype=float)
    k = len(names)
    sum_abs = np.zeros((k, k), dtype=float)
    count = np.zeros((k, k), dtype=np.int32)
    for m in months:
        y = arr[m["idx"]]
        yr = pd.DataFrame(y).rank(pct=True, method="average").fillna(0.5).to_numpy(dtype=float)
        sd = yr.std(axis=0, ddof=1)
        ok = sd > 0
        if ok.sum() < 2:
            continue
        ys = (yr[:, ok] - yr[:, ok].mean(axis=0)) / sd[ok]
        c = np.abs((ys.T @ ys) / max(1, len(y) - 1))
        idx = np.flatnonzero(ok)
        sum_abs[np.ix_(idx, idx)] += c
        count[np.ix_(idx, idx)] += 1
    mean = np.divide(sum_abs, count, out=np.full_like(sum_abs, np.nan), where=count > 0)
    rows = []
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if i < j:
                rows.append({"factor_a": a, "factor_b": b, "mean_abs_corr": round(float(mean[i, j]), 5),
                             "n_months": int(count[i, j])})
    return pd.DataFrame(rows)


def build_composite(d: pd.DataFrame, names: list[str], signs: dict[str, int],
                    min_cols: int) -> pd.Series:
    """Equal-weight oriented rank composite; missing factors neutral 0.5."""
    out = pd.Series(np.nan, index=d.index, dtype=float)
    finite = d[names].notna().sum(axis=1).to_numpy()
    for idx in d.groupby("date", sort=False).indices.values():
        sub = d.loc[idx, names].apply(pd.to_numeric, errors="coerce")
        ranks = sub.rank(pct=True, method="average")
        total = np.zeros(len(idx), dtype=float)
        for n in names:
            r = ranks[n].to_numpy(dtype=float)
            if signs[n] < 0:
                r = 1.0 - r
            total += np.where(np.isfinite(r), r, 0.5)
        out.loc[idx] = np.where(finite[idx] >= min_cols, total / len(names), np.nan)
    return out


def _eval_columns(d: pd.DataFrame, columns: list[str], expected: dict[str, int],
                  months: list[dict], proj_base: list[dict], proj_ext: list[dict],
                  novelty: dict[str, dict] | None = None) -> tuple[list[dict], pd.DataFrame]:
    arr = d[columns].to_numpy(dtype=float)
    ic_df = pd.DataFrame(audit._monthly_ic_batch(arr, months, columns))
    stats = audit._period_stats(ic_df, columns)
    cov = audit._coverage(arr, d["date"].to_numpy(), columns)
    inc_base = _incremental_ic(arr, months, proj_base, columns)
    inc_ext = _incremental_ic(arr, months, proj_ext, columns)
    corr32 = _mean_abs_corr32(arr, months, proj_base, columns)
    meta = {m["name"]: m for m in FACTOR_META}
    nov = novelty or {}
    records = []
    for i, name in enumerate(columns):
        f = stats["full"].get(name, {})
        e = stats["early_2020_2022"].get(name, {})
        l = stats["late_2023_2026"].get(name, {})
        mean_ic = float(f.get("mean_ic")) if f.get("mean_ic") is not None else None
        t_full = float(f.get("t")) if f.get("t") is not None else None
        p_full = float(f.get("p")) if f.get("p") is not None else None
        q_full = float(f.get("q")) if f.get("q") is not None else None
        block_p = float(f.get("block_p")) if f.get("block_p") is not None else None
        pos_rate = float(f.get("positive_rate")) if f.get("positive_rate") is not None else None
        early = float(e.get("mean_ic")) if e.get("mean_ic") is not None else None
        late = float(l.get("mean_ic")) if l.get("mean_ic") is not None else None
        same_sign = bool(early is not None and late is not None and early * late > 0)
        sgn = int(expected.get(name, 0))
        if pos_rate is None:
            sign_rate = None
        elif sgn < 0:
            sign_rate = 1.0 - pos_rate
        elif sgn > 0:
            sign_rate = pos_rate
        else:
            sign_rate = pos_rate if (mean_ic is not None and mean_ic >= 0) else 1.0 - pos_rate
        sign_confirmed = bool(sgn != 0 and mean_ic is not None and mean_ic * sgn > 0)
        c_full = cov["full"].get(name)
        g1 = bool(
            c_full is not None and c_full >= 0.80
            and mean_ic is not None and abs(mean_ic) >= 0.01
            and t_full is not None and abs(t_full) >= 2.0
            and q_full is not None and q_full <= 0.10
            and block_p is not None and block_p <= 0.10
            and sign_rate is not None and sign_rate >= 0.55
            and same_sign
        )
        ib, ie = inc_base[name], inc_ext[name]
        ori_base = (ib["mean_ic"] * sgn) if (sgn != 0 and ib["mean_ic"] is not None) else None
        ori_base_t = (ib["t"] * sgn) if (sgn != 0 and ib["t"] is not None) else None
        ori_ext = (ie["mean_ic"] * sgn) if (sgn != 0 and ie["mean_ic"] is not None) else None
        ori_ext_t = (ie["t"] * sgn) if (sgn != 0 and ie["t"] is not None) else None
        g2a = bool(sgn != 0 and ori_base is not None and ori_base > 0 and ori_base_t is not None
                   and ori_base_t >= 2.0 and corr32[name] is not None and corr32[name] <= 0.85)
        g2b = bool(sgn != 0 and ori_ext is not None and ori_ext > 0 and ori_ext_t is not None
                   and ori_ext_t >= 2.0)
        ns = nov.get(name, {}).get("summary", {}) if nov else {}
        novelty_pass = bool(ns.get("novelty_pass", False))
        a = bool(g1 and sign_confirmed and g2a and g2b and novelty_pass)
        b = bool(g1 and sign_confirmed and g2a and not a)
        c = bool(g1 and not a and not b)
        rating = "A" if a else ("B" if b else ("C" if c else "D"))
        g3p = bool((f.get("n") or 0) >= 60 and same_sign)
        mm = meta.get(name, {})
        records.append({
            "factor": name,
            "group": mm.get("group", "composite" if name.startswith("F_") else ""),
            "label": mm.get("label", name),
            "literature": mm.get("literature", ""),
            "formula": mm.get("formula", ""),
            "expected_sign": sgn,
            "coverage_full": c_full,
            "coverage_early": cov["early_2020_2022"].get(name),
            "coverage_late": cov["late_2023_2026"].get(name),
            "n_full": int(f.get("n") or 0),
            "mean_ic_full": round(mean_ic, 6) if mean_ic is not None else None,
            "t_full": round(t_full, 3) if t_full is not None else None,
            "p_full": p_full,
            "q_full": q_full,
            "block_p_full": block_p,
            "positive_rate_full_raw": pos_rate,
            "sign_consistent_rate": round(sign_rate, 4) if sign_rate is not None else None,
            "mean_ic_early": round(early, 6) if early is not None else None,
            "mean_ic_late": round(late, 6) if late is not None else None,
            "early_late_same_sign": same_sign,
            "sign_confirmed": sign_confirmed,
            "mean_abs_corr_existing32": corr32[name],
            "incremental_ic_full": ib["mean_ic"],
            "incremental_t": ib["t"],
            "incremental_n": ib["n"],
            "incremental_ext_ic_full": ie["mean_ic"],
            "incremental_ext_t": ie["t"],
            "incremental_ext_n": ie["n"],
            "oriented_incremental_ic_full": round(ori_base, 6) if ori_base is not None else None,
            "oriented_incremental_t": round(ori_base_t, 3) if ori_base_t is not None else None,
            "oriented_incremental_ext_ic_full": round(ori_ext, 6) if ori_ext is not None else None,
            "oriented_incremental_ext_t": round(ori_ext_t, 3) if ori_ext_t is not None else None,
            "max_factor_mean_abs_corr_691": ns.get("max_factor_mean_abs_corr_691"),
            "max_factor_mean_abs_corr_691_name": ns.get("max_factor_mean_abs_corr_691_name"),
            "max_single_month_abs_corr_691": ns.get("max_single_month_abs_corr_691"),
            "mean_abs_corr_all691": ns.get("mean_abs_corr_all691"),
            "monthly_pairs_gt_085": ns.get("monthly_pairs_gt_085"),
            "monthly_pairs_gt_095": ns.get("monthly_pairs_gt_095"),
            "novelty_pass": novelty_pass,
            "g1_pass": g1,
            "g2a_pass": g2a,
            "g2b_pass": g2b,
            "g3_partial": g3p,
            "g3_full": False,
            "rating": rating,
            "evidence_level": "L2_independent_incremental" if a else (
                "L2a_baseline_incremental" if b else ("L1_factor_ic" if c else "none")),
            "promotion_ready": False,
            "gates": {"G0_study_level": True, "G1": g1, "G2a": g2a, "G2b": g2b,
                      "novelty": novelty_pass, "G3_partial": g3p, "G3_full": False},
            "top5_existing_matches": ns.get("top5", []),
        })
    return records, ic_df


def _truncation_check(full_panel: pd.DataFrame) -> dict:
    """Rebuild through 2023-06-30 and compare earlier factor values."""
    trunc, _meta = build_monthly(TRUNCATION_DATE, save=False)
    cols = ["date", "code", *FACTOR_NAMES]
    a = full_panel[full_panel["date"] <= TRUNCATION_DATE][cols].copy()
    b = trunc[cols].copy()
    m = a.merge(b, on=["date", "code"], how="outer", suffixes=("_full", "_trunc"), indicator=True)
    common = m[m["_merge"] == "both"]
    only_full = m[m["_merge"] == "left_only"]
    only_trunc = m[m["_merge"] == "right_only"]
    max_diff = 0.0
    nan_mismatch = 0
    for c in FACTOR_NAMES:
        x = common[f"{c}_full"].to_numpy(dtype=float)
        y = common[f"{c}_trunc"].to_numpy(dtype=float)
        nan_mismatch += int((np.isnan(x) != np.isnan(y)).sum())
        both = np.isfinite(x) & np.isfinite(y)
        if both.any():
            max_diff = max(max_diff, float(np.max(np.abs(x[both] - y[both]))))
    ok = bool(max_diff <= 1e-8 and nan_mismatch == 0 and len(only_full) == 0 and len(only_trunc) == 0)
    out = {
        "cutoff": TRUNCATION_DATE,
        "full_rows_through_cutoff": int(len(a)),
        "truncated_rows": int(len(b)),
        "common_rows": int(len(common)),
        "only_full_rows": int(len(only_full)),
        "only_truncated_rows": int(len(only_trunc)),
        "max_abs_diff": max_diff,
        "nan_mismatch": nan_mismatch,
        "allclose_1e-8": ok,
        "method": "rebuild daily arrays and monthly panel using only dates <= cutoff; compare all 17 factors on all common rows",
    }
    if not ok:
        raise RuntimeError(f"truncation recompute mismatch: {out}")
    return out


def _novelty_csv(nov: dict[str, dict], names: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    all_rows, top_rows = [], []
    for n in names:
        pairs = nov[n]["pairs"]
        for p in pairs:
            all_rows.append({"factor": n, **p})
        for rank, p in enumerate(pairs[:5], start=1):
            top_rows.append({"factor": n, "rank": rank, **p})
    return pd.DataFrame(all_rows), pd.DataFrame(top_rows)


def run_audit(force: bool = False) -> int:
    t0 = time.time()
    frame, meta = load_or_build_monthly(force=force)
    d = _load_repair_panel()
    if set(frame["date"].unique()) != set(d["date"].unique()):
        raise ValueError("frontier month-end dates do not match repair panel dates")
    before = len(d)
    d = d.merge(frame[["date", "code", *FACTOR_NAMES]], on=["date", "code"],
                how="left", validate="one_to_one")
    if len(d) != before:
        raise ValueError("frontier merge changed row count")
    months = audit._months(d)
    print(f"[frontier-audit] rows={len(d)} months={len(months)} matched_any={d[FACTOR_NAMES].notna().any(axis=1).mean():.3f} "
          f"elapsed={time.time() - t0:.1f}s", flush=True)

    d["F_all"] = build_composite(d, NONZERO_NAMES, EXPECTED_SIGN, 8)
    top30, top30_names = _top30_controls()
    extra30 = _load_named_factors(d, top30_names)
    proj_base = _projection(d, months)
    proj_ext = _projection(d, months, extra=extra30)
    print(f"[frontier-audit] controls loaded top30={len(top30_names)} projections={time.time() - t0:.1f}s", flush=True)

    nov = _novelty_scan(d, months, [*FACTOR_NAMES, "F_all"])
    print(f"[frontier-audit] novelty scan elapsed={time.time() - t0:.1f}s", flush=True)
    nov_map = {n: {"summary": nov[n]["summary"]} for n in [*FACTOR_NAMES, "F_all"]}
    rec17, ic17 = _eval_columns(d, FACTOR_NAMES, EXPECTED_SIGN, months, proj_base, proj_ext, nov_map)
    rec_all, ic_all = _eval_columns(d, ["F_all"], {"F_all": 1}, months, proj_base, proj_ext, nov_map)
    passed = [r["factor"] for r in rec17 if r["rating"] == "A"]
    f_passed = {"constructed": False, "names": passed, "n_factors": len(passed),
                "reason": "fewer than 3 A-rated factors" if len(passed) < 3 else ""}
    ic_parts = [ic17.assign(kind="factor")]
    nov_fp = None
    if len(passed) >= 3:
        d["F_passed"] = build_composite(d, passed, EXPECTED_SIGN, 3)
        nov_fp = _novelty_scan(d, months, ["F_passed"])
        rec_fp, ic_fp = _eval_columns(d, ["F_passed"], {"F_passed": 1}, months,
                                      proj_base, proj_ext, {"F_passed": {"summary": nov_fp["F_passed"]["summary"]}})
        f_passed.update({"constructed": True, "record": rec_fp[0],
                         "novelty": nov_fp["F_passed"]["summary"],
                         "note": "in-sample selected composite from A-rated factors; exploratory only"})
        ic_parts.append(ic_fp.assign(kind="composite"))
    else:
        f_passed["note"] = "not constructed; no composite portfolio account"
    ic_parts.append(ic_all.assign(kind="composite"))
    monthly_ic = pd.concat(ic_parts, ignore_index=True)
    for col in ["date", "factor", "ic", "n", "kind"]:
        if col not in monthly_ic:
            monthly_ic[col] = np.nan
    monthly_ic = monthly_ic[["kind", "factor", "date", "ic", "n"]]

    trunc = _truncation_check(frame)
    print(f"[frontier-audit] truncation ok={trunc['allclose_1e-8']} max_diff={trunc['max_abs_diff']:.2e} "
          f"elapsed={time.time() - t0:.1f}s", flush=True)

    pair = _pairwise_corr(d, months, list(FACTOR_NAMES))
    corr691, topmatches = _novelty_csv(nov, list(FACTOR_NAMES))
    corr_summary = pd.DataFrame([
        {"factor": r["factor"],
         "max_factor_mean_abs_corr_691": r["max_factor_mean_abs_corr_691"],
         "max_factor_mean_abs_corr_691_name": r["max_factor_mean_abs_corr_691_name"],
         "max_single_month_abs_corr_691": r["max_single_month_abs_corr_691"],
         "mean_abs_corr_all691": r["mean_abs_corr_all691"],
         "monthly_pairs_gt_085": r["monthly_pairs_gt_085"],
         "monthly_pairs_gt_095": r["monthly_pairs_gt_095"],
         "mean_abs_corr_existing32": r["mean_abs_corr_existing32"],
         "novelty_pass": r["novelty_pass"]}
        for r in rec17
    ])
    audit_df = pd.DataFrame(rec17)
    audit_df.to_csv(OUT_AUDIT, index=False, encoding="utf-8-sig", lineterminator="\n")
    monthly_ic.to_csv(OUT_IC, index=False, encoding="utf-8-sig", lineterminator="\n")
    pair.to_csv(OUT_PAIR_CORR, index=False, encoding="utf-8-sig", lineterminator="\n")
    corr_summary.to_csv(OUT_CORR, index=False, encoding="utf-8-sig", lineterminator="\n")
    topmatches.to_csv(OUT_MATCHES, index=False, encoding="utf-8-sig", lineterminator="\n")
    corr691.to_csv(OUT_CORR_691, index=False, encoding="utf-8-sig", lineterminator="\n")

    rating_counts = {k: sum(1 for r in rec17 if r["rating"] == k) for k in ("A", "B", "C", "D")}
    pair_sig = pair[pair["mean_abs_corr"] >= 0.80] if len(pair) else pair
    summary = {
        "n_factors": len(rec17),
        "rating_counts": rating_counts,
        "A_factors": [r["factor"] for r in rec17 if r["rating"] == "A"],
        "B_factors": [r["factor"] for r in rec17 if r["rating"] == "B"],
        "C_factors": [r["factor"] for r in rec17 if r["rating"] == "C"],
        "D_factors": [r["factor"] for r in rec17 if r["rating"] == "D"],
        "sign_confirmed_count": sum(1 for r in rec17 if r["sign_confirmed"]),
        "novelty_pass_count": sum(1 for r in rec17 if r["novelty_pass"]),
        "g1_pass_count": sum(1 for r in rec17 if r["g1_pass"]),
        "g2a_pass_count": sum(1 for r in rec17 if r["g2a_pass"]),
        "g2b_pass_count": sum(1 for r in rec17 if r["g2b_pass"]),
        "f_all": {"rating": rec_all[0]["rating"], "record": rec_all[0]},
        "f_passed": f_passed,
        "pairwise_pairs_ge_080": int(len(pair_sig)),
        "pairwise_mean_abs_corr": round(float(pair["mean_abs_corr"].mean()), 4) if len(pair) else None,
        "pairwise_max_abs_corr": round(float(pair["mean_abs_corr"].max()), 4) if len(pair) else None,
        "dominant_corr_pair": pair.sort_values("mean_abs_corr", ascending=False).head(1).to_dict("records")
        if len(pair) else [],
        "whitelist_active": [],
        "promotion_ready": False,
        "G3_full": False,
    }
    controls = {
        "baseline": list(v4.FACTORS) + ["float_mcap"],
        "baseline_note": "existing 32 fullA_v2 factors + size; used for G2a and existing32 correlation",
        "top30_selected_from": "reports/all_factor_audit_repair_ic.csv; non-existing32 factors ranked by |incremental_ic_full|; fixed before frontier factors were computed",
        "top30": top30[["factor", "source", "incremental_ic_full", "incremental_t"]].to_dict("records"),
        "extended": list(v4.FACTORS) + ["float_mcap"] + top30_names,
        "extended_note": "existing 32 + size + 30 prior high-incremental factors; used for G2b",
    }
    data_quality = {
        "n_eligible_rows": int(len(d)),
        "n_months": int(len(months)),
        "sample_start": str(d["date"].min()),
        "sample_end": str(d["date"].max()),
        "matched_any_factor_share": round(float(d[FACTOR_NAMES].notna().any(axis=1).mean()), 4),
        "truncation": trunc,
        "panel_meta": meta,
        "b3_high_volume": meta.get("b3_high_volume_diag"),
        "residual_momentum_first_available": meta.get("residual_momentum", {}).get("monthly_residual_first_available"),
        "factor_count_unchanged": 691,
        "strategy_count_unchanged": 50,
        "frontier_layer_separate": True,
    }
    study = {
        "schema": "frontier_factor_study_v1",
        "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "protocol": PROTOCOL,
        "scope": "separate frontier factor research layer; does not change frozen 691-factor audit, 50-strategy scorecard, v6, whitelist or promotion",
        "data_version": "fullA_repair_v1 monthly panel + daily_bars 2019-01-02..2026-11-30",
        "n_factors": len(rec17),
        "factor_meta": FACTOR_META,
        "controls": controls,
        "data_quality": data_quality,
        "rating_rubric": {
            "G1": "coverage>=0.80, |IC|>=0.01, |t|>=2, BH q<=0.10, block p<=0.10, sign-consistent rate>=0.55, early/late same sign (BH across 17 factors)",
            "G2a": "oriented incremental IC vs existing32+size >0, t>=2, mean |corr with existing32|<=0.85",
            "G2b": "oriented incremental IC vs existing32+size+top30 prior incremental factors >0, t>=2",
            "novelty": "max over 691 existing factors of mean |monthly rank corr|<=0.85 and max single-month |corr|<=0.98",
            "A": "G1 + sign_confirmed + G2a + G2b + novelty; research candidate only",
            "B": "G1 + sign_confirmed + G2a but not A",
            "C": "G1 but not A/B (including zero expected sign or failed independence)",
            "D": "fails G1",
            "S": 0, "G3_full": False, "promotion_ready": False,
        },
        "summary": summary,
        "factor_scorecard": rec17,
        "f_all": {
            "definition": "equal-weight oriented pct rank of 13 non-zero expected-sign factors; min 8 finite, missing neutral 0.5; no estimated weights",
            "names": NONZERO_NAMES,
            "expected_sign": 1,
            "record": rec_all[0],
            "monthly_ic_rows": int(len(ic_all)),
        },
        "f_passed": f_passed,
        "novelty": {
            "summary_by_factor": {n: nov[n]["summary"] for n in [*FACTOR_NAMES, "F_all"]},
            "f_passed": (nov_fp["F_passed"]["summary"] if nov_fp is not None else None),
            "note": "mean |rank corr| across 83 months with each existing factor; >=0.85 and >=0.95 monthly-pair counts are diagnostics",
        },
        "pairwise_corr": pair.to_dict("records"),
        "caveats": [
            "daily-close research only; no minute execution/capacity, no P4, no promotion",
            "equal-weight non-ST A-share market proxy, not cap-weighted or a multi-factor model",
            "daily BNS jump ratio is a coarse proxy and cannot identify intraday jumps",
            "residual momentum is unavailable before 2020-07 because daily bars start 2019-01; coverage is reported, not patched",
            "top30 controls are selected from the same 2020-2026 audit sample; they are a stricter sensitivity control, not an independent OOS control",
            "fwd_20 labels overlap; 83 monthly ICs are not 83 independent observations; BH only adjusts within the 17-factor frontier family",
            "factor layer tests do not include costs/limits/T+1; portfolio tests are daily-close approximation with 48 months",
            "2023-2026 has been observed across prior research rounds; 2027 remains the only reserved clean OOS",
            "novelty scanned against all 691 factors; no full 691x691 pairwise dedup was performed",
        ],
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    _write_json(OUT_JSON, study)
    print(f"[frontier-audit] A={rating_counts['A']} B={rating_counts['B']} C={rating_counts['C']} D={rating_counts['D']} "
          f"F_all={rec_all[0]['rating']} elapsed={time.time() - t0:.1f}s", flush=True)
    return 0


# ---------------------------------------------------------------------------
# portfolio stage
# ---------------------------------------------------------------------------

def _v6_selected_profile(se, profile: str) -> dict[str, list[dict]]:
    sel = pd.read_csv(se.V6_REPAIRED_SELECTIONS)
    m = sel[(sel["cycle"] == "monthly") & (sel["profile"] == profile)].sort_values("signal_date")
    out = {}
    for r in m.itertuples():
        out[str(r.signal_date)] = json.loads(r.selected)
    return out


def _build_frontier_selections(d: pd.DataFrame, signal_dates: list[str],
                               selected_map: dict[str, list[dict]], weight: float,
                               profile: str, pure: bool = False,
                               factor_col: str = "F_all") -> pd.DataFrame:
    from . import hybrid_enhance as hy
    pcfg = PROFILES[profile]
    rows = []
    for sig in signal_dates:
        day = d[d["date"] == sig].copy().reset_index(drop=True)
        if pure:
            score = hy._rank01(day[factor_col]).to_numpy(dtype=float)
            day["tilt_score"] = score
        else:
            v6s = hy._v6_score(day, selected_map[sig])
            v6r = hy._rank01(v6s).to_numpy(dtype=float)
            fr = hy._rank01(day[factor_col]).fillna(0.5).to_numpy(dtype=float)
            score = (1.0 - weight) * v6r + weight * fr
            score = np.where(np.isfinite(v6r), score, np.nan)
            day["tilt_score"] = score
        _pool, picks = v4._score_and_select(
            day, sig, [{"factor": "tilt_score", "sign": 1, "weight": 1.0}],
            universe_top=250, hold_n=30, universe_col="float_mcap",
            neutralize_industry=False, apply_caps=True,
            max_stock_weight=pcfg["max_stock"], max_industry_weight=pcfg["max_industry"],
        )
        if picks.empty:
            raise ValueError(f"no picks for weight={weight} profile={profile} pure={pure} {sig}")
        codes = picks["code"].astype(str).tolist()
        weights = dict(zip(codes, picks["weight"].astype(float)))
        if abs(sum(weights.values()) - 1.0) > 1e-6:
            raise ValueError(f"weights do not sum to 1 for {sig} {profile}")
        rows.append({"profile": profile, "weight": weight, "signal_date": sig,
                     "picks": codes, "weights": weights})
    return pd.DataFrame(rows).sort_values("signal_date").reset_index(drop=True)


def _dsr_versions(net: np.ndarray, se) -> dict:
    out = {}
    for label, n in (("n_trials_6", TRIALS_NEW), ("n_trials_122", DSR_TRIALS)):
        try:
            r = se.deflated_sharpe_ratio(net, n_trials=n)
            v = r.get("dsr", np.nan)
            out[label] = round(float(v), 3) if np.isfinite(v) else None
        except Exception:
            out[label] = None
    return out


def run_portfolio(force: bool = False) -> int:
    from . import signal_enhance as se
    from . import hybrid_enhance as hy
    from .signal_enhance_monthly import win_stats

    t0 = time.time()
    frame = pd.read_parquet(FRONTIER_MONTHLY)
    d, me = se.load_monthly_panel()
    d = d.merge(frame[["date", "code", *FACTOR_NAMES]], on=["date", "code"],
                how="left", validate="one_to_one")
    d["F_all"] = build_composite(d, NONZERO_NAMES, EXPECTED_SIGN, 8)
    signal_dates = se._signals(me, "monthly")
    print(f"[frontier-portfolio] rows={len(d)} signals={len(signal_dates)} F_all_cov={d['F_all'].notna().mean():.3f} "
          f"elapsed={time.time() - t0:.1f}s", flush=True)

    old_defaults = v4._load_total_return_index.__defaults__
    v4._load_total_return_index.__defaults__ = (se.REPAIR_PANEL, "2022-12-01")
    v4._TOTAL_RETURN_INDEX_CACHE.clear()
    try:
        v6_sel = se.selections_from_v6_csv(se.V6_REPAIRED_SELECTIONS, cycle="monthly")
        published = json.loads(se.V6_REPAIRED_JSON.read_text(encoding="utf-8"))
        v6_frames, v6_bench = {}, {}
        for profile in ("high", "balanced"):
            fr, base = se.backtest_selections(d, me, v6_sel[profile], ppy=12, horizon_months=1)
            v6_frames[profile] = fr
            v6_bench[profile] = {
                "annual": float(base["all"]["cagr"]),
                "sharpe": float(base["all"]["sharpe"]),
                "mdd": float(base["all"]["mdd"]),
                "mdd_monthly_path": float(base["mdd_monthly_path"]),
                "yearly": base["yearly"],
                "stress2_annual": float(base["cost_stress2_all"]["cagr"]),
                "win_stats": win_stats(fr, ppy=12),
                "concentration": se._concentration(v6_sel[profile], d),
            }
        benchmarks = {}
        for profile in ("high", "balanced"):
            name = f"monthly_{profile}"
            ref = float(published["variants"][name]["all"]["cagr"])
            benchmarks[profile] = {
                "ours_cagr": round(v6_bench[profile]["annual"], 6),
                "published_v6_monthly_cagr": round(ref, 6),
                "abs_diff": round(abs(v6_bench[profile]["annual"] - ref), 8),
            }
        # w=0 reconstruction must reproduce v6 picks, weights, net returns and CAGR.
        w0 = {}
        selected_maps = {p: _v6_selected_profile(se, p) for p in ("high", "balanced")}
        for profile in ("high", "balanced"):
            sel0 = _build_frontier_selections(d, signal_dates, selected_maps[profile], 0.0, profile, pure=False)
            fr0, base0 = se.backtest_selections(d, me, sel0, ppy=12, horizon_months=1)
            picks_same = all(set(a) == set(b) for a, b in zip(sel0["picks"], v6_sel[profile]["picks"]))
            max_wdiff = max(
                (max(abs(float(a.get(c, 0.0)) - float(b.get(c, 0.0))) for c in set(a) | set(b))
                 for a, b in zip(sel0["weights"], v6_sel[profile]["weights"])), default=0.0)
            pair = fr0[["signal_date", "net"]].merge(
                v6_frames[profile][["signal_date", "net"]], on="signal_date", suffixes=("_0", "_v6"))
            max_net_diff = float(np.max(np.abs(pair["net_0"] - pair["net_v6"]))) if len(pair) else np.nan
            ref = benchmarks[profile]["published_v6_monthly_cagr"]
            w0[profile] = {
                "picks_same_all_48_months": bool(picks_same),
                "max_weight_diff": round(float(max_wdiff), 10),
                "max_abs_net_diff": round(max_net_diff, 10) if np.isfinite(max_net_diff) else None,
                "zero_weight_cagr": round(float(base0["all"]["cagr"]), 6),
                "published_v6_monthly_cagr": round(ref, 6),
                "abs_cagr_diff": round(abs(float(base0["all"]["cagr"]) - ref), 8),
            }
            if not (picks_same and max_wdiff < 1e-6 and abs(float(base0["all"]["cagr"]) - ref) < 1e-6):
                raise RuntimeError(f"v6 w=0 reconstruction mismatch {profile}: {w0[profile]}")
        accounts, frames, picks_rows, trade_rows = {}, {}, [], []
        for w in WEIGHTS:
            for profile in ("high", "balanced"):
                key = f"F{int(round(w * 100)):02d}_{profile}"
                sel = _build_frontier_selections(d, signal_dates, selected_maps[profile], w, profile, pure=False)
                fr, base = se.backtest_selections(d, me, sel, ppy=12, horizon_months=1)
                accounts[key] = {"kind": "tilt", "weight": w, "profile": profile,
                                 "sel": sel, "frame": fr, "base": base}
        for profile in ("high", "balanced"):
            key = f"Fpure_{profile}"
            sel = _build_frontier_selections(d, signal_dates, selected_maps[profile], 1.0, profile, pure=True)
            fr, base = se.backtest_selections(d, me, sel, ppy=12, horizon_months=1)
            accounts[key] = {"kind": "pure", "weight": 1.0, "profile": profile,
                             "sel": sel, "frame": fr, "base": base}
        overlap = {}
        for key, acc in accounts.items():
            ref = v6_sel[acc["profile"]]
            ov = [len(set(a) & set(b)) for a, b in zip(acc["sel"]["picks"], ref["picks"])]
            ch = [len(set(a) - set(b)) for a, b in zip(acc["sel"]["picks"], ref["picks"])]
            jac = [len(set(a) & set(b)) / max(1, len(set(a) | set(b)))
                   for a, b in zip(acc["sel"]["picks"], ref["picks"])]
            overlap[key] = {"mean_overlap": round(float(np.mean(ov)), 2),
                            "min_overlap": int(min(ov)), "max_overlap": int(max(ov)),
                            "mean_names_changed": round(float(np.mean(ch)), 2),
                            "mean_jaccard": round(float(np.mean(jac)), 3)}
        rank_corrs = []
        for sig in signal_dates:
            day = d[d["date"] == sig]
            fa = hy._rank01(day["F_all"])
            vr = hy._rank01(hy._v6_score(day, selected_maps["high"][sig]))
            pair = pd.concat([fa, vr], axis=1).dropna()
            if len(pair) > 10:
                rank_corrs.append(float(pair.corr().iloc[0, 1]))
        diagnostics = {
            "picks_overlap_with_v6": overlap,
            "f_all_vs_v6_score_rank_corr": {
                "mean": round(float(np.mean(rank_corrs)), 4) if rank_corrs else None,
                "min": round(float(np.min(rank_corrs)), 4) if rank_corrs else None,
                "max": round(float(np.max(rank_corrs)), 4) if rank_corrs else None,
                "n_signals": len(rank_corrs),
            },
            "interpretation": "F10_high changes about 4.5 names per month vs v6 (mean overlap 25.5/30) but only by reordering v6 top250; pure F_all picks are almost disjoint and fail badly. A small tilt is not a standalone strategy.",
        }

        result_rows = []
        for profile in ("high", "balanced"):
            base = v6_bench[profile]
            result_rows.append({
                "strategy": f"v6_monthly_{profile}", "kind": "v6_baseline", "weight": 0.0,
                "profile": profile, "annual": round(base["annual"], 6), "sharpe": round(base["sharpe"], 4),
                "mdd": round(base["mdd"], 6), "vol": None, "mdd_monthly_path": round(base["mdd_monthly_path"], 6),
                "stress2_annual": round(base["stress2_annual"], 6),
                "win_rate": base["win_stats"].get("win_rate"),
                "profit_factor": base["win_stats"].get("profit_factor"),
                "payoff_ratio": base["win_stats"].get("payoff_ratio"),
                "avg_turnover_ex_first": None, "total_cost": None,
                "bank_avg_weight": base["concentration"].get("bank_avg_weight"),
                "financial_avg_weight": base["concentration"].get("financial_avg_weight"),
                "dsr_6": None, "dsr_122": None,
                "vs_v6_annual_pp": 0.0,
            })
        comparisons = {}
        for key, acc in accounts.items():
            profile = acc["profile"]
            base = acc["base"]
            ws = win_stats(acc["frame"], ppy=12)
            conc = se._concentration(acc["sel"], d)
            dsr = _dsr_versions(acc["frame"]["net"].to_numpy(dtype=float), se)
            bench = v6_bench[profile]
            bench_key = f"v6_monthly_{profile}"
            pair = acc["frame"][["signal_date", "net"]].merge(
                v6_frames[profile][["signal_date", "net"]], on="signal_date", suffixes=("_new", "_v6"))
            diff = (pair["net_new"] - pair["net_v6"]).to_numpy(dtype=float)
            sd = float(np.std(diff, ddof=1)) if len(diff) > 1 else np.nan
            tstat = float(diff.mean() / sd * np.sqrt(len(diff))) if np.isfinite(sd) and sd > 0 else None
            comparisons[key] = {
                "benchmark": bench_key,
                "periods": int(len(diff)),
                "annual_new": round(float(base["all"]["cagr"]), 6),
                "annual_benchmark": round(bench["annual"], 6),
                "annual_diff_pp": round((float(base["all"]["cagr"]) - bench["annual"]) * 100.0, 3),
                "sharpe_new": round(float(base["all"]["sharpe"]), 4),
                "sharpe_benchmark": round(bench["sharpe"], 4),
                "sharpe_diff": round(float(base["all"]["sharpe"]) - bench["sharpe"], 4),
                "monthly_mean_diff": round(float(diff.mean()), 6),
                "monthly_diff_t": round(tstat, 3) if tstat is not None else None,
                "win_rate_vs_v6": round(float((diff > 0).mean()), 4),
                "cumulative_diff": round(float(np.prod(1.0 + diff) - 1.0), 5),
                "primary": key == "F10_high",
                "secondary": key == "F10_balanced",
                "exploratory": acc["kind"] == "pure" or key.startswith("F20_"),
            }
            accounts[key]["metrics"] = {
                "all": base["all"], "cost_stress2_all": base["cost_stress2_all"],
                "mdd_monthly_path": base["mdd_monthly_path"], "yearly": base["yearly"],
                "avg_turnover_ex_first": base["avg_turnover_ex_first"],
                "win_stats": ws, "dsr": dsr, "concentration": conc,
            }
            result_rows.append({
                "strategy": key, "kind": acc["kind"], "weight": acc["weight"], "profile": profile,
                "annual": round(float(base["all"]["cagr"]), 6),
                "sharpe": round(float(base["all"]["sharpe"]), 4),
                "mdd": round(float(base["all"]["mdd"]), 6), "vol": round(float(base["all"]["vol"]), 6),
                "mdd_monthly_path": round(float(base["mdd_monthly_path"]), 6),
                "stress2_annual": round(float(base["cost_stress2_all"]["cagr"]), 6),
                "win_rate": ws.get("win_rate"), "profit_factor": ws.get("profit_factor"),
                "payoff_ratio": ws.get("payoff_ratio"),
                "avg_turnover_ex_first": base["avg_turnover_ex_first"],
                "total_cost": base["all"].get("total_cost"),
                "bank_avg_weight": conc.get("bank_avg_weight"),
                "financial_avg_weight": conc.get("financial_avg_weight"),
                "dsr_6": dsr.get("n_trials_6"), "dsr_122": dsr.get("n_trials_122"),
                "vs_v6_annual_pp": comparisons[key]["annual_diff_pp"],
            })
            for r in acc["sel"].itertuples():
                picks_rows.append({"strategy": key, "kind": acc["kind"], "profile": profile,
                                   "signal_date": str(r.signal_date),
                                   "picks": "|".join(r.picks),
                                   "weights": json.dumps(r.weights, ensure_ascii=False),
                                   "n_picks": len(r.picks)})
            x = acc["frame"].copy()
            x.insert(0, "strategy", key)
            x.insert(1, "kind", acc["kind"])
            x.insert(2, "profile", profile)
            trade_rows.append(x)
        for profile in ("high", "balanced"):
            x = v6_frames[profile].copy()
            x.insert(0, "strategy", f"v6_monthly_{profile}")
            x.insert(1, "kind", "v6_baseline")
            x.insert(2, "profile", profile)
            trade_rows.append(x)

        prim = comparisons["F10_high"]
        sec = comparisons["F10_balanced"]
        primary_pass = bool(prim["annual_diff_pp"] > 0 and prim["sharpe_diff"] > 0)
        secondary_pass = bool(sec["annual_diff_pp"] > 0 and sec["sharpe_diff"] > 0)
        pure_best = max((k for k in accounts if k.startswith("Fpure_")),
                        key=lambda k: accounts[k]["base"]["all"]["cagr"])
        study = {
            "schema": "frontier_portfolio_study_v1",
            "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
            "protocol": PROTOCOL,
            "scope": "exploratory v6 monthly x F_all tilt and pure F_all; daily-close research approximation; separate from the 50-strategy scorecard; no P4, no promotion",
            "data": {"signals": len(signal_dates), "start": signal_dates[0], "end": signal_dates[-1],
                     "panel_rows": int(len(d)), "universe": "same top250 float_mcap / top30 / caps / costs as v6"},
            "design": {
                "weights": WEIGHTS, "primary_weight": 0.10,
                "primary": "F10_high vs v6_monthly_high",
                "secondary": "F10_balanced vs v6_monthly_balanced",
                "sensitivity": ["F20_high", "F20_balanced"],
                "exploratory_pure": ["Fpure_high", "Fpure_balanced"],
                "profiles": PROFILES,
                "tilt": "score=(1-w)*rank(v6_score)+w*rank(F_all); missing F_all rank=0.5; missing v6 score excluded; same top250/top30/caps/costs",
                "trial_accounting": {"new_accounts": 6, "new_trials": TRIALS_NEW,
                                     "conservative_trials": DSR_TRIALS,
                                     "conservative_breakdown": "v6 70 + ML 24 + signal quarterly 8 + signal monthly 8 + hybrid 6 + frontier 6"},
                "primary_success_rule": "F10_high net CAGR > v6_monthly_high AND Sharpe > v6_monthly_high; no post-hoc weight change",
            },
            "v6_benchmark_check": benchmarks,
            "v6_reconstruction_check_w0": w0,
            "v6_benchmarks": {f"v6_monthly_{p}": v6_bench[p] for p in ("high", "balanced")},
            "accounts": {k: {"kind": v["kind"], "weight": v["weight"], "profile": v["profile"],
                             **v["metrics"]} for k, v in accounts.items()},
            "comparisons": comparisons,
            "diagnostics": diagnostics,
            "summary": {
                "new_accounts": 6,
                "primary": "F10_high",
                "primary_annual": prim["annual_new"],
                "primary_benchmark_annual": prim["annual_benchmark"],
                "primary_annual_diff_pp": prim["annual_diff_pp"],
                "primary_sharpe": prim["sharpe_new"],
                "primary_benchmark_sharpe": prim["sharpe_benchmark"],
                "primary_pass": primary_pass,
                "primary_monthly_diff_t": prim["monthly_diff_t"],
                "primary_win_rate_vs_v6": prim["win_rate_vs_v6"],
                "secondary": "F10_balanced",
                "secondary_annual_diff_pp": sec["annual_diff_pp"],
                "secondary_sharpe_diff": sec["sharpe_diff"],
                "secondary_pass": secondary_pass,
                "best_tilt_annual": max((v["base"]["all"]["cagr"] for v in accounts.values() if v["kind"] == "tilt")),
                "pure_best": pure_best,
                "pure_best_annual": float(accounts[pure_best]["base"]["all"]["cagr"]),
                "f_all_rating": None,
                "f_passed_available": False,
                "no_promotion": True,
                "p4_full": 0,
                "in_50_strategy_scorecard": False,
                "whitelist_active": [],
            },
            "caveats": [
                "daily-close research approximation, not minute execution; no P4, no capacity/tax/lot/limit/T+1 modelling",
                "F_all is a pre-registered equal-weight composite of 13 oriented factors; it is not an optimized factor",
                "primary F10_high failed/succeeded only by the pre-registered CAGR+Sharpe rule; w=20 and balanced are sensitivity, not rescue",
                "pure F_all accounts are exploratory; they are not part of the 50-strategy scorecard",
                "v6 monthly baseline is the daily-close research baseline (25.14%/19.04%); minute replay values (28.95%/21.33%) are separate evidence and not used here",
                "F10_high has no minute replay; its 27.79% daily-close result is not comparable to v6 monthly 28.95% minute replay and cannot be claimed to beat minute-executed v6",
                "2023-2026 is in-sample across prior rounds; 2027 remains reserved clean OOS",
                "trial accounting is 6 new accounts; conservative DSR uses 122 trials and all DSR values remain 0",
            ],
            "elapsed_seconds": round(time.time() - t0, 2),
        }
        # Attach audit-level rating if available; do not otherwise change the study.
        if OUT_JSON.exists():
            try:
                audit_json = json.loads(OUT_JSON.read_text(encoding="utf-8"))
                study["summary"]["f_all_rating"] = audit_json.get("summary", {}).get("f_all", {}).get("rating")
                study["summary"]["f_passed_available"] = bool(
                    audit_json.get("summary", {}).get("f_passed", {}).get("constructed", False))
            except Exception:
                pass
        PORT_RESULTS.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(result_rows).to_csv(PORT_RESULTS, index=False, encoding="utf-8-sig", lineterminator="\n")
        pd.DataFrame(picks_rows).to_csv(PORT_PICKS, index=False, encoding="utf-8-sig", lineterminator="\n")
        pd.concat(trade_rows, ignore_index=True).to_csv(PORT_TRADES, index=False, encoding="utf-8-sig", lineterminator="\n")
        _write_json(PORT_JSON, study)
        print(f"[frontier-portfolio] F10_high={prim['annual_new']*100:.2f}% vs v6={prim['annual_benchmark']*100:.2f}% "
              f"diff={prim['annual_diff_pp']:+.2f}pp primary_pass={primary_pass} elapsed={time.time() - t0:.1f}s", flush=True)
        return 0
    finally:
        v4._load_total_return_index.__defaults__ = old_defaults
        v4._TOTAL_RETURN_INDEX_CACHE.clear()


def run_build(force: bool = False) -> int:
    frame, meta = load_or_build_monthly(force=force)
    print(f"[frontier] built monthly rows={len(frame)} months={meta['n_months']} codes={meta['n_codes']} "
          f"elapsed={meta.get('elapsed_seconds')}s", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["build", "audit", "portfolio", "all"], default="all")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    if args.stage == "build":
        return run_build(force=args.force)
    if args.stage == "audit":
        return run_audit(force=args.force)
    if args.stage == "portfolio":
        return run_portfolio(force=args.force)
    run_build(force=args.force)
    run_audit(force=args.force)
    return run_portfolio(force=args.force)


if __name__ == "__main__":
    raise SystemExit(main())
