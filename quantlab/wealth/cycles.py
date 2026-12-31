"""Fourier / spectral exploration of A-layer contribution and breadth series.

This is an exploratory evaluation helper, not an alpha factor, not a trading
signal, and never part of the factor registry or production whitelist.

Compensation steps (all reported in ``spectral_summary.json``):

1. **Calendar sampling** — daily returns are embedded on a calendar-day grid;
   non-trading days carry zero return, and missing trading days are linearly
   interpolated (count reported).  A trading-day grid is kept as sensitivity.
2. **Uneven month lengths** — monthly month-end levels are linearly resampled
   to a uniform 30.4375-day grid before FFT.
3. **Trend** — linear detrending removes DC / slow leakage.
4. **Window leakage** — Hann window; PSD is normalised by ``sum(w^2)``
   (window-power compensation) and zero-padded to the next power of two.
5. **Multiple testing** — block bootstrap (20 trading days / 6 months, 299
   draws) gives per-frequency p-values; BH-FDR is applied over the local
   maxima tested in the band.  First/second-half stability is reported.
6. **Calendar effects (sensitivity)** — weekday and day-of-month means are
   removed before the same pipeline; short weekly/biweekly peaks that survive
   are still calendar-adjacent effects, not tradeable cycles.

Limitations: the A layer uses price returns (no dividend/total-return
compensation); the sample is ~8 years; spectral peaks are descriptive and
multiple testing / overlapping windows are not a substitute for out-of-sample
validation.  Do not use this module as a timing signal.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import CURATED, OUT, ROOT

DAILY_FILE = "market_breadth_daily.csv"
MONTHLY_FILE = "industry_concentration_monthly.csv"
SUMMARY_FILE = "spectral_summary.json"
PEAKS_FILE = "spectral_peaks.csv"

N_BOOT = 199
BLOCK_DAILY = 20
BLOCK_MONTHLY = 6
SEED = 20270101
STEP_DAYS = 365.25 / 12.0

DAILY_SERIES = (
    ("cw", "指数收益 CW", "return"),
    ("ew_minus_cw", "等权−市值加权 EW−CW", "spread"),
    ("median_ret", "个股中位数", "return"),
    ("top10_contrib", "Top10 权重贡献（日度）", "return"),
    ("up_ratio_m05", "上涨占比−50%", "breadth"),
)
MONTHLY_SERIES = (
    ("hhi_mcap", "HHI_mcap", "level"),
    ("hhi_amt20", "HHI_amt20", "level"),
    ("month_top10_contrib", "Top10 月度贡献", "return"),
    ("month_ew_minus_cw", "月度 EW−CW", "spread"),
    ("month_up_ratio_m05", "月度上涨占比−50%", "breadth"),
)

COMPENSATION_NOTES = [
    "非交易日补偿：日度收益放在日历日网格；非交易日收益计 0，避免节假日造成交易日期频轴扭曲。",
    "缺口补偿：缺失交易日线性插值并单独计数；同时保留交易日网格作为敏感性对照。",
    "月长补偿：月末序列线性重采样到等间隔 30.4375 天（365.25/12）网格后再做 FFT。",
    "趋势/泄漏补偿：线性去趋势 + Hann 窗 + 窗功率归一化(sum(w^2)) + 补零到 2 的幂。",
    "多重检验/稳定性：20 交易日/6 个月区块重抽 199 次，带内局部极大值做 BH-FDR，并报告前后半样本主周期。",
    "日历效应稳健性：日度版本额外剔除星期与月内日(1–31)均值；月内/星期效应可能留下周/双周短周期，仍不等于可交易规律。",
    "收益口径：A 层为价格收益（不含分红），未做总收益/红利补偿；这是 8 年样本的探索性描述，不是策略回测。",
]


def _clean(dates, values):
    d = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    v = np.asarray(values, dtype=float).copy()
    finite = np.isfinite(v)
    if not finite.any():
        return d.iloc[0:0], np.array([], dtype=float), 0
    first = int(np.argmax(finite))
    last = len(finite) - int(np.argmax(finite[::-1]))
    d = d.iloc[first:last].reset_index(drop=True)
    v = v[first:last]
    missing = int((~np.isfinite(v)).sum())
    if missing:
        v = pd.Series(v).interpolate(limit_direction="both").to_numpy(dtype=float)
    return d, v, missing


def _detrend(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if len(x) < 3:
        return x - np.nanmean(x)
    t = np.arange(len(x), dtype=float)
    try:
        b, a = np.polyfit(t, x, 1)
    except Exception:  # noqa: BLE001
        return x - np.nanmean(x)
    return x - (a + b * t)


def _next_pow2(n: int) -> int:
    p = 1
    while p < max(2, n):
        p *= 2
    return p


def windowed_psd(x, *, detrend: bool = True):
    """Hann-windowed periodogram with window-power compensation."""
    arr = np.asarray(x, dtype=float).copy()
    arr[~np.isfinite(arr)] = np.nanmean(arr)
    if detrend:
        arr = _detrend(arr)
    n = len(arr)
    w = np.hanning(n)
    nfft = _next_pow2(n)
    spec = np.fft.rfft(arr * w, nfft)
    freqs = np.fft.rfftfreq(nfft, d=1.0)
    power = (np.abs(spec) ** 2) / max(float(np.sum(w ** 2)), 1e-12)
    # one-sided power for the interior; DC/Nyquist remain single-sided
    if nfft > 1:
        power[1:-1] *= 2.0
    meta = {
        "n": n,
        "nfft": nfft,
        "window": "hann",
        "window_power": float(np.sum(w ** 2)),
        "detrend": "linear" if detrend else "none",
        "fs": 1.0,
    }
    return freqs, power, meta


def _local_peaks(freqs, power, *, min_period: float, max_period: float, n_samples: int,
                 top_k: int = 8):
    """Local spectral maxima in [1/max_period, 1/min_period] with resolution merging."""
    f = np.asarray(freqs, dtype=float)
    p = np.asarray(power, dtype=float)
    band = (f > 0) & (f >= 1.0 / max_period) & (f <= 1.0 / min_period)
    idx = np.where(band)[0]
    if len(idx) == 0:
        return []
    local = [
        int(i) for i in idx
        if 0 < i < len(p) - 1 and p[i] > p[i - 1] and p[i] >= p[i + 1] and p[i] > 0
    ]
    local.sort(key=lambda i: float(p[i]), reverse=True)
    min_df = 1.5 / max(1, n_samples)
    selected: list[int] = []
    for i in local:
        if all(abs(f[i] - f[j]) >= min_df for j in selected):
            selected.append(i)
        if len(selected) >= top_k:
            break
    return [{"idx": i, "frequency": float(f[i]), "period": float(1.0 / f[i]), "power": float(p[i])}
            for i in selected]


def _bh(pvals):
    p = np.asarray(pvals, dtype=float)
    if len(p) == 0:
        return np.array([], dtype=float)
    order = np.argsort(p)
    q = np.empty(len(p), dtype=float)
    prev = 1.0
    for rank, idx in enumerate(order[::-1], start=1):
        n_tests = len(p)
        rank_from_small = n_tests - rank + 1
        prev = min(prev, float(p[idx]) * n_tests / max(1, rank_from_small))
        q[idx] = min(1.0, prev)
    return q


def _block_indices(n: int, block: int, n_boot: int, rng: np.random.Generator):
    for _ in range(n_boot):
        n_blocks = int(np.ceil(n / block))
        starts = rng.integers(0, max(1, n), size=n_blocks)
        idx = np.concatenate([(int(s) + np.arange(block)) % max(1, n) for s in starts])[:n]
        yield idx


def _calendar_embedding(trading_dates, values, expected_dates):
    """Place trading-day values on all calendar days; zeros on non-trading days."""
    s = pd.Series(np.asarray(values, dtype=float), index=pd.DatetimeIndex(trading_dates))
    target = pd.DatetimeIndex(expected_dates)
    s = s.reindex(target)
    missing = target[s.isna()]
    s = s.interpolate(limit_direction="both").fillna(0.0)
    all_days = pd.date_range(target[0], target[-1], freq="D")
    pos = all_days.get_indexer(target)
    arr = np.zeros(len(all_days), dtype=float)
    arr[pos] = s.to_numpy(dtype=float)
    return arr, s.to_numpy(dtype=float), pos, all_days, missing


def remove_calendar_seasonality(values, dates):
    """Remove weekday and day-of-month means by iterative demeaning."""
    v = np.asarray(values, dtype=float).copy()
    d = pd.to_datetime(pd.Series(dates))
    dow = d.dt.dayofweek.to_numpy()
    dom = d.dt.day.to_numpy()
    for _ in range(8):
        g1 = pd.Series(v).groupby(dow).transform("mean").to_numpy()
        v = v - g1 + np.mean(g1)
        g2 = pd.Series(v).groupby(dom).transform("mean").to_numpy()
        v = v - g2 + np.mean(g2)
    return v


def resample_monthly(dates, values, step_days: float = STEP_DAYS):
    """Uniform calendar-time interpolation for uneven month lengths."""
    d = pd.to_datetime(pd.Series(dates))
    t = (d - d.iloc[0]).dt.days.to_numpy(dtype=float)
    y = np.asarray(values, dtype=float)
    grid = np.arange(0.0, t[-1] + 1e-9, step_days)
    return np.interp(grid, t, y), grid, {"n_obs": int(len(y)), "n_uniform": int(len(grid)),
                                         "step_days": float(step_days),
                                         "span_days": float(t[-1])}


def _peaks_with_bootstrap(x_cal, boot_source, pos, *, band, n_samples, block, n_boot, rng,
                          top_k=6):
    """Return observed peaks, bootstrap p-values and BH q-values for a calendar grid."""
    f, p, meta = windowed_psd(x_cal)
    all_peaks = _local_peaks(f, p, min_period=band[0], max_period=band[1],
                             n_samples=n_samples, top_k=64)
    if not all_peaks:
        return [], {"global_p": None, "n_tests": 0, "meta": meta}
    null = np.zeros((n_boot, len(p)), dtype=float)
    n_source = len(boot_source)
    for b, idx in enumerate(_block_indices(n_source, block, n_boot, rng)):
        sampled = np.asarray(boot_source, dtype=float)[idx]
        arr = np.zeros(len(x_cal), dtype=float)
        arr[pos] = sampled
        _, pb, _ = windowed_psd(arr)
        null[b] = pb[:len(p)]
    pvals = []
    band_mask = (f >= 1.0 / band[1]) & (f <= 1.0 / band[0]) & (f > 0)
    band_power = p[band_mask]
    band_total = float(np.sum(band_power))
    band_median = float(np.median(band_power)) if len(band_power) else float("nan")
    for pk in all_peaks:
        j = pk["idx"]
        pvals.append((1.0 + float(np.sum(null[:, j] >= pk["power"]))) / (1.0 + n_boot))
    qvals = _bh(pvals)
    obs_max = max(pk["power"] for pk in all_peaks)
    null_max = null.max(axis=1)
    global_p = (1.0 + float(np.sum(null_max >= obs_max))) / (1.0 + n_boot)
    out = []
    for pk, pv, qv in zip(all_peaks, pvals, qvals):
        item = dict(pk)
        item.update({"p_boot": float(pv), "q_bh": float(qv),
                     "power_share": float(pk["power"] / band_total) if band_total > 0 else float("nan"),
                     "power_ratio_median": float(pk["power"] / band_median) if band_median > 0 else float("nan")})
        out.append(item)
    return out[:top_k], {"global_p": float(global_p), "n_tests": len(all_peaks), "meta": meta}


def _half_period(x_values, dates, expected_dates, *, band, block, n_boot, rng, top_k=1):
    """Top period in each half; same compensation as the full sample."""
    n = len(x_values)
    halves = (slice(0, n // 2), slice(n // 2, n))
    out = []
    for sl in halves:
        d = pd.DatetimeIndex(dates)[sl]
        v = np.asarray(x_values, dtype=float)[sl]
        exp = pd.DatetimeIndex(expected_dates)
        exp = exp[(exp >= d[0]) & (exp <= d[-1])]
        if len(exp) < 30:
            out.append(None)
            continue
        arr, _, _, _, _ = _calendar_embedding(d, v, exp)
        f, p, _ = windowed_psd(arr)
        peaks = _local_peaks(f, p, min_period=band[0], max_period=band[1],
                             n_samples=len(arr), top_k=top_k)
        out.append(float(peaks[0]["period"]) if peaks else None)
    return out


def _stable(full_period, halves):
    if full_period is None or any(h is None for h in halves):
        return False
    return all(0.67 <= float(h) / float(full_period) <= 1.5 for h in halves)


def load_trading_dates():
    files = sorted((CURATED / "trade_calendar").glob("*.parquet"))
    if not files:
        return None
    frames = [pd.read_parquet(p, columns=["calendar_date", "is_trading_day"]) for p in files]
    c = pd.concat(frames, ignore_index=True)
    c["calendar_date"] = pd.to_datetime(c["calendar_date"], errors="coerce")
    return pd.DatetimeIndex(c.loc[pd.to_numeric(c["is_trading_day"], errors="coerce") == 1, "calendar_date"]
                            .dropna().sort_values().unique())


def _load_inputs(root: Path = ROOT):
    root = Path(root)
    out = root / "reports" / "wealth"
    daily = pd.read_csv(out / DAILY_FILE, dtype={"date": str})
    monthly = pd.read_csv(out / MONTHLY_FILE, dtype={"ym": str, "date": str})
    return daily, monthly


def build_spectral(root: Path = ROOT, *, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Build spectral peaks + summary for the A-layer daily/monthly series."""
    root = Path(root)
    out_dir = root / "reports" / "wealth"
    daily, monthly = _load_inputs(root)
    rng = np.random.default_rng(seed)
    trading = load_trading_dates()
    rows: list[dict] = []
    series_summary: list[dict] = []
    meta_daily = {"trading_days": 0, "calendar_days": 0, "missing_trading_dates": [],
                  "start": None, "end": None, "missing_values": {}}
    meta_monthly = {"n_obs": 0, "n_uniform": 0, "step_days": STEP_DAYS, "missing_values": {}}

    # ---------- daily ----------
    d = daily.copy()
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    d = d.sort_values("date").reset_index(drop=True)
    # the first day has no prior float-mcap weight; all daily series start 2019-01-03
    d = d[d["date"] >= pd.Timestamp("2019-01-03")].reset_index(drop=True)
    if trading is not None:
        exp_all = trading[(trading >= d["date"].iloc[0]) & (trading <= d["date"].iloc[-1])]
    else:
        exp_all = pd.DatetimeIndex(d["date"])
    exp_all = pd.DatetimeIndex(exp_all)
    meta_daily.update({
        "trading_days": int(len(d)), "calendar_days": int((d["date"].iloc[-1] - d["date"].iloc[0]).days + 1),
        "start": str(d["date"].iloc[0].date()), "end": str(d["date"].iloc[-1].date()),
    })
    missing_dates_global = exp_all.difference(pd.DatetimeIndex(d["date"]))
    meta_daily["missing_trading_dates"] = [str(x.date()) for x in missing_dates_global][:20]

    for key, label, kind in DAILY_SERIES:
        if key == "ew_minus_cw":
            raw = d["ew"].astype(float).to_numpy() - d["cw"].astype(float).to_numpy()
        elif key == "up_ratio_m05":
            raw = d["up_ratio"].astype(float).to_numpy() - 0.5
        else:
            raw = d[key].astype(float).to_numpy()
        dates, values, missing_values = _clean(d["date"], raw)
        meta_daily["missing_values"][key] = missing_values
        if len(values) < 100:
            continue
        exp = exp_all[(exp_all >= dates.iloc[0]) & (exp_all <= dates.iloc[-1])]
        if len(exp) < 30:
            continue
        arr_raw, obs_expected, pos, all_days, missing_dates = _calendar_embedding(dates, values, exp)
        meta_daily["missing_trading_dates"] = [str(x.date()) for x in missing_dates][:20]
        x_boot_source = obs_expected  # trading-grid values after optional interpolation
        band = (5.0, 730.0)  # calendar days: 1 week to 2 years
        peaks, pinfo = _peaks_with_bootstrap(
            arr_raw, x_boot_source, pos, band=band, n_samples=len(arr_raw),
            block=BLOCK_DAILY, n_boot=n_boot, rng=rng,
        )
        # trading-day grid sensitivity
        ft, pt, _ = windowed_psd(obs_expected)
        tpk = _local_peaks(ft, pt, min_period=5.0, max_period=500.0, n_samples=len(obs_expected), top_k=1)
        trading_top = float(tpk[0]["period"]) if tpk else None
        full_top = peaks[0]["period"] if peaks else None
        halves = _half_period(values, dates, exp, band=band, block=BLOCK_DAILY,
                              n_boot=n_boot, rng=rng)
        stable = _stable(full_top, halves)
        for rank, pk in enumerate(peaks[:4], 1):
            rows.append({
                "series": key, "label": label, "domain": "daily", "variant": "raw",
                "method": "calendar_day_zero_fill", "rank": rank,
                "period": pk["period"], "period_unit": "calendar_days",
                "frequency": pk["frequency"], "power": pk["power"],
                "power_share": pk.get("power_share"), "power_ratio_median": pk.get("power_ratio_median"),
                "p_boot": pk["p_boot"], "q_bh": pk["q_bh"], "stable": stable,
                "trading_days_top_period": trading_top,
                "n": len(arr_raw), "n_trading_days": len(obs_expected),
                "missing_trading_days": len(missing_dates),
            })
        if peaks:
            series_summary.append({
                "series": key, "label": label, "domain": "daily", "variant": "raw",
                "method": "calendar_day_zero_fill", "period": full_top,
                "period_unit": "calendar_days", "p_boot": peaks[0]["p_boot"],
                "q_bh": peaks[0]["q_bh"], "global_p": pinfo["global_p"],
                "stable": stable, "halves": halves, "trading_top_period": trading_top,
                "n_tests": pinfo["n_tests"], "power_share": peaks[0].get("power_share"),
                "power_ratio_median": peaks[0].get("power_ratio_median"),
            })

        # sensitivity: remove weekday + day-of-month means
        adj = remove_calendar_seasonality(values, dates)
        arr_adj, adj_expected, pos_adj, _, _ = _calendar_embedding(dates, adj, exp)
        adj_peaks, adj_info = _peaks_with_bootstrap(
            arr_adj, adj_expected, pos_adj, band=band, n_samples=len(arr_adj),
            block=BLOCK_DAILY, n_boot=n_boot, rng=rng,
        )
        adj_halves = _half_period(adj, dates, exp, band=band, block=BLOCK_DAILY,
                                  n_boot=n_boot, rng=rng)
        adj_top = adj_peaks[0]["period"] if adj_peaks else None
        adj_stable = _stable(adj_top, adj_halves)
        for rank, pk in enumerate(adj_peaks[:4], 1):
            rows.append({
                "series": key, "label": label, "domain": "daily", "variant": "weekday_dom_adjusted",
                "method": "calendar_day_zero_fill", "rank": rank,
                "period": pk["period"], "period_unit": "calendar_days",
                "frequency": pk["frequency"], "power": pk["power"],
                "power_share": pk.get("power_share"), "power_ratio_median": pk.get("power_ratio_median"),
                "p_boot": pk["p_boot"], "q_bh": pk["q_bh"], "stable": adj_stable,
                "trading_days_top_period": trading_top,
                "n": len(arr_adj), "n_trading_days": len(adj_expected),
                "missing_trading_days": len(missing_dates),
            })
        if adj_peaks:
            series_summary.append({
                "series": key, "label": label, "domain": "daily", "variant": "weekday_dom_adjusted",
                "method": "calendar_day_zero_fill", "period": adj_top,
                "period_unit": "calendar_days", "p_boot": adj_peaks[0]["p_boot"],
                "q_bh": adj_peaks[0]["q_bh"], "global_p": adj_info["global_p"],
                "stable": adj_stable, "halves": adj_halves, "n_tests": adj_info["n_tests"],
                "power_share": adj_peaks[0].get("power_share"),
                "power_ratio_median": adj_peaks[0].get("power_ratio_median"),
            })

    # ---------- monthly ----------
    m = monthly.copy()
    m["date"] = pd.to_datetime(m["date"], errors="coerce")
    m = m.sort_values("date").reset_index(drop=True)
    meta_monthly["n_obs"] = int(len(m))
    for key, label, kind in MONTHLY_SERIES:
        if key == "month_ew_minus_cw":
            raw = m["month_ew"].astype(float).to_numpy() - m["month_cw"].astype(float).to_numpy()
        elif key == "month_up_ratio_m05":
            raw = m["month_up_ratio"].astype(float).to_numpy() - 0.5
        else:
            raw = m[key].astype(float).to_numpy()
        dates, values, missing_values = _clean(m["date"], raw)
        meta_monthly["missing_values"][key] = missing_values
        if len(values) < 24:
            continue
        y, grid, rmeta = resample_monthly(dates, values)
        meta_monthly["n_uniform"] = int(len(y))
        band = (4.0, 48.0)  # months
        f, p, pinfo = windowed_psd(y)
        all_peaks = _local_peaks(f, p, min_period=band[0], max_period=band[1],
                                 n_samples=len(y), top_k=64)
        # block bootstrap on the uniform grid
        null = np.zeros((n_boot, len(p)), dtype=float)
        for b, idx in enumerate(_block_indices(len(y), BLOCK_MONTHLY, n_boot, rng)):
            _, pb, _ = windowed_psd(y[idx])
            null[b] = pb[:len(p)]
        pvals = [(1.0 + float(np.sum(null[:, pk["idx"]] >= pk["power"]))) / (1.0 + n_boot)
                 for pk in all_peaks]
        qvals = _bh(pvals)
        band_mask = (f >= 1.0 / band[1]) & (f <= 1.0 / band[0]) & (f > 0)
        band_power = p[band_mask]
        band_total = float(np.sum(band_power))
        band_median = float(np.median(band_power)) if len(band_power) else float("nan")
        peaks = [dict(pk, p_boot=float(pv), q_bh=float(qv),
                      power_share=float(pk["power"] / band_total) if band_total > 0 else float("nan"),
                      power_ratio_median=float(pk["power"] / band_median) if band_median > 0 else float("nan"))
                 for pk, pv, qv in zip(all_peaks, pvals, qvals)][:4]
        global_p = None
        if all_peaks:
            obs_max = max(pk["power"] for pk in all_peaks)
            global_p = (1.0 + float(np.sum(null.max(axis=1) >= obs_max))) / (1.0 + n_boot)
        # half stability on monthly index (resample each half)
        half_periods = []
        for seg in (slice(0, len(values) // 2), slice(len(values) // 2, None)):
            ds, vs = dates.iloc[seg], values[seg]
            if len(vs) < 24:
                half_periods.append(None)
                continue
            ys, _, _ = resample_monthly(ds, vs)
            fs, ps, _ = windowed_psd(ys)
            hp = _local_peaks(fs, ps, min_period=band[0], max_period=band[1],
                              n_samples=len(ys), top_k=1)
            half_periods.append(float(hp[0]["period"]) if hp else None)
        full_top = peaks[0]["period"] if peaks else None
        stable = _stable(full_top, half_periods)
        for rank, pk in enumerate(peaks, 1):
            rows.append({
                "series": key, "label": label, "domain": "monthly", "variant": "raw",
                "method": "uniform_calendar_time", "rank": rank,
                "period": pk["period"], "period_unit": "months",
                "frequency": pk["frequency"], "power": pk["power"],
                "power_share": pk.get("power_share"), "power_ratio_median": pk.get("power_ratio_median"),
                "p_boot": pk["p_boot"], "q_bh": pk["q_bh"], "stable": stable,
                "trading_days_top_period": None,
                "n": len(y), "n_trading_days": None, "missing_trading_days": None,
            })
        if peaks:
            series_summary.append({
                "series": key, "label": label, "domain": "monthly", "variant": "raw",
                "method": "uniform_calendar_time", "period": full_top,
                "period_unit": "months", "p_boot": peaks[0]["p_boot"],
                "q_bh": peaks[0]["q_bh"], "global_p": global_p,
                "stable": stable, "halves": half_periods, "trading_top_period": None,
                "n_tests": len(all_peaks), "n_obs": int(len(values)),
                "power_share": peaks[0].get("power_share"),
                "power_ratio_median": peaks[0].get("power_ratio_median"),
            })

    peaks_df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    peaks_df.to_csv(out_dir / PEAKS_FILE, index=False, encoding="utf-8-sig")
    summary = {
        "schema": "wealth_spectral_v1",
        "generated_at": pd.Timestamp.now(tz="Asia/Shanghai").isoformat(timespec="seconds"),
        "as_of": meta_daily.get("end"),
        "method": {
            "n_boot": n_boot, "block_daily_days": BLOCK_DAILY, "block_monthly_months": BLOCK_MONTHLY,
            "seed": seed, "daily_band_calendar_days": [5, 730], "monthly_band_months": [4, 48],
            "window": "hann", "detrend": "linear", "zero_pad": "next_power_of_2",
        },
        "compensation": COMPENSATION_NOTES,
        "daily": meta_daily,
        "monthly": meta_monthly,
        "series": series_summary,
        "caveats": [
            "探索性频谱描述，不是 alpha、不是择时信号、不进因子白名单。",
            "带内功率占比/峰值倍数很小；显著峰多集中在周/双周日历邻近频率，未做交易成本/容量检验。",
            "A 层为价格收益（不含分红），未做总收益补偿；8 年样本对长周期识别能力有限。",
            "区块重抽只检验相对该零假设的谱峰强度，不构成经济机制识别；前瞻性需独立样本验证。",
        ],
    }
    (out_dir / SUMMARY_FILE).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("spectral rows", len(peaks_df), "series", len(series_summary))
    return summary


def main() -> int:
    s = build_spectral()
    print(json.dumps({"as_of": s["as_of"], "series": len(s["series"]),
                      "peaks": len(pd.read_csv(Path(OUT) / PEAKS_FILE))}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
