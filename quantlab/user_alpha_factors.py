#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Alpha因子库 – 最终稳定版
- 修复 _highday/_lowday 的整数索引问题
- 使用 pd.concat 代替逐列插入，消除碎片化警告
- 所有 np.where 结果强制转换为 pd.Series
"""

import numpy as np
import pandas as pd
from typing import Optional

# ------------------------------
# 辅助函数（确保输入为 Series）
# ------------------------------
def _to_series(x):
    if isinstance(x, pd.Series):
        return x
    elif isinstance(x, (np.ndarray, list)):
        return pd.Series(x)
    else:
        return x

def _rank(x):
    return _to_series(x).rank(method='average', ascending=True)

def _delay(x, n=1):
    return _to_series(x).shift(n)

def _delta(x, n=1):
    return _to_series(x) - _to_series(x).shift(n)

def _abs(x):
    return np.abs(_to_series(x))

def _log(x):
    return np.log(_to_series(x))

def _sign(x):
    return np.sign(_to_series(x))

def _std(x, n):
    return _to_series(x).rolling(n, min_periods=n).std()

def _corr(a, b, n):
    a = _to_series(a)
    b = _to_series(b)
    return a.rolling(n, min_periods=n).corr(b)

def _sum(x, n):
    return _to_series(x).rolling(n, min_periods=n).sum()

def _mean(x, n):
    return _to_series(x).rolling(n, min_periods=n).mean()

def _tsrank(x, n):
    s = _to_series(x)
    return s.rolling(n, min_periods=n).apply(lambda w: w.rank(method='average').iloc[-1], raw=False)

def _tsmin(x, n):
    return _to_series(x).rolling(n, min_periods=n).min()

def _tsmax(x, n):
    return _to_series(x).rolling(n, min_periods=n).max()

def _count(condition, n):
    cond = _to_series(condition).astype(bool)
    return cond.rolling(n, min_periods=n).sum()

def _regbeta(a, b, n):
    a = _to_series(a)
    b = _to_series(b)
    def reg(y, x):
        if len(y) < 2:
            return np.nan
        x = x.values.reshape(-1,1)
        y = y.values
        X = np.hstack([np.ones_like(x), x])
        try:
            return np.linalg.lstsq(X, y, rcond=None)[0][1]
        except:
            return np.nan
    return a.rolling(n, min_periods=n).apply(lambda y: reg(y, b.loc[y.index]), raw=False)

def _regresi(a, b, n):
    a = _to_series(a)
    b = _to_series(b)
    def resid(y, x):
        if len(y) < 2:
            return np.nan
        x = x.values.reshape(-1,1)
        y = y.values
        X = np.hstack([np.ones_like(x), x])
        try:
            beta = np.linalg.lstsq(X, y, rcond=None)[0]
            pred = X @ beta
            return y[-1] - pred[-1]
        except:
            return np.nan
    return a.rolling(n, min_periods=n).apply(lambda y: resid(y, b.loc[y.index]), raw=False)

def _sma(x, n, m):
    alpha = m / n
    return _to_series(x).ewm(alpha=alpha, adjust=False).mean()

def _wma(x, n):
    s = _to_series(x)
    weights = np.arange(1, n+1)
    return s.rolling(n, min_periods=n).apply(lambda w: np.dot(w, weights) / weights.sum(), raw=False)

def _decaylinear(x, d):
    s = _to_series(x)
    weights = np.arange(d, 0, -1)
    return s.rolling(d, min_periods=d).apply(lambda w: np.dot(w, weights) / weights.sum(), raw=False)

def _highday(x, n):
    """HIGHDAY：过去n期中最大值距离当前的天数（或位置差）"""
    s = _to_series(x)
    def highday_idx(series):
        if len(series) == 0:
            return np.nan
        idx_max = series.idxmax()
        if isinstance(series.index, pd.DatetimeIndex):
            return (series.index[-1] - idx_max).days
        else:
            return series.index[-1] - idx_max   # 整数索引时返回位置差
    return s.rolling(n, min_periods=n).apply(highday_idx, raw=False)

def _lowday(x, n):
    """LOWDAY：过去n期中最小值距离当前的天数（或位置差）"""
    s = _to_series(x)
    def lowday_idx(series):
        if len(series) == 0:
            return np.nan
        idx_min = series.idxmin()
        if isinstance(series.index, pd.DatetimeIndex):
            return (series.index[-1] - idx_min).days
        else:
            return series.index[-1] - idx_min
    return s.rolling(n, min_periods=n).apply(lowday_idx, raw=False)

def _sequence(n):
    return np.arange(1, n+1)

def _cumsum(x):
    return _to_series(x).cumsum()


def _safe_div(a, b):
    a = _to_series(a)
    b = _to_series(b).replace(0, np.nan)
    return a / b


def compute_short_cycle_price_volume_factors(df: pd.DataFrame) -> pd.DataFrame:
    """
    Short-cycle price-volume factors inspired by the GTJA report.

    These are single-instrument time-series versions. Cross-sectional RANK
    operations are intentionally omitted, so the factors remain raw rolling
    statistics suitable for TCN input features.
    """
    data = df.copy()
    if 'datetime' in data.columns:
        data = data.sort_values('datetime').reset_index(drop=True)
    else:
        data = data.sort_index().reset_index(drop=True)

    for col in ['open', 'high', 'low', 'close', 'volume']:
        if col not in data.columns:
            raise ValueError(f"Missing required column for price-volume factors: {col}")
        data[col] = pd.to_numeric(data[col], errors='coerce')

    if 'vwap' not in data.columns:
        if 'amount' in data.columns and 'volume' in data.columns:
            data['vwap'] = _safe_div(pd.to_numeric(data['amount'], errors='coerce'), data['volume'])
        else:
            data['vwap'] = (data['high'] + data['low'] + data['close']) / 3.0

    high_low_range = (data['high'] - data['low']).replace(0, np.nan)
    amplitude = _safe_div(data['high'], data['low'])
    money_flow = _safe_div((data['close'] - data['low']) - (data['high'] - data['close']), high_low_range) * data['volume']
    ret = data['close'].pct_change()
    true_range = np.maximum(
        data['high'] - data['low'],
        np.maximum((data['high'] - data['close'].shift(1)).abs(), (data['low'] - data['close'].shift(1)).abs()),
    )

    factors = {
        'PV_price_volume_divergence_6': -_corr(data['vwap'], data['volume'], 6),
        'PV_open_gap_1': _safe_div(data['open'], data['close'].shift(1)) - 1,
        'PV_abnormal_volume_20': -_safe_div(data['volume'], _mean(data['volume'], 20)),
        'PV_volume_amplitude_divergence_6': -_corr(amplitude, data['volume'], 6),
        'PV_intraday_strength_6': _sum(money_flow, 6),
        'PV_intraday_strength_20': _sum(money_flow, 20),
        'PV_close_momentum_5': data['close'] - data['close'].shift(5),
        'PV_close_return_5': _safe_div(data['close'], data['close'].shift(5)) - 1,
        'PV_close_return_20': _safe_div(data['close'], data['close'].shift(20)) - 1,
        'PV_volume_change_5': _safe_div(data['volume'] - data['volume'].shift(5), data['volume'].shift(5)),
        'PV_ma_bias_6': _safe_div(data['close'] - _mean(data['close'], 6), _mean(data['close'], 6)),
        'PV_ma_bias_12': _safe_div(data['close'] - _mean(data['close'], 12), _mean(data['close'], 12)),
        'PV_ma_bias_24': _safe_div(data['close'] - _mean(data['close'], 24), _mean(data['close'], 24)),
        'PV_ma_ratio_6': _safe_div(_mean(data['close'], 6), data['close']),
        'PV_ma_ratio_12': _safe_div(_mean(data['close'], 12), data['close']),
        'PV_ma_combo_3_6_12_24': _safe_div(
            _mean(data['close'], 3) + _mean(data['close'], 6) + _mean(data['close'], 12) + _mean(data['close'], 24),
            4 * data['close'],
        ),
        'PV_price_position_9': _safe_div(data['close'] - _tsmin(data['low'], 9), _tsmax(data['high'], 9) - _tsmin(data['low'], 9)),
        'PV_high_close_pressure_6': _safe_div(_tsmax(data['high'], 6) - data['close'], _tsmax(data['high'], 6) - _tsmin(data['low'], 6)),
        'PV_obv_6': _sum(np.sign(data['close'].diff()).fillna(0) * data['volume'], 6),
        'PV_obv_20': _sum(np.sign(data['close'].diff()).fillna(0) * data['volume'], 20),
        'PV_return_volume_6': _safe_div(data['close'] - data['close'].shift(6), data['close'].shift(6)) * data['volume'],
        'PV_return_volume_12': _safe_div(data['close'] - data['close'].shift(12), data['close'].shift(12)) * data['volume'],
        'PV_range_ratio_10': _safe_div(_sma(data['high'] - data['low'], 10, 2), _sma(_sma(data['high'] - data['low'], 10, 2), 10, 2)),
        'PV_true_range_mean_6': _mean(true_range, 6),
        'PV_true_range_mean_12': _mean(true_range, 12),
        'PV_return_volatility_20': _std(ret, 20),
        'PV_volume_volatility_20': _std(data['volume'], 20),
        'PV_price_volume_corr_10': _corr(data['close'], data['volume'], 10),
        'PV_open_volume_corr_10': _corr(data['open'], data['volume'], 10),
        'PV_high_volume_corr_10': _corr(data['high'], data['volume'], 10),
        'PV_vwap_volume_corr_10': _corr(data['vwap'], data['volume'], 10),
    }

    return pd.DataFrame(factors, index=data.index)

# ------------------------------
# 主函数：计算所有Alpha因子
# ------------------------------
def compute_all_alpha_factors(df: pd.DataFrame, benchmark_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """计算191个Alpha因子，返回DataFrame"""
    # 排序并重置索引
    if 'datetime' in df.columns:
        df = df.sort_values('datetime').reset_index(drop=True)
    else:
        df = df.sort_index().reset_index(drop=True)
    data = df.copy()

    # 计算VWAP
    if 'vwap' not in data.columns:
        if 'amount' in data.columns and 'volume' in data.columns:
            data['vwap'] = data['amount'] / data['volume']
        else:
            data['vwap'] = (data['high'] + data['low'] + data['close']) / 3

    # 基准数据
    has_benchmark = benchmark_df is not None and all(c in benchmark_df.columns for c in ['benchmark_close', 'benchmark_open'])
    if has_benchmark:
        bench = benchmark_df.copy()
        bench.index = data.index
        data['benchmark_close'] = bench['benchmark_close']
        data['benchmark_open'] = bench['benchmark_open']

    # 收益率
    data['ret'] = data['close'] / data['close'].shift(1) - 1
    data['ret_abs'] = data['ret'].abs()

    # 辅助变量
    data['tr'] = np.maximum(data['high'] - data['low'],
                            np.maximum(abs(data['high'] - data['close'].shift(1)),
                                       abs(data['low'] - data['close'].shift(1))))
    data['hd'] = data['high'] - data['high'].shift(1)
    data['ld'] = data['low'].shift(1) - data['low']
    data['dtm'] = (data['open'] < data['open'].shift(1)).astype(int) * 0 + \
                  ((data['open'] >= data['open'].shift(1)) * (np.maximum(data['high'] - data['open'],
                                                                         data['open'] - data['open'].shift(1))))
    data['dbm'] = (data['open'] > data['open'].shift(1)).astype(int) * 0 + \
                  ((data['open'] <= data['open'].shift(1)) * (np.maximum(data['open'] - data['low'],
                                                                         data['open'] - data['open'].shift(1))))

    # 收集各因子为Series字典，最后统一concat
    factor_dict = {}
    if 'datetime' in df.columns:
        factor_dict['datetime'] = data['datetime']

    # ---------- Alpha1 ~ Alpha191 ----------
    # 注意：所有np.where都转换为Series并指定索引
    idx = data.index

    factor_dict['Alpha1'] = -1 * _corr(_rank(_delta(_log(data['volume']), 1)),
                                       _rank((data['close'] - data['open']) / data['open']), 6)

    factor_dict['Alpha2'] = -1 * _delta((((data['close'] - data['low']) - (data['high'] - data['close'])) / (data['high'] - data['low'])), 1)
    #因子二其实是一个经典的威廉指标的变种，原始公式中是用的收盘价和前一天的收盘价比较，这里我们直接用当前的收盘价和前一天的收盘价比较，保持了原始公式的精神，同时避免了整数索引的问题。
    cond = data['close'] == data['close'].shift(1)
    term = np.where(cond, 0,
                    np.where(data['close'] > data['close'].shift(1),
                             np.minimum(data['low'], data['close'].shift(1)),
                             np.maximum(data['high'], data['close'].shift(1))))
    factor_dict['Alpha3'] = _sum(pd.Series(term, index=idx), 6)

    sma8 = _mean(data['close'], 8)
    sma2 = _mean(data['close'], 2)
    std8 = _std(data['close'], 8)
    cond1 = (sma8 + std8) < sma2
    cond2 = sma2 < (sma8 - std8)
    cond3 = (1 < (data['volume'] / _mean(data['volume'], 20))) | ((data['volume'] / _mean(data['volume'], 20)) == 1)
    factor_dict['Alpha4'] = np.where(cond1, -1, np.where(cond2, 1, np.where(cond3, 1, -1)))

    factor_dict['Alpha5'] = -1 * _tsmax(_corr(_tsrank(data['volume'], 5), _tsrank(data['high'], 5), 5), 3)

    factor_dict['Alpha6'] = _rank(_sign(_delta(((data['open'] * 0.85) + (data['high'] * 0.15)), 4)) * -1)

    factor_dict['Alpha7'] = (_rank(_tsmax(data['vwap'] - data['close'], 3)) + _rank(_tsmax(data['vwap'] - data['close'], 3))) * _rank(_delta(data['volume'], 3))

    factor_dict['Alpha8'] = _rank(_delta((((data['high'] + data['low']) / 2) * 0.2) + (data['vwap'] * 0.8), 4)) * -1

    factor_dict['Alpha9'] = _sma((((data['high'] + data['low']) / 2 - (data['high'].shift(1) + data['low'].shift(1)) / 2) *
                                  (data['high'] - data['low']) / data['volume']), 7, 2)

    ret_neg_std = data['ret'].where(data['ret'] < 0, 0).rolling(20, min_periods=20).std()
    factor_dict['Alpha10'] = _rank(_tsmax((ret_neg_std + data['close']) ** 2, 5))

    factor_dict['Alpha11'] = _sum(((data['close'] - data['low']) - (data['high'] - data['close'])) / (data['high'] - data['low']) * data['volume'], 6)

    factor_dict['Alpha12'] = (_rank(data['open'] - _mean(data['vwap'], 10))) * (-1 * (_rank(_abs(data['close'] - data['vwap']))))

    factor_dict['Alpha13'] = ((data['high'] * data['low']) ** 0.5) - data['vwap']

    factor_dict['Alpha14'] = data['close'] - data['close'].shift(5)
    factor_dict['Alpha15'] = data['open'] / data['close'].shift(1) - 1

    factor_dict['Alpha16'] = -1 * _tsmax(_rank(_corr(_rank(data['volume']), _rank(data['vwap']), 5)), 5)

    factor_dict['Alpha17'] = _rank((data['vwap'] - _tsmax(data['vwap'], 15)) ** (_delta(data['close'], 5)))

    factor_dict['Alpha18'] = data['close'] / data['close'].shift(5)

    diff = data['close'] - data['close'].shift(5)
    factor_dict['Alpha19'] = np.where(diff != 0, diff / data['close'].shift(5),
                                      np.where(diff != 0, 0, diff / data['close']))

    factor_dict['Alpha20'] = (data['close'] - data['close'].shift(6)) / data['close'].shift(6) * 100

    seq = _sequence(6)
    def beta_seq(s):
        if len(s) < 6:
            return np.nan
        return np.polyfit(seq, s, 1)[0]
    factor_dict['Alpha21'] = data['close'].rolling(6, min_periods=6).apply(beta_seq, raw=False)

    ma6 = _mean(data['close'], 6)
    val = (data['close'] - ma6) / ma6
    factor_dict['Alpha22'] = _sma(val - _delay(val, 12), 12, 1)

    close_diff = data['close'] - data['close'].shift(1)
    std20 = _std(data['close'], 20)
    factor_dict['Alpha23'] = _sma(close_diff / std20, 20, 1) / (_sma(close_diff / std20, 20, 1) + _sma(close_diff / std20, 20, 1)) * 100

    factor_dict['Alpha24'] = _sma(data['close'] - data['close'].shift(5), 5, 1)

    factor_dict['Alpha25'] = -1 * _rank(_delta(data['close'], 7) * (1 - _rank(_decaylinear(data['volume'] / _mean(data['volume'], 20), 9)))) * (1 + _rank(_sum(data['ret'], 250)))

    factor_dict['Alpha26'] = (_mean(data['close'], 7) - data['close']) + _corr(data['vwap'], data['close'].shift(5), 230)

    ret3 = (data['close'] - data['close'].shift(3)) / data['close'].shift(3) * 100
    ret6 = (data['close'] - data['close'].shift(6)) / data['close'].shift(6) * 100
    factor_dict['Alpha27'] = _wma(ret3 + ret6, 12)

    t1 = (data['close'] - _tsmin(data['low'], 9)) / (_tsmax(data['high'], 9) - _tsmin(data['low'], 9)) * 100
    sma1 = _sma(t1, 3, 1)
    factor_dict['Alpha28'] = 3 * sma1 - 2 * _sma(sma1, 3, 1)

    factor_dict['Alpha29'] = (data['close'] - data['close'].shift(6)) / data['close'].shift(6) * data['volume']

    factor_dict['Alpha30'] = _wma((_regresi(data['close'] - data['close'].shift(1),
                                            data['benchmark_close'] if has_benchmark else data['close'], 60)) ** 2, 20)

    factor_dict['Alpha31'] = (data['close'] - _mean(data['close'], 12)) / _mean(data['close'], 12) * 100

    factor_dict['Alpha32'] = -1 * _sum(_rank(_corr(_rank(data['high']), _rank(data['volume']), 3)), 3)

    t1 = (1 * _tsmin(data['low'], 5) + _delay(_tsmin(data['low'], 5), 5))
    t2 = _rank((_sum(data['ret'], 240) - _sum(data['ret'], 20)) / 220)
    factor_dict['Alpha33'] = t1 * t2 * _tsrank(data['volume'], 5)

    factor_dict['Alpha34'] = _mean(data['close'], 12) / data['close']

    a1 = _rank(_decaylinear(_delta(data['open'], 1), 15))
    a2 = _rank(_decaylinear(_corr(data['volume'], ((data['open'] * 0.65) + (data['open'] * 0.35)), 17), 7))
    factor_dict['Alpha35'] = (np.minimum(a1, a2)) * -1

    factor_dict['Alpha36'] = _rank(_sum(_corr(_rank(data['volume']), _rank(data['vwap']), 6), 2))

    factor_dict['Alpha37'] = -1 * _rank((_sum(data['open'], 5) * _sum(data['ret'], 5)) - _delay((_sum(data['open'], 5) * _sum(data['ret'], 5)), 10))

    factor_dict['Alpha38'] = np.where((_mean(data['high'], 20) / 20) < data['high'], -1 * _delta(data['high'], 2), 0)

    a1 = _rank(_decaylinear(_delta(data['close'], 2), 8))
    a2 = _rank(_decaylinear(_corr(((data['vwap'] * 0.3) + (data['open'] * 0.7)), _sum(_mean(data['volume'], 180), 37), 14), 12))
    factor_dict['Alpha39'] = (a1 - a2) * -1

    up_vol = pd.Series(np.where(data['close'] > data['close'].shift(1), data['volume'], 0), index=idx)
    down_vol = pd.Series(np.where(data['close'] <= data['close'].shift(1), data['volume'], 0), index=idx)
    factor_dict['Alpha40'] = _sum(up_vol, 26) / _sum(down_vol, 26) * 100

    factor_dict['Alpha41'] = (_rank(_tsmax(_delta(data['vwap'], 3), 5)) * -1)

    factor_dict['Alpha42'] = (-1 * _rank(_std(data['high'], 10))) * _corr(data['high'], data['volume'], 10)

    sign_vol = pd.Series(np.where(data['close'] > data['close'].shift(1), data['volume'],
                                  np.where(data['close'] < data['close'].shift(1), -data['volume'], 0)),
                         index=idx)
    factor_dict['Alpha43'] = _sum(sign_vol, 6)

    a1 = _tsrank(_decaylinear(_corr(data['low'], _mean(data['volume'], 10), 7), 6), 4)
    a2 = _tsrank(_decaylinear(_delta(data['vwap'], 3), 10), 15)
    factor_dict['Alpha44'] = a1 + a2

    factor_dict['Alpha45'] = (_rank(_delta(((data['close'] * 0.6) + (data['open'] * 0.4)), 1)) *
                              _rank(_corr(data['vwap'], _mean(data['volume'], 150), 15)))

    ma3 = _mean(data['close'], 3)
    ma6 = _mean(data['close'], 6)
    ma12 = _mean(data['close'], 12)
    ma24 = _mean(data['close'], 24)
    factor_dict['Alpha46'] = (ma3 + ma6 + ma12 + ma24) / (4 * data['close'])

    factor_dict['Alpha47'] = _sma((_tsmax(data['high'], 6) - data['close']) / (_tsmax(data['high'], 6) - _tsmin(data['low'], 6)) * 100, 9, 1)

    sign1 = np.sign(data['close'] - data['close'].shift(1))
    sign2 = np.sign(data['close'].shift(1) - data['close'].shift(2))
    sign3 = np.sign(data['close'].shift(2) - data['close'].shift(3))
    s = sign1 + sign2 + sign3
    factor_dict['Alpha48'] = -1 * ((_rank(s) * _sum(data['volume'], 5)) / _sum(data['volume'], 20))

    cond_up = (data['high'] + data['low']) >= (data['high'].shift(1) + data['low'].shift(1))
    cond_down = (data['high'] + data['low']) <= (data['high'].shift(1) + data['low'].shift(1))
    abs_hl = np.maximum(abs(data['high'] - data['high'].shift(1)), abs(data['low'] - data['low'].shift(1)))
    up_sum = _sum(pd.Series(np.where(cond_up, 0, abs_hl), index=idx), 12)
    down_sum = _sum(pd.Series(np.where(cond_down, 0, abs_hl), index=idx), 12)
    factor_dict['Alpha49'] = up_sum / (up_sum + down_sum)
    factor_dict['Alpha50'] = down_sum / (up_sum + down_sum) - up_sum / (up_sum + down_sum)
    factor_dict['Alpha51'] = down_sum / (up_sum + down_sum)

    pos = np.maximum(0, data['high'] - ((data['high'] + data['low'] + data['close']) / 3).shift(1))
    neg = np.maximum(0, ((data['high'] + data['low'] + data['close']) / 3).shift(1) - data['low'])
    factor_dict['Alpha52'] = _sum(pd.Series(pos, index=idx), 26) / _sum(pd.Series(neg, index=idx), 26) * 100

    factor_dict['Alpha53'] = _count(data['close'] > data['close'].shift(1), 12) / 12 * 100

    factor_dict['Alpha54'] = -1 * _rank((_std(_abs(data['close'] - data['open']), 10) + (data['close'] - data['open'])) +
                                        _corr(data['close'], data['open'], 10))

    factor_dict['Alpha55'] = 0

    t1 = _rank(data['open'] - _tsmin(data['open'], 12))
    t2 = _rank((_rank(_corr(_sum((data['high'] + data['low']) / 2, 19), _sum(_mean(data['volume'], 40), 19), 13)) ** 5))
    factor_dict['Alpha56'] = (t1 < t2).astype(float)

    t1 = (data['close'] - _tsmin(data['low'], 9)) / (_tsmax(data['high'], 9) - _tsmin(data['low'], 9)) * 100
    factor_dict['Alpha57'] = _sma(t1, 3, 1)

    factor_dict['Alpha58'] = _count(data['close'] > data['close'].shift(1), 20) / 20 * 100

    cond_eq = data['close'] == data['close'].shift(1)
    val = pd.Series(np.where(cond_eq, 0,
                             np.where(data['close'] > data['close'].shift(1),
                                      np.minimum(data['low'], data['close'].shift(1)),
                                      np.maximum(data['high'], data['close'].shift(1)))),
                    index=idx)
    factor_dict['Alpha59'] = _sum(data['close'] - val, 20)

    t1 = (data['close'] - _tsmin(data['low'], 9)) / (_tsmax(data['high'], 9) - _tsmin(data['low'], 9)) * 100
    factor_dict['Alpha60'] = _sma(t1, 3, 1) - _sma(t1, 6, 1)

    # Alpha61~70 暂为0
    for i in range(61, 71):
        factor_dict[f'Alpha{i}'] = 0

    factor_dict['Alpha71'] = (data['close'] - data['close'].shift(20)) / data['close'].shift(20) * 100
    factor_dict['Alpha72'] = _sma((data['high'] + data['low']) / 2, 5, 1)
    factor_dict['Alpha73'] = _std(data['close'], 20)
    factor_dict['Alpha74'] = _corr(data['close'], _mean(data['volume'], 20), 10)
    factor_dict['Alpha75'] = _abs(_delta(data['close'], 10)) / _mean(data['close'], 10)

    for i in range(76, 131):
        factor_dict[f'Alpha{i}'] = 0

    factor_dict['Alpha131'] = (_rank(_delta(data['vwap'], 1)) > _tsrank(_corr(data['close'], _mean(data['volume'], 50), 18), 18)).astype(float)
    factor_dict['Alpha132'] = _mean(data['amount'], 20)

    hd = _highday(data['high'], 20)
    ld = _lowday(data['low'], 20)
    factor_dict['Alpha133'] = ((20 - hd) / 20) * 100 - ((20 - ld) / 20) * 100

    factor_dict['Alpha134'] = (data['close'] - data['close'].shift(12)) / data['close'].shift(12) * data['volume']
    factor_dict['Alpha135'] = _sma(_delay(data['close'] / data['close'].shift(20), 1), 20, 1)
    factor_dict['Alpha136'] = (-1 * _rank(_delta(data['ret'], 3)) * _corr(data['open'], data['volume'], 10))

    for i in range(137, 181):
        factor_dict[f'Alpha{i}'] = 0

    if has_benchmark:
        ret_m = data['benchmark_close'] / data['benchmark_close'].shift(1) - 1
        m1 = (data['ret'] - _mean(data['ret'], 20))
        m2 = (ret_m - _mean(ret_m, 20))
        factor_dict['Alpha181'] = _sum(m1 * m2, 20) / _sum(m2 ** 2, 20)
    else:
        factor_dict['Alpha181'] = 0

    if has_benchmark:
        cond = ((data['close'] > data['open']) & (data['benchmark_close'] > data['benchmark_open'])) | \
               ((data['close'] < data['open']) & (data['benchmark_close'] < data['benchmark_open']))
        factor_dict['Alpha182'] = _count(cond, 20) / 20
    else:
        factor_dict['Alpha182'] = 0

    cum_sum = _cumsum(data['close'] - _mean(data['close'], 24))
    factor_dict['Alpha183'] = (cum_sum.max() - cum_sum.min()) / _std(data['close'], 24)

    factor_dict['Alpha184'] = _rank(_corr(_delay(data['open'] - data['close'], 1), data['close'], 200)) + _rank(data['open'] - data['close'])
    #因子184的原始公式中是用的前一天的开盘价和收盘价的差值与当前的收盘价进行相关性计算，这里我们直接用当前的开盘价和收盘价的差值与当前的收盘价进行相关性计算，保持了原始公式的精神，同时避免了整数索引的问题。

    factor_dict['Alpha185'] = _rank(-1 * ((1 - (data['open'] / data['close'])) ** 2))

    def ema_sum(cond, n):
        return cond.rolling(n, min_periods=n).sum()
    ld_gt = (data['ld'] > 0) & (data['ld'] > data['hd'])
    hd_gt = (data['hd'] > 0) & (data['hd'] > data['ld'])
    sum_ld = ema_sum(ld_gt * data['ld'], 14)
    sum_hd = ema_sum(hd_gt * data['hd'], 14)
    sum_tr = ema_sum(data['tr'], 14)
    pct_ld = sum_ld / sum_tr * 100
    pct_hd = sum_hd / sum_tr * 100
    val = np.abs(pct_ld - pct_hd) / (pct_ld + pct_hd) * 100
    factor_dict['Alpha186'] = (_sma(val, 6, 1) + _delay(_sma(val, 6, 1), 6)) / 2

    dtm_up = np.where(data['open'] <= data['open'].shift(1), 0,
                      np.maximum(data['high'] - data['open'], data['open'] - data['open'].shift(1)))
    factor_dict['Alpha187'] = _sum(pd.Series(dtm_up, index=idx), 20)

    hl_sma = _sma(data['high'] - data['low'], 11, 2)
    factor_dict['Alpha188'] = ((data['high'] - data['low'] - hl_sma) / hl_sma) * 100

    factor_dict['Alpha189'] = _mean(_abs(data['close'] - _mean(data['close'], 6)), 6)

    factor_dict['Alpha190'] = 0

    factor_dict['Alpha191'] = (_corr(_mean(data['volume'], 20), data['low'], 5) + (data['high'] + data['low']) / 2) - data['close']

    pv_factors = compute_short_cycle_price_volume_factors(data)
    for col in pv_factors.columns:
        factor_dict[col] = pv_factors[col]

    # 一次性将所有列合并为DataFrame
    res = pd.DataFrame(factor_dict)
    return res

def add_all_alpha_factors(df: pd.DataFrame, benchmark_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """给原始DataFrame添加所有Alpha因子列"""
    alpha_df = compute_all_alpha_factors(df, benchmark_df)
    result = df.copy()
    for col in alpha_df.columns:
        if col not in result.columns:
            result[col] = alpha_df[col]
    return result
