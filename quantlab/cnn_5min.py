from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from .cnn_stock import (
    StockCNN,
    _block_ic,
    _eq_metrics,
    _metrics_reg,
    _train_one,
    _weekly_backtest,
    spearman,
)
from .config import load_settings
from .utils import now_iso, to_native, write_json


FEATURES_5M = {
    "ret_1": "1根5分钟收益", "ret_2": "2根收益", "ret_4": "4根(20分钟)收益", "ret_8": "8根(40分钟)收益",
    "ret_12": "12根(1小时)收益", "ret_16": "16根收益",
    "gap": "跳空(开/前收−1)", "intraday_ret": "K线内收益(收/开−1)", "hl_range": "振幅(高−低)/收",
    "close_pos": "收盘位于K线位置", "upper_wick": "上影/振幅", "lower_wick": "下影/振幅",
    "vol_ratio_20": "量/20均量", "amt_ratio_20": "成交额/20均额", "vol_20": "20根收益波动",
    "rsi_14": "RSI14(/100)", "macd_hist": "MACD柱/价格", "atr_14": "ATR14/价格",
    "bb_pctb": "布林%B(20,2)", "ma20_gap": "价格/MA20−1", "ma60_gap": "价格/MA60−1",
    "ma120_gap": "价格/MA120−1", "rsv_20": "20根RSV", "maxdd_20": "20根最大回撤(正)",
    "pv_high_close_pressure_6": "PV:6根高点回落压力", "pv_ma_ratio_6": "PV:6均线/现价",
    "pv_intraday_strength_6": "PV:6根日内资金强度", "pv_close_momentum_5": "PV:5根价格动量",
    "pv_ma_bias_24": "PV:24根均线偏离", "pv_return_volume_12": "PV:12根收益×成交量",
    "mkt_ret_1d": "沪深300上一交易日收益", "mkt_ret_5d": "沪深300前5日收益",
    "mkt_vol_20d": "沪深300 20日年化波动", "minute_frac": "日内时间位置(0~1)",
    "is_open_bar": "是否开盘首根(09:35)", "is_close_bar": "是否收盘末根(15:00)",
}


def _features_5m_long(bars: pd.DataFrame, idx_daily: pd.Series) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    b = bars.set_index("datetime").sort_index()
    o, h, l, c, v, a = (b[x].astype(float) for x in ("open", "high", "low", "close", "volume", "amount"))
    r = c.pct_change()
    f: dict[str, pd.Series] = {}
    f["ret_1"] = r
    for n in (2, 4, 8, 12, 16):
        f[f"ret_{n}"] = c / c.shift(n) - 1
    f["gap"] = o / c.shift(1) - 1
    f["intraday_ret"] = c / o - 1
    f["hl_range"] = (h - l) / c
    f["close_pos"] = (c - l) / (h - l + 1e-12)
    f["upper_wick"] = (h - np.maximum(o, c)) / (h - l + 1e-12)
    f["lower_wick"] = (np.minimum(o, c) - l) / (h - l + 1e-12)
    f["vol_ratio_20"] = v / (v.rolling(20, min_periods=10).mean() + 1e-12)
    f["amt_ratio_20"] = a / (a.rolling(20, min_periods=10).mean() + 1e-12)
    f["vol_20"] = r.rolling(20, min_periods=10).std()
    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14, min_periods=7).mean()
    loss = (-delta.clip(upper=0)).rolling(14, min_periods=7).mean()
    f["rsi_14"] = (100.0 - 100.0 / (1.0 + gain / loss.replace(0, np.nan))) / 100.0
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False).mean()
    f["macd_hist"] = (dif - dea) / c
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    f["atr_14"] = tr.rolling(14, min_periods=7).mean() / c
    ma20 = c.rolling(20, min_periods=10).mean()
    sd20 = c.rolling(20, min_periods=10).std(ddof=1)
    f["bb_pctb"] = (c - (ma20 - 2 * sd20)) / (4 * sd20 + 1e-12)
    f["ma20_gap"] = c / ma20 - 1
    f["ma60_gap"] = c / c.rolling(60, min_periods=30).mean() - 1
    f["ma120_gap"] = c / c.rolling(120, min_periods=60).mean() - 1
    f["rsv_20"] = (c - l.rolling(20, min_periods=10).min()) / (h.rolling(20, min_periods=10).max() - l.rolling(20, min_periods=10).min() + 1e-12)
    roll_max = c.rolling(20, min_periods=10).max()
    f["maxdd_20"] = -(c / roll_max - 1).rolling(20, min_periods=10).min()
    # Reuse the six PV factors selected by the existing TCN factor diagnostics.
    hh6, ll6 = h.rolling(6, min_periods=6).max(), l.rolling(6, min_periods=6).min()
    f["pv_high_close_pressure_6"] = (hh6 - c) / (hh6 - ll6 + 1e-12)
    f["pv_ma_ratio_6"] = c.rolling(6, min_periods=6).mean() / c
    hlr = (h - l).replace(0, np.nan)
    money_flow = ((c - l) - (h - c)) / hlr * v
    f["pv_intraday_strength_6"] = money_flow.rolling(6, min_periods=6).sum()
    f["pv_close_momentum_5"] = c - c.shift(5)
    m24 = c.rolling(24, min_periods=24).mean()
    f["pv_ma_bias_24"] = c / m24 - 1
    f["pv_return_volume_12"] = (c - c.shift(12)) / c.shift(12) * v
    # Daily market state known before the bar's date (strictly lagged).
    ret_d = idx_daily.pct_change()
    mkt = pd.DataFrame(
        {
            "mkt_ret_1d": ret_d.shift(1),
            "mkt_ret_5d": (idx_daily / idx_daily.shift(5) - 1).shift(1),
            "mkt_vol_20d": (ret_d.rolling(20, min_periods=10).std() * np.sqrt(252.0)).shift(1),
        },
        index=idx_daily.index,
    )
    mkt.index = pd.to_datetime(mkt.index)
    for col in mkt.columns:
        f[col] = mkt[col].reindex(b.index.normalize()).to_numpy()
    minutes = pd.Series(b.index.hour * 60 + b.index.minute, index=b.index, dtype=float)
    f["minute_frac"] = ((minutes - 9 * 60 - 30) / 240.0).clip(0, 1)
    f["is_open_bar"] = ((b.index.hour == 9) & (b.index.minute == 35)).astype(float)
    f["is_close_bar"] = ((b.index.hour == 15) & (b.index.minute == 0)).astype(float)
    feat = pd.DataFrame(f, index=b.index).replace([np.inf, -np.inf], np.nan)
    # benchmark series for backtest: daily CSI300 forward-filled onto bars
    bench = idx_daily.copy()
    bench.index = pd.to_datetime(bench.index)
    mkt_bar = bench.reindex(mkt_bar_index := b.index.normalize()).ffill()
    mkt_series = pd.Series(mkt_bar.to_numpy(), index=b.index)
    return feat, c, mkt_series


def build_cnn_5min_long(
    symbol: str = "002130",
    root: str | Path | None = None,
    *,
    window: int = 36,
    horizon: int = 6,
    epochs: int = 30,
    seeds: tuple[int, ...] = (42, 202, 777),
    device: str = "auto",
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    import torch
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_squared_error

    t0 = time.time()
    settings = load_settings(root)
    paths = settings["paths"]
    repo = paths.root
    stock_dir = repo / symbol / "intraday"
    data_path = stock_dir / "data" / f"{symbol}_5min_long_2020_2026.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"缺少用户提供的长历史5分钟数据：{data_path}")
    out_reports, out_models = stock_dir / "5min" / "reports", stock_dir / "5min" / "models"
    for d in (out_reports, out_models):
        d.mkdir(parents=True, exist_ok=True)
    bars = pd.read_csv(data_path, parse_dates=["datetime"])
    conn = sqlite3.connect(paths.db_path)
    try:
        idx = pd.read_sql_query("SELECT date, close FROM index_daily WHERE index_code='000300' ORDER BY date", conn)
    finally:
        conn.close()
    idx["date"] = pd.to_datetime(idx["date"])
    idx_daily = idx.set_index("date")["close"].astype(float)
    feat, close, mkt = _features_5m_long(bars, idx_daily)
    feat = feat.dropna(axis=1, how="all")
    feats = list(feat.columns)
    dates = feat.index
    feat.to_csv(stock_dir / "data" / "features_5min_long.csv", encoding="utf-8-sig", index_label="datetime")
    arr = feat.to_numpy(dtype=float)
    idxs = np.arange(window - 1, len(feat) - horizon - 1)
    # target: t signal -> t+1 bar close execution -> hold horizon bars -> t+1+horizon close
    fwd = close.shift(-(horizon + 1)) / close.shift(-1) - 1.0
    y = fwd.iloc[idxs].to_numpy(dtype=float)
    s_dates = pd.DatetimeIndex(dates[idxs])
    train_mask = s_dates < pd.Timestamp("2024-01-01")
    val_mask = (s_dates >= pd.Timestamp("2024-01-01")) & (s_dates < pd.Timestamp("2025-01-01"))
    test_mask = s_dates >= pd.Timestamp("2025-01-01")
    # Build X after masks to save memory: training windows only need fill/standardization stats from train rows.
    def raw_windows(mask):
        ii = idxs[mask]
        return np.stack([arr[i - window + 1 : i + 1].T for i in ii], axis=0).astype(np.float32)
    Xtr_raw = raw_windows(train_mask)
    Xva_raw = raw_windows(val_mask)
    Xte_raw = raw_windows(test_mask)
    # median fill & standardization fitted ONLY on training rows
    tr_med = np.nanmedian(Xtr_raw, axis=(0, 2), keepdims=True)
    tr_med = np.where(np.isfinite(tr_med), tr_med, 0.0)
    def filln(a):
        return np.where(np.isfinite(a), a, tr_med).astype(np.float32)
    Xtr_raw, Xva_raw, Xte_raw = filln(Xtr_raw), filln(Xva_raw), filln(Xte_raw)
    tr_mean = Xtr_raw.mean(axis=(0, 2), keepdims=True)
    tr_std = Xtr_raw.std(axis=(0, 2), keepdims=True)
    tr_std = np.where(np.isfinite(tr_std) & (tr_std > 1e-9), tr_std, 1.0)
    def stand(a):
        return np.clip((a - tr_mean) / tr_std, -5.0, 5.0).astype(np.float32)
    Xtr, Xva, Xte = stand(Xtr_raw), stand(Xva_raw), stand(Xte_raw)
    ytr_raw, yva_raw, yte_raw = y[train_mask], y[val_mask], y[test_mask]
    dates_tr, dates_va, dates_te = s_dates[train_mask], s_dates[val_mask], s_dates[test_mask]
    lo, hi = np.quantile(ytr_raw, [0.005, 0.995])
    y_mu, y_sd = float(np.clip(ytr_raw, lo, hi).mean()), (float(np.clip(ytr_raw, lo, hi).std(ddof=1)) or 1.0)
    def ystd(a):
        return ((np.clip(a, lo, hi) - y_mu) / y_sd).astype(np.float32)
    ytr, yva = ystd(ytr_raw), ystd(yva_raw)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    log(f"[cnn5m] {symbol} 5分钟长历史：bars={len(bars)} 特征={len(feats)} 窗口={window} 目标{horizon}根；样本 train={len(Xtr)} val={len(Xva)} test={len(Xte)}；设备={device}")
    models, histories, seed_metrics, val_preds, test_preds = [], [], [], [], []
    for seed in seeds:
        model, hist, info = _train_one(
            seed, Xtr, ytr, Xva, yva, epochs=epochs, batch_size=256, lr=1e-3,
            weight_decay=1e-4, patience=6, device=device, channels=32, dropout=0.15,
        )
        models.append(model)
        histories.append(hist)
        with torch.no_grad():
            vp = model(torch.tensor(Xva, dtype=torch.float32, device=device)).cpu().numpy() * y_sd + y_mu
            tp = model(torch.tensor(Xte, dtype=torch.float32, device=device)).cpu().numpy() * y_sd + y_mu
        val_preds.append(vp)
        test_preds.append(tp)
        seed_metrics.append({"seed": seed, **info, "val_ic": round(spearman(vp, yva_raw), 4), "test_ic": round(spearman(tp, yte_raw), 4), "test": _metrics_reg(tp, yte_raw)})
        log(f"[cnn5m] seed {seed}: best_epoch={info['best_epoch']} val_ic={spearman(vp, yva_raw):.3f} test_ic={spearman(tp, yte_raw):.3f}")
    vp_ens, tp_ens = np.mean(val_preds, axis=0), np.mean(test_preds, axis=0)
    const_pred = np.full(len(yte_raw), float(np.mean(ytr_raw)))
    baselines = {"constant_train_mean": {"test": _metrics_reg(const_pred, yte_raw), "val": _metrics_reg(np.full(len(yva_raw), float(np.mean(ytr_raw))), yva_raw)}}
    def ridge_feats(Xa):
        return np.concatenate([Xa[:, :, -1], Xa[:, :, -20:].mean(axis=2), Xa[:, :, -20:].std(axis=2)], axis=1)
    Rtr, Rva, Rte = ridge_feats(Xtr), ridge_feats(Xva), ridge_feats(Xte)
    best_alpha, best_val, rm = None, float("inf"), None
    for alpha in (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0):
        cand = Ridge(alpha=alpha).fit(Rtr, ytr)
        vmse = float(mean_squared_error(yva, cand.predict(Rva)))
        if vmse < best_val:
            best_val, best_alpha, rm = vmse, alpha, cand
    rvp, rtp = rm.predict(Rva) * y_sd + y_mu, rm.predict(Rte) * y_sd + y_mu
    baselines["ridge"] = {"alpha": best_alpha, "val": _metrics_reg(rvp, yva_raw), "test": _metrics_reg(rtp, yte_raw)}
    if "ret_4" in feats:
        i4 = feats.index("ret_4")
        mom_te = Xte[:, i4, -1] * float(tr_std[0, i4, 0]) + float(tr_mean[0, i4, 0])
        mom_va = Xva[:, i4, -1] * float(tr_std[0, i4, 0]) + float(tr_mean[0, i4, 0])
        baselines["momentum_4bars"] = {"test": _metrics_reg(mom_te, yte_raw), "val": _metrics_reg(mom_va, yva_raw), "note": "past 4 bars return; not fitted"}
    # permutation importance on a 4000-sample validation subsample (speed)
    rng = np.random.default_rng(7)
    sub = np.sort(rng.choice(len(Xva), size=min(4000, len(Xva)), replace=False))
    Xva_sub, yva_sub = Xva[sub], yva[sub]
    def ens_mse(Xv):
        with torch.no_grad():
            outs = [m(torch.tensor(Xv, dtype=torch.float32, device=device)).cpu().numpy() for m in models]
        return float(np.mean((np.mean(outs, axis=0) - yva_sub) ** 2))
    base_mse = ens_mse(Xva_sub)
    imp_rows = []
    for j, fname in enumerate(feats):
        gains = []
        for _ in range(2):
            Xp = Xva_sub.copy()
            Xp[:, j, :] = Xva_sub[rng.permutation(len(Xva_sub)), j, :]
            gains.append(ens_mse(Xp) - base_mse)
        imp_rows.append({"feature": fname, "label": FEATURES_5M.get(fname, fname), "importance": round(float(np.mean(gains)), 6), "std": round(float(np.std(gains)), 6)})
    imp_rows.sort(key=lambda x: -x["importance"])
    test_metric = _metrics_reg(tp_ens, yte_raw)
    val_metric = _metrics_reg(vp_ens, yva_raw)
    block_ic = _block_ic(tp_ens, yte_raw, horizon)
    pred_df = pd.DataFrame({"datetime": dates_te.strftime("%Y-%m-%d %H:%M:%S"), "pred_6bar": tp_ens.round(6), "actual_6bar": yte_raw.round(6)})
    pred_df["direction_hit"] = (np.sign(pred_df["pred_6bar"]) == np.sign(pred_df["actual_6bar"])).astype(int)
    pred_df.to_csv(out_reports / "predictions_test.csv", index=False, encoding="utf-8-sig")
    ppy = 48.0 * 252.0  # 5-minute bars: 48 bars per trading day
    eq_df, bt = _weekly_backtest(dates_te, dict(zip(pred_df["datetime"], pred_df["pred_6bar"])), dates, close, mkt, threshold=0.0, step=horizon, key_fmt="%Y-%m-%d %H:%M:%S", periods_per_year=ppy)
    if not eq_df.empty:
        eq_df.reset_index().to_csv(out_reports / "equity_test.csv", index=False, encoding="utf-8-sig")
    bt_metrics = bt.pop("_metrics", {})
    baseline_backtests: dict[str, Any] = {}
    for bname, bpred in (("ridge", rtp), ("momentum_4bars", mom_te)):
        _eq_b, _bt_b = _weekly_backtest(dates_te, dict(zip(pred_df["datetime"], bpred)), dates, close, mkt, threshold=0.0, step=horizon, key_fmt="%Y-%m-%d %H:%M:%S", periods_per_year=ppy)
        _bm = _bt_b.pop("_metrics", {})
        baseline_backtests[bname] = {"metrics": _bm, "exposure_pct": _bt_b.get("exposure_pct"), "switches": _bt_b.get("switches")}
    for seed, m in zip(seeds, models):
        torch.save(m.state_dict(), out_models / f"seed{seed}.pt")
    pd.DataFrame(imp_rows).to_csv(out_reports / "feature_importance.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{"seed": seeds[i], **h} for i, hist in enumerate(histories) for h in hist]).to_csv(out_reports / "training_history.csv", index=False, encoding="utf-8-sig")
    payload = to_native(
        {
            "meta": {
                "title": f"单股 5分钟 CNN 实验 · {symbol}（使用本地长历史分钟数据）",
                "subtitle": "2020-01-02~2026-12-21（可获得的最早→现在），81,072根5分钟K线；36根窗口→未来6根(30分钟)收益；t+1根收盘执行",
                "as_of": "2026-12-21", "generated_at": now_iso(), "symbol": symbol, "scale": 5,
                "source_note": "2020-01-02~2026-05-22 初始来自用户 D:\\pycharm\\00沃尔核材\\TCN\\sz.002130_5min_20260524_021345.csv；为延伸到2026-12-21，用Baostock（adjustflag=2前复权）重抓2020-01-02~2026-12-21全量81,072根（2017–2019查询返回0行，2020-01-02是最早可得）；原始用户文件另存 data/002130_5min_user_20200102_20260522.csv，Baostock全量存 data/002130_5min_baostock_20200102_20261221.csv。1分钟仅2026-05-22单日240根，不足以训练。",
                "disclaimer": "这是对'日线不对'的第二次修订：使用用户本地5分钟长历史（此前免费Sina接口只有1023根）。仍为单股、单一路径，不构成投资建议；结果需与baseline比较，不保证可交易。",
            },
            "data": {
                "bars": int(len(bars)), "days": int(bars["datetime"].dt.date.nunique()), "start": str(bars["datetime"].iloc[0]), "end": str(bars["datetime"].iloc[-1]),
                "n_features": len(feats), "features": feats, "window_bars": window, "horizon_bars": horizon,
                "label": f"close[t+{horizon + 1}]/close[t+1]−1：t根信号，t+1根收盘执行，持有{horizon}根（5分钟×6=30分钟）",
                "reused_from_user": ["initial 5min OHLCV long history (2020-01~2026-05, extended via Baostock to 2026-12-21)", "TCN factor diagnostics selected 6 PV factors: PV_high_close_pressure_6, PV_ma_ratio_6, PV_intraday_strength_6, PV_close_momentum_5, PV_ma_bias_24, PV_return_volume_12"],
            },
            "splits": {
                "train": {"start": str(dates_tr[0]), "end": str(dates_tr[-1]), "n": int(len(Xtr))},
                "val": {"start": str(dates_va[0]), "end": str(dates_va[-1]), "n": int(len(Xva))},
                "test": {"start": str(dates_te[0]), "end": str(dates_te[-1]), "n": int(len(Xte))},
            },
            "model": {"type": "1D-CNN + BN + MaxPool + GAP", "channels": 32, "dropout": 0.15, "params": int(sum(p.numel() for p in models[0].parameters())), "seeds": list(seeds), "epochs_max": epochs, "early_stopping_patience": 6, "optimizer": "AdamW(lr=1e-3, weight_decay=1e-4)", "batch_size": 256, "device": device, "train_seconds": round(time.time() - t0, 1)},
            "metrics": {"validation": val_metric, "test": test_metric, "test_block_ic": block_ic, "seed_metrics": seed_metrics, "baselines": baselines},
            "backtest": {"rule": f"测试集每{horizon}根取信号；预测未来{horizon}根收益>0做多，否则现金；t信号→t+1根收盘执行；持有到下一执行根；买7.5bp/卖12.5bp；只多/现金；无杠杆", **bt, "metrics": bt_metrics},
            "baseline_backtests": baseline_backtests,
            "feature_importance": {"method": "validation 4000-sample subsample, ensemble MSE increase (2 shuffles)", "top": imp_rows[:15], "all": imp_rows},
            "latest_predictions": pred_df.tail(8).to_dict("records"),
            "findings": [
                f"5分钟数据从可获得的最早2020-01-02延伸到2026-12-21（Baostock前复权）：{len(bars)}根 / {bars['datetime'].dt.date.nunique()}个交易日；train/val/test={len(Xtr)}/{len(Xva)}/{len(Xte)}。",
                f"测试集 CNN集成 Spearman={test_metric.get('spearman')}、方向准确率={test_metric.get('direction_accuracy')}、R²={test_metric.get('r2')}、n={test_metric.get('n')}；块IC={block_ic.get('spearman')}（t={block_ic.get('t_stat')}）。",
                f"对照：4根动量IC={baselines.get('momentum_4bars',{}).get('test',{}).get('spearman')}；Ridge验证IC={baselines.get('ridge',{}).get('val',{}).get('spearman')}→测试IC={baselines.get('ridge',{}).get('test',{}).get('spearman')}。",
                f"策略测试期总收益={bt_metrics.get('strategy',{}).get('total_return')} vs 买入持有={bt_metrics.get('buy_hold',{}).get('total_return')} vs 沪深300={bt_metrics.get('csi300',{}).get('total_return')}；暴露={bt.get('exposure_pct')}%，切换={bt.get('switches')}。",
                "与用户原有TCN实验的区别：TCN主要预测价格水平（高R²但RMSE不如last-close基线）；本实验预测未来30分钟收益并与常数/动量/Ridge对比，避免价格水平带来的伪R²。",
            ],
            "limitations": [
                "5分钟数据2020-01-02~2026-05-22来自用户本地TCN文件夹，2026-05-25~2026-12-21通过Baostock补全；2017–2019及更早查询0行，2020-01-02为最早可得；非实时/tick数据。",
                "单股单路径；5分钟收益信噪比极低、微观结构噪声大；未考虑涨跌停/停牌/整手/最低佣金/冲击成本；成本按7.5bp买/12.5bp卖假设，5分钟调仓频率下成本可能被低估。",
                "测试期2025-01~2026-05包含沃尔核材大幅上涨与回落，单一路径不能外推。",
                "特征/标准化/早停只用训练集与验证集；但超参数（窗口/epoch/通道等）未做嵌套CV，仍有研究自由度偏差。",
                "未用tick/盘口/逐笔数据；5分钟内的价格路径与订单流信息缺失。",
                "不构成投资建议；不改变沃尔核材 PIT 双项待验证、仓位需控制的判断。",
            ],
            "files": {"predictions": f"{symbol}/intraday/5min/reports/predictions_test.csv", "equity": f"{symbol}/intraday/5min/reports/equity_test.csv", "json": f"{symbol}/intraday/5min/reports/cnn_5min_report.json", "models": [f"{symbol}/intraday/5min/models/seed{s}.pt" for s in seeds], "features": f"{symbol}/intraday/data/features_5min_long.csv"},
        }
    )
    write_json(out_reports / "cnn_5min_report.json", payload)
    write_json(stock_dir / "5min" / "config.json", {"symbol": symbol, "as_of": "2026-12-21", "window": window, "horizon": horizon, "splits": payload["splits"], "model": payload["model"], "features": feats, "data_source": "Baostock 5min 2020-01-02~2026-12-21 (earliest available) + user initial file; current前复权"})
    log(f"[cnn5m] 完成：test_ic={test_metric.get('spearman')} 方向={test_metric.get('direction_accuracy')} 策略={bt_metrics.get('strategy',{}).get('total_return')} 买持={bt_metrics.get('buy_hold',{}).get('total_return')} 耗时{round(time.time()-t0,1)}s")
    return payload
