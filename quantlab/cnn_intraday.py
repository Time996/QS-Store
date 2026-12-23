from __future__ import annotations

import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import requests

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


INTRA_FEATURES = {
    "ret_1": "1根K线收益", "ret_2": "2根K线收益", "ret_4": "4根K线收益", "ret_8": "8根K线收益",
    "gap": "跳空(开/前收−1)", "intraday_ret": "K线内收益(收/开−1)", "hl_range": "振幅(高−低)/收",
    "close_pos": "收盘位于K线位置", "upper_wick": "上影/振幅", "lower_wick": "下影/振幅",
    "vol_ratio_20": "量/20均量", "amt_ratio_20": "成交额/20均额", "vol_20": "20根收益波动",
    "rsi_14": "RSI14(/100)", "macd_hist": "MACD柱/价格", "atr_14": "ATR14/价格",
    "bb_pctb": "布林%B(20,2)", "ma20_gap": "价格/MA20−1", "ma60_gap": "价格/MA60−1",
    "rsv_20": "20根RSV", "maxdd_20": "20根最大回撤(正)", "mkt_ret_1": "沪深300同频1根收益",
    "mkt_ret_4": "沪深300同频4根收益", "mkt_vol_20": "沪深300同频20根波动",
    "rel_ret_4": "4根相对沪深300超额", "minute_frac": "日内时间位置(0~1)",
    "is_open_bar": "是否开盘首根", "is_close_bar": "是否收盘末根",
}


def fetch_sina_minute(symbol: str, scale: int, datalen: int = 1023) -> pd.DataFrame:
    """Fetch free Sina minute K-lines (scale 5/15/30/60; datalen capped near 1023)."""
    url = f"https://quotes.sina.cn/cn/api/jsonp_v2.php/var%20x/CN_MarketDataService.getKLineData?symbol={symbol}&scale={scale}&ma=no&datalen={datalen}"
    r = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0", "Referer": "https://finance.sina.com.cn/"})
    r.raise_for_status()
    m = re.search(r"var x\((.*)\);?", r.text, re.S)
    if not m:
        raise RuntimeError(f"Sina minute response parse failed for {symbol} {scale}m: {r.text[:120]}")
    rows = json.loads(m.group(1))
    if not rows:
        raise RuntimeError(f"empty Sina minute data for {symbol} {scale}m")
    df = pd.DataFrame(rows)
    df = df.rename(columns={"day": "datetime"})
    df["datetime"] = pd.to_datetime(df["datetime"])
    for c in ("open", "high", "low", "close", "volume", "amount"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"]).sort_values("datetime").drop_duplicates("datetime").reset_index(drop=True)
    return df


def _features_from_60m(bars: pd.DataFrame, bench: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    b = bars.set_index("datetime").sort_index()
    bm = bench.set_index("datetime").sort_index().reindex(b.index).ffill()
    o, h, l, c, v, a = (b[x].astype(float) for x in ("open", "high", "low", "close", "volume", "amount"))
    c_m = bm["close"].astype(float)
    r = c.pct_change()
    mr = c_m.pct_change()
    f: dict[str, pd.Series] = {}
    f["ret_1"] = r
    f["ret_2"] = c / c.shift(2) - 1
    f["ret_4"] = c / c.shift(4) - 1
    f["ret_8"] = c / c.shift(8) - 1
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
    f["rsv_20"] = (c - l.rolling(20, min_periods=10).min()) / (h.rolling(20, min_periods=10).max() - l.rolling(20, min_periods=10).min() + 1e-12)
    roll_max = c.rolling(20, min_periods=10).max()
    f["maxdd_20"] = -(c / roll_max - 1).rolling(20, min_periods=10).min()
    f["mkt_ret_1"] = mr
    f["mkt_ret_4"] = c_m / c_m.shift(4) - 1
    f["mkt_vol_20"] = mr.rolling(20, min_periods=10).std()
    f["rel_ret_4"] = f["ret_4"] - f["mkt_ret_4"]
    minutes = b.index.hour * 60 + b.index.minute
    minute_series = pd.Series(minutes, index=b.index, dtype=float)
    f["minute_frac"] = ((minute_series - 9 * 60 - 30) / 240.0).clip(0, 1)
    f["is_open_bar"] = ((b.index.hour == 10) & (b.index.minute == 30)).astype(float)
    f["is_close_bar"] = ((b.index.hour == 15) & (b.index.minute == 0)).astype(float)
    feat = pd.DataFrame(f, index=b.index).replace([np.inf, -np.inf], np.nan)
    return feat, c, c_m


def build_cnn_intraday(
    symbol: str = "002130",
    root: str | Path | None = None,
    *,
    as_of: str = "2026-12-21",
    scale: int = 60,
    window: int = 24,
    horizon: int = 4,
    epochs: int = 80,
    seeds: tuple[int, ...] = (42, 202, 777),
    device: str = "auto",
    refresh: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    import torch
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_squared_error

    if scale not in (5, 15, 30, 60):
        raise ValueError("scale must be 5/15/30/60")
    t0 = time.time()
    settings = load_settings(root)
    paths = settings["paths"]
    repo = paths.root
    stock_dir = repo / symbol
    out_data, out_reports, out_models = stock_dir / "intraday" / "data", stock_dir / "intraday" / "reports", stock_dir / "intraday" / "models"
    for d in (out_data, out_reports, out_models):
        d.mkdir(parents=True, exist_ok=True)
    # Fetch raw Sina minute data: target stock (all available scales for reference) + benchmark at model scale.
    for sc in (5, 15, 30, 60):
        p = out_data / f"{symbol}_{sc}min.csv"
        if refresh or not p.exists():
            df = fetch_sina_minute(f"sz{symbol}", sc, 1023)
            df.to_csv(p, index=False, encoding="utf-8-sig")
            log(f"[intraday] 抓取 {symbol} {sc}min: {len(df)}根 {df['datetime'].iloc[0]} ~ {df['datetime'].iloc[-1]}")
    bm_path = out_data / f"benchmark_000300_{scale}min.csv"
    if refresh or not bm_path.exists():
        bm = fetch_sina_minute("sh000300", scale, 1023)
        bm.to_csv(bm_path, index=False, encoding="utf-8-sig")
    else:
        bm = pd.read_csv(bm_path, parse_dates=["datetime"])
    bars = pd.read_csv(out_data / f"{symbol}_{scale}min.csv", parse_dates=["datetime"])
    feat, close, mkt = _features_from_60m(bars, bm)
    feat = feat.dropna(axis=1, how="all")
    feats = list(feat.columns)
    dates = feat.index
    feat.to_csv(out_data / f"features_{scale}min.csv", encoding="utf-8-sig", index_label="datetime")
    # windows / label with one-bar implementation lag
    mean = np.nanmedian(feat.to_numpy(dtype=float), axis=0)
    fill = np.where(np.isfinite(mean), mean, 0.0)
    arr = feat.to_numpy(dtype=float).copy()
    bad = ~np.isfinite(arr)
    arr[bad] = np.take(fill, np.where(bad)[1])
    fwd = close.shift(-(horizon + 1)) / close.shift(-1) - 1.0
    idx = np.arange(window - 1, len(feat) - horizon - 1)
    X = np.stack([arr[i - window + 1 : i + 1].T for i in idx], axis=0).astype(np.float32)
    y = fwd.iloc[idx].to_numpy(dtype=float)
    ok = np.isfinite(y)
    X, y, idx = X[ok], y[ok], idx[ok]
    s_dates = pd.DatetimeIndex(dates[idx])
    train_mask = s_dates < pd.Timestamp("2026-07-01")
    val_mask = (s_dates >= pd.Timestamp("2026-07-01")) & (s_dates < pd.Timestamp("2026-10-01"))
    test_mask = s_dates >= pd.Timestamp("2026-10-01")
    if min(train_mask.sum(), val_mask.sum(), test_mask.sum()) < 30:
        raise RuntimeError(f"样本不足 train={train_mask.sum()} val={val_mask.sum()} test={test_mask.sum()}")
    Xtr_raw, Xva_raw, Xte_raw = X[train_mask], X[val_mask], X[test_mask]
    tr_mean = np.nanmean(Xtr_raw, axis=(0, 2), keepdims=True)
    tr_std = np.nanstd(Xtr_raw, axis=(0, 2), keepdims=True)
    tr_std = np.where(np.isfinite(tr_std) & (tr_std > 1e-9), tr_std, 1.0)

    def stand(a):
        z = (a - tr_mean) / tr_std
        return np.clip(np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0), -5.0, 5.0).astype(np.float32)

    Xtr, Xva, Xte = stand(Xtr_raw), stand(Xva_raw), stand(Xte_raw)
    ytr_raw, yva_raw, yte_raw = y[train_mask], y[val_mask], y[test_mask]
    lo, hi = np.quantile(ytr_raw, [0.01, 0.99])
    y_mu, y_sd = float(np.clip(ytr_raw, lo, hi).mean()), (float(np.clip(ytr_raw, lo, hi).std(ddof=1)) or 1.0)

    def ystd(a):
        return ((np.clip(a, lo, hi) - y_mu) / y_sd).astype(np.float32)

    ytr, yva = ystd(ytr_raw), ystd(yva_raw)
    dates_tr, dates_va, dates_te = s_dates[train_mask], s_dates[val_mask], s_dates[test_mask]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    log(f"[intraday] {symbol} {scale}min：bars={len(bars)} 特征={len(feats)} 窗口={window} 目标{horizon}根；样本 train={len(Xtr)} val={len(Xva)} test={len(Xte)}；设备={device}")
    models, histories, seed_metrics, val_preds, test_preds = [], [], [], [], []
    for seed in seeds:
        model, hist, info = _train_one(
            seed, Xtr, ytr, Xva, yva, epochs=epochs, batch_size=64, lr=1e-3,
            weight_decay=3e-4, patience=14, device=device, channels=24, dropout=0.2,
        )
        models.append(model)
        histories.append(hist)
        with torch.no_grad():
            vp = model(torch.tensor(Xva, dtype=torch.float32, device=device)).cpu().numpy() * y_sd + y_mu
            tp = model(torch.tensor(Xte, dtype=torch.float32, device=device)).cpu().numpy() * y_sd + y_mu
        val_preds.append(vp)
        test_preds.append(tp)
        seed_metrics.append({"seed": seed, **info, "val_ic": round(spearman(vp, yva_raw), 4), "test_ic": round(spearman(tp, yte_raw), 4), "test": _metrics_reg(tp, yte_raw)})
        log(f"[intraday] seed {seed}: best_epoch={info['best_epoch']} val_ic={spearman(vp, yva_raw):.3f} test_ic={spearman(tp, yte_raw):.3f}")
    vp_ens, tp_ens = np.mean(val_preds, axis=0), np.mean(test_preds, axis=0)
    # baselines
    const_pred = np.full(len(yte_raw), float(np.mean(ytr_raw)))
    baselines = {"constant_train_mean": {"test": _metrics_reg(const_pred, yte_raw), "val": _metrics_reg(np.full(len(yva_raw), float(np.mean(ytr_raw))), yva_raw)}}

    def ridge_feats(Xa):
        return np.concatenate([Xa[:, :, -1], Xa[:, :, -20:].mean(axis=2), Xa[:, :, -20:].std(axis=2)], axis=1)

    Rtr, Rva, Rte = ridge_feats(Xtr), ridge_feats(Xva), ridge_feats(Xte)
    best_alpha, best_val, rm = None, float("inf"), None
    for alpha in (0.1, 1.0, 10.0, 100.0, 1000.0):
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
    # permutation importance (validation)
    def ens_mse(Xv):
        with torch.no_grad():
            outs = [m(torch.tensor(Xv, dtype=torch.float32, device=device)).cpu().numpy() for m in models]
        return float(np.mean((np.mean(outs, axis=0) - yva) ** 2))
    base_mse = ens_mse(Xva)
    rng = np.random.default_rng(7)
    imp_rows = []
    for j, fname in enumerate(feats):
        gains = []
        for _ in range(3):
            Xp = Xva.copy()
            Xp[:, j, :] = Xva[rng.permutation(len(Xva)), j, :]
            gains.append(ens_mse(Xp) - base_mse)
        imp_rows.append({"feature": fname, "label": INTRA_FEATURES.get(fname, fname), "importance": round(float(np.mean(gains)), 5), "std": round(float(np.std(gains)), 5)})
    imp_rows.sort(key=lambda x: -x["importance"])
    test_metric = _metrics_reg(tp_ens, yte_raw)
    val_metric = _metrics_reg(vp_ens, yva_raw)
    block_ic = _block_ic(tp_ens, yte_raw, 4)
    pred_df = pd.DataFrame({"datetime": dates_te.strftime("%Y-%m-%d %H:%M:%S"), "pred_4bar": tp_ens.round(6), "actual_4bar": yte_raw.round(6)})
    pred_df["direction_hit"] = (np.sign(pred_df["pred_4bar"]) == np.sign(pred_df["actual_4bar"])).astype(int)
    pred_df.to_csv(out_reports / "predictions_test.csv", index=False, encoding="utf-8-sig")
    pred_map = dict(zip(pred_df["datetime"], pred_df["pred_4bar"]))
    eq_df, bt = _weekly_backtest(dates_te, pred_map, dates, close, mkt, threshold=0.0, step=horizon, key_fmt="%Y-%m-%d %H:%M:%S", periods_per_year=4 * 252.0)
    if not eq_df.empty:
        eq_df.reset_index().to_csv(out_reports / "equity_test.csv", index=False, encoding="utf-8-sig")
    bt_metrics = bt.pop("_metrics", {})
    for seed, m in zip(seeds, models):
        torch.save(m.state_dict(), out_models / f"seed{seed}.pt")
    pd.DataFrame(imp_rows).to_csv(out_reports / "feature_importance.csv", index=False, encoding="utf-8-sig")
    hist_rows = [{"seed": seeds[i], **h} for i, hist in enumerate(histories) for h in hist]
    pd.DataFrame(hist_rows).to_csv(out_reports / "training_history.csv", index=False, encoding="utf-8-sig")
    # latest predictions
    tail = pred_df.tail(8).to_dict("records")
    payload = to_native(
        {
            "meta": {
                "title": f"单股 60分钟 CNN 实验 · {symbol}",
                "subtitle": f"Sina 免费{scale}分钟K线（最多1023根）→ {window}根窗口 → 未来{horizon}根收益；t+1根收盘执行",
                "as_of": as_of, "generated_at": now_iso(), "symbol": symbol, "scale": scale,
                "disclaimer": "这是对'日线不对'的分钟级修订实验：分钟数据仅1023根（约1年60分钟/6个月30分钟/3个月15分钟/21天5分钟），样本很短；仅研究，不构成投资建议。",
            },
            "data": {
                "source": "Sina CN_MarketDataService.getKLineData（datalen=1023，公开接口上限附近）",
                "bars": int(len(bars)), "start": bars["datetime"].iloc[0].strftime("%Y-%m-%d %H:%M"), "end": bars["datetime"].iloc[-1].strftime("%Y-%m-%d %H:%M"),
                "n_features": len(feats), "features": feats, "window_bars": window, "horizon_bars": horizon,
                "label": f"close[t+{horizon + 1}]/close[t+1]−1：t根收盘出信号，t+1根收盘执行，持有{horizon}根（60分钟≈4小时）",
                "raw_files": {f"{sc}min": f"002130/intraday/data/{symbol}_{sc}min.csv" for sc in (5, 15, 30, 60)},
            },
            "splits": {
                "train": {"start": dates_tr[0].strftime("%Y-%m-%d %H:%M"), "end": dates_tr[-1].strftime("%Y-%m-%d %H:%M"), "n": int(len(Xtr))},
                "val": {"start": dates_va[0].strftime("%Y-%m-%d %H:%M"), "end": dates_va[-1].strftime("%Y-%m-%d %H:%M"), "n": int(len(Xva))},
                "test": {"start": dates_te[0].strftime("%Y-%m-%d %H:%M"), "end": dates_te[-1].strftime("%Y-%m-%d %H:%M"), "n": int(len(Xte))},
            },
            "model": {"type": "1D-CNN + BN + MaxPool + GAP", "channels": 24, "dropout": 0.2, "params": int(sum(p.numel() for p in models[0].parameters())), "seeds": list(seeds), "epochs_max": epochs, "optimizer": "AdamW(lr=1e-3, weight_decay=3e-4)", "batch_size": 64, "device": device, "train_seconds": round(time.time() - t0, 1)},
            "metrics": {"validation": val_metric, "test": test_metric, "test_block_ic": block_ic, "seed_metrics": seed_metrics, "baselines": baselines},
            "backtest": {"rule": f"测试集从第一根起每{horizon}根取信号；预测{horizon}根收益>0做多，否则现金；t信号→t+1根收盘执行；持有到下一执行根；买7.5bp/卖12.5bp；只多/现金；无杠杆", **bt, "metrics": bt_metrics},
            "feature_importance": {"method": "validation ensemble MSE increase, 3 shuffles", "top": imp_rows[:15], "all": imp_rows},
            "latest_predictions": tail,
            "findings": [
                f"这是分钟级修订：60分钟K线 {len(bars)} 根（{bars['datetime'].iloc[0].date()}~{bars['datetime'].iloc[-1].date()}）；train/val/test={len(Xtr)}/{len(Xva)}/{len(Xte)}。",
                f"测试集CNN集成 Spearman={test_metric.get('spearman')}、方向准确率={test_metric.get('direction_accuracy')}、R²={test_metric.get('r2')}、n={test_metric.get('n')}；块IC={block_ic.get('spearman')}（t={block_ic.get('t_stat')}）。",
                f"对照：20根动量IC={baselines.get('momentum_4bars',{}).get('test',{}).get('spearman')}；Ridge验证IC={baselines.get('ridge',{}).get('val',{}).get('spearman')}→测试IC={baselines.get('ridge',{}).get('test',{}).get('spearman')}。",
                f"策略测试期总收益={bt_metrics.get('strategy',{}).get('total_return')} vs 买入持有={bt_metrics.get('buy_hold',{}).get('total_return')} vs 沪深300={bt_metrics.get('csi300',{}).get('total_return')}；暴露={bt.get('exposure_pct')}%，切换={bt.get('switches')}。",
                "重要：分钟数据只有约1年60分钟（1023根），训练样本约600；不能与多年日线样本量相比；结果只能作为“分钟级是否值得继续”的初筛，不是可靠模型。",
            ],
            "limitations": [
                "Sina公开接口最多约1023根分钟K线：60min≈1年、30min≈6个月、15min≈3个月、5min≈21天；不足以做严格的多年/多状态分钟CNN训练。",
                "Baostock、东方财富等更长分钟源在本机网络不可达；未使用付费/tick数据。若要5分钟多年回测需另接数据源。",
                "60分钟K线只有4根/日，仍不是真正的tick/盘口；捕捉不到分钟级微结构、集合竞价、盘口不平衡与消息冲击。",
                "约600训练样本+24根窗口、高重叠；单股单路径；未做多重检验/滚动walk-forward；测试期约2.5个月（2026-10~12）且是沃尔核材大幅波动阶段。",
                "A股T+1：本回测持有4根60分钟约跨1个交易日，但未显式检查跨日卖出约束；未模拟涨跌停/停牌/整手/最低佣金/冲击成本。",
                "仍不构成投资建议；日线CNN实验保留在上级目录作为频率对照，不能称为日内模型。",
            ],
            "files": {"predictions": f"{symbol}/intraday/reports/predictions_test.csv", "equity": f"{symbol}/intraday/reports/equity_test.csv", "json": f"{symbol}/intraday/reports/cnn_60min_report.json", "models": [f"{symbol}/intraday/models/seed{s}.pt" for s in seeds], "features": f"{symbol}/intraday/data/features_60min.csv"},
        }
    )
    if scale != 60:
        payload["files"]["json"] = f"{symbol}/intraday/reports/cnn_{scale}min_report.json"
        payload["meta"]["title"] = f"单股 {scale}分钟 CNN 实验 · {symbol}"
    report_name = "cnn_60min_report.json" if scale == 60 else f"cnn_{scale}min_report.json"
    write_json(out_reports / report_name, payload)
    write_json(stock_dir / "intraday" / "config.json", {"symbol": symbol, "scale": scale, "as_of": as_of, "window": window, "horizon": horizon, "splits": payload["splits"], "model": payload["model"], "features": feats})
    log(f"[intraday] 完成：test_ic={test_metric.get('spearman')} 策略={bt_metrics.get('strategy',{}).get('total_return')} 买持={bt_metrics.get('buy_hold',{}).get('total_return')} 耗时{round(time.time()-t0,1)}s；输出 {stock_dir/'intraday'}")
    return payload
