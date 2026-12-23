from __future__ import annotations

import copy
import json
import math
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from .alpha101 import _prepare_panels
from .classic_factors import _pit_fundamental_panel
from .config import load_settings
from .scoring import load_market_frames
from .utils import now_iso, to_native, write_json


FEATURE_LABELS = {
    "ret_1": "1日收益", "ret_5": "5日收益", "ret_20": "20日收益", "ret_60": "60日收益",
    "exret_20": "20日相对沪深300超额", "exret_60": "60日相对沪深300超额",
    "vol_20": "20日年化波动", "vol_60": "60日年化波动", "dvol_60": "60日下行波动",
    "rsi_14": "RSI14(/100)", "macd_hist": "MACD柱/价格", "atr_14": "ATR14/价格",
    "bb_pctb": "布林带%B(20,2)", "ma20_gap": "价格/MA20−1", "ma60_gap": "价格/MA60−1",
    "rsv_20": "20日RSV位置", "intraday_ret": "日内收益(收/开−1)", "hl_range": "日内振幅(高−低)/收",
    "close_pos": "收盘位于日内位置", "vol_ratio_5_60": "5日/60日量比", "amount_ratio_5_20": "5日/20日成交额比",
    "maxdd_60": "60日最大回撤(正值)", "mkt_ret_1": "沪深300 1日收益", "mkt_ret_5": "沪深300 5日收益",
    "mkt_ret_20": "沪深300 20日收益", "mkt_vol_20": "沪深300 20日年化波动",
    "turnover_20": "20日换手(成交额/市值)", "log_mcap": "对数总市值", "ep": "EP(1/PE)",
    "bp": "BP(1/PB)", "sp": "SP(1/PS)", "dividend_yield": "股息率(PIT)",
    "revenue_yoy": "营收同比(PIT)", "net_profit_yoy": "归母净利同比(PIT)",
    "gross_margin": "毛利率(PIT)", "roe_ytd": "加权ROE(YTD,PIT)", "ocf_to_profit": "OCF/净利(PIT)",
    "debt_ratio": "资产负债率(PIT)",
}


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    x = pd.Series(np.asarray(x, dtype=float))
    y = pd.Series(np.asarray(y, dtype=float))
    ok = x.notna() & y.notna() & np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 5 or x[ok].nunique() < 2 or y[ok].nunique() < 2:
        return float("nan")
    return float(x[ok].rank().corr(y[ok].rank()))


def _metrics_reg(pred: np.ndarray, actual: np.ndarray) -> dict[str, Any]:
    pred = np.asarray(pred, dtype=float)
    actual = np.asarray(actual, dtype=float)
    ok = np.isfinite(pred) & np.isfinite(actual)
    pred, actual = pred[ok], actual[ok]
    if len(actual) < 5:
        return {"n": int(len(actual)), "spearman": None, "pearson": None}
    err = pred - actual
    sst = float(((actual - actual.mean()) ** 2).sum())
    return {
        "n": int(len(actual)),
        "spearman": round(spearman(pred, actual), 4),
        "pearson": round(float(np.corrcoef(pred, actual)[0, 1]), 4),
        "direction_accuracy": round(float((np.sign(pred) == np.sign(actual)).mean()), 4),
        "rmse": round(float(np.sqrt((err ** 2).mean())), 6),
        "mae": round(float(np.abs(err).mean()), 6),
        "r2": round(float(1.0 - (err ** 2).sum() / sst), 4) if sst > 0 else None,
    }


def _block_ic(pred: np.ndarray, actual: np.ndarray, block: int = 5) -> dict[str, Any]:
    """Approximate non-overlapping block IC / t-stat (every `block`-th prediction)."""
    idx = np.arange(0, len(pred), block)
    p, a = np.asarray(pred)[idx], np.asarray(actual)[idx]
    ic = spearman(p, a)
    n = len(p)
    if not np.isfinite(ic) or n < 5 or abs(ic) >= 0.999:
        return {"block": block, "n_blocks": n, "spearman": round(ic, 4) if np.isfinite(ic) else None, "t_stat": None}
    t = ic * np.sqrt((n - 2) / max(1e-9, 1 - ic * ic))
    return {"block": block, "n_blocks": n, "spearman": round(ic, 4), "t_stat": round(float(t), 2)}


def _build_features(frames: dict[str, Any], symbol: str, conn: sqlite3.Connection) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    from .alpha101 import _prepare_panels as prep

    dates = frames["close_raw"].index
    raw = pd.read_sql_query(
        "SELECT date, open, high, low FROM prices_daily WHERE symbol=? AND date<=? ORDER BY date",
        conn, params=(symbol, str(dates[-1].date())),
    )
    raw["date"] = pd.to_datetime(raw["date"])
    raw["symbol"] = symbol
    panels, factor, _ = prep(frames, raw)
    panel = {k: v[symbol].astype(float) for k, v in panels["stock"].items()}
    o, h, l, c = panel["open"], panel["high"], panel["low"], panel["close"]
    v, amount = panel["volume"], frames["amount"][symbol].reindex(dates).astype(float)
    r = c.pct_change()
    mkt = frames["index_close"]["000300"].reindex(dates).astype(float)
    mr = mkt.pct_change()
    # --- price / technical ---
    f: dict[str, pd.Series] = {}
    f["ret_1"] = r
    f["ret_5"] = c / c.shift(5) - 1.0
    f["ret_20"] = c / c.shift(20) - 1.0
    f["ret_60"] = c / c.shift(60) - 1.0
    f["exret_20"] = f["ret_20"] - (mkt / mkt.shift(20) - 1.0)
    f["exret_60"] = f["ret_60"] - (mkt / mkt.shift(60) - 1.0)
    f["vol_20"] = r.rolling(20, min_periods=10).std() * np.sqrt(252.0)
    f["vol_60"] = r.rolling(60, min_periods=30).std() * np.sqrt(252.0)
    f["dvol_60"] = r.clip(upper=0).pow(2).rolling(60, min_periods=30).mean().pow(0.5) * np.sqrt(252.0)
    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14, min_periods=7).mean()
    loss = (-delta.clip(upper=0)).rolling(14, min_periods=7).mean()
    f["rsi_14"] = (100.0 - 100.0 / (1.0 + gain / loss.replace(0, np.nan))) / 100.0
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False).mean()
    f["macd_hist"] = (dif - dea) / c
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    f["atr_14"] = tr.rolling(14, min_periods=7).mean() / c
    ma20, ma60 = c.rolling(20, min_periods=10).mean(), c.rolling(60, min_periods=30).mean()
    sd20 = c.rolling(20, min_periods=10).std(ddof=1)
    f["bb_pctb"] = (c - (ma20 - 2 * sd20)) / (4 * sd20 + 1e-12)
    f["ma20_gap"] = c / ma20 - 1.0
    f["ma60_gap"] = c / ma60 - 1.0
    f["rsv_20"] = (c - l.rolling(20, min_periods=10).min()) / (h.rolling(20, min_periods=10).max() - l.rolling(20, min_periods=10).min() + 1e-12)
    f["intraday_ret"] = c / o - 1.0
    f["hl_range"] = (h - l) / c
    f["close_pos"] = (c - l) / (h - l + 1e-12)
    f["vol_ratio_5_60"] = v.rolling(5, min_periods=3).mean() / (v.rolling(60, min_periods=30).mean() + 1e-12)
    f["amount_ratio_5_20"] = amount.rolling(5, min_periods=3).mean() / (amount.rolling(20, min_periods=10).mean() + 1e-12)
    roll_max = c.rolling(60, min_periods=30).max()
    f["maxdd_60"] = -(c / roll_max - 1.0).rolling(60, min_periods=30).min()
    f["mkt_ret_1"] = mr
    f["mkt_ret_5"] = mkt / mkt.shift(5) - 1.0
    f["mkt_ret_20"] = mkt / mkt.shift(20) - 1.0
    f["mkt_vol_20"] = mr.rolling(20, min_periods=10).std() * np.sqrt(252.0)
    # --- valuations ---
    val = pd.read_sql_query("SELECT date, pe_ttm, pb, ps_ttm, total_market_cap FROM valuations WHERE symbol=?", conn, params=(symbol,))
    val["date"] = pd.to_datetime(val["date"])
    val = val.set_index("date").sort_index().reindex(dates).ffill()
    mcap = val["total_market_cap"].astype(float)
    f["turnover_20"] = amount.rolling(20, min_periods=10).mean() / mcap.replace(0, np.nan)
    f["log_mcap"] = np.log(mcap.where(mcap > 0))
    f["ep"] = 1.0 / val["pe_ttm"].where(val["pe_ttm"] > 0)
    f["bp"] = 1.0 / val["pb"].where(val["pb"] > 0)
    f["sp"] = 1.0 / val["ps_ttm"].where(val["ps_ttm"] > 0)
    # --- PIT fundamentals ---
    def pit(field: str) -> pd.Series:
        return _pit_fundamental_panel(conn, dates, [symbol], field).iloc[:, 0].astype(float)
    f["revenue_yoy"] = pit("rev_yoy")
    f["net_profit_yoy"] = pit("profit_yoy")
    f["gross_margin"] = pit("gross_margin")
    f["roe_ytd"] = pit("roe_weighted")
    ocf = pit("ocf_cum")
    npf = pit("net_profit_cum")
    f["ocf_to_profit"] = ocf / npf.where(npf > 0)
    f["debt_ratio"] = pit("debt_ratio")
    f["dividend_yield"] = pit("dividend_yield")
    out = pd.DataFrame(f, index=dates)
    out = out.replace([np.inf, -np.inf], np.nan)
    return out, c.astype(float), mkt.astype(float)


def _make_windows(feat: pd.DataFrame, close: pd.Series, window: int, horizon: int, dates: pd.DatetimeIndex):
    mean = np.nanmedian(feat.to_numpy(dtype=float), axis=0)
    fill = np.where(np.isfinite(mean), mean, 0.0)
    arr = feat.to_numpy(dtype=float).copy()
    bad = ~np.isfinite(arr)
    arr[bad] = np.take(fill, np.where(bad)[1])
    # target: enter at next trading day's close, hold `horizon` days (t+1 -> t+1+horizon)
    fwd = close.shift(-(horizon + 1)) / close.shift(-1) - 1.0
    n = len(feat)
    idx = np.arange(window - 1, n - horizon - 1)
    X = np.stack([arr[i - window + 1 : i + 1].T for i in idx], axis=0).astype(np.float32)  # N,F,W
    y = fwd.iloc[idx].to_numpy(dtype=float)
    ok = np.isfinite(y)
    X, y = X[ok], y[ok]
    idx = idx[ok]
    return X, y, dates[idx], fwd


class StockCNN:
    """Tiny 1D-CNN for single-stock 5-day forward return; built lazily on torch."""

    @staticmethod
    def build(n_features: int, channels: int = 32, dropout: float = 0.2):
        import torch.nn as nn

        class _Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.body = nn.Sequential(
                    nn.Conv1d(n_features, channels, kernel_size=3, padding=1),
                    nn.BatchNorm1d(channels),
                    nn.ReLU(),
                    nn.Conv1d(channels, channels, kernel_size=3, padding=1),
                    nn.ReLU(),
                    nn.MaxPool1d(2),
                    nn.Dropout(dropout),
                    nn.Conv1d(channels, channels * 2, kernel_size=3, padding=1),
                    nn.BatchNorm1d(channels * 2),
                    nn.ReLU(),
                    nn.AdaptiveAvgPool1d(1),
                    nn.Flatten(),
                    nn.Dropout(dropout),
                    nn.Linear(channels * 2, 32),
                    nn.GELU(),
                    nn.Linear(32, 1),
                )

            def forward(self, x):
                return self.body(x).squeeze(-1)

        return _Net()


def _train_one(
    seed: int, Xtr, ytr, Xva, yva, *, epochs: int, batch_size: int, lr: float,
    weight_decay: float, patience: int, device: str, channels: int, dropout: float,
    log: Callable[[str], None] | None = None,
):
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    model = StockCNN.build(Xtr.shape[1], channels=channels, dropout=dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=5)
    loss_fn = nn.MSELoss()
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32, device=device)
    ytr_t = torch.tensor(ytr, dtype=torch.float32, device=device)
    Xva_t = torch.tensor(Xva, dtype=torch.float32, device=device)
    yva_t = torch.tensor(yva, dtype=torch.float32, device=device)
    rng = np.random.default_rng(seed)
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    bad = 0
    hist: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(len(Xtr_t))
        train_losses = []
        for start in range(0, len(perm), batch_size):
            ii = perm[start : start + batch_size]
            if len(ii) < 4:
                continue
            opt.zero_grad()
            out = model(Xtr_t[ii])
            loss = loss_fn(out, ytr_t[ii])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            train_losses.append(float(loss.detach().cpu()))
        model.eval()
        with torch.no_grad():
            va_out = model(Xva_t).detach().cpu().numpy()
            va_loss = float(np.mean((va_out - yva) ** 2))
        scheduler.step(va_loss)
        tr_loss = float(np.mean(train_losses)) if train_losses else float("nan")
        # validation Spearman in standardized y space is same rank as raw.
        val_ic = spearman(va_out, yva)
        hist.append({"epoch": epoch, "train_loss": round(tr_loss, 6), "val_loss": round(va_loss, 6), "val_ic": round(val_ic, 4) if np.isfinite(val_ic) else None})
        if va_loss < best_loss - 1e-5:
            best_loss = va_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, hist, {"best_epoch": best_epoch, "best_val_loss": round(best_loss, 6)}


def _eq_metrics(eq: pd.Series, rf: float = 0.0, periods_per_year: float = 252.0) -> dict[str, Any]:
    eq = pd.to_numeric(eq, errors="coerce").dropna().astype(float)
    if len(eq) < 2 or eq.iloc[0] <= 0:
        return {"total_return": None, "cagr": None, "max_drawdown": None, "sharpe": None, "ann_vol": None}
    rets = eq.pct_change().dropna()
    years = len(rets) / periods_per_year
    total = float(eq.iloc[-1] / eq.iloc[0] - 1.0)
    cagr = float((eq.iloc[-1] / eq.iloc[0]) ** (1.0 / years) - 1.0) if years > 0 else None
    vol = float(rets.std(ddof=1) * np.sqrt(periods_per_year)) if len(rets) > 1 else None
    mean_r = float(rets.mean() * periods_per_year)
    sharpe = (mean_r - rf) / vol if vol and vol > 0 else None
    dd = eq / eq.cummax() - 1.0
    return {
        "total_return": round(total, 4), "cagr": round(cagr, 4) if cagr is not None else None,
        "max_drawdown": round(float(dd.min()), 4), "ann_vol": round(vol, 4) if vol is not None else None,
        "sharpe": round(sharpe, 2) if sharpe is not None else None,
    }


def _weekly_backtest(test_dates: pd.DatetimeIndex, pred_map: dict[str, float], all_dates: pd.DatetimeIndex, close: pd.Series, mkt: pd.Series, *, threshold: float = 0.0, buy_rate=0.00075, sell_rate=0.00125, step: int = 5, key_fmt: str = "%Y-%m-%d", periods_per_year: float = 252.0):
    """Every 5th test day signal -> execute next close -> hold until next execution.

    Explicit one-trading-day implementation lag; cost charged on each switch.
    """
    test_dates = pd.DatetimeIndex(test_dates)
    signal_dates = list(test_dates[::step])
    all_list = list(all_dates)
    pos_after = {d: all_list[i + 1] for i, d in enumerate(all_list[:-1])}
    target_at_exec: dict[pd.Timestamp, int] = {}
    for s in signal_dates:
        if s.strftime(key_fmt) not in pred_map:
            continue
        ex = pos_after.get(s)
        if ex is None:
            continue
        target_at_exec[ex] = 1 if pred_map[s.strftime(key_fmt)] > threshold else 0
    if not target_at_exec:
        return pd.DataFrame(), {}
    start = min(target_at_exec)
    dates = pd.DatetimeIndex([d for d in all_dates if d >= start])
    eq = []
    pos = 0
    eq_val = 1.0
    switches = 0
    long_days = 0
    for i, d in enumerate(dates):
        if d in target_at_exec:
            new = target_at_exec[d]
            if new != pos:
                rate = buy_rate if new == 1 else sell_rate
                eq_val *= (1.0 - rate)
                switches += 1
                pos = new
        if i > 0 and pos == 1:
            prev = dates[i - 1]
            eq_val *= float(close.get(d, np.nan) / close.get(prev, np.nan))
        if pos == 1:
            long_days += 1
        eq.append({"date": d.strftime("%Y-%m-%d"), "cnn_strategy": round(eq_val, 6)})
    eq_df = pd.DataFrame(eq).set_index("date")
    # Buy & hold from the same first execution close.
    bh = (1.0 - buy_rate) * close.reindex(dates) / close.get(start)
    csi = mkt.reindex(dates) / mkt.get(start)
    eq_df["buy_hold"] = bh.round(6).to_numpy()
    eq_df["csi300"] = csi.round(6).to_numpy()
    eq_df.index = pd.DatetimeIndex(eq_df.index)
    row = {
        "start": dates[0].strftime("%Y-%m-%d"), "end": dates[-1].strftime("%Y-%m-%d"),
        "signal_dates": len(signal_dates), "switches": switches,
        "exposure_pct": round(long_days / max(1, len(dates)) * 100.0, 1),
        "threshold": threshold, "cost_buy_bps": buy_rate * 10000, "cost_sell_bps": sell_rate * 10000,
        "_metrics": {
            "strategy": _eq_metrics(eq_df["cnn_strategy"], periods_per_year=periods_per_year),
            "buy_hold": _eq_metrics(eq_df["buy_hold"], periods_per_year=periods_per_year),
            "csi300": _eq_metrics(eq_df["csi300"], periods_per_year=periods_per_year),
        },
    }
    return eq_df, row


def build_cnn_stock(
    symbol: str = "002130",
    root: str | Path | None = None,
    *,
    as_of: str = "2026-12-21",
    window: int = 60,
    horizon: int = 5,
    epochs: int = 80,
    seeds: tuple[int, ...] = (42, 202, 777),
    device: str = "auto",
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_squared_error

    t0 = time.time()
    settings = load_settings(root)
    paths = settings["paths"]
    repo = paths.root
    stock_dir = repo / symbol
    out_data = stock_dir / "data"
    out_reports = stock_dir / "reports"
    out_models = stock_dir / "models"
    for d in (out_data, out_reports, out_models):
        d.mkdir(parents=True, exist_ok=True)
    frames = load_market_frames(paths.db_path, settings, as_of=as_of)
    inst = frames["instruments"].set_index("symbol")
    if symbol not in inst.index:
        raise ValueError(f"{symbol} 不在核心股票观察池（27只）内，当前单股CNN原型仅支持核心池")
    if str(inst.loc[symbol, "asset_type"]) != "stock":
        raise ValueError("单股CNN原型当前只支持个股")
    name = str(inst.loc[symbol, "name"])
    conn = sqlite3.connect(paths.db_path)
    try:
        feat, close, mkt = _build_features(frames, symbol, conn)
        # Persist the single-stock snapshots used by this experiment inside 002130/.
        pd.read_sql_query(
            "SELECT date, open, high, low, close, volume, amount, pct_chg FROM prices_daily WHERE symbol=? AND date<=? ORDER BY date",
            conn, params=(symbol, as_of),
        ).to_csv(out_data / "prices_daily.csv", index=False, encoding="utf-8-sig")
        pd.read_sql_query(
            "SELECT * FROM fundamentals WHERE symbol=? ORDER BY report_date", conn, params=(symbol,)
        ).to_csv(out_data / "fundamentals_all_reports.csv", index=False, encoding="utf-8-sig")
        pd.read_sql_query(
            "SELECT date, pe_ttm, pb, ps_ttm, total_market_cap FROM valuations WHERE symbol=? ORDER BY date",
            conn, params=(symbol,),
        ).to_csv(out_data / "valuations_daily.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame({"date": frames["index_close"].index, "csi300_close": frames["index_close"]["000300"].to_numpy()}).to_csv(
            out_data / "benchmark_csi300.csv", index=False, encoding="utf-8-sig"
        )
    finally:
        conn.close()
    feat = feat.dropna(axis=1, how="all")
    feat.to_csv(out_data / "features_daily.csv", encoding="utf-8-sig", index_label="date")
    feats = list(feat.columns)
    dates = feat.index
    X, y, sample_dates, _ = _make_windows(feat, close, window, horizon, dates)
    s_dates = pd.DatetimeIndex(sample_dates)
    train_mask = s_dates <= pd.Timestamp("2023-12-31")
    val_mask = (s_dates >= pd.Timestamp("2024-01-01")) & (s_dates <= pd.Timestamp("2024-12-31"))
    test_mask = s_dates >= pd.Timestamp("2025-01-02")
    if train_mask.sum() < 100 or val_mask.sum() < 30 or test_mask.sum() < 30:
        raise RuntimeError(f"样本不足：train={train_mask.sum()} val={val_mask.sum()} test={test_mask.sum()}")
    # Standardization: fit ONLY on training samples (features).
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
    y_mu, y_sd = float(np.clip(ytr_raw, lo, hi).mean()), float(np.clip(ytr_raw, lo, hi).std(ddof=1)) or 1.0
    def ystd(a):
        return ((np.clip(a, lo, hi) - y_mu) / y_sd).astype(np.float32)
    ytr, yva = ystd(ytr_raw), ystd(yva_raw)
    dates_tr, dates_va, dates_te = s_dates[train_mask], s_dates[val_mask], s_dates[test_mask]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    torch.set_num_threads(min(8, torch.get_num_threads()))
    log(f"[cnn] 沃尔核材/单股CNN：样本 train={len(Xtr)} val={len(Xva)} test={len(Xte)}；特征={len(feats)}；窗口={window}；设备={device}")
    models = []
    histories = []
    seed_metrics = []
    val_preds = []
    test_preds = []
    for seed in seeds:
        model, hist, info = _train_one(
            seed, Xtr, ytr, Xva, yva, epochs=epochs, batch_size=64, lr=1e-3,
            weight_decay=2e-4, patience=14, device=device, channels=32, dropout=0.2,
        )
        models.append(model)
        histories.append(hist)
        with torch.no_grad():
            vp = model(torch.tensor(Xva, dtype=torch.float32, device=device)).cpu().numpy() * y_sd + y_mu
            tp = model(torch.tensor(Xte, dtype=torch.float32, device=device)).cpu().numpy() * y_sd + y_mu
        val_preds.append(vp)
        test_preds.append(tp)
        seed_metrics.append({"seed": seed, **info, "val_ic": round(spearman(vp, yva_raw), 4), "test_ic": round(spearman(tp, yte_raw), 4), "test": _metrics_reg(tp, yte_raw)})
        log(f"[cnn] seed {seed}: best_epoch={info['best_epoch']} val_ic={spearman(vp, yva_raw):.3f} test_ic={spearman(tp, yte_raw):.3f}")
    vp_ens = np.mean(val_preds, axis=0)
    tp_ens = np.mean(test_preds, axis=0)
    # --- baselines ---
    const_pred = np.full(len(yte_raw), float(np.mean(ytr_raw)))
    baselines = {
        "constant_train_mean": {"test": _metrics_reg(const_pred, yte_raw), "val": _metrics_reg(np.full(len(yva_raw), float(np.mean(ytr_raw))), yva_raw)},
    }
    # Ridge on last-day + 20-day mean/std standardized features.
    def ridge_feats(Xa):
        last = Xa[:, :, -1]
        m20 = Xa[:, :, -20:].mean(axis=2)
        s20 = Xa[:, :, -20:].std(axis=2)
        return np.concatenate([last, m20, s20], axis=1)
    Rtr, Rva, Rte = ridge_feats(Xtr), ridge_feats(Xva), ridge_feats(Xte)
    best_alpha, best_val = None, float("inf")
    ridge_models = {}
    for alpha in (0.1, 1.0, 10.0, 100.0, 1000.0):
        rm = Ridge(alpha=alpha).fit(Rtr, ytr)
        vp = rm.predict(Rva)
        vmse = float(mean_squared_error(yva, vp))
        ridge_models[alpha] = rm
        if vmse < best_val:
            best_val, best_alpha = vmse, alpha
    rm = ridge_models[best_alpha]
    rvp, rtp = rm.predict(Rva) * y_sd + y_mu, rm.predict(Rte) * y_sd + y_mu
    baselines["ridge"] = {"alpha": best_alpha, "val": _metrics_reg(rvp, yva_raw), "test": _metrics_reg(rtp, yte_raw)}
    # simple past-20d momentum baseline (raw feature ret_20 at signal date)
    if "ret_20" in feats:
        i20 = feats.index("ret_20")
        # inverse-ish: unstandardize last-step value
        mom_te = Xte[:, i20, -1] * float(tr_std[0, i20, 0]) + float(tr_mean[0, i20, 0])
        mom_va = Xva[:, i20, -1] * float(tr_std[0, i20, 0]) + float(tr_mean[0, i20, 0])
        baselines["momentum_20d"] = {"test": _metrics_reg(mom_te, yte_raw), "val": _metrics_reg(mom_va, yva_raw), "note": "prediction = past 20-day return (not fitted)"}
    # --- permutation importance on validation (ensemble MSE) ---
    def ensemble_mse(Xv):
        with torch.no_grad():
            outs = [m(torch.tensor(Xv, dtype=torch.float32, device=device)).cpu().numpy() for m in models]
        return float(np.mean((np.mean(outs, axis=0) - yva) ** 2))
    base_mse = ensemble_mse(Xva)
    rng = np.random.default_rng(7)
    imp_rows = []
    for j, fname in enumerate(feats):
        gains = []
        for _ in range(3):
            Xp = Xva.copy()
            Xp[:, j, :] = Xva[rng.permutation(len(Xva)), j, :]
            gains.append(ensemble_mse(Xp) - base_mse)
        imp_rows.append({"feature": fname, "label": FEATURE_LABELS.get(fname, fname), "importance": round(float(np.mean(gains)), 5), "std": round(float(np.std(gains)), 5)})
    imp_rows.sort(key=lambda x: -x["importance"])
    # --- test predictions & metrics ---
    test_metric = _metrics_reg(tp_ens, yte_raw)
    val_metric = _metrics_reg(vp_ens, yva_raw)
    block_ic = _block_ic(tp_ens, yte_raw, 5)
    pred_df = pd.DataFrame({"date": dates_te.strftime("%Y-%m-%d"), "pred_5d": tp_ens.round(6), "actual_5d": yte_raw.round(6)})
    pred_df["direction_hit"] = (np.sign(pred_df["pred_5d"]) == np.sign(pred_df["actual_5d"])).astype(int)
    pred_df.to_csv(out_reports / "predictions_test.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"date": dates_te.strftime("%Y-%m-%d"), "split": "test"}).to_csv(
        out_reports / "test_dates.csv", index=False, encoding="utf-8-sig"
    )
    # --- strategy backtest ---
    pred_map = dict(zip(pred_df["date"], pred_df["pred_5d"]))
    eq_df, bt = _weekly_backtest(dates_te, pred_map, dates, close, mkt, threshold=0.0)
    if not eq_df.empty:
        eq_df.reset_index().to_csv(out_reports / "equity_test.csv", index=False, encoding="utf-8-sig")
    bt_metrics = bt.pop("_metrics", {})
    # --- save per-seed state dicts under data/cnn ---
    for seed, m in zip(seeds, models):
        torch.save(m.state_dict(), out_models / f"seed{seed}.pt")
    pd.DataFrame(imp_rows).to_csv(out_reports / "feature_importance.csv", index=False, encoding="utf-8-sig")
    hist_rows = []
    for si, hist in enumerate(histories):
        for h in hist:
            hist_rows.append({"seed": seeds[si], **h})
    pd.DataFrame(hist_rows).to_csv(out_reports / "training_history.csv", index=False, encoding="utf-8-sig")
    # --- findings ---
    findings = [
        f"测试集（2025-01-02~{dates_te[-1].date()}）CNN集成预测与未来5日收益的Spearman={test_metric.get('spearman')}，方向准确率={test_metric.get('direction_accuracy')}，n={test_metric.get('n')}。",
        f"对照：过去20日动量基线测试Spearman={baselines.get('momentum_20d', {}).get('test', {}).get('spearman')}；Ridge基线（共{3 * len(feats)}维）测试Spearman={baselines.get('ridge', {}).get('test', {}).get('spearman')}。",
        f"策略：每5个交易日信号、下一交易日收盘执行、预测>0做多否则现金；测试期总收益={bt_metrics.get('strategy', {}).get('total_return')}，买入持有={bt_metrics.get('buy_hold', {}).get('total_return')}，沪深300={bt_metrics.get('csi300', {}).get('total_return')}；仓位暴露={bt.get('exposure_pct')}%。",
        f"不同随机种子的测试Spearman：{', '.join(str(x['test_ic']) for x in seed_metrics)}（仅3个seed；波动本身说明结果不稳）。",
    ]
    payload = to_native(
        {
            "meta": {
                "title": f"单股 CNN 实验 · {name}（{symbol}）",
                "subtitle": "1D-CNN 用 60 日量价/估值/点时点基本面窗口预测未来5日收益；严格时序切分、次日收盘执行",
                "as_of": as_of, "generated_at": now_iso(), "symbol": symbol, "name": name,
                "task": "predict 5-day forward total return using 60-day sequence",
                "disclaimer": "单股、单一路径、样本短；仅为CNN可行性实验，不是投资建议、不预测具体价格点位、不自动交易。",
            },
            "data": {
                "dates": [dates[0].strftime("%Y-%m-%d"), dates[-1].strftime("%Y-%m-%d")], "n_dates": int(len(dates)),
                "window": window, "horizon": horizon, "n_features": len(feats), "features": feats,
                "label": f"close[t+{horizon + 1}] / close[t+1] − 1：t日收盘出信号，t+1收盘执行，持有{horizon}个交易日至t+{horizon + 1}收盘；实现滞后1日",
                "feature_standardization": "仅用训练集均值/标准差；NaN用训练中位数填充；裁剪±5σ",
                "target": f"训练集1%/99%缩尾后标准化（μ={round(y_mu,5)}, σ={round(y_sd,5)}）",
            },
            "splits": {
                "train": {"start": dates_tr[0].strftime("%Y-%m-%d"), "end": dates_tr[-1].strftime("%Y-%m-%d"), "n": int(len(Xtr))},
                "val": {"start": dates_va[0].strftime("%Y-%m-%d"), "end": dates_va[-1].strftime("%Y-%m-%d"), "n": int(len(Xva))},
                "test": {"start": dates_te[0].strftime("%Y-%m-%d"), "end": dates_te[-1].strftime("%Y-%m-%d"), "n": int(len(Xte))},
            },
            "model": {
                "type": "1D-CNN + BatchNorm + MaxPool + GAP", "channels": 32, "dropout": 0.2,
                "params": int(sum(p.numel() for p in models[0].parameters())), "seeds": list(seeds), "ensemble": "三个seed预测取平均（收益空间）",
                "epochs_max": epochs, "early_stopping_patience": 14, "optimizer": "AdamW(lr=1e-3, weight_decay=2e-4)", "batch_size": 64,
                "device": device, "train_seconds": round(time.time() - t0, 1),
                "state_dicts": [f"{symbol}/models/seed{s}.pt" for s in seeds],
            },
            "metrics": {
                "validation": val_metric, "test": test_metric, "test_block_ic": block_ic,
                "seed_metrics": seed_metrics,
                "baselines": baselines,
            },
            "training_history": {
                "epochs": [histories[0][i]["epoch"] for i in range(min(len(hist) for hist in histories))],
                "train_loss_mean": [
                    round(float(np.mean([hist[i]["train_loss"] for hist in histories if i < len(hist)])), 6)
                    for i in range(min(len(hist) for hist in histories))
                ],
                "val_loss_mean": [
                    round(float(np.mean([hist[i]["val_loss"] for hist in histories if i < len(hist)])), 6)
                    for i in range(min(len(hist) for hist in histories))
                ],
            },
            "backtest": {
                "rule": "每5个交易日取测试集信号；预测5日收益>0则做多，否则现金；t信号→t+1收盘执行；持有到下一执行日；买入成本7.5bp、卖出12.5bp；不做空、不加杠杆。",
                **bt, "metrics": bt_metrics,
            },
            "feature_importance": {"method": "validation集ensemble MSE增量（打乱单特征，3次平均）", "top": imp_rows[:15], "all": imp_rows},
            "latest_predictions": pred_df.tail(10).to_dict("records"),
            "findings": findings,
            "limitations": [
                "单只股票、单一时序路径：测试集仅约2年（含2025上涨与2026回撤），不能外推到其他股票或未来；不同seed波动大。",
                "标签为5日远期总收益（t+1收盘→t+6收盘），采用次日收盘执行；未模拟涨跌停、停牌、整手、最低佣金、冲击成本。",
                "60日窗口、38个特征、约千条训练样本（高度重叠）；CNN容易记住样本；已用固定时序切分、早期停止、权重衰减、dropout和3seed平均，但仍可能过拟合。",
                "特征仅限价量、估值与5个PIT财务字段；没有新闻/分析师/龙虎榜/资金流；基本面季度低频，公告日+1天生效。",
                "策略仅做多/现金；阈值固定为0（未在测试集调参）；测试期回测与统计指标同源，不能当作独立验证；未做交易成本敏感性/滚动样本外。",
                "特征重要性是验证集置换重要性，相关特征之间会互相替代，不能因果解释（如MACD与动量/均线高度相关）。",
            ],
            "files": {
                "predictions": f"{symbol}/reports/predictions_test.csv", "equity": f"{symbol}/reports/equity_test.csv",
                "json": f"{symbol}/reports/cnn_report.json", "models": [f"{symbol}/models/seed{s}.pt" for s in seeds],
                "features": f"{symbol}/data/features_daily.csv", "training_history": f"{symbol}/reports/training_history.csv",
                "feature_importance": f"{symbol}/reports/feature_importance.csv",
            },
        }
    )
    write_json(out_reports / "cnn_report.json", payload)
    config = {
        "stock": {"symbol": symbol, "name": name, "sector": str(inst.loc[symbol, "sector"])},
        "experiment": "single_stock_cnn_5d_forward_return",
        "as_of": as_of, "window": window, "horizon": horizon, "features": feats,
        "splits": payload["splits"], "model": payload["model"],
        "label": payload["data"]["label"], "backtest_rule": payload["backtest"]["rule"],
        "data_sources": ["quantlab data/quant.db prices_daily", "valuations", "fundamentals (PIT)", "index_daily 000300"],
        "files": payload["files"],
    }
    write_json(stock_dir / "config.json", config)
    log(f"[cnn] 完成 {symbol} {name}: test_ic={test_metric.get('spearman')} strategy_return={bt_metrics.get('strategy',{}).get('total_return')} buyhold={bt_metrics.get('buy_hold',{}).get('total_return')}；输出 {stock_dir}；耗时{round(time.time()-t0,1)}s")
    return payload
