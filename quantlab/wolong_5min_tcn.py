"""002130 5-min TCN + long-history background enhancement (pilot).

Compares:
  TCN-base: 36 existing 5-min features
  TCN-bg:   + daily industry(其他电子Ⅱ) context + daily market regime + 000905 intraday 5-min market context
Universe: single stock 002130; same split as cnn_5min: train 2020-2023, val 2024, test 2025-2026.
Note: the new 79-ETF 5-min background is only 42 days and is NOT used here (cannot train 2020-2023).
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .cnn_stock import _block_ic, _metrics_reg, _weekly_backtest, spearman
from .config import load_settings
from .tcn_strategy_v1 import TCN

WINDOW = 36; HORIZON = 6; SEEDS = (42, 43, 44)


def build_background(root: Path, bars: pd.DataFrame, feat: pd.DataFrame):
    con = duckdb.connect(); panel = (root / "data_lake" / "factors" / "fullA_v1" / "factor_panel.parquet").as_posix()
    q = con.execute(f"""
        SELECT date, code, pctChg, ret_20, ret_60, ma20_gap, ma60_gap, high_250_gap, limit_up_20, vol_20, amount_20
        FROM read_parquet('{panel}') WHERE industry='其他电子Ⅱ' AND code<>'sz.002130'
    """).df(); tot = con.execute(f"SELECT date, sum(amount_20) amt FROM read_parquet('{panel}') GROUP BY date").df().set_index("date")["amt"]; con.close()
    q["date"] = q.date.astype(str); daily = q.groupby("date").agg(ind_ret1=("pctChg", "mean"), ind_ret20=("ret_20", "mean"), ind_ret60=("ret_60", "mean"),
                                                                 ind_breadth20=("ma20_gap", lambda x: float((x > 0).mean())),
                                                                 ind_breadth60=("ma60_gap", lambda x: float((x > 0).mean())),
                                                                 ind_high_gap=("high_250_gap", "mean"), ind_limitup=("limit_up_20", "mean"),
                                                                 ind_vol20=("vol_20", "mean"), ind_amt=("amount_20", "sum")).sort_index()
    daily["ind_ret5"] = (1 + daily.ind_ret1).rolling(5).apply(np.prod, raw=True) - 1
    daily["ind_ret60"] = daily.ind_ret60  # already mean ret_60
    daily["ind_amt_share"] = daily.ind_amt / tot.reindex(daily.index).replace(0, np.nan)
    dc = pd.read_csv(root / "data_lake" / "studies" / "bottom_triggers_v1" / "daily_conditions.csv", index_col=0)
    dc.index = dc.index.astype(str); hs = dc.close.astype(float); hs_ret = hs.pct_change()
    for k in (5, 20, 60): daily[f"ind_rs{k}"] = daily[f"ind_ret{k}"] - (hs / hs.shift(k) - 1).reindex(daily.index)
    mktcols = ["dd252", "rsi14", "breadth20", "breadth60", "amt_z", "style_spread60", "near_high", "bottom_trigger", "high_vol"]
    mkt = dc[mktcols].copy(); mkt["mkt_ret20"] = hs / hs.shift(20) - 1; mkt["mkt_ret60"] = hs / hs.shift(60) - 1
    daily = daily.join(mkt, how="left")
    # lag by one trading day; align to each 5-min bar's date (known before that day's first bar)
    daily_lag = daily.shift(1)
    di = daily_lag.reindex(feat.index.normalize().strftime("%Y-%m-%d")).set_index(feat.index)
    # 000905 intraday market context
    m = pd.read_csv(root / "002130" / "intraday" / "data" / "000905_5min.csv", parse_dates=["datetime"])
    if not {"datetime", "close"} <= set(m.columns):
        m = pd.read_csv(r"D:\pycharm\00沃尔核材\TCN\sz.000905_5min_20260531_225610.csv", parse_dates=["datetime"])
    m = m.dropna(subset=["close"]).set_index("datetime").sort_index(); mc = m.close.astype(float); mr = mc.pct_change()
    mi = pd.DataFrame(index=feat.index)
    mi["m5_ret1"] = mr.reindex(feat.index); mi["m5_ret6"] = (mc / mc.shift(6) - 1).reindex(feat.index); mi["m5_ret12"] = (mc / mc.shift(12) - 1).reindex(feat.index)
    mi["m5_vol20"] = mr.rolling(20, min_periods=10).std().reindex(feat.index); mi["m5_volratio"] = (m.volume / m.volume.rolling(20, min_periods=10).mean()).reindex(feat.index)
    mi["m5_ma20gap"] = (mc / mc.rolling(20, min_periods=10).mean() - 1).reindex(feat.index)
    mi["m5_missing"] = (~np.isfinite(mi["m5_ret1"])).astype(float)
    sclose = pd.Series(bars.close.to_numpy(), index=pd.to_datetime(bars.datetime)).reindex(feat.index)
    stockret = sclose.pct_change(); sr6 = sclose / sclose.shift(6) - 1
    mi["m5_rs6"] = sr6 - mi["m5_ret6"]; mi["m5_corr60"] = stockret.rolling(60, min_periods=30).corr(mr.reindex(feat.index)); mi["m5_beta60"] = stockret.rolling(60, min_periods=30).cov(mr.reindex(feat.index)) / mr.rolling(60, min_periods=30).var()
    mi["m5_beta60"] = mi["m5_beta60"].clip(-5, 5)
    # keep NaN until after standardization; missing flag only
    bg = pd.concat([di, mi], axis=1)
    return bg


def make_windows(X, idxs, window):
    return np.stack([X[i - window + 1: i + 1].T for i in idxs], axis=0).astype(np.float32)


def standardize(Xtr_raw, Xva_raw, Xte_raw):
    med = np.nanmedian(Xtr_raw, axis=(0, 2), keepdims=True); med = np.where(np.isfinite(med), med, 0.0)
    fill = lambda a: np.where(np.isfinite(a), a, med).astype(np.float32)
    Xtr_raw, Xva_raw, Xte_raw = fill(Xtr_raw), fill(Xva_raw), fill(Xte_raw)
    mu = Xtr_raw.mean(axis=(0, 2), keepdims=True); sd = Xtr_raw.std(axis=(0, 2), keepdims=True); sd = np.where((sd > 1e-9) & np.isfinite(sd), sd, 1.0)
    stand = lambda a: np.clip((a - mu) / sd, -5, 5).astype(np.float32)
    return stand(Xtr_raw), stand(Xva_raw), stand(Xte_raw), med, mu, sd


def train_tcn(seed, Xtr, ytr, Xva, yva, epochs=16, batch=256):
    torch.manual_seed(seed); np.random.seed(seed); torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    nf = Xtr.shape[1]; m = TCN(nf, hidden=32, levels=2, drop=0.15).cuda(); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    best = (1e9, None, 0); bad = 0; hist = []
    xva = torch.tensor(Xva).cuda(); yva_t = torch.tensor(yva).cuda()
    for ep in range(1, epochs + 1):
        m.train(); ix = np.random.permutation(len(Xtr)); losses = []
        for j in range(0, len(ix), batch):
            bi = ix[j:j + batch]; xb = torch.tensor(Xtr[bi]).cuda(); yb = torch.tensor(ytr[bi]).cuda()
            opt.zero_grad(); p = m(xb); loss = nn.functional.mse_loss(p, yb); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 2.0); opt.step(); losses.append(float(loss.detach().cpu()))
        m.eval()
        with torch.no_grad(): pv = m(xva); vmse = float(nn.functional.mse_loss(pv, yva_t).cpu())
        hist.append({"epoch": ep, "train_loss": round(float(np.mean(losses)), 5), "val_mse": round(vmse, 5)})
        if vmse < best[0] - 1e-5:
            best = (vmse, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}, ep); bad = 0
        else:
            bad += 1
            if bad >= 4: break
    m.load_state_dict(best[1]); return m, best


def main() -> int:
    t0 = time.time(); root = Path(__file__).resolve().parents[1]; out = root / "002130" / "intraday" / "5min" / "tcn_bg_v1"; out.mkdir(parents=True, exist_ok=True)
    bars = pd.read_csv(root / "002130" / "intraday" / "data" / "002130_5min_baostock_20200102_20261221.csv")
    bars = bars.rename(columns={"date": "dt"}); bars["datetime"] = pd.to_datetime(bars["dt"]); bars = bars.sort_values("datetime").reset_index(drop=True)
    feat = pd.read_csv(root / "002130" / "intraday" / "data" / "features_5min_long.csv", parse_dates=["datetime"]).set_index("datetime").reindex(bars.datetime)
    print("[wolong] features", feat.shape, "bars", bars.shape, flush=True)
    bg = build_background(root, bars, feat); print("[wolong] background", bg.shape, flush=True)
    F = pd.concat([feat, bg], axis=1); F = F.replace([np.inf, -np.inf], np.nan)
    close = pd.Series(bars.close.to_numpy(), index=bars.datetime)
    dates = F.index; idxs = np.arange(WINDOW - 1, len(F) - HORIZON - 1)
    fwd = close.shift(-(HORIZON + 1)) / close.shift(-1) - 1.0
    y = fwd.iloc[idxs].to_numpy(dtype=float); s_dates = dates[idxs]
    trm = s_dates < pd.Timestamp("2024-01-01"); vam = (s_dates >= pd.Timestamp("2024-01-01")) & (s_dates < pd.Timestamp("2025-01-01")); tem = s_dates >= pd.Timestamp("2025-01-01")
    arr = F.to_numpy(dtype=np.float32)
    def raw(mask):
        ii = idxs[mask]; return np.stack([arr[i - WINDOW + 1: i + 1].T for i in ii], axis=0).astype(np.float32)
    # baseline 36 and full
    configs = {"tcn_base": list(feat.columns), "tcn_bg": list(F.columns)}
    result = {}
    for cname, cols in configs.items():
        ci = [F.columns.get_loc(c) for c in cols]; a = arr[:, ci]
        def rw(mask):
            ii = idxs[mask]; return np.stack([a[i - WINDOW + 1: i + 1].T for i in ii], axis=0).astype(np.float32)
        Xtr, Xva, Xte = rw(trm), rw(vam), rw(tem)
        Xtr, Xva, Xte, med, mu, sd = standardize(Xtr, Xva, Xte)
        ytr_raw, yva_raw, yte_raw = y[trm], y[vam], y[tem]; lo, hi = np.quantile(ytr_raw, [0.005, 0.995]); ym = float(np.clip(ytr_raw, lo, hi).mean()); ys = float(np.clip(ytr_raw, lo, hi).std(ddof=1)) or 1.0
        ystd = lambda v: ((np.clip(v, lo, hi) - ym) / ys).astype(np.float32); ytr, yva = ystd(ytr_raw), ystd(yva_raw); yte = ystd(yte_raw)
        print(f"[wolong] {cname}: train={len(Xtr)} val={len(Xva)} test={len(Xte)} nf={len(cols)}", flush=True)
        preds = []; vps = []; seed_info = []; 
        for seed in SEEDS:
            m, b = train_tcn(seed, Xtr, ytr, Xva, yva)
            with torch.no_grad(): vp = m(torch.tensor(Xva).cuda()).cpu().numpy() * ys + ym; tp = m(torch.tensor(Xte).cuda()).cpu().numpy() * ys + ym
            vps.append(vp); preds.append(tp); seed_info.append({"seed": seed, "best_epoch": b[2], "val_mse": round(b[0], 4), "val_ic": round(spearman(vp, yva_raw), 4), "test_ic": round(spearman(tp, yte_raw), 4)})
            print(f"  {cname} seed{seed} ep={b[2]} val_ic={spearman(vp, yva_raw):.4f} test_ic={spearman(tp, yte_raw):.4f}", flush=True)
        vp = np.mean(vps, axis=0); tp = np.mean(preds, axis=0); testm = _metrics_reg(tp, yte_raw); valm = _metrics_reg(vp, yva_raw); block = _block_ic(tp, yte_raw, HORIZON)
        # backtest: HS300 daily close forward-filled to bars
        con = sqlite3.connect(str(root / "data" / "quant.db")); hs = pd.read_sql_query("SELECT date,close FROM index_daily WHERE index_code='000300' ORDER BY date", con); con.close()
        hs["date"] = pd.to_datetime(hs.date); hs = hs.set_index("date").close.astype(float); mkt = hs.reindex(dates.normalize()).ffill(); mkt.index = dates
        pred_map = dict(zip(dates[tem].strftime("%Y-%m-%d %H:%M:%S"), tp)); eq, bt = _weekly_backtest(dates[tem], pred_map, dates, close, mkt, threshold=0.0, step=HORIZON, key_fmt="%Y-%m-%d %H:%M:%S", periods_per_year=48.0 * 252.0)
        btm = bt.pop("_metrics", {})
        result[cname] = {"features": cols, "val": valm, "test": testm, "test_block_ic": block, "seeds": seed_info, "backtest": {"metrics": btm, **bt}}
        if cname == "tcn_bg":
            pd.DataFrame({"datetime": dates[tem].strftime("%Y-%m-%d %H:%M:%S"), "pred_6bar": tp, "actual_6bar": yte_raw, "pred": tp, "actual": yte_raw}).to_csv(out / "pred_test.csv", index=False, encoding="utf-8-sig")
            if not eq.empty: eq.reset_index().to_csv(out / "equity_test.csv", index=False, encoding="utf-8-sig")
            pd.DataFrame({"feature": cols, "mean": mu.reshape(-1), "std": sd.reshape(-1), "median": med.reshape(-1)}).to_csv(out / "scaler.csv", index=False, encoding="utf-8-sig")
        print(f"  {cname} TEST {testm} block {block} BT {btm}", flush=True)
    cnn = json.loads((root / "002130" / "intraday" / "5min" / "reports" / "cnn_5min_report.json").read_text(encoding="utf-8"))
    rep = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "type": "002130 5min TCN + long-history background pilot",
           "config": {"window": WINDOW, "horizon": HORIZON, "seeds": list(SEEDS), "train": "2020-2023", "val": "2024", "test": "2025-2026", "backtest": "same as cnn_5min; threshold 0; T+1; 7.5/12.5bp; long/cash"},
           "background": {"daily_industry": "其他电子Ⅱ 31 peers, lagged 1 trading day", "market_regime_daily": ["dd252", "rsi14", "breadth20", "breadth60", "amt_z", "style_spread60", "near_high", "bottom_trigger", "high_vol", "mkt_ret20", "mkt_ret60"], "market_intraday": ["m5_ret1", "m5_ret6", "m5_ret12", "m5_vol20", "m5_volratio", "m5_ma20gap", "m5_missing", "m5_rs6", "m5_corr60", "m5_beta60"], "note": "000905 5min only to 2026-05-29; after that m5_missing=1 and market intraday features filled at training median; 79-industry-ETF 5min (42d) NOT used in training."},
           "results": result, "cnn_baseline": {"test": cnn["metrics"]["test"], "test_block_ic": cnn["metrics"]["test_block_ic"], "backtest": cnn["backtest"]["metrics"]},
           "caveats": ["Single stock, one path; 002130 is a hot theme stock; cannot generalize to full-A.", "TCN pilot uses 36 features; background is daily industry/market and 000905 intraday; ETF 5min only 42d not used.", "Background feature selection not tuned; test read once; 3 seeds; no walk-forward; no capacity/limit-up/order-book; 5min costs may be underestimated.", "Research only; not investment advice."]}
    (out / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", out / "report.json", "elapsed", round(time.time() - t0, 0), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
