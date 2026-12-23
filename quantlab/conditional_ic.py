"""Layered conditional RankIC: does a signal work under multiple conditions?

Conditions: market trend/MA200, near 250d high (resistance), volatility regime,
style (bank/dividend vs growth ETF 60d relative), liquidity bucket.
Exploratory only; 83 monthly cross-sections; no multiple-testing correction.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_settings
from .utils import now_iso, write_json


FACTORS = ["trend_align", "ma60_gap", "ret_60", "mom_12_1", "breakout_20", "gap_open_20",
           "rev_accel", "profit_accel", "max_ret_20", "limit_up_20", "range_20", "bp", "ep_ttm", "roe_ttm"]


def _ic(g, f):
    x = g[f].rank(pct=True); y = g["label20"].rank(pct=True); m = x.notna() & y.notna()
    if m.sum() < 80: return np.nan
    return float(x[m].corr(y[m]))


def main() -> int:
    s = load_settings(); repo = Path(s["paths"].root); lake = repo / "data_lake"
    out = lake / "studies" / "conditional_rank_ic_v1"; out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(lake / "studies" / "rank_indicator_screen_v1" / "snapshot_monthly.parquet")
    df["amt_r"] = df.groupby("date")["amount_20"].rank(pct=True)
    df["liq"] = np.where(df.amt_r > 0.7, "high", np.where(df.amt_r > 0.3, "mid", "low"))
    c = sqlite3.connect(str(repo / "data" / "quant.db"))
    idx = pd.read_sql_query("SELECT date, open, high, low, close FROM index_daily WHERE index_code='000300' ORDER BY date", c)
    px = pd.read_sql_query("SELECT symbol, date, close, pct_chg FROM prices_daily WHERE symbol IN ('512800','510880','159915') ORDER BY symbol, date", c)
    c.close()
    idx["date"] = idx["date"].astype(str); idx = idx.set_index("date")
    for col in ["close", "high", "low"]: idx[col] = pd.to_numeric(idx[col], errors="coerce")
    idx["ma20"] = idx.close.rolling(20).mean(); idx["ma60"] = idx.close.rolling(60).mean(); idx["ma200"] = idx.close.rolling(200).mean()
    idx["ret20"] = idx.close.pct_change(20); idx["ret60"] = idx.close.pct_change(60); idx["ret120"] = idx.close.pct_change(120)
    idx["dist_high250"] = idx.close / idx.high.rolling(250).max() - 1
    idx["vol20"] = idx.close.pct_change().rolling(20).std() * np.sqrt(252)
    idx["vol_med"] = idx["vol20"].rolling(252).median()
    idx["trend"] = np.where((idx.close > idx.ma200) & (idx.ret60 > 0), "up",
                     np.where((idx.close < idx.ma200) & (idx.ret60 < 0), "down", "neutral"))
    idx["near_high"] = np.where(idx.dist_high250 > -0.02, "near_high", "away")
    idx["vol_regime"] = np.where(idx.vol20 > idx.vol_med, "high_vol", "low_vol")
    # style: bank/dividend vs growth (创业板), 60d return diff
    px["date"] = px["date"].astype(str)
    piv = px.pivot(index="date", columns="symbol", values="pct_chg").sort_index() / 100.0
    def_ret = piv[["512800", "510880"]].mean(axis=1).add(1).cumprod().pct_change(60)
    gro_ret = (1 + piv["159915"]).cumprod().pct_change(60)
    style = (def_ret - gro_ret).rename("style_spread")
    idx = idx.join(style, how="left")
    idx["style"] = np.where(idx.style_spread > 0, "defensive", "growth")
    sig_dates = sorted(df.date.unique())
    mkt = idx.reindex(sig_dates)
    print("[cond] signals", len(sig_dates), "missing mkt", int(mkt.close.isna().sum()), "trend counts", mkt.trend.value_counts().to_dict(), "style", mkt.style.value_counts().to_dict(), "near", mkt.near_high.value_counts().to_dict(), "vol", mkt.vol_regime.value_counts().to_dict())
    maps = {d: mkt.loc[d] for d in sig_dates}
    df["trend"] = df.date.map(lambda x: maps[x].trend)
    df["near_high"] = df.date.map(lambda x: maps[x].near_high)
    df["vol_regime"] = df.date.map(lambda x: maps[x].vol_regime)
    df["style_r"] = df.date.map(lambda x: maps[x].style if pd.notna(maps[x].style) else "unknown")
    conds = {
        "ALL": df,
        "trend_up": df[df.trend == "up"], "trend_down": df[df.trend == "down"], "trend_neutral": df[df.trend == "neutral"],
        "near_high": df[df.near_high == "near_high"], "away_high": df[df.near_high == "away"],
        "high_vol": df[df.vol_regime == "high_vol"], "low_vol": df[df.vol_regime == "low_vol"],
        "defensive_style": df[df.style_r == "defensive"], "growth_style": df[df.style_r == "growth"],
        "high_liq": df[df.liq == "high"], "mid_liq": df[df.liq == "mid"], "low_liq": df[df.liq == "low"],
        "high_liq&up": df[(df.liq == "high") & (df.trend == "up")],
        "high_liq&down": df[(df.liq == "high") & (df.trend == "down")],
        "high_liq&near_high": df[(df.liq == "high") & (df.near_high == "near_high")],
        "high_liq&away_high": df[(df.liq == "high") & (df.near_high == "away")],
        "high_liq&defensive": df[(df.liq == "high") & (df.style_r == "defensive")],
        "high_liq&growth": df[(df.liq == "high") & (df.style_r == "growth")],
        "mid_liq&up": df[(df.liq == "mid") & (df.trend == "up")],
        "low_liq&up": df[(df.liq == "low") & (df.trend == "up")],
    }
    rows = []
    for cname, g in conds.items():
        nd = g.date.nunique()
        for f in FACTORS:
            icd = g.groupby("date").apply(lambda x: _ic(x, f)).dropna()
            rows.append({"cond": cname, "factor": f, "n_days": int(len(icd)), "n_stocks": int(len(g)), "mean_ic": round(float(icd.mean()), 4),
                         "t_stat": round(float(icd.mean() / icd.std() * np.sqrt(len(icd))), 2) if len(icd) > 2 else None,
                         "pos_rate": round(float((icd > 0).mean()), 2) if len(icd) else None})
    res = pd.DataFrame(rows); res.to_csv(out / "conditional_ic.csv", index=False, encoding="utf-8-sig")
    for cname in conds:
        z = res[res.cond == cname].sort_values("mean_ic", key=lambda x: x.abs(), ascending=False)
        print("\n==", cname, "months", int(z.n_days.max() if len(z) else 0), "==")
        print(z[["factor", "mean_ic", "t_stat", "pos_rate"]].to_string(index=False))
    write_json(out / "report.json", {"generated_at": now_iso(), "n_signals": len(sig_dates), "conditions": {k: {"months": int(v.date.nunique()), "stocks": int(len(v))} for k, v in conds.items()}, "rows": res.to_dict("records"), "note": "Exploratory layered conditional IC, 83 months; no multiple-testing correction; style uses 512800+510880 vs 159915 60d pct_chg; near_high = close within 2% of 250d high."})
    print("saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
