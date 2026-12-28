"""Multi-asset ETF trend + inverse-vol risk parity; combine with 19-factor composite.

Universe: broad China equity, dividend, bonds, gold, soy meal, Nasdaq, S&P500, Hang Seng, H-shares, China internet.
Signal monthly: 12m momentum>0 and close>10m MA; weights inverse 60d vol; cap 30%; vol target 12%; no leverage.
Historical research only.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..core import RunContext
from ..core.paths import LAKE, REPORTS
from ..evaluation.metrics import max_drawdown, sharpe


def _month_ends(idx):
    s = pd.Series(pd.to_datetime(idx)); return s.groupby(s.dt.to_period("M")).max().dt.strftime("%Y-%m-%d").tolist()


def main() -> int:
    d = pd.read_parquet(LAKE / "multi_asset" / "etf_daily.parquet")
    d["date"] = pd.to_datetime(d["date"]); close = d.pivot(index="date", columns="code", values="close").sort_index().astype(float)
    names = d.drop_duplicates("code").set_index("code")["name"].to_dict()
    ret = close.pct_change(); vol60 = ret.rolling(60, min_periods=40).std() * np.sqrt(252); ma10 = close.rolling(10, min_periods=8).mean()
    me = pd.to_datetime(_month_ends(close.index))
    start = "2020-01-31"; end = "2026-10-30"
    sig_dates = [x for x in me if pd.Timestamp(start) <= x <= pd.Timestamp(end)]
    old = {}; rows = []
    for dt in sig_dates:
        if dt not in close.index: continue
        c = close.loc[:dt].iloc[-1]; v = vol60.loc[:dt].iloc[-1]; ma = ma10.loc[:dt].iloc[-1]; mom = close.loc[:dt].iloc[-1] / close.loc[:dt].shift(12).iloc[-1] - 1 if len(close.loc[:dt]) > 12 else pd.Series(np.nan, index=close.columns)
        elig = [(x, v[x]) for x in close.columns if np.isfinite(c[x]) and np.isfinite(v[x]) and np.isfinite(ma[x]) and c[x] > ma[x] and mom.get(x, -1) > 0 and v[x] > 0]
        if elig:
            iv = {x: 1.0 / v for x, v in elig}; tot = sum(iv.values()); w = {x: min(0.30, iv[x] / tot) for x in iv}; s = sum(w.values()); w = {x: v / s for x, v in w.items()}
            ptf_v = float(np.sqrt(sum((w[x] * v) ** 2 for x, v in elig)))  # diag approx
            scale = min(1.0, 0.12 / ptf_v) if ptf_v > 0 else 1.0
            w = {x: v * scale for x, v in w.items()}
        else:
            w = {}
        nxt_me = [x for x in me if x > dt]
        if not nxt_me: continue
        nxt = nxt_me[0]
        if nxt not in close.index: continue
        rr = close.loc[nxt] / c - 1
        gross = float(sum(w[x] * rr[x] for x in w)); cash = 1 - sum(w.values())
        buy = sum(max(0, w.get(x, 0) - old.get(x, 0)) for x in set(w) | set(old)); sell = sum(max(0, old.get(x, 0) - w.get(x, 0)) for x in set(w) | set(old)); cost = buy * 0.00075 + sell * 0.00125
        rows.append({"date": str(dt.date()), "n": len(w), "gross": gross, "cost": cost, "net": (1 + gross) * (1 - cost) - 1 + 0.0 * cash, "turnover": buy + sell, "cash": cash, "growth_scale": scale if elig else 0.0})
        old = w
    per = pd.DataFrame(rows); per.to_csv(REPORTS / "multi_asset_trades.csv", index=False, encoding="utf-8-sig")
    # benchmark HS300 ETF itself (or equal-weight all ETFs)
    c0 = "sh.510300"; hs = close[c0].reindex(pd.to_datetime(per.date) if len(per) else []).pct_change().fillna(0)
    # align via month ends: return from signal date to next month end
    def series_period(per_sub, col):
        x = per_sub[col]; nav = (1 + x).cumprod(); return {"months": len(x), "total_net": round(float(nav.iloc[-1] - 1), 4) if len(x) else None,
                                                              "sharpe": round(sharpe(x, 12), 2), "mdd": round(max_drawdown(nav.to_numpy()), 4),
                                                              "mean": round(float(x.mean()), 4), "turnover": round(float(per_sub.turnover.mean()), 3) if len(x) else None}
    def window(lo, hi):
        return per[(per.date >= lo) & (per.date <= hi)]
    # hs benchmark monthly from daily close at month ends
    hs_me = close["sh.510300"].reindex(me).pct_change(); hs_map = {str(x.date()): float(v) for x, v in hs_me.items()}
    per["hs300"] = per.date.map(hs_map).fillna(0.0)
    out = {"schema": "multi_asset_trend_v1", "universe": [{"code": k, "name": v} for k, v in names.items()], "strategy": "monthly 12m momentum + close>10m MA; inverse 60d vol; 30% cap; 12% vol target (no leverage); linear 7.5/12.5bp",
           "all": series_period(per, "net"), "hs300_all": series_period(per, "hs300"),
           "by_period": {k: {"strat": series_period(window(lo, hi), "net"), "hs300": series_period(window(lo, hi), "hs300")} for k, (lo, hi) in {"2020_2022": ("2020-01-01", "2022-12-31"), "2023": ("2023-01-01", "2023-12-31"), "2024_2026": ("2024-01-01", "2026-10-31")}.items()}}
    # combine with 19-factor composite v2 on overlap
    fp = REPORTS / "factor_composite_v2_trades.csv"
    if fp.exists():
        f = pd.read_csv(fp); f["date"] = f["date"].astype(str); m = per.merge(f[["date", "net"]].rename(columns={"net": "factor_net"}), on="date")
        m["combo_50"] = 0.5 * m["net"] + 0.5 * m["factor_net"]
        m["combo_70_30"] = 0.7 * m["net"] + 0.3 * m["factor_net"]
        out["combo"] = {k: {"months": len(m), "total_net": round(float((1 + m[k]).prod() - 1), 4), "mean": round(float(m[k].mean()), 4), "sharpe": round(sharpe(m[k], 12), 2), "mdd": round(max_drawdown((1 + m[k]).cumprod().to_numpy()), 4)} for k in ["combo_50", "combo_70_30", "net", "factor_net"]}
        m.to_csv(REPORTS / "multi_asset_combo_trades.csv", index=False, encoding="utf-8-sig")
    (REPORTS / "multi_asset_trend_v1.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"all": out["all"], "by_period": out["by_period"], "combo": out.get("combo")}, ensure_ascii=False, indent=2)); print("saved reports/multi_asset_trend_v1.json"); return 0


if __name__ == "__main__":
    raise SystemExit(main())
