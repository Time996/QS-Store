"""Paper-only long-only + cash/regime overlays (allow empty position)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..core.paths import LAKE, REPORTS


def _met(x):
    nav = (1 + x).cumprod()
    return {"months": len(x), "total": round(float(nav.iloc[-1] - 1), 4), "mdd": round(float((nav / nav.cummax() - 1).min()), 4), "sharpe": round(float(x.mean() / x.std() * np.sqrt(12)), 2)}


def main() -> int:
    p = pd.read_csv(REPORTS / "paper_enhance_v1_trades.csv"); p = p[p.variant == "paper_only"][["date", "net"]].reset_index(drop=True).copy(); p["date"] = p.date.astype(str)
    dc = pd.read_csv(LAKE / "studies" / "bottom_triggers_v1" / "daily_conditions.csv", index_col=0); dc.index = pd.to_datetime(dc.index.astype(str)); close = dc.close.astype(float); ma200 = close.rolling(200, min_periods=100).mean(); below = (close < ma200)
    # full historical monthly HS300 returns; trailing 6/12m at each signal date (no truncation at 2023)
    me = close.groupby(close.index.to_period("M")).tail(1); hm = me.pct_change(); hm.index = hm.index.strftime("%Y-%m-%d"); hm = hm.dropna()
    p["hs6"] = np.nan; p["hs12"] = np.nan
    for i, dt in enumerate(p.date):
        if dt not in hm.index: continue
        k = list(hm.index).index(dt)
        if k >= 5: p.loc[i, "hs6"] = (1 + hm.iloc[k - 5:k + 1]).prod() - 1
        if k >= 11: p.loc[i, "hs12"] = (1 + hm.iloc[k - 11:k + 1]).prod() - 1
    p["below"] = below.reindex(pd.to_datetime(p.date)).fillna(False).to_numpy()
    p["ma200_0"] = np.where(p.below, 0.0, p.net); p["ma200_50"] = np.where(p.below, .5 * p.net, p.net)
    p["hs6_0"] = np.where(p.hs6 < 0, 0.0, p.net); p["hs12_0"] = np.where(p.hs12 < 0, 0.0, p.net)
    p["both_0"] = np.where((p.hs6 < 0) | p.below, 0.0, p.net); p["both_50"] = np.where((p.hs6 < 0) | p.below, .5 * p.net, p.net)
    cols = ["net", "ma200_0", "ma200_50", "hs6_0", "hs12_0", "both_0", "both_50"]
    out = {"schema": "paper_cash_v1", "note": "paper_only top30; cash=0 return; HS300<MA200 or trailing 6/12m HS return<0; full HS history used; research backtest", "all": {}, "2023": {}, "2024_2026": {}}
    for c in cols:
        out["all"][c] = _met(p[c]); out["2023"][c] = _met(p.loc[p.date < "2024-01-01", c]); out["2024_2026"][c] = _met(p.loc[p.date >= "2024-01-01", c])
    out["cash_months"] = {"below_ma200": int(p.below.sum()), "hs6_neg": int((p.hs6 < 0).sum()), "both": int(((p.hs6 < 0) | p.below).sum())}
    p.to_csv(REPORTS / "paper_cash_v1_trades.csv", index=False, encoding="utf-8-sig"); (REPORTS / "paper_cash_v1.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"all": out["all"], "2023": out["2023"], "2024_2026": out["2024_2026"], "cash_months": out["cash_months"]}, ensure_ascii=False, indent=2)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
