"""Incremental test for the expanded rank indicators (monthly, T+1 20d).

1) residual RankIC after controlling for an existing-factor rank composite E
2) new composite N (effective new signals); E+N; quintile long-short after costs.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_settings
from .utils import now_iso, write_json


BASE = ["range_20", "vol_20", "vol_60", "turn_20", "ret_20", "ret_60", "ma60_gap", "ma200_gap",
        "bp", "ep_ttm", "roe_ttm", "gross_margin", "ocf_to_eps", "revenue_yoy", "net_profit_yoy"]
NEW_SIGNED = {"max_ret_20": -1, "limit_up_20": -1, "gap_open_20": 1, "rev_accel": 1,
              "profit_accel": 1, "roe_change": 1, "intraday_strength_20": -1, "trend_align": -1}


def main() -> int:
    s = load_settings(); repo = Path(s["paths"].root); lake = repo / "data_lake"
    out = lake / "studies" / "rank_indicator_screen_v1"
    df = pd.read_parquet(out / "snapshot_monthly.parquet")
    ic = pd.read_csv(out / "ic_allA.csv").set_index("indicator")
    base = [c for c in BASE if c in df.columns and c in ic.index and np.isfinite(ic.loc[c, "mean_ic"])]
    signs = {c: (1 if ic.loc[c, "mean_ic"] > 0 else -1) for c in base}
    print("[inc] snapshot", df.shape, "base", len(base), flush=True)
    # per-date ranks and composites
    ic_rows = []
    resid = {c: [] for c in NEW_SIGNED}
    panels = []
    for d, g in df.groupby("date"):
        g = g.copy()
        y = g["label20"].astype(float)
        if y.notna().sum() < 100: continue
        yr = y.rank(pct=True)
        r = {}
        for c in base:
            r[c] = g[c].rank(pct=True)
        E = pd.concat([signs[c] * r[c] for c in base], axis=1).mean(axis=1)
        Er = E.rank(pct=True)
        N = pd.concat([sgn * g[c].rank(pct=True) for c, sgn in NEW_SIGNED.items()], axis=1).mean(axis=1)
        Nr = N.rank(pct=True)
        for c, sgn in NEW_SIGNED.items():
            xr = g[c].rank(pct=True)
            m = xr.notna() & yr.notna() & Er.notna()
            if m.sum() < 100: continue
            # residualize x on E (same date, OLS with intercept)
            xv = xr[m].values; ev = Er[m].values; yv = yr[m].values
            b = np.cov(xv, ev, ddof=0)[0, 1] / (np.var(ev) + 1e-12)
            a = xv.mean() - b * ev.mean()
            res = xv - (a + b * ev)
            ic_raw = float(np.corrcoef(xv, yv)[0, 1])
            ic_res = float(np.corrcoef(res, yv)[0, 1])
            ic_rows.append({"indicator": c, "date": d, "ic_raw": ic_raw, "ic_resid_E": ic_res})
        rr = {"date": d, "E": Er, "N": Nr, "EN": (0.5 * Er + 0.5 * Nr).rank(pct=True), "y": y, "label20": y}
        panels.append(pd.DataFrame(rr).assign(amount_20=g["amount_20"].values, date=d))
    icdf = pd.DataFrame(ic_rows)
    summ = icdf.groupby("indicator").agg(mean_raw=("ic_raw", "mean"), t_raw=("ic_raw", lambda x: x.mean() / x.std() * np.sqrt(len(x))),
                                         mean_resid=("ic_resid_E", "mean"), t_resid=("ic_resid_E", lambda x: x.mean() / x.std() * np.sqrt(len(x))),
                                         icir_resid=("ic_resid_E", lambda x: x.mean() / x.std()), n=("ic_raw", "size")).sort_values("mean_resid")
    print("\n[Incremental residual IC after existing-factor composite E]")
    print(summ.round(4).to_string())
    # long-short quintile portfolios
    pan = pd.concat(panels, ignore_index=True)
    port_rows = []
    for name in ["E", "N", "EN"]:
        prev_top = set(); prev_bot = set(); rets = []; tos = []; costs = []
        for d, g in pan.groupby("date"):
            g = g.dropna(subset=[name, "label20"]).copy()
            n = len(g); k = max(20, int(n * 0.2))
            g = g.sort_values(name, ascending=False)
            top = g.head(k); bot = g.tail(k)
            gross = top["label20"].mean() - bot["label20"].mean()
            top_set = set(top.index); bot_set = set(bot.index)
            t_top = 1 - len(top_set & prev_top) / max(k, 1); t_bot = 1 - len(bot_set & prev_bot) / max(k, 1)
            # long-short: buy top/sell bottom; cost approx on both legs; use one-way cost 10bp
            cost = (t_top + t_bot) * 0.0010
            rets.append(gross - cost); tos.append((t_top + t_bot) / 2); costs.append(cost)
            prev_top, prev_bot = top_set, bot_set
        r = pd.Series(rets)
        nav = (1 + r).cumprod()
        port_rows.append({"signal": name, "months": len(r), "mean_monthly_net": round(r.mean(), 4), "t_stat": round(r.mean() / r.std() * np.sqrt(len(r)), 2),
                          "ann_sharpe": round(r.mean() / r.std() * np.sqrt(12), 2), "ann_return": round((1 + r).prod() ** (12 / len(r)) - 1, 4),
                          "max_drawdown": round((nav / nav.cummax() - 1).min(), 4), "avg_oneway_turnover": round(float(np.mean(tos)), 2),
                          "total_cost": round(float(np.sum(costs)), 4)})
    pr = pd.DataFrame(port_rows)
    print("\n[Long-short top/bottom 20%, monthly, net of ~10bp one-way cost]")
    print(pr.to_string(index=False))
    # Long-only top quintile, all eligible and non-micro; excess vs same-universe EW
    pan["amt_rank"] = pan.groupby("date")["amount_20"].rank(pct=True)
    lo_rows = []
    for uni in ("all", "nonmicro"):
        for name in ("E", "N", "EN"):
            prev = set(); rets = []; exs = []; tos = []; mdds = []
            for d, g in pan.groupby("date"):
                gg = g.dropna(subset=[name, "label20"]).copy()
                if uni == "nonmicro":
                    gg = gg[gg.amt_rank > 0.30]
                if len(gg) < 100: continue
                k = max(20, int(len(gg) * 0.2))
                top = gg.sort_values(name, ascending=False).head(k)
                gross = top["label20"].mean(); bench = gg["label20"].mean()
                ts = set(top.index); turn = 1 - len(ts & prev) / max(len(ts), 1); prev = ts
                net = gross - turn * 0.0010
                rets.append(net); exs.append(net - bench); tos.append(turn)
            r = pd.Series(exs); nav = (1 + pd.Series(rets)).cumprod()
            lo_rows.append({"universe": uni, "signal": name, "months": len(r), "mean_monthly_excess": round(r.mean(), 4),
                            "excess_t": round(r.mean() / r.std() * np.sqrt(len(r)), 2) if r.std() else None,
                            "excess_ann_sharpe": round(r.mean() / r.std() * np.sqrt(12), 2) if r.std() else None,
                            "ann_return_net": round((1 + pd.Series(rets)).prod() ** (12 / len(rets)) - 1, 4),
                            "max_drawdown": round((nav / nav.cummax() - 1).min(), 4),
                            "avg_oneway_turnover": round(float(np.mean(tos)), 2)})
    lo = pd.DataFrame(lo_rows)
    print("\n[Long-only top quintile, net of 10bp one-way, excess vs same-universe EW]")
    print(lo.to_string(index=False))
    # correlations among new & E (pooled cross-sectional ranks, demeaned by date)
    corr_cols = list(NEW_SIGNED.keys()) + ["E"]
    for c in corr_cols:
        if c == "E": continue
    tmp = df.copy()
    for c in NEW_SIGNED:
        tmp[c] = tmp.groupby("date")[c].rank(pct=True)
    cm = tmp[list(NEW_SIGNED.keys())].corr()
    print("\n[new indicator correlations pooled ranks]")
    print(cm.round(2).to_string())
    write_json(out / "incremental_report.json", {"generated_at": now_iso(), "base_factors": base, "base_signs": signs,
               "residual_ic": summ.reset_index().to_dict("records"), "long_short": pr.to_dict("records"), "long_only": lo.to_dict("records"),
               "new_corr": cm.to_dict(), "notes": "Residual IC after controlling E (existing-factor rank composite); quintile LS net 10bp one-way; monthly timing, T+1 20d label; exploratory, multiple testing not corrected."})
    summ.to_csv(out / "incremental_ic.csv", encoding="utf-8-sig"); pr.to_csv(out / "new_composite_longshort.csv", index=False, encoding="utf-8-sig")
    lo.to_csv(out / "long_only_topquintile.csv", index=False, encoding="utf-8-sig")
    print("saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
