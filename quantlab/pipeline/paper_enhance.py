"""Paper-factor enhancement: value/quality/low-risk/reversal/MAX/52w/liquidity/growth.

Evaluate long-only top30 and long-short top30-bottom30, compare 19-rep baseline vs paper sleeve.
Historical research only.
"""
from __future__ import annotations

import json

import duckdb
import numpy as np
import pandas as pd

from ..core.paths import LAKE, REPORTS
from ..evaluation.metrics import max_drawdown, sharpe
from ..standard.batch_ic import PANEL, UPARTS


def _metric(x):
    nav = (1 + x).cumprod()
    return {"months": len(x), "total": round(float(nav.iloc[-1] - 1), 4), "sharpe": round(sharpe(x, 12), 2), "mdd": round(max_drawdown(nav.to_numpy()), 4)}


def main() -> int:
    sel = json.loads((REPORTS / "factor_final_selection_v1.json").read_text(encoding="utf-8")); reps = sel["representatives"]
    um = set(json.loads((LAKE / "factors" / "user_alpha_v1" / "manifest.json").read_text(encoding="utf-8"))["factors"])
    sn = [f for f in reps if f not in um]; un = [f for f in reps if f in um]
    con = duckdb.connect(); ad = [str(r[0]) for r in con.execute(f"SELECT DISTINCT date FROM read_parquet('{PANEL.as_posix()}') ORDER BY date").fetchall()]
    s = pd.Series(pd.to_datetime(ad)); me = s.groupby(s.dt.to_period("M")).max().dt.strftime("%Y-%m-%d").tolist(); dates = [x for x in me if "2020-04-01" <= x <= "2026-10-31"]
    con.register("ds", pd.DataFrame({"date": dates}))
    cols = ["date", "code", "industry", "amount_20", "fwd_20", "ep_ttm", "bp", "roe_ttm", "gross_margin", "ocf_yield", "ocf_to_eps", "vol_20", "vol_60", "range_20", "downside_vol_20", "ret_5", "ret_20", "high_250_gap", "turn_20", "amihud_20", "net_profit_yoy", "revenue_yoy"] + sn
    d = con.execute(f"SELECT {','.join(cols)} FROM read_parquet('{PANEL.as_posix()}') WHERE eligible_ic=1 AND date IN (SELECT date FROM ds)").df(); con.close()
    c2 = duckdb.connect(); c2.register("ds2", pd.DataFrame({"date": dates})); u = c2.execute(f"SELECT u.date,u.code,{','.join(['u.'+f for f in un])} FROM read_parquet('{UPARTS.as_posix()}') u JOIN ds2 ON u.date=ds2.date").df(); c2.close()
    d = d.merge(u, on=["date", "code"], how="inner")
    # MAX: max daily return in trailing 20 trading days, computed from daily bars
    bars = LAKE / "curated" / "daily_bars.parquet"
    c3 = duckdb.connect(); mx = c3.execute(f"""SELECT code,date,max(pctChg) OVER (PARTITION BY code ORDER BY date ROWS BETWEEN 19 PRECEDING AND CURRENT ROW) AS max_ret_20
        FROM read_parquet('{bars.as_posix()}') WHERE date >= '2019-12-01' AND date <= '2026-10-31'""").df(); c3.close()
    mx = mx[mx.date.isin(set(dates))]; d = d.merge(mx, on=["date", "code"], how="left")
    # paper categories (fixed economic signs)
    cats = {
        "value": ([("ep_ttm", 1), ("bp", 1)], 1),
        "quality": ([("roe_ttm", 1), ("gross_margin", 1), ("ocf_yield", 1), ("ocf_to_eps", 1)], 1),
        "low_risk": ([("vol_20", -1), ("vol_60", -1), ("range_20", -1), ("downside_vol_20", -1)], 1),
        "reversal": ([("ret_5", -1), ("ret_20", -1)], 1),
        "max": ([("max_ret_20", -1)], 1),
        "high_52w": ([("high_250_gap", 1)], 1),
        "liquidity": ([("turn_20", -1), ("amount_20", -1), ("amihud_20", 1)], 1),
        "growth": ([("net_profit_yoy", 1), ("revenue_yoy", 1)], 1),
    }
    for cat, (items, _) in cats.items():
        for f, sg in items:
            if f not in d: d[f] = np.nan
        for dt, g in d.groupby("date", sort=True):
            zs = []
            for f, sg in items:
                x = g[f].replace([np.inf, -np.inf], np.nan)
                z = x.rank(pct=True) - 0.5
                zs.append(z * sg)
            d.loc[g.index, "p_" + cat] = pd.concat(zs, axis=1).mean(axis=1).to_numpy()
    # category equal weight, then industry neutral z
    pcols = list("p_" + c for c in cats)
    for dt, g in d.groupby("date", sort=True):
        raw = g[pcols].mean(axis=1); ind = g["industry"].fillna("未分类").astype(str); raw = raw - raw.groupby(ind).transform("mean")
        sd = raw.std(); d.loc[g.index, "paper_raw"] = (raw / sd if sd > 0 else raw).to_numpy()
    # 19 baseline raw (industry neutral z)
    S = {r["factor"]: r for r in sel["candidate_table"]}; sign = {f: float(np.sign(S[f]["train_ic"])) for f in reps}
    for dt, g in d.groupby("date", sort=True):
        z = g[reps].rank(pct=True) - 0.5; z = z.mul([sign[f] for f in reps], axis=1); raw = z.mean(axis=1)
        ind = g["industry"].fillna("未分类").astype(str); raw = raw - raw.groupby(ind).transform("mean"); sd = raw.std(); d.loc[g.index, "base_raw"] = (raw / sd if sd > 0 else raw).to_numpy()
    # composites
    variants = {"19_base": d.base_raw, "paper_only": d.paper_raw, "19_paper_70_30": .7 * d.base_raw + .3 * d.paper_raw, "19_paper_50_50": .5 * d.base_raw + .5 * d.paper_raw, "19_paper_30_70": .3 * d.base_raw + .7 * d.paper_raw}
    rows = []; ev = [x for x in dates if "2023-01-01" <= x <= "2026-10-31"]
    for name, sc in variants.items():
        d["score"] = sc; old = []
        for dt in ev:
            g = d[d.date == dt].dropna(subset=["score", "fwd_20"]); top500 = g.nlargest(500, "amount_20"); pool = top500.copy(); pool["rank"] = pool.score.rank(ascending=False, method="first")
            keep = [c for c in old if c in set(pool.code)]; keep = [c for c in keep if float(pool.loc[pool.code == c, "rank"].iloc[0]) <= 45][:30]; indc = {}
            for c in keep: indc[str(pool.loc[pool.code == c, "industry"].iloc[0])] = indc.get(str(pool.loc[pool.code == c, "industry"].iloc[0]), 0) + 1
            new = keep[:]
            for _, r in pool.sort_values("rank").iterrows():
                if len(new) >= 30: break
                if r.code in new: continue
                ii = str(r.industry)
                if indc.get(ii, 0) >= 9: continue
                new.append(r.code); indc[ii] = indc.get(ii, 0) + 1
            oldw = {c: 1 / len(old) for c in old} if old else {}; wt = {c: 1 / len(new) for c in new}
            buy = sum(max(0, wt.get(c, 0) - oldw.get(c, 0)) for c in set(wt) | set(oldw)); sell = sum(max(0, oldw.get(c, 0) - wt.get(c, 0)) for c in set(wt) | set(oldw)); cost = buy * .00075 + sell * .00125
            fwd = pool.set_index("code")["fwd_20"]; gross = float((pd.Series(wt) * fwd.reindex(list(wt))).sum()); net = (1 + gross) * (1 - cost) - 1
            b = pool.nsmallest(30, "score"); bf = float(b.fwd_20.mean()); ls = gross - bf - 0.0010
            rows.append({"variant": name, "date": dt, "gross": gross, "net": net, "ls": ls}); old = new
    r = pd.DataFrame(rows); r.to_csv(REPORTS / "paper_enhance_v1_trades.csv", index=False, encoding="utf-8-sig")
    out = {"schema": "paper_enhance_v1", "categories": {k: [f for f, _ in v[0]] for k, v in cats.items()}, "variants": {}, "note": "industry-neutral; top500 amount, top30, buffer45, industry<=9; fwd_20; cost 7.5/12.5bp; long-short cost proxy 10bp/mo; missing: accruals, asset growth, SUE (not in fullA_v2)"}
    for name in variants:
        x = r[r.variant == name]
        out["variants"][name] = {"long": _metric(x.net), "long_2023": _metric(x[x.date < "2024-01-01"].net), "long_2024_2026": _metric(x[x.date >= "2024-01-01"].net), "ls": _metric(x.ls), "ls_2023": _metric(x[x.date < "2024-01-01"].ls), "ls_2024_2026": _metric(x[x.date >= "2024-01-01"].ls)}
    (REPORTS / "paper_enhance_v1.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out["variants"], ensure_ascii=False, indent=1)); print("saved reports/paper_enhance_v1.json"); return 0


if __name__ == "__main__":
    raise SystemExit(main())
