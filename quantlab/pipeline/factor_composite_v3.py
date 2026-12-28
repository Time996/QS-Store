"""Final research composite v2: 19 representatives, industry-neutral score (vs v1 raw score).

Selection: train 2020-2022 FDR + 2023/post same-sign (already done in final_selection).
Portfolio: fwd_20, top500 amount, top30 composite score, buffer45, industry<=9, equal weight, linear costs.
2024-2026 is contaminated post-hoc; 2023 validation; NOT production whitelist.
"""
from __future__ import annotations

import json
import sys

import duckdb
import numpy as np
import pandas as pd

from ..core import RunContext
from ..core.paths import LAKE, REPORTS
from ..evaluation.metrics import max_drawdown, sharpe
from ..risk import fit_risk_model
from ..standard.batch_ic import PANEL, UPARTS
from .walkforward_linear import period_metrics


def main() -> int:
    sel = json.loads((REPORTS / "factor_final_selection_v1.json").read_text(encoding="utf-8")); reps = sel["representatives"]
    man = json.loads((LAKE / "factors" / "user_alpha_v1" / "manifest.json").read_text(encoding="utf-8")); uset = set(man["factors"])
    self_names = [f for f in reps if f not in uset]; user_names = [f for f in reps if f in uset]
    con = duckdb.connect(); all_dates = [str(r[0]) for r in con.execute(f"SELECT DISTINCT date FROM read_parquet('{PANEL.as_posix()}') ORDER BY date").fetchall()]
    sd = pd.Series(pd.to_datetime(all_dates)); me = sd.groupby(sd.dt.to_period("M")).max().dt.strftime("%Y-%m-%d").tolist(); dates = [d for d in me if "2020-04-01" <= d <= "2026-10-31"]
    con.register("ds", pd.DataFrame({"date": dates}))
    cols = ["date", "code", "industry", "amount_20", "fwd_20"] + self_names
    d = con.execute(f"SELECT {','.join(cols)} FROM read_parquet('{PANEL.as_posix()}') WHERE eligible_ic=1 AND date IN (SELECT date FROM ds)").df(); con.close()
    con2 = duckdb.connect(); con2.register("ds2", pd.DataFrame({"date": dates}))
    u = con2.execute(f"SELECT u.date,u.code,{','.join(['u.'+f for f in user_names])} FROM read_parquet('{UPARTS.as_posix()}') u JOIN ds2 ON u.date=ds2.date").df(); con2.close()
    d = d.merge(u, on=["date", "code"], how="inner")
    S = {r["factor"]: r for r in sel["candidate_table"]}
    sign = {f: float(np.sign(S[f]["train_ic"])) for f in reps}
    for dt, g in d.groupby("date", sort=True):
        z = g[reps].rank(pct=True) - 0.5
        z = z.mul([sign[f] for f in reps], axis=1)
        raw = z.mean(axis=1)
        ind = g["industry"].fillna("未分类").astype(str)
        raw = raw - raw.groupby(ind).transform("mean")
        sd = raw.std()
        if np.isfinite(sd) and sd > 1e-12: raw = raw / sd
        d.loc[g.index, "score"] = raw.to_numpy()
    dates_eval = [x for x in dates if "2023-01-01" <= x <= "2026-10-31"]
    dc = pd.read_csv(LAKE / "studies" / "bottom_triggers_v1" / "daily_conditions.csv", index_col=0)
    dcd = pd.Series(pd.to_datetime(dc.index)); dcme = dcd.groupby(dcd.dt.to_period("M")).max().dt.strftime("%Y-%m-%d").tolist(); all_me = sorted(set(dates) | set(dcme))
    hs = dc.reindex(all_me).close.astype(float)
    byd = {dt: g for dt, g in d.groupby("date")}; old = []; rows = []
    for dt in dates_eval:
        g_all = byd[dt].dropna(subset=["score", "fwd_20"]).copy()
        try:
            rm = fit_risk_model(dt, PANEL, lookback_months=36)
            B = rm.exposure.reindex(g_all.code).fillna(0.0).to_numpy(dtype=float)
            raw = g_all["score"].to_numpy(dtype=float)
            resid = raw - B @ np.linalg.lstsq(B, raw, rcond=None)[0]
            g_all["score"] = resid / (resid.std() if resid.std() > 1e-12 else 1.0)
        except Exception:
            pass
        g = g_all.dropna(subset=["score", "fwd_20"]).copy(); top500 = g.nlargest(500, "amount_20"); pool = top500.copy()
        pool["rank"] = pool["score"].rank(ascending=False, method="first")
        keep = [c for c in old if c in set(pool.code)]
        keep = [c for c in keep if float(pool.loc[pool.code == c, "rank"].iloc[0]) <= 45][:30]
        indc = {}
        for c in keep:
            ind = str(pool.loc[pool.code == c, "industry"].iloc[0]); indc[ind] = indc.get(ind, 0) + 1
        new = keep[:]
        for r in pool.itertuples():
            if len(new) >= 30: break
            if r.code in new: continue
            ind = str(r.industry)
            if indc.get(ind, 0) >= 9: continue
            new.append(r.code); indc[ind] = indc.get(ind, 0) + 1
        oldw = {c: 1 / len(old) for c in old} if old else {}; wt = {c: 1 / len(new) for c in new}
        buy = sum(max(0, wt.get(c, 0) - oldw.get(c, 0)) for c in set(wt) | set(oldw)); sell = sum(max(0, oldw.get(c, 0) - wt.get(c, 0)) for c in set(wt) | set(oldw)); cost = buy * 0.00075 + sell * 0.00125
        fwd = pool.set_index("code")["fwd_20"]; gross = float((pd.Series(wt) * fwd.reindex(list(wt))).sum()); net = (1 + gross) * (1 - cost) - 1
        nxt = next((m for m in all_me if m > dt), None)
        hs_ret = float(hs.get(nxt, np.nan) / hs.get(dt, np.nan) - 1) if nxt and pd.notna(hs.get(nxt, np.nan)) else np.nan
        rows.append({"date": dt, "n": len(new), "gross": gross, "cost": cost, "net": net, "turnover": buy + sell, "hs300": hs_ret}); old = new
    per = pd.DataFrame(rows); per["hs300"] = per["hs300"].fillna(0); per.to_csv(REPORTS / "factor_composite_v3_trades.csv", index=False, encoding="utf-8-sig")
    val = period_metrics(per[per.date < "2024-01-01"]); post = period_metrics(per[per.date >= "2024-01-01"]); allr = period_metrics(per)
    # HS300<MA200 overlay (full-sample, direct)
    dc_close = dc.close.astype(float); ma200 = dc_close.rolling(200, min_periods=100).mean(); below = (dc_close < ma200)
    below_s = below.reindex(per.date).fillna(False).to_numpy(); per["below_ma200"] = below_s
    per["net_ma200"] = np.where(below_s, 0.0, per["net"].to_numpy())
    ov = lambda x: {"total_net": round(float((1 + x).prod() - 1), 4), "mean": round(float(x.mean()), 4), "sharpe": round(sharpe(x, 12), 2), "mdd": round(max_drawdown((1 + x).cumprod().to_numpy()), 4)}
    overlay = {"all": ov(per.net_ma200), "2023": ov(per.loc[per.date < "2024-01-01", "net_ma200"]), "post": ov(per.loc[per.date >= "2024-01-01", "net_ma200"])}
    per.to_csv(REPORTS / "factor_composite_v3_trades.csv", index=False, encoding="utf-8-sig")
    out = {"schema": "factor_composite_v3", "selection": "19 reps; score residualized against Barra-lite industry+size+value+quality+vol+momentum+liquidity per date", "representatives": reps,
           "val_2023": val, "posthoc_2024_2026": post, "all_2023_2026": allr, "composite_ic": sel["composite_ic"],
           "overlay_ma200": overlay, "neutralization": "industry + 6 Barra-lite styles residualized (risk model fit before each signal date)",
           "caveats": ["2024-2026 contaminated post-hoc; 2023 read; no clean OOS", "fwd_20 label T+1-ish; linear 7.5/12.5bp; no limit-up/suspension/impact/capacity; no attribution",
                       "train selection + clustering done before test; but repeated observation means not confirmatory", "RESEARCH ONLY; active whitelist remains empty"]}
    ctx = RunContext.create("factor_composite_v3", config={"reps": reps, "top_n": 30, "buffer": 45, "industry_cap": 9, "universe": "top500 amount", "cost": "7.5/12.5bp", "score": "Barra-lite style+industry residualized composite", "overlay": "HS300<MA200 -> cash"}, seeds=[], data_versions={"fullA_v2": "TTM fixed", "user_alpha_v1": "sample audit pass"}, notes="research candidate composite v3; style-neutral + MA200 overlay; full-sample research backtest")
    RP = REPORTS / "factor_composite_v3.json"; RP.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"); ctx.add_artifact(RP, "result"); ctx.add_artifact(REPORTS / "factor_composite_v3_trades.csv", "trades"); ctx.finalize(metrics={"val": val["total_net"], "posthoc": post["total_net"], "all": allr["total_net"]})
    print(json.dumps({"n_reps": len(reps), "val_2023": val, "posthoc_2024_2026": post, "all": allr}, ensure_ascii=False, indent=2)); print("saved", RP); return 0


if __name__ == "__main__":
    raise SystemExit(main())
