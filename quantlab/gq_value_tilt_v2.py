"""GQ + light value tilt v2: hold 30/40/50 high growth-quality names.

Alpha = (1-w) * QG rank + w * value rank within the PIT GQ pool.
QG = mean ranks of ROE_TTM, gross_margin, revenue_yoy, net_profit_yoy, ocf_yield.
Value = mean ranks of BP, EP_TTM (equal weight). Light tilt default w=0.20.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .config import load_settings
from .utils import now_iso, write_json


def _metrics(nav: pd.Series, bench: pd.Series) -> dict:
    r = nav.pct_change().dropna(); b = bench.pct_change().reindex(r.index); ex = r - b
    n = len(r); years = n / 12.0
    total = nav.iloc[-1] / nav.iloc[0] - 1; btotal = bench.iloc[-1] / bench.iloc[0] - 1
    vol = r.std() * np.sqrt(12); mdd = (nav / nav.cummax() - 1).min(); te = ex.std() * np.sqrt(12)
    ir = ex.mean() / ex.std() * np.sqrt(12) if ex.std() else np.nan
    return {"months": int(n), "total_return": round(float(total), 4), "benchmark_total": round(float(btotal), 4),
            "excess_total": round(float(total - btotal), 4), "cagr": round(float((1 + total) ** (1 / years) - 1), 4) if years > 0 else None,
            "ann_vol": round(float(vol), 4), "max_drawdown": round(float(mdd), 4),
            "sharpe": round(float((r.mean() * 12 - 0.015) / vol), 2) if vol else None,
            "tracking_error": round(float(te), 4), "information_ratio": round(float(ir), 2) if np.isfinite(ir) else None,
            "monthly_win_rate": round(float((ex > 0).mean()), 2)}


def main() -> int:
    s = load_settings(); repo = Path(s["paths"].root); lake = repo / "data_lake"
    panel = lake / "factors" / "fullA_v1" / "factor_panel.parquet"
    t0 = time.time()
    con = duckdb.connect(); con.execute("SET threads=8"); con.execute("SET memory_limit='10GB'")
    cols = "date, code, right(code,6) AS code6, eligible_ic, industry, bp, ep_ttm, roe_ttm, gross_margin, revenue_yoy, net_profit_yoy, ocf_yield, pctChg"
    con.execute(f"CREATE OR REPLACE VIEW p AS SELECT {cols} FROM read_parquet('{panel.as_posix()}')")
    dates = [str(x[0]) for x in con.execute("SELECT DISTINCT date FROM p ORDER BY date").fetchall()]
    me = pd.Series(dates, index=pd.to_datetime(dates)).groupby(pd.to_datetime(dates).to_period("M")).max().tolist()
    sig = [d for d in me if "2019-12-01" <= d <= "2026-11-30"]
    ex = {d: next(x for x in dates if x > d) for d in sig}
    e2map = {sig[i]: (ex[sig[i + 1]] if i + 1 < len(sig) else dates[-1]) for i in range(len(sig))}
    f = pd.read_parquet(lake / "curated" / "fundamentals_pit.parquet")
    f["report_date"] = pd.to_datetime(f["report_date"]); f["effective_date"] = pd.to_datetime(f["effective_date"])
    q = f["report_date"].dt.quarter.astype(int); f["roe_ann"] = f["roe"] * 4 / q
    f["gq"] = ((f["revenue_yoy"] >= 15) & (f["net_profit_yoy"] >= 20) & (f["roe_ann"] >= 15) & (f["gross_margin"] >= 20)).astype(int)
    f = f[["code6", "effective_date", "report_date", "gq"]].copy(); f["effective_date"] = f["effective_date"].dt.strftime("%Y-%m-%d")
    con.register("f", f); con.register("sd", pd.DataFrame({"date": sig}))
    con.execute("""
        CREATE OR REPLACE TEMP TABLE latest AS
        SELECT date, code6, gq FROM (
          SELECT s.date, f.code6, f.gq, row_number() OVER (PARTITION BY s.date, f.code6 ORDER BY f.effective_date DESC, f.report_date DESC) rn
          FROM sd s JOIN f ON f.effective_date <= s.date
        ) WHERE rn=1 AND gq=1
    """)
    con.execute("""
        CREATE OR REPLACE TEMP TABLE pool AS
        SELECT p.* FROM latest l JOIN p USING (date, code6) WHERE p.eligible_ic=1
    """)
    pool = con.execute("SELECT * FROM pool").df()
    print(f"[tilt] pool rows={len(pool):,} dates={pool.date.nunique()} avg={len(pool)/pool.date.nunique():.1f} elapsed={time.time()-t0:.0f}s", flush=True)
    exd = sorted(set(ex.values())); con.register("exd", pd.DataFrame({"date": exd}))
    elig = con.execute("SELECT date, code FROM p JOIN exd USING(date) WHERE eligible_ic=1").df()
    em = set(zip(elig.date, elig.code))
    QG_COLS = ["roe_ttm", "gross_margin", "revenue_yoy", "net_profit_yoy", "ocf_yield"]
    parts = []
    for d, g in pool.groupby("date", sort=True):
        g = g.copy()
        rq = pd.concat([g[c].rank(pct=True) for c in QG_COLS], axis=1)
        g["qg_score"] = rq.mean(axis=1).where(rq.notna().sum(axis=1) >= 3)
        rv = pd.concat([g["bp"].rank(pct=True), g["ep_ttm"].rank(pct=True)], axis=1)
        g["value_score"] = rv.mean(axis=1).where(rv.notna().sum(axis=1) >= 1)
        parts.append(g)
    vp = pd.concat(parts, ignore_index=True)
    # stock returns cache
    cache = {}
    def get_returns(d):
        e = ex[d]; e2 = e2map[d]; key = (e, e2)
        if key not in cache:
            q = con.execute("SELECT code6, exp(sum(ln(greatest(1+pctChg/100.0,0.000001))))-1 ret FROM p WHERE date>? AND date<=? GROUP BY code6", [e, e2]).df()
            cache[key] = dict(zip(q.code6, q.ret))
        return cache[key], e, e2
    c2 = sqlite3.connect(str(repo / "data" / "quant.db"))
    idx = pd.read_sql_query("SELECT date, close FROM index_daily WHERE index_code='000300' ORDER BY date", c2); c2.close()
    idx["date"] = idx["date"].astype(str); idx = idx.set_index("date")["close"]
    # precompute GQ EW per period (independent of N,w)
    gq_ew = []
    for d in sig:
        e = ex[d]; e2 = e2map[d]
        g = vp[vp.date == d]
        g = g[[(e, c) in em for c in g.code]]
        rets, _, _ = get_returns(d)
        gq_ew.append(float(np.mean([rets.get(c[-6:], 0.0) for c in g.code])) if len(g) else 0.0)
    # evaluate combos
    results = {}
    primary = None
    for N in (30, 40, 50):
        for w in (0.15, 0.20, 0.25):
            if N != 40 and w != 0.20:
                continue
            buffer = max(N + 5, int(round(N * 1.5))); cap = max(1, int(np.floor(N * 0.30)))
            old = []; periods = []
            for i, d in enumerate(sig):
                e = ex[d]; e2 = e2map[d]
                g = vp[vp.date == d].copy()
                g["alpha"] = (1 - w) * g["qg_score"] + w * g["value_score"]
                g = g[g["alpha"].notna()]
                g = g[[(e, c) in em for c in g.code]].sort_values(["alpha", "code"], ascending=[False, True])
                if g.empty: continue
                g["this_rank"] = np.arange(1, len(g) + 1)
                rmap = dict(zip(g["code"], g["this_rank"])); indmap = dict(zip(g["code"], g["industry"].fillna("未分类").astype(str)))
                new = [c for c in old if c in rmap and rmap[c] <= buffer][:N]
                indc = {}
                for c in new: indc[indmap.get(c, "未分类")] = indc.get(indmap.get(c, "未分类"), 0) + 1
                for c, ind in zip(g["code"], g["industry"].fillna("未分类").astype(str)):
                    if len(new) >= N: break
                    if c in new or indc.get(ind, 0) >= cap: continue
                    new.append(c); indc[ind] = indc.get(ind, 0) + 1
                if not new: continue
                wt = {c: 1.0 / len(new) for c in new}; oldw = {c: 1.0 / len(old) for c in old} if old else {}
                buy = sum(max(0, wt.get(c, 0) - oldw.get(c, 0)) for c in set(wt) | set(oldw))
                sell = sum(max(0, oldw.get(c, 0) - wt.get(c, 0)) for c in set(wt) | set(oldw))
                cost = buy * 0.00075 + sell * 0.00125
                rets, _, _ = get_returns(d)
                gross = sum(wt[c] * rets.get(c[-6:], 0.0) for c in new)
                bench = idx.get(e2, np.nan) / idx.get(e, np.nan) - 1
                periods.append({"signal_date": d, "exec_date": e, "next_exec": e2, "n": len(new),
                                "turnover": buy + sell, "cost": cost, "gross": gross,
                                "net": (1 + gross) * (1 - cost) - 1, "bench": bench,
                                "gq_ew": gq_ew[i], "holdings": ",".join(new)})
                old = list(new)
            per = pd.DataFrame(periods)
            eq = (1 + per.net).cumprod(); beq = (1 + per.bench).cumprod(); gqeq = (1 + per.gq_ew).cumprod()
            def seg(a, b, col):
                z = per[(per.signal_date >= a) & (per.signal_date <= b)]
                if z.empty: return {}
                nv = pd.concat([pd.Series([1.0]), (1 + z[col]).cumprod().reset_index(drop=True)], ignore_index=True)
                bv = pd.concat([pd.Series([1.0]), (1 + z["bench"]).cumprod().reset_index(drop=True)], ignore_index=True)
                return _metrics(nv, bv)
            out = {"N": N, "value_weight": w, "avg_names": round(float(per.n.mean()), 1),
                   "avg_monthly_turnover": round(float(per.turnover.mean()), 2), "total_cost": round(float(per.cost.sum()), 4),
                   "full": seg("2019-12-01", "2026-11-30", "net"), "in_sample_2020_2022": seg("2019-12-01", "2022-12-31", "net"),
                   "validation_2023": seg("2023-01-01", "2023-12-31", "net"), "oos_2024_2026": seg("2024-01-01", "2026-11-30", "net")}
            results[f"N{N}_w{int(w*100)}"] = out
            print("N", N, "w", w, "full", out["full"]["total_return"], "MDD", out["full"]["max_drawdown"],
                  "OOS", out["oos_2024_2026"]["total_return"], "excess", out["oos_2024_2026"]["excess_total"],
                  "2023", out["validation_2023"]["total_return"], "turn", out["avg_monthly_turnover"], "cost", out["total_cost"], flush=True)
            if N == 40 and w == 0.20:
                primary = per.copy(); primary["equity"] = eq.values; primary["bench_equity"] = beq.values; primary["gq_equity"] = gqeq.values
    outdir = lake / "studies" / "gq_value_tilt_v2"; outdir.mkdir(parents=True, exist_ok=True)
    if primary is not None:
        primary["date"] = primary["next_exec"]; primary.to_csv(outdir / "monthly_N40_w20.csv", index=False, encoding="utf-8-sig")
    payload = {"generated_at": now_iso(),
               "rules": "GQ PIT pool (rev_yoy>=15, np_yoy>=20, ROE_ann>=15, gross_margin>=20); QG=mean rank(ROE_TTM, gross_margin, revenue_yoy, net_profit_yoy, ocf_yield); Value=mean rank(BP,EP_TTM); Alpha=(1-w)QG+w*Value; top N; monthly; next-day close; buffer1.5N; industry<=30%; equal weight; cost buy7.5/sell12.5bp; T+1; benchmark 000300 + GQ EW.",
               "results": results,
               "caveats": ["Not strict CSI300 constituent enhancement; TE is high.", "QG and value scores are rank composites within GQ pool; no ICIR/optimizer.", "GQ/valuation PIT approximations; 44 delisted stocks missing; Sina ST approx.", "N and w choices (30/40/50; 0.15/0.20/0.25) are evaluated on the same data; OOS is 2024-2026 only; avoid over-reading best cell.", "Costs assume 7.5/12.5bp and equal-weight monthly rebalancing; no capacity/impact."]}
    write_json(outdir / "report.json", payload)
    print("saved", outdir, "elapsed", round(time.time() - t0, 0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
