"""高成长价值集中策略 v1: full-A PIT GQ pool + BP/EP value overlay, top 10/15/20.

Not a CSI300 constituent-constrained enhancement. Long-only concentrated strategy
benchmarked against CSI300 (000300) and the GQ equal-weight pool.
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
    r = nav.pct_change().dropna()
    b = bench.pct_change().reindex(r.index)
    ex = r - b
    n = len(r); years = n / 12.0
    total = nav.iloc[-1] / nav.iloc[0] - 1
    btotal = bench.iloc[-1] / bench.iloc[0] - 1
    vol = r.std() * np.sqrt(12)
    mdd = (nav / nav.cummax() - 1).min()
    te = ex.std() * np.sqrt(12)
    ir = ex.mean() / ex.std() * np.sqrt(12) if ex.std() else np.nan
    return {"months": int(n), "total_return": round(float(total), 4), "benchmark_total": round(float(btotal), 4),
            "excess_total": round(float(total - btotal), 4), "cagr": round(float((1 + total) ** (1 / years) - 1), 4) if years > 0 else None,
            "ann_vol": round(float(vol), 4), "max_drawdown": round(float(mdd), 4),
            "sharpe": round(float((r.mean() * 12 - 0.015) / vol), 2) if vol else None,
            "tracking_error": round(float(te), 4), "information_ratio": round(float(ir), 2) if np.isfinite(ir) else None,
            "monthly_win_rate": round(float((ex > 0).mean()), 2)}


def main() -> int:
    s = load_settings()
    repo = Path(s["paths"].root)
    lake = repo / "data_lake"
    panel = lake / "factors" / "fullA_v1" / "factor_panel.parquet"
    t0 = time.time()
    con = duckdb.connect(); con.execute("SET threads=8"); con.execute("SET memory_limit='10GB'")
    con.execute(f"CREATE OR REPLACE VIEW p AS SELECT date, code, right(code,6) AS code6, eligible_ic, industry, bp, ep_ttm, close, pctChg FROM read_parquet('{panel.as_posix()}')")
    dates = [str(x[0]) for x in con.execute("SELECT DISTINCT date FROM p ORDER BY date").fetchall()]
    me = pd.Series(dates, index=pd.to_datetime(dates)).groupby(pd.to_datetime(dates).to_period("M")).max().tolist()
    sig = [d for d in me if "2019-12-01" <= d <= "2026-11-30"]
    ex = {d: next(x for x in dates if x > d) for d in sig}
    e2map = {sig[i]: (ex[sig[i + 1]] if i + 1 < len(sig) else dates[-1]) for i in range(len(sig))}
    # GQ: latest report as of date must be GQ; size PIT
    f = pd.read_parquet(lake / "curated" / "fundamentals_pit.parquet")
    f["report_date"] = pd.to_datetime(f["report_date"]); f["effective_date"] = pd.to_datetime(f["effective_date"])
    q = f["report_date"].dt.quarter.astype(int)
    f["roe_ann"] = f["roe"] * 4 / q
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
        SELECT p.date, p.code, p.code6, p.industry, p.bp, p.ep_ttm, p.eligible_ic
        FROM latest l JOIN p USING (date, code6)
        WHERE p.eligible_ic=1
    """)
    pool = con.execute("SELECT * FROM pool").df()
    print(f"[gqvalue] pool rows={len(pool):,} dates={pool.date.nunique()} avg={len(pool)/pool.date.nunique():.1f} elapsed={time.time()-t0:.0f}s", flush=True)
    # exec eligibility map
    exd = sorted(set(ex.values())); con.register("exd", pd.DataFrame({"date": exd}))
    elig = con.execute("SELECT date, code FROM p JOIN exd USING(date) WHERE eligible_ic=1").df()
    em = set(zip(elig.date, elig.code))
    # value score within GQ pool per date
    parts = []
    for d, g in pool.groupby("date", sort=True):
        g = g.copy()
        rbp = g["bp"].rank(pct=True); rep = g["ep_ttm"].rank(pct=True)
        g["value_score"] = pd.concat([rbp, rep], axis=1).mean(axis=1)
        g["value_n"] = g["bp"].notna().astype(int) + g["ep_ttm"].notna().astype(int)
        g = g[g["value_score"].notna()].copy()
        g["vrank"] = g["value_score"].rank(ascending=False, method="first")
        parts.append(g)
    vp = pd.concat(parts, ignore_index=True)
    # GQ pool EW monthly returns, plus per-stock returns used by portfolios
    stock_ret_cache = {}
    def period_stock_returns(d):
        e = ex[d]; e2 = e2map[d]
        key = (e, e2)
        if key not in stock_ret_cache:
            q = con.execute("""
                SELECT code6, exp(sum(ln(greatest(1+pctChg/100.0, 0.000001)))) - 1 AS ret
                FROM p WHERE date > ? AND date <= ? GROUP BY code6
            """, [e, e2]).df()
            stock_ret_cache[key] = dict(zip(q.code6, q.ret))
        return stock_ret_cache[key], e, e2, (e2)
    # benchmark 000300
    c2 = sqlite3.connect(str(repo / "data" / "quant.db"))
    idx = pd.read_sql_query("SELECT date, close FROM index_daily WHERE index_code='000300' ORDER BY date", c2); c2.close()
    idx["date"] = idx["date"].astype(str); idx = idx.set_index("date")["close"]
    results = {}
    for N in (10, 15, 20, 30, 50):
        buffer = max(N + 5, int(round(N * 1.5)))
        cap = max(1, int(np.floor(N * 0.30)))
        old: list[str] = []; periods = []
        for i, d in enumerate(sig):
            e = ex[d]; e2 = e2map[d]
            g = vp[vp.date == d].sort_values("vrank")
            if g.empty:
                continue
            # executable on next close
            g = g[[ (e, c) in em for c in g.code ]].copy()
            if g.empty:
                continue
            g["this_rank"] = np.arange(1, len(g) + 1)
            rmap = dict(zip(g["code"], g["this_rank"])); indmap = dict(zip(g["code"], g["industry"].fillna("未分类").astype(str)))
            new = [c for c in old if c in rmap and rmap[c] <= buffer]
            new = new[:N]
            indc = {}
            for c in new:
                indc[indmap.get(c, "未分类")] = indc.get(indmap.get(c, "未分类"), 0) + 1
            for c, ind in zip(g["code"], g["industry"].fillna("未分类").astype(str)):
                if len(new) >= N: break
                if c in new: continue
                if indc.get(ind, 0) >= cap: continue
                new.append(c); indc[ind] = indc.get(ind, 0) + 1
            if not new: continue
            w = {c: 1.0 / len(new) for c in new}
            oldw = {c: 1.0 / len(old) for c in old} if old else {}
            buy = sum(max(0.0, w.get(c, 0) - oldw.get(c, 0)) for c in set(w) | set(oldw))
            sell = sum(max(0.0, oldw.get(c, 0) - w.get(c, 0)) for c in set(w) | set(oldw))
            cost = buy * 0.00075 + sell * 0.00125
            rets, _, _, _ = period_stock_returns(d)
            gross = sum(w[c] * rets.get(c[-6:], 0.0) for c in new)
            # GQ EW benchmark on same period
            gq_codes = g["code"].tolist()
            gq_ret = float(np.mean([rets.get(c[-6:], 0.0) for c in gq_codes])) if gq_codes else 0.0
            bench = idx.get(e2, np.nan) / idx.get(e, np.nan) - 1
            periods.append({"signal_date": d, "exec_date": e, "next_exec": e2, "n": len(new),
                            "buy": buy, "sell": sell, "turnover": buy + sell, "cost": cost,
                            "gross": gross, "net": (1 + gross) * (1 - cost) - 1,
                            "gq_ew": gq_ret, "bench": bench,
                            "holdings": ",".join(new)})
            old = list(new)
        per = pd.DataFrame(periods)
        eq = (1 + per["net"]).cumprod(); beq = (1 + per["bench"]).cumprod(); geq = (1 + per["gq_ew"]).cumprod()
        def seg(start, end):
            z = per[(per.signal_date >= start) & (per.signal_date <= end)]
            if z.empty: return {}
            nv = pd.concat([pd.Series([1.0]), (1 + z["net"]).cumprod().reset_index(drop=True)], ignore_index=True)
            bv = pd.concat([pd.Series([1.0]), (1 + z["bench"]).cumprod().reset_index(drop=True)], ignore_index=True)
            return _metrics(nv, bv)
        out = {"N": N, "buffer": buffer, "industry_cap_pct": 30, "avg_names": round(float(per.n.mean()), 1),
               "avg_monthly_turnover": round(float(per.turnover.mean()), 2), "total_cost": round(float(per.cost.sum()), 4),
               "full": seg("2019-12-01", "2026-11-30"), "in_sample_2020_2022": seg("2019-12-01", "2022-12-31"),
               "validation_2023": seg("2023-01-01", "2023-12-31"), "oos_2024_2026": seg("2024-01-01", "2026-11-30")}
        results[str(N)] = out
        print("N=", N, "full", out["full"], "OOS", out["oos_2024_2026"], flush=True)
        if N in (10, 15):
            per["equity"] = eq.values; per["bench_equity"] = beq.values; per["gq_equity"] = geq.values
            per["date"] = per["next_exec"]
            outdir = lake / "studies" / "gq_value_v1"
            outdir.mkdir(parents=True, exist_ok=True)
            per.to_csv(outdir / f"monthly_N{N}.csv", index=False, encoding="utf-8-sig")
    # GQ EW benchmark summary
    per_all = pd.DataFrame(periods)  # last N=20 periods, same GQ EW; recompute? use N=20 per; benchmark same
    outdir = lake / "studies" / "gq_value_v1"; outdir.mkdir(parents=True, exist_ok=True)
    gqsum = per_all[["signal_date", "exec_date", "next_exec", "gq_ew", "bench"]].copy()
    gqsum["gq_eq"] = (1 + gqsum.gq_ew).cumprod(); gqsum["bench_eq"] = (1 + gqsum.bench).cumprod()
    gqsum.to_csv(outdir / "GQ_EW_monthly.csv", index=False, encoding="utf-8-sig")
    def _gq_seg(a, b):
        z = gqsum[(gqsum.signal_date >= a) & (gqsum.signal_date <= b)]
        if z.empty: return {}
        return _metrics(pd.concat([pd.Series([1.0]), (1 + z.gq_ew).cumprod().reset_index(drop=True)], ignore_index=True),
                        pd.concat([pd.Series([1.0]), (1 + z.bench).cumprod().reset_index(drop=True)], ignore_index=True))
    gq_metrics = {"full": _gq_seg("2019-12-01", "2026-11-30"), "in_sample_2020_2022": _gq_seg("2019-12-01", "2022-12-31"),
                  "validation_2023": _gq_seg("2023-01-01", "2023-12-31"), "oos_2024_2026": _gq_seg("2024-01-01", "2026-11-30")}
    payload = {"generated_at": now_iso(), "rules": "GQ: rev_yoy>=15, np_yoy>=20, ROE_ann>=15, gross_margin>=20 (PIT latest report); value=(rank BP + rank EP_TTM)/2 within GQ; top N; monthly; next-day close; buffer 1.5N; industry cap 30%; equal weight; cost buy7.5/sell12.5bp; T+1; benchmark CSI300 000300 + GQ EW.",
               "results": results, "gq_ew_metrics": gq_metrics, "avg_GQ_pool": round(float(len(pool)/pool.date.nunique()), 1),
               "caveats": ["No strict CSI300 membership; this is a concentrated GQ+value strategy vs CSI300 benchmark.", "PIT finance effective_date=min(notice,legal deadline); may include restated values.", "44 delisted stocks missing; Sina ST approx.", "No limit-down post-trade handling beyond execution-day eligible; no capacity/market impact.", "Value score uses raw BP/EP ranks within GQ; no industry neutralization inside value rank; no ICIR weighting."]}
    write_json(outdir / "report.json", payload)
    print("saved", outdir, "elapsed", round(time.time() - t0, 0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
