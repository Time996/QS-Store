"""CSI300-benchmark full-market enhancement v1 (dynamic large-cap proxy pool).

No historical CSI300 constituent list exists in the workspace. This v1 therefore
uses a point-in-time **dynamic large-cap proxy**: at each month-end, the 300
eligible stocks with the highest 20-day average amount. Benchmark = CSI300
(000300 price index). Not strict CSI300 constituent-constrained enhancement.

Factor selection/signs are based on 2019-2022 training IC only; 2024-2026 is OOS.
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


SIGNALS = {
    "range_20": -1, "ma60_gap": -1, "ret_5": -1, "ret_20": -1, "lower_wick": -1,
    "turn_ratio_5_20": -1, "amihud_20": 1, "PV_abnormal_volume_20": 1,
    "Alpha41": 1, "Alpha42": 1, "Alpha48": 1,
    "bp": 1, "ep_ttm": 1, "ocf_yield": 1, "roe_ttm": 1,
}
SELF_COLS = ["range_20", "ma60_gap", "ret_5", "ret_20", "lower_wick", "turn_ratio_5_20",
             "amihud_20", "bp", "ep_ttm", "ocf_yield", "roe_ttm"]
USER_COLS = ["PV_abnormal_volume_20", "Alpha41", "Alpha42", "Alpha48"]


def _metrics(nav: pd.Series, bench: pd.Series) -> dict:
    r = nav.pct_change().dropna()
    b = bench.pct_change().reindex(r.index)
    ex = r - b
    n = len(r)
    years = n / 12.0
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (1 / years) - 1 if years > 0 else np.nan
    vol = r.std() * np.sqrt(12)
    mdd = (nav / nav.cummax() - 1).min()
    total = nav.iloc[-1] / nav.iloc[0] - 1
    btotal = bench.iloc[-1] / bench.iloc[0] - 1
    te = ex.std() * np.sqrt(12)
    ir = ex.mean() / ex.std() * np.sqrt(12) if ex.std() else np.nan
    return {
        "months": int(n), "total_return": round(float(total), 4), "benchmark_total": round(float(btotal), 4),
        "excess_total": round(float(total - btotal), 4), "cagr": round(float(cagr), 4),
        "ann_vol": round(float(vol), 4), "max_drawdown": round(float(mdd), 4),
        "sharpe": round(float((r.mean() * 12 - 0.015) / vol), 2) if vol else None,
        "tracking_error": round(float(te), 4), "information_ratio": round(float(ir), 2) if np.isfinite(ir) else None,
        "monthly_win_rate": round(float((ex > 0).mean()), 2),
    }


def main() -> int:
    s = load_settings()
    repo = Path(s["paths"].root)
    lake = repo / "data_lake"
    panel = lake / "factors" / "fullA_v1" / "factor_panel.parquet"
    uparts = (lake / "factors" / "user_alpha_v1" / "parts" / "*.parquet").as_posix()
    t0 = time.time()
    con = duckdb.connect()
    con.execute("SET threads=8"); con.execute("SET memory_limit='10GB'")
    con.execute(f"""
        CREATE OR REPLACE VIEW selfv AS
        SELECT date, code, eligible_ic, industry, amount_20, close, pctChg,
               {', '.join(SELF_COLS)}
        FROM read_parquet('{panel.as_posix()}')
    """)
    con.execute(f"""
        CREATE OR REPLACE VIEW userv AS
        SELECT date, code, {', '.join(USER_COLS)}
        FROM read_parquet('{uparts}')
    """)
    # all trading dates + month-end signal dates
    dates = [str(x[0]) for x in con.execute("SELECT DISTINCT date FROM selfv ORDER BY date").fetchall()]
    month_end = pd.Series(dates, index=pd.to_datetime(dates)).groupby(pd.to_datetime(dates).to_period("M")).max().tolist()
    sig_dates = [d for d in month_end if "2019-12-01" <= d <= "2026-11-30"]
    sig_set = set(sig_dates)
    con.register("sigdf", pd.DataFrame({"date": sig_dates}))
    con.execute("""
        CREATE OR REPLACE TEMP TABLE m AS
        SELECT s.*, u.* EXCLUDE (date, code)
        FROM selfv s JOIN userv u USING (date, code)
        JOIN sigdf g ON s.date = g.date
        WHERE s.eligible_ic=1
    """)
    m = con.execute("SELECT * FROM m").df()
    print(f"[enh] month-end rows={len(m):,} dates={m.date.nunique()} elapsed={time.time()-t0:.0f}s", flush=True)
    # next trading day for each signal date
    exec_map = {}
    for d in sig_dates:
        nxt = [x for x in dates if x > d]
        exec_map[d] = nxt[0] if nxt else d
    exec_dates = sorted(set(exec_map.values()))
    con.register("exdf", pd.DataFrame({"date": exec_dates}))
    con.execute("""
        CREATE OR REPLACE TEMP TABLE exflags AS
        SELECT date, code, eligible_ic AS eligible_exec FROM selfv JOIN exdf USING (date)
    """)
    exflags = con.execute("SELECT * FROM exflags").df()
    exf = {(r.date, r.code): int(r.eligible_exec) for r in exflags.itertuples(index=False)}
    # cross-sectional neutralized factor ranks per signal date
    score_rows = []
    for d, g in m.groupby("date", sort=True):
        g = g.copy()
        ind = g["industry"].fillna("未分类").astype(str)
        size_q = pd.qcut(g["amount_20"], 5, labels=False, duplicates="drop")
        zs = {}
        for f, sign in SIGNALS.items():
            if f not in g.columns:
                continue
            x = g[f].rank(pct=True, ascending=True)
            x = x - x.groupby(ind).transform("mean")
            x = x - x.groupby(size_q).transform("mean")
            zs[f] = sign * x
        Z = pd.DataFrame(zs)
        cnt = Z.notna().sum(axis=1)
        comp = Z.mean(axis=1).where(cnt >= 8)
        g["composite"] = comp
        g["n_factors"] = cnt
        # dynamic large-cap proxy: top 300 by 20-day average amount
        g = g[g["composite"].notna()].sort_values("amount_20", ascending=False).head(300).copy()
        g["rank"] = g["composite"].rank(ascending=False, method="first")
        score_rows.append(g[["date", "code", "composite", "rank", "amount_20", "industry"]])
    scores = pd.concat(score_rows, ignore_index=True)
    scores["date"] = scores["date"].astype(str)
    print(f"[enh] scored rows={len(scores):,} elapsed={time.time()-t0:.0f}s", flush=True)
    # monthly rebalance with buffer top70, hold 50, industry <=20%
    periods = []
    old = set()
    for i, d in enumerate(sig_dates):
        g = scores[scores.date == d].sort_values("rank")
        e = exec_map[d]
        e2 = exec_map[sig_dates[i + 1]] if i + 1 < len(sig_dates) else dates[-1]
        # executable at e
        g = g[g["code"].map(lambda c: exf.get((e, c), 0) == 1)]
        rank_map = dict(zip(g["code"], g["rank"]))
        # retain old names within buffer 70
        new = []
        for c in old:
            if c in rank_map and rank_map[c] <= 70:
                new.append(c)
        new = new[:50]
        # fill by rank with industry cap 20% (max 10 of 50)
        ind_count = {}
        for c in new:
            ind = str(g.loc[g.code == c, "industry"].iloc[0]) if (g.code == c).any() else "未分类"
            ind_count[ind] = ind_count.get(ind, 0) + 1
        n_target = 50
        for c, ind in zip(g["code"], g["industry"].fillna("未分类").astype(str)):
            if len(new) >= n_target:
                break
            if c in new:
                continue
            if ind_count.get(ind, 0) >= 10:
                continue
            new.append(c); ind_count[ind] = ind_count.get(ind, 0) + 1
        if not new:
            continue
        w = {c: 1.0 / len(new) for c in new}
        oldw = {c: 1.0 / max(len(old), 1) for c in old} if old else {}
        buy = sum(max(0.0, w.get(c, 0) - oldw.get(c, 0)) for c in set(w) | set(oldw))
        sell = sum(max(0.0, oldw.get(c, 0) - w.get(c, 0)) for c in set(w) | set(oldw))
        turn = buy + sell
        cost = buy * 0.00075 + sell * 0.00125
        periods.append({"signal_date": d, "exec_date": e, "next_exec": e2, "n": len(new),
                        "buy": buy, "sell": sell, "turnover": turn, "cost": cost,
                        "holdings": ",".join(new), "weights": json.dumps(w)})
        old = set(new)
    per = pd.DataFrame(periods)
    print(f"[enh] periods={len(per)} avg_names={per.n.mean():.1f} avg_turnover={per.turnover.mean():.2f} elapsed={time.time()-t0:.0f}s", flush=True)
    # holding returns from close[e] to close[e2] using pctChg compounding
    rows = []
    for i, r in enumerate(per.itertuples(index=False)):
        w = json.loads(r.weights)
        rows += [(i, c, wt, r.exec_date, r.next_exec) for c, wt in w.items()]
    con.register("hold", pd.DataFrame(rows, columns=["period", "code", "weight", "e", "e2"]))
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE px AS
        SELECT date, code, pctChg FROM read_parquet('{panel.as_posix()}')
    """)
    hr = con.execute("""
        SELECT h.period, h.code, h.weight, exp(sum(ln(greatest(1+pctChg/100.0, 0.000001)))) - 1 AS ret
        FROM hold h JOIN px p ON p.code=h.code AND p.date>h.e AND p.date<=h.e2
        GROUP BY h.period, h.code, h.weight
    """).df()
    gross = hr.assign(wr=hr.weight * hr.ret).groupby("period")["wr"].sum()
    # benchmark 000300
    c2 = sqlite3.connect(str(repo / "data" / "quant.db"))
    idx = pd.read_sql_query("SELECT date, close FROM index_daily WHERE index_code='000300' ORDER BY date", c2)
    c2.close()
    idx["date"] = idx["date"].astype(str); idx = idx.set_index("date")["close"]
    per["gross"] = per.index.map(gross).fillna(0.0)
    per["net"] = (1 + per["gross"]) * (1 - per["cost"]) - 1
    per["bench"] = [idx.get(e2, np.nan) / idx.get(e, np.nan) - 1 for e, e2 in zip(per["exec_date"], per["next_exec"])]
    per["equity"] = (1 + per["net"]).cumprod()
    per["bench_equity"] = (1 + per["bench"]).cumprod()
    per["date"] = per["next_exec"]
    per["excess"] = per["net"] - per["bench"]
    outdir = lake / "studies" / "enhance_csi300_v1"
    outdir.mkdir(parents=True, exist_ok=True)
    per.drop(columns=["holdings", "weights"]).to_csv(outdir / "monthly.csv", index=False, encoding="utf-8-sig")
    per[["signal_date", "exec_date", "next_exec", "n", "turnover", "cost", "net", "bench", "excess", "holdings"]].to_csv(outdir / "holdings.csv", index=False, encoding="utf-8-sig")
    nav = pd.Series([1.0] + per["equity"].tolist(), index=[dates[0]] + per["date"].tolist())
    bnav = pd.Series([1.0] + per["bench_equity"].tolist(), index=[dates[0]] + per["date"].tolist())
    def seg(start, end):
        a = per[per.signal_date >= start]; b = per[per.signal_date <= end]
        z = per[(per.signal_date >= start) & (per.signal_date <= end)]
        if z.empty: return {}
        nv = (1 + z.net).cumprod(); bv = (1 + z.bench).cumprod()
        return _metrics(pd.concat([pd.Series([1.0]), nv], ignore_index=True), pd.concat([pd.Series([1.0]), bv], ignore_index=True))
    res = {
        "generated_at": now_iso(), "benchmark": "000300.CSI price index (not total return)", "universe": "dynamic top300 by amount_20 (CSI300 proxy; not official constituents)",
        "signals": SIGNALS, "train_period": "2019-2022 IC selection; backtest 2020-01~2026-12", "rebalance": "monthly signal at month-end; execute next trading day close; hold 50; buffer rank<=70; single 2%; industry<=20%; cost buy7.5bp/sell12.5bp",
        "full": seg("2019-12-31", "2026-11-30"), "in_sample_2020_2022": seg("2019-12-31", "2022-12-31"),
        "validation_2023": seg("2023-01-01", "2023-12-31"), "oos_2024_2026": seg("2024-01-01", "2026-11-30"),
        "avg_names": round(float(per.n.mean()), 1), "avg_monthly_turnover": round(float(per.turnover.mean()), 2),
        "total_cost": round(float(per.cost.sum()), 4),
        "caveats": [
            "No historical CSI300 constituents; universe is dynamic large-cap proxy (top300 by amount_20), not strict index enhancement.",
            "Benchmark is 000300 price index, not total-return index; 510300 ETF total return is an alternative.",
            "Factor selections/signs based only on 2019-2022 IC; no OOS tuning; equal weights.",
            "Industry neutralization uses PIT report industry (current/report classification); size neutralization uses amount_20 quintiles.",
            "No limit-down/suspension post-trade handling beyond execution-day eligible_ic; no stamp duty on ETF (stocks only); no market impact/capacity.",
            "44 delisted stocks missing; Sina ST approximation; PIT finance notice/restatement caveat.",
        ],
    }
    write_json(outdir / "report.json", res)
    print(json.dumps({k: res[k] for k in ["full", "in_sample_2020_2022", "validation_2023", "oos_2024_2026", "avg_names", "avg_monthly_turnover", "total_cost"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
