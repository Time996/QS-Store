"""Diagnostic: same 19-factor composite, long-short top30/bottom30 (A-share long-only cannot do this directly)."""
from __future__ import annotations

import json

import duckdb
import numpy as np
import pandas as pd

from ..core.paths import LAKE, REPORTS
from ..evaluation.metrics import max_drawdown, sharpe
from ..standard.batch_ic import PANEL, UPARTS


def main() -> int:
    sel = json.loads((REPORTS / "factor_final_selection_v1.json").read_text(encoding="utf-8")); reps = sel["representatives"]
    um = set(json.loads((LAKE / "factors" / "user_alpha_v1" / "manifest.json").read_text(encoding="utf-8"))["factors"])
    sn = [f for f in reps if f not in um]; un = [f for f in reps if f in um]
    con = duckdb.connect(); ad = [str(r[0]) for r in con.execute(f"SELECT DISTINCT date FROM read_parquet('{PANEL.as_posix()}') ORDER BY date").fetchall()]
    s = pd.Series(pd.to_datetime(ad)); me = s.groupby(s.dt.to_period("M")).max().dt.strftime("%Y-%m-%d").tolist(); dates = [d for d in me if "2020-04-01" <= d <= "2026-10-31"]
    con.register("ds", pd.DataFrame({"date": dates}))
    d = con.execute(f"SELECT date,code,industry,amount_20,fwd_20,{','.join(sn)} FROM read_parquet('{PANEL.as_posix()}') WHERE eligible_ic=1 AND date IN (SELECT date FROM ds)").df(); con.close()
    c2 = duckdb.connect(); c2.register("ds2", pd.DataFrame({"date": dates})); u = c2.execute(f"SELECT u.date,u.code,{','.join(['u.'+f for f in un])} FROM read_parquet('{UPARTS.as_posix()}') u JOIN ds2 ON u.date=ds2.date").df(); c2.close()
    d = d.merge(u, on=["date", "code"], how="inner")
    S = {r["factor"]: r for r in sel["candidate_table"]}; sign = {f: float(np.sign(S[f]["train_ic"])) for f in reps}
    for dt, g in d.groupby("date", sort=True):
        z = g[reps].rank(pct=True) - 0.5; z = z.mul([sign[f] for f in reps], axis=1); raw = z.mean(axis=1)
        ind = g["industry"].fillna("未分类").astype(str); raw = raw - raw.groupby(ind).transform("mean"); sd = raw.std()
        if np.isfinite(sd) and sd > 0: raw = raw / sd
        d.loc[g.index, "score"] = raw.to_numpy()
    ev = [x for x in dates if "2023-01-01" <= x <= "2026-10-31"]; rows = []; prev_t = None; prev_b = None
    for dt in ev:
        g = d[d.date == dt].dropna(subset=["score", "fwd_20"]); p = g.nlargest(500, "amount_20"); top = p.nlargest(30, "score"); bot = p.nsmallest(30, "score")
        tg = float(top.fwd_20.mean()); bg = float(bot.fwd_20.mean()); ls = tg - bg
        # turnover cost (long top + short bottom; 7.5/12.5 bp; approximate)
        st = set(top.code); sb = set(bot.code); ct = 1.0 if prev_t is None else 1 - len(st & prev_t) / max(len(st), 1); cb = 1.0 if prev_b is None else 1 - len(sb & prev_b) / max(len(sb), 1)
        cost = (ct + cb) * 0.0010; prev_t, prev_b = st, sb
        rows.append({"date": dt, "top": tg, "bottom": bg, "ls_gross": ls, "ls_net": ls - cost, "long_only": tg, "cost": cost})
    p = pd.DataFrame(rows); p.to_csv(REPORTS / "factor_long_short_v1_trades.csv", index=False, encoding="utf-8-sig")
    def m(x):
        nav = (1 + x).cumprod(); return {"n": len(x), "total": round(float(nav.iloc[-1] - 1), 4), "mean": round(float(x.mean()), 4), "sharpe": round(sharpe(x, 12), 2), "mdd": round(max_drawdown(nav.to_numpy()), 4)}
    out = {"schema": "factor_long_short_v1", "note": "diagnostic only; long-short not directly implementable in A-share long-only; costs approximate", "by_period": {}}
    for name, lo, hi in [("2023", "2023-01-01", "2023-12-31"), ("2024_2026", "2024-01-01", "2026-10-31"), ("all", "2023-01-01", "2026-10-31")]:
        s = p[(p.date >= lo) & (p.date <= hi)]; out["by_period"][name] = {"ls_net": m(s.ls_net), "ls_gross": m(s.ls_gross), "top": m(s.top), "bottom": m(s.bottom)}
    (REPORTS / "factor_long_short_v1.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out["by_period"], ensure_ascii=False, indent=2)); print("saved reports/factor_long_short_v1.json"); return 0


if __name__ == "__main__":
    raise SystemExit(main())
