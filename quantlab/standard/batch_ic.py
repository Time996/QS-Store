"""Full-sample monthly rank IC + BH-FDR multiple-testing audit on fullA_v2.

Scope: self factors in factor_panel + 109 user Alpha/PV factors. Old Qlib Alpha158/
Alpha101/classic implementations are not included yet (need full-A factor panel).
This is FULL-SAMPLE research (2020-2026), NOT OOS; stage2 candidates still need
walk-forward/new OOS before whitelist.
"""
from __future__ import annotations

import json

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import t as tdist

from ..core.paths import LAKE, REPORTS

PANEL = LAKE / "factors" / "fullA_v2" / "factor_panel.parquet"
UPARTS = LAKE / "factors" / "user_alpha_v1" / "parts" / "*.parquet"
SELF_NAMES = None


def _rank_ic(g, f: str):
    x = pd.to_numeric(g[f], errors="coerce"); y = g["fwd_20"]
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 200: return np.nan
    xr = x[m].rank().to_numpy(); yr = y[m].rank().to_numpy()
    if xr.std() == 0 or yr.std() == 0: return np.nan
    return float(np.corrcoef(xr, yr)[0, 1])


def main() -> int:
    con = duckdb.connect()
    all_dates = [str(r[0]) for r in con.execute(f"SELECT DISTINCT date FROM read_parquet('{PANEL.as_posix()}') ORDER BY date").fetchall()]
    sd = pd.Series(pd.to_datetime(all_dates)); me = sd.groupby(sd.dt.to_period("M")).max().dt.strftime("%Y-%m-%d").tolist()
    dates = [d for d in me if "2020-04-01" <= d <= "2026-10-31"]
    con.register("dates", pd.DataFrame({"date": dates}))
    self_man = json.loads((LAKE / "factors" / "fullA_v2" / "manifest.json").read_text(encoding="utf-8"))
    self_names = [f for f in self_man["factors"]]
    d = con.execute(f"""
        SELECT p.date, p.code, p.fwd_20, {', '.join(['p.' + f for f in self_names])}
        FROM read_parquet('{PANEL.as_posix()}') p JOIN dates d ON p.date=d.date WHERE p.eligible_ic=1
    """).df(); con.close()
    user_man = json.loads((LAKE / "factors" / "user_alpha_v1" / "manifest.json").read_text(encoding="utf-8")); user_names = user_man["factors"]
    con2 = duckdb.connect(); con2.register("dates2", pd.DataFrame({"date": dates}))
    u = con2.execute(f"""
        SELECT u.date, u.code, {', '.join(['u.' + f for f in user_names])}
        FROM read_parquet('{UPARTS.as_posix()}') u JOIN dates2 d ON u.date=d.date
    """).df(); con2.close()
    d = d.merge(u, on=["date", "code"], how="inner")
    print("monthly rows", len(d), "dates", d.date.nunique(), "self", len(self_names), "user", len(user_names), flush=True)
    all_f = self_names + user_names
    rows = []
    ic_series = {}
    for f in all_f:
        by = {}
        for dt, g in d.groupby("date", sort=True):
            by[dt] = _rank_ic(g, f)
        s = pd.Series(by).dropna(); n = len(s)
        ic_series[f] = pd.Series(by)
        if n < 12: continue
        mu = float(s.mean()); sdv = float(s.std(ddof=1)); tval = mu / sdv * np.sqrt(n) if sdv > 0 else np.nan
        pre = s[s.index < "2023-01-01"]; post = s[s.index >= "2024-01-01"]
        rows.append({"factor": f, "source": "self" if f in self_names else "user_alpha_v1", "n_periods": n,
                     "ic_mean": round(mu, 5), "ic_std": round(sdv, 5), "icir": round(mu / sdv, 3) if sdv > 0 else None,
                     "t_stat": round(float(tval), 2) if np.isfinite(tval) else None,
                     "positive_rate": round(float((s > 0).mean()), 3),
                     "ic_pre2023": round(float(pre.mean()), 5) if len(pre) else None,
                     "ic_2023": round(float(s[(s.index >= "2023-01-01") & (s.index < "2024-01-01")].mean()), 5) if len(s[(s.index >= "2023-01-01") & (s.index < "2024-01-01")]) else None,
                     "ic_post2024": round(float(post.mean()), 5) if len(post) else None,
                     "same_sign_pre_post": bool(pre.mean() * post.mean() > 0) if len(pre) and len(post) else None})
    r = pd.DataFrame(rows); m = len(r)
    # two-sided t p-values + BH-FDR
    r["p_value"] = [float(2 * tdist.sf(abs(t), df=max(int(n) - 1, 1))) if np.isfinite(t) else np.nan for t, n in zip(r.t_stat, r.n_periods)]
    order = r.p_value.fillna(1).sort_values().index; q = pd.Series(1.0, index=r.index)
    prev = 1.0
    for rank, i in enumerate(reversed(order), start=1):
        val = min(prev, r.loc[i, "p_value"] * m / (m - rank + 1)); q.loc[i] = val; prev = val
    r["fdr_q"] = q.round(4); r["fdr_pass_0.05"] = r.fdr_q < 0.05
    r["stage2_candidate"] = (r["fdr_pass_0.05"]) & (r["same_sign_pre_post"].fillna(False)) & (r["ic_mean"].abs() >= 0.015)
    r.loc[r.factor == "Alpha183", "stage2_candidate"] = False  # banned: never advance regardless of IC
    r = r.sort_values("t_stat", key=lambda s: s.abs(), ascending=False)
    out = {"schema": "factor_ic_audit_v1", "data_version": "fullA_v2", "period": "2020-04..2026-10",
           "periods": int(d.date.nunique()), "rows": int(len(d)), "n_factors": int(m),
           "self_factors": len(self_names), "user_factors": len(user_names),
           "method": "monthly rank IC vs fwd_20; two-sided t; BH-FDR over all tested; full-sample research NOT OOS",
           "fdr_pass_count": int(r["fdr_pass_0.05"].sum()), "stage2_candidate_count": int(r["stage2_candidate"].sum()),
           "caveat": "stage2 candidate = FDR pass + sign-stable pre/post + |IC|>=0.015; still NOT whitelist (needs walk-forward/new OOS/audit)",
           "top": r.head(30).to_dict("records"), "all": r.to_dict("records")}
    (REPORTS / "factor_ic_audit_v1.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    r.to_csv(REPORTS / "factor_ic_audit_v1.csv", index=False, encoding="utf-8-sig")
    # monthly IC time series for train-only selection / correlation clustering
    ts = pd.DataFrame(ic_series); ts.index.name = "date"; ts.to_csv(REPORTS / "factor_ic_timeseries_v1.csv", encoding="utf-8-sig")
    # annotate registry with IC audit (never allowed)
    rp = LAKE / "factors" / "FACTOR_REGISTRY.json"; reg = json.loads(rp.read_text(encoding="utf-8")); by = {x["factor"]: x for x in r.to_dict("records")}
    for e in reg["factors"]:
        a = by.get(e["id"])
        if a:
            e["ic_v2_mean"] = a["ic_mean"]; e["ic_v2_t"] = a["t_stat"]; e["fdr_q"] = a["fdr_q"]
            e["stage2_candidate"] = bool(a["stage2_candidate"])
    rp.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"tested": m, "fdr_pass": out["fdr_pass_count"], "stage2": out["stage2_candidate_count"], "top": r.head(12)[["factor","source","ic_mean","t_stat","fdr_q","stage2_candidate"]].to_dict("records")}, ensure_ascii=False)); print("saved", REPORTS / "factor_ic_audit_v1.json"); return 0


if __name__ == "__main__":
    raise SystemExit(main())
