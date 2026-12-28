"""One-shot final factor selection: train-only FDR -> 2023/post sign -> value-correlation clustering -> reps -> composite IC.

No clean OOS exists (2024-2026 contaminated); outputs are RESEARCH CANDIDATES, active whitelist stays [].
"""
from __future__ import annotations

import json

import duckdb
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.stats import t as tdist

from ..core.paths import LAKE, REPORTS
from .batch_ic import PANEL, UPARTS


def main() -> int:
    ts = pd.read_csv(REPORTS / "factor_ic_timeseries_v1.csv", index_col=0, parse_dates=True)
    tr = ts.loc[: "2022-12-31"]; va = ts.loc["2023-01-01":"2023-12-31"]; po = ts.loc["2024-01-01":]
    rows = []
    for f in ts.columns:
        x = tr[f].dropna(); n = len(x)
        if n < 12: continue
        m = x.mean(); sd = x.std(ddof=1); t = m / sd * np.sqrt(n) if sd > 0 else 0.0
        rows.append({"factor": f, "train_ic": m, "train_t": t, "train_n": n, "p": float(2 * tdist.sf(abs(t), df=n - 1)),
                     "val_ic": float(va[f].mean()), "post_ic": float(po[f].mean())})
    S = pd.DataFrame(rows).set_index("factor"); m = len(S)
    o = S.p.sort_values().index; q = pd.Series(1.0, index=S.index); prev = 1.0
    for r in range(m, 0, -1):
        i = o[r - 1]; prev = min(prev, S.loc[i, "p"] * m / r); q.loc[i] = prev
    S["q"] = q
    S["same_sign"] = (np.sign(S.train_ic) == np.sign(S.val_ic)) & (np.sign(S.train_ic) == np.sign(S.post_ic))
    banned = {"Alpha183"}
    S["train_candidate"] = (S.q < 0.05) & (S.train_ic.abs() >= 0.02) & S.same_sign & ~S.index.isin(banned)
    cands = S[S.train_candidate].index.tolist()
    # load monthly factor values for candidates
    self_names = [f for f in cands if f not in [] and f not in json.loads((LAKE / "factors" / "user_alpha_v1" / "manifest.json").read_text(encoding="utf-8"))["factors"]]
    user_names = [f for f in cands if f in json.loads((LAKE / "factors" / "user_alpha_v1" / "manifest.json").read_text(encoding="utf-8"))["factors"]]
    con = duckdb.connect(); all_dates = [str(r[0]) for r in con.execute(f"SELECT DISTINCT date FROM read_parquet('{PANEL.as_posix()}') ORDER BY date").fetchall()]
    sd = pd.Series(pd.to_datetime(all_dates)); me = sd.groupby(sd.dt.to_period("M")).max().dt.strftime("%Y-%m-%d").tolist(); dates = [d for d in me if "2020-04-01" <= d <= "2026-10-31"]
    con.register("dates", pd.DataFrame({"date": dates}))
    qcols = ["p.date", "p.code", "p.fwd_20"] + (["p." + f for f in self_names] or [])
    d = con.execute(f"SELECT {','.join(qcols)} FROM read_parquet('{PANEL.as_posix()}') p JOIN dates d ON p.date=d.date WHERE p.eligible_ic=1").df(); con.close()
    if user_names:
        con2 = duckdb.connect(); con2.register("dates2", pd.DataFrame({"date": dates}))
        u = con2.execute(f"SELECT u.date,u.code,{','.join(['u.'+f for f in user_names])} FROM read_parquet('{UPARTS.as_posix()}') u JOIN dates2 d ON u.date=d.date").df(); con2.close()
        d = d.merge(u, on=["date", "code"], how="inner")
    # cross-sectional ranks for clustering
    ranks = []
    for dt, g in d.groupby("date", sort=True):
        r = g[cands].rank(pct=True); r.index = [dt] * len(r); ranks.append(r)
    R = pd.concat(ranks); R = R.replace([np.inf, -np.inf], np.nan).fillna(0.5)
    C = R.corr().abs().fillna(0)
    # cluster only candidates; distance 1-|corr|; average linkage threshold 0.2 => |corr|>=0.8
    if len(cands) > 2:
        Z = linkage(C.values[np.triu_indices(len(cands), 1)], method="average")
        cl = fcluster(Z, t=0.2, criterion="distance"); cmap = {f: int(cl[i]) for i, f in enumerate(cands)}
    else:
        cmap = {f: 0 for f in cands}
    S["cluster"] = pd.Series(cmap)
    reps = []
    for c, g in S[S.train_candidate].groupby("cluster"):
        reps.append(g.train_t.abs().idxmax())
    S["rep"] = S.index.isin(reps)
    # equal-weight signed composite IC on factor ranks
    sign = {f: float(np.sign(S.loc[f, "train_ic"])) for f in reps}
    comp = pd.DataFrame(index=d.index)
    for f in reps:
        z = d.groupby("date")[f].rank(pct=True) - 0.5
        comp[f] = sign[f] * z
    comp["score"] = comp.mean(axis=1)
    cc = d[["date", "code", "fwd_20"]].copy(); cc["score"] = comp["score"].to_numpy()
    def comp_ic(lo, hi):
        sub = cc[(cc.date >= lo) & (cc.date <= hi)]; ics = []
        for dt, g in sub.groupby("date"):
            m = np.isfinite(g.score) & np.isfinite(g.fwd_20)
            if m.sum() > 200 and g.loc[m, "score"].std() > 0 and g.loc[m, "fwd_20"].std() > 0:
                ics.append(np.corrcoef(g.loc[m, "score"].rank(), g.loc[m, "fwd_20"].rank())[0, 1])
        return {"n": len(ics), "ic": round(float(np.mean(ics)), 5), "t": round(float(np.mean(ics) / np.std(ics, ddof=1) * np.sqrt(len(ics))), 2)}
    comp_stats = {"train_2020_2022": comp_ic("2020-04-01", "2022-12-31"), "val_2023": comp_ic("2023-01-01", "2023-12-31"), "post_2024_2026": comp_ic("2024-01-01", "2026-10-31")}
    out = {"schema": "factor_final_selection_v1", "method": "train-only FDR<0.05 & |IC|>=0.02 & 2023/post same sign & exclude Alpha183; value-rank correlation cluster |corr|>=0.8; one rep per cluster (max |train t|); equal-weight signed composite IC",
           "n_tested": int(m), "train_fdr_pass": int((S.q < 0.05).sum()), "train_candidates": int(S.train_candidate.sum()), "n_clusters": int(len(reps)), "representatives": reps,
           "composite_ic": comp_stats, "candidate_table": S[S.train_candidate].sort_values("train_t", key=lambda s: s.abs(), ascending=False).round(5).reset_index().to_dict("records"),
           "caution": "2024-2026 contaminated; 2023 read; no clean OOS. RESEARCH candidates only; active whitelist stays empty. Correlation uses broad factor ranks; cluster reps not a portfolio recommendation."}
    (REPORTS / "factor_final_selection_v1.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    # whitelist: active stays [], research_stage2 = reps (not allowed for production/new research)
    wl = json.loads((LAKE / "factors" / "factor_whitelist.json").read_text(encoding="utf-8"))
    wl["research_stage2"] = reps; wl["active"] = []; wl["stage2_note"] = "train-only FDR + 2023/post same-sign + value-corr cluster reps; 2024-2026 contaminated; not production whitelist"
    (LAKE / "factors" / "factor_whitelist.json").write_text(json.dumps(wl, ensure_ascii=False, indent=2), encoding="utf-8")
    # annotate registry
    rp = LAKE / "factors" / "FACTOR_REGISTRY.json"; reg = json.loads(rp.read_text(encoding="utf-8")); by = S.to_dict("index")
    for e in reg["factors"]:
        a = by.get(e["id"])
        if a:
            e["train_ic"] = round(float(a["train_ic"]), 5); e["train_t"] = round(float(a["train_t"]), 2); e["val_ic"] = round(float(a["val_ic"]), 5); e["post_ic"] = round(float(a["post_ic"]), 5)
            e["train_fdr_q"] = round(float(a["q"]), 4); e["research_stage2"] = bool(a["rep"]); e["cluster"] = int(a["cluster"]) if pd.notna(a["cluster"]) else None
    rp.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"tested": m, "train_fdr": int((S.q < 0.05).sum()), "candidates": len(cands), "clusters": len(reps), "reps": reps, "composite": comp_stats}, ensure_ascii=False, indent=2)); print("saved", REPORTS / "factor_final_selection_v1.json"); return 0


if __name__ == "__main__":
    raise SystemExit(main())
