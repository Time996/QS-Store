"""Rank-IC screen for the user's 109 full-A factors (causal-rank adapted)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import duckdb
import pandas as pd

from .config import load_settings
from .utils import now_iso, write_json


def main() -> int:
    s = load_settings()
    repo = Path(s["paths"].root)
    lake = repo / "data_lake"
    udir = lake / "factors" / "user_alpha_v1"
    meta = json.loads((udir / "manifest.json").read_text(encoding="utf-8"))
    factors = meta["factors"]
    panel = lake / "factors" / "fullA_v1" / "factor_panel.parquet"
    con = duckdb.connect()
    con.execute("SET threads=8")
    con.execute("SET memory_limit='10GB'")
    t0 = time.time()
    parts = (udir / "parts" / "*.parquet").as_posix()
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE lab AS
        SELECT code, date, eligible_ic, fwd_1, substr(date,1,4) AS year
        FROM read_parquet('{panel.as_posix()}')
        WHERE eligible_ic=1 AND fwd_1 IS NOT NULL
    """)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE base AS
        SELECT u.* EXCLUDE (date), l.date, l.year, l.fwd_1
        FROM read_parquet('{parts}') u
        JOIN lab l USING (code, date)
    """)
    con.execute("CREATE OR REPLACE TEMP TABLE base_y AS SELECT *, rank() OVER (PARTITION BY date ORDER BY fwd_1, code) AS ry FROM base")
    print(f"[uic] base rows={con.execute('select count(*) from base').fetchall()[0][0]} elapsed={time.time()-t0:.0f}s", flush=True)
    rows = []
    for i, fac in enumerate(factors, 1):
        allq = f"""
            WITH r AS (SELECT date, rank() OVER (PARTITION BY date ORDER BY {fac}, code) AS rf, ry FROM base_y WHERE {fac} IS NOT NULL),
                 d AS (SELECT date, corr(rf, ry) ic, count(*) n FROM r GROUP BY date HAVING count(*)>=100)
            SELECT avg(ic) ic, stddev_samp(ic) sd, count(*) n_days, avg(n) avg_n,
                   avg(CASE WHEN ic>0 THEN 1.0 ELSE 0 END) pos FROM d
        """
        a = con.execute(allq).df().iloc[0]
        rec = {"factor": fac, "mean_ic": round(float(a.ic), 4), "std_ic": round(float(a.sd), 4),
               "n_days": int(a.n_days), "avg_n": int(round(float(a.avg_n))),
               "t_stat": round(float(a.ic) / float(a.sd) * float(a.n_days) ** 0.5, 2) if a.sd else None,
               "positive_rate": round(float(a.pos), 2),
               "icir": round(float(a.ic) / float(a.sd), 2) if a.sd else None}
        yr = con.execute(f"""
            WITH r AS (SELECT date, year, rank() OVER (PARTITION BY date ORDER BY {fac}, code) AS rf, ry FROM base_y WHERE {fac} IS NOT NULL)
            SELECT year, avg(ic) ic FROM (SELECT date, year, corr(rf,ry) ic FROM r GROUP BY date, year HAVING count(*)>=100) GROUP BY year
        """).df()
        for _, x in yr.iterrows():
            rec[f"ic_{x.year}"] = round(float(x.ic), 4)
        rows.append(rec)
        if i % 10 == 0:
            print(f"[uic] {i}/{len(factors)} {fac} ic={rec['mean_ic']} t={rec['t_stat']} elapsed={time.time()-t0:.0f}s", flush=True)
    out = pd.DataFrame(rows).sort_values("mean_ic", key=lambda x: x.abs(), ascending=False)
    study = lake / "studies" / "user_alpha_v1_ic"
    study.mkdir(parents=True, exist_ok=True)
    out.to_csv(study / "ic_by_factor.csv", index=False, encoding="utf-8-sig")
    payload = {"generated_at": now_iso(), "rows": int(con.execute("select count(*) from base").fetchall()[0][0]),
               "method": "daily cross-sectional rank IC; eligible_ic=1; fwd_1; n>=100; user factors with causal expanding-rank patch; full sample 2019-2026, not OOS; no neutralization/multiple-testing.",
               "factors": len(factors), "top": out.head(20).to_dict(orient="records"), "all": out.to_dict(orient="records")}
    write_json(study / "report.json", payload)
    print(out.head(20).to_string(index=False))
    print("saved", study / "ic_by_factor.csv", "elapsed", round(time.time() - t0, 0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
