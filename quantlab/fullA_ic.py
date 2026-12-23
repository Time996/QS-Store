"""Full-A factor rank-IC screen on the 2019-2026 factor panel (eligible_ic pool)."""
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
    panel = lake / "factors" / "fullA_v1" / "factor_panel.parquet"
    meta = json.loads((lake / "factors" / "fullA_v1" / "manifest.json").read_text(encoding="utf-8"))
    factors = meta["factors"]
    con = duckdb.connect()
    con.execute("SET threads=8")
    con.execute("SET memory_limit='10GB'")
    t0 = time.time()
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE base AS
        SELECT * EXCLUDE (eligible_base, listing_days, is_st_eff, source, industry, turn, pctChg, close, amount),
               substr(date,1,4) AS year
        FROM read_parquet('{panel.as_posix()}')
        WHERE eligible_ic=1 AND fwd_1 IS NOT NULL
    """)
    con.execute("""
        CREATE OR REPLACE TEMP TABLE base_y AS
        SELECT *, rank() OVER (PARTITION BY date ORDER BY fwd_1, code) AS ry FROM base
    """)
    print(f"[ic] base rows={con.execute('select count(*) from base').fetchall()[0][0]} elapsed={time.time()-t0:.0f}s", flush=True)
    rows = []
    for i, fac in enumerate(factors, 1):
        q = f"""
            WITH r AS (
                SELECT date, year, rank() OVER (PARTITION BY date ORDER BY {fac}, code) AS rf, ry
                FROM base_y WHERE {fac} IS NOT NULL
            ), d AS (
                SELECT date, year, corr(rf, ry) AS ic, count(*) AS n FROM r GROUP BY date, year HAVING count(*) >= 100
            )
            SELECT year, avg(ic) AS ic, count(*) AS n_days, avg(n) AS avg_n,
                   stddev_samp(ic) AS sd, avg(CASE WHEN ic>0 THEN 1.0 ELSE 0 END) AS pos
            FROM d GROUP BY year ORDER BY year
        """
        df = con.execute(q).df()
        all_days = con.execute(f"""
            WITH r AS (SELECT date, rank() OVER (PARTITION BY date ORDER BY {fac}, code) AS rf, ry
                       FROM base_y WHERE {fac} IS NOT NULL)
            SELECT avg(ic) ic, stddev_samp(ic) sd, count(*) n_days, avg(n) avg_n,
                   avg(CASE WHEN ic>0 THEN 1.0 ELSE 0 END) pos
            FROM (SELECT date, corr(rf, ry) ic, count(*) n FROM r GROUP BY date HAVING count(*)>=100)
        """).df().iloc[0]
        rec = {"factor": fac, "mean_ic": round(float(all_days.ic), 4), "std_ic": round(float(all_days.sd), 4),
               "n_days": int(all_days.n_days), "avg_n": int(round(float(all_days.avg_n))),
               "t_stat": round(float(all_days.ic) / float(all_days.sd) * (float(all_days.n_days) ** 0.5), 2) if all_days.sd and all_days.n_days else None,
               "positive_rate": round(float(all_days.pos), 2),
               "icir": round(float(all_days.ic) / float(all_days.sd), 2) if all_days.sd else None}
        for _, r in df.iterrows():
            rec[f"ic_{r['year']}"] = round(float(r.ic), 4)
        rows.append(rec)
        if i % 4 == 0:
            print(f"[ic] {i}/{len(factors)} {fac} mean={rec['mean_ic']} t={rec['t_stat']} elapsed={time.time()-t0:.0f}s", flush=True)
    out = pd.DataFrame(rows).sort_values("mean_ic", key=lambda x: x.abs(), ascending=False)
    study = lake / "studies" / "fullA_v1_ic"
    study.mkdir(parents=True, exist_ok=True)
    out.to_csv(study / "ic_by_factor.csv", index=False, encoding="utf-8-sig")
    payload = {"generated_at": now_iso(), "rows": int(con.execute('select count(*) from base').fetchall()[0][0]),
               "method": "daily cross-sectional rank IC (Spearman via rank), eligible_ic=1, fwd_1=close[t+1]/close[t]-1, n>=100; t=mean/std*sqrt(n_days); no multiple-testing adjustment; 2019-2026 full sample; not OOS.",
               "top": out.head(15).to_dict(orient="records"), "all": out.to_dict(orient="records")}
    write_json(study / "report.json", payload)
    print(out.head(15).to_string(index=False))
    print("saved", study / "ic_by_factor.csv", "elapsed", round(time.time() - t0, 0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
