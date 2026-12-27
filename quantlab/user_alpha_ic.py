"""Rank-IC screen for the user's 109 full-A factors (causal-rank adapted)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import duckdb
import pandas as pd

from .rank_ic import daily_ic, summarize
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
        SELECT code, date, eligible_ic, fwd_t1, substr(date,1,4) AS year
        FROM read_parquet('{panel.as_posix()}')
        WHERE eligible_ic=1 AND fwd_t1 IS NOT NULL
    """)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE base AS
        SELECT u.* EXCLUDE (date), l.date, l.year, l.fwd_t1
        FROM read_parquet('{parts}') u
        JOIN lab l USING (code, date)
    """)
    print(f"[uic] base rows={con.execute('select count(*) from base').fetchall()[0][0]} elapsed={time.time()-t0:.0f}s", flush=True)
    rows = []
    for i, fac in enumerate(factors, 1):
        rec = summarize(fac, daily_ic(con, fac))
        rows.append(rec)
        if i % 10 == 0:
            print(f"[uic] {i}/{len(factors)} {fac} ic={rec['mean_ic']} t={rec['t_stat']} elapsed={time.time()-t0:.0f}s", flush=True)
    out = pd.DataFrame(rows).sort_values("mean_ic", key=lambda x: x.abs(), ascending=False)
    study = lake / "studies" / "user_alpha_v1_ic_t1"
    study.mkdir(parents=True, exist_ok=True)
    out.to_csv(study / "ic_by_factor.csv", index=False, encoding="utf-8-sig")
    payload = {"generated_at": now_iso(), "rows": int(con.execute("select count(*) from base").fetchall()[0][0]),
               "method": "Daily paired midrank IC, eligible_ic=1, n>=100, fwd_t1 (next observation close to following close), full sample, unadjusted t.",
               "factors": len(factors), "top": out.head(20).to_dict(orient="records"), "all": out.to_dict(orient="records")}
    write_json(study / "report.json", payload)
    print(out.head(20).to_string(index=False))
    print("saved", study / "ic_by_factor.csv", "elapsed", round(time.time() - t0, 0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
