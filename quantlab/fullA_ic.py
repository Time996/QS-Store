"""Full-A factor rank-IC screen on the 2019-2026 factor panel (eligible_ic pool)."""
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
        WHERE eligible_ic=1 AND fwd_t1 IS NOT NULL
    """)
    print(f"[ic] base rows={con.execute('select count(*) from base').fetchall()[0][0]} elapsed={time.time()-t0:.0f}s", flush=True)
    rows = []
    for i, fac in enumerate(factors, 1):
        rec = summarize(fac, daily_ic(con, fac))
        rows.append(rec)
        if i % 4 == 0:
            print(f"[ic] {i}/{len(factors)} {fac} mean={rec['mean_ic']} t={rec['t_stat']} elapsed={time.time()-t0:.0f}s", flush=True)
    out = pd.DataFrame(rows).sort_values("mean_ic", key=lambda x: x.abs(), ascending=False)
    study = lake / "studies" / "fullA_v1_ic_t1"
    study.mkdir(parents=True, exist_ok=True)
    out.to_csv(study / "ic_by_factor.csv", index=False, encoding="utf-8-sig")
    payload = {"generated_at": now_iso(), "rows": int(con.execute('select count(*) from base').fetchall()[0][0]),
               "method": "Daily paired midrank IC, eligible_ic=1, n>=100, fwd_t1 (next observation close to following close), full sample, unadjusted t.",
               "top": out.head(15).to_dict(orient="records"), "all": out.to_dict(orient="records")}
    write_json(study / "report.json", payload)
    print(out.head(15).to_string(index=False))
    print("saved", study / "ic_by_factor.csv", "elapsed", round(time.time() - t0, 0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
