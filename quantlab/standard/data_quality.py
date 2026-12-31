"""Automated data-quality gate: coverage cliffs + TTM status."""
from __future__ import annotations

import json

import duckdb

from ..core.paths import LAKE, REPORTS


def check(panel_version: str = "fullA_v2") -> dict:
    panel = (LAKE / "factors" / panel_version / "factor_panel.parquet").as_posix()
    con = duckdb.connect()
    d = con.execute(f"""
        SELECT substr(date,1,7) ym, count(*) n, count(ep_ttm) ep, count(roe_ttm) roe, count(bp) bp
        FROM read_parquet('{panel}') WHERE eligible_ic=1 GROUP BY 1 ORDER BY 1
    """).df(); con.close()
    m = json.loads((LAKE / "factors" / panel_version / "manifest.json").read_text(encoding="utf-8"))
    out = {"schema": "data_quality_gate_v1", "panel": panel_version, "as_of": m.get("max_date"),
           "ttm_status": m.get("ttm_status"), "months": len(d), "checks": {}, "flags": [],
           "notes": [
               "ep_ttm/roe_ttm coverage is judged from 2020-07 onward. Since the 2026-12-30 PIT fix, "
               "filings are available from their notice date + 1 day; the Eastmoney cache often stores "
               "restatement dates for 2019-2020 reports, so those early TTM values are now missing by design.",
               "A coverage flag here is a research-data limitation to disclose, not a fetch failure; "
               "do not backdate restated financials to restore coverage.",
           ]}
    for col in ("ep_ttm", "roe_ttm", "bp"):
        s = d.set_index("ym")[{"ep_ttm": "ep", "roe_ttm": "roe", "bp": "bp"}[col]].astype(float)
        s = s[s.index >= "2020-07"]  # financial warm-up: reports ramp through Q1/Q2 2020
        med = float(s.median()); mn = float(s.min()); ratio = mn / med if med else 0
        out["checks"][col] = {"median": med, "min": mn, "min_ratio": round(ratio, 4), "last": float(s.iloc[-1]), "ok": ratio >= 0.5}
        if ratio < 0.5: out["flags"].append(f"{col} coverage cliff: min/median={ratio:.2f}")
    if m.get("ttm_status") not in (None, "fixed"): out["flags"].append("TTM status is not fixed")
    fp = LAKE / "factors" / panel_version / "float_mcap.parquet"
    if fp.exists():
        c = duckdb.connect(); n = c.execute(f"SELECT count(*), count(float_mcap) FROM read_parquet('{fp.as_posix()}')").fetchone(); c.close()
        out["checks"]["float_mcap"] = {"rows": int(n[0]), "nonnull": int(n[1]), "ok": n[1] == n[0] and n[0] > 0}
        if not out["checks"]["float_mcap"]["ok"]: out["flags"].append("float_mcap missing")
    out["ok"] = len(out["flags"]) == 0
    return out


def main() -> int:
    r = check("fullA_v2"); out = REPORTS / "data_quality_gate.json"; out.write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(r, ensure_ascii=False, indent=2)); return 0 if r["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
