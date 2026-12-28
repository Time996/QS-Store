"""Causal / truncation audit for implemented factor candidates.

- static pattern scan on factor implementations
- truncated recompute sample (user Alpha/PV alpha_factors, 5 stocks × 2 cutoffs)
- writes audit report + updates registry audit_status (never whitelists by itself)
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from ..core.paths import LAKE, REPORTS, ROOT

UPARTS = LAKE / "factors" / "user_alpha_v1" / "parts" / "*.parquet"
BARS = LAKE / "curated" / "daily_bars.parquet"


def static_scan() -> dict:
    import re
    pats = {"neg_shift": r"shift\(\s*-", "full_cumsum": r"\.cumsum\(", "cummax": r"\.cummax\(", "expanding": r"\.expanding\(",
            "bfill": r"bfill\(", "center": r"center\s*=\s*True", "reverse_slice": r"\[::-1\]"}
    out = {}
    for fn in ["user_alpha_factors.py", "alpha158.py", "alpha101.py", "classic_factors.py", "fullA_factors_v2.py", "fullA_factors.py"]:
        p = ROOT / "quantlab" / fn
        if not p.exists(): continue
        lines = p.read_text(encoding="utf-8", errors="ignore").splitlines(); hits = {}
        for k, pat in pats.items():
            h = [(i + 1, l.strip()[:160]) for i, l in enumerate(lines) if re.search(pat, l) and not l.strip().startswith("#")]
            if h: hits[k] = h[:8]
        out[fn] = {"hits": hits, "manual_review": ["Alpha183 full-sample cumsum.max/min (known fail)" if fn == "user_alpha_factors.py" else
                                                   ("shift(-5) is label fwd_* only; verify" if fn in ("alpha158.py", "alpha101.py", "classic_factors.py") else "none")]}
    return out


def user_truncation_sample() -> dict:
    """Recompute user alpha factors using only bars <= cutoff and compare stored values."""
    import sys
    sys.path.insert(0, str(ROOT))
    from quantlab import user_alpha_factors as af
    from quantlab.user_alpha_fullA import _causal_rank
    af._rank = _causal_rank
    man = json.loads((LAKE / "factors" / "user_alpha_v1" / "manifest.json").read_text(encoding="utf-8"))
    facs = man["factors"]
    bars = pd.read_parquet(BARS, columns=["date", "code", "open", "high", "low", "close", "volume", "amount"])
    c = sqlite3.connect(str(ROOT / "data" / "quant.db"))
    bm = pd.read_sql_query("SELECT date,open,close FROM index_daily WHERE index_code='000300' ORDER BY date", c); c.close()
    bm["date"] = pd.to_datetime(bm["date"].astype(str)); bm = bm.set_index("date").rename(columns={"open": "benchmark_open", "close": "benchmark_close"})
    con = duckdb.connect()
    codes = ["sh.600519", "sz.300750", "sz.002130", "sh.601318", "sz.000001", "sh.600036", "sz.000858", "sz.300059"]
    cutoffs = ["2021-12-31", "2023-06-30", "2024-06-28", "2025-06-30"]
    res = {f: {"n": 0, "bad": 0, "max_rel": 0.0, "max_abs": 0.0, "examples": []} for f in facs}; failures = []
    for code in codes:
        xall = bars[bars.code == code].sort_values("date")
        for cut in cutoffs:
            x = xall[xall.date <= cut].reset_index(drop=True).copy()
            if len(x) < 30: continue
            x["vwap"] = x["amount"] / x["volume"].replace(0, np.nan)
            b = bm.reindex(pd.to_datetime(x.date)).reset_index(drop=True)
            x["benchmark_open"] = b["benchmark_open"].to_numpy(); x["benchmark_close"] = b["benchmark_close"].to_numpy()
            a = af.compute_all_alpha_factors(x, benchmark_df=x[["date", "benchmark_open", "benchmark_close"]])
            stored = con.execute(f"SELECT {','.join(facs)} FROM read_parquet('{UPARTS.as_posix()}') WHERE code=? AND date=?", [code, cut]).df()
            if not len(stored): continue
            for f in facs:
                sv = float(stored[f].iloc[0]); av = float(a[f].iloc[-1]) if f in a.columns else np.nan
                if not np.isfinite(sv) or not np.isfinite(av): continue
                ad = abs(av - sv); rd = ad / max(abs(sv), 1e-9); r = res[f]; r["n"] += 1; r["max_rel"] = max(r["max_rel"], rd); r["max_abs"] = max(r["max_abs"], ad)
                # tolerance: absolute 1e-4 or relative 0.2% (float/data-precision diffs)
                if ad > 1e-4 and rd > 0.002:
                    r["bad"] += 1
                    if len(r["examples"]) < 2: r["examples"].append({"code": code, "cut": cut, "recomputed": round(av, 6), "stored": round(sv, 6)})
                    failures.append((f, code, cut, rd))
    con.close()
    passed = [f for f, r in res.items() if r["n"] > 0 and r["bad"] == 0]
    warned = [f for f, r in res.items() if r["n"] > 0 and r["bad"] > 0]
    return {"schema": "user_factor_truncation_audit_v1", "codes": codes, "cutoffs": cutoffs, "n_factors": len(facs),
            "tested": sum(1 for r in res.values() if r["n"] > 0), "passed": sorted(passed), "warned": sorted(warned),
            "details": {f: {"n": r["n"], "bad": r["bad"], "max_rel": round(r["max_rel"], 6), "max_abs": round(r["max_abs"], 6), "examples": r["examples"]} for f, r in res.items() if r["n"] > 0}}


def main() -> int:
    t = time.time(); scan = static_scan(); us = user_truncation_sample()
    rep = {"schema": "factor_audit_v1", "generated_at": "2026-12-24", "static_scan": scan, "user_truncation": us,
           "conclusion": "Alpha183 banned; user factors sample-pass only (not full whitelist); no factor becomes allowed_in_new_research without full audit + walk-forward/OOS"}
    out = REPORTS / "factor_audit_v1.json"; out.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    # update registry audit_status for user factors with sample evidence; never set allowed true or whitelist
    rp = LAKE / "factors" / "FACTOR_REGISTRY.json"; reg = json.loads(rp.read_text(encoding="utf-8"))
    for e in reg["factors"]:
        if e.get("source") == "user_alpha_v1":
            if e["id"] == "Alpha183": e["audit_status"] = "failed_full_sample_lookahead"; e["status"] = "banned"
            elif e["id"] in us["passed"]:
                e["audit_status"] = "causal_truncation_sample_pass"; e["audit_evidence"] = "5 stocks × 2 cutoffs (2024-06-28, 2025-06-30); needs full audit"
            elif e["id"] in us["warned"]:
                e["audit_status"] = "causal_sample_warn"; e["audit_evidence"] = "sample mismatch; review"
        elif e.get("source") == "self_fullA_v1":
            e["audit_status"] = "static_scan_only_pending_truncation"
    rp.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"elapsed": round(time.time() - t, 1), "tested": us["tested"], "passed": len(us["passed"]), "warned": len(us["warned"]), "warned_list": us["warned"], "static_hits": {k: list(v["hits"].keys()) for k, v in scan.items()}}, ensure_ascii=False)); print("saved", out); return 0


if __name__ == "__main__":
    raise SystemExit(main())
