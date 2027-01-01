"""Fast verification of software-stack and factor-library standards."""
from __future__ import annotations

import json
from pathlib import Path

from ..core.paths import ROOT


def verify_stack() -> dict:
    checks = {}
    # original quantlab/library.py must stay importable (must not be shadowed by a package)
    try:
        import quantlab.library as old
        checks["original_library_importable"] = bool(hasattr(old, "build_library") and hasattr(old, "render_library"))
    except Exception as e:
        checks["original_library_importable"] = f"FAIL: {e}"
    checks["no_library_package_shadow"] = not (ROOT / "quantlab" / "library").exists()
    try:
        import quantlab.backtest as old_bt
        checks["original_backtest_importable"] = bool(hasattr(old_bt, "compute_performance_metrics"))
    except Exception as e:
        checks["original_backtest_importable"] = f"FAIL: {e}"
    checks["no_backtest_package_shadow"] = not (ROOT / "quantlab" / "backtest").exists()
    for mod in ("quantlab.core.run", "quantlab.standard.registry", "quantlab.standard.factor_eval", "quantlab.standard.inventory",
                "quantlab.standard.v5_viz", "quantlab.standard.v6_viz", "quantlab.standard.rebalance_viz"):
        try:
            __import__(mod); checks[f"import:{mod}"] = True
        except Exception as e:
            checks[f"import:{mod}"] = f"FAIL: {e}"
    # The wealth layer is an evaluation/regime overlay, never an alpha source.
    for mod in ("quantlab.wealth.industry", "quantlab.wealth.erp", "quantlab.wealth.investor",
                "quantlab.wealth.institutional", "quantlab.wealth.contracts", "quantlab.wealth.dashboard",
                "quantlab.wealth.context", "quantlab.wealth.indicator_eval", "quantlab.wealth.fairness",
                "quantlab.wealth.capital", "quantlab.wealth.supply", "quantlab.wealth.cycles",
                "quantlab.pipeline.composite_enhance_v4", "quantlab.pipeline.composite_enhance_v5",
                "quantlab.pipeline.composite_enhance_v6",
                "quantlab.refresh"):
        try:
            __import__(mod); checks[f"import:{mod}"] = True
        except Exception as e:
            checks[f"import:{mod}"] = f"FAIL: {e}"
    reg = json.loads((ROOT / "data_lake/factors/FACTOR_REGISTRY.json").read_text(encoding="utf-8"))
    wl = json.loads((ROOT / "data_lake/factors/factor_whitelist.json").read_text(encoding="utf-8"))
    checks["registry_count"] = reg["factor_count"] >= 900
    checks["alpha183_banned"] = any(f["id"] == "Alpha183" and f["status"] == "banned" for f in reg["factors"])
    checks["whitelist_empty"] = wl["active"] == []
    checks["all_new_research_false"] = all(f["allowed_in_new_research"] is False for f in reg["factors"])
    wealth_like = [f["id"] for f in reg["factors"] if any(k in str(f.get("id", "")).lower() for k in ("hhi", "wealth", "breadth", "institutional", "concentration", "erp_", "mwr"))]
    checks["wealth_not_in_factor_registry"] = not wealth_like
    # canonical code must not import legacy deep research
    bad = []
    for p in (ROOT / "quantlab" / "standard").glob("*.py"):
        if p.name == "verify.py":
            continue
        if "quantlab.deep" in p.read_text(encoding="utf-8", errors="ignore"): bad.append(p.name)
    checks["standard_no_deep_imports"] = not bad
    return {"schema": "stack_verify_v1", "ok": all(v is True for v in checks.values() if isinstance(v, (bool, str))), "checks": checks}


def main() -> int:
    r = verify_stack(); print(json.dumps(r, ensure_ascii=False, indent=2)); return 0 if r["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
