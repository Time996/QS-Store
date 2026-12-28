"""Inventory + layer map of the whole software stack (legacy vs canonical)."""
from __future__ import annotations

import ast
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from ..core.paths import REPORTS, ROOT

LAYERS = {
    "interface": {"cli.py", "__main__.py", "config.py"},
    "data": {"data_lake.py", "db.py", "build_daily_report.py"},
    "factors": {"scoring.py", "classic_factors.py", "alpha101.py", "alpha158.py", "library.py", "user_alpha_factors.py",
                "conditional_ic.py", "bottom_triggers.py", "build_multi_condition.py"},
    "backtest": {"backtest.py", "dec2026_study.py", "diagnostics.py", "enhance_csi300.py"},
}


def _layer(rel: str) -> tuple[str, str]:
    parts = rel.replace("\\", "/").split("/")
    if parts[0] in ("core", "standard"):
        return "canonical_core" if parts[0] == "core" else "canonical_standard", "canonical"
    if parts[0] in ("risk", "portfolio", "execution", "evaluation", "walkforward"):
        return parts[0], "canonical_layer"
    if parts[0] == "deep":
        return "legacy_research", "legacy_trial"
    if parts[0] == "providers":
        return "data_provider", "legacy_platform"
    name = parts[-1]
    if parts[0] == "runs":
        return "runs", "runtime"
    if name in LAYERS["interface"]:
        return "interface", "legacy_platform"
    if name.startswith(("fetch_", "sync", "repair", "refresh")) or name in LAYERS["data"]:
        return "data", "legacy_platform"
    if name in LAYERS["factors"] or name.startswith(("factor_", "classic_", "alpha", "user_alpha", "scoring", "fullA_")):
        return "factors", "legacy_platform"
    if name.startswith(("cnn_", "tcn_")) or name in LAYERS["backtest"] or name.startswith("dec2026"):
        return "alpha_backtest", "legacy_platform"
    if name.startswith(("build_", "excel_", "report", "live", "fullmarket", "reference")):
        return "reporting", "legacy_platform"
    return "platform_other", "legacy_platform"


def _imports(tree: ast.Module) -> list[str]:
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import): out += [a.name.split(".")[0] for a in n.names]
        elif isinstance(n, ast.ImportFrom) and n.module: out.append(n.module.split(".")[0])
    return sorted(set(out))[:12]


def build_inventory() -> dict:
    rows = []
    for p in sorted((ROOT / "quantlab").rglob("*.py")):
        if "__pycache__" in p.parts or "runs" in p.parts: continue
        rel = str(p.relative_to(ROOT / "quantlab")).replace("\\", "/"); layer, status = _layer(rel)
        src = p.read_text(encoding="utf-8", errors="ignore")
        try: tree = ast.parse(src); imports = _imports(tree)
        except SyntaxError: imports = []
        rows.append({"path": "quantlab/" + rel, "layer": layer, "status": status, "lines": len(src.splitlines()),
                     "bytes": p.stat().st_size, "imports": imports})
    df = pd.DataFrame(rows)
    payload = {"schema": "stack_inventory_v1", "generated_at": "2026-12-24", "file_count": len(rows),
               "total_lines": int(df.lines.sum()) if len(df) else 0,
               "by_layer": df.groupby("layer").agg(files=("path", "count"), lines=("lines", "sum")).to_dict("index") if len(df) else {},
               "by_status": df.groupby("status").agg(files=("path", "count"), lines=("lines", "sum")).to_dict("index") if len(df) else {},
               "modules": rows}
    out = REPORTS / "stack_inventory.json"; out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    df.to_csv(REPORTS / "stack_inventory.csv", index=False, encoding="utf-8-sig")
    return payload


def main() -> int:
    p = build_inventory(); print("inventory files", p["file_count"], "lines", p["total_lines"], "by_layer", p["by_layer"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
