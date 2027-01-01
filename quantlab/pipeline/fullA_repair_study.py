"""Re-run the 691-factor audit, v6 and ML v1/v2/v3 on the repaired fullA panel.

Every stage writes to new ``fullA_repair_*`` / ``*_repair_*`` files; the
published fullA_v2 based reports are never overwritten.  Pre-registered in
``docs/fullA复权修复与基线重跑_预注册.md``.

Usage (one stage per process keeps module-level REPORTS/PANEL clean):

    python -X utf8 -m quantlab.pipeline.fullA_repair_study --stage build
    python -X utf8 -m quantlab.pipeline.fullA_repair_study --stage audit
    python -X utf8 -m quantlab.pipeline.fullA_repair_study --stage v6
    python -X utf8 -m quantlab.pipeline.fullA_repair_study --stage ml1
    python -X utf8 -m quantlab.pipeline.fullA_repair_study --stage ml2
    python -X utf8 -m quantlab.pipeline.fullA_repair_study --stage ml3
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

from ..core.paths import REPORTS
from .fullA_repair import TARGET_FLOAT, TARGET_PANEL, build as build_panel

PROTOCOL = "docs/fullA复权修复与基线重跑_预注册.md"
RUN_DIR = Path(tempfile.gettempdir()) / "fullA_repair_run"
REPAIR_NOTE = ("Data repair sensitivity: fullA_repair_v1 corrects null pctChg as 0% return for ret_* and fwd_*; "
               "published fullA_v2 based results are unchanged and shown only as historical comparison. "
               "No rule, model, fold, cost or universe was changed.")


def _env() -> None:
    os.environ["QL_FULLA_PANEL"] = str(TARGET_PANEL)
    os.environ["QL_FULLA_FLOAT_MCAP"] = str(TARGET_FLOAT)


def _copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _postprocess(path: Path, note: str, panel: bool = True) -> dict:
    d = json.loads(path.read_text(encoding="utf-8"))
    d["repair"] = {
        "panel": str(TARGET_PANEL),
        "protocol": PROTOCOL,
        "published_fullA_v2_unchanged": True,
        "note": note,
    }
    if panel and isinstance(d.get("data"), dict):
        d["data"]["panel"] = str(TARGET_PANEL)
    if "data_version" in d:
        d["data_version"] = "fullA_repair_v1 (null pctChg -> 0% return) sensitivity rerun"
    d.setdefault("caveats", []).insert(0, REPAIR_NOTE)
    path.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return d


def stage_build() -> dict:
    m = build_panel()
    print("[repair-study] built/validated", TARGET_PANEL, "changed", m["checks"]["changed_rows"], flush=True)
    return m


def stage_audit() -> None:
    _env()
    from . import all_factor_audit as audit

    audit.OUT_JSON = REPORTS / "all_factor_audit_repair_v1.json"
    audit.OUT_CSV = REPORTS / "all_factor_audit_repair_ic.csv"
    audit.OUT_SERIES = REPORTS / "all_factor_audit_repair_ic_series.csv"
    audit.main()
    _postprocess(audit.OUT_JSON, "691-factor audit rerun on repaired existing32 factors and repaired fwd_20 labels; "
                                 "other 659 factor values are unchanged.")
    print("[repair-study] audit done", flush=True)


def stage_v6() -> None:
    _env()
    from . import composite_enhance_v6 as v6

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    v6.OUT_JSON = REPORTS / "fullA_repair_v6.json"
    v6.OUT_TRADES = REPORTS / "fullA_repair_v6_trades.csv"
    v6.OUT_SELECTIONS = REPORTS / "fullA_repair_v6_selections.csv"
    v6.main()
    d = _postprocess(v6.OUT_JSON, "v6 rerun on repaired panel with the unchanged factor engine, construction, costs and DSR trial count.")
    # v5 is not repaired; do not present this as a like-for-like v5 comparison.
    d["comparison_to_v5"] = {}
    d["comparison_to_v5_note"] = "Not used: published v5 remains on unrepaired fullA_v2; v6 repaired is compared against published v6 in the repair report."
    v6.OUT_JSON.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    _copy(v6.OUT_JSON, RUN_DIR / "composite_enhance_v6.json")
    _copy(v6.OUT_SELECTIONS, RUN_DIR / "composite_enhance_v6_selections.csv")
    print("[repair-study] v6 done", flush=True)


def stage_ml1() -> None:
    _env()
    from . import ml_selection as ml

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    if not (RUN_DIR / "composite_enhance_v6.json").exists():
        raise FileNotFoundError("run v6 stage first")
    ml.REPORTS = RUN_DIR
    ml.OUT_JSON = REPORTS / "fullA_repair_ml_selection_study.json"
    ml.OUT_PREDICTIONS = REPORTS / "fullA_repair_ml_selection_predictions.csv"
    ml.OUT_PICKS = REPORTS / "fullA_repair_ml_selection_picks.csv"
    ml.OUT_TRADES = REPORTS / "fullA_repair_ml_selection_trades.csv"
    ml.OUT_IC = REPORTS / "fullA_repair_ml_selection_monthly_ic.csv"
    ml.run_study(write=True)
    _postprocess(ml.OUT_JSON, "ML v1 rerun on repaired fullA_repair_v1; v6 selector is the repaired v6 selections; same 32 factors + size.")
    _copy(ml.OUT_JSON, RUN_DIR / "ml_selection_study.json")
    print("[repair-study] ml1 done", flush=True)


def stage_ml2() -> None:
    _env()
    from . import ml_selection_ext as ml

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    if not (RUN_DIR / "ml_selection_study.json").exists():
        raise FileNotFoundError("run ml1 stage first")
    ml.REPORTS = RUN_DIR
    ml.OUT_JSON = REPORTS / "fullA_repair_ml_selection_ext_study.json"
    ml.OUT_PREDICTIONS = REPORTS / "fullA_repair_ml_selection_ext_predictions.csv"
    ml.OUT_PICKS = REPORTS / "fullA_repair_ml_selection_ext_picks.csv"
    ml.OUT_TRADES = REPORTS / "fullA_repair_ml_selection_ext_trades.csv"
    ml.OUT_IC = REPORTS / "fullA_repair_ml_selection_ext_monthly_ic.csv"
    ml.main()
    _postprocess(ml.OUT_JSON, "ML v2 rerun on repaired fullA_repair_v1; v6 selector is the repaired v6 selections; same 68-feature rule.")
    _copy(ml.OUT_JSON, RUN_DIR / "ml_selection_ext_study.json")
    print("[repair-study] ml2 done", flush=True)


def stage_ml3() -> None:
    _env()
    from . import ml_selection_all as ml

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    if not (RUN_DIR / "ml_selection_ext_study.json").exists():
        raise FileNotFoundError("run ml2 stage first")
    ml.REPORTS = RUN_DIR
    ml.OUT_JSON = REPORTS / "fullA_repair_ml_selection_all_study.json"
    ml.OUT_PREDICTIONS = REPORTS / "fullA_repair_ml_selection_all_predictions.csv"
    ml.OUT_PICKS = REPORTS / "fullA_repair_ml_selection_all_picks.csv"
    ml.OUT_TRADES = REPORTS / "fullA_repair_ml_selection_all_trades.csv"
    ml.OUT_IC = REPORTS / "fullA_repair_ml_selection_all_monthly_ic.csv"
    # write_picks has a default path bound at import time in this module.
    if getattr(ml.write_picks, "__defaults__", None) is not None:
        ml.write_picks.__defaults__ = (ml.OUT_PICKS,)
    ml.main()
    _postprocess(ml.OUT_JSON, "ML v3 rerun on repaired fullA_repair_v1; v6 selector is the repaired v6 selections; same 691->30 training-only screen.")
    print("[repair-study] ml3 done", flush=True)


STAGES = {
    "build": stage_build,
    "audit": stage_audit,
    "v6": stage_v6,
    "ml1": stage_ml1,
    "ml2": stage_ml2,
    "ml3": stage_ml3,
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=list(STAGES) + ["all"], required=True)
    args = ap.parse_args()
    t0 = time.time()
    if args.stage == "all":
        for s in ("build", "audit", "v6", "ml1", "ml2", "ml3"):
            STAGES[s]()
    else:
        STAGES[args.stage]()
    print(f"[repair-study] stage={args.stage} done in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
