"""Run the pre-registered cross-sectional ML stock-selection study.

Default: all four annual folds (2023-2026), Ridge/GBDT/MLP/equal-rank fusion,
both v6 concentration profiles, and the published v6 quarterly benchmarks.

RESEARCH ONLY — not a whitelist or production strategy.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quantlab.pipeline.ml_selection import run_study  # noqa: E402


if __name__ == "__main__":
    run_study(write=True)
