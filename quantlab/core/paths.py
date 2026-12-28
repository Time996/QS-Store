"""Canonical path helpers. All new stack code should import paths from here."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
DATA_LAKE = ROOT / "data_lake"
LAKE = DATA_LAKE
REPORTS = ROOT / "reports"
DOCS = ROOT / "docs"
CONFIG = ROOT / "config"
RUNS = DATA_LAKE / "runs"
TEMPLATES = ROOT / "templates"


def run_dir(run_id: str, root: Path | None = None) -> Path:
    return (Path(root) if root else ROOT) / "data_lake" / "runs" / run_id
