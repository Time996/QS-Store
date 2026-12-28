"""Auditable, source-pinned A-share intraday research. No order routing."""

from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "data" / "research" / "intraday"
END = date(2026, 12, 10)
START = date(2010, 1, 1)
CORE = ("002130", "002281", "002463", "002475", "300308", "300502")
