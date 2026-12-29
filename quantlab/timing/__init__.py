"""Chronological, single-name inventory timing. No broker connection."""

from pathlib import Path

from ..intraday import CORE, END, ROOT as MINUTES

ROOT = MINUTES.parent/"timing"
DAILY = MINUTES.parent/"expanded"
PRIMARY = "002130"
FIRST = "2020-01-01"
REPORT = ROOT.parents[2]/"reports/timing"
