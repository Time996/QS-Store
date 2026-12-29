"""Synchronized, point-in-time A-share selection, portfolio and stock diagnostics."""

from ..intraday import START, END, ROOT as MINUTES

DAILY = MINUTES.parent / "expanded"
ROOT = MINUTES.parent / "crossmarket"
REPORT = ROOT.parents[2] / "reports" / "crossmarket"
PRIMARY = "SZ002130"
FIRST = "2020-01-01"
