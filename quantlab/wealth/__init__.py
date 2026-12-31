"""Wealth-distribution and market-breadth evaluation layer.

This layer measures how market returns are distributed across stocks and
industries.  It is deliberately separate from the factor-research candidate
library: concentration is a descriptive / regime variable, not an approved
alpha factor.  Investor account returns require account-level or fund-flow
data and are not inferred from stock prices here.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CURATED = ROOT / "data_lake" / "curated"
FACTOR_PANEL = ROOT / "data_lake" / "factors" / "fullA_v2" / "factor_panel.parquet"
DAILY_BARS = CURATED / "daily_bars.parquet"
FLOAT_MCAP = ROOT / "data_lake" / "factors" / "fullA_v2" / "float_mcap.parquet"
OUT = ROOT / "reports" / "wealth"

START = "2019-01-01"


def _latest_data_date() -> str:
    """Latest daily-bar date recorded by the data lake manifest."""
    try:
        data = json.loads((ROOT / "data_lake" / "meta" / "datasets.json").read_text(encoding="utf-8"))
        return str(data["datasets"]["daily_bars"]["max_date"])
    except Exception:
        return "2026-12-31"


END = _latest_data_date()
