"""Factor-research control layer: audit existing evidence before adding candidates."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CROSSMARKET = ROOT / "reports" / "crossmarket"
CURATED = ROOT / "data_lake" / "curated"
OUT = ROOT / "reports" / "factorlab"
