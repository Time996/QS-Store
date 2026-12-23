from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ProjectPaths:
    root: Path

    @property
    def config_dir(self) -> Path:
        return self.root / "config"

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "quant.db"

    @property
    def reports_dir(self) -> Path:
        return self.root / "reports"

    @property
    def templates_dir(self) -> Path:
        return self.root / "templates"

    def ensure_directories(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)


def project_root(root: str | Path | None = None) -> Path:
    if root is not None:
        return Path(root).resolve()
    env_root = os.environ.get("QUANTLAB_HOME")
    if env_root:
        return Path(env_root).resolve()
    return Path(__file__).resolve().parents[1]


def get_paths(root: str | Path | None = None) -> ProjectPaths:
    return ProjectPaths(project_root(root))


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_settings(root: str | Path | None = None) -> dict[str, Any]:
    paths = get_paths(root)
    settings = {
        "universe": _read_json(paths.config_dir / "universe.json"),
        "strategy": _read_json(paths.config_dir / "strategy.json"),
    }
    settings["paths"] = paths
    return settings


def load_fullmarket_config(root: str | Path | None = None) -> dict[str, Any]:
    return _read_json(get_paths(root).config_dir / "fullmarket.json")


def normalize_symbol(value: Any) -> str:
    text = str(value).strip()
    return text.zfill(6) if text.isdigit() else text


def universe_instruments(universe: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return symbol -> metadata for stocks and ETFs in the configured universe."""
    items: dict[str, dict[str, Any]] = {}
    for asset_type, field, group_field in (
        ("etf", "etfs", "theme"),
        ("stock", "stocks", "sector"),
    ):
        for row in universe.get(field, []):
            symbol = normalize_symbol(row["symbol"])
            items[symbol] = {
                "symbol": symbol,
                "name": row["name"],
                "asset_type": asset_type,
                "exchange": "SH" if symbol[0] in {"5", "6", "9"} else "SZ",
                "sector": row.get(group_field, row.get("sector", "")),
                "source": "config",
            }
    return items


def symbols_for_type(universe: dict[str, Any], asset_type: str) -> list[str]:
    key = "etfs" if asset_type == "etf" else "stocks"
    return [normalize_symbol(row["symbol"]) for row in universe.get(key, [])]
