"""Fast checks for the canonical factor library standard."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_registry_basic():
    d = json.loads((ROOT / "data_lake/factors/FACTOR_REGISTRY.json").read_text(encoding="utf-8"))
    assert d["schema"] == "factor_registry_v1"
    assert d["factor_count"] == len(d["factors"])
    assert d["factor_count"] >= 900
    by = {x["id"]: x for x in d["factors"]}
    assert by["Alpha183"]["status"] == "banned"
    assert by["Alpha183"]["allowed_in_new_research"] is False
    assert all(x["allowed_in_new_research"] is False for x in d["factors"])
    assert sum(1 for x in d["factors"] if x["baseline_use"]) == 23
    assert len(d["market_channels"]) == 10


def test_whitelist_empty_and_invalidated():
    w = json.loads((ROOT / "data_lake/factors/factor_whitelist.json").read_text(encoding="utf-8"))
    assert w["active"] == []
    r = json.loads((ROOT / "data_lake/factors/FACTOR_REGISTRY.json").read_text(encoding="utf-8"))
    assert "deep_tcn_strategy_v3*" in r["invalidated_experiments"]


if __name__ == "__main__":
    test_registry_basic()
    test_whitelist_empty_and_invalidated()
    print("OK: library standards")
