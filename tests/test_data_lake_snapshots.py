import tempfile
import unittest
from pathlib import Path

from quantlab.data_lake import DataLake


class _Lake(DataLake):
    """Minimal DataLake with only ``root`` set (no DuckDB/Baostock side effects)."""

    def __init__(self, root):
        self.root = Path(root)


class SnapshotPruneTests(unittest.TestCase):
    def test_prune_keeps_only_latest_snapshot(self):
        with tempfile.TemporaryDirectory() as td:
            lake = _Lake(td)
            d = Path(td) / "curated" / "stock_basic"
            d.mkdir(parents=True)
            old = d / "part-20261222_000000_000000.parquet"
            keep = d / "part-20270101_000000_000000.parquet"
            old.write_bytes(b"old")
            keep.write_bytes(b"new")
            (d / "notes.txt").write_text("x", encoding="utf-8")
            removed = lake._prune_curated_parts("stock_basic", keep)
            self.assertEqual(removed, 1)
            self.assertTrue(keep.exists())
            self.assertFalse(old.exists())
            self.assertTrue((d / "notes.txt").exists())

    def test_prune_missing_dir_is_noop(self):
        with tempfile.TemporaryDirectory() as td:
            lake = _Lake(td)
            keep = Path(td) / "curated" / "stock_basic" / "part-x.parquet"
            self.assertEqual(lake._prune_curated_parts("stock_basic", keep), 0)


if __name__ == "__main__":
    unittest.main()
