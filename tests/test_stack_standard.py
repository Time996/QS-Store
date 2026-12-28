"""Fast tests for the standardized software stack."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class StackStandardTests(unittest.TestCase):
    def test_original_library_not_shadowed(self):
        import quantlab.library as lib
        self.assertTrue(hasattr(lib, "build_library"))
        self.assertTrue(hasattr(lib, "render_library"))
        self.assertFalse((ROOT / "quantlab" / "library").exists())

    def test_standard_cli_verify(self):
        r = subprocess.run([sys.executable, "-m", "quantlab.standard", "verify"], cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn('"ok": true', r.stdout)

    def test_run_context_manifest(self):
        from quantlab.core import RunContext
        with tempfile.TemporaryDirectory() as td:
            ctx = RunContext.create("unit-test-run", {"x": 1}, seeds=[42], data_versions={"fullA_v1": "test"}, root=Path(td))
            ctx.add_artifact("report.json", kind="result", description="test")
            ctx.finalize(metrics={"ic": 0.01})
            m = json.loads((Path(td) / "data_lake/runs" / ctx.run_id / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(m["schema"], "run_manifest_v1")
            self.assertEqual(m["status"], "completed")
            self.assertEqual(len(m["artifacts"]), 1)
            self.assertTrue((Path(td) / "data_lake/runs/RUN_REGISTRY.jsonl").exists())

    def test_inventory_generated(self):
        p = ROOT / "reports/stack_inventory.json"
        self.assertTrue(p.exists())
        d = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(d["schema"], "stack_inventory_v1")
        self.assertGreaterEqual(d["file_count"], 80)
        self.assertIn("canonical_standard", d["by_layer"])


if __name__ == "__main__":
    unittest.main()
