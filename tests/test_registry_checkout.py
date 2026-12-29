import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from quantlab.standard import registry


class CheckoutTests(unittest.TestCase):
    def test_build_from_public_archive_and_ignore_unobserved_ic(self):
        with TemporaryDirectory() as work, patch.object(registry, "FACTORS", Path(work)):
            registry.main()
            reg = json.loads((Path(work)/"FACTOR_REGISTRY.json").read_text(encoding="utf-8"))
            wl = json.loads((Path(work)/"factor_whitelist.json").read_text(encoding="utf-8"))
            self.assertEqual(wl["active"], [])
            by = {item["id"]: item for item in reg["factors"]}
            self.assertEqual(len(by), reg["factor_count"])
            self.assertIsNone(by["Alpha42"]["full_sample_ic"])
            self.assertEqual(set(wl["research_stage2"]), {k for k,v in by.items() if v.get("research_stage2")})
            self.assertNotIn("Alpha183", wl["research_stage2"])

    def test_partial_local_manifest_fails(self):
        with TemporaryDirectory() as work, patch.object(registry, "FACTORS", Path(work)):
            part = Path(work)/"fullA_v1"
            part.mkdir()
            (part/"manifest.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                registry.sources()
