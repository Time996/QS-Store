"""Tests for the unified site navigation / information architecture."""
import re
import unittest
from pathlib import Path

from quantlab.standard.navigation import NAV, ACTIVE

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


class NavigationTests(unittest.TestCase):
    def test_nav_targets_exist(self):
        for it in NAV:
            self.assertTrue((REPORTS / it["href"]).exists(), it["href"])
        self.assertEqual(len({x["id"] for x in NAV}), len(NAV))
        self.assertTrue((REPORTS / "site_nav.js").exists())

    def test_every_page_has_one_global_nav(self):
        for name in ["index.html", "dashboard.html", "standard.html", "wealth.html", "factors.html", "library.html", "full_market.html",
                     "reference.html", "reference_strategy.html", "realtime.html", "daily.html", "composite_enhance_v5.html", "composite_enhance_v6.html", "rebalance.html", "ml.html"]:
            txt = (REPORTS / name).read_text(encoding="utf-8")
            self.assertEqual(txt.count('id="ql-site-nav"'), 1, name)
            self.assertIn("ql-nav-on", txt, name)
            self.assertIn("body.ql-nav-on .topbar-right", txt, name)
            self.assertIn('class="ql-item on"', txt, name)
            self.assertIn(ACTIVE[name], ACTIVE.values())

    def test_index_links_all_modules(self):
        txt = (REPORTS / "index.html").read_text(encoding="utf-8")
        for href in ["dashboard.html", "standard.html", "wealth.html", "factors.html", "library.html", "full_market.html", "reference.html",
                     "reference_strategy.html", "realtime.html", "daily.html", "composite_enhance_v5.html", "composite_enhance_v6.html", "rebalance.html", "ml.html"]:
            self.assertIn(f'href="{href}"', txt)

    def test_templates_have_runtime_fallback(self):
        for t in (ROOT / "templates").glob("*.j2"):
            if t.name == "live_common.js.j2": continue
            self.assertIn("site_nav.js", t.read_text(encoding="utf-8", errors="ignore"), t.name)


if __name__ == "__main__":
    unittest.main()
