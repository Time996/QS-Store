"""Check the tracked research stack from Linux or Windows, with optional private inputs."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
# Only these exact external dependencies are optional for a public clone.
ARCHIVE = {
    "test_ttm_fix.TtmFixTests.test_v2_manifest_and_coverage": "external fullA_v2 archive absent",
    "test_ttm_fix.TtmFixTests.test_600519_2024q1_ttm_strict_pit": "external fullA_v2 archive absent",
    "test_risk_portfolio.RiskPortfolioTests.test_real_barra_lite": "external fullA_v2 archive absent",
    "test_all_factor_import.ManifestAndUserTests.test_manifest_and_truncation_when_local_archive_present":
        "local fullA_ext_v2 manifest absent",
    "test_all_factor_import.ManifestAndUserTests.test_user_features_exclude_banned_and_untested":
        "local user Alpha/PV cache manifest absent",
    "test_ml_selection_all.ProtocolConstantsTests.test_real_candidate_pool_is_691_unique":
        "user-factor metadata absent",
    "test_fullA_repair.FullARepairOutputTests.test_repair_outputs_if_present": "local fullA_repair_v1 absent",
}


def validate(items, require_archive=False):
    seen, pending = set(), set()
    for case in items:
        ident = case.get("classname", "").removeprefix("tests.") + "." + case.attrib["name"]
        seen.add(ident)
        skip = case.find("skipped")
        if skip is not None:
            reason = skip.get("message", "")
            if require_archive or ident not in ARCHIVE or ARCHIVE[ident] != reason:
                raise SystemExit(f"Unexpected skip {ident}: {reason}")
            pending.add(ident)
    if not ARCHIVE.keys() <= seen:
        raise SystemExit(f"Missing archive checks: {sorted(ARCHIVE.keys() - seen)}")
    return pending


def check(require_archive=False):
    env = dict(os.environ, PYTHONUTF8="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    def run(*args):
        subprocess.run([sys.executable, "-X", "utf8", "-m", *args], check=True, env=env, cwd=ROOT)
    run("quantlab.standard", "verify")
    with TemporaryDirectory() as scratch:
        path = Path(scratch)/"results.xml"
        run("pytest", "-q", "tests", "etf-web", "--tb=short", "-rs", "--junitxml", str(path))
        items = ET.parse(path).findall(".//testcase")
        missing = validate(items, require_archive)
        print(f"Collected {len(items)}. External archive checks pending: {len(missing)}.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--require-archive", action="store_true", help="Require all private archive checks")
    check(p.parse_args().require_archive)
