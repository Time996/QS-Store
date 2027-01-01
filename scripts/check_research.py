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
REQUIRES_ARCHIVE = {
    "test_v2_manifest_and_coverage", "test_600519_2024q1_ttm_strict_pit", "test_real_barra_lite",
}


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
        missing = {case.attrib["name"] for case in items if case.find("skipped") is not None}
        unexpected = missing if require_archive else missing - REQUIRES_ARCHIVE
        if unexpected:
            raise SystemExit(f"Skipped checks: {sorted(unexpected)}")
        if not REQUIRES_ARCHIVE.issubset(case.attrib["name"] for case in items):
            raise SystemExit("Historical checks disappeared from test discovery")
        print(f"Collected {len(items)}. External archive checks pending: {len(missing)}.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--require-archive", action="store_true", help="Fail if the fullA_v2 historical panel is absent")
    check(p.parse_args().require_archive)
