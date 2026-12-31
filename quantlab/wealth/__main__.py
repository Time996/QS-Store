"""CLI: python -m quantlab.wealth {build,render,status}."""
from __future__ import annotations

import argparse
import json


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m quantlab.wealth")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("build", help="rebuild A-layer CSV, context, status and dashboard")
    sub.add_parser("render", help="render dashboard from existing artefacts")
    sub.add_parser("status", help="print layer status / data readiness")
    a = ap.parse_args(argv)
    cmd = a.cmd or "build"
    if cmd == "build":
        from .dashboard import refresh
        p = refresh(); print("saved", p); return 0
    if cmd == "render":
        from .dashboard import main as d
        return d(["--render-only"])
    if cmd == "status":
        from .contracts import layer_status
        print(json.dumps(layer_status(), ensure_ascii=False, indent=2))
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
