"""Canonical CLI for the standardized stack: python -m quantlab.standard {registry,inventory,verify,factor-eval}."""
from __future__ import annotations

import argparse
import sys


def main() -> int:
    # Pass-through for factor-eval (argparse REMAINDER is brittle across Python versions).
    if len(sys.argv) > 1 and sys.argv[1] == "factor-eval":
        sys.argv = ["factor_eval"] + sys.argv[2:]
        from .factor_eval import main as f
        return f()
    ap = argparse.ArgumentParser(prog="python -m quantlab.standard")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("registry", help="build factor registry/whitelist")
    sub.add_parser("inventory", help="inventory the whole software stack")
    sub.add_parser("verify", help="verify stack + factor standards")
    sub.add_parser("data-quality", help="coverage cliff + TTM data-quality gate")
    sub.add_parser("render", help="render reports/standard.html research console")
    sub.add_parser("home", help="render reports/index.html unified gateway")
    sub.add_parser("site", help="rebuild standard + home + normalize global navigation on all pages")
    sub.add_parser("wealth", help="rebuild wealth/institutional dashboard and refresh A-layer data")
    sub.add_parser("factors", help="render canonical factor registry page reports/factors.html")
    sub.add_parser("v5viz", help="render composite enhancement v5 multi-cycle visualization page")
    sub.add_parser("v6viz", help="render composite enhancement v6 concentration visualization page")
    sub.add_parser("rebalanceviz", help="render rebalancing/turnover/buffer visualization page")
    sub.add_parser("mlviz", help="render cross-sectional ML selection study page")
    sub.add_parser("audit", help="run static + truncated-recompute audit and update audit_status (not whitelist)")
    sub.add_parser("ic-audit", help="batch monthly IC + BH-FDR on fullA_v2 (research only; never whitelists)")
    sub.add_parser("factor-eval", help="canonical factor evaluation")
    a = ap.parse_args()
    if a.cmd == "registry":
        from .registry import main as f; return f()
    if a.cmd == "inventory":
        from .inventory import main as f; return f()
    if a.cmd == "verify":
        from .verify import main as f; return f()
    if a.cmd == "data-quality":
        from .data_quality import main as f; return f()
    if a.cmd == "render":
        from .render import main as f; return f()
    if a.cmd == "home":
        from .home import main as f; return f()
    if a.cmd == "site":
        from .render import main as r; r()
        from .home import main as h; h()
        from .factor_library import main as fl; fl()
        from .shorting_viz import main as sv; sv()
        from .v5_viz import main as v5v; v5v()
        from .v6_viz import main as v6v; v6v()
        from .rebalance_viz import main as rbv; rbv()
        from .ml_viz import main as mlv; mlv()
        from ..wealth.dashboard import main as wd; wd(["--render-only"])
        from .navigation import normalize_reports, add_template_scripts
        print("normalized", len(normalize_reports()), "pages; templates", add_template_scripts()); return 0
    if a.cmd == "wealth":
        from ..wealth.dashboard import main as f; return f([])
    if a.cmd == "factors":
        from .factor_library import main as f; return f()
    if a.cmd == "v5viz":
        from .v5_viz import main as f; return f()
    if a.cmd == "v6viz":
        from .v6_viz import main as f; return f()
    if a.cmd == "rebalanceviz":
        from .rebalance_viz import main as f; return f()
    if a.cmd == "mlviz":
        from .ml_viz import main as f; return f()
    if a.cmd == "audit":
        from .audit import main as f; return f()
    if a.cmd == "ic-audit":
        from .batch_ic import main as f; return f()
    if a.cmd == "factor-eval":
        from .factor_eval import main as f; return f()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
