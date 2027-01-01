"""Unified global navigation + site map for all report pages.

Pages:
  home       index.html          entry / module gateway
  dashboard  dashboard.html      core research terminal (legacy platform, audited)
  standard   standard.html       canonical standard research console
  wealth     wealth.html         wealth / market-structure / institutional-risk evaluation
  library    library.html        old 219-factor library (legacy read-only)
  fullmarket full_market.html    full-market scan
  reference  reference.html      reference portfolios (+ reference_strategy.html)
  realtime   realtime.html       live monitor
  daily      daily.html          daily report
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from ..core.paths import REPORTS, TEMPLATES

NAV = [
    {"id": "home", "label": "首页", "href": "index.html"},
    {"id": "dashboard", "label": "研究台", "href": "dashboard.html"},
    {"id": "standard", "label": "标准研究", "href": "standard.html"},
    {"id": "wealth", "label": "财富结构", "href": "wealth.html"},
    {"id": "library", "label": "因子库", "href": "factors.html"},
    {"id": "v5", "label": "v5多周期", "href": "composite_enhance_v5.html"},
    {"id": "v6", "label": "v6集中增强", "href": "composite_enhance_v6.html"},
    {"id": "rebalance", "label": "调仓可视化", "href": "rebalance.html"},
    {"id": "ml", "label": "ML选股", "href": "ml.html"},
    {"id": "fullmarket", "label": "全市场", "href": "full_market.html"},
    {"id": "reference", "label": "参考组合", "href": "reference.html"},
    {"id": "realtime", "label": "实时", "href": "realtime.html"},
    {"id": "daily", "label": "日报", "href": "daily.html"},
]
ACTIVE = {"index.html": "home", "dashboard.html": "dashboard", "standard.html": "standard", "wealth.html": "wealth",
          "factors.html": "library", "library.html": "library",
          "composite_enhance_v5.html": "v5",
          "composite_enhance_v6.html": "v6",
          "rebalance.html": "rebalance",
          "ml.html": "ml",
          "full_market.html": "fullmarket", "reference.html": "reference", "reference_strategy.html": "reference",
          "realtime.html": "realtime", "daily.html": "daily"}

CSS = """<style id="ql-site-nav-css">
#ql-site-nav{position:relative;z-index:2500;background:#0a0f19;border-bottom:1px solid #243044;color:#e7ecf5;font:13px/1.5 "Segoe UI","Microsoft YaHei",sans-serif}
#ql-site-nav .ql-in{max-width:1440px;margin:0 auto;padding:9px 22px;display:flex;align-items:center;gap:16px;flex-wrap:wrap}
#ql-site-nav .ql-brand{display:flex;align-items:center;gap:9px;text-decoration:none;color:#fff;flex:0 0 auto}
#ql-site-nav .ql-mark{width:26px;height:26px;border-radius:7px;background:linear-gradient(135deg,#38bdf8,#818cf8);display:inline-flex;align-items:center;justify-content:center;font-weight:800;font-size:13px;color:#08111f}
#ql-site-nav .ql-brand b{display:block;font-size:12px;letter-spacing:.08em}#ql-site-nav .ql-brand small{display:block;color:#8b95a7;font-size:9px;line-height:1.2}
#ql-site-nav .ql-links{display:flex;align-items:center;gap:3px;flex:1;flex-wrap:wrap}
#ql-site-nav .ql-item{color:#93a0b4;text-decoration:none;padding:5px 9px;border-radius:6px;font-size:12px;white-space:nowrap}
#ql-site-nav .ql-item:hover{color:#fff;background:#162235;text-decoration:none}
#ql-site-nav .ql-item.on{color:#fff;background:#1d304b;box-shadow:inset 0 -2px 0 #60a5fa}
#ql-site-nav .ql-state{font-size:10px;color:#fbbf24;background:rgba(251,191,36,.09);border:1px solid rgba(251,191,36,.28);padding:3px 8px;border-radius:20px;white-space:nowrap}
body.ql-nav-on .topbar-right,body.ql-nav-on .topbar-back,body.ql-nav-on > .nav,body.ql-nav-on .nav{display:none!important}
@media(max-width:760px){#ql-site-nav .ql-in{padding:8px 12px;gap:8px}#ql-site-nav .ql-brand small{display:none}#ql-site-nav .ql-links{gap:0}#ql-site-nav .ql-item{padding:4px 6px;font-size:11px}#ql-site-nav .ql-state{display:none}}
</style>"""


def render_nav(active: str = "", prefix: str = "") -> str:
    links = []
    for it in NAV:
        href = it["href"]
        if prefix:
            href = prefix + href
        cls = "ql-item on" if it["id"] == active else "ql-item"
        links.append(f'<a class="{cls}" href="{href}" data-nav="{it["id"]}">{it["label"]}</a>')
    return (CSS + '<nav id="ql-site-nav" aria-label="全站导航"><div class="ql-in">'
            f'<a class="ql-brand" href="{prefix}index.html" aria-label="返回首页"><span class="ql-mark">Q</span><span><b>QUANTLAB</b><small>系统量化研究平台</small></span></a>'
            f'<div class="ql-links">{"".join(links)}</div><span class="ql-state">研究原型 · 当前无有效策略</span></div></nav>')


def _body_open(html: str) -> tuple[int, int] | None:
    m = re.search(r"<body\b[^>]*>", html, flags=re.I)
    return (m.start(), m.end()) if m else None


def inject_html(html: str, active: str = "") -> str:
    html = re.sub(r"<!--QL_NAV_START-->.*?<!--QL_NAV_END-->", "", html, flags=re.S)
    b = _body_open(html)
    if not b: return html
    start, end = b; tag = html[start:end]
    if "ql-nav-on" not in tag:
        if re.search(r'class\s*=\s*"', tag):
            tag = re.sub(r'class\s*=\s*"([^"]*)"', lambda m: f'class="{m.group(1)} ql-nav-on"', tag, count=1)
        elif re.search(r"class\s*=\s*'", tag):
            tag = re.sub(r"class\s*=\s*'([^']*)'", lambda m: f"class='{m.group(1)} ql-nav-on'", tag, count=1)
        else:
            tag = tag[:-1] + ' class="ql-nav-on">'
    nav = "<!--QL_NAV_START-->" + render_nav(active) + "<!--QL_NAV_END-->"
    return html[:start] + tag + nav + html[end:]


def inject_file(path: Path, active: str | None = None) -> None:
    path = Path(path); html = path.read_text(encoding="utf-8"); active = active if active is not None else ACTIVE.get(path.name, "")
    path.write_text(inject_html(html, active), encoding="utf-8", newline="\n")


def write_site_nav_js(out_dir: Path = REPORTS) -> Path:
    """Runtime fallback for future template builds (templates include site_nav.js)."""
    tpl = (CSS.replace("</style>", "</style>") + '<nav id="ql-site-nav" aria-label="全站导航"><div class="ql-in">'
           '<a class="ql-brand" href="index.html" aria-label="返回首页"><span class="ql-mark">Q</span><span><b>QUANTLAB</b><small>系统量化研究平台</small></span></a>'
           '<div class="ql-links">__LINKS__</div><span class="ql-state">研究原型 · 当前无有效策略</span></div></nav>')
    nav = json.dumps(NAV, ensure_ascii=False); act = json.dumps(ACTIVE, ensure_ascii=False)
    js = (
        "(function(){if(document.getElementById('ql-site-nav'))return;"
        "var NAV=" + nav + ",ACTIVE=" + act + ";"
        "var page=(location.pathname.split('/').pop()||'index.html');var active=ACTIVE[page]||'';"
        "var links=NAV.map(function(x){return '<a class=\"ql-item'+(x.id===active?' on':'')+'\" href=\"'+x.href+'\">'+x.label+'</a>';}).join('');"
        "var html=" + json.dumps(tpl).replace("__LINKS__", "'+links+'") + ";"
        "document.body.insertAdjacentHTML('afterbegin',html);document.body.classList.add('ql-nav-on');"
        "})();"
    )
    p = out_dir / "site_nav.js"; p.write_text(js, encoding="utf-8", newline="\n"); return p


def normalize_reports(out_dir: Path = REPORTS) -> list[str]:
    write_site_nav_js(out_dir); done = []
    for p in sorted(out_dir.glob("*.html")):
        if p.name in ("standard_preview.html",): continue
        inject_file(p, ACTIVE.get(p.name)); done.append(p.name)
    return done


def add_template_scripts() -> list[str]:
    """Add site_nav.js to templates so future builds keep the global nav."""
    changed = []
    for t in sorted(TEMPLATES.glob("*.j2")):
        if t.name == "live_common.js.j2": continue
        txt = t.read_text(encoding="utf-8")
        if "site_nav.js" not in txt:
            if "</body>" in txt: txt = txt.replace("</body>", '<script src="site_nav.js"></script>\n</body>', 1)
            else: txt += '\n<script src="site_nav.js"></script>\n'
            t.write_text(txt, encoding="utf-8"); changed.append(t.name)
    return changed


def main() -> int:
    print("normalized", normalize_reports()); print("templates", add_template_scripts()); return 0


if __name__ == "__main__":
    raise SystemExit(main())
