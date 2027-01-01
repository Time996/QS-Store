"""Visualization for composite enhancement v6: reports/composite_enhance_v6.html.

Built from the committed v6 result JSON and the v5 baseline.  Charts are inline
SVG; no new runtime dependencies.
"""
from __future__ import annotations

import json
from datetime import datetime

from jinja2 import Template

from ..core.paths import REPORTS
from .navigation import inject_file
from .v5_viz import (
    C_AMBER, C_BLUE, C_GREEN, C_MUT, C_ROSE, CYCLES,
    _bar_chart, _drawdown, _hs300_nav, _legend, _line_chart, _num, _pct, _spct,
    _yearly_from_nav,
)


def _load(name: str, default=None):
    p = REPORTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


def _nav(v) -> list[float]:
    return [1.0] + [p["nav"] for p in v["monthly_path"]]


def render() -> str:
    d6 = _load("composite_enhance_v6.json") or {}
    d5 = _load("composite_enhance_v5.json") or {}
    if not d6 or "variants" not in d6:
        raise RuntimeError("composite_enhance_v6.json missing; run python -m quantlab.pipeline.composite_enhance_v6 first")
    v6h, v6b = d6["variants"]["quarterly_high"], d6["variants"]["quarterly_balanced"]
    v5h, v5b = d5["variants"]["quarterly_high"], d5["variants"]["quarterly_balanced"]
    dates = ["2022-12-30"] + [p["date"] for p in v6h["monthly_path"]]
    h6, b6, h5, b5 = _nav(v6h), _nav(v6b), _nav(v5h), _nav(v5b)
    hs = _hs300_nav(dates)

    nav_svg = _line_chart(
        dates,
        [("v6 high", h6, C_GREEN, False), ("v6 balanced", b6, C_AMBER, False),
         ("v5 high", h5, C_BLUE, True), ("v5 balanced", b5, C_ROSE, True),
         ("HS300", hs, C_MUT, True)],
        height=350, label_ends=False, y_fmt="{:.2f}")
    dd_svg = _line_chart(
        dates,
        [("v6 high", _drawdown(h6), C_GREEN, False), ("v6 balanced", _drawdown(b6), C_AMBER, False),
         ("v5 high", _drawdown(h5), C_BLUE, True), ("v5 balanced", _drawdown(b5), C_ROSE, True)],
        height=320, label_ends=False, y_fmt="{:.1%}")

    cyc_cats = [label for _, label in CYCLES]
    cyc_notes = [str(v6h["all"]["periods"]) if c == "monthly" else str(d6["variants"][f"{c}_high"]["all"]["periods"]) for c, _ in CYCLES]
    ch5 = [d5["variants"][f"{c}_high"]["all"]["cagr"] for c, _ in CYCLES]
    ch6 = [d6["variants"][f"{c}_high"]["all"]["cagr"] for c, _ in CYCLES]
    cb5 = [d5["variants"][f"{c}_balanced"]["all"]["cagr"] for c, _ in CYCLES]
    cb6 = [d6["variants"][f"{c}_balanced"]["all"]["cagr"] for c, _ in CYCLES]
    cyc_h_svg = _bar_chart(cyc_cats, [("v5 high", ch5, C_BLUE), ("v6 high", ch6, C_GREEN)],
                           y_min=0.0, height=290, cat_notes=cyc_notes)
    cyc_b_svg = _bar_chart(cyc_cats, [("v5 balanced", cb5, C_ROSE), ("v6 balanced", cb6, C_AMBER)],
                           y_min=0.0, height=290, cat_notes=cyc_notes)

    years = [2023, 2024, 2025, 2026]
    yh5 = [v5h["yearly"].get(str(y), 0.0) for y in years]
    yh6 = [v6h["yearly"].get(str(y), 0.0) for y in years]
    yb5 = [v5b["yearly"].get(str(y), 0.0) for y in years]
    yb6 = [v6b["yearly"].get(str(y), 0.0) for y in years]
    hs_y = _yearly_from_nav(dates, hs, years)
    yh_svg = _bar_chart([str(y) for y in years],
                        [("v5 high", yh5, C_BLUE), ("v6 high", yh6, C_GREEN), ("HS300", [hs_y.get(str(y), 0) for y in years], C_MUT)],
                        height=310)
    yb_svg = _bar_chart([str(y) for y in years],
                        [("v5 balanced", yb5, C_ROSE), ("v6 balanced", yb6, C_AMBER), ("HS300", [hs_y.get(str(y), 0) for y in years], C_MUT)],
                        height=310)
    conc_svg = _bar_chart(
        ["银行Ⅱ平均", "金融合计（银行+证券+保险）"],
        [("v5 high", [v5h["concentration"]["bank_avg_weight"], v5h["concentration"]["financial_avg_weight"]], C_BLUE),
         ("v6 high", [v6h["concentration"]["bank_avg_weight"], v6h["concentration"]["financial_avg_weight"]], C_GREEN),
         ("v5 balanced", [v5b["concentration"]["bank_avg_weight"], v5b["concentration"]["financial_avg_weight"]], C_ROSE),
         ("v6 balanced", [v6b["concentration"]["bank_avg_weight"], v6b["concentration"]["financial_avg_weight"]], C_AMBER)],
        y_min=0.0, height=280, label_fmt="{:+.1f}%")

    def row5(v):
        a = v["all"]
        return {"cagr": _pct(a["cagr"]), "total": _spct(a["total"]), "sharpe": _num(a["sharpe"]),
                "mdd": _pct(v["mdd_monthly_path"]), "end": _pct(a["mdd"]),
                "ex": _spct(a["excess_hs_mean"]), "t": _num(a["excess_hs_t"]),
                "p": f"{v['boot_p_excess_hs']:.3f}" if v.get("boot_p_excess_hs") is not None else "—",
                "dsr": f"{v['dsr']:.3f}" if v.get("dsr") is not None else "—",
                "bank": _pct(v["concentration"]["bank_avg_weight"], 1),
                "fin": _pct(v["concentration"]["financial_avg_weight"], 1),
                "stress": _spct(v["cost_stress2_all"]["total"])}

    k = {"v6h": row5(v6h), "v6b": row5(v6b), "v5h": row5(v5h), "v5b": row5(v5b)}
    deltas = d6.get("comparison_to_v5", {})
    dh = _spct(deltas["quarterly_high"]["delta_cagr"], 2)
    db = _spct(deltas["quarterly_balanced"]["delta_cagr"], 2)
    hold_txt = "、".join(f"{h['code']}（{h.get('industry', '—')}，{h['weight'] * 100:.2f}%）"
                         for h in v6h.get("top_holdings_last", [])[:5])

    cycle_rows = []
    for cyc, label in CYCLES:
        a5h, a6h = d5["variants"][f"{cyc}_high"], d6["variants"][f"{cyc}_high"]
        a5b, a6b = d5["variants"][f"{cyc}_balanced"], d6["variants"][f"{cyc}_balanced"]
        cycle_rows.append({
            "cycle": label, "n": a6h["all"]["periods"],
            "h5": _pct(a5h["all"]["cagr"]), "h6": _pct(a6h["all"]["cagr"]),
            "hd": _spct(a6h["all"]["cagr"] - a5h["all"]["cagr"]),
            "h5m": _pct(a5h["mdd_monthly_path"]), "h6m": _pct(a6h["mdd_monthly_path"]),
            "hsharp": _num(a6h["all"]["sharpe"]), "ht": _num(a6h["all"]["excess_hs_t"]),
            "hp": f"{a6h['boot_p_excess_hs']:.3f}" if a6h.get("boot_p_excess_hs") is not None else "—",
            "hdsr": f"{a6h['dsr']:.3f}" if a6h.get("dsr") is not None else "—",
            "b5": _pct(a5b["all"]["cagr"]), "b6": _pct(a6b["all"]["cagr"]),
            "bd": _spct(a6b["all"]["cagr"] - a5b["all"]["cagr"]),
            "b5m": _pct(a5b["mdd_monthly_path"]), "b6m": _pct(a6b["mdd_monthly_path"]),
            "bsharp": _num(a6b["all"]["sharpe"]), "bt": _num(a6b["all"]["excess_hs_t"]),
            "bp": f"{a6b['boot_p_excess_hs']:.3f}" if a6b.get("boot_p_excess_hs") is not None else "—",
            "bdsr": f"{a6b['dsr']:.3f}" if a6b.get("dsr") is not None else "—",
        })
    yearly_rows = [{
        "year": y, "h5": _spct(yh5[i]), "h6": _spct(yh6[i]), "b5": _spct(yb5[i]),
        "b6": _spct(yb6[i]), "hs": _spct(hs_y.get(str(y), float("nan"))),
    } for i, y in enumerate(years)]
    val_rows = []
    for label, v in (("v6 high", v6h), ("v6 balanced", v6b)):
        val, post = v["val_2023"], v["posthoc_2024_2026"]
        val_rows.append({
            "label": label, "vn": val.get("periods"), "v": _pct(val.get("total", 0)), "vhs": _pct(val.get("hs300_total", 0)),
            "vx": _spct(val.get("excess_hs_mean", 0)), "vt": _num(val.get("excess_hs_t")),
            "pn": post.get("periods"), "p": _pct(post.get("total", 0)), "phs": _pct(post.get("hs300_total", 0)),
            "px": _spct(post.get("excess_hs_mean", 0)), "pt": _num(post.get("excess_hs_t")),
        })

    css = """
:root{--bg:#090d15;--card:#111827;--line:#233046;--tx:#e7ecf5;--mut:#8b95a7;--green:#34d399;--amber:#fbbf24;--rose:#fb7185;--blue:#60a5fa}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--tx);font:14px/1.65 "Segoe UI","Microsoft YaHei",sans-serif}a{color:var(--blue);text-decoration:none}a:hover{text-decoration:underline}
.wrap{max-width:1320px;margin:0 auto;padding:24px 24px 60px}.kick{font-size:11px;letter-spacing:.15em;color:var(--blue);font-weight:700}.hero h1{font-size:28px;margin:4px 0}.sub{color:var(--mut);font-size:12px}
.banner{border:1px solid rgba(251,191,36,.35);background:rgba(251,191,36,.06);color:#fde68a;border-radius:10px;padding:10px 14px;font-size:12px;margin:14px 0}.banner b{color:#fff}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:15px 17px;margin-bottom:15px}.card h2{font-size:15px;margin:0 0 8px;display:flex;gap:8px;align-items:center;flex-wrap:wrap}.tag{font-size:10px;border:1px solid var(--line);border-radius:20px;padding:2px 7px;color:var(--mut)}.small{font-size:11.5px}.mut{color:var(--mut)}.good{color:var(--green)}.bad{color:var(--rose)}.warn{color:var(--amber)}
.profiles{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:14px 0}.profile{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px}.profile.high{border-top:2px solid var(--green)}.profile.bal{border-top:2px solid var(--amber)}
.ph{display:flex;justify-content:space-between;align-items:baseline;gap:10px}.ph b{font-size:15px}.ph span{font-size:11px;color:var(--mut)}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin-top:10px}.kpi{background:#0c1422;border:1px solid var(--line);border-radius:8px;padding:8px 10px}.kpi .k{font-size:10px;color:var(--mut)}.kpi .v{font-size:19px;font-weight:700;line-height:1.25;font-variant-numeric:tabular-nums}.kpi .s{font-size:10px;color:var(--mut)}
.two{display:grid;grid-template-columns:1fr 1fr;gap:14px}.legend{display:flex;gap:12px;flex-wrap:wrap;font-size:11px;color:var(--mut);margin:2px 0 4px}.legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:4px}.chart{margin-top:4px}.chart svg{width:100%;height:auto;display:block}
.tablewrap{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:11px}th,td{padding:6px 7px;border-bottom:1px solid #1c283b;text-align:left;white-space:nowrap}th{color:var(--mut);font-weight:600;font-size:10.5px}.num{text-align:right;font-variant-numeric:tabular-nums}.list{font-size:11.5px;padding-left:18px}.list li{margin:4px 0}.footer{font-size:11px;color:var(--mut);margin-top:18px}
@media(max-width:900px){.profiles,.two{grid-template-columns:1fr}.kpis{grid-template-columns:repeat(2,1fr)}}
"""
    html = Template("""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>复合强化策略 v6：集中度增强可视化</title>
<style>{{ css }}</style></head><body><div class="wrap">
<div class="hero"><div class="kick">COMPOSITE ENHANCEMENT V6 · CONCENTRATION FOR RETURN · 2027-01-01</div><h1>复合强化策略 v6：以集中度换收益</h1><div class="sub">v5 因子引擎不变 · top250 float_mcap · top30 · high 单票≤20%/行业≤80% · balanced 单票≤10%/行业≤35% · 60 组构造网格已披露</div></div>
<div class="banner"><b>结论：</b>季度高年化档年化 <b>{{ k['v6h']['cagr'] }}</b>（v5 {{ k['v5h']['cagr'] }}，{{ dh }}），月度路径回撤 <b>{{ k['v6h']['mdd'] }}</b>；均衡增强档年化 <b>{{ k['v6b']['cagr'] }}</b>（v5 {{ k['v5b']['cagr'] }}，{{ db }}），回撤 {{ k['v6b']['mdd'] }}。<b>收益提升主要来自集中度，不是新 alpha</b>：高年化档银行平均 {{ k['v6h']['bank'] }}、金融 {{ k['v6h']['fin'] }}；DSR=0（70 trials）；无干净 OOS；不进白名单。<a href="../docs/复合强化策略_v6_集中度增强.md">完整报告</a> · <a href="composite_enhance_v5.html">v5 旧版</a> · <a href="composite_enhance_v6.json">JSON</a> · <a href="standard.html">标准台</a></div>
<div class="profiles">
 <div class="profile high"><div class="ph"><b>v6 high · 集中增强</b><span>top250 · top30 · 单票≤20% / 行业≤80%</span></div>
 <div class="kpis">
  <div class="kpi"><div class="k">年化</div><div class="v good">{{ k['v6h']['cagr'] }}</div><div class="s">v5 {{ k['v5h']['cagr'] }} · Δ {{ dh }}</div></div>
  <div class="kpi"><div class="k">累计净</div><div class="v">{{ k['v6h']['total'] }}</div><div class="s">2×成本后 {{ k['v6h']['stress'] }}</div></div>
  <div class="kpi"><div class="k">Sharpe</div><div class="v">{{ k['v6h']['sharpe'] }}</div><div class="s">v5 {{ k['v5h']['sharpe'] }}</div></div>
  <div class="kpi"><div class="k">月度路径回撤</div><div class="v bad">{{ k['v6h']['mdd'] }}</div><div class="s">v5 {{ k['v5h']['mdd'] }} · 期末 {{ k['v6h']['end'] }}</div></div>
  <div class="kpi"><div class="k">相对HS300/季</div><div class="v good">{{ k['v6h']['ex'] }}</div><div class="s">t={{ k['v6h']['t'] }} · boot p={{ k['v6h']['p'] }}</div></div>
  <div class="kpi"><div class="k">银行 / 金融</div><div class="v">{{ k['v6h']['bank'] }}<small style="font-size:12px"> / {{ k['v6h']['fin'] }}</small></div><div class="s">v5 high {{ k['v5h']['bank'] }} / {{ k['v5h']['fin'] }}</div></div>
  <div class="kpi"><div class="k">DSR</div><div class="v bad">{{ k['v6h']['dsr'] }}</div><div class="s">n_trials=70（10+60网格）</div></div>
  <div class="kpi"><div class="k">最大权重</div><div class="v">20% / 80%</div><div class="s">单票 / 行业；行业只数≤24</div></div>
 </div></div>
 <div class="profile bal"><div class="ph"><b>v6 balanced · 均衡增强</b><span>top250 · top30 · 单票≤10% / 行业≤35%</span></div>
 <div class="kpis">
  <div class="kpi"><div class="k">年化</div><div class="v warn">{{ k['v6b']['cagr'] }}</div><div class="s">v5 {{ k['v5b']['cagr'] }} · Δ {{ db }}</div></div>
  <div class="kpi"><div class="k">累计净</div><div class="v">{{ k['v6b']['total'] }}</div><div class="s">2×成本后 {{ k['v6b']['stress'] }}</div></div>
  <div class="kpi"><div class="k">Sharpe</div><div class="v">{{ k['v6b']['sharpe'] }}</div><div class="s">v5 {{ k['v5b']['sharpe'] }}</div></div>
  <div class="kpi"><div class="k">月度路径回撤</div><div class="v bad">{{ k['v6b']['mdd'] }}</div><div class="s">v5 {{ k['v5b']['mdd'] }} · 期末 {{ k['v6b']['end'] }}</div></div>
  <div class="kpi"><div class="k">相对HS300/季</div><div class="v good">{{ k['v6b']['ex'] }}</div><div class="s">t={{ k['v6b']['t'] }} · boot p={{ k['v6b']['p'] }}</div></div>
  <div class="kpi"><div class="k">银行 / 金融</div><div class="v">{{ k['v6b']['bank'] }}<small style="font-size:12px"> / {{ k['v6b']['fin'] }}</small></div><div class="s">v5 balanced {{ k['v5b']['bank'] }} / {{ k['v5b']['fin'] }}</div></div>
  <div class="kpi"><div class="k">DSR</div><div class="v bad">{{ k['v6b']['dsr'] }}</div><div class="s">n_trials=70（10+60网格）</div></div>
  <div class="kpi"><div class="k">最大权重</div><div class="v">10% / 35%</div><div class="s">单票 / 行业；行业只数≤10</div></div>
 </div></div>
</div>

<div class="card"><h2>1 · 净值路径：v6 对比 v5（季度档） <span class="tag">起点=1 · 月度路径</span></h2>
{{ l_nav|safe }}<div class="chart">{{ nav_svg|safe }}</div>
<div class="small mut">v6 high 期末 {{ k['v6h']['total'] }}，v5 high {{ k['v5h']['total'] }}；v6 balanced {{ k['v6b']['total'] }}，v5 balanced {{ k['v5b']['total'] }}。两条 v6 曲线未使用杠杆；收益增强来自 top250 股票池与更高集中度上限，因子选择、成本与调仓日期与 v5 相同。</div></div>

<div class="card"><h2>2 · 月度路径回撤：季度档 v6 比 v5 更浅，但集中度风险更集中 <span class="tag">高年化 {{ k['v6h']['mdd'] }} · 均衡 {{ k['v6b']['mdd'] }}</span></h2>
{{ l_dd|safe }}<div class="chart">{{ dd_svg|safe }}</div>
<div class="small mut">季度档：v6 high {{ k['v6h']['mdd'] }}（v5 {{ k['v5h']['mdd'] }}）、v6 balanced {{ k['v6b']['mdd'] }}（v5 {{ k['v5b']['mdd'] }}）。这是月度路径近似，不是日频 MDD；银行/金融集中会在风格反转时放大真实回撤。高年化档两年期路径回撤从 v5 的 {{ cycle_rows[4].h5m }} 变为 {{ cycle_rows[4].h6m }}，并非所有周期都改善。</div></div>

<div class="card"><h2>3 · 周期年化：v5 → v6（1M/3M/6M/12M/24M）</h2>
<div class="two">
 <div><div class="small mut">高年化档（%）；n 为期数</div>{{ l_cyc_h|safe }}<div class="chart">{{ cyc_h_svg|safe }}</div></div>
 <div><div class="small mut">均衡档（%）；n 为期数</div>{{ l_cyc_b|safe }}<div class="chart">{{ cyc_b_svg|safe }}</div></div>
</div>
<div class="tablewrap" style="margin-top:8px"><table><tr><th>周期</th><th class="num">期数</th><th class="num">high v5</th><th class="num">high v6</th><th class="num">Δ</th><th class="num">high v6 路径回撤</th><th class="num">high Sharpe</th><th class="num">high t</th><th class="num">high p</th><th class="num">high DSR</th><th class="num">bal v5</th><th class="num">bal v6</th><th class="num">Δ</th><th class="num">bal v6 路径回撤</th><th class="num">bal Sharpe</th><th class="num">bal t</th><th class="num">bal p</th><th class="num">bal DSR</th></tr>
{% for r in cycle_rows %}<tr><td><b>{{ r.cycle }}</b></td><td class="num">{{ r.n }}</td><td class="num">{{ r.h5 }}</td><td class="num good">{{ r.h6 }}</td><td class="num good">{{ r.hd }}</td><td class="num bad">{{ r.h6m }}</td><td class="num">{{ r.hsharp }}</td><td class="num">{{ r.ht }}</td><td class="num">{{ r.hp }}</td><td class="num">{{ r.hdsr }}</td><td class="num">{{ r.b5 }}</td><td class="num warn">{{ r.b6 }}</td><td class="num good">{{ r.bd }}</td><td class="num bad">{{ r.b6m }}</td><td class="num">{{ r.bsharp }}</td><td class="num">{{ r.bt }}</td><td class="num">{{ r.bp }}</td><td class="num">{{ r.bdsr }}</td></tr>{% endfor %}</table></div>
<div class="small mut" style="margin-top:6px">10 个 v6 变体全部高于对应 v5 变体；annual 仅 4 期、two_year 仅 2 期，p/DSR 仅作参考；DSR 使用 70 trials（10 变体 + 60 构造网格），不是严格多重检验校正。</div></div>

<div class="card"><h2>4 · 分年收益：v6 high 每年高于 v5；balanced 2024 基本持平 <span class="tag">季度档</span></h2>
<div class="two">
 <div><div class="small mut">高年化档 vs HS300</div>{{ l_yh|safe }}<div class="chart">{{ yh_svg|safe }}</div></div>
 <div><div class="small mut">均衡档 vs HS300</div>{{ l_yb|safe }}<div class="chart">{{ yb_svg|safe }}</div></div>
</div>
<div class="tablewrap" style="margin-top:8px"><table><tr><th>年份</th><th class="num">high v5</th><th class="num">high v6</th><th class="num">bal v5</th><th class="num">bal v6</th><th class="num">HS300</th></tr>
{% for r in yearly_rows %}<tr><td><b>{{ r.year }}</b></td><td class="num">{{ r.h5 }}</td><td class="num good">{{ r.h6 }}</td><td class="num">{{ r.b5 }}</td><td class="num warn">{{ r.b6 }}</td><td class="num mut">{{ r.hs }}</td></tr>{% endfor %}</table></div>
<div class="small mut" style="margin-top:6px">v6 high 2023 {{ yearly_rows[0].h6 }}、2024 {{ yearly_rows[1].h6 }}、2025 {{ yearly_rows[2].h6 }}、2026 {{ yearly_rows[3].h6 }}；v6 balanced 2023 {{ yearly_rows[0].b6 }}、2024 {{ yearly_rows[1].b6 }}、2025 {{ yearly_rows[2].b6 }}、2026 {{ yearly_rows[3].b6 }}。2024 仍贡献最大；2023 仅 4 季且设计受全样本影响。</div></div>

<div class="card"><h2>5 · 收益从哪里来：高年化档银行 55.5%，金融 64.9% <span class="tag">行业平均权重</span></h2>
{{ l_conc|safe }}<div class="chart">{{ conc_svg|safe }}</div>
<div class="small mut" style="margin-top:6px">v5 high 银行 {{ k['v5h']['bank'] }} / 金融 {{ k['v5h']['fin'] }}；v5 balanced {{ k['v5b']['bank'] }} / {{ k['v5b']['fin'] }}。高年化档最大单票 20%、最大行业 80%；均衡档 10%/35%。最新 2026-09-30 信号的前五持仓：{{ hold_txt }}；历史平均银行权重仍很高。</div></div>

<div class="card"><h2>6 · 验证与边界：这是集中度换收益，不是已验证 alpha</h2>
<div class="tablewrap"><table><tr><th>档位</th><th class="num">2023段期数</th><th class="num">2023段收益</th><th class="num">HS300</th><th class="num">相对HS/期</th><th class="num">2023段 t</th><th class="num">2024–26期数</th><th class="num">后验收益</th><th class="num">HS300</th><th class="num">相对HS/期</th><th class="num">后验 t</th></tr>
{% for r in val_rows %}<tr><td><b>{{ r.label }}</b></td><td class="num">{{ r.vn }}</td><td class="num">{{ r.v }}</td><td class="num mut">{{ r.vhs }}</td><td class="num good">{{ r.vx }}</td><td class="num">{{ r.vt }}</td><td class="num">{{ r.pn }}</td><td class="num">{{ r.p }}</td><td class="num mut">{{ r.phs }}</td><td class="num good">{{ r.px }}</td><td class="num">{{ r.pt }}</td></tr>{% endfor %}</table></div>
<ul class="list" style="margin-top:10px">
<li><b>构造网格：</b>探索了 60 个组合（universe 100/150/200/250/300 × 持仓 30/40/50 × 4 档 caps），另做了邻域与因子选择频率测试。u250/20-80 与 u250/10-35 是预先选定的中段构造，<b>不是网格最高点</b>（修正后 u220/25-90 季度高年化约 26.29%）；收益提升在 universe 200–300、caps 15/70–25/90 区间普遍存在，但仍有明显样本内选择偏差。</li>
<li><b>不显著：</b>季度档 DSR（n_trials=70）为 0；高年化季度 t={{ k['v6h']['t'] }}、boot p={{ k['v6h']['p'] }}；均衡 t={{ k['v6b']['t'] }}、boot p={{ k['v6b']['p'] }}；但只有 16 个季度、2024 主导、没有干净 OOS。annual 档 DSR {{ cycle_rows[3].hdsr }}/{{ cycle_rows[3].bdsr }} 仅有 4 个点，不能当显著。</li>
<li><b>因子引擎未变：</b>与 v5 相同——2022/2023 各选 4 个因子且全部 q≤0.10；2024/2025 无因子通过 q≤0.10，fallback 6 个（q 0.265–0.880）；2025 ocf_to_eps 符号翻负。收益改善来自构造，不是选股因子变强。</li>
<li><b>口径边界：</b>top250 float_mcap 是代理不是官方 HS300 成分；静态最新行业含全样本信息；按信号日收盘（非严格 T+1）；持有期与月度路径为日 fwd_1 复利的精确区间总收益（总收益含分红/拆股调整；旧月末 fwd_20 连乘口径已作废）；HS300 月末收盘（价格指数）；无涨跌停/停牌/冲击/容量；换手/成本按目标权重、未计漂移和期末清仓；修正后缺失为 0；月度路径回撤非日频。G/H/C/D 缺口未编造；白名单为空，不进生产。</li>
</ul>
<div class="small" style="margin-top:8px"><a href="../docs/复合强化策略_v6_集中度增强.md">完整报告：构造网格、选型规则、失效条件</a> · <a href="rebalance.html">调仓可视化</a> · <a href="../docs/复合强化策略_部分调仓与缓冲带.md">部分调仓/缓冲带研究</a> · <a href="composite_enhance_v5.html">v5 可视化</a> · <a href="composite_enhance_v6.json">JSON</a> · <a href="composite_enhance_v6_selections.csv">selections</a> · <a href="composite_enhance_v6_trades.csv">trades</a></div></div>

<div class="footer">数据：reports/composite_enhance_v6.json、reports/composite_enhance_v5.json、HS300 月末收盘；生成 {{ now }}。图示为研究重放，高年化档收益主要来自银行/金融价值低波周期暴露与集中度；不是广泛 alpha，不构成投资建议。</div>
</div></body></html>""").render(
        css=css, now=datetime.now().strftime("%Y-%m-%d %H:%M"), k=k, dh=dh, db=db, hold_txt=hold_txt,
        cycle_rows=cycle_rows, yearly_rows=yearly_rows, val_rows=val_rows,
        nav_svg=nav_svg, dd_svg=dd_svg, cyc_h_svg=cyc_h_svg, cyc_b_svg=cyc_b_svg,
        yh_svg=yh_svg, yb_svg=yb_svg, conc_svg=conc_svg,
        l_nav=_legend([("v6 high", C_GREEN), ("v6 balanced", C_AMBER), ("v5 high", C_BLUE), ("v5 balanced", C_ROSE), ("HS300", C_MUT)]),
        l_dd=_legend([("v6 high", C_GREEN), ("v6 balanced", C_AMBER), ("v5 high", C_BLUE), ("v5 balanced", C_ROSE)]),
        l_cyc_h=_legend([("v5 high", C_BLUE), ("v6 high", C_GREEN)]),
        l_cyc_b=_legend([("v5 balanced", C_ROSE), ("v6 balanced", C_AMBER)]),
        l_yh=_legend([("v5 high", C_BLUE), ("v6 high", C_GREEN), ("HS300", C_MUT)]),
        l_yb=_legend([("v5 balanced", C_ROSE), ("v6 balanced", C_AMBER), ("HS300", C_MUT)]),
        l_conc=_legend([("v5 high", C_BLUE), ("v6 high", C_GREEN), ("v5 balanced", C_ROSE), ("v6 balanced", C_AMBER)]),
    )
    out = REPORTS / "composite_enhance_v6.html"
    out.write_text(html, encoding="utf-8", newline="\n")
    inject_file(out, "v6")
    return str(out)


def main() -> int:
    print("saved", render())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
