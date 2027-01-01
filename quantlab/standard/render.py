"""Render the canonical Standard Research Console (reports/standard.html)."""
from __future__ import annotations

import json
from datetime import datetime

import pandas as pd
from jinja2 import Template

from ..core.paths import LAKE, REPORTS


def _load(name, default=None):
    p = REPORTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


def _curve_svg(trades: pd.DataFrame) -> str:
    if trades is None or len(trades) == 0: return ""
    d = trades.copy(); d["nav"] = (1 + d.net.fillna(0)).cumprod(); d["hs_nav"] = (1 + d.hs300.fillna(0)).cumprod()
    lo = min(d.nav.min(), d.hs_nav.min()); hi = max(d.nav.max(), d.hs_nav.max()); W, H, pad = 900, 220, 28
    def pts(col):
        return " ".join(f"{pad + i*(W-2*pad)/max(1,len(d)-1):.1f},{H-pad-(v-lo)/(hi-lo+1e-9)*(H-2*pad):.1f}" for i, v in enumerate(d[col]))
    ticks = "".join(f'<text x="{pad}" y="{H-pad-((v-lo)/(hi-lo+1e-9))*(H-2*pad)+4:.0f}" fill="#8b95a7" font-size="10">{v:.2f}</text>' for v in [lo, (lo+hi)/2, hi])
    return f'<svg viewBox="0 0 {W} {H}" width="100%" height="220" role="img" aria-label="walk-forward nav"><line x1="{pad}" y1="{H-pad}" x2="{W-pad}" y2="{H-pad}" stroke="#2a3140"/>{ticks}<polyline fill="none" stroke="#f472b6" stroke-width="2" points="{pts("nav")}"/><polyline fill="none" stroke="#8b95a7" stroke-width="1.5" stroke-dasharray="4 3" points="{pts("hs_nav")}"/></svg>'


def render() -> str:
    reg = _load("../data_lake/factors/FACTOR_REGISTRY.json") or {}
    wl = _load("../data_lake/factors/factor_whitelist.json") or {}
    dq = _load("data_quality_gate.json") or {}
    demo = _load("risk_optimizer_demo.json") or {}
    wf = _load("walkforward_linear_riskopt_v1.json") or {}
    v4 = _load("composite_enhance_v4.json") or {}
    v5 = _load("composite_enhance_v5.json") or {}
    v6 = _load("composite_enhance_v6.json") or {}
    fe = _load("factor_eval_example.json") or []
    fe2 = _load("factor_eval_ttmfix_example.json") or []
    inv = _load("stack_inventory.json") or {}
    trades_path = REPORTS / "walkforward_linear_riskopt_trades.csv"
    trades = pd.read_csv(trades_path) if trades_path.exists() else None
    factors = []
    seen = set()
    for r in (fe if isinstance(fe, list) else [fe]) + (fe2 if isinstance(fe2, list) else [fe2]):
        if r and r.get("factor") not in seen:
            seen.add(r.get("factor")); factors.append(r)
    val = wf.get("val_2023", {}); post = wf.get("posthoc_2024_2026", {}); allr = wf.get("all_2023_2026", {})
    opt = demo.get("optimized", {}); init = demo.get("initial", {})
    topw = list((demo.get("weights") or {}).items())[:10]
    html = Template("""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>量化标准研究台 · Standard Research Console</title>
<style>
:root{--bg:#0b0f17;--card:#121927;--line:#243044;--tx:#e7ecf5;--mut:#8b95a7;--rose:#fb7185;--green:#34d399;--amber:#fbbf24;--blue:#60a5fa}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--tx);font:14px/1.6 "Segoe UI","Microsoft YaHei",sans-serif}a{color:var(--blue);text-decoration:none}a:hover{text-decoration:underline}
.wrap{max-width:1220px;margin:0 auto;padding:26px 22px 60px}.top{display:flex;justify-content:space-between;align-items:flex-end;gap:16px;flex-wrap:wrap;border-bottom:1px solid var(--line);padding-bottom:16px;margin-bottom:20px}
h1{font-size:24px;margin:0}.sub{color:var(--mut);font-size:12px;margin-top:4px}.nav a{margin-left:14px;font-size:12px;color:var(--mut)}.nav a.on{color:var(--blue)}
.banner{border:1px solid rgba(251,113,133,.45);background:rgba(251,113,133,.07);border-radius:10px;padding:12px 14px;margin-bottom:18px;font-size:12px;color:#fecdd3}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin-bottom:18px}.kpi{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px}.kpi .k{font-size:11px;color:var(--mut)}.kpi .v{font-size:21px;font-weight:700;margin-top:2px}.kpi .s{font-size:10px;color:var(--mut);margin-top:2px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px 18px;margin-bottom:16px}.card h2{font-size:15px;margin:0 0 10px;display:flex;align-items:center;gap:8px}.tag{font-size:10px;border:1px solid var(--line);border-radius:20px;padding:2px 8px;color:var(--mut)}
table{border-collapse:collapse;width:100%;font-size:12px}th,td{padding:7px 8px;border-bottom:1px solid var(--line);text-align:right}th:first-child,td:first-child{text-align:left}th{color:var(--mut);font-weight:600}tr:hover td{background:#172234}
.good{color:var(--green)}.bad{color:var(--rose)}.warn{color:var(--amber)}.mut{color:var(--mut)}.small{font-size:11px;color:var(--mut)}.two{display:grid;grid-template-columns:1fr 1fr;gap:16px}@media(max-width:800px){.two{grid-template-columns:1fr}}
.chips span{display:inline-block;border:1px solid var(--line);border-radius:6px;padding:2px 7px;margin:2px 4px 2px 0;font-size:11px;color:var(--mut)}ul{margin:6px 0 0 18px;padding:0}li{margin:3px 0}
</style></head><body><div class="wrap">
<div class="top"><div><h1>量化标准研究台</h1><div class="sub">Standard Research Console · canonical stack · 仅研究，不构成投资建议</div></div><div class="nav"><a href="dashboard.html">← 主仪表盘</a><a href="library.html">旧因子库</a><a class="on" href="standard.html">标准研究台</a></div></div>
<div class="banner">审计状态：v3 因 <b>Alpha183 全样本前视</b>作废；v2 旧 +86.59% 因 <b>fullA_v1 TTM 前视</b>（Q1–Q3 用当年年报）作废。当前数据为 <b>fullA_v2</b>（2027-01-01 严格公告日重建）；尚无已验证策略。2024–2026 已被反复观察，不可当干净 OOS。2027-01-01 已有 <b>v4 分层基准 / v5 多周期 / v6 集中度增强</b>；<b>同日修正多周期收益口径：旧版把月末 fwd_20 连乘当持有期收益，高估了多周期结果；旧 v6 high 季度 31.10% 作废。修正后 v6 high 季度年化 {{ '%.2f'|format(v6.variants.quarterly_high.all.cagr*100) }}%，银行平均 55.5%、金融 64.9%，DSR=0，收益仍主要来自集中度而非新 alpha</b>，见下方第 5 节；均为<b>研究候选、不进白名单</b>。</div>
<div class="grid">
<div class="kpi"><div class="k">DATA VERSION</div><div class="v">fullA_v2</div><div class="s">TTM fixed · 2019–2026</div></div>
<div class="kpi"><div class="k">数据质量门禁</div><div class="v {{ 'good' if dq.get('ok') else 'bad' }}">{{ 'PASS' if dq.get('ok') else 'FAIL' }}</div><div class="s">TTM / 覆盖断崖 / float_mcap</div></div>
<div class="kpi"><div class="k">因子注册表</div><div class="v">{{ reg.get('factor_count','—') }}</div><div class="s">banned {{ reg.status_counts.banned if reg.status_counts else '—' }} · whitelist {{ wl.get('active',[])|length }}</div></div>
<div class="kpi"><div class="k">全栈 inventory</div><div class="v">{{ inv.get('file_count','—') }}</div><div class="s">{{ inv.get('total_lines','—') }} lines</div></div>
<div class="kpi"><div class="k">Walk-forward</div><div class="v bad">{{ '%.2f'|format((allr.total_net or 0)*100) }}%</div><div class="s">2023–2026 · 求解成功 {{ '%.0f'|format((wf.solver_success_rate or 0)*100) }}%</div></div>
<div class="kpi"><div class="k">当前有效策略</div><div class="v warn">无</div><div class="s">只有基线/试点；需新 OOS</div></div>
</div>

<div class="card"><h2>1 · 数据质量门禁 <span class="tag">{{ dq.get('panel','') }}</span></h2>
<div class="two"><div><table><tr><th>因子覆盖</th><th>median</th><th>min</th><th>min/median</th><th>状态</th></tr>
{% for k,v in (dq.get('checks') or {}).items() if k != 'float_mcap' %}<tr><td>{{k}}</td><td>{{ '%.0f'|format(v.median) }}</td><td>{{ '%.0f'|format(v.min) }}</td><td>{{ '%.3f'|format(v.min_ratio) }}</td><td class="{{ 'good' if v.ok else 'bad' }}">{{ 'OK' if v.ok else 'CLIFF' }}</td></tr>{% endfor %}
</table><div class="small" style="margin-top:8px">fullA_v1 TTM：Q1–Q3 用当年年报（未来）→ 覆盖断崖；fullA_v2 已用上年年报修复。</div></div>
<div><div class="small">flags</div><div class="{{ 'good' if not dq.get('flags') else 'bad' }}">{{ dq.get('flags') or ['无'] }}</div><div class="small" style="margin-top:8px">float_mcap：{{ (dq.get('checks',{}).get('float_mcap') or {}).get('rows','—') }} 行（volume/turn反推）</div></div></div></div>

<div class="card"><h2>2 · 规范因子评价（fullA_v2，全样本，非OOS） <span class="tag">factor_eval</span></h2>
<table><tr><th>因子</th><th>期数</th><th>IC均值</th><th>ICIR</th><th>NW t</th><th>多空均值</th><th>多空t</th><th>top decile换手</th></tr>
{% for f in factors %}<tr><td>{{f.factor}} <span class="tag">行业中性</span></td><td>{{f.n_periods}}</td><td>{{ '%+.4f'|format(f.ic_mean) }}</td><td>{{ '%+.2f'|format(f.icir) }}</td><td>{{ '%+.2f'|format(f.newey_west_t) }}</td><td>{{ '%+.2f'|format((f.long_short_mean or 0)*100) }}%</td><td>{{ '%+.2f'|format(f.long_short_t) }}</td><td>{{ '%.1f'|format((f.top_decile_turnover or 0)*100) }}%</td></tr>{% endfor %}
</table><div class="small" style="margin-top:6px">EP旧IC +0.0335/NW2.95（fullA_v1 TTM污染）→ 修正后 +0.0175/NW1.55；ROE −0.01235/NW−1.13。全样本评价，不代表OOS。</div></div>

<div class="card"><h2>3 · 风险模型 + 约束优化 dry-run <span class="tag">2026-10-30 · fullA_v2 · 非回测</span></h2>
<div class="two"><div><table><tr><th>指标</th><th>初始 top30 等权</th><th>优化后</th></tr>
<tr><td>预期alpha/月</td><td>{{ '%.3f'|format((init.expected_alpha_monthly or 0)*100) }}%</td><td class="good">{{ '%.3f'|format((opt.expected_alpha_monthly or 0)*100) }}%</td></tr>
<tr><td>年化波动</td><td>{{ '%.2f'|format((init.expected_vol_annual or 0)*100) }}%</td><td>{{ '%.2f'|format((opt.expected_vol_annual or 0)*100) }}%</td></tr>
<tr><td>单边换手</td><td>0</td><td>{{ '%.2f'|format((opt.one_way_turnover or 0)*100) }}%</td></tr>
<tr><td>持仓数 / 最大单票 / 最大行业</td><td>30 / — / —</td><td>{{ opt.n_holdings }} / {{ '%.1f'|format((opt.max_holding_weight or 0)*100) }}% / {{ '%.1f'|format((opt.max_industry_weight or 0)*100) }}%</td></tr>
<tr><td>SLSQP</td><td>—</td><td class="good">{{ '成功' if opt.success else '失败' }}</td></tr></table></div>
<div><div class="small">Top weights（示例）</div><table>{% for code,w in topw %}<tr><td>{{code}}</td><td>{{ '%.2f'|format(w*100) }}%</td></tr>{% endfor %}</table></div></div>
<div class="small" style="margin-top:8px">Barra-lite：6风格（size=log float_mcap）+ 128行业；36月历史；静态行业/无beta仍是代理。单日 dry-run，不是业绩。</div></div>

<div class="card"><h2>4 · 端到端 walk-forward 线性 alpha 重放 <span class="tag">仍失败 · 2024–2026已污染</span></h2>
<div class="two"><div><svg viewBox="0 0 900 220" width="100%" height="220">{{ _curve_svg(trades)|safe }}</svg><div class="small">粉：策略净值；灰虚线：HS300。<br>
<span style="color:var(--rose)">策略净值</span> vs <span class="mut">HS300</span>；此为 post-hoc 重放，不是OOS。</div></div>
<div><table><tr><th>期间</th><th>策略净</th><th>HS300</th><th>IR</th><th>MDD</th></tr>
<tr><td>2023验证</td><td>{{ '%.2f'|format((val.total_net or 0)*100) }}%</td><td>{{ '%.2f'|format((val.total_hs or 0)*100) }}%</td><td>{{ '%.2f'|format(val.ir_hs or 0) }}</td><td>{{ '%.2f'|format((val.mdd or 0)*100) }}%</td></tr>
<tr><td>2024–2026</td><td>{{ '%.2f'|format((post.total_net or 0)*100) }}%</td><td>{{ '%.2f'|format((post.total_hs or 0)*100) }}%</td><td>{{ '%.2f'|format(post.ir_hs or 0) }}</td><td>{{ '%.2f'|format((post.mdd or 0)*100) }}%</td></tr>
<tr><td>全部</td><td class="bad">{{ '%.2f'|format((allr.total_net or 0)*100) }}%</td><td>{{ '%.2f'|format((allr.total_hs or 0)*100) }}%</td><td>{{ '%.2f'|format(allr.ir_hs or 0) }}</td><td>{{ '%.2f'|format((allr.mdd or 0)*100) }}%</td></tr>
</table><div class="small" style="margin-top:6px">SLSQP成功率 {{ '%.0f'|format((wf.solver_success_rate or 0)*100) }}%；EW top30 gross {{ '%.2f'|format((wf.ew_top30_gross.total_net_gross or 0)*100) }}%；换手 {{ '%.1f'|format((allr.avg_turnover or 0)*100) }}%；成本 {{ '%.2f'|format((allr.total_cost or 0)*100) }}%。</div></div></div>
<div class="small" style="margin-top:8px">结论：流程跑通、优化器100%收敛，但 alpha 弱/风险代理/执行简化 → 策略失败；不构成有效策略，不能引用为业绩。</div></div>

{% if v6 %}<div class="card"><h2>5 · 复合强化策略 v6：集中度增强（v5→v6） <span class="tag">研究候选 · 高集中度 · 非白名单</span></h2>
<div class="small"><b>2027-01-01：</b>因子引擎与 v5 完全相同（value+low_risk、每族最多 3 个 FDR 因子、年度重选、同一成本与调仓日），只改构造：股票池 top300→<b>top250</b>、high 单票/行业 10/50→<b>20/80</b>、balanced 5/20→<b>10/35</b>。60 组构造网格已披露；u250/20-80 与 u250/10-35 是平台中值，不是网格最高点。报告：<a href="../docs/复合强化策略_v6_集中度增强.md">复合强化策略 v6</a>（<a href="composite_enhance_v6.html"><b>可视化</b></a> · <a href="composite_enhance_v6.json">JSON</a> · <a href="composite_enhance_v6_trades.csv">trades</a> · <a href="composite_enhance_v6_selections.csv">selections</a>）。</div>
<table style="margin-top:8px"><tr><th>周期 / 档位</th><th class="num">期数</th><th class="num">累计净</th><th class="num">年化</th><th class="num">Sharpe</th><th class="num">月度路径回撤</th><th class="num">v5 年化</th><th class="num">Δ年化</th><th class="num">银行/金融</th><th class="num">DSR</th></tr>
{% for name,v in v6.variants.items() %}{% set a=v.get('all',{}) %}{% set cmp=v6.comparison_to_v5.get(name,{}) %}<tr><td><b>{{name}}</b></td><td class="num">{{a.get('periods','—')}}</td><td class="num">{{ '%.2f'|format((a.get('total') or 0)*100) }}%</td><td class="num">{{ '%.2f'|format((a.get('cagr') or 0)*100) }}%</td><td class="num">{{ '%.2f'|format(a.get('sharpe') or 0) }}</td><td class="num">{{ '%.2f'|format((v.get('mdd_monthly_path') or 0)*100) }}%</td><td class="num">{{ '%.2f'|format((cmp.get('v5_cagr') or 0)*100) }}%</td><td class="num">{{ '%+.2f'|format((cmp.get('delta_cagr') or 0)*100) }}%</td><td class="num">{{ '%.1f'|format((v.get('concentration',{}).get('bank_avg_weight') or 0)*100) }}/{{ '%.1f'|format((v.get('concentration',{}).get('financial_avg_weight') or 0)*100) }}%</td><td class="num">{{ '%.3f'|format(v.get('dsr')) if v.get('dsr') is not none else '—' }}</td></tr>{% endfor %}</table>
{% set qh = v6.variants.quarterly_high %}{% set qb = v6.variants.quarterly_balanced %}{% set cmph = v6.comparison_to_v5.quarterly_high %}{% set cmpb = v6.comparison_to_v5.quarterly_balanced %}
<div class="small" style="margin-top:6px"><b>2027-01-01 口径修正：</b>持有期与月度路径改为日 fwd_1 复利的精确区间总收益，旧 fwd_20 连乘的 31.10% 已作废。<b>季度高年化档 quarterly_high：</b>累计 +{{ '%.2f'|format((qh.all.total or 0)*100) }}%、年化 {{ '%.2f'|format((qh.all.cagr or 0)*100) }}%、Sharpe {{ '%.2f'|format(qh.all.sharpe or 0) }}、月度路径回撤 {{ '%.2f'|format((qh.mdd_monthly_path or 0)*100) }}%（期末 {{ '%.2f'|format((qh.all.mdd or 0)*100) }}%）；v5 同类 {{ '%.2f'|format((cmph.v5_cagr or 0)*100) }}%/{{ '%.2f'|format((v5.variants.quarterly_high.mdd_monthly_path or 0)*100) }}%，Δ{{ '%+.2f'|format((cmph.delta_cagr or 0)*100) }}pp；相对 HS300 季均 +{{ '%.2f'|format((qh.all.excess_hs_mean or 0)*100) }}%（t={{ '%.2f'|format(qh.all.excess_hs_t or 0) }}，boot p={{ '%.3f'|format(qh.boot_p_excess_hs) }}），相对池 +{{ '%.2f'|format((qh.all.excess_pool_mean or 0)*100) }}%（t={{ '%.2f'|format(qh.all.excess_pool_t or 0) }}）；2023 +{{ '%.2f'|format((qh.yearly['2023'] or 0)*100) }}%、2024 +{{ '%.2f'|format((qh.yearly['2024'] or 0)*100) }}%、2025 +{{ '%.2f'|format((qh.yearly['2025'] or 0)*100) }}%、2026 +{{ '%.2f'|format((qh.yearly['2026'] or 0)*100) }}%；2×成本累计 +{{ '%.2f'|format((qh.cost_stress2_all.total or 0)*100) }}%。<b>均衡增强档 quarterly_balanced：</b>年化 {{ '%.2f'|format((qb.all.cagr or 0)*100) }}%（v5 {{ '%.2f'|format((cmpb.v5_cagr or 0)*100) }}%，Δ{{ '%+.2f'|format((cmpb.delta_cagr or 0)*100) }}pp）、月度路径回撤 {{ '%.2f'|format((qb.mdd_monthly_path or 0)*100) }}%（v5 {{ '%.2f'|format((v5.variants.quarterly_balanced.mdd_monthly_path or 0)*100) }}%）；2×成本累计 +{{ '%.2f'|format((qb.cost_stress2_all.total or 0)*100) }}%。<b>这是以集中度换收益，不是新 alpha：</b>高年化档银行平均 {{ '%.1f'|format((qh.concentration.bank_avg_weight or 0)*100) }}%、金融 {{ '%.1f'|format((qh.concentration.financial_avg_weight or 0)*100) }}%，最大单票 20%/行业 80%；修正后构造网格最高约 26.29%（u220/25-90），v6 未取最高点；DSR=0（70 trials）；2024 主导、2023 仅 4 季且设计受全样本影响；无干净 OOS；不进白名单。</div></div>{% endif %}

{% if v5 %}<div class="card"><h2>6 · 复合强化策略 v5：多周期高年化（价值+低波核心） <span class="tag">研究候选 · 高集中度 · 非白名单</span></h2>
<div class="small"><b>2027-01-01 修订：</b>与 v4 共享的三处错误（FDR 优先级、BH q 映射、前向收益过滤）已修复；初版 27.23% 等数字作废。改用 <b>value+low_risk</b> 两族（每族最多 3 个通过 FDR 的因子、原始 IC、不做行业中性；每期实际 4–6 个）、年度选因子、top300 float_mcap 大盘代理、top30 市值加权；两档集中度：<b>high</b> 单票≤10%/行业≤50%/每行业≤15 只，<b>balanced</b> 单票≤5%/行业≤20%/每行业≤6 只；覆盖 <b>1M/3M/6M/12M/24M</b> 五个持有周期。<a href="composite_enhance_v5.html"><b>打开可视化（净值/回撤/周期矩阵）</b></a> · 报告：<a href="../docs/复合强化策略_v5_多周期与高年化.md">复合强化策略 v5</a>（<a href="composite_enhance_v5.json">JSON</a> · <a href="composite_enhance_v5_trades.csv">trades</a> · <a href="composite_enhance_v5_selections.csv">selections</a> · <a href="factors.html">因子页</a>）。</div>
<table style="margin-top:8px"><tr><th>周期 / 档位</th><th class="num">期数</th><th class="num">累计净</th><th class="num">年化</th><th class="num">Sharpe</th><th class="num">月度路径回撤</th><th class="num">期末回撤</th><th class="num">相对HS300/期</th><th class="num">重抽p HS</th><th class="num">DSR</th><th class="num">2×成本累计</th></tr>
{% for name,v in v5.variants.items() %}{% set a=v.get('all',{}) %}{% set mp = v.get('mdd_monthly_path') %}<tr><td><b>{{name}}</b></td><td class="num">{{a.get('periods','—')}}</td><td class="num">{{ '%.2f'|format((a.get('total') or 0)*100) }}%</td><td class="num">{{ '%.2f'|format((a.get('cagr') or 0)*100) }}%</td><td class="num">{{ '%.2f'|format(a.get('sharpe') or 0) }}</td><td class="num">{{ '%.2f'|format(mp*100) if mp is not none else '—' }}%</td><td class="num">{{ '%.2f'|format((a.get('mdd') or 0)*100) }}%</td><td class="num">{{ '%.2f'|format((a.get('excess_hs_mean') or 0)*100) }}%</td><td class="num">{{ '%.3f'|format(v.get('boot_p_excess_hs')) if v.get('boot_p_excess_hs') is not none else '—' }}</td><td class="num">{{ '%.3f'|format(v.get('dsr')) if v.get('dsr') is not none else '—' }}</td><td class="num">{{ '%.2f'|format((v.get('cost_stress2_all',{}).get('total') or 0)*100) }}%</td></tr>{% endfor %}</table>
{% set v5h = v5.variants.quarterly_high %}{% set v5b = v5.variants.quarterly_balanced %}
<div class="small" style="margin-top:6px"><b>2027-01-01 口径修正：</b>持有期与月度路径改为日 fwd_1 复利的精确区间总收益，旧版月末 fwd_20 连乘的 24.75% 已作废。<b>高年化候选 quarterly_high：</b>2023Q1–2026Q4 累计 <b>+{{ '%.2f'|format((v5h.all.total or 0)*100) }}%</b>、年化 <b>{{ '%.2f'|format((v5h.all.cagr or 0)*100) }}%</b>、Sharpe <b>{{ '%.2f'|format(v5h.all.sharpe or 0) }}</b>、月度路径回撤 <b>{{ '%.2f'|format((v5h.mdd_monthly_path or 0)*100) }}%</b>（期末回撤 {{ '%.2f'|format((v5h.all.mdd or 0)*100) }}%）；HS300 +{{ '%.2f'|format((v5h.all.hs300_total or 0)*100) }}%、同池 top300 等权 +{{ '%.2f'|format((v5h.all.pool_total or 0)*100) }}%；相对 HS300 季均 +{{ '%.2f'|format((v5h.all.excess_hs_mean or 0)*100) }}%（t={{ '%.2f'|format(v5h.all.excess_hs_t or 0) }}，block boot p={{ '%.3f'|format(v5h.boot_p_excess_hs) }}），相对池 +{{ '%.2f'|format((v5h.all.excess_pool_mean or 0)*100) }}%（t={{ '%.2f'|format(v5h.all.excess_pool_t or 0) }}）；2×成本 +{{ '%.2f'|format((v5h.cost_stress2_all.total or 0)*100) }}%。balanced：年化 <b>{{ '%.2f'|format((v5b.all.cagr or 0)*100) }}%</b>、月度路径回撤 <b>{{ '%.2f'|format((v5b.mdd_monthly_path or 0)*100) }}%</b>（期末 {{ '%.2f'|format((v5b.all.mdd or 0)*100) }}%）、重抽 p={{ '%.3f'|format(v5b.boot_p_excess_hs) }}。分年（high）：2023 +{{ '%.2f'|format((v5h.yearly['2023'] or 0)*100) }}%、2024 +{{ '%.2f'|format((v5h.yearly['2024'] or 0)*100) }}%、2025 +{{ '%.2f'|format((v5h.yearly['2025'] or 0)*100) }}%、2026 +{{ '%.2f'|format((v5h.yearly['2026'] or 0)*100) }}%。<b>代价与边界：</b>银行平均 {{ '%.1f'|format((v5h.concentration.bank_avg_weight or 0)*100) }}%（high）/{{ '%.1f'|format((v5b.concentration.bank_avg_weight or 0)*100) }}%（balanced），金融 {{ '%.1f'|format((v5h.concentration.financial_avg_weight or 0)*100) }}%/{{ '%.1f'|format((v5b.concentration.financial_avg_weight or 0)*100) }}%；修正后高年化与均衡年化仅差 {{ '%.2f'|format(((v5h.all.cagr or 0)-(v5b.all.cagr or 0))*100) }}pp、且高年化回撤更大，集中度没有带来有意义的补偿；2024 贡献最大（high +{{ '%.2f'|format((v5h.yearly['2024'] or 0)*100) }}%）；2023 段仅 4 季且设计受全样本影响；2024–2026 是后验，无干净 OOS；DSR {{ '%.3f'|format(v5h.dsr) if v5h.dsr is not none else '—' }}/{{ '%.3f'|format(v5b.dsr) if v5b.dsr is not none else '—' }}；2022/2023 各选 4 个因子且全部 q≤0.10，2024、2025 因子选择为 BH-FDR fallback（q 0.265–0.880）；短于 1 个月仅有弱周/双周傅里叶峰且不显著；执行按信号日收盘（精确区间总收益，非严格 T+1），修正后缺失为 0。白名单 active 仍=0，不进生产。</div></div>{% endif %}

{% if v4 %}<div class="card"><h2>7 · 复合强化策略 v4（2027-01-01 修订后基准）：整体感知 · 层次感知 · 年度/季度变化 <span class="tag">研究候选 · 非白名单</span></h2>
<div class="small"><b>2027-01-01 修订：</b>FDR 优先级、BH q 映射、持有期前向收益过滤三处错误已修复，旧 +32.52%/7.29% 等数字作废；同日修正多周期收益口径后，v4 数字再次下调，以下为修正后结果。<b>L1</b> 市场状态（HS300趋势+全A breadth20）→ <b>L2</b> 五大家族候选、每族最多一个通过 FDR 的最优因子（实际每期 2–5 个，hybrid 3–5 个）、状态条件化 → <b>L3</b> top300 float_mcap 大盘代理池、top50、市值加权、单票≤5%、行业≤20%、每行业≤10 只 → <b>L4</b> 7.5/12.5bp+2×成本压力（信号日收盘，精确区间总收益，非严格 T+1）→ <b>L5</b> 2023 段/2024–2026 后验/6 变体 trial/区块重抽。G/H/C/D 数据缺口明确不编造信号。详见 <a href="../docs/复合强化策略_v4_系统重建.md">复合强化策略 v4</a>（<a href="composite_enhance_v4.json">JSON</a> · <a href="composite_enhance_v4_trades.csv">trades</a> · <a href="composite_enhance_v4_selections.csv">selections</a> · <a href="factors.html">因子页</a>）。</div>
<table style="margin-top:8px"><tr><th>模式</th><th class="num">期数</th><th class="num">累计净</th><th class="num">年化</th><th class="num">Sharpe</th><th class="num">期末回撤</th><th class="num">相对HS300/期</th><th class="num">相对池/期</th><th class="num">重抽p HS</th><th class="num">2×成本累计</th></tr>
{% for name,v in v4.variants.items() %}{% set a=v.get('all',{}) %}<tr><td><b>{{name}}</b></td><td class="num">{{a.get('periods','—')}}</td><td class="num">{{ '%.2f'|format((a.get('total') or 0)*100) }}%</td><td class="num">{{ '%.2f'|format((a.get('cagr') or 0)*100) }}%</td><td class="num">{{ '%.2f'|format(a.get('sharpe') or 0) }}</td><td class="num">{{ '%.2f'|format((a.get('mdd') or 0)*100) }}%</td><td class="num">{{ '%.2f'|format((a.get('excess_hs_mean') or 0)*100) }}%</td><td class="num">{{ '%.2f'|format((a.get('excess_pool_mean') or 0)*100) }}%</td><td class="num">{{ '%.3f'|format(v.get('boot_p_excess_hs')) if v.get('boot_p_excess_hs') is not none else '—' }}</td><td class="num">{{ '%.2f'|format((v.get('cost_stress2_all',{}).get('total') or 0)*100) }}%</td></tr>{% endfor %}</table>
<div class="small" style="margin-top:6px"><b>修正后样本内最好：</b>quarterly/base：2023Q1–2026Q4 累计 +21.83%、年化 5.06%、Sharpe 0.39、期末回撤 −6.15%；相对 HS300 季均 +0.85%（t=0.50，block boot p=0.607），相对池 +0.76%（t=0.42）。原设计主候选 annual_update_quarterly/base：累计 +14.50%、年化 3.44%、期末回撤 −9.10%、相对 HS300 季均 +0.43%（t=0.22，p=0.831），2023 段 −0.53% vs HS300 −11.38%。<b>统计不显著、无干净 OOS、2024 贡献大、部分家族方向为负向训练结果；不进白名单。</b> 期末回撤只基于季/年末点，低估期内回撤；v4 未计算月度路径回撤。旧 v1–v3 复合失败记录仅作审计保留。</div></div>{% endif %}

<div class="card"><h2>8 · 还缺什么（P0）</h2><ul>
<li><b>数据</b>：PIT历史行业、beta、退市/ST/停牌/涨跌停、股息/支付率、应计/资产增速/SUE、2019前历史；float_mcap为turn反推代理</li>
<li><b>因子</b>：109用户因子逐个截断重算→白名单；注册表IC仍是v1旧值，需fullA_v2重算</li>
<li><b>优化器</b>：SLSQP已100%成功，但未换cvxpy/skfolio/Riskfolio-Lib凸优化</li>
<li><b>执行</b>：冲击/容量/涨跌停/停牌/T+1精确撮合、归因</li>
<li><b>验证</b>：干净OOS（2027+或paper）；2024–2026已被污染；无trial registry/多重检验</li>
<li><b>工程</b>：未真正接入开源栈（仅按结构仿写）；CI未配置</li></ul></div>
<div class="small" style="margin-top:14px">生成时间 {{ now }} · <a href="wealth.html">财富结构与制度风险评价台</a> · <a href="data_freshness.json">数据新鲜度</a> · <a href="../docs/复合强化策略_v6_集中度增强.md">复合强化策略 v6</a> · <a href="../docs/复合强化策略_v5_多周期与高年化.md">复合强化策略 v5</a> · <a href="../docs/复合强化策略_v4_系统重建.md">复合强化策略 v4</a> · <a href="../docs/软件栈标准化_v1.md">软件栈标准</a> · <a href="../docs/量化库标准化_v1.md">因子库标准</a> · <a href="../docs/TTM前视审计_2026-12-24.md">TTM审计</a> · <a href="../docs/TCN_v3_audit_v1.md">v3审计</a> · <a href="data_quality_gate.json">data_quality_gate.json</a> · <a href="walkforward_linear_riskopt_v1.json">walkforward JSON</a></div>
</div></body></html>""").render(reg=reg, wl=wl, dq=dq, demo=demo, wf=wf, v4=v4, v5=v5, v6=v6, fe=fe, fe2=fe2, inv=inv, factors=factors, val=val, post=post, allr=allr, opt=opt, init=init, topw=topw, trades=trades, now=datetime.now().strftime("%Y-%m-%d %H:%M"), _curve_svg=_curve_svg)
    out = REPORTS / "standard.html"; out.write_text(html, encoding="utf-8", newline="\n"); return str(out)


def main() -> int:
    from .navigation import inject_file
    p = render(); inject_file(p, "standard"); print("saved", p); return 0


if __name__ == "__main__":
    raise SystemExit(main())
