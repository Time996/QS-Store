"""Render reports/index.html — the unified entry / module gateway."""
from __future__ import annotations

import json
from datetime import datetime

from jinja2 import Template

from ..core.paths import REPORTS
from .navigation import inject_file


def _load(name, default=None):
    p = REPORTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


MODULES = [
    {"group": "研究与策略", "items": [
        {"href": "dashboard.html", "title": "研究台", "sub": "原平台主研究终端", "tag": "主入口", "tone": "blue", "desc": "核心观察池评分、市场总览、策略回测、因子诊断。旧 TCN v1/v2 卡已撤下；保留审计提示。"},
        {"href": "standard.html", "title": "标准研究台", "sub": "canonical / 标准层", "tag": "canonical", "tone": "purple", "desc": "数据质量门禁、规范因子评价、Barra-lite 风险+优化器 dry-run、walk-forward 重放、还缺什么。"},
        {"href": "factors.html", "title": "因子库 · 标准注册表", "sub": "923目录 · 691全A审计 · 前沿17因子 · 白名单空", "tag": "canonical", "tone": "purple", "desc": "唯一权威因子注册。923 条目录 = 691 个可复现全 A 月度因子 + 232 条未导入；候选规则过宽，候选≠强。fullA_repair_v1 修复后审计候选 612，v6 季度高 25.07%。信号增强 E2 增量 IC 0.020→0.0323，但纯信号组合 E2 high 4.60%；月度后 E2 high 5.67%、混合 H20 high 22.30% vs v6 月度 25.14%，H20 balanced 20.12% vs 19.04%。统一评估标准 v1：因子 A 27（独立研究候选，非晋升）、S 0；无晋升、所有 allowed=false、白名单空。分钟账本 42 策略部分证据：H20 high 24.55% vs v6 月度 high 28.95%、H10 high 28.35%、H20 balanced 22.41% vs 21.33%；完整 P4 仍 0。前沿因子库升级 v1：17 因子独立层 A 0/B 2/C 4/D 11，F_all C；F10_high 日线 27.79% vs v6 月度 25.14%（+2.65pp，月度差 t=1.63），纯 F_all −1.63%；无独立 alpha/无分钟/无 OOS，不晋升。基本面数据补全 v1：全 A 资产负债表/现金流/分红已补，5 因子独立层 A 1（accruals）/B 0/C 2/D 2；accruals 为独立研究候选，非策略、不晋升；SUE/真实 float_mktcap/PIT 行业仍缺。质量因子强化 v1（负结果）：6 个顶刊质量/盈利/投资因子全 D，F_quality D；Q10_high 22.43% vs v6 25.14%（−2.71pp），Cycle 2 A10_high 24.35%（−0.79pp）、C10_high 22.91%（−2.23pp）；v6 仍最强，不晋升。accruals 信号增强 v1（负结果）：PS/Sales 因子层 A、TTM/Annual D；四个 10% v6 tilt 全失败，TTM10 22.99% vs v6 25.14%（−2.15pp），原始 A10_high 24.35%（−0.79pp）仍最好；不晋升。"},
        {"href": "shorting_structure.html", "title": "做空生态图", "sub": "机构对冲 / 融券 / 合成空头 / 19因子多空证据", "tag": "可视化", "tone": "amber", "desc": "谁在做空、单股合成空头多不多、19因子多空+197.91%为什么多头拿不到；为什么“能做空≠能吸血”。"},
        {"href": "composite_enhance_v5.html", "title": "v5 多周期高年化可视化", "sub": "1M–24M · high / balanced · 净值/回撤/周期矩阵", "tag": "可视化", "tone": "amber", "desc": "修正多周期收益口径后（月末 fwd_20 连乘改为精确区间总收益）：季度高年化年化 19.72%、月度路径回撤 −7.36%，均衡 19.63%；同时展示周期矩阵、2024 集中贡献、银行暴露与失败边界。"},
        {"href": "composite_enhance_v6.html", "title": "v6 集中度增强可视化", "sub": "v5 → v6 · 24.82% 年化 · 银行 55.5%", "tag": "可视化", "tone": "green", "desc": "同因子引擎、top250 股票池与更高集中度上限：季度高年化 24.82%、均衡 22.97%；高年化档银行平均 55.5%、金融 64.9%，是集中度换收益而非新 alpha。旧版 31.10% 因 fwd_20 连乘口径高估已作废。"},
        {"href": "rebalance.html", "title": "调仓与换手可视化", "sub": "频率 × 缓冲带 × 换手成本 · 只换人 vs 调权", "tag": "可视化", "tone": "amber", "desc": "v6 季度调仓时间线、换手/成本、频率×缓冲带收益矩阵、年化 vs 换手、partial vs target 对照：缓冲带把周频从 20.75% 拉回 27.07%，但周频 B45 是孤立峰值；只换人不调权更差；季度主策略仍是基准。"},
        {"href": "ml.html", "title": "ML 选股（v6 约束）", "sub": "v1/v2/v3 · 复权修复 · 月度混合与评估标准", "tag": "研究", "tone": "rose", "desc": "修复后 v6 high 25.07%；v1/v2/v3 fusion 15.04%/13.96%/14.86%、GBDT 16.38%/15.97%/18.76%，8 个策略仍全部低于同口径 v6。E2 增量 IC 0.0323 信号层成功；月度 E2 high 5.67% 仍远输 v6 月度 25.14%；混合 H20 high 22.30%（−2.84pp）、balanced 20.12%（+1.08pp），H1 未成立（H0）。统一评估标准 v1：策略 A 0、B 2、B0 4；42 个策略已有 2026-11-30 前分钟部分证据（v6 季度对账通过；ML/信号仍低于 v6），完整 P4 仍 0；不晋升、白名单为空。"},
        {"href": "library.html", "title": "旧因子库（219）", "sub": "219 因子 / 9 族 / 22 文献", "tag": "legacy read-only", "tone": "gray", "desc": "原平台只读候选库；保留为文献/策略参考，不是 canonical 白名单。"},
        {"href": "daily.html", "title": "研究日报", "sub": "当日调仓 / 市场 / 策略", "tag": "旧平台", "tone": "gray", "desc": "原平台每日报告：市场概览、策略选择、当日调仓与 K 线。"},
    ]},
    {"group": "市场与组合", "items": [
        {"href": "full_market.html", "title": "全市场扫描", "sub": "全 A + 全市场 ETF 快照", "tag": "快照", "tone": "blue", "desc": "全市场漏斗、候选评分与 Top 列表；不是全市场多年回测。"},
        {"href": "reference.html", "title": "参考组合决策台", "sub": "雪球公开模拟组合 · PIT 复盘", "tag": "参考", "tone": "amber", "desc": "两个公开模拟组合的持仓体检、历史调仓 PIT 分析与候选池。"},
        {"href": "reference_strategy.html", "title": "参考策略回测", "sub": "PIT 高增长高质量策略", "tag": "研究", "tone": "amber", "desc": "参考组合理念的规则化回测（85只事后赢家池，样本小，不可外推）。"},
        {"href": "realtime.html", "title": "实时监控", "sub": "收盘评分 + 盘中行情叠加", "tag": "live", "tone": "green", "desc": "最近收盘静态评分 + 免费行情轮询；不重算因子、不是交易信号。"},
    ]},
    {"group": "财富与制度", "items": [
        {"href": "wealth.html", "title": "财富结构与制度风险评价台", "sub": "A 市场广度/集中度/翻转 · B ERP/制度风险 · C 投资者收益 · D 宏观政策", "tag": "canonical evaluation", "tone": "purple", "desc": "指数≠普通股票≠投资者实际收益；评价层只做描述、监测与制度研究，不进 alpha 因子库、不改生产白名单。"},
    ]},
]


def render() -> str:
    reg = _load("../data_lake/factors/FACTOR_REGISTRY.json") or {}
    wl = _load("../data_lake/factors/factor_whitelist.json") or {}
    dq = _load("data_quality_gate.json") or {}
    wf = _load("walkforward_linear_riskopt_v1.json") or {}
    inv = _load("stack_inventory.json") or {}
    fresh = _load("data_freshness.json") or {}
    allr = wf.get("all_2023_2026", {})
    html = Template("""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>QUANTLAB · 系统量化研究平台</title>
<style>
:root{--bg:#090d15;--card:#111827;--line:#233046;--tx:#e7ecf5;--mut:#8b95a7;--blue:#60a5fa;--purple:#a78bfa;--amber:#fbbf24;--rose:#fb7185;--green:#34d399}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--tx);font:14px/1.65 "Segoe UI","Microsoft YaHei",sans-serif}a{color:var(--blue);text-decoration:none}a:hover{text-decoration:underline}
.wrap{max-width:1320px;margin:0 auto;padding:30px 24px 60px}.hero{padding:16px 0 22px;border-bottom:1px solid var(--line);margin-bottom:18px}.kicker{font-size:11px;letter-spacing:.16em;color:var(--blue);font-weight:700}.hero h1{font-size:32px;margin:5px 0 7px;letter-spacing:-.01em}.hero p{color:var(--mut);font-size:13px;max-width:840px;margin:0}
.banner{margin:16px 0;border:1px solid rgba(251,113,133,.38);background:rgba(251,113,133,.065);border-radius:10px;padding:11px 14px;font-size:12px;color:#fecdd3}.banner b{color:#fff}
.kpis{display:grid;grid-template-columns:repeat(6,1fr);gap:10px;margin:16px 0 24px}.kpi{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:11px 13px}.kpi .k{font-size:10px;color:var(--mut);letter-spacing:.04em}.kpi .v{font-size:20px;font-weight:750;margin-top:2px}.kpi .s{font-size:10px;color:var(--mut)}
.group{margin:22px 0 6px;display:flex;align-items:center;gap:10px;font-size:12px;letter-spacing:.12em;color:var(--mut);text-transform:uppercase}.group:after{content:"";height:1px;flex:1;background:var(--line)}
.cards{display:grid;grid-template-columns:repeat(2,1fr);gap:12px}.card{display:flex;flex-direction:column;gap:7px;background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px 17px;transition:border-color .15s,transform .15s}.card:hover{border-color:#3b5d8a;transform:translateY(-1px)}
.card .top{display:flex;justify-content:space-between;align-items:center}.card h2{font-size:17px;margin:0}.card .sub{color:var(--mut);font-size:11px}.card p{color:#aab5c5;font-size:12px;margin:0;flex:1}.tag{font-size:10px;padding:2px 7px;border-radius:20px;border:1px solid var(--line);color:var(--mut);white-space:nowrap}
.tag.blue{color:#93c5fd;border-color:rgba(96,165,250,.35);background:rgba(96,165,250,.08)}.tag.purple{color:#c4b5fd;border-color:rgba(167,139,250,.35);background:rgba(167,139,250,.08)}.tag.amber{color:#fcd34d;border-color:rgba(251,191,36,.3);background:rgba(251,191,36,.07)}.tag.green{color:#6ee7b7;border-color:rgba(52,211,153,.3);background:rgba(52,211,153,.07)}.tag.rose{color:#fda4af;border-color:rgba(251,113,133,.35);background:rgba(251,113,133,.08)}
.links{margin-top:14px;display:flex;gap:14px;flex-wrap:wrap;font-size:12px}.box{margin-top:24px;background:var(--card);border:1px solid var(--line);border-radius:12px;padding:15px 17px}.box h3{font-size:13px;margin:0 0 6px}.box ul{margin:6px 0 0 18px;padding:0;color:#aab5c5;font-size:12px}.footer{margin-top:26px;color:var(--mut);font-size:11px;line-height:1.8}@media(max-width:980px){.kpis{grid-template-columns:repeat(3,1fr)}.cards{grid-template-columns:1fr}}@media(max-width:600px){.kpis{grid-template-columns:repeat(2,1fr)}.hero h1{font-size:25px}}
</style></head><body>
<div class="wrap"><div class="hero"><div class="kicker">QUANTLAB · RESEARCH PLATFORM</div><h1>系统量化研究平台</h1><p>统一入口：先看这里，再进模块。研究台是原平台主终端；标准研究台是 canonical 标准层；所有页面共用同一条全局导航，旧的交叉链接已收起，页内标签保持不变。</p></div>
<div class="banner"><b>当前状态</b>：v3 因 Alpha183 全样本前视作废；v2 旧 +86.59% 因 fullA_v1 TTM 前视（Q1–Q3 用当年年报）作废。数据已切 <b>fullA_v2</b>；v2 TTM-fixed 重训 OOS +47.89%/IR0.23，<b>不显著</b>；端到端线性 walk-forward <b>−26.89%</b>，仍失败。<b>当前没有已验证策略。</b>2024–2026 已被反复观察，不是干净 OOS。<b>2027-01-02 月度/混合与统一评估标准 v1：</b>E2 月度 high 5.67% 仍远输 v6 月度 25.14%；混合 H20 high 22.30%（−2.84pp）、balanced 20.12%（+1.08pp），H1 未成立（H0）；因子 A 27（独立研究候选）、策略 A 0，白名单空；所有策略完整 P4 仍为 0；42 个策略已有 2026-11-30 前分钟部分证据（v6 季度对账通过；H20 high 24.55% vs v6 月度 high 28.95%）。<b>前沿因子库升级 v1：</b>17 因子独立层 A 0/B 2/C 4/D 11，F_all C；F10_high 日线 27.79% vs v6 月度 25.14%（+2.65pp，月度差 t=1.63），纯 F_all −1.63%；无 A 级因子、无分钟 P4、无 2027 OOS，不晋升。<b>基本面数据补全 v1：</b>全 A 资产负债表 151,399 行、现金流 154,763 行、已实施分红 28,041 条已补；5 个 PIT 因子 A 1（accruals）/B 0/C 2/D 2；accruals 为独立研究候选，非策略、不晋升；SUE、真实 float_mktcap、历史 PIT 行业、退市样本仍缺。<b>质量因子强化 v1（负结果）：</b>6 个顶刊质量/盈利/投资因子全 D，F_quality D；Q10_high 22.43% vs v6 25.14%（−2.71pp）；Cycle 2 A10_high 24.35%（−0.79pp）、C10_high 22.91%（−2.23pp）；仅 C10_balanced +0.34pp（噪声）；v6 仍最强、不晋升。<b>accruals 信号增强 v1（负结果）：</b>PS/Sales 因子层 A、TTM/Annual D；四个 10% v6 tilt 全失败，TTM10 22.99% vs v6 25.14%（−2.15pp）、Annual10 −5.01pp、PS10 −6.77pp、Sales10 −8.39pp；原始 A10_high 24.35%（−0.79pp）仍是最好的 accrual tilt；v6 仍最强、不晋升。</div>
<div class="kpis">
<div class="kpi"><div class="k">数据版本</div><div class="v">fullA_v2</div><div class="s">TTM fixed</div></div>
<div class="kpi"><div class="k">数据质量</div><div class="v {{ 'good' if dq.get('ok') else 'bad' }}" style="color:{{ '#34d399' if dq.get('ok') else '#fb7185' }}">{{ 'PASS' if dq.get('ok') else 'FAIL' }}</div><div class="s">门禁</div></div>
<div class="kpi"><div class="k">因子注册</div><div class="v">{{ reg.get('factor_count','—') }}</div><div class="s">白名单 {{ wl.get('active',[])|length }}</div></div>
<div class="kpi"><div class="k">Walk-forward</div><div class="v" style="color:#fb7185">{{ '%.2f'|format((allr.total_net or 0)*100) }}%</div><div class="s">2023–2026 · 仍失败</div></div>
<div class="kpi"><div class="k">优化器</div><div class="v">{{ '%.0f'|format((wf.solver_success_rate or 0)*100) }}%</div><div class="s">SLSQP 成功</div></div>
<div class="kpi"><div class="k">有效策略</div><div class="v" style="color:#fbbf24">无</div><div class="s">需新 OOS</div></div>
</div>
{% for g in groups %}<div class="group">{{ g.group }}</div><div class="cards">{% for it in g['items'] %}<a class="card" href="{{ it.href }}"><div class="top"><h2>{{ it.title }}</h2><span class="tag {{ it.tone }}">{{ it.tag }}</span></div><div class="sub">{{ it.sub }}</div><p>{{ it.desc }}</p></a>{% endfor %}</div>{% endfor %}
<div class="box"><h3>导航规则（统一信息架构）</h3><ul>
<li><b>主导航</b>：首页 → 研究台 / 标准研究 / 财富结构 / 因子库 / 全市场 / 参考组合 / 实时 / 日报；所有页面同一条，当前页高亮。</li>
<li><b>研究台</b> = 原平台主终端；<b>标准研究</b> = 新 canonical 标准层（数据质量、因子评价、风险/优化、walk-forward、缺口）；<b>因子库</b> = 旧 219 因子只读库（legacy）。</li>
<li><b>参考组合</b> 包含 参考组合决策台 + 参考策略回测 两个子页；参考策略页仍高亮“参考组合”。</li>
<li>旧页面的顶部交叉链接 / 返回按钮已隐藏，避免重复冲突；各页内部标签（Tabs）保留。</li>
</ul></div>
<div class="links"><a href="standard.html">→ 标准研究台</a><a href="wealth.html">→ 财富结构与制度风险</a><a href="dashboard.html">→ 研究台</a><a href="full_market.html">→ 全市场</a><a href="realtime.html">→ 实时监控</a><a href="data_freshness.json">数据新鲜度</a><a href="../docs/界面信息架构_v1.md">界面信息架构文档</a><a href="../docs/软件栈标准化_v1.md">软件栈标准</a><a href="data_quality_gate.json">数据质量 JSON</a></div>
<div class="footer">QUANTLAB · 本地研究原型 · 不构成投资建议 · 不连接券商、不自动下单 · 行情可能延迟 · 历史表现不代表未来<br>生成时间 {{ now }} · 数据版本 fullA_v2 · 最新数据目标 {{ fresh.get('expected_date','—') }} · 过期项 {{ fresh.get('stale_keys', [])|join(', ') or '无' }} · inventory {{ inv.get('file_count','—') }} 文件 / {{ inv.get('total_lines','—') }} 行</div></div></body></html>""").render(groups=MODULES, reg=reg, wl=wl, dq=dq, wf=wf, inv=inv, allr=allr, fresh=fresh, now=datetime.now().strftime("%Y-%m-%d %H:%M"))
    out = REPORTS / "index.html"; out.write_text(html, encoding="utf-8", newline="\n"); inject_file(out, "home"); return str(out)


def main() -> int:
    print("saved", render()); return 0


if __name__ == "__main__":
    raise SystemExit(main())
