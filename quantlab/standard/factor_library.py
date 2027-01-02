"""Canonical Factor Registry page: reports/factors.html."""
from __future__ import annotations

import json
from datetime import datetime

from jinja2 import Template

from ..core.paths import REPORTS
from .navigation import inject_file


def _load(name, default=None):
    p = REPORTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


STATUS = {
    "banned": ("禁用", "red", "审计失败/前视，不允许使用"),
    "pending_audit": ("待审计/待晋升", "amber", "已实现/已做fullA月度审计，但未通过完整晋升审计"),
    "legacy_unverified": ("旧库未审计", "gray", "只能作legacy基线参照"),
    "planned_import": ("计划导入", "blue", "开源候选；未实现/未计算/未审计"),
    "planned": ("计划", "blue", "论文因子，待补数据/实现"),
}


def render() -> str:
    reg = _load("../data_lake/factors/FACTOR_REGISTRY.json") or {}
    wl = _load("../data_lake/factors/factor_whitelist.json") or {}
    dq = _load("data_quality_gate.json") or {}
    audit = _load("factor_audit_v1.json") or {}
    ext = _load("factor_library_ext_v1.json") or {}
    allaudit = _load("all_factor_audit_v1.json") or {}
    repair_audit = _load("all_factor_audit_repair_v1.json") or {}
    repair_v6 = _load("fullA_repair_v6.json") or {}
    sig_enh = _load("signal_enhance_study.json") or {}
    sig_monthly = _load("signal_enhance_monthly_study.json") or {}
    hybrid = _load("hybrid_enhance_study.json") or {}
    eval_std = _load("evaluation_standard_v1.json") or {}
    frontier = _load("frontier_factor_study.json") or {}
    frontier_portfolio = _load("frontier_portfolio_study.json") or {}
    pit_fill = _load("pit_fill_study.json") or {}
    quality_v2 = _load("quality_v2_study.json") or {}
    quality_portfolio = _load("quality_v2_portfolio_study.json") or {}
    quality_cycle2 = _load("quality_cycle2_portfolio_study.json") or {}
    accrual = _load("accrual_enhance_study.json") or {}
    accrual_portfolio = _load("accrual_enhance_portfolio_study.json") or {}
    ic_audit = _load("factor_ic_audit_v1.json") or {}
    final_sel = _load("factor_final_selection_v1.json") or {}
    composite = _load("factor_composite_v1.json") or {}
    v4 = _load("composite_enhance_v4.json") or {}
    v5 = _load("composite_enhance_v5.json") or {}
    v6 = _load("composite_enhance_v6.json") or {}
    fe = _load("factor_eval_example.json") or []
    fe2 = _load("factor_eval_ttmfix_example.json") or []
    mh = {}
    try:
        if sig_monthly and hybrid and eval_std:
            ss, hs, es = sig_monthly["strategies"], hybrid["strategies"], eval_std["summary"]
            mh = {
                "e2_high": f"{ss['E2_family_res_high']['all']['cagr']*100:.2f}%",
                "e2_bal": f"{ss['E2_family_res_balanced']['all']['cagr']*100:.2f}%",
                "e2_win": f"{ss['E2_family_res_high']['win_stats']['win_rate']*100:.1f}%",
                "v6_high": f"{ss['v6_high']['all']['cagr']*100:.2f}%",
                "h10_high": f"{hs['H10_high']['all']['cagr']*100:.2f}%",
                "h10_bal": f"{hs['H10_balanced']['all']['cagr']*100:.2f}%",
                "h20_high": f"{hs['H20_high']['all']['cagr']*100:.2f}%",
                "h20_bal": f"{hs['H20_balanced']['all']['cagr']*100:.2f}%",
                "v6_bal": f"{hs['v6_balanced']['all']['cagr']*100:.2f}%",
                "factor_a": es["factor_ratings"]["A"],
                "strategy_a": es["strategy_ratings"]["A"],
                "strategy_b": es["strategy_ratings"]["B"],
                "strategy_b0": es["strategy_ratings"]["B0"],
                "minute": es.get("minute_execution_verified_strategies"),
            }
    except (KeyError, TypeError, ValueError):
        mh = {}
    factors = reg.get("factors", [])
    status_counts = reg.get("status_counts", {})
    source_counts = reg.get("source_counts", {})
    status_labels = {k: v[0] for k, v in STATUS.items()}
    rows = []
    for f in factors:
        st = f.get("status", "legacy_unverified"); lab, tone, desc = STATUS.get(st, (st, "gray", ""))
        ic = f.get("ic_v2_mean"); ic_t = f.get("ic_v2_t")
        if ic is not None:
            ic_s = f"{ic:+.4f}"; ic_note = f"v2 full-sample; FDR q={f.get('fdr_q','—')}"
        elif f.get("ttm_bug_affected"):
            ic = f.get("full_sample_ic"); ic_t = f.get("full_sample_ic_t")
            ic_s = "—"; ic_note = "fullA_v1 TTM失效"
        elif ic is None:
            ic = f.get("full_sample_ic"); ic_t = f.get("full_sample_ic_t"); ic_s = "—"; ic_note = "未计算v2 IC"
        else:
            ic_s = f"{ic:+.4f}"; ic_note = "v1全样本参考"
        rows.append({"id": f["id"], "source": f.get("source", ""), "family": f.get("family", ""), "status": st, "label": lab, "tone": tone,
                     "audit": f.get("audit_status", ""), "baseline": bool(f.get("baseline_use")), "direction": f.get("direction_hypothesis"),
                     "ic": ic_s, "ic_t": ic_t, "ic_note": ic_note, "notes": f.get("notes", ""), "selected_v3": bool(f.get("selected_v3")),
                     "stage2": bool(f.get("stage2_candidate")), "fdr_q": f.get("fdr_q"),
                     "final_rep": bool(f.get("research_stage2")),
                     "ttm": bool(f.get("ttm_bug_affected"))})
    eval_rows = []
    seen = set()
    for r in (fe if isinstance(fe, list) else [fe]) + (fe2 if isinstance(fe2, list) else [fe2]):
        if r and r.get("factor") not in seen:
            seen.add(r["factor"]); eval_rows.append(r)
    frontier_rows = []
    for r in frontier.get("factor_scorecard", []):
        frontier_rows.append({
            "factor": r.get("factor"), "group": r.get("group"), "label": r.get("label"),
            "sign": r.get("expected_sign"), "coverage": r.get("coverage_full"),
            "ic": r.get("mean_ic_full"), "t": r.get("t_full"), "q": r.get("q_full"),
            "inc": r.get("incremental_ic_full"), "inc_t": r.get("incremental_t"),
            "ext": r.get("incremental_ext_ic_full"), "ext_t": r.get("incremental_ext_t"),
            "corr691": r.get("max_factor_mean_abs_corr_691"),
            "novelty": r.get("novelty_pass"), "rating": r.get("rating"),
            "top": (r.get("top5_existing_matches") or [{}])[0].get("existing_factor", "—"),
        })
    pit_rows = []
    for r in pit_fill.get("factor_scorecard", []):
        pit_rows.append({
            "factor": r.get("factor"), "label": r.get("label"),
            "sign": r.get("expected_sign"), "coverage": r.get("coverage_full"),
            "ic": r.get("mean_ic_full"), "t": r.get("t_full"), "q": r.get("q_full"),
            "inc": r.get("incremental_ic_full"), "inc_t": r.get("incremental_t"),
            "ext": r.get("incremental_ext_ic_full"), "ext_t": r.get("incremental_ext_t"),
            "novelty": r.get("novelty_pass"), "rating": r.get("rating"),
            "early": r.get("coverage_early"), "late": r.get("coverage_late"),
        })
    html = Template("""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>因子库 · Factor Registry · QUANTLAB</title>
<style>
:root{--bg:#090d15;--card:#111827;--line:#233046;--tx:#e7ecf5;--mut:#8b95a7;--blue:#60a5fa;--rose:#fb7185;--amber:#fbbf24;--green:#34d399}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--tx);font:14px/1.6 "Segoe UI","Microsoft YaHei",sans-serif}a{color:var(--blue);text-decoration:none}a:hover{text-decoration:underline}
.wrap{max-width:1440px;margin:0 auto;padding:24px 24px 60px}.hero{display:flex;justify-content:space-between;align-items:flex-end;gap:16px;flex-wrap:wrap;border-bottom:1px solid var(--line);padding-bottom:14px;margin-bottom:14px}.kicker{font-size:11px;letter-spacing:.15em;color:var(--blue);font-weight:700}.hero h1{font-size:26px;margin:2px 0 4px}.sub{color:var(--mut);font-size:12px}
.banner{border:1px solid rgba(251,113,133,.4);background:rgba(251,113,133,.06);border-radius:10px;padding:10px 14px;font-size:12px;color:#fecdd3;margin:12px 0}
.kpis{display:grid;grid-template-columns:repeat(6,1fr);gap:10px;margin:14px 0 18px}.kpi{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 13px}.kpi .k{font-size:10px;color:var(--mut);letter-spacing:.03em}.kpi .v{font-size:21px;font-weight:750}.kpi .s{font-size:10px;color:var(--mut)}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:15px 17px;margin-bottom:15px}.card h2{font-size:14px;margin:0 0 8px;display:flex;align-items:center;gap:8px}.tag{font-size:10px;border:1px solid var(--line);border-radius:20px;padding:2px 7px;color:var(--mut)}.tag.red{color:#fda4af;border-color:rgba(251,113,133,.4);background:rgba(251,113,133,.08)}.tag.amber{color:#fcd34d;border-color:rgba(251,191,36,.35);background:rgba(251,191,36,.06)}.tag.blue{color:#93c5fd;border-color:rgba(96,165,250,.35);background:rgba(96,165,250,.06)}.tag.gray{color:#9aa6b8}
.controls{display:flex;gap:8px;flex-wrap:wrap;margin:8px 0}.controls input,.controls select{background:#0c1320;border:1px solid #2a3a52;color:var(--tx);border-radius:7px;padding:6px 9px;font-size:12px}.controls input{min-width:220px}.tablewrap{max-height:620px;overflow:auto;border:1px solid var(--line);border-radius:8px}table{border-collapse:collapse;width:100%;font-size:11.5px}th,td{padding:6px 8px;border-bottom:1px solid #1c283b;text-align:left;vertical-align:top}th{position:sticky;top:0;background:#0e1726;color:var(--mut);z-index:1;font-weight:600;white-space:nowrap}tr:hover td{background:#152135}.num{text-align:right;font-variant-numeric:tabular-nums}.mut{color:var(--mut)}.small{font-size:11px;color:var(--mut)}.good{color:var(--green)}.bad{color:#fda4af}
.two{display:grid;grid-template-columns:1fr 1fr;gap:15px}@media(max-width:900px){.kpis{grid-template-columns:repeat(3,1fr)}.two{grid-template-columns:1fr}}@media(max-width:600px){.kpis{grid-template-columns:repeat(2,1fr)}}
</style></head><body><div class="wrap">
<div class="hero"><div><div class="kicker">FACTOR REGISTRY · STANDARD LIBRARY</div><h1>因子库 · 标准注册表</h1><div class="sub">唯一权威来源：fullA_v2 · <b>{{ reg.factor_count }} 条候选</b> · 白名单为空 · 旧 219 因子库已标 legacy</div></div><div class="small"><a href="standard.html">← 标准研究台</a> · <a href="library.html">旧219因子库（legacy）</a></div></div>
<div class="banner"><b>候选项数量升级 ≠ 因子有效：</b>注册表 {{ reg.factor_count }} 条中，本轮把可复现的 <b>691 条</b>做成全 A 月度面板并审计，<b>232 条</b>因缺公式/数据、核心池口径、未审计或禁用未导入；<b>白名单仍为空（active=0）</b>，不能选股。Alpha183 因全样本前视 <b>banned</b>；Alpha360 已补建，用户 Alpha/PV 107、Alpha101 22、派生 6 已接入；GTJA Alpha191 仍有 113 条、Alpha101 仍有 79 条缺公式。<b>691 不是 923 全部。</b> 另发现 fullA_v2 缺失 pctChg 复权缺陷（见下方数据质量警示）。</div>
{% if ext %}<div class="banner" style="border-color:rgba(52,211,153,.35);background:rgba(52,211,153,.05);color:#a7f3d0"><b>全A因子库扩展（{{ ext.generated_at }}）：</b>Alpha158 <b>{{ ext.n_alpha158 }}</b> 项 + 公告时点 <b>{{ ext.n_announcement }}</b> 项已在 fullA 月度面板完成覆盖率/IC/BH-FDR/相关性/增量审计；研究候选 <b>{{ ext.candidate_count }}</b> 个（<b>仍不是白名单</b>）；Q158 条目已写回 fullA 证据，公告因子作为新候选登记。详见 <a href="../docs/因子库增强_Alpha158与公告时点.md">因子库增强报告</a> · <a href="factor_library_ext_v1.json">JSON</a> · <a href="factor_library_ext_ic.csv">IC明细</a>。</div>{% endif %}
{% if allaudit %}<div class="banner" style="border-color:rgba(251,113,133,.4);background:rgba(251,113,133,.06);color:#fecdd3"><b>数据质量警示 · fullA_v2 复权缺陷：</b>fullA_v2 把缺失的 <code>pctChg</code>（停牌/无成交日，{{ allaudit.data_quality.null_pctchg_daily_rows }} 行、{{ allaudit.data_quality.null_pctchg_codes }} 只）当作 −100% 复权，导致 <code>ret_1..ret_250</code> 在之后最多 250 个交易日被污染。审计样本 351,223 条 eligible 行中，<code>ret_250 &lt; −50%</code> 有 {{ allaudit.data_quality.audit_sample_affected.ret_250_below_minus_50pct_rows }} 行（{{ allaudit.data_quality.audit_sample_affected.affected_codes_ret_250 }} 只），<code>ret_20</code> 有 {{ allaudit.data_quality.audit_sample_affected.ret_20_below_minus_50pct_rows }} 行。<b>本轮未改既有 fullA_v2/v6；新因子与派生 6 已用缺失收益=0修正；既有 6 个 ret_* 因子仍带缺陷并在审计中标记。</b>详见 <a href="all_factor_audit_v1.json">审计 JSON data_quality</a>。</div>{% endif %}
{% if repair_v6 %}<div class="banner" style="border-color:rgba(52,211,153,.35);background:rgba(52,211,153,.05);color:#a7f3d0"><b>复权修复敏感性重跑（2027-01-02）：</b>已构建 <code>fullA_repair_v1</code>（仅替换 ret_* 与 fwd_*；38 个非替换列哈希一致；fwd_1&lt;−50% eligible 月末由 123→0）。修复后 691 审计候选 <b>{{ repair_audit.candidate_count }}</b>（原 613）；v6 季度高 <b>{{ '%.2f'|format(repair_v6.variants.quarterly_high.all.cagr*100) }}%</b>（原 24.82%）、balanced <b>{{ '%.2f'|format(repair_v6.variants.quarterly_balanced.all.cagr*100) }}%</b>（原 22.97%），选股未变、2023Q2 复权错误修正；修复后 ML v1/v2/v3 仍全部低于 v6。详见 <a href="../docs/fullA复权修复与基线重跑.md">修复报告</a> · <a href="fullA_repair_v6.json">v6 修复 JSON</a> · <a href="all_factor_audit_repair_v1.json">修复审计 JSON</a>。已发布 fullA_v2 结果保留作历史对照。</div>{% endif %}
{% if sig_enh %}<div class="banner" style="border-color:rgba(96,165,250,.35);background:rgba(96,165,250,.05);color:#bfdbfe"><b>信号增强（2027-01-02）：</b>隔夜跳空/日内反转/量价三族聚合 + 4 个新平滑信号 + 正交化 E2 的增量 IC <b>{{ '%.4f'|format(sig_enh.signal_stats.E2_family_res.incremental_ic) }}</b>（原始等权 {{ '%.4f'|format(sig_enh.signal_stats.B0_raw.incremental_ic) }}、仅正交 {{ '%.4f'|format(sig_enh.signal_stats.B0_res.incremental_ic) }}、族聚合未正交 {{ '%.4f'|format(sig_enh.signal_stats.E1_family.incremental_ic) }}）；信号层预注册主端点通过。但纯信号组合仍远输 v6：E2 high <b>{{ '%.2f'|format(sig_enh.portfolio.strategies.E2_family_res_high.all.cagr*100) }}%</b> vs v6 high 25.07%。不晋升、不改 v6；详见 <a href="../docs/信号增强_隔夜跳空与日内反转量价.md">信号增强报告</a> · <a href="signal_enhance_study.json">JSON</a>。</div>{% endif %}
{% if mh %}<div class="banner" style="border-color:rgba(251,191,36,.38);background:rgba(251,191,36,.06);color:#fde68a"><b>月度调仓、混合增强与统一评估标准（2027-01-02）：</b>按不能季度调仓，E2 月度 high <b>{{ mh.e2_high }}</b>（月度胜率 {{ mh.e2_win }}）、balanced {{ mh.e2_bal }}，仍低于 v6 月度 {{ mh.v6_high }}；混合 H20 high <b>{{ mh.h20_high }}</b>（−2.84pp）、H20 balanced {{ mh.h20_bal }}（+1.08pp）；H10 high {{ mh.h10_high }} 接近平手、H10 balanced {{ mh.h10_bal }}；预注册 <b>H1 未成立（H0）</b>。统一评估标准 v1：因子 <b>A {{ mh.factor_a }}</b>（独立研究候选，非晋升）、策略 <b>A {{ mh.strategy_a }}</b> / B {{ mh.strategy_b }} / B0 {{ mh.strategy_b0 }}；分钟执行核验 <b>{{ mh.minute }} 通过</b>（42 个策略有 2026-11-30 前分钟部分证据；v6 季度对账 27.16%/25.23% vs Codex 27.19%/25.25%；完整 P4 仍 0），白名单仍空。详见 <a href="../docs/混合增强与统一评估标准.md">混合与评估报告</a> · <a href="../docs/分钟级执行回放_扩展.md">分钟回放报告</a> · <a href="evaluation_standard_v1.json">评估标准 JSON</a> · <a href="minute_focus_study.json">分钟账本 JSON</a> · <a href="evaluation_standard_v1_strategies.csv">统一表 CSV</a> · <a href="hybrid_enhance_study.json">混合 JSON</a> · <a href="signal_enhance_monthly_study.json">月度 JSON</a>。</div>{% endif %}
{% if frontier %}<div class="banner" style="border-color:rgba(96,165,250,.38);background:rgba(96,165,250,.06);color:#bfdbfe"><b>前沿因子库升级 v1（2027-01-02）：</b>按预注册吸收 17 个隔夜/日内、量价与市场残差风险因子；独立前沿层评级 <b>A 0 / B 2 / C 4 / D 11</b>（B：日内收益反转、市场残差波动；F_all C；F_passed 未构造），<b>没有 A 级因子、没有晋升</b>。主比较 F10_high（10% F_all tilt）日线收盘近似 <b>{{ '%.2f'|format((frontier_portfolio.summary.primary_annual or 0)*100) }}%</b> vs v6 月度 high <b>{{ '%.2f'|format((frontier_portfolio.summary.primary_benchmark_annual or 0)*100) }}%</b>（{{ '%+.2f'|format(frontier_portfolio.summary.primary_annual_diff_pp or 0) }}pp；Sharpe {{ '%.2f'|format(frontier_portfolio.summary.primary_sharpe or 0) }} vs {{ '%.2f'|format(frontier_portfolio.summary.primary_benchmark_sharpe or 0) }}），按事前 CAGR+Sharpe 规则记为通过；但月度差 t={{ '%.2f'|format(frontier_portfolio.summary.primary_monthly_diff_t or 0) }}、纯 F_all 年化 {{ '%.2f'|format((frontier_portfolio.summary.pure_best_annual or 0)*100) }}% 且回撤近 −50%、F_all 对既有 32+规模不独立、DSR 0、无 2027 OOS、无分钟 P4；日线 27.79% 不能与 v6 月度分钟 28.95% 直接比较。既有 691/50 计数、A=27/S=0、白名单均不变。详见 <a href="../docs/前沿因子库升级_v1.md">前沿因子报告</a> · <a href="frontier_factor_study.json">因子审计 JSON</a> · <a href="frontier_factor_audit.csv">因子审计 CSV</a> · <a href="frontier_portfolio_study.json">组合 JSON</a>。</div>{% endif %}
{% if pit_fill %}<div class="banner" style="border-color:rgba(52,211,153,.38);background:rgba(52,211,153,.06);color:#a7f3d0"><b>基本面数据补全 v1（2027-01-02）：</b>全 A 资产负债表 <b>151,399</b> 行、现金流 <b>154,763</b> 行、已实施分红事件 <b>28,041</b> 条，31 个季度（2019Q1–2026Q3）；93/93 批量请求、0 失败。构建 5 个 PIT 因子：<b>A 1（`accruals`）、B 0、C 2、D 2</b>；`accruals` 是独立研究候选（IC −0.0184、t −2.48；控制既有 32+规模与 +前30 增量因子后仍显著；与 691 最大月均相关 0.470），<b>不是策略、不晋升</b>。`dividend_yield`/`payout_ratio` 为 C，`asset_growth`/`debt_ratio` 为 D。<b>SUE、真实 float_mktcap、历史 PIT 行业、退市样本、严格首次披露 PIT 仍缺</b>；既有 691/50 计数、v6、白名单不变。详见 <a href="../docs/基本面数据补全_v1.md">补全报告</a> · <a href="pit_fill_study.json">审计 JSON</a> · <a href="pit_fill_audit.csv">审计 CSV</a>。</div>{% endif %}
{% if quality_v2 %}<div class="banner" style="border-color:rgba(251,113,133,.4);background:rgba(251,113,133,.06);color:#fecdd3"><b>质量因子强化 v1（2027-01-02，负结果）：</b>用顶刊质量/盈利/投资分解因子增强当前最强 value+low_risk 簇；6 个因子全部 D，F_quality D（IC +0.0081、t 0.77）；Q10_high 22.43% vs v6 25.14%（−2.71pp），Q10_balanced −1.25pp；Cycle 2 探索 accruals tilt A10_high 24.35%（−0.79pp）、core quality C10_high 22.91%（−2.23pp），仅 C10_balanced +0.34pp、t 0.21（噪声）。<b>v6 仍是最强基准；最强簇没有被系统性增强；不晋升、不改 691/50、白名单空。</b>详见 <a href="../docs/质量因子强化_v1.md">质量强化报告</a> · <a href="quality_v2_study.json">审计 JSON</a> · <a href="quality_cycle2_portfolio_study.json">Cycle2 JSON</a>。</div>{% endif %}
{% if accrual %}<div class="banner" style="border-color:rgba(251,191,36,.42);background:rgba(251,191,36,.06);color:#fde68a"><b>accruals 信号增强 v1（2027-01-02，负结果）：</b>围绕唯一 A 级新因子 `accruals` 做四个构造增强并独立重审：<b>A 2（`accruals_ps`、`accruals_sales`）/ D 2（`accruals_ttm`、`accruals_annual`）</b>；TTM 早期覆盖 58.98%、Annual 26.90%，现金流公告日滞后使主/次口径 IC 不显著。四个 10% v6 tilt <b>全部失败</b>：TTM10 22.99% vs v6 25.14%（−2.15pp）、Annual10 −5.01pp、PS10 −6.77pp、Sales10 −8.39pp；DSR（4/134）全 0；原始 YTD accruals 的 A10_high 24.35%（−0.79pp）仍是最好的 accrual tilt 且同样未过。A 级因子不等于组合增量；v6 仍最强；不晋升、不改 691/50、白名单空。详见 <a href="../docs/accrual信号增强_v1.md">accrual 增强报告</a> · <a href="accrual_enhance_study.json">审计 JSON</a> · <a href="accrual_enhance_portfolio_study.json">组合 JSON</a>。</div>{% endif %}
{% if audit.get('user_truncation') %}<div class="banner" style="border-color:rgba(52,211,153,.35);background:rgba(52,211,153,.05);color:#a7f3d0"><b>审计进度（{{ audit.generated_at }}）：</b>用户因子截断重算抽样（{{ (audit.user_truncation.codes or [])|join(' / ') }}；{{ (audit.user_truncation.cutoffs or [])|join('、') }}）：<b>{{ audit.user_truncation.passed|length }} / {{ audit.user_truncation.tested }} 通过</b>，warned={{ audit.user_truncation.warned|join(', ') }}；<b>仍不是白名单</b>——还需全量截断/PIT/多重检验/walk-forward。源码静态扫描：Alpha158/101/classic 的 shift(-5) 是标签，需人工确认；user Alpha183 全样本 cumsum fail。</div>{% endif %}
{% if ic_audit %}<div class="banner" style="border-color:rgba(96,165,250,.35);background:rgba(96,165,250,.05);color:#bfdbfe"><b>IC/多重检验审计（{{ ic_audit.period }}）：</b>测试 <b>{{ ic_audit.n_factors }}</b>（自建{{ ic_audit.self_factors }}+用户{{ ic_audit.user_factors }}）；BH-FDR通过 <b>{{ ic_audit.fdr_pass_count }}</b>；stage2统计候选 <b>{{ ic_audit.stage2_candidate_count }}</b>；<b>仍不是白名单</b>（全样本、非OOS、相关性未去重、无walk-forward）。</div>{% endif %}
<div class="kpis">
<div class="kpi"><div class="k">注册因子</div><div class="v">{{ reg.factor_count }}</div><div class="s">自建+用户+Qlib/Alpha101/Alpha191/Alpha360</div></div>
<div class="kpi"><div class="k">白名单</div><div class="v" style="color:#fbbf24">{{ wl.active|length }}</div><div class="s">active；当前无因子通过</div></div>
<div class="kpi"><div class="k">禁用</div><div class="v" style="color:#fb7185">{{ status_counts.banned or 0 }}</div><div class="s">Alpha183 · 前视</div></div>
<div class="kpi"><div class="k">待审计/待晋升</div><div class="v">{{ status_counts.pending_audit or 0 }}</div><div class="s">691已做fullA月度审计，仍非白名单</div></div>
<div class="kpi"><div class="k">旧库未审计</div><div class="v">{{ status_counts.legacy_unverified or 0 }}</div><div class="s">baseline 旧库，仅作参照</div></div>
<div class="kpi"><div class="k">计划导入</div><div class="v">{{ status_counts.planned_import or 0 }}</div><div class="s">Alpha191/Alpha101/论文待补</div></div>
</div>
{% if ext %}<div class="card"><h2>0.5 · 全 A 因子库扩展：Alpha158 × 公告时点 <span class="tag">fullA monthly · 2020–2026-11</span></h2>
<div class="small" style="margin-bottom:8px">158 项 Alpha158 + 6 项公告时点；全 A 月度审计 {{ ext.n_features }} 项，候选 <b>{{ ext.candidate_count }}</b> 项（预注册规则：覆盖≥80%、|IC|≥0.01、BH q≤0.10、两子期同号；<b>研究候选，不是白名单</b>）。Alpha158 与公告时点均通过截断/PIT 抽样核验；公告时点 <b>0/6</b> 候选。控制既有 32 因子后候选增量 IC 均值约 −0.0016，IC 数量不等于独立 alpha。Q158 条目已写回 fullA 证据，新增 6 条 ann_*；注册表 923 条、白名单仍为空。</div>
<div class="two"><div><table><tr><th>子族</th><th class="num">因子数</th><th class="num">候选</th><th class="num">平均覆盖</th><th class="num">平均|IC|</th></tr>
{% for sf,v in ext.subfamily_summary.items() %}<tr><td><b>{{sf}}</b></td><td class="num">{{v.factors}}</td><td class="num"><b>{{v.candidates}}</b></td><td class="num">{{ '%.1f'|format(v.coverage_mean*100) }}%</td><td class="num">{{ '%.4f'|format(v.abs_ic_mean) }}</td></tr>{% endfor %}</table></div>
<div><div class="small" style="font-weight:700;margin-bottom:4px">全 A 月度 IC 最高的若干项（描述性）</div><table><tr><th>因子</th><th class="num">IC</th><th class="num">t</th><th class="num">q</th><th class="num">增量IC</th></tr>
{% for r in ext.top_abs_ic[:8] %}<tr><td>{{r.factor}}</td><td class="num">{{ '%+.4f'|format(r.mean_ic_full) }}</td><td class="num">{{ '%.2f'|format(r.t_full) }}</td><td class="num">{{ '%.4f'|format(r.q_full) }}</td><td class="num">{{ '%+.4f'|format(r.incremental_ic_full) }}</td></tr>{% endfor %}</table>
<div class="small" style="margin-top:5px">详见 <a href="../docs/因子库增强_Alpha158与公告时点.md">因子库增强报告</a> · <a href="factor_library_ext_v1.json">审计 JSON</a> · <a href="factor_library_ext_ic.csv">IC明细</a> · <a href="../docs/横截面机器学习选股研究_v2_宽信息集.md">ML v2 报告</a>。</div></div></div></div>{% endif %}
{% if allaudit %}<div class="card"><h2>0.6 · 全因子导入与选强：691 个全 A 月度因子 <span class="tag">fullA_ext_v2 · 2020–2026-11</span></h2>
<div class="small" style="margin-bottom:8px"><b>923 条目录 = 691 个可复现全 A 月度因子 + 232 条未导入。</b>691 = 既有 32 + Alpha158 158 + 公告 6 + Alpha360 360 + 用户 Alpha/PV 107 + Alpha101 22 + 派生 6；232 = 缺公式/数据 199 + 经典 16（核心56口径） + 旧平台 15 + Alpha17（未审计） + Alpha183（禁用）。Alpha360、Alpha101、派生 6 的 5 股×2 cutoff 截断重算通过；用户 Alpha/PV 引用既有样例截断审计。<b>候选规则（覆盖≥80%、|IC|≥0.01、BH q≤0.10、两子期同号）有 {{ allaudit.candidate_count }} / 691 通过；规则过宽，候选 ≠ 强，不得当白名单。</b>控制既有 32 因子后的增量 IC 更有辨别力：最高为 gap_open_20 +0.0197（t=5.32）、VWAP0 +0.0185、OPEN0 +0.0184。ML v3 用训练期 24 个月 top250、|IC| 排序 + 0.85 去重最多 30 个，再进 v6 约束模型；<b>8 个 ML 策略仍全部低于 v6</b>（预注册主比较 fusion_high 10.47% vs v6 high 24.82%）。</div>
<div class="two"><div><table><tr><th>来源</th><th class="num">因子</th><th class="num">候选</th><th class="num">平均覆盖</th><th class="num">平均|IC|</th></tr>
{% for src,v in allaudit.source_summary.items() %}<tr><td>{{src}}</td><td class="num">{{v.factors}}</td><td class="num"><b>{{v.candidates}}</b></td><td class="num">{{ '%.1f'|format(v.coverage_mean*100) }}%</td><td class="num">{{ '%.4f'|format(v.abs_ic_mean) }}</td></tr>{% endfor %}</table>
<div class="small" style="margin-top:5px">因子页面共 {{ allaudit.excluded_factors|length }} 条未导入清单；审计明细 <a href="all_factor_audit_ic.csv">all_factor_audit_ic.csv</a> / <a href="all_factor_audit_v1.json">JSON</a>。</div></div>
<div><div class="small" style="font-weight:700;margin-bottom:4px">增量 IC（控制既有32因子）最高的若干项（描述性）</div><table><tr><th>因子</th><th class="num">IC</th><th class="num">增量IC</th><th class="num">增量t</th><th class="num">与32平均|corr|</th></tr>
{% for r in allaudit.top_incremental_ic[:8] %}<tr><td>{{r.factor}}</td><td class="num">{{ '%+.4f'|format(r.mean_ic_full) }}</td><td class="num"><b>{{ '%+.4f'|format(r.incremental_ic_full) }}</b></td><td class="num">{{ '%.2f'|format(r.incremental_t) }}</td><td class="num">{{ '%.3f'|format(r.mean_abs_corr_existing32) }}</td></tr>{% endfor %}</table>
<div class="small" style="margin-top:5px">详见 <a href="../docs/全因子导入与选强.md">全因子导入与选强报告</a> · <a href="../docs/全因子导入与选强_预注册.md">预注册</a> · <a href="ml_selection_all_study.json">ML v3 JSON</a> · <a href="ml.html">ML 页面</a>。</div></div></div></div>{% endif %}
{% if frontier %}<div class="card"><h2>0.7 · 前沿因子库升级 v1：17 个论文机制因子 <span class="tag blue">separate research layer</span> <span class="tag">2020–2026-11</span></h2>
<div class="small" style="margin-bottom:8px">独立于冻结 691/50 计数；<b>不改变注册表 923 条、691 因子审计、50 策略评级、v6 或白名单</b>。预注册 17 因子：隔夜/日内 6（收益差、方差占比、隔夜/日内 beta、beta 差、日内收益反转）、量价 3（收益-对数成交量相关、滞后异常成交量斜率、高成交量事件溢价）、市场残差风险/行为 8（IVOL、残差偏度、协偏度、下行 beta、残差动量、收益偏度、峰度、BNS 跳跃比）。</div>
<div class="two"><div><table><tr><th>因子</th><th>组</th><th class="num">方向</th><th class="num">覆盖</th><th class="num">IC</th><th class="num">t</th><th class="num">增量t</th><th class="num">扩展t</th><th class="num">691最大|corr|</th><th>评级</th></tr>
{% for r in frontier_rows %}<tr><td><b>{{ r.factor }}</b><div class="small">{{ r.label }}</div></td><td class="mut">{{ r.group }}</td><td class="num">{{ '%+d'|format(r.sign) }}</td><td class="num">{{ '%.1f'|format((r.coverage or 0)*100) }}%</td><td class="num">{{ '%+.4f'|format(r.ic or 0) }}</td><td class="num">{{ '%+.2f'|format(r.t or 0) }}</td><td class="num">{{ '%+.2f'|format(r.inc_t or 0) }}</td><td class="num">{{ '%+.2f'|format(r.ext_t or 0) }}</td><td class="num">{{ '%.3f'|format(r.corr691 or 0) }}</td><td><span class="tag {{ 'red' if r.rating=='D' else ('amber' if r.rating in ('B','C') else 'blue') }}">{{ r.rating }}</span></td></tr>{% endfor %}</table>
<div class="small" style="margin-top:5px">评级：A 0（{{ frontier.summary.A_factors|length }}）/ B {{ frontier.summary.rating_counts.B }} / C {{ frontier.summary.rating_counts.C }} / D {{ frontier.summary.rating_counts.D }}；S=0，G3_full/晋升全部 false。Novelty 15/17 通过：IVOL 被 vol_20 吸收、残差动量被 mom_12_1 吸收；G2b 扩展控制仅残差动量通过，但方向与论文相反且 G1 失败，故不构成 A。详见 <a href="../docs/前沿因子库升级_v1.md">前沿因子库升级 v1</a> · <a href="../docs/前沿因子库升级_预注册.md">预注册</a> · <a href="frontier_factor_study.json">审计 JSON</a> · <a href="frontier_factor_audit.csv">审计 CSV</a>。</div></div>
<div><table><tr><th>对照</th><th class="num">年化</th><th class="num">Sharpe</th><th class="num">MDD</th><th class="num">2×成本年化</th><th class="num">vs v6</th></tr>
<tr><td><b>F10_high（primary）</b></td><td class="num"><b>{{ '%.2f'|format((frontier_portfolio.summary.primary_annual or 0)*100) }}%</b></td><td class="num">{{ '%.2f'|format(frontier_portfolio.summary.primary_sharpe or 0) }}</td><td class="num">{{ '%.2f'|format((frontier_portfolio.accounts.F10_high.all.mdd or 0)*100) }}%</td><td class="num">{{ '%.2f'|format((frontier_portfolio.accounts.F10_high.cost_stress2_all.cagr or 0)*100) }}%</td><td class="num">{{ '%+.2f'|format(frontier_portfolio.summary.primary_annual_diff_pp or 0) }}pp</td></tr>
<tr><td>v6_monthly_high</td><td class="num">{{ '%.2f'|format((frontier_portfolio.summary.primary_benchmark_annual or 0)*100) }}%</td><td class="num">{{ '%.2f'|format(frontier_portfolio.summary.primary_benchmark_sharpe or 0) }}</td><td class="num">{{ '%.2f'|format((frontier_portfolio.v6_benchmarks.v6_monthly_high.mdd or 0)*100) }}%</td><td class="num">{{ '%.2f'|format((frontier_portfolio.v6_benchmarks.v6_monthly_high.stress2_annual or 0)*100) }}%</td><td class="num">基准</td></tr>
<tr><td>F10_balanced</td><td class="num">{{ '%.2f'|format((frontier_portfolio.accounts.F10_balanced.all.cagr or 0)*100) }}%</td><td class="num">{{ '%.2f'|format(frontier_portfolio.accounts.F10_balanced.all.sharpe or 0) }}</td><td class="num">{{ '%.2f'|format((frontier_portfolio.accounts.F10_balanced.all.mdd or 0)*100) }}%</td><td class="num">{{ '%.2f'|format((frontier_portfolio.accounts.F10_balanced.cost_stress2_all.cagr or 0)*100) }}%</td><td class="num">{{ '%+.2f'|format(frontier_portfolio.comparisons.F10_balanced.annual_diff_pp or 0) }}pp</td></tr>
<tr><td>F20_high（sensitivity）</td><td class="num">{{ '%.2f'|format((frontier_portfolio.accounts.F20_high.all.cagr or 0)*100) }}%</td><td class="num">{{ '%.2f'|format(frontier_portfolio.accounts.F20_high.all.sharpe or 0) }}</td><td class="num">{{ '%.2f'|format((frontier_portfolio.accounts.F20_high.all.mdd or 0)*100) }}%</td><td class="num">{{ '%.2f'|format((frontier_portfolio.accounts.F20_high.cost_stress2_all.cagr or 0)*100) }}%</td><td class="num">{{ '%+.2f'|format(frontier_portfolio.comparisons.F20_high.annual_diff_pp or 0) }}pp</td></tr>
<tr><td>Fpure_high（exploratory）</td><td class="num bad">{{ '%.2f'|format((frontier_portfolio.accounts.Fpure_high.all.cagr or 0)*100) }}%</td><td class="num">{{ '%.2f'|format(frontier_portfolio.accounts.Fpure_high.all.sharpe or 0) }}</td><td class="num bad">{{ '%.2f'|format((frontier_portfolio.accounts.Fpure_high.all.mdd or 0)*100) }}%</td><td class="num">{{ '%.2f'|format((frontier_portfolio.accounts.Fpure_high.cost_stress2_all.cagr or 0)*100) }}%</td><td class="num bad">{{ '%+.2f'|format(frontier_portfolio.comparisons.Fpure_high.annual_diff_pp or 0) }}pp</td></tr></table>
<div class="small" style="margin-top:5px"><b>解读边界：</b>w=0 与 v6 选股/权重/收益逐项一致（0 差异，48 月）。F10_high 只改约 4.5/30 只股票，月度差 t={{ '%.2f'|format(frontier_portfolio.summary.primary_monthly_diff_t or 0) }}（不构成强统计证据）；纯 F_all 几乎与 v6 不重叠且年化 {{ '%.2f'|format((frontier_portfolio.summary.pure_best_annual or 0)*100) }}%、回撤接近 −50%，说明它不是独立策略。F_all 对既有 32+规模增量 t={{ '%.2f'|format(frontier.f_all.record.incremental_t or 0) }}、扩展控制 t={{ '%.2f'|format(frontier.f_all.record.incremental_ext_t or 0) }}，评级 C。主比较的“通过”只按事前日线 CAGR+Sharpe 规则；没有分钟 P4、没有 2027 OOS、DSR 0，仍不得晋升。详见 <a href="../docs/前沿因子库升级_v1.md">报告</a> · <a href="frontier_portfolio_study.json">组合 JSON</a> · <a href="frontier_portfolio_results.csv">结果 CSV</a>。</div></div></div></div>{% endif %}
{% if pit_fill %}<div class="card"><h2>0.8 · 基本面数据补全 v1：全 A 资产负债表/现金流/分红 <span class="tag blue">separate layer</span> <span class="tag">2019Q1–2026Q3</span></h2>
<div class="small" style="margin-bottom:8px"><b>数据完成：</b>{{ pit_fill.data_sources.balance.rows }} 行资产负债表、{{ pit_fill.data_sources.cashflow.rows }} 行现金流、{{ pit_fill.data_sources.dividends.rows }} 条已实施分红事件；31 季度、93/93 请求成功、0 失败；截断复算差异 0。只使用 implemented 分红与 ex_date；资产负债表/现金流按公告日+1 生效。<b>剩余缺口：</b>SUE（无一致预期）、真实 float_mktcap（仅代理）、历史 PIT 行业、退市样本、严格首次披露 PIT。本层不改 691/50、v6 或白名单。</div>
<div class="two"><div><table><tr><th>因子</th><th class="num">方向</th><th class="num">覆盖</th><th class="num">IC</th><th class="num">t</th><th class="num">q</th><th class="num">增量t</th><th class="num">扩展t</th><th>评级</th></tr>
{% for r in pit_rows %}<tr><td><b>{{ r.factor }}</b><div class="small">{{ r.label }}</div></td><td class="num">{{ '%+d'|format(r.sign) }}</td><td class="num">{{ '%.1f'|format((r.coverage or 0)*100) }}%</td><td class="num">{{ '%+.4f'|format(r.ic or 0) }}</td><td class="num">{{ '%+.2f'|format(r.t or 0) }}</td><td class="num">{{ '%.4f'|format(r.q or 0) }}</td><td class="num">{{ '%+.2f'|format(r.inc_t or 0) }}</td><td class="num">{{ '%+.2f'|format(r.ext_t or 0) }}</td><td><span class="tag {{ 'blue' if r.rating=='A' else ('amber' if r.rating in ('B','C') else 'red') }}">{{ r.rating }}</span></td></tr>{% endfor %}</table>
<div class="small" style="margin-top:5px">A 级 <b>{{ pit_fill.summary.A_factors|join(', ') or '—' }}</b>：IC −0.0184、t −2.48、q 0.0488、区块 p 0.005；控制既有 32+规模后增量 t −2.52、再加前 30 增量因子后 −2.41；与 691 最大月均相关 0.470（ocf_to_eps）。<b>只是研究候选；没有策略/组合/分钟/OOS，不晋升。</b>详见 <a href="../docs/基本面数据补全_v1.md">基本面数据补全 v1</a> · <a href="../docs/基本面数据补全_预注册.md">预注册</a> · <a href="pit_fill_study.json">审计 JSON</a> · <a href="pit_fill_audit.csv">审计 CSV</a>。</div></div>
<div><div class="small" style="font-weight:700;margin-bottom:4px">本层结论</div><ul class="small"><li><b>accruals（A）：</b>总资产应计，预期负；是数据补全带来的独立候选；但为 YTD 累计、业绩快照净利润口径，不是 Sloan 年度原版。</li><li><b>dividend_yield / payout_ratio（C）：</b>原始 IC 正、q≈0.049，但 dividend_yield 基线增量 t 0.78、payout 基线 t 1.38 且方向为探索 0；不独立。</li><li><b>asset_growth / debt_ratio（D）：</b>asset_growth 方向对但 t −1.73、q 0.104、block p 0.10005；debt_ratio t 0.55。</li><li><b>未完成：</b>SUE、真实自由流通市值、历史 PIT 行业、44 只退市、严格 first-release PIT；这些不使用静态/代理字段冒充。</li></ul></div></div></div>{% endif %}
<div class="card"><h2>0 · 开源候选来源（数量 ≠ 有效） <span class="tag">open-source expansion</span></h2>
<div class="small" style="margin-bottom:8px">参考 Qlib Alpha158 / Qlib Alpha360、WorldQuant Alpha101（Kakushadze 2016）、国泰君安 Alpha191、文献经典 16、旧平台内置；Alpha360 已由 planned_import 转为 pending_audit（全 A 月度审计，未晋升），其余未实现项仍为 <b>planned_import</b>。<b>只有 whitelist 中的因子可用于新研究，当前为空。</b></div>
<table><tr><th>来源</th><th class="num">候选数</th><th>状态</th></tr>{% for src,n in source_counts.items() %}<tr><td>{{src}}</td><td class="num">{{n}}</td><td class="mut">{{ '已实现待审计' if 'planned' not in src else '计划/未实现' }}{% if 'alpha360' in src %} · Qlib 60d×6字段{% endif %}</td></tr>{% endfor %}</table></div>
<div class="card"><h2>1 · 标准因子评价（fullA_v2 · 全样本 · 行业中性 · 非OOS） <span class="tag">factor_eval</span></h2>
<div class="two"><div><table><tr><th>因子</th><th class="num">IC均值</th><th class="num">ICIR</th><th class="num">NW t</th><th class="num">多空</th><th class="num">多空t</th><th class="num">换手</th></tr>
{% for r in eval_rows %}<tr><td>{{r.factor}} <span class="tag gray">fwd_20 · {{r.n_periods}}期</span></td><td class="num">{{ '%+.4f'|format(r.ic_mean) }}</td><td class="num">{{ '%+.2f'|format(r.icir) }}</td><td class="num"><b>{{ '%+.2f'|format(r.newey_west_t) }}</b></td><td class="num">{{ '%+.2f'|format((r.long_short_mean or 0)*100) }}%</td><td class="num">{{ '%+.2f'|format(r.long_short_t) }}</td><td class="num">{{ '%.1f'|format((r.top_decile_turnover or 0)*100) }}%</td></tr>{% endfor %}
</table></div><div><table><tr><th>修正前后</th><th class="num">fullA_v1（TTM失效）</th><th class="num">fullA_v2（修正）</th></tr><tr><td>EP IC / NW t</td><td class="num">+0.0335 / 2.95</td><td class="num"><b>+0.0175 / 1.55</b></td></tr><tr><td>ROE IC / NW t</td><td class="num">旧值偏高</td><td class="num"><b>−0.01235 / −1.13</b></td></tr><tr><td>EP多空t</td><td class="num">1.90</td><td class="num"><b>0.25</b></td></tr></table><div class="small" style="margin-top:8px">EP显著性消失；ROE转负不显著。数据修复后不再支持“EP/ROE强因子”的旧结论。</div></div></div>
<div class="small" style="margin-top:8px">指标：月度信号，fwd_20，winsorize 1/99 → 行业中性 → zscore；IC=Spearman，t=Newey-West(lag5)，换手=top decile月度单边。全样本、未做多重检验；不是OOS。</div></div>
{% if final_sel %}<div class="card"><h2>1.5 · 最终候选（一次性选择：训练期FDR → 2023/后验同号 → 价值相关性聚类） <span class="tag">research only</span></h2>
<div class="two"><div><div class="small">代表因子（{{ final_sel.representatives|length }}个去重代表 / {{ final_sel.n_clusters }}个相关簇）：</div><div class="chips" style="line-height:2">{% for f in final_sel.representatives %}<span class="tag blue">{{f}}</span>{% endfor %}</div>
<div class="small" style="margin-top:6px">训练FDR通过{{ final_sel.train_fdr_pass }} / 候选{{ final_sel.train_candidates }} / 去重簇{{ final_sel.n_clusters }}；Alpha183强制排除；白名单active仍=0。</div></div>
<div><table><tr><th>等权方向复合IC</th><th class="num">IC</th><th class="num">t</th><th class="num">期数</th></tr>{% for k,v in final_sel.composite_ic.items() %}<tr><td>{{k}}</td><td class="num">{{ '%+.4f'|format(v.ic) }}</td><td class="num">{{ '%+.2f'|format(v.t) }}</td><td class="num">{{v.n}}</td></tr>{% endfor %}</table>
{% if composite %}<table style="margin-top:8px"><tr><th>top30等权组合</th><th class="num">净收益</th><th class="num">HS300</th><th class="num">IR</th><th class="num">MDD</th></tr>
<tr><td>2023验证</td><td class="num bad">{{ '%.2f'|format((composite.val_2023.total_net or 0)*100) }}%</td><td class="num">{{ '%.2f'|format((composite.val_2023.total_hs or 0)*100) }}%</td><td class="num">{{ composite.val_2023.ir_hs }}</td><td class="num">{{ '%.2f'|format((composite.val_2023.mdd or 0)*100) }}%</td></tr>
<tr><td>2024–2026（已污染）</td><td class="num">{{ '%.2f'|format((composite.posthoc_2024_2026.total_net or 0)*100) }}%</td><td class="num">{{ '%.2f'|format((composite.posthoc_2024_2026.total_hs or 0)*100) }}%</td><td class="num">{{ composite.posthoc_2024_2026.ir_hs }}</td><td class="num">{{ '%.2f'|format((composite.posthoc_2024_2026.mdd or 0)*100) }}%</td></tr>
<tr><td>全部</td><td class="num bad">{{ '%.2f'|format((composite.all_2023_2026.total_net or 0)*100) }}%</td><td class="num">{{ '%.2f'|format((composite.all_2023_2026.total_hs or 0)*100) }}%</td><td class="num">{{ composite.all_2023_2026.ir_hs }}</td><td class="num">{{ '%.2f'|format((composite.all_2023_2026.mdd or 0)*100) }}%</td></tr></table>
<div class="small" style="margin-top:5px">组合仍失败：因子IC强 ≠ 可交易；换手{{ '%.0f'|format((composite.all_2023_2026.avg_turnover or 0)*100) }}%、成本{{ '%.2f'|format((composite.all_2023_2026.total_cost or 0)*100) }}%。</div>{% endif %}</div></div></div>{% endif %}
{% if v6 %}<div class="card"><h2>1.4 · 复合强化策略 v6（集中度增强 · v5→v6） <span class="tag">research only · 高集中度 · 非白名单</span></h2>
<div class="small"><b>2027-01-01：</b>因子引擎与 v5 完全相同，只改构造：top300→<b>top250</b>、high 10/50→<b>20/80</b>、balanced 5/20→<b>10/35</b>；60 组构造网格已披露（u250 是平台中值，不是网格最高点）。详见 <a href="../docs/复合强化策略_v6_集中度增强.md">复合强化策略 v6</a>（<a href="composite_enhance_v6.html"><b>可视化</b></a> · <a href="composite_enhance_v6.json">JSON</a> · <a href="composite_enhance_v6_trades.csv">trades</a> · <a href="composite_enhance_v6_selections.csv">selections</a>）。</div>
<table style="margin-top:8px"><tr><th>周期 / 档位</th><th class="num">期数</th><th class="num">年化</th><th class="num">月度路径回撤</th><th class="num">v5 年化</th><th class="num">Δ年化</th><th class="num">银行/金融</th><th class="num">DSR</th></tr>
{% for name,v in v6.variants.items() %}{% set a=v.get('all',{}) %}{% set cmp=v6.comparison_to_v5.get(name,{}) %}<tr><td><b>{{name}}</b></td><td class="num">{{a.get('periods','—')}}</td><td class="num">{{ '%.2f'|format((a.get('cagr') or 0)*100) }}%</td><td class="num">{{ '%.2f'|format((v.get('mdd_monthly_path') or 0)*100) }}%</td><td class="num">{{ '%.2f'|format((cmp.get('v5_cagr') or 0)*100) }}%</td><td class="num">{{ '%+.2f'|format((cmp.get('delta_cagr') or 0)*100) }}%</td><td class="num">{{ '%.1f'|format((v.get('concentration',{}).get('bank_avg_weight') or 0)*100) }}/{{ '%.1f'|format((v.get('concentration',{}).get('financial_avg_weight') or 0)*100) }}%</td><td class="num">{{ '%.3f'|format(v.get('dsr')) if v.get('dsr') is not none else '—' }}</td></tr>{% endfor %}</table>
{% set qh = v6.variants.quarterly_high %}{% set qb = v6.variants.quarterly_balanced %}{% set cmph = v6.comparison_to_v5.quarterly_high %}{% set cmpb = v6.comparison_to_v5.quarterly_balanced %}
<div class="small" style="margin-top:6px"><b>2027-01-01 口径修正：</b>持有期改为精确区间总收益，旧 fwd_20 连乘的 31.10% 已作废。<b>收益提升是集中度换来的：</b>quarterly_high 年化 {{ '%.2f'|format((qh.all.cagr or 0)*100) }}%（v5 {{ '%.2f'|format((cmph.v5_cagr or 0)*100) }}%，Δ{{ '%+.2f'|format((cmph.delta_cagr or 0)*100) }}pp）、月度路径回撤 {{ '%.2f'|format((qh.mdd_monthly_path or 0)*100) }}%；quarterly_balanced 年化 {{ '%.2f'|format((qb.all.cagr or 0)*100) }}%（v5 {{ '%.2f'|format((cmpb.v5_cagr or 0)*100) }}%，Δ{{ '%+.2f'|format((cmpb.delta_cagr or 0)*100) }}pp）、回撤 {{ '%.2f'|format((qb.mdd_monthly_path or 0)*100) }}%。高年化档银行平均 55.5%、金融 64.9%，最大单票 20%/行业 80%；修正后网格最高约 26.29%（u220/25-90），v6 未取最高点；DSR 0（70 trials）、2024 主导、2023 仅 4 季且设计受全样本影响、无干净 OOS；白名单 active 仍=0，不进生产。</div></div>{% endif %}
{% if v5 %}<div class="card"><h2>1.5 · 复合强化策略 v5（多周期 · 高年化价值/低波核心） <span class="tag">research only · 非白名单</span></h2>
<div class="small"><b>2027-01-01 修订：</b>与 v4 共享的三处错误（FDR 优先级、BH q 映射、前向收益过滤）已修复；初版 27.23% 等数字作废。改用 value+low_risk 两族（每族最多 3 个通过 FDR 的因子、原始 IC、不做行业中性；每期实际 4–6 个）、年度选因子、top300 float_mcap、top30 市值加权；两档集中度：high 单票≤10%/行业≤50%/每行业≤15 只，balanced 单票≤5%/行业≤20%/每行业≤6 只；覆盖 1M/3M/6M/12M/24M。详见 <a href="../docs/复合强化策略_v5_多周期与高年化.md">复合强化策略 v5</a>（<a href="composite_enhance_v5.html">可视化</a> · <a href="composite_enhance_v5.json">JSON</a> · <a href="composite_enhance_v5_trades.csv">trades</a> · <a href="composite_enhance_v5_selections.csv">selections</a>）。</div>
<table style="margin-top:8px"><tr><th>周期 / 档位</th><th class="num">期数</th><th class="num">累计净</th><th class="num">年化</th><th class="num">Sharpe</th><th class="num">月度路径回撤</th><th class="num">期末回撤</th><th class="num">相对HS300/期</th><th class="num">重抽p HS</th><th class="num">DSR</th><th class="num">2×成本累计</th></tr>
{% for name,v in v5.variants.items() %}{% set a=v.get('all',{}) %}{% set mp = v.get('mdd_monthly_path') %}<tr><td><b>{{name}}</b></td><td class="num">{{a.get('periods','—')}}</td><td class="num">{{ '%.2f'|format((a.get('total') or 0)*100) }}%</td><td class="num">{{ '%.2f'|format((a.get('cagr') or 0)*100) }}%</td><td class="num">{{ '%.2f'|format(a.get('sharpe') or 0) }}</td><td class="num">{{ '%.2f'|format(mp*100) if mp is not none else '—' }}%</td><td class="num">{{ '%.2f'|format((a.get('mdd') or 0)*100) }}%</td><td class="num">{{ '%.2f'|format((a.get('excess_hs_mean') or 0)*100) }}%</td><td class="num">{{ '%.3f'|format(v.get('boot_p_excess_hs')) if v.get('boot_p_excess_hs') is not none else '—' }}</td><td class="num">{{ '%.3f'|format(v.get('dsr')) if v.get('dsr') is not none else '—' }}</td><td class="num">{{ '%.2f'|format((v.get('cost_stress2_all',{}).get('total') or 0)*100) }}%</td></tr>{% endfor %}</table>
{% set v5h = v5.variants.quarterly_high %}{% set v5b = v5.variants.quarterly_balanced %}
<div class="small" style="margin-top:6px"><b>2027-01-01 口径修正：</b>持有期改为精确区间总收益，旧 fwd_20 连乘的 24.75% 已作废。<b>高年化候选 quarterly_high：</b>2023Q1–2026Q4 累计 +{{ '%.2f'|format((v5h.all.total or 0)*100) }}%、年化 {{ '%.2f'|format((v5h.all.cagr or 0)*100) }}%、Sharpe {{ '%.2f'|format(v5h.all.sharpe or 0) }}、月度路径回撤 {{ '%.2f'|format((v5h.mdd_monthly_path or 0)*100) }}%（期末 {{ '%.2f'|format((v5h.all.mdd or 0)*100) }}%）；HS300 +{{ '%.2f'|format((v5h.all.hs300_total or 0)*100) }}%、同池 top300 等权 +{{ '%.2f'|format((v5h.all.pool_total or 0)*100) }}%；相对 HS300 季均 +{{ '%.2f'|format((v5h.all.excess_hs_mean or 0)*100) }}%（t={{ '%.2f'|format(v5h.all.excess_hs_t or 0) }}，boot p={{ '%.3f'|format(v5h.boot_p_excess_hs) }}），相对池 +{{ '%.2f'|format((v5h.all.excess_pool_mean or 0)*100) }}%（t={{ '%.2f'|format(v5h.all.excess_pool_t or 0) }}）；2×成本 +{{ '%.2f'|format((v5h.cost_stress2_all.total or 0)*100) }}%。balanced：年化 {{ '%.2f'|format((v5b.all.cagr or 0)*100) }}%、月度路径回撤 {{ '%.2f'|format((v5b.mdd_monthly_path or 0)*100) }}%（期末 {{ '%.2f'|format((v5b.all.mdd or 0)*100) }}%）、重抽 p={{ '%.3f'|format(v5b.boot_p_excess_hs) }}。<b>修正后高年化只比均衡高 {{ '%.2f'|format(((v5h.all.cagr or 0)-(v5b.all.cagr or 0))*100) }} 个百分点，且高年化回撤更大。风险：银行平均 {{ '%.1f'|format((v5h.concentration.bank_avg_weight or 0)*100) }}%（high）/{{ '%.1f'|format((v5b.concentration.bank_avg_weight or 0)*100) }}%（balanced），金融 {{ '%.1f'|format((v5h.concentration.financial_avg_weight or 0)*100) }}%/{{ '%.1f'|format((v5b.concentration.financial_avg_weight or 0)*100) }}%；2024 贡献最大（high +{{ '%.2f'|format((v5h.yearly['2024'] or 0)*100) }}%）；2023 段仅 4 季且设计受全样本影响；2024–2026 后验、无干净 OOS；DSR {{ '%.3f'|format(v5h.dsr) if v5h.dsr is not none else '—' }}/{{ '%.3f'|format(v5b.dsr) if v5b.dsr is not none else '—' }}；2022/2023 各选 4 个因子且全部 q≤0.10，2024/2025 为 BH-FDR fallback（q 0.265–0.880）；短于 1 个月仅有弱周/双周傅里叶峰且不显著。白名单 active 仍=0，不进生产。</b></div></div>{% endif %}
{% if v4 %}<div class="card"><h2>1.6 · 复合强化策略 v4（2027-01-01 修订后基准） <span class="tag">research only · 非白名单</span></h2>
<div class="small"><b>2027-01-01 修订：</b>FDR 优先级、BH q 映射、持有期前向收益过滤三处错误已修复，旧 +32.52%/7.29% 等数字作废；同日多周期收益口径修正后，v4 数字再次下调。<b>L1</b> 市场状态（HS300趋势+全A breadth20）→ <b>L2</b> 五大家族候选、每族最多取一个通过 FDR 的最优因子（实际每期 2–5 个，hybrid 3–5 个）、状态条件化 → <b>L3</b> top300 float_mcap 大盘代理池、top50、市值加权、单票≤5%、行业≤20%、每行业≤10 只 → <b>L4</b> F 成本 7.5/12.5bp（信号日收盘，精确区间总收益，非严格 T+1）；G/H/C/D 数据缺口明确不编造信号。参考报告 <a href="../docs/复合强化策略_v4_系统重建.md">复合强化策略 v4</a>；数据 <a href="composite_enhance_v4.json">JSON</a>、<a href="composite_enhance_v4_trades.csv">trades</a>、<a href="composite_enhance_v4_selections.csv">selections</a>。</div>
<table style="margin-top:8px"><tr><th>模式</th><th class="num">期数</th><th class="num">累计净</th><th class="num">年化</th><th class="num">Sharpe</th><th class="num">期末回撤</th><th class="num">相对HS300/期</th><th class="num">相对池/期</th><th class="num">重抽p HS</th><th class="num">2×成本累计</th></tr>
{% for name,v in v4.variants.items() %}{% set a=v.get('all',{}) %}<tr><td><b>{{name}}</b></td><td class="num">{{a.get('periods','—')}}</td><td class="num">{{ '%.2f'|format((a.get('total') or 0)*100) }}%</td><td class="num">{{ '%.2f'|format((a.get('cagr') or 0)*100) }}%</td><td class="num">{{ '%.2f'|format(a.get('sharpe') or 0) }}</td><td class="num">{{ '%.2f'|format((a.get('mdd') or 0)*100) }}%</td><td class="num">{{ '%.2f'|format((a.get('excess_hs_mean') or 0)*100) }}%</td><td class="num">{{ '%.2f'|format((a.get('excess_pool_mean') or 0)*100) }}%</td><td class="num">{{ '%.3f'|format(v.get('boot_p_excess_hs')) if v.get('boot_p_excess_hs') is not none else '—' }}</td><td class="num">{{ '%.2f'|format((v.get('cost_stress2_all',{}).get('total') or 0)*100) }}%</td></tr>{% endfor %}</table>
<div class="small" style="margin-top:6px"><b>修复后样本内最好：</b>quarterly/base：2023Q1–2026Q4 累计 +33.12%、年化 7.41%、Sharpe 0.57、期末回撤 −5.93%；相对 HS300 季均 +1.42%（t=0.92，boot p=0.375），相对池 +1.15%（t=0.71）。原设计主候选 annual_update_quarterly/base：累计 +26.62%、年化 6.08%、期末回撤 −7.68%（t=0.60，p=0.556），2023 段 −0.60% vs HS300 −11.38%。<b>不显著、无干净 OOS、2024 贡献大、部分家族方向为负向训练结果；白名单 active 仍=0，不进生产。</b> 期末回撤只基于季/年末点，低估期内回撤；v4 未计算月度路径回撤。旧 v1–v3 复合失败记录仅作审计保留。</div></div>{% endif %}
<div class="card"><h2>2 · 因子注册表（可搜索/筛选） <span class="tag">154条</span></h2>
<div class="controls"><input id="fq" placeholder="搜索因子ID/备注/家族..." autocomplete="off"><select id="fstatus"><option value="">全部状态</option>{% for st,n in status_counts.items() %}<option value="{{st}}">{{ (status_labels.get(st) or st) }}（{{n}}）</option>{% endfor %}</select><select id="fsource"><option value="">全部来源</option>{% for src,n in source_counts.items() %}<option value="{{src}}">{{src}}（{{n}}）</option>{% endfor %}</select><span id="fcount" class="small" style="align-self:center"></span></div>
<div class="tablewrap"><table id="ftable"><thead><tr><th>因子</th><th>来源</th><th>家族</th><th>状态</th><th>审计</th><th>baseline</th><th>方向</th><th class="num">全样本IC（v2 / v1参考）</th><th class="num">t</th><th>备注</th></tr></thead><tbody>
{% for r in rows %}<tr data-status="{{r.status}}" data-source="{{r.source}}" data-search="{{ (r.id ~ ' ' ~ r.family ~ ' ' ~ r.notes ~ ' ' ~ r.audit)|lower }}"><td><b>{{r.id}}</b>{% if r.selected_v3 %} <span class="tag amber">v3曾选</span>{% endif %}</td><td class="mut">{{r.source}}</td><td class="mut">{{r.family}}</td><td><span class="tag {{r.tone}}">{{r.label}}</span>{% if r.final_rep %} <span class="tag blue">最终代表</span>{% elif r.stage2 %} <span class="tag blue">stage2统计候选</span>{% endif %}</td><td class="mut">{{r.audit}}</td><td>{{ '是' if r.baseline else '—' }}</td><td>{{ r.direction if r.direction else '—' }}</td><td class="num {% if r.ttm %}bad{% endif %}">{{r.ic}}</td><td class="num">{{ '%.2f'|format(r.ic_t) if r.ic_t is not none else '—' }}</td><td class="mut" style="max-width:360px">{{r.notes}}</td></tr>{% endfor %}
</tbody></table></div><div class="small" style="margin-top:7px">状态定义：banned=禁用（审计失败）；pending_audit=待审计；legacy_unverified=旧库未审计/仅baseline；planned=计划。白名单见 <a href="../data_lake/factors/factor_whitelist.json">factor_whitelist.json</a>；完整注册表 <a href="../data_lake/factors/FACTOR_REGISTRY.json">FACTOR_REGISTRY.json</a>。</div></div>
<div class="two"><div class="card"><h2>3 · 白名单 / 下一步</h2><ul class="small"><li><b>active = 0</b>：现在不能把任何因子称为“已验证可用”</li><li>109用户因子逐个做<b>截断重算 + PIT + 多重检验</b>后写入白名单；Alpha183已禁</li><li>自建因子需在fullA_v2重算IC/NW/多空/换手；旧v1值仅参考</li><li>计划因子：资产增速、应计、SUE、股息率、支付率、PIT行业、自由流通市值（float_mcap已补代理）</li><li>数据补完后：Qlib/Library 评价 → walk-forward → 干净OOS</li></ul></div>
<div class="card"><h2>4 · 旧库与文档</h2><ul class="small"><li><a href="library.html">旧 219 因子/9族/22文献库（legacy只读）</a>：仅保留，不是 canonical 白名单</li><li><a href="standard.html">标准研究台</a>：数据质量、因子评价、风险/优化、walk-forward、缺口</li><li><a href="../docs/量化库标准化_v1.md">量化库标准化 v1</a> · <a href="../docs/TTM前视审计_2026-12-24.md">TTM前视审计</a> · <a href="../docs/TCN_v3_audit_v1.md">Alpha183审计</a></li><li>重建：<code>python -X utf8 -m quantlab.standard factors</code>；全站：<code>... site</code></li></ul></div></div>
<div class="small" style="margin-top:12px">生成时间 {{ now }} · fullA_v2 · 数据质量门禁 {{ 'PASS' if dq.ok else 'FAIL' }} · 研究用途，不构成投资建议</div>
</div><script>
const q=document.getElementById('fq'), st=document.getElementById('fstatus'), sc=document.getElementById('fsource'), rows=[...document.querySelectorAll('#ftable tbody tr')], cnt=document.getElementById('fcount');
function apply(){const v=(q.value||'').toLowerCase(),s=st.value,c=sc.value;let n=0;rows.forEach(r=>{const ok=(!v||r.dataset.search.includes(v))&&(!s||r.dataset.status===s)&&(!c||r.dataset.source===c);r.style.display=ok?'':'none';if(ok)n++;});cnt.textContent=n+' / '+rows.length+' 条';}
q.addEventListener('input',apply);st.addEventListener('change',apply);sc.addEventListener('change',apply);apply();
</script></body></html>""").render(reg=reg, wl=wl, dq=dq, audit=audit, ext=ext, allaudit=allaudit, repair_audit=repair_audit, repair_v6=repair_v6, sig_enh=sig_enh, mh=mh, frontier=frontier, frontier_portfolio=frontier_portfolio, frontier_rows=frontier_rows, pit_fill=pit_fill, pit_rows=pit_rows, quality_v2=quality_v2, quality_portfolio=quality_portfolio, quality_cycle2=quality_cycle2, accrual=accrual, accrual_portfolio=accrual_portfolio, ic_audit=ic_audit, final_sel=final_sel, composite=composite, v4=v4, v5=v5, v6=v6, eval_rows=eval_rows, rows=rows, status_counts=status_counts, source_counts=source_counts, status_labels=status_labels, now=datetime.now().strftime("%Y-%m-%d %H:%M"))
    out = REPORTS / "factors.html"; out.write_text(html, encoding="utf-8", newline="\n"); inject_file(out, "library"); return str(out)


def main() -> int:
    print("saved", render()); return 0


if __name__ == "__main__":
    raise SystemExit(main())
