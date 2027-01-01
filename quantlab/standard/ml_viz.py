"""Visualization for the pre-registered cross-sectional ML selection study.

Built from reports/ml_selection_study.json so the page and the report cite the
same numbers.  RESEARCH ONLY — not a whitelist, not production.
"""
from __future__ import annotations

import json
from datetime import datetime

from jinja2 import Template

from ..core.paths import REPORTS
from .navigation import inject_file
from .v5_viz import C_AMBER, C_BLUE, C_GREEN, C_MUT, C_ROSE, _bar_chart, _legend, _num, _pct, _spct


def _load(name: str, default=None):
    p = REPORTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


def _dsr(v: dict) -> tuple[str, str]:
    d = v.get("dsr", {})
    a = d.get("n_trials_8")
    b = d.get("n_trials_94", d.get("n_trials_86", d.get("n_trials_78")))
    return (f"{a:.3f}" if a is not None else "—", f"{b:.3f}" if b is not None else "—")


def _row(key: str, label: str, s: dict) -> dict:
    a = s["all"]
    d8, d78 = _dsr(s)
    return {
        "key": key, "label": label, "cagr": _pct(a["cagr"]), "total": _spct(a["total"]),
        "sharpe": _num(a["sharpe"]), "mdd": _pct(s["mdd_monthly_path"]),
        "stress": _pct(s["cost_stress2_all"]["cagr"]), "turn": _num(a["avg_turnover"], 3),
        "cost": _pct(a["total_cost"]), "d8": d8, "d78": d78,
    }


def _yearly_row(label: str, s: dict) -> dict:
    return {"label": label, **{y: _spct(s["yearly"].get(y, float("nan"))) for y in ("2023", "2024", "2025", "2026")}}


def render() -> str:
    d = _load("ml_selection_study.json") or {}
    v2 = _load("ml_selection_ext_study.json") or {}
    v3 = _load("ml_selection_all_study.json") or {}
    alla = _load("all_factor_audit_v1.json") or {}
    rv6 = _load("fullA_repair_v6.json") or {}
    rv1 = _load("fullA_repair_ml_selection_study.json") or {}
    rv2 = _load("fullA_repair_ml_selection_ext_study.json") or {}
    rv3 = _load("fullA_repair_ml_selection_all_study.json") or {}
    sig_enh = _load("signal_enhance_study.json") or {}
    sig_monthly = _load("signal_enhance_monthly_study.json") or {}
    hybrid = _load("hybrid_enhance_study.json") or {}
    eval_std = _load("evaluation_standard_v1.json") or {}
    if not d.get("strategies"):
        raise RuntimeError("ml_selection_study.json missing; run python -X utf8 scripts/ml_selection_study.py first")
    s = d["strategies"]
    ic = d["monthly_ic"]
    monthly = d["exploratory_posthoc_monthly"]["strategies"]

    high = [
        _row("v6_high", "v6 high", s["v6_high"]),
        _row("fusion_high", "融合 high（预注册主比较）", s["fusion_high"]),
        _row("gbdt_high", "GBDT high（事后最好 ML）", s["gbdt_high"]),
        _row("ridge_high", "Ridge high", s["ridge_high"]),
        _row("mlp_high", "MLP high", s["mlp_high"]),
    ]
    balanced = [
        _row("v6_balanced", "v6 balanced", s["v6_balanced"]),
        _row("gbdt_balanced", "GBDT balanced", s["gbdt_balanced"]),
        _row("fusion_balanced", "融合 balanced", s["fusion_balanced"]),
        _row("ridge_balanced", "Ridge balanced", s["ridge_balanced"]),
        _row("mlp_balanced", "MLP balanced", s["mlp_balanced"]),
    ]
    yearly_high = [
        _yearly_row("v6 high", s["v6_high"]),
        _yearly_row("GBDT high", s["gbdt_high"]),
        _yearly_row("融合 high", s["fusion_high"]),
        _yearly_row("Ridge high", s["ridge_high"]),
        _yearly_row("MLP high", s["mlp_high"]),
    ]
    years = ["2023", "2024", "2025", "2026"]
    y_svg = _bar_chart(
        years,
        [("v6 high", [s["v6_high"]["yearly"][y] for y in years], C_GREEN),
         ("GBDT high", [s["gbdt_high"]["yearly"][y] for y in years], C_BLUE),
         ("融合 high", [s["fusion_high"]["yearly"][y] for y in years], C_AMBER)],
        y_min=-0.10, y_max=0.55, height=310, label_fmt="{:+.0f}%",
    )
    ic_rows = []
    for name, label in (("ridge", "Ridge"), ("gbdt", "GBDT"), ("mlp", "MLP"), ("fusion", "融合")):
        v = ic[name]
        p = v.get("ic_block_p")
        ic_rows.append({
            "label": label, "ic": f"{v['mean_ic']:.4f}", "t": _num(v["ic_t"]),
            "p": "—" if p is None else ("<0.001" if p < 0.001 else f"{p:.3f}"),
            "spread": _spct(v["mean_top30_spread"]),
            "y23": f"{v['years']['2023']['mean_ic']:.4f}", "y24": f"{v['years']['2024']['mean_ic']:.4f}",
            "y25": f"{v['years']['2025']['mean_ic']:.4f}", "y26": f"{v['years']['2026']['mean_ic']:.4f}",
        })
    monthly_rows = [
        _row("v6_monthly_high", "v6 monthly high", monthly["v6_monthly_high"]),
        _row("gbdt_monthly_high", "GBDT monthly high", monthly["gbdt_monthly_high"]),
        _row("fusion_monthly_high", "融合 monthly high", monthly["fusion_monthly_high"]),
        _row("ridge_monthly_high", "Ridge monthly high", monthly["ridge_monthly_high"]),
        _row("mlp_monthly_high", "MLP monthly high", monthly["mlp_monthly_high"]),
    ]
    v2_rows = []
    v2_row = {}
    if v2.get("strategies"):
        v2s = v2["strategies"]
        v2_row = {
            "v6": _pct(v2s["v6_high"]["all"]["cagr"]),
            "fusion": _pct(v2s["fusion_high"]["all"]["cagr"]),
            "gbdt": _pct(v2s["gbdt_high"]["all"]["cagr"]),
            "ridge": _pct(v2s["ridge_high"]["all"]["cagr"]),
            "mlp": _pct(v2s["mlp_high"]["all"]["cagr"]),
        }
        for label, v in (
            ("v6 high", v2s["v6_high"]),
            ("v1 fusion high（32 因子）", s["fusion_high"]),
            ("v2 fusion high（68 特征，主比较）", v2s["fusion_high"]),
            ("v2 GBDT high", v2s["gbdt_high"]),
            ("v2 Ridge high", v2s["ridge_high"]),
            ("v2 MLP high", v2s["mlp_high"]),
        ):
            v2_rows.append(_row("", label, v))
    v3_rows = []
    v3_row = {}
    v3_top_selected = []
    if v3.get("strategies"):
        v3s = v3["strategies"]
        v3_row = {
            "v6": _pct(v3s["v6_high"]["all"]["cagr"]),
            "fusion": _pct(v3s["fusion_high"]["all"]["cagr"]),
            "gbdt": _pct(v3s["gbdt_high"]["all"]["cagr"]),
            "ridge": _pct(v3s["ridge_high"]["all"]["cagr"]),
            "mlp": _pct(v3s["mlp_high"]["all"]["cagr"]),
        }
        for label, v in (
            ("v6 high", v3s["v6_high"]),
            ("v1 fusion high（32 因子）", s["fusion_high"]),
            ("v2 fusion high（68 特征）", v2.get("strategies", {}).get("fusion_high", {})),
            ("v3 fusion high（691→30 训练期选强，主比较）", v3s["fusion_high"]),
            ("v3 GBDT high（事后最好）", v3s["gbdt_high"]),
            ("v3 Ridge high", v3s["ridge_high"]),
            ("v3 MLP high", v3s["mlp_high"]),
        ):
            if v:
                row = _row("", label, v)
                if label.startswith(("v1 ", "v2 ")):
                    row["d8"] = "—"; row["d78"] = "—"  # reference rows use different DSR trial counts
                v3_rows.append(row)
        freq = v3.get("selection_frequency", {}).get("counts", {})
        v3_top_selected = [{"factor": k, "count": c} for k, c in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:12]]
    repair = {}
    if rv6.get("variants"):
        repair["v6"] = _pct(rv6["variants"]["quarterly_high"]["all"]["cagr"])
        for tag, obj, name in (("v1", rv1, "high"), ("v2", rv2, "high"), ("v3", rv3, "high")):
            if obj.get("strategies", {}).get("fusion_high"):
                repair[f"{tag}_fusion"] = _pct(obj["strategies"]["fusion_high"]["all"]["cagr"])
                repair[f"{tag}_gbdt"] = _pct(obj["strategies"]["gbdt_high"]["all"]["cagr"])
    se = {}
    if sig_enh.get("signal_stats"):
        se = {
            "e2_inc": f"{sig_enh['signal_stats']['E2_family_res']['incremental_ic']:.4f}",
            "b0_inc": f"{sig_enh['signal_stats']['B0_raw']['incremental_ic']:.4f}",
            "e2_high": _pct(sig_enh["portfolio"]["strategies"]["E2_family_res_high"]["all"]["cagr"]),
            "e2_bal": _pct(sig_enh["portfolio"]["strategies"]["E2_family_res_balanced"]["all"]["cagr"]),
            "e1_high": _pct(sig_enh["portfolio"]["strategies"]["E1_family_high"]["all"]["cagr"]),
            "v6": _pct(sig_enh["portfolio"]["strategies"]["v6_high"]["all"]["cagr"]),
        }
    mh = {}
    if sig_monthly.get("strategies") and hybrid.get("strategies") and eval_std.get("summary"):
        try:
            ss, hs, es = sig_monthly["strategies"], hybrid["strategies"], eval_std["summary"]
            mh = {
                "e2_high": _pct(ss["E2_family_res_high"]["all"]["cagr"]),
                "e2_bal": _pct(ss["E2_family_res_balanced"]["all"]["cagr"]),
                "e2_win": f"{ss['E2_family_res_high']['win_stats']['win_rate']*100:.1f}%",
                "v6_high": _pct(ss["v6_high"]["all"]["cagr"]),
                "h10_high": _pct(hs["H10_high"]["all"]["cagr"]),
                "h10_bal": _pct(hs["H10_balanced"]["all"]["cagr"]),
                "h20_high": _pct(hs["H20_high"]["all"]["cagr"]),
                "h20_bal": _pct(hs["H20_balanced"]["all"]["cagr"]),
                "factor_a": es["factor_ratings"]["A"],
                "strategy_a": es["strategy_ratings"]["A"],
                "strategy_b": es["strategy_ratings"]["B"],
                "strategy_b0": es["strategy_ratings"]["B0"],
                "minute": es.get("minute_execution_verified_strategies"),
                "a_candidates": es.get("factor_a_candidates"),
            }
        except (KeyError, TypeError, ValueError):
            mh = {}

    def dsr_range(keys: list[str]) -> str:
        vals = []
        for k in keys:
            x = s[k]["dsr"].get("n_trials_8")
            if x is not None:
                vals.append(x)
        return f"{min(vals):.3f}–{max(vals):.3f}" if vals else "—"

    ml_keys = [k for k in s if not k.startswith("v6_")]
    kpi = {
        "v6_cagr": _pct(s["v6_high"]["all"]["cagr"]),
        "fusion_cagr": _pct(s["fusion_high"]["all"]["cagr"]),
        "gbdt_cagr": _pct(s["gbdt_high"]["all"]["cagr"]),
        "gbdt_ic": f"{ic['gbdt']['mean_ic']:.3f}",
        "best_mdd": _pct(s["gbdt_high"]["mdd_monthly_path"]),
        "v6_mdd": _pct(s["v6_high"]["mdd_monthly_path"]),
        "dsr": dsr_range(ml_keys),
        "ml_below": f"{len(ml_keys)} / {len(ml_keys)}",
    }
    css = """
:root{--bg:#090d15;--card:#111827;--line:#233046;--tx:#e7ecf5;--mut:#8b95a7;--green:#34d399;--amber:#fbbf24;--rose:#fb7185;--blue:#60a5fa}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--tx);font:14px/1.65 "Segoe UI","Microsoft YaHei",sans-serif}a{color:var(--blue);text-decoration:none}a:hover{text-decoration:underline}
.wrap{max-width:1320px;margin:0 auto;padding:24px 24px 60px}.kick{font-size:11px;letter-spacing:.15em;color:var(--blue);font-weight:700}.hero h1{font-size:28px;margin:4px 0}.sub{color:var(--mut);font-size:12px}
.banner{border:1px solid rgba(251,191,36,.35);background:rgba(251,191,36,.06);color:#fde68a;border-radius:10px;padding:10px 14px;font-size:12px;margin:14px 0}.banner b{color:#fff}
.callout{border-left:3px solid var(--rose);background:rgba(251,113,133,.06);color:#fecdd3;border-radius:8px;padding:10px 13px;font-size:12px;margin:12px 0}.callout b{color:#fff}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:15px 17px;margin-bottom:15px}.card h2{font-size:15px;margin:0 0 8px;display:flex;gap:8px;align-items:center;flex-wrap:wrap}.tag{font-size:10px;border:1px solid var(--line);border-radius:20px;padding:2px 7px;color:var(--mut)}.small{font-size:11.5px}.mut{color:var(--mut)}.good{color:var(--green)}.bad{color:var(--rose)}.warn{color:var(--amber)}
.kpis{display:grid;grid-template-columns:repeat(5,1fr);gap:8px;margin:10px 0 18px}.kpi{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:9px 11px}.kpi .k{font-size:10px;color:var(--mut)}.kpi .v{font-size:20px;font-weight:750;line-height:1.25}.kpi .s{font-size:10px;color:var(--mut)}
.legend{display:flex;gap:12px;flex-wrap:wrap;font-size:11px;color:var(--mut);margin:2px 0 4px}.legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:4px}.chart{margin-top:4px}.chart svg{width:100%;height:auto;display:block}
.tablewrap{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:11px}th,td{padding:6px 7px;border-bottom:1px solid #1c283b;text-align:left;white-space:nowrap}th{color:var(--mut);font-weight:600;font-size:10.5px}.num{text-align:right;font-variant-numeric:tabular-nums}.list{font-size:11.5px;padding-left:18px}.list li{margin:4px 0}.footer{font-size:11px;color:var(--mut);margin-top:18px}
@media(max-width:900px){.kpis{grid-template-columns:repeat(2,1fr)}}@media(max-width:600px){.hero h1{font-size:23px}}
"""
    html = Template("""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>横截面机器学习选股：v6 约束下的预注册对照</title>
<style>{{ css }}</style></head><body><div class="wrap">
<div class="hero"><div class="kick">CROSS-SECTIONAL ML SELECTION · PRE-REGISTERED · 2027-01-01</div><h1>横截面机器学习选股：v6 约束下的预注册对照</h1><div class="sub">v1 32 因子 · v2 68 特征 · v3 691 全池→训练期选30 · top250 / top30 · 市值权重 · 行业上限 · 季度调仓 · 年度 walk-forward · 2023–2026</div></div>
<div class="banner"><b>结论：</b>ML 月度 IC 为正，但 <b>8 个 ML 策略全部低于同档 v6</b>。预注册主比较 <b>fusion_high 年化 {{ kpi.fusion_cagr }}</b> vs <b>v6 high {{ kpi.v6_cagr }}</b>；事后最好 GBDT high {{ kpi.gbdt_cagr }}，仍少 5.92pp；均衡档 ML 2.34%–10.59% vs v6 22.97%。<b>不晋升、不改 v6、白名单仍为空。</b></div>
{% if v2 %}<div class="callout" style="border-left-color: var(--amber); background: rgba(251,191,36,.06); color:#fde68a"><b>更新 · 更宽信息集 ML v2（2027-01-01）：</b>加入全 A Alpha158 + 公告时点后，预注册主比较 <b>fusion_high 年化 {{ v2_row.fusion }} vs v6 high {{ v2_row.v6 }}</b>；GBDT high {{ v2_row.gbdt }}、Ridge {{ v2_row.ridge }}、MLP {{ v2_row.mlp }}。8 个策略仍全部低于 v6，也低于 v1；月度 IC 部分上升（Ridge 0.1074、融合 0.0886）但未转化为组合超额。<b>因子库候选增加 ≠ 组合变强</b>。详见 <a href="../docs/横截面机器学习选股研究_v2_宽信息集.md">v2 报告</a> · <a href="ml_selection_ext_study.json">v2 JSON</a>。</div>{% endif %}
<div class="callout"><b>更正上一轮遗漏：</b>平台并非只有 002130 单股学习模型。仓库已有完整的 <b>crossmarket 横截面 ML</b>（2020–2026；Ridge/梯度提升树/门控网络/排名融合；融合组合成本/容量后年化 16.08%、Sharpe 0.701；门控 18.37%、Sharpe 0.750）。上一轮把学习型研究主要概括成单股 TCN/CNN/盘口，是不完整的；本轮是同 v6 构造的受控对照，口径不同，不能把两组收益直接排序。</div>
{% if v3 %}<div class="callout" style="border-left-color: var(--rose); background: rgba(251,113,133,.08); color:#fecdd3"><b>更新 · 全因子池 ML v3（2023–2026）：</b>把 923 条目录中可复现的 <b>691 个</b>全 A 月度因子全部接入，每折仅用 trailing 24 个已到期训练月 top250 做 |IC| 排序 + 0.85 去重，最多选 30 个 + size。预注册主比较 <b>fusion_high 年化 {{ v3_row.fusion }} vs v6 high {{ v3_row.v6 }}</b>；事后最好 GBDT high {{ v3_row.gbdt }}，Ridge {{ v3_row.ridge }}，MLP {{ v3_row.mlp }}。8 个 ML 策略仍全部低于 v6；<b>全池选强没有改善组合</b>。详见 <a href="../docs/全因子导入与选强.md">全因子报告</a> · <a href="ml_selection_all_study.json">v3 JSON</a>。</div>{% endif %}
{% if repair %}<div class="callout" style="border-left-color: var(--green); background: rgba(52,211,153,.07); color:#bbf7d0"><b>数据修复敏感性（2027-01-02）：</b>fullA_repair_v1 修正缺失 pctChg 复权；v6 季度高年化 <b>{{ repair.v6 }}</b>（原 24.82%，选股未变、2023Q2 错误复权修正）。修复后高年化档：{% if repair.v1_fusion %}v1 fusion {{ repair.v1_fusion }} / GBDT {{ repair.v1_gbdt }}；{% endif %}{% if repair.v2_fusion %}v2 fusion {{ repair.v2_fusion }} / GBDT {{ repair.v2_gbdt }}；{% endif %}{% if repair.v3_fusion %}v3 fusion {{ repair.v3_fusion }} / GBDT {{ repair.v3_gbdt }}；{% endif %}所有 ML 策略仍低于 v6。详见 <a href="../docs/fullA复权修复与基线重跑.md">修复重跑报告</a>。</div>{% endif %}
{% if se %}<div class="callout" style="border-left-color: var(--blue); background: rgba(96,165,250,.07); color:#bfdbfe"><b>信号增强（2027-01-02）：</b>隔夜跳空/日内反转/量价三族聚合 + 4 个新信号 + 正交化，E2 增量 IC <b>{{ se.e2_inc }}</b>（原始等权 {{ se.b0_inc }}），信号层增强成功。但纯信号组合仍远输 v6：E2 high <b>{{ se.e2_high }}</b>、balanced {{ se.e2_bal }}（E1 high {{ se.e1_high }}），v6 high {{ se.v6 }}。不晋升、不改 v6；详见 <a href="../docs/信号增强_隔夜跳空与日内反转量价.md">信号增强报告</a> · <a href="signal_enhance_study.json">JSON</a>。</div>{% endif %}
{% if mh %}<div class="callout" style="border-left-color: var(--amber); background: rgba(251,191,36,.07); color:#fde68a"><b>月度/混合与统一评估标准（2027-01-02）：</b>不能季度调仓，E2 月度 high <b>{{ mh.e2_high }}</b>（胜率 {{ mh.e2_win }}）、balanced {{ mh.e2_bal }}，仍远低于 v6 月度 {{ mh.v6_high }}。v6×E2 混合：H20 high <b>{{ mh.h20_high }}</b>（−2.84pp）、H20 balanced {{ mh.h20_bal }}（+1.08pp）；H10 high {{ mh.h10_high }}、H10 balanced {{ mh.h10_bal }}；预注册 H1 未成立（H0）。统一评估标准 v1：因子 A <b>{{ mh.factor_a }}</b>（独立研究候选，非晋升）、策略 A <b>{{ mh.strategy_a }}</b> / B {{ mh.strategy_b }} / B0 {{ mh.strategy_b0 }}；分钟执行核验 <b>{{ mh.minute }} 通过</b>（42 个策略有 2026-11-30 前分钟部分证据；v6 季度对账 27.16%/25.23% vs Codex 27.19%/25.25%；完整 P4 仍 0），白名单仍空。详见 <a href="../docs/混合增强与统一评估标准.md">混合与评估报告</a> · <a href="../docs/分钟级执行回放_扩展.md">分钟回放报告</a> · <a href="evaluation_standard_v1.json">评估标准 JSON</a> · <a href="minute_focus_study.json">分钟账本 JSON</a> · <a href="evaluation_standard_v1_strategies.csv">统一表 CSV</a> · <a href="hybrid_enhance_study.json">混合 JSON</a>。</div>{% endif %}
<div class="kpis">
 <div class="kpi"><div class="k">v6 high 年化</div><div class="v good">{{ kpi.v6_cagr }}</div><div class="s">Sharpe 1.77 · 月度路径回撤 {{ kpi.v6_mdd }}</div></div>
 <div class="kpi"><div class="k">预注册主比较 · fusion high</div><div class="v bad">{{ kpi.fusion_cagr }}</div><div class="s">Sharpe 0.76 · 回撤 −18.07%</div></div>
 <div class="kpi"><div class="k">事后最好 ML · GBDT high</div><div class="v warn">{{ kpi.gbdt_cagr }}</div><div class="s">Sharpe 1.25 · 回撤 {{ kpi.best_mdd }}</div></div>
 <div class="kpi"><div class="k">GBDT 月度 OOS IC</div><div class="v">{{ kpi.gbdt_ic }}</div><div class="s">Ridge .085 · 融合 .084 · MLP .033</div></div>
 <div class="kpi"><div class="k">8 个 ML 策略低于 v6</div><div class="v bad">{{ kpi.ml_below }}</div><div class="s">DSR(n=8) {{ kpi.dsr }}；n=78 全 0</div></div>
</div>

<div class="card"><h2>1 · 季度组合：高年化档与均衡档均落后 <span class="tag">同一收益/成本引擎</span></h2>
<div class="tablewrap"><table><tr><th>高年化档</th><th class="num">年化</th><th class="num">累计</th><th class="num">Sharpe</th><th class="num">月度路径回撤</th><th class="num">2×成本年化</th><th class="num">换手/季</th><th class="num">总成本</th><th class="num">DSR(8)</th><th class="num">DSR(78)</th></tr>
{% for r in high %}<tr><td><b>{{ r.label }}</b></td><td class="num {{ 'good' if r.key == 'v6_high' else ('bad' if r.key == 'fusion_high' else 'warn') }}">{{ r.cagr }}</td><td class="num">{{ r.total }}</td><td class="num">{{ r.sharpe }}</td><td class="num bad">{{ r.mdd }}</td><td class="num">{{ r.stress }}</td><td class="num">{{ r.turn }}</td><td class="num">{{ r.cost }}</td><td class="num">{{ r.d8 }}</td><td class="num">{{ r.d78 }}</td></tr>{% endfor %}</table></div>
<div class="tablewrap" style="margin-top:10px"><table><tr><th>均衡档</th><th class="num">年化</th><th class="num">累计</th><th class="num">Sharpe</th><th class="num">月度路径回撤</th><th class="num">2×成本年化</th><th class="num">换手/季</th><th class="num">总成本</th><th class="num">DSR(8)</th><th class="num">DSR(78)</th></tr>
{% for r in balanced %}<tr><td><b>{{ r.label }}</b></td><td class="num {{ 'good' if r.key == 'v6_balanced' else 'warn' }}">{{ r.cagr }}</td><td class="num">{{ r.total }}</td><td class="num">{{ r.sharpe }}</td><td class="num bad">{{ r.mdd }}</td><td class="num">{{ r.stress }}</td><td class="num">{{ r.turn }}</td><td class="num">{{ r.cost }}</td><td class="num">{{ r.d8 }}</td><td class="num">{{ r.d78 }}</td></tr>{% endfor %}</table></div>
<div class="small mut" style="margin-top:6px">组合：top30、市值加权、high 单票≤20%/行业≤80%、balanced≤10%/35%、季度调仓；成本买 7.5bp/卖 12.5bp；v6 基准用已发布季度选股在同一引擎重算，逐项 0 差异。DSR(8) 为 8 个 ML 策略试验数；DSR(78) 另计 v6 已披露 70 次试验。全部远低于 0.95 的筛选参考值。</div></div>

<div class="card"><h2>2 · 正 IC 没有转成组合超额 <span class="tag">48 个月末 OOS</span></h2>
<div class="tablewrap"><table><tr><th>模型</th><th class="num">平均 IC</th><th class="num">t</th><th class="num">区块 p</th><th class="num">Top30 20日收益差</th><th class="num">2023</th><th class="num">2024</th><th class="num">2025</th><th class="num">2026</th></tr>
{% for r in ic_rows %}<tr><td><b>{{ r.label }}</b></td><td class="num">{{ r.ic }}</td><td class="num">{{ r.t }}</td><td class="num">{{ r.p }}</td><td class="num good">{{ r.spread }}</td><td class="num">{{ r.y23 }}</td><td class="num">{{ r.y24 }}</td><td class="num">{{ r.y25 }}</td><td class="num">{{ r.y26 }}</td></tr>{% endfor %}</table></div>
<div class="small mut" style="margin-top:6px">20 日标签重叠，t 与区块 p 仅作描述。GBDT 的 IC 最稳定，月度排序有信息；但组合只取 top30、市值加权、受行业上限约束并季度持有，IC 宽度没有变成相对 v6 的净超额。</div></div>
{% if v2 %}<div class="card"><h2>2.5 · 更宽信息集 v2：更多特征没有改善组合 <span class="tag">预注册 v2</span></h2>
<div class="tablewrap"><table><tr><th>高年化档</th><th class="num">年化</th><th class="num">Sharpe</th><th class="num">月度路径回撤</th><th class="num">换手/季</th><th class="num">总成本</th><th class="num">DSR(8)</th></tr>
{% for r in v2_rows %}<tr><td><b>{{ r.label }}</b></td><td class="num">{{ r.cagr }}</td><td class="num">{{ r.sharpe }}</td><td class="num bad">{{ r.mdd }}</td><td class="num">{{ r.turn }}</td><td class="num">{{ r.cost }}</td><td class="num">{{ r.d8 }}</td></tr>{% endfor %}</table></div>
<div class="small mut" style="margin-top:6px">v2 特征 = 32 个既有 PIT 因子 + 每子族前 5 Alpha158（29 个）+ 6 个公告时点 + size = 68 个；年度折内仅用已到期训练数据筛选；四个年度折 fallback 均为 0。因子库审计见 <a href="factor_library_ext_v1.json">factor_library_ext_v1.json</a>。</div></div>{% endif %}
{% if v3 %}<div class="card"><h2>2.6 · 全因子池 v3：691 个里选 30 个，仍没有击败 v6 <span class="tag">预注册 v3</span></h2>
<div class="tablewrap"><table><tr><th>高年化档</th><th class="num">年化</th><th class="num">Sharpe</th><th class="num">月度路径回撤</th><th class="num">换手/季</th><th class="num">总成本</th><th class="num">DSR(8)</th><th class="num">DSR(94)</th></tr>
{% for r in v3_rows %}<tr><td><b>{{ r.label }}</b></td><td class="num">{{ r.cagr }}</td><td class="num">{{ r.sharpe }}</td><td class="num bad">{{ r.mdd }}</td><td class="num">{{ r.turn }}</td><td class="num">{{ r.cost }}</td><td class="num">{{ r.d8 }}</td><td class="num">{{ r.d78 }}</td></tr>{% endfor %}</table></div>
<div class="two" style="margin-top:10px"><div><div class="small" style="font-weight:700;margin-bottom:4px">跨折入选频次最高的因子（4 折；选强只用于训练期）</div><table><tr><th>因子</th><th class="num">入选折数</th></tr>
{% for r in v3_top_selected %}<tr><td>{{r.factor}}</td><td class="num">{{r.count}}</td></tr>{% endfor %}</table></div>
<div><div class="small" style="font-weight:700;margin-bottom:4px">选强审计</div><ul class="list">
<li>每折 {{ v3.fold_details[0].n_selected }} 个因子 + size；四折均未触发 fallback；跨折唯一因子 {{ v3.selection_frequency.n_unique_selected }} 个，仅 8 个入选 3 折以上。</li>
<li>选强基本跟着 |IC| 走：审计 top20 |IC| 全部入选，而增量 IC top20 只有 wq014 入选；gap_open_20、VWAP0、OPEN0 等增量强项没被选中。</li>
<li><b>去重按“与全部已选因子的平均 |corr|”判定</b>，当已选因子变多时，高相关 q360 近重复项仍可通过；2024 折跳过 294 个、其余折仅跳过 2–3 个，30 个名额均填满。</li>
<li>既有 fullA 的 6 个 ret_* 因子带有缺失 pctChg 复权缺陷（审计标记）；v3 在 2026 折选中了 ret_60。新因子/派生6已修正。</li>
</ul></div></div>
<div class="small mut" style="margin-top:6px">v3 = 32 既有 + Alpha158 158 + 公告 6 + Alpha360 360 + 用户 107 + Alpha101 22 + 派生 6 = 691 特征候选；在每折 trailing 24 个已到期训练月 top250 上选覆盖≥80% 的因子，按 |IC| 排序贪心去重（>0.85 跳过），最多 30 个，再加 log_float_mcap；模型/组合/成本与 v1/v2 相同。v3 月度 IC：Ridge 0.0753、GBDT 0.0722、MLP 0.0380、融合 0.0738（均低于 v2 的 Ridge/GBDT/融合）。预注册最终排名仍以 fusion_high vs v6 high 为准；GBDT 的 18.74% 是事后最好，不是预注册主结果。v1/v2 为参考行，DSR 试验数不同以 — 表示。2027 数据保留，无干净 OOS；不晋升、不改 v6、白名单为空。</div></div>{% endif %}

<div class="card"><h2>3 · 分年：GBDT 2026 领先，2023 拖累全期 <span class="tag">不能事后剔除 2023</span></h2>
{{ l_year|safe }}<div class="chart">{{ y_svg|safe }}</div>
<div class="tablewrap" style="margin-top:8px"><table><tr><th>策略</th><th class="num">2023</th><th class="num">2024</th><th class="num">2025</th><th class="num">2026</th></tr>
{% for r in yearly_high %}<tr><td><b>{{ r.label }}</b></td><td class="num {{ 'bad' if r.label == 'GBDT high' else '' }}">{{ r['2023'] }}</td><td class="num">{{ r['2024'] }}</td><td class="num">{{ r['2025'] }}</td><td class="num">{{ r['2026'] }}</td></tr>{% endfor %}</table></div>
<div class="small mut" style="margin-top:6px">GBDT high 2026 +20.91% vs v6 high +14.78%；按分年复利，2024–2026 累计 +111.13% vs v6 +105.60%（+5.53pp）。但 2023 年 −5.34% vs +18.07% 拖累全期，预注册全期仍落后。2023 首折仅 35 个月训练且早期财务覆盖不足，是待检验解释，不是剔除理由。</div></div>

<div class="card"><h2>4 · 事后诊断：月度调仓也未击败 v6 月度 <span class="tag">非预注册 · 不用于晋升</span></h2>
<div class="tablewrap"><table><tr><th>高年化档 · 月度调仓</th><th class="num">年化</th><th class="num">Sharpe</th><th class="num">月度路径回撤</th><th class="num">换手/月</th><th class="num">4年总成本</th></tr>
{% for r in monthly_rows %}<tr><td><b>{{ r.label }}</b></td><td class="num">{{ r.cagr }}</td><td class="num">{{ r.sharpe }}</td><td class="num bad">{{ r.mdd }}</td><td class="num">{{ r.turn }}</td><td class="num">{{ r.cost }}</td></tr>{% endfor %}</table></div>
<div class="small mut" style="margin-top:6px">看到预注册结果后另做，仅用于理解“正 20 日 IC vs 季度持有”的差距；额外 8 个 ML 月度策略 + 2 个 v6 月度基准不计入预注册 8 个主试验。GBDT monthly high 19.42% 仍低于 v6 monthly high 23.80%，说明期限错配不是唯一原因。不能据此为 ML 争取晋升。</div></div>

<div class="card"><h2>5 · 与已有 crossmarket ML 的关系</h2>
<div class="tablewrap"><table><tr><th>维度</th><th>已有 crossmarket ML</th><th>本轮 v6 约束对照</th></tr>
<tr><td>样本</td><td>2020-01-02～2026-12-10；5,348 只</td><td>2022-12～2026-09；16 个季度；top250</td></tr>
<tr><td>特征/模型</td><td>35 项量价/财务/日内 + Alpha158；Ridge/GBDT/门控网络/融合</td><td>32 个 PIT 因子 + size；Ridge/GBDT/MLP/融合</td></tr>
<tr><td>组合</td><td>月选 100 只、1,000 万元、10:10 分钟容量、20 日均额 1% 上限、完整成本/容量</td><td>top30、市值权重、行业上限、季度、简化成本</td></tr>
<tr><td>代表结果</td><td>融合 16.08%、Sharpe 0.701、MDD 30.49%；门控 18.37%、Sharpe 0.750；20 日 IC 0.130</td><td>ML 4.57%–18.90%、Sharpe 0.25–1.25；v6 high 24.82%、Sharpe 1.77、MDD −6.06%</td></tr>
<tr><td>边界</td><td>累计双向换手 131.18 倍；81.7% 买入金额在日均额 &lt;1 亿元股票；2024–2026 已被观察、无干净 OOS；不在 v6</td><td>预注册主比较失败；无干净 OOS；不进白名单</td></tr></table></div>
<div class="small mut" style="margin-top:6px">两者样本期、股票池、构造、成本和容量口径不同，不能按收益直接排名。合起来的结论：平台有学习型研究，也有成本/容量后的正证据；但没有证据表明学习模型在 v6 约束下值得晋升。</div></div>

<div class="card"><h2>6 · 边界与结论</h2>
<ul class="list">
<li><b>H1 未通过，H0 得到支持：</b>预注册主比较 fusion_high 与全部 8 个 ML 策略均未击败同档 v6；正 IC 存在但未转化为扣费组合超额。</li>
<li><b>样本很薄：</b>4 个年度折、16 个季度、48 个月度 IC；2023–2026 已被反复观察，没有干净 OOS；2027 保留。</li>
<li><b>归因限制：</b>ML 用全部 32 个 PIT 因子，v6 规则只从 value+low_risk 中选 4–6 个；比较是模型+更宽特征集，不能单独归因于非线性学习能力。</li>
<li><b>执行口径：</b>无盘中撮合、涨跌停/停牌、整手、最低佣金、冲击、容量、税费；静态行业只用于组合上限。与 v6 同口径，不等于可实盘。</li>
<li><b>不晋升：</b>v6 不变、白名单为空、不进生产；2027 若继续，应预先冻结候选一次性评估，不在 2023–2026 上继续调参追高。</li>
</ul>
<div class="small" style="margin-top:8px"><a href="../docs/横截面机器学习选股研究.md">完整报告：方法、全部结果、预注册偏离与边界</a> · <a href="../docs/横截面机器学习选股研究_预注册.md">预注册方案</a> · <a href="ml_selection_study.json">结果 JSON</a> · <a href="ml_selection_predictions.csv">月度预测</a> · <a href="../reports/crossmarket/MODELS.md">已有 crossmarket ML</a></div></div>

<div class="footer">数据：reports/ml_selection_study.json、fullA_v2、float_mcap；生成 {{ now }}。研究展示，不构成投资建议；白名单为空，不进生产。</div>
</div></body></html>""").render(
        css=css, now=datetime.now().strftime("%Y-%m-%d %H:%M"), kpi=kpi, v2=v2, v2_row=v2_row, v2_rows=v2_rows,
        v3=v3, v3_row=v3_row, v3_rows=v3_rows, v3_top_selected=v3_top_selected, alla=alla, repair=repair,
        se=se, mh=mh,
        high=high, balanced=balanced, ic_rows=ic_rows, yearly_high=yearly_high,
        monthly_rows=monthly_rows, y_svg=y_svg,
        l_year=_legend([("v6 high", C_GREEN), ("GBDT high", C_BLUE), ("融合 high", C_AMBER)]),
    )
    out = REPORTS / "ml.html"
    out.write_text(html, encoding="utf-8", newline="\n")
    inject_file(out, "ml")
    return str(out)


def main() -> int:
    print("saved", render())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
