"""Render reports/wealth.html and refresh the wealth evaluation layer.

The page is an evaluation / market-structure dashboard, not a strategy page.
It is intentionally placed under the canonical evaluation architecture (Qlib-
style separation of data, alpha, portfolio/backtest and evaluation) and never
feeds the alpha factor registry or production whitelist.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from jinja2 import Template

from . import OUT, ROOT
from .contracts import layer_status, write_status

DASHBOARD = ROOT / "reports" / "wealth.html"


def _flag(v) -> str:
    return "是" if str(v).strip().lower() in ("true", "1", "yes") else "否"


def _bool_series(s: pd.Series) -> pd.Series:
    return s.map(lambda v: False if pd.isna(v) else str(v).strip().lower() in ("true", "1", "yes"))


def _pct(v, digits=1) -> str:
    if pd.isna(v):
        return "—"
    return f"{float(v) * 100:+.{digits}f}%"


def _pct_abs(v, digits=1) -> str:
    if pd.isna(v):
        return "—"
    return f"{float(v) * 100:.{digits}f}%"


def _svg_hhi(monthly: pd.DataFrame) -> str:
    d = monthly.copy()
    d["ym"] = d["ym"].astype(str)
    d = d.sort_values("ym")
    vals = d[["hhi_mcap", "hhi_amt20"]].apply(pd.to_numeric, errors="coerce")
    lo = float(np.nanmin(vals.to_numpy()))
    hi = float(np.nanmax(vals.to_numpy()))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return ""
    lo -= 0.002
    hi += 0.002
    W, H, pad = 1000, 230, 38
    n = len(d)

    def pts(col):
        out = []
        for i, v in enumerate(vals[col]):
            if not np.isfinite(v):
                continue
            x = pad + i * (W - 2 * pad) / max(1, n - 1)
            y = H - pad - (v - lo) / (hi - lo) * (H - 2 * pad)
            out.append(f"{x:.1f},{y:.1f}")
        return " ".join(out)

    ticks = "".join(
        f'<text x="4" y="{H - pad - (v - lo) / (hi - lo) * (H - 2 * pad) + 4:.0f}" fill="#8b95a7" font-size="10">{v:.3f}</text>'
        for v in np.linspace(lo, hi, 5)
    )
    xlabels = []
    for i, ym in enumerate(d["ym"]):
        if str(ym).endswith("-01") or i == 0:
            x = pad + i * (W - 2 * pad) / max(1, n - 1)
            xlabels.append(f'<text x="{x:.0f}" y="{H - 8}" fill="#8b95a7" font-size="10" text-anchor="middle">{str(ym)[:4]}</text>')
    return (
        f'<svg viewBox="0 0 {W} {H}" width="100%" height="230" role="img" aria-label="行业集中度历史">'
        f'<line x1="{pad}" y1="{H - pad}" x2="{W - pad}" y2="{H - pad}" stroke="#2a3140"/>'
        f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{H - pad}" stroke="#2a3140"/>'
        f'{ticks}{"".join(xlabels)}'
        f'<polyline fill="none" stroke="#60a5fa" stroke-width="2" points="{pts("hhi_mcap")}"/>'
        f'<polyline fill="none" stroke="#fbbf24" stroke-width="1.8" stroke-dasharray="5 3" points="{pts("hhi_amt20")}"/>'
        f'<g font-size="11"><rect x="{W - 240}" y="10" width="10" height="3" fill="#60a5fa"/><text x="{W - 225}" y="16" fill="#e7ecf5">HHI_mcap</text>'
        f'<rect x="{W - 135}" y="10" width="10" height="3" fill="#fbbf24"/><text x="{W - 120}" y="16" fill="#e7ecf5">HHI_amt20</text></g></svg>'
    )


def _load_frames(out_dir: Path = OUT):
    monthly_path = out_dir / "industry_concentration_monthly.csv"
    breadth_path = out_dir / "market_breadth_monthly.csv"
    industry_path = out_dir / "industry_monthly.csv"
    context_path = out_dir / "strategy_context_summary.csv"
    if not monthly_path.exists():
        raise FileNotFoundError(f"{monthly_path} missing; run python -m quantlab.wealth build first")
    monthly = pd.read_csv(monthly_path, dtype={"ym": str, "date": str})
    breadth = pd.read_csv(breadth_path, dtype={"ym": str}) if breadth_path.exists() else pd.DataFrame()
    industry = pd.read_csv(industry_path, dtype={"ym": str}) if industry_path.exists() else pd.DataFrame()
    context = pd.DataFrame()
    if context_path.exists():
        try:
            context = pd.read_csv(context_path)
        except pd.errors.EmptyDataError:
            context = pd.DataFrame()
    factor_state = pd.read_csv(out_dir / "factor_ic_by_state.csv") if (out_dir / "factor_ic_by_state.csv").exists() else pd.DataFrame()
    strategy_state = pd.read_csv(out_dir / "strategy_by_state.csv") if (out_dir / "strategy_by_state.csv").exists() else pd.DataFrame()
    indicator_ic = pd.read_csv(out_dir / "state_indicator_ic.csv") if (out_dir / "state_indicator_ic.csv").exists() else pd.DataFrame()
    return monthly, breadth, industry, context, factor_state, strategy_state, indicator_ic


def _factor_table(factor_state: pd.DataFrame, dim: str) -> list[dict]:
    """Pivot factor IC into high/mid/low rows for the dashboard."""
    if factor_state is None or not len(factor_state):
        return []
    d = factor_state[factor_state["state_dim"] == dim]
    if not len(d):
        return []
    pref = ["value", "book_yield", "earnings_yield", "quality", "growth", "quality_growth", "all",
            "cash_quality", "gross_margin", "net_margin", "roe", "revenue_yoy", "net_profit_yoy"]
    ic = d.pivot_table(index="factor", columns="state", values="mean_ic_neutral")
    n = d.pivot_table(index="factor", columns="state", values="n")
    order = [f for f in pref if f in ic.index] + [f for f in ic.index if f not in pref]
    rows = []
    for f in order:
        rows.append({
            "factor": f,
            "ic_high": ic.loc[f, "high"] if "high" in ic.columns else float("nan"),
            "ic_mid": ic.loc[f, "mid"] if "mid" in ic.columns else float("nan"),
            "ic_low": ic.loc[f, "low"] if "low" in ic.columns else float("nan"),
            "n_high": int(n.loc[f, "high"]) if "high" in n.columns else 0,
            "n_mid": int(n.loc[f, "mid"]) if "mid" in n.columns else 0,
            "n_low": int(n.loc[f, "low"]) if "low" in n.columns else 0,
            "high_low": (ic.loc[f, "high"] - ic.loc[f, "low"]) if {"high", "low"} <= set(ic.columns) else float("nan"),
        })
    return rows


def render_page(monthly: pd.DataFrame, breadth: pd.DataFrame, industry: pd.DataFrame, context: pd.DataFrame | None, status: dict,
                factor_state: pd.DataFrame | None = None, strategy_state: pd.DataFrame | None = None,
                indicator_ic: pd.DataFrame | None = None, spectral: dict | None = None) -> str:
    """Pure render function; dataframes are supplied for testability."""
    monthly = monthly.copy()
    monthly["ym"] = monthly["ym"].astype(str)
    monthly = monthly.sort_values("ym").reset_index(drop=True)
    latest = monthly.iloc[-1]
    prev = monthly.iloc[-2] if len(monthly) > 1 else latest
    latest_ym = str(latest["ym"])

    mb = breadth.copy()
    if len(mb):
        mb["ym"] = mb["ym"].astype(str)
        mb = mb.sort_values("ym")
    mb_2026 = mb[mb["ym"].str.startswith("2026")] if len(mb) else pd.DataFrame()
    ytd_cw = float(np.prod(1 + mb_2026["ret_cw"].dropna()) - 1) if len(mb_2026) else float("nan")
    ytd_ew = float(np.prod(1 + mb_2026["ret_ew"].dropna()) - 1) if len(mb_2026) else float("nan")
    ytd_median = float(mb_2026["median_ret"].mean()) if len(mb_2026) else float("nan")
    ytd_up = float(mb_2026["up_ratio"].mean()) if len(mb_2026) else float("nan")

    top = industry[industry["ym"] == latest_ym].sort_values("w_mcap", ascending=False).head(6) if len(industry) else pd.DataFrame()
    top_rows = top[["industry", "w_mcap", "w_amt", "ret", "n"]].to_dict("records") if len(top) else []
    top_amt = industry[industry["ym"] == latest_ym].sort_values("w_amt", ascending=False).head(3) if len(industry) else pd.DataFrame()
    top_amt_rows = top_amt[["industry", "w_amt", "ret"]].to_dict("records") if len(top_amt) else []

    recent_ym = set(monthly["ym"].tail(8).tolist())
    recent_breadth = mb[mb["ym"].isin(recent_ym)].copy() if len(mb) else pd.DataFrame()
    if len(recent_breadth):
        recent_breadth["partial"] = recent_breadth.get("partial", False).fillna(False).astype(bool)
        recent_breadth = recent_breadth.sort_values("ym")
    breadth_rows = recent_breadth.to_dict("records") if len(recent_breadth) else []

    def events(col):
        return monthly[_bool_series(monthly[col])]["ym"].tolist() if col in monthly.columns else []

    event_data = []
    for prefix, label in [("hhi_mcap", "市值集中度"), ("hhi_amt20", "成交集中度")]:
        event_data.append({
            "label": label,
            "watch_down": events(f"{prefix}_watch_down"),
            "confirmed_down": events(f"{prefix}_confirmed_down"),
            "watch_up": events(f"{prefix}_watch_up"),
            "confirmed_up": events(f"{prefix}_confirmed_up"),
            "state": latest.get(f"{prefix}_state"),
            "pct": latest.get(f"{prefix}_pct36"),
            "d1": latest.get(f"{prefix}_d1"),
            "d3": latest.get(f"{prefix}_d3"),
        })

    mcap_changed_mask = _bool_series(monthly["top1_mcap_changed"])
    ret_changed_mask = _bool_series(monthly["top1_ret_changed"])
    lead = {
        "mcap_changed": int(mcap_changed_mask.sum()),
        "mcap_changed_months": monthly[mcap_changed_mask]["ym"].tolist(),
        "ret_changed": int(ret_changed_mask.sum()),
        "rank_mean": float(pd.to_numeric(monthly["ret_rank_corr_1m"], errors="coerce").mean()),
        "rank_neg": float((pd.to_numeric(monthly["ret_rank_corr_1m"], errors="coerce") < 0).mean()),
        "turnover": float(pd.to_numeric(monthly["top3_mcap_turnover"], errors="coerce").mean()),
    }

    context_rows = []
    if context is not None and len(context):
        for r in context.to_dict("records"):
            context_rows.append({
                "factor": r.get("factor"), "state": r.get("state"), "n": r.get("n"),
                "mean_ret": r.get("mean_ret"), "mean_excess_ew": r.get("mean_excess_ew"),
                "mean_excess_cw": r.get("mean_excess_cw"), "hit_rate_vs_ew": r.get("hit_rate_vs_ew"),
            })

    factor_rows = _factor_table(factor_state, "hhi_mcap_state") if factor_state is not None else []
    factor_rows_amt = _factor_table(factor_state, "hhi_amt20_state") if factor_state is not None else []
    strategy_state_rows = []
    if strategy_state is not None and len(strategy_state):
        dims = {"hhi_amt20_state": "成交集中度", "breadth_state": "广度(EW>CW)"}
        for r in strategy_state.to_dict("records"):
            if r.get("state_dim") not in dims:
                continue
            strategy_state_rows.append({
                "factor": r.get("factor"), "dim": dims[r["state_dim"]], "state": r.get("state"),
                "n": r.get("n"), "mean_ret": r.get("mean_ret"), "mean_excess_ew": r.get("mean_excess_ew"),
                "hit_rate_vs_ew": r.get("hit_rate_vs_ew"),
            })
    indicator_rows = []
    indicator_all = []
    ic_sig_rows = []
    boot_sig_rows = []
    if indicator_ic is not None and len(indicator_ic):
        all_ic = indicator_ic.copy()
        ic_sig = all_ic[all_ic["p_bh"] < 0.05] if "p_bh" in all_ic else pd.DataFrame()
        boot_sig = all_ic[all_ic["boot_p_block6"] < 0.05] if "boot_p_block6" in all_ic else pd.DataFrame()
        ic_sig_rows = ic_sig.to_dict("records")
        boot_sig_rows = boot_sig.to_dict("records")
        focus = all_ic[all_ic["indicator"] == "hhi_mcap"]
        indicator_rows = focus.to_dict("records")
        indicator_all = all_ic.sort_values(["indicator", "outcome"]).to_dict("records")
    else:
        ic_sig = pd.DataFrame()
        boot_sig = pd.DataFrame()
    high_6m_n = int(((monthly["hhi_mcap_state"] == "high") & monthly["fwd6m_cw"].notna()).sum()) if "fwd6m_cw" in monthly else 0
    outcome_labels = {
        "fwd1m_cw": "未来1月CW", "fwd1m_ew": "未来1月EW", "fwd1m_ew_minus_cw": "未来1月 EW−CW", "fwd1m_upratio": "未来1月上涨占比",
        "fwd3m_cw": "未来3月CW", "fwd3m_ew": "未来3月EW", "fwd3m_ew_minus_cw": "未来3月 EW−CW", "fwd3m_upratio": "未来3月上涨占比",
        "fwd6m_cw": "未来6月CW", "fwd6m_ew": "未来6月EW", "fwd6m_ew_minus_cw": "未来6月 EW−CW", "fwd6m_upratio": "未来6月上涨占比",
    }
    ind_labels = {"hhi_mcap": "HHI_mcap", "hhi_amt20": "HHI_amt20", "hhi_mcap_d1": "HHI_mcap 1月变化",
                  "hhi_mcap_d3": "HHI_mcap 3月变化", "hhi_amt20_d1": "HHI_amt20 1月变化", "hhi_amt20_d3": "HHI_amt20 3月变化"}
    for r in indicator_rows:
        r["indicator_label"] = ind_labels.get(r.get("indicator"), r.get("indicator"))
        r["outcome_label"] = outcome_labels.get(r.get("outcome"), r.get("outcome"))

    readiness = status.get("readiness", {}).get("inputs", [])
    inputs_by_layer = {layer: [r for r in readiness if r.get("layer") == layer] for layer in ("B", "C", "D", "F", "G", "H")}
    spectral = spectral or {}
    spec_series = spectral.get("series", []) if isinstance(spectral, dict) else []
    spec_raw = {(x.get("domain"), x.get("series")): x for x in spec_series if x.get("variant") == "raw"}
    spec_adj = {x.get("series"): x for x in spec_series if x.get("variant") == "weekday_dom_adjusted"}
    spectral_rows = []
    for (dom, key), r in spec_raw.items():
        a = spec_adj.get(key) if dom == "daily" else None
        spectral_rows.append({
            "domain": dom, "label": r.get("label"), "period": r.get("period"),
            "unit": "日历日" if dom == "daily" else "月", "p": r.get("p_boot"), "q": r.get("q_bh"),
            "share": r.get("power_share"), "ratio": r.get("power_ratio_median"),
            "stable": r.get("stable"), "adj_period": a.get("period") if a else None,
            "adj_q": a.get("q_bh") if a else None, "trading": r.get("trading_top_period"),
            "trading_unit": "交易日" if dom == "daily" else "月",
        })
    spec_q = [x["q"] for x in spectral_rows if x.get("q") is not None]
    spec_p = [x["p"] for x in spectral_rows if x.get("p") is not None]
    state_rows = [
        {"name": "市值集中度 HHI_mcap", "value": latest["hhi_mcap"], "pct": latest["hhi_mcap_pct36"],
         "state": latest["hhi_mcap_state"], "d1": latest["hhi_mcap_d1"], "d3": latest["hhi_mcap_d3"],
         "watch": latest["hhi_mcap_watch_down"], "confirmed": latest["hhi_mcap_confirmed_down"]},
        {"name": "成交集中度 HHI_amt20", "value": latest["hhi_amt20"], "pct": latest["hhi_amt20_pct36"],
         "state": latest["hhi_amt20_state"], "d1": latest["hhi_amt20_d1"], "d3": latest["hhi_amt20_d3"],
         "watch": latest["hhi_amt20_watch_down"], "confirmed": latest["hhi_amt20_confirmed_down"]},
    ]
    kpi = {
        "asof": str(latest.get("date", latest_ym)),
        "hhi_mcap": latest["hhi_mcap"], "hhi_mcap_pct": latest["hhi_mcap_pct36"], "hhi_mcap_state": latest["hhi_mcap_state"],
        "hhi_amt20": latest["hhi_amt20"], "hhi_amt20_pct": latest["hhi_amt20_pct36"], "hhi_amt20_state": latest["hhi_amt20_state"],
        "top1_industry": latest.get("top1_industry"), "top1_mcap": latest.get("top1_mcap"), "cr3": latest.get("cr3_mcap"),
        "ytd_cw": ytd_cw, "ytd_ew": ytd_ew, "ytd_median": ytd_median, "ytd_up": ytd_up,
        "top_amt_industry": latest.get("top1_amt20_industry"),
        "erp_status": status.get("erp_institutional", {}).get("status", "unknown"),
        "n_months": len(monthly),
        "latest_ym": latest_ym,
        "partial": bool(str(latest.get("partial", "")).strip().lower() in ("true", "1", "yes")),
        "indicator_tests": len(indicator_ic) if indicator_ic is not None else 0,
        "indicator_bh_sig": len(ic_sig),
        "indicator_boot_sig": len(boot_sig),
        "high_6m_n": high_6m_n,
        "ic_sig_n": len(ic_sig_rows), "boot_sig_n": len(boot_sig_rows),
        "ind_first_ym": str(monthly["ym"].iloc[0]) if len(monthly) else "—",
        "ind_cov_min": float(pd.to_numeric(monthly["coverage"], errors="coerce").min()) if "coverage" in monthly else None,
        "ind_cov_max": float(pd.to_numeric(monthly["coverage"], errors="coerce").max()) if "coverage" in monthly else None,
        "ind_fallback_max": float(pd.to_numeric(monthly["fallback_share"], errors="coerce").max()) if "fallback_share" in monthly else None,
        "spec_sig_n": int(sum(1 for q in spec_q if q < 0.05)),
        "spec_nominal_n": int(sum(1 for p in spec_p if p < 0.05)),
        "spec_min_q": float(min(spec_q)) if spec_q else None,
    }
    template = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>财富结构与制度风险评价台 · Wealth & Institutional Evaluation</title>
<style>
:root{--bg:#090d15;--card:#111827;--line:#243044;--tx:#e7ecf5;--mut:#8b95a7;--blue:#60a5fa;--amber:#fbbf24;--rose:#fb7185;--green:#34d399;--purple:#a78bfa}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--tx);font:14px/1.65 "Segoe UI","Microsoft YaHei",sans-serif}a{color:var(--blue);text-decoration:none}a:hover{text-decoration:underline}
.wrap{max-width:1320px;margin:0 auto;padding:26px 24px 60px}.top{display:flex;justify-content:space-between;align-items:flex-end;gap:16px;flex-wrap:wrap;border-bottom:1px solid var(--line);padding-bottom:16px;margin-bottom:16px}
.kicker{font-size:11px;letter-spacing:.14em;color:var(--blue);font-weight:700}.hero h1{font-size:28px;margin:5px 0 4px;letter-spacing:-.01em}.sub{color:var(--mut);font-size:12px;margin-top:4px}.links{font-size:12px;display:flex;gap:14px;flex-wrap:wrap;margin-top:8px}
.banner{border:1px solid rgba(251,113,133,.38);background:rgba(251,113,133,.065);border-radius:10px;padding:11px 14px;font-size:12px;color:#fecdd3;margin-bottom:16px}.banner b{color:#fff}
.kpis{display:grid;grid-template-columns:repeat(6,1fr);gap:10px;margin:14px 0 20px}.kpi{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:11px 13px}.kpi .k{font-size:10px;color:var(--mut);letter-spacing:.04em}.kpi .v{font-size:20px;font-weight:750;margin-top:2px}.kpi .s{font-size:10px;color:var(--mut);margin-top:2px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px 18px;margin-bottom:16px}.card h2{font-size:16px;margin:0 0 10px;display:flex;align-items:center;gap:8px;flex-wrap:wrap}.card h3{font-size:13px;margin:14px 0 6px;color:#cbd5e1}
.tag{font-size:10px;border:1px solid var(--line);border-radius:20px;padding:2px 8px;color:var(--mut);font-weight:400}.tag.blue{color:#93c5fd;border-color:rgba(96,165,250,.35);background:rgba(96,165,250,.08)}.tag.amber{color:#fcd34d;border-color:rgba(251,191,36,.3);background:rgba(251,191,36,.07)}.tag.purple{color:#c4b5fd;border-color:rgba(167,139,250,.35);background:rgba(167,139,250,.08)}.tag.green{color:#6ee7b7;border-color:rgba(52,211,153,.3);background:rgba(52,211,153,.07)}
table{border-collapse:collapse;width:100%;font-size:12px}th,td{padding:7px 8px;border-bottom:1px solid var(--line);text-align:right}th:first-child,td:first-child{text-align:left}th{color:var(--mut);font-weight:600}tr:hover td{background:#172234}
.two{display:grid;grid-template-columns:1fr 1fr;gap:16px}.three{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}.small{font-size:11px;color:var(--mut)}.good{color:var(--green)}.bad{color:var(--rose)}.warn{color:var(--amber)}.mut{color:var(--mut)}
.formula{background:#0c1422;border:1px solid var(--line);border-radius:8px;padding:9px 11px;font-family:Consolas,monospace;font-size:12px;color:#cfe0ff;margin:6px 0}
ul{margin:6px 0 0 18px;padding:0}li{margin:3px 0}.chips span{display:inline-block;border:1px solid var(--line);border-radius:6px;padding:2px 7px;margin:2px 4px 2px 0;font-size:11px;color:var(--mut)}
details{margin-top:8px}summary{cursor:pointer;color:var(--mut);font-size:12px}.footer{margin-top:22px;color:var(--mut);font-size:11px;line-height:1.8}
@media(max-width:980px){.kpis{grid-template-columns:repeat(3,1fr)}.two,.three{grid-template-columns:1fr}}@media(max-width:600px){.kpis{grid-template-columns:repeat(2,1fr)}.hero h1{font-size:22px}}
</style></head><body>
<div class="wrap">
<div class="top"><div class="hero"><div class="kicker">WEALTH & INSTITUTIONAL LAYER · CANONICAL EVALUATION</div><h1>财富结构与制度风险评价台</h1>
<div class="sub">A 市场结构/广度 · B 股权风险溢价/制度性风险溢价 · C 投资者实际收益 · D 宏观/政策 · 仅评价与监测，不是策略</div></div>
<div class="links"><a href="standard.html">← 标准研究台</a><a href="wealth/INDUSTRY_CONCENTRATION.md">行业集中度与翻转报告</a><a href="../docs/财富分布评价层.md">四层框架</a><a href="../docs/制度性风险溢价与股债利差.md">制度性风险溢价备忘录</a><a href="../docs/财富与制度风险_文献与架构参考.md">参考文献</a></div></div>
<div class="banner"><b>边界：</b>这是评价层，不是 alpha 因子、不是交易信号、不进白名单、不改生产。数据截至 <b>{{ k.asof }}</b>（最新月末 {{ k.latest_ym }}{% if k.partial %} 为部分月{% else %} 为完整月{% endif %}；由数据湖清单动态读取）。{{ n_months }} 个月末面板；<b>当前没有已验证策略</b>。</div>
<div class="kpis">
<div class="kpi"><div class="k">数据截至</div><div class="v">{{ k.asof }}</div><div class="s">价格收益口径 · 不含分红</div></div>
<div class="kpi"><div class="k">HHI_mcap</div><div class="v">{{ '%.4f'|format(k.hhi_mcap) }}</div><div class="s">{{ '%.3f'|format(k.hhi_mcap_pct) }} 分位 · {{ k.hhi_mcap_state }}</div></div>
<div class="kpi"><div class="k">HHI_amt20</div><div class="v">{{ '%.4f'|format(k.hhi_amt20) }}</div><div class="s">{{ '%.3f'|format(k.hhi_amt20_pct) }} 分位 · {{ k.hhi_amt20_state }}</div></div>
<div class="kpi"><div class="k">前三大行业</div><div class="v">{{ '%.1f'|format(k.cr3*100) }}%</div><div class="s">{{ k.top1_industry }} {{ '%.1f'|format(k.top1_mcap*100) }}%</div></div>
<div class="kpi"><div class="k">2026 全A</div><div class="v">{{ '%.1f'|format(k.ytd_cw*100) }}%</div><div class="s">CW · EW {{ '%.1f'|format(k.ytd_ew*100) }}%</div></div>
<div class="kpi"><div class="k">制度风险溢价</div><div class="v warn" style="font-size:16px">未确认下降</div><div class="s">ERP 未计算 · 数据缺失</div></div>
</div>

<div class="card"><h2>A · 市场结构：指数由谁贡献？ <span class="tag blue">已实现</span> <span class="tag">评价层</span></h2>
<div class="two"><div>
<table><tr><th>集中度</th><th>值</th><th>36月分位</th><th>状态</th><th>1月</th><th>3月</th><th>预警</th><th>确认</th></tr>
{% for r in state_rows %}<tr><td>{{ r.name }}</td><td>{{ '%.4f'|format(r.value) }}</td><td>{{ '%.1f'|format(r.pct*100) }}%</td><td>{{ r.state }}</td><td>{{ '%+.1f'|format(r.d1*100) }}%</td><td>{{ '%+.1f'|format(r.d3*100) }}%</td><td>{{ '是' if r.watch else '否' }}</td><td>{{ '是' if r.confirmed else '否' }}</td></tr>{% endfor %}
</table>
<div class="small" style="margin-top:6px">“翻转”：high 且 3 月变化为负=预警；再要求 1 月同向=确认。当前两者均为 high，但都不满足预警/确认条件。</div>
<div style="margin-top:8px">{{ chart|safe }}</div>
<div class="small">图：{{ k.ind_first_ym }} 至 {{ k.latest_ym }} 行业市值集中度（蓝）与 20 日成交集中度（黄虚线）。绝对 HHI 受上市数量/行业结构影响，比较用滚动分位。</div>
{% if k.ind_cov_min is not none %}<div class="small" style="margin-top:4px"><b>行业口径（2027-01-01 修复）：</b>静态最新行业近似——每只股票取最新可得的 PIT 行业（128 类），2 只无 PIT 行业的新代码用 Baostock/证监会快照补；历史分类变更不回溯。{{ k.n_months }} 个月映射覆盖率 {{ '%.1f'|format(k.ind_cov_min*100) }}%–{{ '%.1f'|format(k.ind_cov_max*100) }}%，证监会补充占比最高 {{ '%.2f'|format(k.ind_fallback_max*100) if k.ind_fallback_max is not none else '—' }}%；覆盖率 &lt;80% 或股票数 &lt;1,000 的月份会清空 HHI。2020 年早期不再因财报公告日缺失而只剩 1 只股票；早期 HHI 为近似值。</div>{% endif %}
</div><div>
<h3>最新行业权重（按自由流通市值）</h3>
<table><tr><th>行业</th><th>市值份额</th><th>成交份额</th><th>当月收益</th><th>股票数</th></tr>
{% for r in top_rows %}<tr><td>{{ r.industry }}</td><td>{{ '%.1f'|format(r.w_mcap*100) }}%</td><td>{{ '%.1f'|format(r.w_amt*100) }}%</td><td>{{ '%+.1f'|format(r.ret*100) }}%</td><td>{{ r.n }}</td></tr>{% endfor %}</table>
<div class="small" style="margin-top:6px">成交额前三：{% for r in top_amt_rows %}{{ r.industry }} {{ '%.1f'|format(r.w_amt*100) }}%{% if not loop.last %}、{% endif %}{% endfor %}。第一大市值行业：{{ k.top1_industry }}（{{ '%.1f'|format(k.top1_mcap*100) }}%）；第一大成交行业：{{ k.top_amt_industry }}。</div>
</div></div>
<h3>2026 年月度广度：指数 ≠ 典型股票</h3>
<table><tr><th>月份</th><th>CW 指数</th><th>EW 等权</th><th>个股中位数</th><th>上涨占比</th><th>Top10 贡献</th><th>Top10 贡献/CW</th><th>说明</th></tr>
{% for r in breadth_rows %}<tr><td>{{ r.ym }}{% if r.partial %} *{% endif %}</td><td>{{ '%+.1f'|format(r.ret_cw*100) }}%</td><td>{{ '%+.1f'|format(r.ret_ew*100) }}%</td><td>{{ '%+.1f'|format(r.median_ret*100) }}%</td><td>{{ '%.1f'|format(r.up_ratio*100) }}%</td><td>{{ '%+.2f'|format(r.top10_contrib*100) }}pp</td><td>{{ '%.1f'|format(r.top10_share*100) if r.top10_share == r.top10_share else '—' }}%</td><td class="small">{% if r.ym == '2026-06' %}指数涨、典型股票大跌{% elif r.ym == '2026-10' %}普跌，权重缓冲{% elif r.partial %}部分月{% endif %}</td></tr>{% endfor %}</table>
<div class="small" style="margin-top:6px">Top10 贡献/CW 可为负或 >100%：负值表示前十大权重与指数方向相反；>100% 表示其余股票在抵消指数。{% if k.partial %}* 为 {{ k.latest_ym }} 部分月（截至 {{ k.asof }}）。{% else %}{{ k.latest_ym }} 为完整月（截至 {{ k.asof }}）。{% endif %}2026 年初至 {{ k.asof[5:] }}：CW {{ '%+.1f'|format(k.ytd_cw*100) }}%、EW {{ '%+.1f'|format(k.ytd_ew*100) }}%；月度中位数平均 {{ '%+.1f'|format(k.ytd_median*100) }}%、上涨占比平均 {{ '%.1f'|format(k.ytd_up*100) }}%。</div>
<details><summary>翻转事件与领先行业切换（点击展开）</summary>
{% for e in event_data %}<div class="small" style="margin-top:6px"><b>{{ e.label }}</b>：watch_down {{ e.watch_down|join('、') or '无' }}；confirmed_down {{ e.confirmed_down|join('、') or '无' }}；watch_up {{ e.watch_up|join('、') or '无' }}；confirmed_up {{ e.confirmed_up|join('、') or '无' }}</div>{% endfor %}
<div class="small" style="margin-top:6px">第一大市值行业变化 {{ lead.mcap_changed }} 次（{{ lead.mcap_changed_months|join('、') or '无' }}）；前三大行业月均换手 {{ '%.1f'|format(lead.turnover*100) }}%；“上月末前十大行业中本月收益第一”的变化 {{ lead.ret_changed }}/{{ n_months }} 个月；行业收益月排名相关均值 {{ '%+.3f'|format(lead.rank_mean) }}（负相关占比 {{ '%.1f'|format(lead.rank_neg*100) }}%）。领涨行业切换接近月度噪声，不是集中度翻转。</div>
</details>
<h3>已有 L4 候选的市场结构切片（描述性；不是新业绩结论）</h3>
<table><tr><th>候选</th><th>HHI_mcap 状态</th><th>月数</th><th>月均收益</th><th>相对 EW</th><th>相对 CW</th><th>跑赢 EW 月份占比</th></tr>
{% for r in context_rows %}<tr><td>{{ r.factor }}</td><td>{{ r.state }}</td><td>{{ r.n }}</td><td>{{ '%+.2f'|format(r.mean_ret*100) }}%</td><td>{{ '%+.2f'|format(r.mean_excess_ew*100) }}%</td><td>{{ '%+.2f'|format(r.mean_excess_cw*100) }}%</td><td>{{ '%.0f'|format(r.hit_rate_vs_ew*100) }}%</td></tr>{% endfor %}</table>
<div class="small" style="margin-top:6px">来自 `value` / `book_yield` 的次日开盘现金账本（L4）月度净值；样本小、区间重叠，且 L4 复核超额不显著（p=0.73/0.77），这里只做评价层如何吸收的示例，不能推断因果或升级候选。{% if not context_rows %}当前没有可用的策略上下文文件。{% endif %}</div>
<div class="links"><a href="wealth/INDUSTRY_CONCENTRATION.md">→ 完整报告</a><a href="wealth/industry_concentration_monthly.csv">→ 月度面板</a><a href="wealth/market_breadth_monthly.csv">→ 广度 CSV</a><a href="wealth/industry_monthly.csv">→ 行业 CSV</a><a href="wealth/strategy_context.csv">→ 策略上下文</a></div>
</div>

{% if spectral_rows %}<div class="card"><h2>A2 · 傅里叶周期/频谱（探索性） <span class="tag purple">探索性</span> <span class="tag amber">不进 alpha</span></h2>
<div class="small"><b>补偿口径：</b>日度收益嵌入日历日网格，非交易日计 0，缺失交易日线性插值（本次缺口 {{ spectral.daily.missing_trading_dates|length if spectral.get('daily') else '—' }} 个）；月度月末值等间隔重采样到 30.4375 天；线性去趋势 + Hann 窗 + 窗功率归一化 + 补零到 2 的幂；20 交易日/6 个月区块重抽 {{ spectral.method.n_boot if spectral.get('method') else '—' }} 次，带内局部极大值做 BH-FDR，并检查前后半样本主周期。另做“剔除星期/月内日均值”的日历效应稳健性与交易日网格敏感性。**A 层是价格收益（不含分红），未做总收益补偿。</b></div>
<div class="banner" style="margin-top:8px;border-color:rgba(251,191,36,.35);background:rgba(251,191,36,.06);color:#fde68a"><b>本次结论：</b>{% if k.spec_sig_n %}有 {{ k.spec_sig_n }} 个序列在 BH-FDR 后 q&lt;0.05；仍需分半稳定、独立样本与成本/容量检验，不能直接当交易信号。{% else %}补偿后没有序列通过 BH-FDR（q&lt;0.05）；名义 p&lt;0.05 的峰为 {{ k.spec_nominal_n }} 个，最小 q={{ '%.3f'|format(k.spec_min_q) if k.spec_min_q is not none else '—' }}，多数是周/双周附近短周期且分半稳定性不足。月度 HHI 峰不显著。{% endif %} 傅里叶结果仅用于周期描述与识别日历效应，不是择时信号、不进因子库/白名单。</div>
<table><tr><th>序列</th><th>频率域</th><th>主周期</th><th>带内功率占比</th><th>峰值/带内中位</th><th>区块重抽 p</th><th>BH q</th><th>分半稳定</th><th>日历效应调整后主周期</th><th>交易日网格敏感性</th></tr>
{% for r in spectral_rows %}<tr><td>{{ r.label }}</td><td>{{ '日度' if r.domain == 'daily' else '月度' }}</td><td>{{ '%.2f'|format(r.period) }} {{ r.unit }}</td><td>{{ '%.2f'|format(r.share*100) if r.share is not none else '—' }}%</td><td>{{ '%.1f'|format(r.ratio) if r.ratio is not none else '—' }}×</td><td>{{ '%.3f'|format(r.p) if r.p is not none else '—' }}</td><td>{{ '%.3f'|format(r.q) if r.q is not none else '—' }}</td><td>{{ '是' if r.stable else '否' }}</td><td>{% if r.adj_period is not none %}{{ '%.2f'|format(r.adj_period) }} {{ r.unit }}（q={{ '%.3f'|format(r.adj_q) if r.adj_q is not none else '—' }}）{% else %}—{% endif %}</td><td>{% if r.trading is not none %}{{ '%.2f'|format(r.trading) }} {{ r.trading_unit }}{% else %}—{% endif %}</td></tr>{% endfor %}</table>
<div class="small" style="margin-top:6px">“分半稳定”=前后半样本主周期都在全样本主周期的 0.67–1.5 倍内。“带内功率占比”是主峰功率 / 频带总功率，短周期峰通常只有百分之零点几；峰值/带内中位约 5–18 倍，说明只是噪声背景上的弱峰。详细口径、全部峰、补偿前后对比见 <a href="../docs/市场结构傅里叶周期与补偿_探索.md">傅里叶探索报告</a> 与 <a href="wealth/spectral_peaks.csv">spectral_peaks.csv</a>。</div>
</div>{% endif %}

<div class="card"><h2>E · 作为指标评估手段：分布、条件表现与指标自评 <span class="tag purple">评估方法</span></h2>
<div class="small">财富/制度层不仅是指标展示，也是评估策略与因子的维度：<b>① 收益分布/广度</b>（谁贡献了收益）、<b>② 条件表现</b>（在什么市场结构下有效）、<b>③ 指标自身有效性</b>（作为候选状态指标有无稳定预测力）。这不是新增 alpha；若要把状态指标用于择时，仍须通过滞后、预注册、增量、成本与独立留出。</div>
<h3>1) 因子 IC 按市值集中度状态切片（行业/规模中性 IC）</h3>
<table><tr><th>因子</th><th>n H/M/L</th><th>IC high</th><th>IC mid</th><th>IC low</th><th>high−low</th></tr>
{% for r in factor_rows %}<tr><td>{{ r.factor }}</td><td>{{ r.n_high }}/{{ r.n_mid }}/{{ r.n_low }}</td><td>{{ '%+.3f'|format(r.ic_high) }}</td><td>{{ '%+.3f'|format(r.ic_mid) }}</td><td>{{ '%+.3f'|format(r.ic_low) }}</td><td>{{ '%+.3f'|format(r.high_low) }}</td></tr>{% endfor %}</table>
<div class="small" style="margin-top:5px">13 个 PIT 因子的 `ic_neutral`（`reports/factorlab/pit_monthly.csv`）按月末市值集中度状态分组；n 为 high/mid/low 的月份数。数值是条件描述，不是经过多重检验或独立留出的因子有效性结论。</div>
<details><summary>按成交集中度 HHI_amt20 的因子 IC 切片（展开）</summary>
<table><tr><th>因子</th><th>n H/M/L</th><th>IC high</th><th>IC mid</th><th>IC low</th><th>high−low</th></tr>
{% for r in factor_rows_amt %}<tr><td>{{ r.factor }}</td><td>{{ r.n_high }}/{{ r.n_mid }}/{{ r.n_low }}</td><td>{{ '%+.3f'|format(r.ic_high) }}</td><td>{{ '%+.3f'|format(r.ic_mid) }}</td><td>{{ '%+.3f'|format(r.ic_low) }}</td><td>{{ '%+.3f'|format(r.high_low) }}</td></tr>{% endfor %}</table>
</details>
<h3>2) 已有 L4 候选按成交集中度 / 广度状态切片</h3>
<table><tr><th>候选</th><th>状态维度</th><th>状态</th><th>月数</th><th>月均收益</th><th>相对 EW</th><th>跑赢 EW 月份占比</th></tr>
{% for r in strategy_state_rows %}<tr><td>{{ r.factor }}</td><td>{{ r.dim }}</td><td>{{ r.state }}</td><td>{{ r.n }}</td><td>{{ '%+.2f'|format(r.mean_ret*100) }}%</td><td>{{ '%+.2f'|format(r.mean_excess_ew*100) }}%</td><td>{{ '%.0f'|format(r.hit_rate_vs_ew*100) }}%</td></tr>{% endfor %}</table>
<div class="small" style="margin-top:5px">HHI_mcap 切片见上方 A 区。仍为小样本、重叠区间与事后切片；`value`/`book_yield` L4 复核仍未通过，这里不改变结论。</div>
<h3>3) 财富状态指标自身作为候选信号的自评</h3>
<div class="banner" style="border-color:rgba(251,191,36,.38);background:rgba(251,191,36,.06);color:#fde68a">共 {{ kpi.indicator_tests }} 组「指标 × 未来市场结果」检验（6 指标 × 12 结果，含 1/3/6 月 CW、EW、EW−CW、上涨占比）：<b>名义 BH q&lt;0.05 的有 {{ kpi.ic_sig_n }} 组</b>，<b>6 个月区块重抽 p&lt;0.05 的有 {{ kpi.boot_sig_n }} 组</b>。{{ high_6m_n }} 个 high-HHI 月份有完整未来 6 月标签（主要集中在 2024–2025）。名义显著主要来自 HHI_mcap 与未来收益/上涨占比，但重叠窗口与阶段集中下，区块重抽并不支持“稳定择时信号”。</div>
<table><tr><th>指标</th><th>未来结果</th><th>n</th><th>Spearman ρ</th><th>名义 p</th><th>BH q</th><th>区块重抽 p</th></tr>
{% for r in indicator_rows %}<tr><td>{{ r.indicator_label }}</td><td>{{ r.outcome_label }}</td><td>{{ r.n }}</td><td>{{ '%+.3f'|format(r.spearman_ic) }}</td><td>{{ '%.3f'|format(r.p_value) }}</td><td>{{ '%.3f'|format(r.p_bh) }}</td><td>{{ '%.3f'|format(r.boot_p_block6) }}</td></tr>{% endfor %}</table>
<details><summary>全部 6 个指标 × 12 个未来结果的完整表（展开）</summary>
<table><tr><th>指标</th><th>未来结果</th><th>n</th><th>ρ</th><th>名义 p</th><th>BH q</th><th>区块重抽 p</th></tr>
{% for r in indicator_all %}<tr><td>{{ r.indicator }}</td><td>{{ r.outcome }}</td><td>{{ r.n }}</td><td>{{ '%+.3f'|format(r.spearman_ic) }}</td><td>{{ '%.3f'|format(r.p_value) }}</td><td>{{ '%.3f'|format(r.p_bh) }}</td><td>{{ '%.3f'|format(r.boot_p_block6) }}</td></tr>{% endfor %}</table>
</details>
<div class="small" style="margin-top:5px"><b>结论：</b>财富层可以作为“因子/策略评估手段”，但评估结果本身也必须接受样本、依赖结构和多重检验的约束。这里发现的 HHI_mcap 名义预测力，是一个需要继续验证的候选线索，不是已通过的择时信号；更不是“指数上涨=投资者赚钱”的证据。</div>
<div class="links"><a href="wealth/factor_ic_by_state.csv">→ 因子 IC 条件切片</a><a href="wealth/strategy_by_state.csv">→ 策略状态切片</a><a href="wealth/state_indicator_ic.csv">→ 指标自评 CSV</a><a href="../docs/财富分布评价层.md">→ 方法论</a></div>
</div>

<div class="card"><h2>B · 股权风险溢价 / 制度性风险溢价 <span class="tag purple">设计 + 桥接工具</span> <span class="tag amber">数据缺口</span></h2>
<div class="two"><div>
<div class="formula">spread = E/P − rf<br>Δspread = Δ(E/P) − Δrf<br>E1/P1 − E0/P0 = (E1−E0)/P1 + E0×(1/P1−1/P0)</div>
<div class="small">2026 外部观察（对话提供、未入库）：沪深300 股债利差 5.95%（2025 年末 5.33%），2017 年以来约 79.3% 分位；E/P +0.34pp、10Y −0.28pp、利差 +0.61pp（四舍五入后按表相加为 +0.62pp）。<b>不能把利差直接叫制度性风险溢价，也不能据此确认制度风险下降。</b></div>
<h3>制度性风险溢价的证据位置</h3>
<ul class="small"><li><b>de jure：</b>规则、执法、赔偿制度变化（已发生，但不足以单独判定）。</li><li><b>de facto：</b>立案、处罚、赔偿到账、诉讼周期、退市、审计处罚的持续改善。</li><li><b>priced：</b>隐含 ERP/资本成本、A-H 溢价、中美行业中性估值、暴露公司风险溢价的持续收窄。</li><li><b>验证：</b>6–12 个月持续、多个独立指标、事件研究、预注册、未来留出。</li></ul>
{{ verdict_html|safe }}
</div><div>
<h3>当前判定</h3>
<div class="banner" style="margin-bottom:10px">制度改革在推进；<b>尚未看到市场持续、广泛地下调制度性风险溢价</b>；2026 年股债利差走阔不构成“下降”的证据，也不足以单独归因于“制度风险上升”。</div>
<h3>输入数据契约（{{ inputs_by_layer.B|length }} 项）</h3>
<table><tr><th>输入</th><th>状态</th><th>缺失列</th></tr>
{% for r in inputs_by_layer.B %}<tr><td title="{{ r.desc }}">{{ r.key }}</td><td class="{{ 'good' if r.status == 'ready' else 'warn' }}">{{ r.status }}</td><td class="small">{{ r.missing_columns|join(', ') or '—' }}</td></tr>{% endfor %}</table>
<div class="small" style="margin-top:6px">10Y 国债、全收益指数、PIT 安全 TTM、A-H 配对、中美匹配估值、执法/赔偿数据均未入库；<b>ERP 数值不计算</b>。公式、识别策略与证伪标准见 <a href="../docs/制度性风险溢价与股债利差.md">备忘录</a>，已实现桥接函数见 <a href="../docs/财富分布评价层.md">四层框架</a>。</div>
</div></div></div>

<div class="two">
<div class="card"><h2>C · 投资者实际收益 <span class="tag">工具就绪</span> <span class="tag amber">缺账户/申赎</span></h2>
<div class="small">账户收益中位数、盈利账户占比和基金持有人 MWR 不能由行情反推。系统已提供：</div>
<ul class="small"><li><b>TWR：</b>时间加权收益，衡量产品/管理；</li><li><b>MWR（XIRR）：</b>资金加权收益，衡量投资者真实体验；</li><li><b>behavior gap：</b>MWR − TWR；<b>收益分布：</b>均值/中位数/盈利占比/P10/P90。</li></ul>
<div class="small" style="margin-top:6px">当前输入：{{ status.investor_returns.inputs_ready }} 就绪；账户与基金申赎数据未入库。输入清单：{{ inputs_by_layer.C|map(attribute='key')|join('、') }}。工具见 <code>quantlab/wealth/investor.py</code>。</div>
</div>
<div class="card"><h2>D · 宏观 / 政策 <span class="tag">设计层</span> <span class="tag amber">数据缺失</span></h2>
<div class="small">宽基 ETF/平准基金、M2、居民资产、持有人结构属于独立宏观/政策层。应分开报告：<b>指数稳定</b>、<b>市场交易功能</b>、<b>投资者财富改善</b>；不能用指数涨跌或单一 M2 增速代替。</div>
<div class="small" style="margin-top:6px">当前输入：{{ status.macro_policy.inputs_ready }} 就绪；M2/ETF 申赎/持有人数据缺失。输入清单：{{ inputs_by_layer.D|map(attribute='key')|join('、') }}。QS-Store 未找到既有 M2 研究。<a href="../docs/财富分布评价层.md">→ 框架</a></div>
</div></div>

<div class="card"><h2>F · 交易基础设施与市场公平 <span class="tag purple">新层 · 制度/微观结构</span> <span class="tag amber">本地无消息/时延数据</span></h2>
<div class="two"><div>
<h3>把三层问题分开</h3>
<ul class="small"><li><b>技术公平：</b>主机托管、增值行情、券商通道、网关卡位/风控处理时延是否给部分参与者相对机会优势？2026 年“搬出机房 + 广域网最低 2ms”压缩了微秒级地理优势，但 <b>2ms 是最低线路时延，不是所有参与者端到端时延相同</b>。</li><li><b>制度公平：</b>高频做市、连续竞价、批次拍卖等国际惯例，是否适合以个人投资者为主的市场？公平不等于所有人能力相同，而是市场组织者不人为赋予不对称制度优势。</li><li><b>市场使命：</b>交易所应同时追求交易效率、普通投资者成本与市场信任，而不是只追求速度/成交量。</li></ul>
<h3>量化、HFT 与交易所服务不能混为一谈</h3>
<div class="small">基本面量化/多因子/统计套利/算法拆单 ≠ 高频做市（提供流动性、赚价差） ≠ 时延套利（靠速度差抢跑/捕获陈旧报价） ≠ 虚假申报/操纵（违法）。BIS WP 955（英国股票、message data）估计：时延套利约占有效买卖价差 <b>33%</b>、价格冲击 <b>31%</b>；消除后流动性成本约降 <b>17%</b>，全球股票市场约 <b>50 亿美元/年</b>。这些是英国市场估计，<b>不能直接套用到 A 股</b>。</div>
<h3>2026 改革观察（外部/媒体，未入库）</h3>
<div class="small">2024-10-08《证券市场程序化交易管理规定（试行）》施行；2025-07-07 沪深北交易所实施细则生效；2026 年上半年推动客户托管服务器搬离交易所机房、取消单一客户专属交易网关，7 月底关闭原有局域网交易线路、统一切换广域网；8 月媒体报道广域网交易/行情线路双向时延不得低于 2ms、全链路时延普遍增加约 2ms。上述为公开报道与用户提供线索，本地无交易所通知原文/完成度审计，不能据此确认全部机构已完成改造或公平性已改善。</div>
</div><div>
<h3>F 层输入契约（{{ inputs_by_layer.F|length }} 项）</h3>
<table><tr><th>输入</th><th>状态</th><th>缺失列</th></tr>
{% for r in inputs_by_layer.F %}<tr><td title="{{ r.desc }}">{{ r.key }}</td><td class="{{ 'good' if r.status == 'ready' else 'warn' }}">{{ r.status }}</td><td class="small">{{ r.missing_columns|join(', ') or '—' }}</td></tr>{% endfor %}</table>
<div class="small" style="margin-top:6px">当前输入就绪 <b>{{ status.market_fairness.inputs_ready }}</b>；本地只有有限的十档/单股逐笔历史，缺全市场订单消息（含失败/撤单）、端到端路由时延、交易所接入/费用/托管、零售执行成本与改革事件数据，<b>不能计算时延套利占比，也不能把 BIS 结果当成 A 股结论</b>。</div>
<h3>要证明“公平性改善”，至少看</h3>
<ul class="small"><li><b>相对时延分布：</b>不同参与者/路线/订单类型的端到端 p50/p90/p99，而不只是 WAN 最低 2ms；</li><li><b>普通投资者成本：</b>零售/小单的有效价差、价格冲击、成交率是否下降；</li><li><b>市场质量：</b>深度、价差、波动、价格发现与做市供给是否未被破坏；</li><li><b>订单消息层：</b>时延套利占比、失败尝试/撤单/成交比、报价寿命；</li><li><b>因果识别：</b>改革公告/执行前后的事件研究、处理/控制组、前趋势与持续性、独立数据。</li></ul>
<div class="links"><a href="../docs/交易公平与市场微观结构评价.md">→ 交易公平与微观结构备忘录</a><a href="../docs/财富与制度风险_文献与架构参考.md">→ 文献依据</a></div>
</div></div></div>

<div class="card"><h2>G · 货币流动性 vs 资本流动性 / 耐心资本 <span class="tag purple">新层 · 宏观资本结构</span> <span class="tag amber">G层0/4 · 外部观察未入库</span></h2>
<div class="two"><div>
<h3>不是同一个东西</h3>
<table><tr><th></th><th>货币流动性</th><th>长期资本 / 耐心资本</th></tr>
<tr><td>来源</td><td>存款、信贷、短期融资</td><td>保险、养老金、社保/年金、长期权益资金</td></tr>
<tr><td>目标</td><td>支付、融资、周转</td><td>长期风险承担与回报</td></tr>
<tr><td>期限/风险</td><td>偏短、风险承受有限</td><td>数年至数十年、可承担权益波动</td></tr>
<tr><td>观察</td><td>M1/M2、银行间利率</td><td>长期机构权益持仓/流通市值、长期净买入/M2增量、净现金回报</td></tr></table>
<div class="banner" style="margin-top:8px;border-color:rgba(251,191,36,.35);background:rgba(251,191,36,.06);color:#fde68a"><b>核心：</b>M2 大 ≠ 愿意长期承担权益风险的钱多；保险余额增长含价格/会计重估，<b>≠净买入</b>；长期资金<b>≠ patient capital</b>；缺企业回报与制度信用时，单推长期资金入市可能只是让长期资金承担原本不该承担的风险。</div>
<h3>外部观察（2026Q3，媒体/监管披露转载，未入库）</h3>
<ul class="small"><li>险资股票投资余额 <b>4.25 万亿</b>、股票+证券投资基金 <b>6.54 万亿</b>；股票占资金运用余额 <b>10.56%</b>（分母约 40.22 万亿，人身险+财产险合计口径）；若用更宽的 41.64 万亿口径，4.25/41.64≈10.21%——<b>分子分母口径先对齐</b>。</li><li>股票+基金余额较 2025Q4 的 5.70 万亿增加 <b>8342 亿</b>（股票约 +5123 亿、基金约 +3219 亿）；报道明确提示<b>余额增长不完全等于净买入</b>，含资产价格变化。</li><li>2025-01-23 政策：<b>力争</b>大型国有保险公司自 2025 年起每年新增保费的 <b>30%</b> 投资 A 股，并实施三年以上长周期考核；是“力争/大型国有”而非所有险企的硬性全覆盖。</li><li>若用本地全 A 自由流通市值代理（2026-09-30 约 96.0 万亿）作对照：4.25/96≈<b>4.4%</b>、6.54/96≈<b>6.8%</b>；分母为全 A 自由流通代理、保险口径可能含非 A 股，<b>只能作粗略参照，不是官方比率</b>。</li></ul>
<div class="small">公开报道另称 A 股有 2 亿多股票投资者、8 亿多基金持有人（2026-11 吴清）；用户提到的“7 亿基金投资人”及“2003 年”需按最新口径/上下文校对（公开资料有 2023 年林义相访谈；7 亿与 8 亿应区分统计时点/口径）。</div>
</div><div>
<h3>G 层输入契约（{{ inputs_by_layer.G|length }} 项；M2 复用 D 层）</h3>
<table><tr><th>输入</th><th>状态</th><th>缺失列</th></tr>
{% for r in inputs_by_layer.G %}<tr><td title="{{ r.desc }}">{{ r.key }}</td><td class="{{ 'good' if r.status == 'ready' else 'warn' }}">{{ r.status }}</td><td class="small">{{ r.missing_columns|join(', ') or '—' }}</td></tr>{% endfor %}</table>
<div class="small" style="margin-top:6px">当前输入就绪 <b>{{ status.capital_liquidity.inputs_ready }}</b>；缺险资分项/口径、长期资金净买入与负债久期/考核/换手、公司分红/回购/股权融资、政策落实事件；M2 本身也未入库。工具：长期权益占比、净买入/M2增量、净现金回报、余额→隐含净买入（价格剔除）。</div>
<h3>如何量化“资本流动性”</h3>
<ul class="small"><li><b>存量：</b>长期机构权益持仓 / A 股自由流通市值；同时看直接股票 vs 股票+基金、是否含 H 股/未上市股权。</li><li><b>增量：</b>长期资金年度<b>净买入</b> / M2 年度增量；不能用余额变化代替；分母为负/波动大时需谨慎。</li><li><b>净现金回报：</b>（年度现金分红 + 回购 − 股权融资）/ 股票总市值；这是企业向投资者返还的净现金。</li><li><b>耐心质量：</b>负债久期、考核周期、会计计量（FVTPL/FVOCI）、偿付能力/风险资本、换手与持仓期限、投资授权；不是单看规模。</li><li><b>证据升级条件：</b>净买入持续、久期/考核匹配、净现金回报改善、制度信用改善、估值/ERP 与投资者收益同步验证；不能只凭余额或指数。</li></ul>
<div class="links"><a href="../docs/货币流动性与资本流动性_G层.md">→ 资本流动性/耐心资本备忘录</a><a href="../docs/财富分布评价层.md">→ A–G 评价框架</a></div>
</div></div></div>

<div class="card"><h2>H · 市场供给与“四大力量”：IPO、减持、增发/再融资、反向机制 <span class="tag purple">新层 · 供给/政策</span> <span class="tag amber">H层0/6 · 外部观察未入库</span></h2>
<div class="two"><div>
<h3>李大霄的“四大力量”框架（观点，不是系统数据）</h3>
<div class="small">按 2026-01-15 公开报道，他所说的四股力量是 <b>IPO、减持、增发、反向机制</b>（“反向机制”被媒体解读为可能指做空或退市机制），并判断“现在还没有大规模推进”“现在是救市救起来的市场”。这是一个<b>供给端/政策状态</b>的观察框架，不能直接当成永久看多依据，也不能把“尚未大规模”误读为“没有供给”。</div>
<div class="banner" style="margin-top:8px;border-color:rgba(251,191,36,.35);background:rgba(251,191,36,.06);color:#fde68a"><b>2026 全年外部观察（媒体/Wind/Choice，未入库）：</b>IPO 约 144–145 家、募资约 2,373–2,381 亿元，数量同比约 +24%、募资同比约 +80%；重要股东<b>净减持</b>约 3,315 亿元（同比约 −12%）；现金分红+回购约 2.70 万亿元、融资约 1.04 万亿元，媒体口径“净回报”约 1.3 万亿元。再融资/定增的不同口径有分歧，需统一口径。结论：<b>IPO 已在加速，“尚未大规模”不是全年静态事实</b>；净减持回落、分红回购扩大对净供给有缓冲，但不能替代对企业回报和制度信用的判断。</div>
<h3>“反向机制”不能混为一谈</h3>
<ul class="small"><li><b>做空/融券/转融通：</b>价格发现与对冲工具，可能增加下行压力，也可能改善定价；需要看余额、成交占比、制度限制与顺周期放大。</li><li><b>退市/出清：</b>长期提升市场质量，但短期影响壳价值/小票；不是单纯的“供给扩张”。</li><li>两者都属于“反向机制”的候选解释，必须分开数据化；不能用一句“反向机制没推进”覆盖。</li></ul>
</div><div>
<h3>H 层输入契约（{{ inputs_by_layer.H|length }} 项）</h3>
<table><tr><th>输入</th><th>状态</th><th>缺失列</th></tr>
{% for r in inputs_by_layer.H %}<tr><td title="{{ r.desc }}">{{ r.key }}</td><td class="{{ 'good' if r.status == 'ready' else 'warn' }}">{{ r.status }}</td><td class="small">{{ r.missing_columns|join(', ') or '—' }}</td></tr>{% endfor %}</table>
<div class="small" style="margin-top:6px">当前输入就绪 <b>{{ status.supply_balance.inputs_ready }}</b>；本地缺 IPO/减持/再融资/解禁/反向机制/供给政策数据，<b>不计算净供给、未计算供给压力</b>。工具：净权益供给（IPO+再融资+净减持−回购）、净供给/自由流通市值、解禁潜在供给/自由流通市值、融券余额/自由流通市值。</div>
<h3>净供给与长期资本的平衡</h3>
<div class="formula">净权益供给 = IPO + 再融资/增发 + 净减持 − 回购<br>净供给/自由流通市值；解禁潜在供给/自由流通市值；做空余额/自由流通市值</div>
<ul class="small"><li><b>不能只看“未开放”：</b>被压制的 IPO/减持/再融资/解禁是<b>潜在未来供给</b>，政策节奏变化会改变供需；把“尚未大规模”当永久看多，是把政策状态当结构性事实。</li><li><b>也不能只看净供给：</b>发行/再融资若投向高回报项目、做空改善定价，未必是坏事；关键看发行质量、定价、资金用途、投资者回报与制度执行。</li><li><b>与 G 层配合：</b>净供给要靠长期资本净买入吸收；若长期资金是余额增长而非净买入、企业净现金回报差，供给释放更容易形成压力。</li><li><b>与 A/C/F 层配合：</b>看指数/普通股票收益、账户收益、零售成本，避免“指数被供给政策托住但投资者没赚到”。</li></ul>
<div class="links"><a href="../docs/市场供给与四大力量_H层.md">→ 市场供给/四大力量备忘录</a><a href="../docs/货币流动性与资本流动性_G层.md">→ G层资本流动性</a></div>
</div></div></div>

<div class="card"><h2>参考架构与前沿文献 <span class="tag">方法依据</span></h2>
<div class="three small">
<div><b>系统架构</b><ul><li><a href="https://arxiv.org/abs/2009.11189">Qlib: An AI-oriented Quantitative Investment Platform</a>（Data/Model/Portfolio/Execution 分层；评价与执行分离）</li><li><a href="https://www.cfainstitute.org/insights/professional-learning/refresher-readings/2026/overview-of-the-global-investment-performance-standards">CFA Institute GIPS</a>：TWR 与管理业绩、MWR 与投资者体验并列</li></ul></div>
<div><b>市场结构与制度风险</b><ul><li>Zaremba et al. (2021), <i>Herding for profits: Market breadth and the cross-section of global equity returns</i>, Economic Modelling</li><li>Hail &amp; Leuz (2006), <i>International differences in the cost of equity capital</i>, JAR</li><li>Jackson &amp; Roe (2009), <i>Public and private enforcement of securities laws</i>, JFE</li><li>Pástor &amp; Veronesi (2013), <i>Political uncertainty and risk premia</i>, JFE</li><li>Aquilina, Budish &amp; O'Neill (2022), <i>Quantifying the High-Frequency Trading "Arms Race"</i>, QJE；Budish, Cramton &amp; Shim (2015), <i>Frequent Batch Auctions</i>, QJE</li></ul></div>
<div><b>投资者与财富分布</b><ul><li>An, Lou &amp; Shi (2022), <i>Wealth redistribution in bubbles and crashes</i>, JME（中国账户数据）</li><li>Barber, Lee, Liu &amp; Odean (2009), <i>Just How Much Do Individual Investors Lose by Trading?</i>, RFS</li><li>Hou &amp; Robinson (2006), <i>Industry concentration and average stock returns</i>, JF；Moskowitz &amp; Grinblatt (1999), <i>Do Industries Explain Momentum?</i>, JF</li></ul></div>
</div>
<div class="small" style="margin-top:8px">完整引用、DOI、每篇文献对应的层与设计含义见 <a href="../docs/财富与制度风险_文献与架构参考.md">文献与架构参考</a>。</div>
</div>

<div class="card"><h2>吸收规则与治理</h2>
<div class="chips"><span>A 层：策略评价 / 市场结构仪表盘</span><span>B 层：估值与风险补偿；待数据后计算</span><span>C 层：结果评价，不能由行情反推</span><span>D 层：宏观/政策事件研究</span><span>不进 alpha 因子库</span><span>不进生产白名单</span></div>
<ul class="small"><li><b>已采用：</b>每个策略报告附 CW/EW/中位数/上涨占比/Top10 贡献、集中度状态/翻转、策略上下文切片。</li><li><b>暂不采用为信号：</b>集中度翻转/领先行业切换/ERP/制度风险溢价需要预注册、滞后、与 network 增量、独立留出；目前均未通过。</li><li><b>数据质量：</b>旧 <code>float_mcap.parquet</code> 仅覆盖 eligible_ic，2024-09-30 仅 2,134/5,037 只，制造过 HHI 0.0571 的假峰值；本层用日线重建到 0.0290，并保留覆盖审计。行业改用静态最新行业近似，逐月覆盖见 <code>industry_coverage_month_end.csv</code>；2019-08～2020-03 仅 1 只股票的旧结果已废弃。</li><li><b>不可冒充：</b>个股收益中位数 ≠ 投资者账户收益中位数；E/P−rf ≠ 纯 ERP；股债利差 ≠ 制度性风险溢价；制度规则发布 ≠ 制度信用形成。</li></ul>
<div class="links"><a href="wealth/INDUSTRY_CONCENTRATION.md">行业集中度与翻转</a><a href="../docs/财富分布评价层.md">四层设计与数据缺口</a><a href="../docs/制度性风险溢价与股债利差.md">制度性风险溢价备忘录</a><a href="../docs/财富与制度风险_文献与架构参考.md">文献与架构参考</a><a href="wealth/layer_status.json">layer_status.json</a></div>
</div>

<div class="footer">生成时间 {{ now }} · 研究原型，不构成投资建议 · 不连接券商、不自动下单 · 历史表现不代表未来<br>
数据：fullA_v2 日线 + 全市场自由流通市值代理（volume/turn 反推）；价格收益，不含分红；最新月末 {{ k.latest_ym }}{% if k.partial %} 为部分月{% else %} 为完整月{% endif %}；外部观察数据未写入数据湖。</div>
</div></body></html>"""
    verdict_html = f'<div class="small" style="margin-top:8px"><b>当前状态：</b>{status.get("erp_institutional", {}).get("verdict", "")}</div>'
    html = Template(template).render(
        k=kpi, kpi=kpi, state_rows=state_rows, chart=_svg_hhi(monthly), top_rows=top_rows, top_amt_rows=top_amt_rows,
        factor_rows=factor_rows, factor_rows_amt=factor_rows_amt, strategy_state_rows=strategy_state_rows,
        indicator_rows=indicator_rows, indicator_all=indicator_all, high_6m_n=high_6m_n,
        breadth_rows=breadth_rows, event_data=event_data, lead=lead, context_rows=context_rows, n_months=len(monthly),
        spectral=spectral, spectral_rows=spectral_rows,
        verdict_html=verdict_html, inputs_by_layer=inputs_by_layer, status=status,
        now=datetime.now().strftime("%Y-%m-%d %H:%M"),
    )
    return html


def render(out_dir: Path = OUT, dashboard_path: Path = DASHBOARD) -> str:
    monthly, breadth, industry, context, factor_state, strategy_state, indicator_ic = _load_frames(out_dir)
    spectral_path = out_dir / "spectral_summary.json"
    spectral = json.loads(spectral_path.read_text(encoding="utf-8")) if spectral_path.exists() else {}
    status_path = out_dir / "layer_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else layer_status(ROOT)
    html = render_page(monthly, breadth, industry, context, status, factor_state, strategy_state, indicator_ic, spectral=spectral)
    out = Path(dashboard_path)
    out.write_text(html, encoding="utf-8", newline="\n")
    return str(out)


def refresh() -> Path:
    """Rebuild A-layer data, strategy context, readiness status and the page."""
    from .context import build_strategy_context
    from .industry import collect, write_outputs
    from .indicator_eval import build_indicator_eval
    from .cycles import build_spectral
    data = collect()
    write_outputs(data)
    build_strategy_context()
    build_indicator_eval()
    build_spectral()
    write_status(ROOT)
    p = render()
    try:
        from ..standard.navigation import inject_file
        inject_file(Path(p), "wealth")
    except Exception:
        pass
    return Path(p)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build and render the wealth / institutional dashboard")
    parser.add_argument("--render-only", action="store_true", help="use existing CSV/JSON, do not recompute")
    args = parser.parse_args(argv)
    if args.render_only:
        p = render()
        try:
            from ..standard.navigation import inject_file
            inject_file(Path(p), "wealth")
        except Exception:
            pass
    else:
        p = refresh()
    print("saved", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
