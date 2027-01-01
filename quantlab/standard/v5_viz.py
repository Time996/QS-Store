"""Visualization page for composite enhancement v5: reports/composite_enhance_v5.html.

The page is deliberately built from the committed report JSON (plus HS300
month-end closes) so every chart is reproducible from the same results the
tables cite.  It is a research display, not a trading signal.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime

import numpy as np
import pandas as pd
from jinja2 import Template

from ..core.paths import REPORTS, ROOT
from .navigation import inject_file

C_GREEN = "#34d399"
C_AMBER = "#fbbf24"
C_BLUE = "#60a5fa"
C_ROSE = "#fb7185"
C_MUT = "#8b95a7"
C_PURPLE = "#a78bfa"

CYCLES = [
    ("monthly", "1M"),
    ("quarterly", "3M"),
    ("semi_annual", "6M"),
    ("annual", "12M"),
    ("two_year", "24M"),
]


def _load(name: str, default=None):
    p = REPORTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


def _pct(x: float, digits: int = 2) -> str:
    return f"{x * 100:.{digits}f}%".replace("-", "−")


def _spct(x: float, digits: int = 2) -> str:
    return f"{x * 100:+.{digits}f}%".replace("-", "−")


def _num(x, digits: int = 2) -> str:
    return "—" if x is None else f"{x:.{digits}f}".replace("-", "−")


def _legend(items: list[tuple[str, str]]) -> str:
    return '<div class="legend">' + "".join(
        f'<span><i style="background:{c}"></i>{n}</span>' for n, c in items) + "</div>"


def _line_chart(dates: list[str], series: list[tuple[str, list[float], str, bool]],
                *, height: int = 340, label_ends: bool = True, y_fmt: str = "{:.2f}",
                x_step: int | None = None) -> str:
    """Small dependency-free SVG line chart."""
    W, L, R, T, B = 980, 58, 100 if label_ends else 22, 16, 34
    n = len(dates)
    vals = [v for _, ys, _, _ in series for v in ys if v is not None]
    lo, hi = min(vals), max(vals)
    pad = (hi - lo) * 0.07 or 0.05
    lo, hi = lo - pad, hi + pad

    def X(i):
        return L + i * (W - L - R) / max(1, n - 1)

    def Y(v):
        return T + (hi - v) / (hi - lo) * (height - T - B)

    grid = ""
    for v in np.linspace(lo, hi, 5):
        grid += (f'<line x1="{L}" y1="{Y(v):.1f}" x2="{W - R}" y2="{Y(v):.1f}" stroke="#1f2b3d"/>'
                 f'<text x="{L - 8}" y="{Y(v) + 4:.1f}" text-anchor="end" fill="#7c899d" font-size="10">{y_fmt.format(v)}</text>')
    paths = ""
    for name, ys, color, dashed in series:
        pts = " ".join(f"{X(i):.1f},{Y(float(v)):.1f}" for i, v in enumerate(ys) if v is not None)
        dash = ' stroke-dasharray="6 5"' if dashed else ""
        paths += f'<polyline fill="none" stroke="{color}" stroke-width="2.2"{dash} points="{pts}"><title>{name}</title></polyline>'
        if label_ends:
            paths += f'<text x="{X(n - 1) + 7:.1f}" y="{Y(float(ys[-1])) + 4:.1f}" fill="{color}" font-size="10.5">{name}</text>'
    step = x_step or max(1, n // 7)
    idx = list(range(0, n, step))
    if idx[-1] != n - 1:
        idx.append(n - 1)
    xt = "".join(f'<text x="{X(i):.1f}" y="{height - 9}" text-anchor="middle" fill="#7c899d" font-size="9.5">{dates[i][:7]}</text>'
                 for i in idx)
    return (f'<svg viewBox="0 0 {W} {height}" role="img" aria-label="line chart">'
            f'{grid}{paths}{xt}</svg>')


def _bar_chart(cats: list[str], series: list[tuple[str, list[float], str]], *, height: int = 300,
               y_min: float | None = None, y_max: float | None = None, label_fmt: str = "{:+.1f}%",
               cat_notes: list[str] | None = None) -> str:
    W, L, R, T, B = 980, 62, 20, 28, 48
    n, m = len(cats), len(series)
    vals = [v for _, ys, _ in series for v in ys]
    lo = min(0.0, min(vals)) if y_min is None else y_min
    hi = max(0.0, max(vals)) if y_max is None else y_max
    pad = (hi - lo) * 0.10 or 0.1
    lo, hi = lo - (pad if y_min is None else 0), hi + (pad if y_max is None else 0)

    def Y(v):
        return T + (hi - v) / (hi - lo) * (height - T - B)

    grid = ""
    for v in np.linspace(lo, hi, 5):
        grid += (f'<line x1="{L}" y1="{Y(v):.1f}" x2="{W - R}" y2="{Y(v):.1f}" stroke="#1f2b3d"/>'
                 f'<text x="{L - 8}" y="{Y(v) + 4:.1f}" text-anchor="end" fill="#7c899d" font-size="10">{label_fmt.format(v * 100)}</text>')
    zero = Y(0.0)
    if lo < 0 < hi:
        grid += f'<line x1="{L}" y1="{zero:.1f}" x2="{W - R}" y2="{zero:.1f}" stroke="#4b5b72" stroke-width="1.2"/>'
    group = (W - L - R) / n
    gap = 6
    bw = min(38, (group * 0.72) / max(1, m))
    bars = ""
    for i, cat in enumerate(cats):
        cx = L + (i + 0.5) * group
        x0 = cx - (m * bw + (m - 1) * gap) / 2
        for j, (name, ys, color) in enumerate(series):
            v = float(ys[i])
            x = x0 + j * (bw + gap)
            y = Y(v) if v >= 0 else Y(0)
            h = abs(Y(v) - Y(0))
            bars += f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{max(1.0, h):.1f}" rx="3" fill="{color}"><title>{name}: {label_fmt.format(v * 100)}</title></rect>'
            ty = y - 5 if v >= 0 else y + h + 12
            bars += f'<text x="{x + bw / 2:.1f}" y="{ty:.1f}" text-anchor="middle" fill="{color}" font-size="9.5">{label_fmt.format(v * 100)}</text>'
        bars += f'<text x="{cx:.1f}" y="{height - 24}" text-anchor="middle" fill="#9aa7ba" font-size="11">{cat}</text>'
        if cat_notes:
            bars += f'<text x="{cx:.1f}" y="{height - 9}" text-anchor="middle" fill="#7c899d" font-size="9">n={cat_notes[i]}</text>'
    return f'<svg viewBox="0 0 {W} {height}" role="img" aria-label="bar chart">{grid}{bars}</svg>'


def _hbar_chart(cats: list[str], series: list[tuple[str, list[float], str]], *,
                row_h: int = 30, left: int = 132, right: int = 70, label_fmt: str = "{:.1f}%") -> str:
    W = 980
    n = len(cats)
    top, bottom = 10, 12
    H = top + bottom + n * row_h
    mx = max(v for _, ys, _ in series for v in ys) * 1.08 or 0.01
    bh = 9
    gap = 3
    rows = ""
    for i, cat in enumerate(cats):
        y0 = top + i * row_h
        rows += f'<text x="{left - 8}" y="{y0 + 17}" text-anchor="end" fill="#9aa7ba" font-size="11">{cat}</text>'
        for j, (name, ys, color) in enumerate(series):
            v = ys[i]
            w = max(0.0, v / mx * (W - left - right))
            y = y0 + j * (bh + gap)
            rows += (f'<rect x="{left}" y="{y}" width="{w:.1f}" height="{bh}" rx="2" fill="{color}"><title>{name}: {label_fmt.format(v * 100)}</title></rect>'
                     f'<text x="{left + w + 6:.1f}" y="{y + 8}" fill="{color}" font-size="10">{label_fmt.format(v * 100)}</text>')
    return f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="industry weight chart">{rows}</svg>'


def _hs300_nav(dates: list[str], base_date: str = "2022-12-30") -> list[float]:
    con = sqlite3.connect(str(ROOT / "data" / "quant.db"))
    try:
        ix = pd.read_sql_query("SELECT date, close FROM index_daily WHERE index_code='000300' ORDER BY date", con)
    finally:
        con.close()
    ix["date"] = ix["date"].astype(str)
    s = ix.set_index("date")["close"].astype(float).sort_index()

    def at(dt: str) -> float:
        if dt in s.index:
            return float(s.loc[dt])
        prior = s.loc[:dt]
        return float(prior.iloc[-1]) if len(prior) else float("nan")

    base = at(base_date)
    return [at(d) / base for d in dates]


def _yearly_from_nav(dates: list[str], nav: list[float], years: list[int]) -> dict[str, float]:
    out, prev = {}, 1.0
    for y in years:
        idx = [i for i, d in enumerate(dates) if d[:4] == str(y)]
        if not idx:
            continue
        last = nav[idx[-1]]
        out[str(y)] = last / prev - 1.0
        prev = last
    return out


def _drawdown(nav: list[float]) -> list[float]:
    arr = np.asarray(nav, dtype=float)
    return (arr / np.maximum.accumulate(arr) - 1.0).tolist()


def render() -> str:
    d = _load("composite_enhance_v5.json") or {}
    if not d or "variants" not in d:
        raise RuntimeError("composite_enhance_v5.json missing; run python -m quantlab.pipeline.composite_enhance_v5 first")
    qh, qb = d["variants"]["quarterly_high"], d["variants"]["quarterly_balanced"]

    # ---- underlying series -------------------------------------------------
    dates = ["2022-12-30"] + [p["date"] for p in qh["monthly_path"]]
    high_nav = [1.0] + [p["nav"] for p in qh["monthly_path"]]
    bal_nav = [1.0] + [p["nav"] for p in qb["monthly_path"]]
    hs_nav = _hs300_nav(dates)
    high_dd, bal_dd, hs_dd = _drawdown(high_nav), _drawdown(bal_nav), _drawdown(hs_nav)

    nav_svg = _line_chart(
        dates,
        [("quarterly_high", high_nav, C_GREEN, False),
         ("quarterly_balanced", bal_nav, C_AMBER, False),
         ("HS300", hs_nav, C_MUT, True)],
        y_fmt="{:.2f}", label_ends=True)
    dd_svg = _line_chart(
        dates,
        [("quarterly_high", high_dd, C_GREEN, False),
         ("quarterly_balanced", bal_dd, C_AMBER, False)],
        y_fmt="{:.1%}", height=310, label_ends=False)
    hs_dd_svg = _line_chart(
        dates, [("HS300", hs_dd, C_ROSE, True)],
        y_fmt="{:.0%}", height=310, label_ends=True)

    cyc_cats = [label for _, label in CYCLES]
    cyc_notes = [str(d["variants"][f"{c}_high"]["all"]["periods"]) for c, _ in CYCLES]
    cyc_high = [d["variants"][f"{c}_high"]["all"]["cagr"] for c, _ in CYCLES]
    cyc_bal = [d["variants"][f"{c}_balanced"]["all"]["cagr"] for c, _ in CYCLES]
    cyc_high_mdd = [d["variants"][f"{c}_high"]["mdd_monthly_path"] for c, _ in CYCLES]
    cyc_bal_mdd = [d["variants"][f"{c}_balanced"]["mdd_monthly_path"] for c, _ in CYCLES]
    cagr_svg = _bar_chart(cyc_cats, [("高年化", cyc_high, C_GREEN), ("均衡", cyc_bal, C_AMBER)],
                          y_min=0.0, height=290, cat_notes=cyc_notes)
    mdd_svg = _bar_chart(cyc_cats, [("高年化", cyc_high_mdd, C_GREEN), ("均衡", cyc_bal_mdd, C_AMBER)],
                         y_max=0.0, height=290, label_fmt="{:+.1f}%", cat_notes=cyc_notes)

    years = [2023, 2024, 2025, 2026]
    y_high = [qh["yearly"].get(str(y), 0.0) for y in years]
    y_bal = [qb["yearly"].get(str(y), 0.0) for y in years]
    y_hs = _yearly_from_nav(dates, hs_nav, years)
    yearly_svg = _bar_chart([str(y) for y in years],
                            [("quarterly_high", y_high, C_GREEN),
                             ("quarterly_balanced", y_bal, C_AMBER),
                             ("HS300", [y_hs.get(str(y), 0.0) for y in years], C_MUT)],
                            height=310)

    ind_union: list[str] = []
    for src in (qh["concentration"].get("industry_avg_top", {}), qb["concentration"].get("industry_avg_top", {})):
        for k in src:
            if k not in ind_union:
                ind_union.append(k)
    ind_svg = _hbar_chart(
        ind_union,
        [("高年化", [qh["concentration"].get("industry_avg_top", {}).get(k, 0.0) for k in ind_union], C_GREEN),
         ("均衡", [qb["concentration"].get("industry_avg_top", {}).get(k, 0.0) for k in ind_union], C_AMBER)])

    # ---- tables / cards ---------------------------------------------------
    cycle_rows = []
    for cyc, label in CYCLES:
        h, b = d["variants"][f"{cyc}_high"], d["variants"][f"{cyc}_balanced"]
        cycle_rows.append({
            "cycle": label, "n": h["all"]["periods"],
            "h_total": _pct(h["all"]["total"]), "h_cagr": _pct(h["all"]["cagr"]),
            "h_sharpe": _num(h["all"]["sharpe"]), "h_path": _pct(h["mdd_monthly_path"]),
            "h_end": _pct(h["all"]["mdd"]), "h_t": _num(h["all"]["excess_hs_t"]),
            "h_p": f"{h['boot_p_excess_hs']:.3f}" if h.get("boot_p_excess_hs") is not None else "—",
            "h_dsr": f"{h['dsr']:.3f}" if h.get("dsr") is not None else "—",
            "b_cagr": _pct(b["all"]["cagr"]), "b_path": _pct(b["mdd_monthly_path"]),
            "b_end": _pct(b["all"]["mdd"]), "b_t": _num(b["all"]["excess_hs_t"]),
            "b_p": f"{b['boot_p_excess_hs']:.3f}" if b.get("boot_p_excess_hs") is not None else "—",
            "b_dsr": f"{b['dsr']:.3f}" if b.get("dsr") is not None else "—",
        })
    yearly_rows = [{
        "year": y,
        "high": _spct(y_high[i]), "bal": _spct(y_bal[i]),
        "hs": _spct(y_hs.get(str(y), float("nan"))),
    } for i, y in enumerate(years)]
    factor_rows = []
    for dt, sel in d["factor_history"].items():
        meta = d["factor_selection_meta"].get(dt, {})
        chips = "".join(
            f'<span class="chip {"pos" if x["sign"] > 0 else "neg"}">{x["factor"]} {"+" if x["sign"] > 0 else "−"}'
            f'<small> q={x["q_bh"]:.3f}</small></span>' for x in sel)
        factor_rows.append({
            "date": dt, "chips": chips, "n": meta.get("n_selected", len(sel)),
            "npass": meta.get("n_fdr_pass", "—"), "fallback": bool(meta.get("fdr_fallback")),
        })

    val_rows = []
    for label, v in (("高年化", qh), ("均衡", qb)):
        val, post = v["val_2023"], v["posthoc_2024_2026"]
        val_rows.append({
            "label": label,
            "val_n": val.get("periods"), "val": _pct(val.get("total", 0)),
            "val_hs": _pct(val.get("hs300_total", 0)),
            "val_ex": _spct(val.get("excess_hs_mean", 0)),
            "post_n": post.get("periods"), "post": _pct(post.get("total", 0)),
            "post_hs": _pct(post.get("hs300_total", 0)),
            "post_ex": _spct(post.get("excess_hs_mean", 0)),
        })

    def _hold(v):
        return [{"code": h["code"], "industry": h.get("industry", "—"),
                 "weight": f"{h['weight'] * 100:.2f}%"} for h in v["top_holdings_last"][:5]]

    kpis = {
        "high": {
            "cagr": _pct(qh["all"]["cagr"]), "total": _spct(qh["all"]["total"]),
            "sharpe": _num(qh["all"]["sharpe"]), "path": _pct(qh["mdd_monthly_path"]),
            "end": _pct(qh["all"]["mdd"]), "ex": _spct(qh["all"]["excess_hs_mean"]),
            "t": _num(qh["all"]["excess_hs_t"]), "p": f"{qh['boot_p_excess_hs']:.3f}",
            "dsr": f"{qh['dsr']:.3f}", "stress": _spct(qh["cost_stress2_all"]["total"]),
            "turn": _num(qh["all"]["avg_turnover"]), "cost": _pct(qh["all"]["total_cost"]),
            "hs": _pct(qh["all"].get("hs300_total", 0.0)), "pool": _pct(qh["all"].get("pool_total", 0.0)),
        },
        "bal": {
            "cagr": _pct(qb["all"]["cagr"]), "total": _spct(qb["all"]["total"]),
            "sharpe": _num(qb["all"]["sharpe"]), "path": _pct(qb["mdd_monthly_path"]),
            "end": _pct(qb["all"]["mdd"]), "ex": _spct(qb["all"]["excess_hs_mean"]),
            "t": _num(qb["all"]["excess_hs_t"]), "p": f"{qb['boot_p_excess_hs']:.3f}",
            "dsr": f"{qb['dsr']:.3f}", "stress": _spct(qb["cost_stress2_all"]["total"]),
            "turn": _num(qb["all"]["avg_turnover"]), "cost": _pct(qb["all"]["total_cost"]),
            "hs": _pct(qb["all"].get("hs300_total", 0.0)), "pool": _pct(qb["all"].get("pool_total", 0.0)),
        },
        "gap_pp": f"{(qh['all']['cagr'] - qb['all']['cagr']) * 100:+.2f}",
    }
    conc = {
        "high": {
            "bank": _pct(qh["concentration"]["bank_avg_weight"], 1),
            "fin": _pct(qh["concentration"]["financial_avg_weight"], 1),
            "max_stock": _pct(qh["concentration"]["max_stock_weight_observed"], 0),
            "max_ind": _pct(qh["concentration"]["max_industry_weight_observed"], 0),
            "holds": _hold(qh),
        },
        "bal": {
            "bank": _pct(qb["concentration"]["bank_avg_weight"], 1),
            "fin": _pct(qb["concentration"]["financial_avg_weight"], 1),
            "max_stock": _pct(qb["concentration"]["max_stock_weight_observed"], 0),
            "max_ind": _pct(qb["concentration"]["max_industry_weight_observed"], 0),
            "holds": _hold(qb),
        },
    }

    css = """
:root{--bg:#090d15;--card:#111827;--line:#233046;--tx:#e7ecf5;--mut:#8b95a7;--green:#34d399;--amber:#fbbf24;--rose:#fb7185;--blue:#60a5fa}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--tx);font:14px/1.65 "Segoe UI","Microsoft YaHei",sans-serif}a{color:var(--blue);text-decoration:none}a:hover{text-decoration:underline}
.wrap{max-width:1320px;margin:0 auto;padding:24px 24px 60px}.kick{font-size:11px;letter-spacing:.15em;color:var(--blue);font-weight:700}.hero h1{font-size:28px;margin:4px 0}.sub{color:var(--mut);font-size:12px}
.banner{border:1px solid rgba(251,191,36,.35);background:rgba(251,191,36,.06);color:#fde68a;border-radius:10px;padding:10px 14px;font-size:12px;margin:14px 0}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:15px 17px;margin-bottom:15px}.card h2{font-size:15px;margin:0 0 8px;display:flex;gap:8px;align-items:center;flex-wrap:wrap}.tag{font-size:10px;border:1px solid var(--line);border-radius:20px;padding:2px 7px;color:var(--mut)}.small{font-size:11.5px}.mut{color:var(--mut)}.good{color:var(--green)}.bad{color:var(--rose)}.warn{color:var(--amber)}
.profiles{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:14px 0}.profile{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px}.profile.high{border-top:2px solid var(--green)}.profile.bal{border-top:2px solid var(--amber)}
.ph{display:flex;justify-content:space-between;align-items:baseline;gap:10px}.ph b{font-size:15px}.ph span{font-size:11px;color:var(--mut)}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin-top:10px}.kpi{background:#0c1422;border:1px solid var(--line);border-radius:8px;padding:8px 10px}.kpi .k{font-size:10px;color:var(--mut)}.kpi .v{font-size:19px;font-weight:700;line-height:1.25;font-variant-numeric:tabular-nums}.kpi .s{font-size:10px;color:var(--mut)}
.two{display:grid;grid-template-columns:1fr 1fr;gap:14px}.three{display:grid;grid-template-columns:1.1fr .9fr;gap:14px}.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:11px;color:var(--mut);margin:2px 0 4px}.legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:4px}
.chart svg{width:100%;height:auto;display:block}.chart{margin-top:4px}
.tablewrap{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:11px}th,td{padding:6px 7px;border-bottom:1px solid #1c283b;text-align:left;white-space:nowrap}th{color:var(--mut);font-weight:600;font-size:10.5px}.num{text-align:right;font-variant-numeric:tabular-nums}.mutrow{color:var(--mut)}
.chip{display:inline-block;background:#0c1422;border:1px solid var(--line);border-radius:6px;padding:2px 5px;margin:1px 2px;font-size:10.5px}.chip.pos{border-color:rgba(52,211,153,.35);color:#a7f3d0}.chip.neg{border-color:rgba(251,113,133,.35);color:#fecdd3}.chip small{color:var(--mut)}
.bar{display:flex;height:9px;border-radius:6px;overflow:hidden;background:#1c283b;margin:6px 0}.bar i{display:block;height:100%}.kv{display:flex;justify-content:space-between;gap:10px;border-bottom:1px solid #1c283b;padding:5px 0;font-size:11.5px}.kv b{font-variant-numeric:tabular-nums}.footer{font-size:11px;color:var(--mut);margin-top:18px}.two.tight{gap:10px}.list{font-size:11.5px;padding-left:18px}.list li{margin:4px 0}
@media(max-width:900px){.profiles,.two,.three{grid-template-columns:1fr}.kpis{grid-template-columns:repeat(2,1fr)}}
"""
    html = Template("""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>复合强化策略 v5 可视化 · Multi-cycle</title>
<style>{{ css }}</style></head><body><div class="wrap">
<div class="hero"><div class="kick">COMPOSITE ENHANCEMENT V5 · MULTI-CYCLE · 2027-01-01</div><h1>复合强化策略 v5：多周期、高年化与回撤</h1><div class="sub">value + low_risk 核心 · 年度选因子 · 1M/3M/6M/12M/24M · high / balanced 两档集中度 · 修复 FDR/BH/前向收益三处 bug；多周期收益口径修正后</div></div>
<div class="banner"><b>2027-01-01 口径修正：</b>持有期与月度路径改为日 fwd_1 复利的精确区间总收益，旧月末 fwd_20 连乘的数值已作废。<b>修正后季度高年化档 2023Q1–2026Q4 年化 {{ kpis.high.cagr }}、累计 {{ kpis.high.total }}、Sharpe {{ kpis.high.sharpe }}、月度路径回撤 {{ kpis.high.path }}（期末回撤 {{ kpis.high.end }}）</b>；均衡档年化 {{ kpis.bal.cagr }}、月度路径回撤 {{ kpis.bal.path }}。高年化与均衡年化差 {{ kpis.gap_pp }}pp，且高年化回撤更大；<b>仍不显著、无干净 OOS、DSR 接近 0、银行/金融集中度高、不进白名单</b>。<a href="../docs/复合强化策略_v5_多周期与高年化.md">完整报告</a> · <a href="composite_enhance_v5.json">JSON</a> · <a href="standard.html">标准台</a> · <a href="factors.html">因子页</a></div>

<div class="profiles">
 <div class="profile high"><div class="ph"><b>季度高年化 · quarterly_high</b><span>单票≤10% / 行业≤50%</span></div>
 <div class="kpis">
  <div class="kpi"><div class="k">年化</div><div class="v good">{{ kpis.high.cagr }}</div><div class="s">2023Q1–2026Q4 · 16季</div></div>
  <div class="kpi"><div class="k">累计净</div><div class="v">{{ kpis.high.total }}</div><div class="s">HS300 {{ kpis.high.hs }} · 池 {{ kpis.high.pool }}</div></div>
  <div class="kpi"><div class="k">Sharpe</div><div class="v">{{ kpis.high.sharpe }}</div><div class="s">月度路径回撤 {{ kpis.high.path }}</div></div>
  <div class="kpi"><div class="k">期末回撤</div><div class="v bad">{{ kpis.high.end }}</div><div class="s">仅期末点，会低估期内</div></div>
  <div class="kpi"><div class="k">相对HS300/季</div><div class="v good">{{ kpis.high.ex }}</div><div class="s">t={{ kpis.high.t }} · boot p={{ kpis.high.p }}</div></div>
  <div class="kpi"><div class="k">2×成本累计</div><div class="v good">{{ kpis.high.stress }}</div><div class="s">换手 {{ kpis.high.turn }}/季 · 成本 {{ kpis.high.cost }}</div></div>
  <div class="kpi"><div class="k">DSR</div><div class="v bad">{{ kpis.high.dsr }}</div><div class="s">n_trials=10，未计因子筛选</div></div>
  <div class="kpi"><div class="k">因子数</div><div class="v">4→6</div><div class="s">2022/23 4个；2024/25 fallback 6个</div></div>
 </div></div>
 <div class="profile bal"><div class="ph"><b>季度均衡 · quarterly_balanced</b><span>单票≤5% / 行业≤20%</span></div>
 <div class="kpis">
  <div class="kpi"><div class="k">年化</div><div class="v warn">{{ kpis.bal.cagr }}</div><div class="s">2023Q1–2026Q4 · 16季</div></div>
  <div class="kpi"><div class="k">累计净</div><div class="v">{{ kpis.bal.total }}</div><div class="s">高年化只高约 {{ kpis.gap_pp }}pp</div></div>
  <div class="kpi"><div class="k">Sharpe</div><div class="v">{{ kpis.bal.sharpe }}</div><div class="s">月度路径回撤 {{ kpis.bal.path }}</div></div>
  <div class="kpi"><div class="k">期末回撤</div><div class="v bad">{{ kpis.bal.end }}</div><div class="s">仅期末点，会低估期内</div></div>
  <div class="kpi"><div class="k">相对HS300/季</div><div class="v good">{{ kpis.bal.ex }}</div><div class="s">t={{ kpis.bal.t }} · boot p={{ kpis.bal.p }}</div></div>
  <div class="kpi"><div class="k">2×成本累计</div><div class="v good">{{ kpis.bal.stress }}</div><div class="s">换手 {{ kpis.bal.turn }}/季 · 成本 {{ kpis.bal.cost }}</div></div>
  <div class="kpi"><div class="k">DSR</div><div class="v bad">{{ kpis.bal.dsr }}</div><div class="s">n_trials=10，未计因子筛选</div></div>
  <div class="kpi"><div class="k">银行/金融</div><div class="v">{{ conc.bal.bank }}<small style="font-size:12px"> / {{ conc.bal.fin }}</small></div><div class="s">高年化：{{ conc.high.bank }} / {{ conc.high.fin }}</div></div>
 </div></div>
</div>

<div class="card"><h2>1 · 月度净值路径：高年化 vs 均衡 vs HS300 <span class="tag">2022-12-30 起点=1 · 月度路径</span></h2>
{{ legend_nav|safe }}<div class="chart">{{ nav_svg|safe }}</div>
<div class="small mut">策略曲线来自 v5 的 `monthly_path`（与 `mdd_monthly_path` 同一条路径；买入持有权重、成本在持有期期初扣）；HS300 用同一月末收盘。修正后高年化期末约 2.05×、均衡约 2.05×、HS300 约 1.03×。不是日频净值。</div></div>

<div class="card"><h2>2 · 月度路径回撤：期末回撤 {{ kpis.high.end }} 低估了期内波动 <span class="tag">高年化月度路径 {{ kpis.high.path }} · 均衡 {{ kpis.bal.path }} · HS300 约 −22.6%</span></h2>
<div class="two tight">
 <div><div class="small mut">策略月度路径回撤（独立纵轴，便于看清 −5%/−6%）</div>{{ legend_dd|safe }}<div class="chart">{{ dd_svg|safe }}</div></div>
 <div><div class="small mut">HS300 月度路径回撤（参考，纵轴不同）</div>{{ legend_hsdd|safe }}<div class="chart">{{ hs_dd_svg|safe }}</div></div>
</div>
<div class="small mut" style="margin-top:6px">两图纵轴不同：策略最大回撤约 {{ kpis.high.path }}/{{ kpis.bal.path }}，HS300 约 −22.6%。annual/two_year 期末回撤 0% 只是“只看期末点”的假象；月度路径仍不是日频 MDD；修正后高年化档回撤反而大于均衡档，集中度没有改善风险。</div></div>

<div class="card"><h2>3 · 周期矩阵：1M/3M/6M/12M/24M 年化与月度路径回撤</h2>
<div class="two tight">
 <div><div class="small mut">年化（%）；n 为期数</div>{{ legend_cagr|safe }}<div class="chart">{{ cagr_svg|safe }}</div></div>
 <div><div class="small mut">月度路径回撤（%）；越靠近 0 越好</div>{{ legend_mdd|safe }}<div class="chart">{{ mdd_svg|safe }}</div></div>
</div>
<div class="tablewrap" style="margin-top:8px"><table><tr><th>周期</th><th class="num">期数</th><th class="num">高年化 累计</th><th class="num">高年化 年化</th><th class="num">高年化 月度路径</th><th class="num">高年化 期末</th><th class="num">高年化 t</th><th class="num">高年化 p</th><th class="num">均衡 年化</th><th class="num">均衡 月度路径</th><th class="num">均衡 期末</th><th class="num">均衡 t</th><th class="num">均衡 p</th></tr>
{% for r in cycle_rows %}<tr><td><b>{{ r.cycle }}</b></td><td class="num">{{ r.n }}</td><td class="num">{{ r.h_total }}</td><td class="num good">{{ r.h_cagr }}</td><td class="num bad">{{ r.h_path }}</td><td class="num">{{ r.h_end }}</td><td class="num">{{ r.h_t }}</td><td class="num">{{ r.h_p }}</td><td class="num warn">{{ r.b_cagr }}</td><td class="num bad">{{ r.b_path }}</td><td class="num">{{ r.b_end }}</td><td class="num">{{ r.b_t }}</td><td class="num">{{ r.b_p }}</td></tr>{% endfor %}</table></div>
<div class="small mut" style="margin-top:6px">annual 仅 4 期、two_year 仅 2 期；p 为相对 HS300 的区块重抽（n<8 不做）。所有周期起点/终点一致，期末回撤 0% 仅是期末点假象。</div></div>

<div class="card"><h2>4 · 分年收益：2024 是最大贡献，2023/2026 主要靠防守 <span class="tag">季度档 vs HS300</span></h2>
{{ legend_yearly|safe }}<div class="chart">{{ yearly_svg|safe }}</div>
<div class="tablewrap" style="margin-top:8px"><table><tr><th>年份</th><th class="num">quarterly_high</th><th class="num">quarterly_balanced</th><th class="num">HS300</th></tr>
{% for r in yearly_rows %}<tr><td><b>{{ r.year }}</b></td><td class="num good">{{ r.high }}</td><td class="num warn">{{ r.bal }}</td><td class="num mut">{{ r.hs }}</td></tr>{% endfor %}</table></div>
<div class="small mut" style="margin-top:6px">2024 高年化 {{ yearly_rows[1].high }} vs HS300 {{ yearly_rows[1].hs }}；2025 {{ yearly_rows[2].high }} vs {{ yearly_rows[2].hs }}；2026 {{ yearly_rows[3].high }} vs {{ yearly_rows[3].hs }}；2023 {{ yearly_rows[0].high }} vs {{ yearly_rows[0].hs }}。2023 段只有 4 个季度且设计受全样本影响，不是干净 OOS；2024–2026 是后验。</div></div>

<div class="card"><h2>5 · 收益来源：银行/金融暴露，以及“集中度值不值” <span class="tag">行业平均权重</span></h2>
<div class="three"><div>{{ legend_ind|safe }}<div class="chart">{{ ind_svg|safe }}</div></div>
<div>
 <div class="kv"><span>银行Ⅱ平均权重</span><b class="good">{{ conc.high.bank }}</b><b class="warn">{{ conc.bal.bank }}</b></div>
 <div class="kv"><span>银行+证券+保险</span><b class="good">{{ conc.high.fin }}</b><b class="warn">{{ conc.bal.fin }}</b></div>
 <div class="kv"><span>实际最大单票 / 行业</span><b>{{ conc.high.max_stock }} / {{ conc.high.max_ind }}</b><b>{{ conc.bal.max_stock }} / {{ conc.bal.max_ind }}</b></div>
 <div class="kv"><span>高年化 vs 均衡 年化</span><b class="good">{{ kpis.high.cagr }}</b><b class="warn">{{ kpis.bal.cagr }}</b></div>
 <div class="kv"><span>高年化 vs 均衡 月度路径回撤</span><b>{{ kpis.high.path }}</b><b>{{ kpis.bal.path }}</b></div>
 <div class="small mut" style="margin-top:8px">高年化档把银行平均权重从 {{ conc.bal.bank }} 提到 {{ conc.high.bank }}，年化只多约 {{ kpis.gap_pp }}pp；月度路径回撤 {{ kpis.high.path }} 反而差于 {{ kpis.bal.path }}，期末回撤 {{ kpis.high.end }} 也高于 {{ kpis.bal.end }}。差距不足以证明高集中度更优。行业平均权重展示两档各自前 8 大行业的并集。</div>
</div></div>
<div class="two" style="margin-top:10px"><div class="small"><b>高年化 最新前五（2026-09-30 信号）：</b><br>{% for h in conc.high.holds %}<span class="chip">{{ h.code }} · {{ h.industry }} · {{ h.weight }}</span>{% endfor %}<div class="mut" style="margin-top:4px">最新一期已轮动到白酒/基建/航运，但 16 季中银行仍是 14 季第一大行业。</div></div>
<div class="small"><b>均衡 最新前五：</b><br>{% for h in conc.bal.holds %}<span class="chip">{{ h.code }} · {{ h.industry }} · {{ h.weight }}</span>{% endfor %}<div class="mut" style="margin-top:4px">静态最新行业分类含全样本信息，是未来信息近似；行业权重是近似归因。</div></div></div></div>

<div class="card"><h2>6 · 因子选择历史：2024/2025 全部未通过 FDR，靠 fallback <span class="tag">年度选因子</span></h2>
<div class="tablewrap"><table><tr><th>选择日</th><th>因子（方向，q_bh）</th><th class="num">选因子数</th><th class="num">q≤0.10 通过数</th><th>fallback</th></tr>
{% for r in factor_rows %}<tr><td><b>{{ r.date }}</b></td><td>{{ r.chips|safe }}</td><td class="num">{{ r.n }}</td><td class="num">{{ r.npass }}</td><td>{% if r.fallback %}<span class="tag warn">是</span>{% else %}<span class="tag">否</span>{% endif %}</td></tr>{% endfor %}</table></div>
<div class="small mut" style="margin-top:6px">bp 始终正、vol_20/range_20 始终负；2025 ocf_to_eps 符号翻为负。2024/2025 无因子通过 q≤0.10 时 fallback 到每族 |t| 前 3（q 0.265–0.880），因此“近期因子显著”不成立。</div></div>

<div class="card"><h2>7 · 验证切分与边界：看得见的高年化，不等于已验证 alpha</h2>
<div class="tablewrap"><table><tr><th>档位</th><th class="num">2023段 期数</th><th class="num">2023段 收益</th><th class="num">HS300</th><th class="num">相对HS/期</th><th class="num">2024–26 期数</th><th class="num">后验 收益</th><th class="num">HS300</th><th class="num">相对HS/期</th></tr>
{% for r in val_rows %}<tr><td><b>{{ r.label }}</b></td><td class="num">{{ r.val_n }}</td><td class="num">{{ r.val }}</td><td class="num mut">{{ r.val_hs }}</td><td class="num good">{{ r.val_ex }}</td><td class="num">{{ r.post_n }}</td><td class="num">{{ r.post }}</td><td class="num mut">{{ r.post_hs }}</td><td class="num good">{{ r.post_ex }}</td></tr>{% endfor %}</table></div>
<ul class="list" style="margin-top:10px">
<li><b>不显著：</b>高年化 DSR={{ kpis.high.dsr }}、均衡 DSR={{ kpis.bal.dsr }}（n_trials=10，未计因子筛选等隐含 trial）；高年化相对 HS300 季均 t={{ kpis.high.t }}、boot p={{ kpis.high.p }}，但 16 季、2024 主导、无干净 OOS。</li>
<li><b>数据口径：</b>top300 float_mcap 是 HS300 大盘代理，不是官方历史成分；静态最新行业含全样本分类信息；按信号日收盘（非严格 T+1）；持有期为日 fwd_1 复利的精确区间总收益（含分红/拆股调整，旧月末 fwd_20 连乘口径已作废）；HS300 用月末收盘价格指数。</li>
<li><b>执行/成本：</b>买卖 7.5/12.5bp，2×成本后仍 {{ kpis.high.stress }}；无涨跌停/停牌/冲击/容量；换手按目标权重，未计期间漂移/期末清仓；修正后缺失为 0。</li>
<li><b>缺失层：</b>G/H/C/D 数据缺口没有编造信号；林义相讲话只作方法论参照；白名单 active=[]，研究候选，不进生产。</li>
</ul>
<div class="small" style="margin-top:8px">完整口径、周期设计、系统吸收与下一步：<a href="../docs/复合强化策略_v5_多周期与高年化.md">复合强化策略 v5 报告</a> · <a href="../docs/复合强化策略_v4_系统重建.md">修复后的 v4 报告</a> · <a href="composite_enhance_v5.json">JSON</a> · <a href="composite_enhance_v5_selections.csv">selections</a> · <a href="composite_enhance_v5_trades.csv">trades</a></div></div>

<div class="footer">数据：reports/composite_enhance_v5.json、reports/composite_enhance_v5_trades.csv 与 HS300 月末收盘；生成 {{ now }}。图示为研究重放；高年化档收益主要是银行/金融价值低波周期暴露，不是广泛 alpha，不构成投资建议。</div>
</div></body></html>""").render(
        css=css, now=datetime.now().strftime("%Y-%m-%d %H:%M"),
        kpis=kpis, conc=conc, cycle_rows=cycle_rows, yearly_rows=yearly_rows, factor_rows=factor_rows, val_rows=val_rows,
        nav_svg=nav_svg, dd_svg=dd_svg, hs_dd_svg=hs_dd_svg, cagr_svg=cagr_svg, mdd_svg=mdd_svg, yearly_svg=yearly_svg, ind_svg=ind_svg,
        legend_nav=_legend([("quarterly_high", C_GREEN), ("quarterly_balanced", C_AMBER), ("HS300", C_MUT)]),
        legend_dd=_legend([("quarterly_high", C_GREEN), ("quarterly_balanced", C_AMBER)]),
        legend_hsdd=_legend([("HS300", C_ROSE)]),
        legend_cagr=_legend([("高年化 high", C_GREEN), ("均衡 balanced", C_AMBER)]),
        legend_mdd=_legend([("高年化 high", C_GREEN), ("均衡 balanced", C_AMBER)]),
        legend_yearly=_legend([("quarterly_high", C_GREEN), ("quarterly_balanced", C_AMBER), ("HS300", C_MUT)]),
        legend_ind=_legend([("高年化 high", C_GREEN), ("均衡 balanced", C_AMBER)]),
    )
    out = REPORTS / "composite_enhance_v5.html"
    out.write_text(html, encoding="utf-8", newline="\n")
    inject_file(out, "v5")
    return str(out)


def main() -> int:
    print("saved", render())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
