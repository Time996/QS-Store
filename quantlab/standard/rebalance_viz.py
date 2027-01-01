"""Visualization for rebalancing, turnover and buffer-zone research.

Reads committed v6 trades/selections and the partial-rebalance study JSON.
No new computation of returns is done here; every chart is reproducible from
the same committed results cited by the reports.
"""
from __future__ import annotations

import json
from datetime import datetime

import pandas as pd
from jinja2 import Template

from ..core.paths import REPORTS
from .navigation import inject_file
from .v5_viz import (
    C_AMBER,
    C_BLUE,
    C_GREEN,
    C_MUT,
    C_ROSE,
    _bar_chart,
    _legend,
    _num,
    _pct,
    _spct,
)


def _load(name: str, default=None):
    p = REPORTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


def _heat_bg(value: float) -> str:
    """Stepped dark-theme colour for a CAGR in percent."""
    if value < 22.0:
        return "#472734"
    if value < 24.0:
        return "#433620"
    if value < 25.0:
        return "#263b37"
    if value < 26.0:
        return "#1b4b3a"
    return "#0f6b50"


def _buffer_heatmap(rows: list[tuple[str, str]], cols: list[int], cells: dict) -> str:
    W, left, right, top, row_h = 980, 112, 14, 48, 64
    gap = 5
    H = top + len(rows) * row_h + 54
    cw = (W - left - right) / len(cols)
    parts = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="buffer heatmap">']
    for j, b in enumerate(cols):
        cx = left + (j + 0.5) * cw
        parts.append(f'<text x="{cx:.1f}" y="17" text-anchor="middle" fill="#9aa7ba" font-size="11">{("B=" + str(b))}</text>')
        if b == 30:
            parts.append(f'<text x="{cx:.1f}" y="32" text-anchor="middle" fill="#7c899d" font-size="9">全重建</text>')
    for i, (key, label) in enumerate(rows):
        y0 = top + i * row_h
        parts.append(f'<text x="{left - 10}" y="{y0 + row_h / 2 - 2:.1f}" text-anchor="end" fill="#dbe4f0" font-size="12">{label}</text>')
        parts.append(f'<text x="{left - 10}" y="{y0 + row_h / 2 + 14:.1f}" text-anchor="end" fill="#7c899d" font-size="9">目标权重 / 缓冲带</text>')
        for j, b in enumerate(cols):
            x = left + j * cw + gap / 2
            y = y0 + gap / 2
            w = cw - gap
            h = row_h - gap
            c = cells.get((key, b))
            if not c:
                parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="6" fill="#0c1422" stroke="#1c283b"/>')
                parts.append(f'<text x="{x + w / 2:.1f}" y="{y + h / 2 + 4:.1f}" text-anchor="middle" fill="#475569" font-size="12">—</text>')
                continue
            v = c["cagr"] * 100
            bg = _heat_bg(v)
            stroke = "#243044"
            sw = 1
            badge = ""
            if key == "quarterly" and b == 35:
                stroke = "#34d399"
                sw = 2
                badge = "同频折中"
            if key == "weekly" and b == 45:
                stroke = "#f8fafc"
                sw = 2
                badge = "孤立峰值"
            parts.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="6" fill="{bg}" stroke="{stroke}" stroke-width="{sw}">'
                f'<title>{label} · B={b} · 年化 {v:.2f}% · 换手 {c["turnover"]:.3f}/期 · 成本 {c["cost"] * 100:.2f}%</title></rect>')
            parts.append(f'<text x="{x + w / 2:.1f}" y="{y + 26:.1f}" text-anchor="middle" fill="#f1f5f9" font-size="14" font-weight="700">{v:.2f}%</text>')
            parts.append(f'<text x="{x + w / 2:.1f}" y="{y + 43:.1f}" text-anchor="middle" fill="#b6c2d4" font-size="9">换手 {c["turnover"]:.2f}/期</text>')
            if badge:
                parts.append(f'<text x="{x + w - 5:.1f}" y="{y + 12:.1f}" text-anchor="end" fill="#e2e8f0" font-size="8">{badge}</text>')
    y = H - 18
    stops = [(22.0, "#472734", "<22%"), (24.0, "#433620", "22–24%"), (25.0, "#263b37", "24–25%"), (26.0, "#1b4b3a", "25–26%"), (27.2, "#0f6b50", "≥26%")]
    parts.append(f'<text x="{left}" y="{y}" fill="#7c899d" font-size="9">颜色 = 年化收益</text>')
    for k, (_, color, lab) in enumerate(stops):
        x = left + 100 + k * 84
        parts.append(f'<rect x="{x}" y="{y - 10}" width="10" height="10" rx="2" fill="{color}"/>')
        parts.append(f'<text x="{x + 15}" y="{y}" fill="#9aa7ba" font-size="9">{lab}</text>')
    parts.append('</svg>')
    return "".join(parts)


def _rebalance_timeline(periods: list[str], turnover: list[float], new_names: list[int | None]) -> str:
    W, H, L, R, T, B = 980, 360, 60, 66, 24, 50
    n = len(periods)
    plot_h = H - T - B
    max_turn = max(2.0, max(turnover) * 1.10)
    max_new = 25.0

    def X(i: float) -> float:
        return L + (i + 0.5) * (W - L - R) / n

    def YT(v: float) -> float:
        return T + (max_turn - v) / max_turn * plot_h

    def YN(v: float) -> float:
        return T + (max_new - v) / max_new * plot_h

    parts = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="rebalance timeline">']
    for v in [0.0, 0.5, 1.0, 1.5, 2.0]:
        y = YT(v)
        parts.append(f'<line x1="{L}" y1="{y:.1f}" x2="{W - R}" y2="{y:.1f}" stroke="#1f2b3d"/>')
        parts.append(f'<text x="{L - 8}" y="{y + 4:.1f}" text-anchor="end" fill="#7c899d" font-size="10">{v:.1f}</text>')
    for v in [0, 5, 10, 15, 20, 25]:
        y = YN(v)
        parts.append(f'<text x="{W - R + 8}" y="{y + 4:.1f}" fill="{C_AMBER}" font-size="10">{v}</text>')
    group = (W - L - R) / n
    bw = min(34.0, group * 0.56)
    for i, p in enumerate(periods):
        cx = X(i)
        y = YT(turnover[i])
        h = max(1.0, YT(0.0) - y)
        parts.append(
            f'<rect x="{cx - bw / 2:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{h:.1f}" rx="3" fill="{C_BLUE}" opacity="0.82">'
            f'<title>{p} · 换手 {turnover[i]:.2f}（买卖合计）</title></rect>')
        parts.append(f'<text x="{cx:.1f}" y="{y - 5:.1f}" text-anchor="middle" fill="#93c5fd" font-size="8.5">{turnover[i]:.2f}</text>')
        lab = p[2:] if len(p) >= 5 else p
        parts.append(f'<text x="{cx:.1f}" y="{H - 26}" text-anchor="middle" fill="#9aa7ba" font-size="9.5">{lab}</text>')
    pts = []
    for i, v in enumerate(new_names):
        if v is None:
            continue
        pts.append(f"{X(i):.1f},{YN(float(v)):.1f}")
    if pts:
        parts.append(f'<polyline fill="none" stroke="{C_AMBER}" stroke-width="2.2" points="{" ".join(pts)}"/>')
    for i, v in enumerate(new_names):
        if v is None:
            continue
        cx, cy = X(i), YN(float(v))
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.2" fill="{C_AMBER}" stroke="#111827" stroke-width="1.2"><title>{periods[i]} · 新买入 {v} 只</title></circle>')
        if v >= 20:
            parts.append(f'<text x="{cx:.1f}" y="{cy - 8:.1f}" text-anchor="middle" fill="{C_AMBER}" font-size="8.5">{v}</text>')
    parts.append(f'<text x="{L}" y="{H - 8}" fill="{C_BLUE}" font-size="9.5">柱：每季换手（买+卖，左轴）</text>')
    parts.append(f'<text x="{W - R}" y="{H - 8}" text-anchor="end" fill="{C_AMBER}" font-size="9.5">线：新买入只数（右轴；首期建仓 30 只未画入）</text>')
    parts.append('</svg>')
    return "".join(parts)


def _tradeoff_scatter(points: list[dict]) -> str:
    W, H, L, R, T, B = 980, 386, 66, 28, 24, 54
    xmin, xmax, ymin, ymax = 0.0, 22.0, 20.0, 28.5

    def X(v: float) -> float:
        return L + (v - xmin) / (xmax - xmin) * (W - L - R)

    def Y(v: float) -> float:
        return T + (ymax - v) / (ymax - ymin) * (H - T - B)

    parts = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="turnover vs cagr scatter">']
    for v in [0, 4, 8, 12, 16, 20]:
        x = X(v)
        parts.append(f'<line x1="{x:.1f}" y1="{T}" x2="{x:.1f}" y2="{H - B}" stroke="#1f2b3d"/>')
        parts.append(f'<text x="{x:.1f}" y="{H - B + 18}" text-anchor="middle" fill="#7c899d" font-size="10">{v}×</text>')
    for v in [20, 22, 24, 26, 28]:
        y = Y(v)
        parts.append(f'<line x1="{L}" y1="{y:.1f}" x2="{W - R}" y2="{y:.1f}" stroke="#1f2b3d"/>')
        parts.append(f'<text x="{L - 8}" y="{y + 4:.1f}" text-anchor="end" fill="#7c899d" font-size="10">{v}%</text>')
    parts.append(f'<text x="{(L + W - R) / 2:.1f}" y="{H - 14}" text-anchor="middle" fill="#9aa7ba" font-size="11">年化换手 = 每期换手 × 每年期数（倍，买卖合计）</text>')
    parts.append(f'<text x="15" y="{(T + H - B) / 2:.1f}" transform="rotate(-90 15 {(T + H - B) / 2:.1f})" text-anchor="middle" fill="#9aa7ba" font-size="11">年化收益</text>')
    for p in points:
        cx, cy = X(p["x"]), Y(p["y"])
        color, shape = p["color"], p["shape"]
        if shape == "circle":
            mark = f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.2" fill="{color}" stroke="#0b111c" stroke-width="1.4">'
        elif shape == "square":
            mark = f'<rect x="{cx - 4.8:.1f}" y="{cy - 4.8:.1f}" width="9.6" height="9.6" rx="1.5" fill="{color}" stroke="#0b111c" stroke-width="1.2">'
        else:
            mark = f'<polygon points="{cx:.1f},{cy - 6.0:.1f} {cx + 5.6:.1f},{cy + 4.6:.1f} {cx - 5.6:.1f},{cy + 4.6:.1f}" fill="{color}" stroke="#0b111c" stroke-width="1.2">'
        parts.append(f'{mark}<title>{p["label"]}：年化 {p["y"]:.2f}%，年化换手 {p["x"]:.2f}×；{p.get("note", "")}</title></{"circle" if shape == "circle" else "rect" if shape == "square" else "polygon"}>')
        tx, ty = cx + p.get("dx", 8), cy + p.get("dy", 4)
        parts.append(f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{p.get("ha", "start")}" fill="#dbe4f0" font-size="10.2">{p["label"]}</text>')
    parts.append('</svg>')
    return "".join(parts)


def _rebal_table(rows: list[dict]) -> str:
    head = ("<tr><th>持有期</th><th>调仓日</th><th class=\"num\">换入</th><th class=\"num\">换出</th>"
            "<th class=\"num\">换手</th><th class=\"num\">成本</th><th>第一大行业</th>"
            "<th class=\"num\">最大单票</th><th class=\"num\">最大行业</th></tr>")
    body = []
    for r in rows:
        hot = ' style="background:rgba(251,191,36,.055)"' if r["turnover"] >= 1.4 else ""
        body.append(
            f'<tr{hot}><td><b>{r["period"]}</b></td><td>{r["signal_date"]}</td><td class="num">{r["new"]}</td><td class="num">{r["drop"]}</td>'
            f'<td class="num">{r["turnover"]:.2f}</td><td class="num">{r["cost"] * 100:.2f}%</td><td>{r["top_industry"]}</td>'
            f'<td class="num">{r["max_weight"] * 100:.1f}%</td><td class="num">{r["max_industry"] * 100:.1f}%</td></tr>')
    return f'<div class="tablewrap"><table>{head}{"".join(body)}</table></div>'


def _exec_table(m: dict) -> str:
    order = [
        ("exec_N1_D0", "N=1 即时"), ("exec_N2_D0", "N=2"), ("exec_N3_D0", "N=3"), ("exec_N4_D0", "N=4"),
        ("exec_N5_D0", "N=5"), ("exec_N10_D0", "N=10"), ("exec_N20_D0", "N=20"), ("exec_N40_D0", "N=40"),
        ("exec_N10_D5", "N=10 · 延迟5天"), ("exec_N10_D20", "N=10 · 延迟20天"),
        ("exec_N20_D10", "N=20 · 延迟10天"), ("exec_N20_D20", "N=20 · 延迟20天"),
    ]
    head = ("<tr><th>执行过渡方案</th><th class=\"num\">年化</th><th class=\"num\">Sharpe</th>"
            "<th class=\"num\">日频MDD</th><th class=\"num\">总换手</th><th class=\"num\">总成本</th></tr>")
    body = []
    for key, name in order:
        v = m.get(key)
        if not v:
            continue
        hot = ' style="background:rgba(52,211,153,.05)"' if key in ("exec_N2_D0", "exec_N3_D0", "exec_N4_D0", "exec_N5_D0") else ""
        body.append(
            f'<tr{hot}><td><b>{name}</b></td><td class="num">{v["cagr"] * 100:.2f}%</td>'
            f'<td class="num">{v["sharpe"]:.2f}</td><td class="num">{v["mdd"] * 100:.2f}%</td>'
            f'<td class="num">{v["turnover_total"]:.2f}</td><td class="num">{v["total_cost"] * 100:.2f}%</td></tr>')
    return f'<div class="tablewrap"><table>{head}{"".join(body)}</table></div>'


def render() -> str:
    d6 = _load("composite_enhance_v6.json") or {}
    bufj = _load("composite_enhance_buffer.json") or {}
    transj = _load("composite_enhance_transition.json") or {}
    if not d6 or not bufj or not transj:
        raise RuntimeError("v6, buffer or transition study JSON missing")
    buf = bufj["variants"]
    v6qh = d6["variants"]["quarterly_high"]

    # --- v6 official quarterly rebalance timeline ---
    sel = pd.read_csv(REPORTS / "composite_enhance_v6_selections.csv")
    trades = pd.read_csv(REPORTS / "composite_enhance_v6_trades.csv")
    s = sel[(sel["profile"] == "high") & (sel["cycle"] == "quarterly")].sort_values("signal_date").reset_index(drop=True)
    t = trades[(trades["profile"] == "high") & (trades["cycle"] == "quarterly")].sort_values("signal_date").reset_index(drop=True)
    picks = [set(str(x).split("|")) for x in s["picks"]]
    rebal_rows = []
    for i, row in t.iterrows():
        new = 30 if i == 0 else len(picks[i] - picks[i - 1])
        drop = 0 if i == 0 else len(picks[i - 1] - picks[i])
        rebal_rows.append({
            "period": str(row["period"]), "signal_date": str(row["signal_date"]), "new": int(new), "drop": int(drop),
            "turnover": float(row["turnover"]), "cost": float(row["cost"]),
            "top_industry": str(row["top_industry"]), "max_weight": float(row["max_weight"]),
            "max_industry": float(row["max_industry_weight"]),
        })
    periods = [r["period"] for r in rebal_rows]
    turnover = [r["turnover"] for r in rebal_rows]
    new_names: list[int | None] = [None] + [r["new"] for r in rebal_rows[1:]]
    timeline_svg = _rebalance_timeline(periods, turnover, new_names)
    l_timeline = _legend([("每季换手（买+卖，左轴）", C_BLUE), ("新买入只数（右轴）", C_AMBER)])
    rebal_html = _rebal_table(rebal_rows)
    year_avg = {str(k): float(v) for k, v in t.groupby("return_year")["turnover"].mean().items()}
    avg_new_after_first = sum(r["new"] for r in rebal_rows[1:]) / max(1, len(rebal_rows) - 1)
    hot_rows = sorted(rebal_rows, key=lambda r: -r["turnover"])[:3]
    hot_txt = "、".join(f"{r['period']}（换手 {r['turnover']:.2f}）" for r in hot_rows)

    # --- frequency x buffer heatmap (target-weight variants) ---
    rows = [("quarterly", "季度 review"), ("monthly", "月度 review"), ("weekly", "周频 review")]
    cols = [30, 35, 40, 45, 60, 70, 90, 100]
    keys = {
        ("quarterly", 30): "q_full_target", ("quarterly", 35): "q_B35_target", ("quarterly", 40): "q_B40_target",
        ("quarterly", 45): "q_B45_target", ("quarterly", 60): "q_B60_target", ("quarterly", 90): "q_B90_target",
        ("monthly", 30): "m_full_target", ("monthly", 45): "m_B45_target", ("monthly", 60): "m_B60_target",
        ("monthly", 90): "m_B90_target",
        ("weekly", 30): "w_full_target", ("weekly", 45): "w_B45_target", ("weekly", 60): "w_B60_target",
        ("weekly", 70): "w_B70_target", ("weekly", 90): "w_B90_target", ("weekly", 100): "w_B100_target",
    }
    cells = {}
    for (key, b), lab in keys.items():
        v = buf[lab]
        cells[(key, b)] = {"cagr": float(v["cagr"]), "turnover": float(v["turnover"]), "cost": float(v["cost"])}
    heatmap_svg = _buffer_heatmap(rows, cols, cells)

    # --- turnover / return tradeoff scatter ---
    def point(label: str, key: str, color: str, shape: str, dx: float, dy: float, ha: str = "start", note: str = "") -> dict:
        v = buf[key]
        ppy = {"quarterly": 4.0, "monthly": 12.0, "weekly": 52.0}[v["review"]]
        return {"label": label, "x": v["turnover"] * ppy, "y": v["cagr"] * 100, "color": color,
                "shape": shape, "dx": dx, "dy": dy, "ha": ha, "note": note or f"{v['review']} B={v.get('B')} · 成本 {v['cost'] * 100:.2f}% · 回撤 {v['mdd'] * 100:.2f}%"}

    scatter_points = [
        point("季度全重建 24.80%", "q_full_target", C_GREEN, "diamond", 8, 16, "start", "季度 full · 换手 1.05/季 · 成本 1.66%"),
        point("季度 B35 25.37%", "q_B35_target", C_GREEN, "circle", -6, -11, "end"),
        point("月度 B60 25.37%", "m_B60_target", C_AMBER, "circle", 8, -11, "start"),
        point("周频 B45 27.07%", "w_B45_target", C_BLUE, "circle", 8, -10, "start"),
        point("周频 B100 24.79%", "w_B100_target", C_BLUE, "circle", -8, 16, "end"),
        point("周频全重建 20.75%", "w_full_target", C_BLUE, "diamond", -8, -11, "end"),
        point("周频 B45 partial 22.93%", "w_B45_partial", C_ROSE, "square", 9, 15, "start"),
        point("季度 B30 partial 23.14%", "q_B30_partial", C_ROSE, "square", 8, 16, "start"),
        point("月度 B60 partial 22.61%", "m_B60_partial", C_ROSE, "square", -8, 16, "end"),
    ]
    scatter_svg = _tradeoff_scatter(scatter_points)
    scatter_legend = (
        '<div class="legend">'
        f'<span><i style="background:{C_GREEN}"></i>季度</span>'
        f'<span><i style="background:{C_AMBER}"></i>月度</span>'
        f'<span><i style="background:{C_BLUE}"></i>周频</span>'
        f'<span><i style="background:{C_ROSE}"></i>只换掉出者（partial）</span>'
        '<span>● 缓冲/目标权重</span><span>◆ 全重建</span><span>■ 只换人不调权</span></div>'
    )

    # --- partial vs target bars ---
    cat_partial = ["季度 B30", "季度 B45", "月度 B60", "周频 B45"]
    target_vals = [buf["q_full_target"]["cagr"], buf["q_B45_target"]["cagr"], buf["m_B60_target"]["cagr"], buf["w_B45_target"]["cagr"]]
    partial_vals = [buf["q_B30_partial"]["cagr"], buf["q_B45_partial"]["cagr"], buf["m_B60_partial"]["cagr"], buf["w_B45_partial"]["cagr"]]
    partial_svg = _bar_chart(cat_partial, [("target / 全重建", target_vals, C_GREEN), ("只换掉出者（partial）", partial_vals, C_ROSE)],
                             y_min=0.0, y_max=0.30, height=320, label_fmt="{:.1f}%")
    l_partial = _legend([("target / 全重建", C_GREEN), ("只换掉出者（partial）", C_ROSE)])

    # --- subperiod bars ---
    cat_sub = ["季度全重建", "季度 B35", "月度 B60", "周频全重建", "周频 B45"]
    s1 = [buf[k]["sub_2023_24"] for k in ["q_full_target", "q_B35_target", "m_B60_target", "w_full_target", "w_B45_target"]]
    s2 = [buf[k]["sub_2025_26"] for k in ["q_full_target", "q_B35_target", "m_B60_target", "w_full_target", "w_B45_target"]]
    sub_svg = _bar_chart(cat_sub, [("2023–24 累计", s1, C_BLUE), ("2025–26 累计", s2, C_AMBER)],
                         y_min=0.0, y_max=1.00, height=320, label_fmt="{:.1f}%")
    l_sub = _legend([("2023–24 累计", C_BLUE), ("2025–26 累计", C_AMBER)])

    # --- higher-frequency transition & partial adjustment ---
    exec_rows = {x["label"]: x for x in transj.get("execution_transition", [])}
    frac_rows = {x["label"]: x for x in transj.get("fractional_review", [])}
    exec_order = [
        ("exec_N1_D0", "N=1"), ("exec_N2_D0", "N=2"), ("exec_N3_D0", "N=3"), ("exec_N4_D0", "N=4"),
        ("exec_N5_D0", "N=5"), ("exec_N10_D0", "N=10"), ("exec_N20_D0", "N=20"), ("exec_N40_D0", "N=40"),
        ("exec_N10_D5", "10/D5"), ("exec_N10_D20", "10/D20"), ("exec_N20_D10", "20/D10"), ("exec_N20_D20", "20/D20"),
    ]
    exec_svg = _bar_chart(
        [lab for _, lab in exec_order],
        [("年化收益", [exec_rows[k]["cagr"] for k, _ in exec_order], C_BLUE)],
        y_min=0.0, y_max=0.30, height=330, label_fmt="{:.1f}%")
    l_exec = _legend([("年化收益（前 8 项立即开始，后 4 项为延迟启动）", C_BLUE)])
    exec_html = _exec_table(exec_rows)

    alphas = [0.25, 0.5, 0.75, 1.0]
    alpha_cats = ["α=0.25", "α=0.5", "α=0.75", "α=1.0"]
    wfull = [frac_rows[f"weekly_full_a{a}"]["cagr"] for a in alphas]
    wb45 = [frac_rows[f"weekly_B45_a{a}"]["cagr"] for a in alphas]
    mb60 = [frac_rows[f"monthly_B60_a{a}"]["cagr"] for a in alphas]
    qb35 = [frac_rows[f"quarterly_B35_a{a}"]["cagr"] for a in alphas]
    frac_left_svg = _bar_chart(alpha_cats, [("周频 full", wfull, C_BLUE), ("周频 B45", wb45, C_GREEN)],
                               y_min=0.0, y_max=0.30, height=320, label_fmt="{:.1f}%")
    frac_right_svg = _bar_chart(alpha_cats, [("月度 B60", mb60, C_AMBER), ("季度 B35", qb35, C_ROSE)],
                                y_min=0.0, y_max=0.30, height=320, label_fmt="{:.1f}%")
    l_frac_left = _legend([("周频 full", C_BLUE), ("周频 B45", C_GREEN)])
    l_frac_right = _legend([("月度 B60", C_AMBER), ("季度 B35", C_ROSE)])

    # --- KPI values ---
    bq35, bw45, bw45p = buf["q_B35_target"], buf["w_B45_target"], buf["w_B45_partial"]
    v6_stress2 = v6qh["cost_stress2_all"]["cagr"]

    css = """
:root{--bg:#090d15;--card:#111827;--line:#233046;--tx:#e7ecf5;--mut:#8b95a7;--green:#34d399;--amber:#fbbf24;--rose:#fb7185;--blue:#60a5fa}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--tx);font:14px/1.65 "Segoe UI","Microsoft YaHei",sans-serif}a{color:var(--blue);text-decoration:none}a:hover{text-decoration:underline}
.wrap{max-width:1320px;margin:0 auto;padding:24px 24px 60px}.kick{font-size:11px;letter-spacing:.15em;color:var(--blue);font-weight:700}.hero h1{font-size:28px;margin:4px 0}.sub{color:var(--mut);font-size:12px}
.banner{border:1px solid rgba(52,211,153,.35);background:rgba(52,211,153,.06);color:#d1fae5;border-radius:10px;padding:10px 14px;font-size:12px;margin:14px 0}.banner b{color:#fff}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:15px 17px;margin-bottom:15px}.card h2{font-size:15px;margin:0 0 8px;display:flex;gap:8px;align-items:center;flex-wrap:wrap}.tag{font-size:10px;border:1px solid var(--line);border-radius:20px;padding:2px 7px;color:var(--mut)}.small{font-size:11.5px}.mut{color:var(--mut)}.good{color:var(--green)}.bad{color:var(--rose)}.warn{color:var(--amber)}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:9px;margin:14px 0}.kpi{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px}.kpi .k{font-size:10px;color:var(--mut)}.kpi .v{font-size:21px;font-weight:700;line-height:1.25;font-variant-numeric:tabular-nums}.kpi .s{font-size:10px;color:var(--mut)}
.legend{display:flex;gap:12px;flex-wrap:wrap;font-size:11px;color:var(--mut);margin:2px 0 4px}.legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:4px}.chart{margin-top:4px}.chart svg{width:100%;height:auto;display:block}
.tablewrap{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:11px}th,td{padding:6px 7px;border-bottom:1px solid #1c283b;text-align:left;white-space:nowrap}th{color:var(--mut);font-weight:600;font-size:10.5px}.num{text-align:right;font-variant-numeric:tabular-nums}
.list{font-size:12px;padding-left:18px}.list li{margin:5px 0}.footer{font-size:11px;color:var(--mut);margin-top:18px}.callout{border-left:3px solid var(--green);background:rgba(52,211,153,.05);padding:8px 12px;border-radius:6px;margin:8px 0;font-size:12px}
@media(max-width:900px){.kpis{grid-template-columns:repeat(2,1fr)}}
"""

    html = Template("""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>调仓与换手可视化 · 复合强化策略</title>
<style>{{ css }}</style></head><body><div class="wrap">
<div class="hero"><div class="kick">REBALANCING &amp; TURNOVER LAB · 2027-01-01</div><h1>调仓可视化：频率、缓冲带、过渡与换手成本</h1><div class="sub">v6 季度主策略 vs 周/月/季全重建 vs 缓冲带 vs 只换掉出者 vs 分批过渡 · 收益为精确区间总收益 · 数据：v6 trades/selections + buffer/transition JSON</div></div>
<div class="banner"><b>核心结论：</b>提高频率不等于全部换仓。缓冲带能明显减少“换人”的换手，把周频全重建从 <b>20.75%</b> 拉回 <b>27.07%</b>；但周频 B45 是 B 网格的孤立峰值（相邻 B40 23.86%、B50 23.78%、B60 22.68%），回撤 −8.69%、2025–26 只 32.9%。<b>只换人、不把权重重置（partial）反而更差</b>：周频 B45 partial 22.93% vs target 27.07%。季度主策略仍是基准；季度缓冲 B35 是低换手折中，但回撤更大。<b>更高频过渡：</b>季度调仓拆到 2–5 天可把 24.80% 小幅提高到 25.6%–25.8%，但延迟启动会变差；部分调仓只对噪声大的周频 full 有效，对缓冲带反而降低收益。</div>
<div class="callout" style="border-left-color: var(--rose); background: rgba(251,113,133,.05); color:#fecdd3"><b>择时能力声明：</b>本页<b>没有发现高度可靠、可外推的择时信号，也没有证据表明具备择时能力</b>。延迟启动一律变差；N=2–5 只是把单日执行价格摊平，收益集中在 2025–26；部分调仓只对噪声大的周频 full 有降噪作用；没有跨年份/跨档位稳定性，没有干净 OOS/DSR。不要把“分批执行”叫作“择时 alpha”。</div>
<div class="kpis">
 <div class="kpi"><div class="k">季度主策略（官方 v6）</div><div class="v good">{{ kpi.v6_cagr }}</div><div class="s">换手 {{ kpi.v6_turn }}/季 · 成本 {{ kpi.v6_cost }} · 回撤 {{ kpi.v6_mdd }} · 2×成本年化 {{ kpi.v6_s2 }}</div></div>
 <div class="kpi"><div class="k">季度缓冲 B35（同频折中）</div><div class="v good">{{ kpi.b35_cagr }}</div><div class="s">换手 {{ kpi.b35_turn }}/季 · 成本 {{ kpi.b35_cost }} · 回撤 {{ kpi.b35_mdd }} · 2×成本年化 {{ kpi.b35_s2 }}</div></div>
 <div class="kpi"><div class="k">周频缓冲 B45（孤立峰值）</div><div class="v warn">{{ kpi.w45_cagr }}</div><div class="s">换手 {{ kpi.w45_turn }}/周 · 成本 {{ kpi.w45_cost }} · 回撤 {{ kpi.w45_mdd }} · 2×成本年化 {{ kpi.w45_s2 }}</div></div>
 <div class="kpi"><div class="k">周频 B45 只换人不调权</div><div class="v bad">{{ kpi.w45p_cagr }}</div><div class="s">换手 {{ kpi.w45p_turn }}/周 · 成本 {{ kpi.w45p_cost }} · 回撤 {{ kpi.w45p_mdd }} · 2×成本年化 {{ kpi.w45p_s2 }}</div></div>
</div>

<div class="card"><h2>1 · v6 季度主策略：每季到底换了多少？ <span class="tag">实际调仓时间线</span></h2>
{{ l_timeline|safe }}<div class="chart">{{ timeline_svg|safe }}</div>
<div class="small mut" style="margin-top:4px">柱高=每季买卖合计换手；线=每季新买入只数（首期建仓 30 只不画入，避免把纵轴拉满）。2024 平均换手 {{ '%.2f'|format(year_avg['2024']) }}/季，2025 升至 {{ '%.2f'|format(year_avg['2025']) }}，2026 为 {{ '%.2f'|format(year_avg['2026']) }}；首期后平均每季换入 {{ '%.1f'|format(avg_new_after_first) }} 只。换手最高的三期为 {{ hot_txt }}。</div>
<div class="small mut" style="margin-top:8px"><b>怎么看：</b>横轴是持有期（按期末季度标记），换手发生在期初调仓日。2024 是低换手年（平均 {{ '%.2f'|format(year_avg['2024']) }}/季），2025–26 换人明显变多。换手是买卖合计，1.0 约等于买卖各 0.5（约半个组合换手）；不是“每季换 1 次”这么简单。季度主策略平均换手 {{ '%.2f'|format(v6qh['all']['avg_turnover']) }}/季、总成本 {{ '%.2f'|format(v6qh['all']['total_cost']*100) }}%。</div>
<div style="margin-top:10px">{{ rebal_html|safe }}</div>
</div>

<div class="card"><h2>2 · 频率 × 缓冲带：年化收益矩阵 <span class="tag">target 权重口径</span></h2>
{{ l_heat|safe }}<div class="chart">{{ heatmap_svg|safe }}</div>
<div class="small mut" style="margin-top:4px">每格：上方年化收益，下方每期换手。B=30 为全重建；B 越大，保留越多旧持仓、只替换掉出前 B 的股票。空白=该频率未测。白框：周频 B45（孤立峰值）；绿框：季度 B35（同频折中）。颜色越绿收益越高。</div></div>

<div class="card"><h2>3 · 收益—换手交换：哪些点值得信？ <span class="tag">年化 vs 年化换手</span></h2>
{{ scatter_legend|safe }}<div class="chart">{{ scatter_svg|safe }}</div>
<div class="small mut" style="margin-top:4px">横轴=年化换手（每期换手×每年期数），纵轴=年化收益。左上角是“低换手且高收益”的理想区；右下角是高换手但低收益，明显不值得。周频 B45 最靠上，但它在横轴中部、回撤更大且高度依赖 2024；季度全重建在左侧中部（换手约 4.2×、收益 24.80%）；周频全重建在最右下方（20.8×、20.75%）。</div></div>

<div class="card"><h2>4 · 只换人，还是也调权？ <span class="tag">partial vs target</span></h2>
{{ l_partial|safe }}<div class="chart">{{ partial_svg|safe }}</div>
<div class="small mut" style="margin-top:4px">同一组设置下，partial（只交易掉出者、保留旧权重漂移）都低于 target（每次把权重重置到目标）。少换人不等于少调仓：权重需要定期拉回，否则赢家/输家权重漂移，组合偏离目标风险。首期建仓不参与比较。</div>
{{ l_sub|safe }}<div class="chart">{{ sub_svg|safe }}</div>
<div class="small mut" style="margin-top:4px">2023–24 vs 2025–26 累计：周频 B45 的 96.3% 主要来自前半段，2025–26 只 32.9%；周频全重建后半段只有 17.7%。季度全重建两段为 73.9%/39.6%，季度 B35 为 75.8%/40.6%。</div></div>

<div class="card"><h2>5 · 更高频过渡：分批执行与部分调仓 <span class="tag">本质是执行择时</span></h2>
<div class="callout"><b>核心发现：</b>把季度调仓拆到未来 2–5 个交易日，年化从 24.80% 到 <b>25.60%–25.80%</b>，总换手/成本几乎不变；但延迟开始会变差：N=10 延迟 5/20 天只有 24.12%/22.58%。这不是“看准时机”，而是摊平单日执行价格；N=2–5 的改善集中在 2025–26、2023 年略低，平衡档 N=20 也低于即时（22.66% vs 22.94%）。</div>
<div class="small" style="font-weight:700;margin-top:12px">执行过渡：季度目标，分散到 N 个交易日</div>
{{ l_exec|safe }}<div class="chart">{{ exec_svg|safe }}</div>
<div class="small mut" style="margin-top:4px">前 8 项为立即开始，后 4 项为延迟启动（10/D5 等）。N=2–5 是平滑小平台（25.6%–25.8%）；N=10/20/40 回落到 25.00%/24.43%/23.99%。主动延迟（D&gt;0）都更差，无择时能力证据。</div>
<div style="margin-top:10px">{{ exec_html|safe }}</div>
<div class="small" style="font-weight:700;margin-top:18px">部分调仓：每次只向目标移动 α</div>
<div class="two">
 <div><div class="small mut">周频 full vs 周频 B45</div>{{ l_frac_left|safe }}<div class="chart">{{ frac_left_svg|safe }}</div></div>
 <div><div class="small mut">月度 B60 vs 季度 B35</div>{{ l_frac_right|safe }}<div class="chart">{{ frac_right_svg|safe }}</div></div>
</div>
<div class="small mut" style="margin-top:4px">周频 full（噪声最大的目标）把 α 降到 0.25 可提到 23.00%、换手 0.400→0.157、成本 8.29%→3.24%，但仍低于季度 24.80%；周频 B45、月度 B60、季度 B35 都是 α=1 最好。缓冲带与部分调仓是替代品，不是叠加越多越好。</div>
</div>

<div class="card"><h2>6 · 结论与边界</h2>
<div class="callout"><b>能说：</b>缓冲带确实能把“高频全重建”的大部分换手损失找回来，而且周频 B45 在 2×成本下仍有 25.75%；季度缓冲 B35 在相同季度频率下把换手从 1.05 降到 0.88、年化从 24.80% 提到 25.37%。</div>
<ul class="list">
<li><b>不能说：</b>周频 B45 的 27.07% 是稳健的更高频 alpha。它是 B 网格的孤立峰值，相邻 B 值只有 22.7%–23.9%；2024 依赖重、回撤 −8.69% 大于季度主基准 −5.66%；本页没有 DSR、没有 2027 OOS。</li>
<li><b>只换人不调权不行：</b>周频 B45 target 27.07% vs partial 22.93%；季度 B45 24.04% vs partial 20.73%；月度 B60 25.37% vs partial 22.61%。缓冲带要和权重再平衡一起用。</li>
<li><b>均衡档没有同样收益：</b>季度全调仓 22.94%，季度缓冲 B60 target 22.85%；周频 B90 target 20.45%。缓冲带对 balanced 主要作用是降换手。</li>
<li><b>更高频过渡是择时，不是新 alpha：</b>N=2–5 分批执行的 25.6%–25.8% 主要来自单日价格摊平；延迟启动（N=10 延迟 20 天 22.58%）明显更差；平衡档 N=20 低于即时；2023 年略低、收益集中在 2025–26；无 DSR、无 2027 OOS。部分调仓只在周频 full 这类噪声目标上有帮助，对缓冲带 target 反而降低收益。</li>
<li><b>没有高度的择时信号：</b>本页所有“择时”都只是执行时点/速度选择，不是方向预测；延迟开始全部变差，N=2–5 优势不跨年份/档位。v5/v6 的 A 层市场状态仅用于因子条件化与归因（exposure 恒为 1.0）；旧核心评分体系另有环境分→仓位系数（1.0/0.65/0.25），但属于旧研究台、旧策略回测弱（ETF 轮动 CAGR −6.82%、个股多因子 +3.76%）且未验证，不能算高度可靠择时信号；早前短周期/傅里叶检查也没有稳健的 <1M 可交易周期。要声称高度择时，需要独立预注册模型和 2027 干净 OOS，目前没有。</li>
<li><b>口径边界：</b>本页目标权重对照来自缓冲带研究引擎（漂移后计换手），B=30 全重建为 24.80%；官方 v6 按目标权重计换手，报告 24.82%。差异只来自换手计量，不影响结论。矩阵/散点里的回撤为 review 频率净值点回撤（季度 16 点、月度 48 点、周频 208 点），不是 v6 的月度路径回撤，不能与 v6 的 −6.06% 直接混比。</li>
<li><b>选择偏差：</b>试了多档 B、多个 review 频率、target/partial 多种组合，未对多重比较做惩罚；修正后没有重新挑参数，但本页是研究敏感性，不是新主策略。</li>
</ul>
<div class="small mut">主报告：<a href="../docs/复合强化策略_部分调仓与缓冲带.md">部分调仓与缓冲带研究</a> · <a href="../docs/复合强化策略_高频过渡与部分调仓.md">高频过渡与部分调仓研究</a> · <a href="../docs/复合强化策略_v6_集中度增强.md">v6 报告</a> · <a href="../reports/composite_enhance_transition.json">过渡 JSON</a> · <a href="../reports/composite_enhance_buffer.json">缓冲带 JSON</a> · <a href="../scripts/composite_buffer_study.py">复跑脚本</a></div>
</div>
<div class="footer">数据：reports/composite_enhance_v6_trades.csv、composite_enhance_v6_selections.csv、composite_enhance_buffer.json、composite_enhance_transition.json；生成 {{ now }}。研究展示，不构成投资建议；白名单为空，不进生产。</div>
</div></body></html>""").render(
        css=css, now=datetime.now().strftime("%Y-%m-%d %H:%M"),
        kpi={
            "v6_cagr": _pct(v6qh["all"]["cagr"]), "v6_turn": f"{v6qh['all']['avg_turnover']:.2f}",
            "v6_cost": _pct(v6qh["all"]["total_cost"]), "v6_mdd": _pct(v6qh["mdd_monthly_path"]),
            "v6_s2": _pct(v6_stress2),
            "b35_cagr": _pct(bq35["cagr"]), "b35_turn": f"{bq35['turnover']:.3f}", "b35_cost": _pct(bq35["cost"]),
            "b35_mdd": _pct(bq35["mdd"]), "b35_s2": _pct(bq35["cagr_stress2"]),
            "w45_cagr": _pct(bw45["cagr"]), "w45_turn": f"{bw45['turnover']:.3f}", "w45_cost": _pct(bw45["cost"]),
            "w45_mdd": _pct(bw45["mdd"]), "w45_s2": _pct(bw45["cagr_stress2"]),
            "w45p_cagr": _pct(bw45p["cagr"]), "w45p_turn": f"{bw45p['turnover']:.3f}", "w45p_cost": _pct(bw45p["cost"]),
            "w45p_mdd": _pct(bw45p["mdd"]), "w45p_s2": _pct(bw45p["cagr_stress2"]),
        },
        timeline_svg=timeline_svg, l_timeline=l_timeline, rebal_html=rebal_html,
        year_avg=year_avg, avg_new_after_first=avg_new_after_first, hot_txt=hot_txt, v6qh=v6qh,
        heatmap_svg=heatmap_svg,
        l_heat="",
        scatter_svg=scatter_svg, scatter_legend=scatter_legend,
        partial_svg=partial_svg, l_partial=l_partial,
        sub_svg=sub_svg, l_sub=l_sub,
        exec_svg=exec_svg, l_exec=l_exec, exec_html=exec_html,
        frac_left_svg=frac_left_svg, frac_right_svg=frac_right_svg,
        l_frac_left=l_frac_left, l_frac_right=l_frac_right,
    )
    out = REPORTS / "rebalance.html"
    out.write_text(html, encoding="utf-8", newline="\n")
    inject_file(out, "rebalance")
    return str(out)


def main() -> int:
    print("saved", render())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
