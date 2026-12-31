"""Shorting-ecosystem visualization page: reports/shorting_structure.html."""
from __future__ import annotations

import json
from datetime import datetime

import pandas as pd
from jinja2 import Template

from ..core.paths import REPORTS
from .navigation import inject_file


def _load(n, default=None):
    p = REPORTS / n; return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


def _line_chart(df: pd.DataFrame, cols: list[str], labels: list[str], colors: list[str], title: str, yfmt="{:.1f}") -> str:
    W, H, L, R, T, B = 900, 270, 58, 120, 18, 32; n = len(df)
    vals = df[cols].to_numpy(); lo = min(0.0, float(vals.min())); hi = float(vals.max()); pad = (hi - lo) * 0.08 or 0.1; lo -= pad; hi += pad
    def X(i): return L + i * (W - L - R) / max(1, n - 1)
    def Y(v): return T + (hi - v) / (hi - lo) * (H - T - B)
    grid = "".join(f'<line x1="{L}" y1="{Y(v):.1f}" x2="{W-R}" y2="{Y(v):.1f}" stroke="#1f2b3d"/><text x="{L-7}" y="{Y(v)+4:.1f}" text-anchor="end" fill="#7c899d" font-size="10">{yfmt.format(v)}</text>' for v in [0, hi, (hi+lo)/2, lo])
    paths = ""
    for c, lab, col in zip(cols, labels, colors):
        pts = " ".join(f"{X(i):.1f},{Y(float(df[c].iloc[i])):.1f}" for i in range(n))
        paths += f'<polyline fill="none" stroke="{col}" stroke-width="2.2" points="{pts}"><title>{lab}</title></polyline>'
        paths += f'<text x="{X(n-1)+7}" y="{Y(float(df[c].iloc[-1]))+4:.1f}" fill="{col}" font-size="10.5">{lab} {df[c].iloc[-1]:.2f}x</text>'
    xt = "".join(f'<text x="{X(i):.1f}" y="{H-8}" text-anchor="middle" fill="#7c899d" font-size="9.5">{df.date.iloc[i][:7]}</text>' for i in range(0, n, max(1, n//7)))
    return f'<svg viewBox="0 0 {W} {H}" width="100%" height="270" role="img" aria-label="{title}">{grid}{paths}{xt}</svg>'


def render() -> str:
    ls = pd.read_csv(REPORTS / "factor_long_short_v1_trades.csv"); ls["date"] = ls["date"].astype(str)
    lsjson = _load("factor_long_short_v1.json") or {}
    ma = _load("multi_asset_trend_v1.json") or {}; comp = _load("factor_composite_v2.json") or {}; fv3 = _load("factor_composite_v3.json") or {}
    # monthly cumulative
    lc = pd.DataFrame({"date": ls.date})
    for c in ["top", "bottom", "ls_net"]: lc[c] = (1 + ls[c]).cumprod()
    chart_ls = _line_chart(lc, ["top", "bottom", "ls_net"], ["多头top30", "空头bottom30", "多空净"], ["#60a5fa", "#fb7185", "#34d399"], "19因子多空", "{:.2f}")
    # annual bars 2023 / 2024-26
    def pct(x): return round(float((1 + x).prod() - 1) * 100, 1)
    bars = []
    for lab, lo, hi in [("2023", "2023-01-01", "2023-12-31"), ("2024–2026", "2024-01-01", "2026-10-31")]:
        s = ls[(ls.date >= lo) & (ls.date <= hi)]; bars.append((lab, pct(s.top), pct(s.bottom), pct(s.ls_net)))
    maxabs = max(abs(v) for _, a, b, c in bars for v in (a, b, c)); bh = 170; bw = 26; gap = 24; base_y = 210
    bsvg = f'<svg viewBox="0 0 900 240" width="100%" height="240">'
    for k, (lab, a, b, c) in enumerate(bars):
        x0 = 110 + k * 330
        for j, (v, col, nm) in enumerate([(a, "#60a5fa", "top"), (b, "#fb7185", "bottom"), (c, "#34d399", "LS")]):
            h = abs(v) / maxabs * bh; y = base_y - h if v >= 0 else base_y; x = x0 + j * (bw + gap)
            bsvg += f'<rect x="{x}" y="{y}" width="{bw}" height="{h}" fill="{col}" rx="3"/><text x="{x+bw/2}" y="{y-5 if v>=0 else y+h+13}" text-anchor="middle" fill="{col}" font-size="10">{v:+.1f}%</text>'
        bsvg += f'<text x="{x0+2*bw+gap}" y="232" text-anchor="middle" fill="#9aa7ba" font-size="11">{lab}</text>'
    bsvg += f'<line x1="80" y1="{base_y}" x2="860" y2="{base_y}" stroke="#314056"/><text x="18" y="38" fill="#60a5fa" font-size="10">■ 多头</text><text x="85" y="38" fill="#fb7185" font-size="10">■ 空头</text><text x="152" y="38" fill="#34d399" font-size="10">■ 多空净</text></svg>'
    # strategy comparison bars (46m overlap)
    strat = [("19因子多头", -29.68, "#fb7185"), ("50/50组合", -0.22, "#fbbf24"), ("70/30组合", 10.69, "#fbbf24"), ("多资产trend/RP", 24.73, "#34d399"), ("19因子多空", 197.91, "#34d399")]
    mx = max(abs(v) for _, v, _ in strat) ; sw = 520
    ssvg = '<svg viewBox="0 0 900 220" width="100%" height="220">'
    for i, (lab, v, col) in enumerate(strat):
        y = 16 + i * 39; w = abs(v) / mx * sw; x = 200; 
        ssvg += f'<text x="190" y="{y+17}" text-anchor="end" fill="#9aa7ba" font-size="11">{lab}</text><rect x="200" y="{y}" width="{w}" height="22" fill="{col}" rx="3"/><text x="{200+w+7}" y="{y+16}" fill="{col}" font-size="11">{v:+.2f}%</text>'
    ssvg += '</svg>'
    # tool matrix / cards
    tools = [
        ("IF / IC / IM 股指期货", "组合Beta", "机构 / 合格投资者", "●●●●○", "很常见", "空指数，不空单股；中性/指增对冲主力", "#60a5fa"),
        ("融券（含转融券）", "单股空头", "机构为主", "●●○○○", "小众", "券源少、费率、T+1；2024-07 转融券暂停", "#fbbf24"),
        ("场外收益互换 / DMA", "单股多空/杠杆", "私募/机构", "●●○○○", "机构小众", "门槛高、监管严；非公开、散户不可", "#a78bfa"),
        ("ETF融券 / ETF期权 / 期现套利", "ETF/指数", "券商自营/做市", "●●●○○", "专业常见", "套利/对冲；非妖股空头", "#38bdf8"),
        ("买篮子除目标 + 空指数", "单股合成空头", "极少机构", "●○○○○", "极少", "只适合权重股；名义放大/跟踪误差", "#fb7185"),
        ("散户", "基本只能做多", "普通投资者", "○○○○○", "—", "券源/工具/门槛不具备", "#8b95a7"),
    ]
    tcards = "".join(f'<div class="tool" style="border-top:2px solid {col}"><div class="th"><b>{name}</b><span class="tag">{kind}</span></div><div class="dots">{dots} <span>{common}</span></div><div class="mut small">{who}</div><div class="small" style="margin-top:4px">{desc}</div></div>' for name, kind, who, dots, common, desc, col in tools)
    html = Template("""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>做空生态图 · Shorting Structure</title>
<style>
:root{--bg:#090d15;--card:#111827;--line:#233046;--tx:#e7ecf5;--mut:#8b95a7;--blue:#60a5fa;--rose:#fb7185;--green:#34d399;--amber:#fbbf24;--purple:#a78bfa}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--tx);font:14px/1.65 "Segoe UI","Microsoft YaHei",sans-serif}a{color:var(--blue);text-decoration:none}a:hover{text-decoration:underline}
.wrap{max-width:1320px;margin:0 auto;padding:24px 24px 60px}.kick{font-size:11px;letter-spacing:.15em;color:var(--blue);font-weight:700}.hero h1{font-size:28px;margin:4px 0}.sub{color:var(--mut);font-size:12px}
.banner{border:1px solid rgba(251,191,36,.35);background:rgba(251,191,36,.06);color:#fde68a;border-radius:10px;padding:10px 14px;font-size:12px;margin:14px 0}.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:15px 17px;margin-bottom:15px}.card h2{font-size:15px;margin:0 0 10px;display:flex;gap:8px;align-items:center}.tag{font-size:10px;border:1px solid var(--line);border-radius:20px;padding:2px 7px;color:var(--mut)}.small{font-size:11px}.mut{color:var(--mut)}.good{color:var(--green)}.bad{color:var(--rose)}
.tools{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}.tool{background:#0c1422;border:1px solid var(--line);border-radius:10px;padding:11px 12px}.th{display:flex;justify-content:space-between;gap:8px;align-items:center}.th b{font-size:12px}.dots{font-size:12px;color:#fcd34d;margin:5px 0 3px}.dots span{color:var(--mut);font-size:10px;margin-left:5px}
.flow{display:flex;align-items:stretch;gap:8px;flex-wrap:wrap;margin:8px 0}.node{flex:1;min-width:150px;background:#0c1422;border:1px solid var(--line);border-radius:10px;padding:10px 11px;font-size:11px}.node b{display:block;font-size:12px;margin-bottom:3px}.arrow{align-self:center;color:var(--mut);font-size:18px}.two{display:grid;grid-template-columns:1.2fr .8fr;gap:15px}.kv{display:flex;justify-content:space-between;border-bottom:1px solid #1c283b;padding:5px 0;font-size:12px}.kv b{font-variant-numeric:tabular-nums}
.legend{display:flex;gap:12px;flex-wrap:wrap;font-size:11px;color:var(--mut)}.legend i{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:4px}.footer{font-size:11px;color:var(--mut);margin-top:18px}@media(max-width:850px){.tools{grid-template-columns:1fr 1fr}.two{grid-template-columns:1fr}}@media(max-width:600px){.tools{grid-template-columns:1fr}}
</style></head><body><div class="wrap">
<div class="hero"><div class="kick">SHORTING ECOSYSTEM · A-SHARE · 2026-12-25</div><h1>做空生态图：谁在做空、谁拿空头收益</h1><div class="sub">先看工具层级，再看19因子多空证据；机构主要做“组合对冲”，不是“单股合成空头”。</div></div>
<div class="banner"><b>一句话：</b>机构大量做的是 <b>多股票 + 空股指期货</b> 的Beta对冲；真正做空单只个股，主要靠 <b>融券 / 场外收益互换 / DMA</b>（少数机构）。<b>“买篮子除目标+空指数”的合成单股空头极少</b>，小盘妖股基本用不了。</div>
<div class="card"><h2>1 · 工具地图：常见度是定性（不是规模统计）</h2><div class="tools">{{tcards|safe}}</div>
<div class="small" style="margin-top:8px">注：● 为相对常见度示意；只有“指数期货”是标准公开工具；“合成单股空头”需要指数权重、名义放大、复制误差，实操极少。</div></div>
<div class="card"><h2>2 · 机构在做的流程：多头组合 + 空股指期货</h2>
<div class="flow"><div class="node"><b>多头 Alpha 篮子</b>top30 / 指增组合<br><span class="mut">选股、行业/风格约束</span></div><div class="arrow">＋</div><div class="node"><b>空 IF / IC / IM</b>空指数期货<br><span class="mut">对冲市场/小盘Beta</span></div><div class="arrow">＝</div><div class="node"><b>市场中性/对冲组合</b>赚多头相对指数的Alpha<br><span class="mut">不是空某个妖股</span></div></div>
<div class="two"><div><div class="kv"><span>IF/IC/IM空头</span><b>指数Beta</b></div><div class="kv"><span>融券</span><b>单股空头（券源少）</b></div><div class="kv"><span>场外互换/DMA</span><b>单股多空（机构）</b></div><div class="kv"><span>买篮子除目标+空指数</span><b>极少，仅权重股</b></div></div><div class="small">“机构有期指空单”≠“机构做空某只个股”。<br><br>做空单股要想单独拿空头端收益，必须用<b>融券/互换/个股期权</b>，而不是股指期货。</div></div></div>
<div class="card"><h2>3 · 19因子多空证据：钱主要来自空头端 <span class="tag">2023-01 ~ 2026-10 · 46个月</span></h2><div class="two"><div>{{chart_ls|safe}}</div><div><div class="kv"><span>多空净收益</span><b class="good">+197.91%</b></div><div class="kv"><span>多空 Sharpe / MDD</span><b>1.26 / −20.30%</b></div><div class="kv"><span>多头 top30</span><b class="bad">−13.79%</b></div><div class="kv"><span>空头 bottom30</span><b class="bad">−80.26%</b></div><div class="kv"><span>2023 多空净</span><b class="good">+31.96%</b></div><div class="kv"><span>2024–2026 多空净</span><b class="good">+125.75%</b></div><div class="small" style="margin-top:8px">bottom30是<b>个股空头</b>，不能由IF/IC/IM复制；要融券/收益互换；可能还是难融券的小盘/弱质股。</div></div></div>{{bsvg|safe}}</div>
<div class="card"><h2>4 · 策略对比：多空研究好看，long-only赚不到；多资产是正收益方向 <span class="tag">2023–2026 46个月</span></h2>{{ssvg|safe}}<div class="small" style="margin-top:6px">多资产为15 ETF趋势/风险平价；70/30=多资产70%+因子30%；50/50。因子多头被空头端/尾部拖累；多空净需要单股空头工具。</div></div>
<div class="card"><h2>5 · “谁能做空谁吸血”的传导链</h2><div class="flow"><div class="node"><b>多头/散户</b>只能买多<br><span class="mut">top30多头 −13.79%</span></div><div class="arrow">→</div><div class="node"><b>空头端</b>bottom30 −80.26%<br><span class="mut">空头赚钱来源</span></div><div class="arrow">→</div><div class="node"><b>谁拿得到</b>券源/互换/中性机构<br><span class="mut">散户拿不到</span></div></div>
<div class="small">准确说：不是“能做空就吸血”，而是“<b>低成本券源 + 能承受空头尾部风险 + 能拿到券</b>的机构”拿空头端Alpha；A股long-only是结构性对手盘。</div></div>
<div class="card"><h2>6 · 要驳斥“打爆空头是伪命题”需要什么</h2><div class="small"><b>不是</b>证明融券绝对余额大；而是证明：控制减持/估值/流动性后，<b>融券流量/余额仍预测负收益</b>；<b>2024转融券暂停/2015限制</b>等自然实验DiD；<b>日内融券卖出→订单失衡/价格</b>；<b>减持 vs 融券 horse race</b>。<br><br><b>@西门无股</b>讲的是“融券吸血”的情绪；<b>@新全球资产配置</b>讲因子多空/空头端/成本更系统；<b>@丹书铁券</b>的反方（融券体量小、产业资本/估值才是主因）至少事实前提有一半对。<br><br>数据源：上交所/深交所两融与转融通、IF/IC/IM持仓/基差、ETF期权、减持公告、估值/财报；场外互换无公开数据。</div></div>
<div class="footer">数据：reports/factor_long_short_v1.json、multi_asset_trend_v1.json、factor_composite_v3.json；历史研究回测，不构成投资建议。生成 {{ now }}</div>
</div></body></html>""").render(tcards=tcards, chart_ls=chart_ls, bsvg=bsvg, ssvg=ssvg, now=datetime.now().strftime("%Y-%m-%d %H:%M"))
    out = REPORTS / "shorting_structure.html"; out.write_text(html, encoding="utf-8", newline="\n"); inject_file(out, "standard"); return str(out)


def main() -> int:
    print("saved", render()); return 0


if __name__ == "__main__":
    raise SystemExit(main())
