"""Build reports/multi_condition.json for the dashboard multi-condition panel."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_settings
from .utils import now_iso


def main() -> int:
    s = load_settings(); repo = Path(s["paths"].root); lake = repo / "data_lake"; rd = repo / "reports"
    d = pd.read_csv(lake / "studies" / "bottom_triggers_v1" / "daily_conditions.csv", index_col=0)
    stats = pd.read_csv(lake / "studies" / "bottom_triggers_v1" / "bottom_trigger_stats.csv")
    cond = pd.read_csv(lake / "studies" / "conditional_rank_ic_v1" / "conditional_ic.csv")
    c = sqlite3.connect(str(repo / "data" / "quant.db"))
    ix = pd.read_sql_query("SELECT date, close FROM index_daily WHERE index_code='000300' ORDER BY date", c)
    px = pd.read_sql_query("SELECT symbol, date, pct_chg FROM prices_daily WHERE symbol IN ('512800','510880','159915') ORDER BY symbol, date", c)
    c.close()
    ix["ma200"] = ix.close.rolling(200).mean(); ix["ret60"] = ix.close.pct_change(60)
    last = ix.iloc[-1]
    px["date"] = px["date"].astype(str); piv = px.pivot(index="date", columns="symbol", values="pct_chg").sort_index() / 100.0
    def_ret = piv[["512800", "510880"]].mean(axis=1).add(1).cumprod().pct_change(60)
    gro_ret = (1 + piv["159915"]).cumprod().pct_change(60)
    spread = float((def_ret - gro_ret).dropna().iloc[-1])
    style = "defensive" if spread > 0 else "growth"
    late = d.loc[d.index[-1]]; prev = d.loc[d.index[-2]]
    cur = {
        "date": str(d.index[-1]), "breadth_date": str(d.index[-2]),
        "hs300_close": float(late.close), "ma200": float(last.ma200), "below200": float(late.below200),
        "ret60": float(last.ret60), "dd252": float(late.dd252), "rsi14": float(late.rsi14),
        "low250_gap": float(late.low250_gap), "breadth20": float(prev.breadth20), "breadth60": float(prev.breadth60),
        "amt_z": float(prev.amt_z), "bp_pct": float(prev.bp_pct), "ep_pct": (float(prev.ep_pct) if pd.notna(prev.ep_pct) else None),
        "n_limitdown": int(prev.n_limitdown), "n_limitup": int(prev.n_limitup), "style_spread60": round(spread, 4),
        "style": style, "trend": "down" if (late.below200 < 0 and last.ret60 < 0) else "up",
    }
    b = cur["breadth20"]; dd = cur["dd252"]; amtz = cur["amt_z"]; rsi = cur["rsi14"]
    triggers = {
        "dd20": dd <= -0.20, "breadth15": b <= 0.15, "breadth20": b <= 0.20,
        "vol": amtz >= 0.5, "below200": cur["below200"] <= -0.10, "rsi30": rsi <= 30,
        "nearlow": cur["low250_gap"] <= 0.02, "ep80": (cur["ep_pct"] is not None and cur["ep_pct"] >= 0.80),
        "dd750": cur["dd252"] <= -0.30, "limitdown50": cur["n_limitdown"] >= 50,
    }
    triggers["triple"] = triggers["dd20"] and triggers["breadth20"] and triggers["vol"]
    triggers["dd20_breadth"] = triggers["dd20"] and triggers["breadth20"]
    triggers["dd20_rsi"] = triggers["dd20"] and triggers["rsi30"]
    triggers["nearlow_breadth"] = triggers["nearlow"] and triggers["breadth20"]
    rule_defs = [
        ("triple", "dd20 & breadth20 & vol", "深回撤 + 广度冰点 + 放量", "回撤≥20% & 全A站上MA20≤20% & 成交额z≥0.5", f"回撤{dd:.1%} / 广度{b:.1%} / z{amtz:+.2f}"),
        ("breadth15", "breadth20<=15%", "广度冰点 ≤15%", "全A站上MA20比例≤15%", f"当前 {b:.1%}"),
        ("breadth20", "breadth20<=20%", "广度冰点 ≤20%", "全A站上MA20比例≤20%", f"当前 {b:.1%}"),
        ("dd20_breadth", "dd20 & breadth<=20%", "回撤≥20% + 广度≤20%", "距252日高回撤≥20% & 广度≤20%", f"回撤{dd:.1%} / 广度{b:.1%}"),
        ("below200", "below200<=-10%", "低于年线≥10%", "HS300低于MA200≥10%", f"当前 {cur['below200']:.1%}"),
        ("rsi30", "RSI14<=30", "RSI14≤30", "HS300 RSI14≤30", f"当前 {rsi:.1f}"),
        ("nearlow", "near250low(<=2%)", "距250日低点≤2%", "HS300距过去250日最低≤2%", f"当前 +{cur['low250_gap']:.2%}"),
        ("ep80", "EP_pct>=80%", "全A中位EP历史≥80%分位", "全A中位EP_TTM过去750日分位≥80%", f"当前 BP分位 {cur['bp_pct']:.1%} / EP分位 {('—' if cur['ep_pct'] is None else f'{cur['ep_pct']:.1%}')}"),
        ("dd20_rsi", "dd20 & RSI<=30", "回撤≥20% + RSI≤30", "深回撤+超卖（注意：本样本fwd20为负）", f"回撤{dd:.1%} / RSI {rsi:.1f} → 已触发"),
        ("dd20", "dd252<=-20%", "距252日高回撤≥20%", "HS300回撤≥20%", f"当前 {dd:.1%}"),
    ]
    rows = []
    for rid, condname, label, expr, curtxt in rule_defs:
        z = stats[stats.condition == condname].iloc[0] if (stats.condition == condname).any() else None
        rows.append({"id": rid, "label": label, "expr": expr, "current": curtxt, "triggered": bool(triggers.get(rid, False)),
                     "n_days": int(z.n_days) if z is not None else None, "n_episodes": int(z.n_episodes) if z is not None else None,
                     "fwd20": round(float(z.mean_fwd20), 4) if z is not None else None, "win20": round(float(z.win20), 2) if z is not None else None,
                     "fwd60": round(float(z.mean_fwd60), 4) if z is not None else None, "win60": round(float(z.win60), 2) if z is not None else None,
                     "episodes": str(z.episode_dates) if z is not None else ""})
    mat_conds = ["ALL", "trend_up", "trend_down", "near_high", "growth_style", "defensive_style", "high_liq", "high_liq&down", "low_liq"]
    labels = {"ALL": "全样本", "trend_up": "趋势向上", "trend_down": "趋势向下", "near_high": "近250日高点", "growth_style": "成长风格", "defensive_style": "防守风格", "high_liq": "高流动性", "high_liq&down": "高流动+下跌", "low_liq": "低流动性"}
    factors = ["bp", "ep_ttm", "roe_ttm", "range_20", "gap_open_20", "rev_accel", "profit_accel", "max_ret_20", "limit_up_20", "trend_align", "ma60_gap"]
    matrix = []
    for cn in mat_conds:
        z = cond[cond.cond == cn]
        r = {"cond": cn, "label": labels[cn], "months": int(z.n_days.max()) if len(z) else 0, "vals": {f: (round(float(z[z.factor == f].mean_ic.iloc[0]), 3) if len(z[z.factor == f]) else None) for f in factors}}
        matrix.append(r)
    payload = {
        "generated_at": now_iso(), "as_of": cur["date"], "breadth_date": cur["breadth_date"],
        "title": "多条件状态 · CONDITION STACK", "subtitle": "把趋势、压力位、绝对底部、风格、流动性放在同一页；不是单因子IC，而是“什么条件下什么有效”。",
        "current": cur, "lanes": [
            {"key": "trend", "name": "趋势", "status": "下行", "tone": "rose", "detail": f"HS300 低于MA200 {cur['below200']:.1%} · 60日 {cur['ret60']:.1%}"},
            {"key": "pressure", "name": "压力位", "status": "无近高压力", "tone": "teal", "detail": f"距250日高 {cur['dd252']:.1%} · RSI14 {rsi:.1f}"},
            {"key": "bottom", "name": "绝对底部", "status": "左侧超跌 · 多条件未触发", "tone": "gold", "detail": f"回撤{dd:.1%} / RSI {rsi:.1f}；但广度{b:.1%}、量z{amtz:+.2f}"},
            {"key": "style", "name": "风格", "status": "防守" if style == "defensive" else "成长", "tone": "blue", "detail": f"银行+红利 60日相对创业板 {spread:+.1%}"},
            {"key": "liq", "name": "流动性", "status": "高流动优先", "tone": "violet", "detail": "高流动：低波/价值/反投机；低流动：盈利加速"},
        ],
        "rules": rows,
        "matrix": matrix,
        "factor_order": factors,
        "factor_labels": {"bp": "BP", "ep_ttm": "EP_TTM", "roe_ttm": "ROE", "range_20": "低波/振幅", "gap_open_20": "高开", "rev_accel": "营收加速", "profit_accel": "净利加速", "max_ret_20": "MAX", "limit_up_20": "涨停", "trend_align": "趋势排列", "ma60_gap": "MA60偏离"},
        "advice": "当前：趋势向下+防守风格（银行/红利相对强）+深回撤/超卖，但广度未冰点、量能未放量 → 多条件底部未触发。不要追趋势、不要左侧抄底；防守仓以价值/质量/低波为主，规避MAX/涨停；待广度≤20%≤15%+放量或底部信号确认再恢复风险预算。",
        "caveats": ["底部条件统计为2019–2026 HS300，3–29个独立段；未计成本、未做OOS/多重检验；不能单独择时。", f"当前市场值：HS300为{cur['date']}；全A广度/成交额/BP为{cur['breadth_date']}（全A日线前一日/最新）；风格为ETF pct_chg 60日。", "条件IC为探索性：83个月，280个检验未校正；near_high仅9个月。", "所有内容为研究记录，不构成投资建议。"],
    }
    (rd / "multi_condition.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", rd / "multi_condition.json", "triggered", [r["label"] for r in rows if r["triggered"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
