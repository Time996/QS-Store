"""Build reports/daily.html + daily_report.json: a daily brief modeled on the
China-Europe Ruibo weekly report structure (strategy operations / market / outlook),
with a strategy selector, today's-rebalance block and HS300 weekly K-line.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from jinja2 import Environment, FileSystemLoader


def make_kline_svg(kline: dict, markers: list[int], w=1240, h=330) -> str:
    kd = kline["dates"]; ko = kline["open"]; kh = kline["high"]; kl = kline["low"]; kc = kline["close"]
    n = len(kd); pl, pr, pt, pB, vT, vB = 48, 12, 14, 215, 232, 294
    vals = []
    for i in range(n):
        for a in (kh, kl, ko, kc): vals.append(a[i])
        for k in ("ma5", "ma10", "ma20", "ma30"):
            if kline[k][i] is not None: vals.append(kline[k][i])
    lo, hi = min(vals), max(vals); pad = max(1, (hi - lo) * 0.03); yl, yh = lo - pad, hi + pad
    X = lambda i: pl + (i + 0.5) * (w - pl - pr) / n
    Y = lambda v: pt + (yh - v) / (yh - yl) * (pB - pt)
    maxv = max(kline["volume"]) or 1
    bw = max(1.4, min(6.2, (w - pl - pr) / n * 0.62))
    s = [f'<svg viewBox="0 0 {w} {h}" class="kline" role="img" aria-label="沪深300周K线">']
    for g in range(5):
        v = yl + (yh - yl) * g / 4; y = Y(v)
        s.append(f'<line x1="{pl}" x2="{w-pr}" y1="{y:.1f}" y2="{y:.1f}" stroke="#223046" stroke-width="1"/>')
        s.append(f'<text x="{pl-5}" y="{y+3:.1f}" text-anchor="end" font-size="9" fill="#72849c" font-family="monospace">{v:.0f}</text>')
    for i in range(n):
        col = "#f87171" if kc[i] >= ko[i] else "#34d399"; x = X(i)
        s.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{Y(kh[i]):.1f}" y2="{Y(kl[i]):.1f}" stroke="{col}" stroke-width=".8" opacity=".85"/>')
        y1, y2 = Y(max(ko[i], kc[i])), Y(min(ko[i], kc[i]))
        s.append(f'<rect x="{x-bw/2:.1f}" y="{y1:.1f}" width="{bw:.1f}" height="{max(1,y2-y1):.1f}" fill="{col}" opacity=".9"/>')
        vh = kline["volume"][i] / maxv * (vB - vT)
        s.append(f'<rect x="{x-bw/2:.1f}" y="{vB-vh:.1f}" width="{bw:.1f}" height="{max(.8,vh):.1f}" fill="{col}" opacity=".42"/>')
    for k, col in [("ma5", "#60a5fa"), ("ma10", "#f0c05a"), ("ma20", "#c4b5fd"), ("ma30", "#94a3b8")]:
        d = ""; st = False
        for i in range(n):
            v = kline[k][i]
            if v is None: continue
            d += ("L" if st else "M") + f"{X(i):.1f} {Y(v):.1f} "; st = True
        if d: s.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="1.2" opacity=".9"/>')
    for i in markers:
        if 0 <= i < n: s.append(f'<circle cx="{X(i):.1f}" cy="{Y(kc[i]):.1f}" r="2.3" fill="#f0c05a" stroke="#0b1320" stroke-width=".7"/>')
    for k in range(6):
        i = round(k * (n - 1) / 5); anchor = "start" if k == 0 else "end" if k == 5 else "middle"
        s.append(f'<text x="{X(i):.1f}" y="{h-6}" text-anchor="{anchor}" font-size="9" fill="#72849c" font-family="monospace">{kd[i][:7]}</text>')
    s.append(f'<text x="{pl-5}" y="{vT-6}" text-anchor="end" font-size="8.5" fill="#72849c" font-family="monospace">VOL</text>')
    s.append("</svg>")
    return "".join(s)


def main() -> int:
    root = Path(__file__).resolve().parents[1]; rd = root / "reports"
    v2 = json.loads((rd / "tcn_strategy_v2.json").read_text(encoding="utf-8"))
    mc = json.loads((rd / "multi_condition.json").read_text(encoding="utf-8"))
    ds = json.loads((root / "data_lake" / "studies" / "deep_tcn_daily_soft_v1" / "report.json").read_text(encoding="utf-8"))
    ds_daily = pd.read_csv(root / "data_lake" / "studies" / "deep_tcn_daily_soft_v1" / "oos_daily.csv")
    ds_trades = pd.read_csv(root / "data_lake" / "studies" / "deep_tcn_daily_soft_v1" / "oos_trades.csv")
    names = {}
    c = sqlite3.connect(str(root / "data" / "quant.db"))
    for sym, nm in c.execute("SELECT symbol, name FROM fm_market WHERE asset_type='stock'").fetchall(): names[sym] = nm
    # indices
    ix = pd.read_sql_query("SELECT index_code, date, close FROM index_daily WHERE date>='2025-12-25' ORDER BY index_code,date", c); c.close()
    idx_names = {"000001": "上证指数", "399006": "创业板指", "000300": "沪深300", "000905": "中证500", "000852": "中证1000"}
    indices = []
    for code, nm in idx_names.items():
        x = ix[ix.index_code == code].reset_index(drop=True); last = x.iloc[-1]; prev = x.iloc[-2]
        w = x.iloc[-6] if len(x) > 6 else x.iloc[0]; mtd = x[x.date <= "2026-11-30"].iloc[-1]; ytd = x[x.date <= "2025-12-31"].iloc[-1]
        indices.append({"name": nm, "close": round(float(last.close), 2), "day": round(float(last.close / prev.close - 1), 4),
                        "week": round(float(last.close / w.close - 1), 4), "mtd": round(float(last.close / mtd.close - 1), 4),
                        "ytd": round(float(last.close / ytd.close - 1), 4)})
    # industry top/bottom on latest full-A day (2026-12-21)
    con = duckdb.connect(); q = con.execute("""
        SELECT industry, avg(pctChg) r FROM read_parquet('E:\\变现\\系统量化研究平台\\data_lake\\factors\\fullA_v1\\factor_panel.parquet')
        WHERE date='2026-12-21' AND eligible_ic=1 GROUP BY industry HAVING count(*)>=5 ORDER BY r DESC
    """).df(); con.close()
    inds_top = [{"name": str(r.industry), "ret": round(float(r.r), 2)} for r in q.head(5).itertuples(index=False)]
    inds_bot = [{"name": str(r.industry), "ret": round(float(r.r), 2)} for r in q.tail(5).iloc[::-1].itertuples(index=False)]
    # strategy: TCN v2
    mtd = v2["latest_mtd"]; ext = v2["headline"][0]
    tcn_v2 = {
        "id": "tcn_v2", "name": "TCN v2 · 高流动", "tag": "研究原型", "tone": "teal",
        "desc": "全A训练 · 动态高流动500池 · 3 seeds TCN · T=30 · 23因子+7市场条件",
        "status": v2["status"],
        "kpis": [
            {"label": "12月MTD（12/1–12/21）", "value": f"{mtd['net']*100:+.2f}%", "sub": f"沪深300 {mtd['hs300']*100:+.2f}% · 高流动池 {mtd['pool']*100:+.2f}%", "tone": "teal"},
            {"label": "OOS 至12-21 累计", "value": ext["value"], "sub": "34完整月+12月MTD", "tone": "teal"},
            {"label": "年化IR", "value": f"{v2['metrics']['tcn']['information_ratio']:.2f}" if v2['metrics']['tcn']['information_ratio'] is not None else "—", "sub": "相对沪深300", "tone": "teal"},
            {"label": "最大回撤", "value": f"{v2['metrics']['tcn']['max_drawdown']*100:.1f}%", "sub": "年化波动 34.7%", "tone": "rose"},
        ],
        "rebalance": {
            "date": "2026-12-22", "state": "今日无调仓", "note": "月度策略；最近一次 2026-12-01（11/30信号） · 下一信号 2026-12-31（月末）",
            "last": {"signal": "2026-11-30", "exec": "2026-12-01", "buy": 24, "sell": 24, "turnover": "160%", "cost": "0.16%", "ret": f"{mtd['net']*100:+.2f}%",
                     "buys": [x["name"] for x in (v2["rebalances"][-1]["buys"] if v2["rebalances"] else [])],
                     "sells": [x["name"] for x in (v2["rebalances"][-1]["sells"] if v2["rebalances"] else [])]},
            "history": [{"date": r["date"], "exec": r["exec_date"], "n": r["n"], "buy": r["n_buys"], "sell": r["n_sells"],
                         "turnover": f"{r['turnover']*100:.0f}%", "ret": f"{r['net']*100:+.2f}%", "buys": [x["name"] for x in r["buys"]], "sells": [x["name"] for x in r["sells"]]} for r in v2["rebalances"][-8:][::-1]],
        },
        "holdings": [{"symbol": h["symbol"], "name": h["name"], "weight": h["weight"]} for h in v2["latest_holdings"]],
        "monthly": v2["monthly"][-6:],
    }
    # strategy: GQ + value N10
    g10 = pd.read_csv(root / "data_lake" / "studies" / "gq_value_v1" / "monthly_N10.csv"); glast = g10.iloc[-1]; gprev = g10.iloc[-2]
    ghold = [x for x in str(glast.holdings).split(",") if x]; gprevh = [x for x in str(gprev.holdings).split(",") if x]
    gbuys = [names.get(x[-6:], x[-6:]) for x in ghold if x not in gprevh]; gsells = [names.get(x[-6:], x[-6:]) for x in gprevh if x not in ghold]
    ghist = []
    for i in range(max(0, len(g10) - 8), len(g10)):
        r = g10.iloc[i]; h = [x for x in str(r.holdings).split(",") if x]; ph = [x for x in str(g10.iloc[i - 1].holdings).split(",") if x] if i > 0 else []
        ghist.append({"date": r.signal_date, "exec": r.exec_date, "n": int(r.n), "buy": sum(1 for x in h if x not in ph), "sell": sum(1 for x in ph if x not in h),
                      "turnover": f"{float(r.turnover)*100:.0f}%", "ret": f"{float(r.net)*100:+.2f}%",
                      "buys": [names.get(x[-6:], x[-6:]) for x in h if x not in ph], "sells": [names.get(x[-6:], x[-6:]) for x in ph if x not in h]})
    ghist = ghist[::-1]
    g10_strategy = {
        "id": "gq_n10", "name": "GQ + 价值 N10", "tag": "研究策略", "tone": "gold",
        "desc": "全A PIT GQ池 + BP/EP价值分 → top10 · 月度 · T+1 · 买7.5/卖12.5bp",
        "status": "GQ等权是已验证基线；GQ+价值top10全样本强（+88.9%）但2024–2026 OOS仅+23.7%≈沪深300，未证明OOS超额。",
        "kpis": [
            {"label": "12月MTD", "value": f"{float(glast.net)*100:+.2f}%", "sub": f"沪深300 {float(glast.bench)*100:+.2f}%", "tone": "gold"},
            {"label": "OOS 2024–2026 累计", "value": "+23.72%", "sub": "同期HS300 +23.92%", "tone": "gold"},
            {"label": "OOS IR", "value": "0.07", "sub": "约0超额", "tone": "gold"},
        ],
        "rebalance": {"date": "2026-12-22", "state": "今日无调仓", "note": "月度策略；最近一次 2026-12-01（11/30信号） · 下一信号 2026-12-31",
                      "last": {"signal": "2026-11-30", "exec": "2026-12-01", "buy": len(gbuys), "sell": len(gsells), "turnover": f"{float(glast.turnover)*100:.0f}%",
                               "cost": f"{float(glast.cost)*100:.2f}%", "ret": f"{float(glast.net)*100:+.2f}%", "buys": gbuys, "sells": gsells}, "history": ghist},
        "holdings": [{"symbol": x[-6:], "name": names.get(x[-6:], x[-6:]), "weight": round(1 / len(ghold), 4)} for x in ghold],
        "monthly": [],
    }
    # strategy: GQ EW (benchmark)
    gew = pd.read_csv(root / "data_lake" / "studies" / "gq_value_v1" / "GQ_EW_monthly.csv"); gl = gew.iloc[-1]
    gq_strategy = {
        "id": "gq_ew", "name": "GQ 等权（基线）", "tag": "基线", "tone": "blue",
        "desc": "全A PIT GQ池等权 · 月频 · 约169只（11/30）",
        "status": "GQ等权2024–2026 +47.43% vs HS300 +26.87%；2023 −34.6%、高波动，是当前最稳的简单基线。",
        "kpis": [
            {"label": "12月MTD", "value": f"{float(gl.gq_ew)*100:+.2f}%", "sub": f"沪深300 {float(gl.bench)*100:+.2f}%", "tone": "blue"},
            {"label": "OOS 2024–2026 累计", "value": "+47.43%", "sub": "34个月", "tone": "blue"},
        ],
        "rebalance": {"date": "2026-12-22", "state": "今日无调仓", "note": "月度等权再平衡；最近一次 2026-12-01（11/30信号） · 下一信号 2026-12-31；当前池约169只",
                      "last": {"signal": "2026-11-30", "exec": "2026-12-01", "buy": 0, "sell": 0, "turnover": "—", "cost": "—", "ret": f"{float(gl.gq_ew)*100:+.2f}%", "buys": [], "sells": []},
                      "history": []},
        "holdings": [], "monthly": [],
    }
    # strategy: TCN v2 daily soft rebalance
    dsr = ds["oos_2024_2026"]; dsa = dsr.get("last_action", {}); dslast = ds_daily.iloc[-1]
    last_date = str(dslast.date); prev_dates = list(ds_daily[ds_daily.date < last_date].date); signal_date = str(prev_dates[-1]) if prev_dates else last_date
    dtr = ds_trades[ds_trades.date == last_date]
    dbuys = [names.get(str(x).split(".")[-1], str(x)) for x in dtr[dtr.side == "buy"].symbol.tolist()]
    dsells = [names.get(str(x).split(".")[-1], str(x)) for x in dtr[dtr.side == "sell"].symbol.tolist()]
    dhist = []
    for i in range(max(0, len(ds_daily) - 8), len(ds_daily)):
        rr = ds_daily.iloc[i]; dd = str(rr.date); tt = ds_trades[ds_trades.date == dd]
        dhist.append({"date": dd, "exec": dd, "n": int(rr.n_hold), "buy": int(rr.n_buy), "sell": int(rr.n_sell),
                      "turnover": f"{float(rr.turnover)*100:.1f}%", "ret": f"{float(rr.net_ret)*100:+.2f}%",
                      "buys": [names.get(str(x).split(".")[-1], str(x)) for x in tt[tt.side == "buy"].symbol.tolist()],
                      "sells": [names.get(str(x).split(".")[-1], str(x)) for x in tt[tt.side == "sell"].symbol.tolist()]})
    dhist = dhist[::-1]
    ds_holdings = [{"symbol": str(h["symbol"]).split(".")[-1], "name": names.get(str(h["symbol"]).split(".")[-1], str(h["symbol"])), "weight": h["weight"]} for h in dsr.get("last_holdings", [])]
    tcn_daily = {
        "id": "tcn_daily", "name": "TCN 日频弱调仓", "tag": "日频新", "tone": "violet",
        "desc": "TCN v2 每日打分 · 动态高流动500池 · 25%部分调整 · 无交易带1%NAV · 最低调仓5%NAV · 单日买入≤20% · T+1",
        "status": f"日频弱调仓：2023验证 +1.64% vs HS300 −11.38%（超额+14.05%/IR2.08）；OOS 2024–2026 +39.62% vs HS300 +16.21%（年化超额+6.19%/IR0.46/MDD−13.96%/交易天82%）；弱于月频TCN v2 +84.21%/IR0.74；日频小步调仓未增收益，换手成本7.01%；研究原型。",
        "kpis": [
            {"label": "最新交易日 12-21", "value": f"{float(dslast.net_ret)*100:+.2f}%", "sub": f"微增{int(dslast.n_buy)}只 · 微减{int(dslast.n_sell)}只 · 换手{float(dslast.turnover)*100:.1f}%", "tone": "violet"},
            {"label": "OOS 2024–2026 累计", "value": "+39.62%", "sub": "沪深300 +16.21%", "tone": "violet"},
            {"label": "年化超额", "value": "+6.19%", "sub": "IR 0.46 · t 0.77", "tone": "violet"},
            {"label": "最大回撤", "value": "−13.96%", "sub": "年化波动 17.2% · 月频MDD−10.7%", "tone": "rose"},
        ],
        "rebalance": {"date": last_date, "state": f"微增{int(dslast.n_buy)}只 · 微减{int(dslast.n_sell)}只",
                      "note": f"日频；{signal_date}信号 → {last_date}收盘执行；今日12-22全A数据未更新，待收盘后生成；下一交易日继续评估",
                      "last": {"signal": signal_date, "exec": last_date, "buy": int(dslast.n_buy), "sell": int(dslast.n_sell),
                               "turnover": f"{float(dslast.turnover)*100:.1f}%", "cost": f"{float(dslast.cost)*100:.3f}%", "ret": f"{float(dslast.net_ret)*100:+.2f}%",
                               "buys": dbuys, "sells": dsells},
                      "history": dhist},
        "holdings": ds_holdings, "monthly": [],
    }
    kline_svg = make_kline_svg(v2["kline"], v2["kline_markers"])
    data = {
        "as_of": "2026-12-22", "data_cutoff": "指数/市场情绪 2026-12-22；全A因子/宽度/TCN净值 2026-12-21；12-22仅核心指数/254候选数据",
        "stance": "趋势下行（HS300低于MA200 12.5%、60日−12.8%）· 防守风格（银行+红利60日相对创业板+37.3%）· 深回撤/超卖（回撤−21.9%、RSI 23.5），但广度77.2%、量能z−1.23 → 多条件底部未触发。",
        "actions": ["不追趋势、不左侧抄底；等待广度≤20%（最好≤15%）+放量或底部信号确认。", "持仓偏价值/质量/低波；规避MAX/涨停等投机票。", "TCN日频弱调仓：12-21微增13/微减1；12-22全A数据未更新，待收盘后生成。", "TCN v2/GQ：下一调仓信号2026-12-31；今日无调仓。"],
        "indices": indices, "top_industries": inds_top, "bottom_industries": inds_bot,
        "market": {"hs300": 3956.55, "dd252": -0.2187, "rsi14": 23.55, "below200": -0.1254, "breadth20": 0.7717, "breadth60": 0.2782,
                   "amt_z": -1.2347, "style": "防守", "style_spread60": 0.3728, "limitdown": 11, "limitup": 0},
        "triggers": [r["label"] for r in mc["rules"] if r["triggered"]],
        "no_triggers": ["深回撤+广度冰点+放量", "广度≤15%", "广度≤20%", "回撤≥20%+广度≤20%"],
        "strategies": [tcn_daily, tcn_v2, g10_strategy, gq_strategy],
        "kline_svg": kline_svg,
        "kline_note": "沪深300周K（2024-01→2026-12-22，红涨绿跌，MA5/10/20/30，金点=TCN v2调仓执行周）",
        "risks": ["研究记录，不构成投资建议。", "TCN v2仅3 seeds、35个训练截面、34个完整月OOS+12月MTD；2023验证绝对−10.62%；2025年超额−14.01%；未做5 seeds/walk-forward/容量/涨跌停/停牌。", "GQ+价值N10 OOS未证明超额；GQ等权2023 −34.6%。", "全A数据最新12-21；12-22只有核心指数数据。"],
    }
    (rd / "daily_report.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    env = Environment(loader=FileSystemLoader(str(root / "templates")), autoescape=True)
    ctx = dict(data); ctx["daily_json"] = json.dumps(data, ensure_ascii=False)
    html = env.get_template("daily_report.html.j2").render(**ctx)
    (rd / "daily.html").write_text(html, encoding="utf-8")
    print("saved", rd / "daily.html", len(html), "strategies", [s["name"] for s in data["strategies"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
