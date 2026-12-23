"""Build reports/tcn_strategy.json for dashboard display from TCN strategy v1 report."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    rd = root / "reports"; study = root / "data_lake" / "studies" / "deep_tcn_strategy_v1"
    rep = json.loads((study / "report.json").read_text(encoding="utf-8"))
    val = rep["val_2023"]; oos = rep["oos_2024_2026"]
    def row(tag, d, label):
        return {"key": tag, "label": label, "total": d["total_net"], "mean_net": d["mean_net"],
                "excess_hs": d["mean_excess_hs"], "excess_pool": d["mean_excess_pool"],
                "ir": d["ir_hs"], "t": d["t_excess_hs"], "sharpe": d["sharpe_net"],
                "mdd": d["mdd_net"], "turnover": d["avg_turnover"], "cost": d["total_cost"]}
    oos_rows = [row("tcn", oos["tcn"], "TCN"), row("gbr", oos["gbr"], "GBDT"), row("base", oos["base"], "固定rank"),
                {"key": "pool", "label": "高流动池等权", "total": oos["tcn"]["total_pool"]},
                {"key": "hs300", "label": "沪深300", "total": oos["tcn"]["total_hs"]},
                {"key": "gq", "label": "GQ等权*（34月）", "total": 0.4743}]
    val_rows = [row("tcn", val["tcn"], "TCN"), row("gbr", val["gbr"], "GBDT"), row("base", val["base"], "固定rank"),
                {"key": "hs300", "label": "沪深300", "total": val["tcn"]["total_hs"]}]
    # OOS cumulative series, aligned by detail date
    dt = pd.DataFrame(oos["tcn"]["detail"])[["date", "net", "hs300"]].copy()
    dg = pd.DataFrame(oos["gbr"]["detail"])[["date", "net"]].rename(columns={"net": "net_gbr"})
    ss = dt.merge(dg, on="date", how="inner").sort_values("date")
    dates = ss.date.tolist(); tcn = [1.0]; gbr = [1.0]; hs = [1.0]
    for r in ss.itertuples(index=False):
        tcn.append(tcn[-1] * (1 + r.net)); gbr.append(gbr[-1] * (1 + r.net_gbr)); hs.append(hs[-1] * (1 + r.hs300))
    # full performance metrics + yearly + monthly + drawdown series
    def met(r: pd.Series, b: pd.Series) -> dict:
        r = r.astype(float); b = b.astype(float); n = len(r); yrs = n / 12.0
        nav = (1 + r).cumprod(); bn = (1 + b).cumprod()
        total = float(nav.iloc[-1] - 1); cagr = float(nav.iloc[-1] ** (1 / yrs) - 1) if yrs > 0 else None
        vol = float(r.std() * np.sqrt(12)); down = r[r < 0]; downvol = float(down.std() * np.sqrt(12)) if len(down) > 1 else None
        sharpe = float((r.mean() * 12 - 0.015) / vol) if vol else None
        sortino = float((r.mean() * 12 - 0.015) / downvol) if downvol else None
        mdd = float((nav / nav.cummax() - 1).min()); calmar = float(cagr / abs(mdd)) if cagr is not None and mdd else None
        beta = float(np.cov(r, b, ddof=1)[0, 1] / np.var(b, ddof=1)) if np.var(b, ddof=1) else None
        alpha = float((r.mean() - beta * b.mean()) * 12) if beta is not None else None
        ex = r - b; te = float(ex.std() * np.sqrt(12)); ir = float(ex.mean() / ex.std() * np.sqrt(12)) if ex.std() else None
        return {"total_return": round(total, 4), "cagr": round(cagr, 4) if cagr is not None else None, "ann_vol": round(vol, 4),
                "sharpe": round(sharpe, 2) if sharpe is not None else None, "sortino": round(sortino, 2) if sortino is not None else None,
                "max_drawdown": round(mdd, 4), "calmar": round(calmar, 2) if calmar is not None else None,
                "beta": round(beta, 2) if beta is not None else None, "alpha": round(alpha, 4) if alpha is not None else None,
                "tracking_error": round(te, 4), "information_ratio": round(ir, 2) if ir is not None else None,
                "monthly_win_rate": round(float((ex > 0).mean()), 2), "avg_monthly_turnover": round(float(pd.DataFrame(oos["tcn"]["detail"]).turnover.mean()), 2) if r is not None else None}
    tcnr = ss.net.astype(float); gbrr = ss.net_gbr.astype(float); hsr = ss.hs300.astype(float)
    metrics = {"tcn": met(tcnr, hsr), "gbr": met(gbrr, hsr), "hs300": met(hsr, hsr)}
    metrics["tcn"]["avg_monthly_turnover"] = round(float(oos["tcn"]["avg_turnover"]), 2)
    metrics["gbr"]["avg_monthly_turnover"] = round(float(oos["gbr"]["avg_turnover"]), 2)
    metrics["hs300"]["avg_monthly_turnover"] = None
    # yearly (signal-date year; 2026 partial)
    yr_rows = []
    for y in [2024, 2025, 2026]:
        z = ss[ss.date.str.startswith(str(y))]
        if z.empty: continue
        yr_rows.append({"year": y, "tcn": round(float((1 + z.net).prod() - 1), 4), "gbr": round(float((1 + z.net_gbr).prod() - 1), 4),
                        "hs300": round(float((1 + z.hs300).prod() - 1), 4),
                        "tcn_excess": round(float((1 + z.net).prod() - (1 + z.hs300).prod()), 4)})
    monthly = [{"month": r.date[:7], "tcn": round(float(r.net), 4), "gbr": round(float(r.net_gbr), 4),
                "hs300": round(float(r.hs300), 4), "excess": round(float(r.net - r.hs300), 4)} for r in ss.itertuples(index=False)]
    # drawdown arrays (prepend 0)
    def dd(a):
        a = np.asarray(a, dtype=float); nav = a / a[0]; return [round(float(x), 4) for x in (nav / np.maximum.accumulate(nav) - 1)]
    series = {"dates": dates, "tcn": [round(float(x), 4) for x in tcn], "gbr": [round(float(x), 4) for x in gbr],
              "hs300": [round(float(x), 4) for x in hs], "tcn_dd": dd(tcn), "gbr_dd": dd(gbr), "hs300_dd": dd(hs)}
    # latest holdings (last OOS month)
    last = pd.DataFrame(oos["tcn"]["detail"]).sort_values("date").iloc[-1]
    codes = str(last.holdings).split(",")
    c = sqlite3.connect(str(root / "data" / "quant.db"))
    names = dict(c.execute("SELECT symbol, name FROM fm_market WHERE asset_type='stock'").fetchall()); c.close()
    holds = [{"symbol": x[-6:], "name": names.get(x[-6:], x[-6:]), "weight": round(1 / len(codes), 4)} for x in codes if x]
    # rebalance process: buy/sell sets each month; execution date = next trading day
    con = duckdb.connect(); dts = [str(x[0]) for x in con.execute(f"SELECT DISTINCT date FROM read_parquet('{(root/'data_lake'/'factors'/'fullA_v1'/'factor_panel.parquet').as_posix()}') ORDER BY date").fetchall()]; con.close()
    def next_td(d):
        nxt = [x for x in dts if x > d]; return nxt[0] if nxt else d
    rebalances = []
    # rebuild from the aligned monthly detail (holds net; same order as monthly rows)
    tdetail = {str(r["date"]): r for r in oos["tcn"]["detail"]}
    gdetail = {str(r["date"]): r for r in oos["gbr"]["detail"]}
    prev = []
    for r in ss.itertuples(index=False):
        td = tdetail.get(str(r.date), {})
        cur = [x for x in str(td.get("holdings", "")).split(",") if x]
        buys = [x for x in cur if x not in prev]; sells = [x for x in prev if x not in cur]
        nm = lambda x: names.get(x[-6:], x[-6:])
        rebalances.append({"date": str(r.date), "exec_date": next_td(str(r.date)), "n": len(cur),
                           "buys": [{"symbol": x[-6:], "name": nm(x)} for x in buys],
                           "sells": [{"symbol": x[-6:], "name": nm(x)} for x in sells],
                           "turnover": round(float(td.get("turnover", 0)), 4), "cost": round(float(td.get("cost", 0)), 4),
                           "net": round(float(r.net), 4), "hs300": round(float(r.hs300), 4),
                           "n_buys": len(buys), "n_sells": len(sells)})
        prev = cur
    payload = {
        "as_of": "2026-12-22", "title": "TCN 策略 v1 · 高流动性500只（研究版）",
        "subtitle": "固定高流动池（2019-01 按 amount_20 取前500）· 23因子rank + 7个市场/多条件通道 · T=30 · 因果TCN 2 seeds · 周频训练/月频组合 · T+1",
        "oos_months": int(len(ss)), "val_months": int(val["tcn"]["months"]),
        "status": f"未通过Gate（修正PIT行业与选池后）：2023验证TCN {val['tcn']['total_net']*100:+.2f}% vs GBDT {val['gbr']['total_net']*100:+.2f}%；OOS TCN {oos['tcn']['total_net']*100:+.2f}%（≈池等权{oos['tcn']['total_pool']*100:+.2f}%、HS300{oos['tcn']['total_hs']*100:+.2f}%），GBDT {oos['gbr']['total_net']*100:+.2f}%。TCN无选股alpha，不当作策略上线。",
        "status_tone": "gold",
        "headline": [
            {"label": "OOS 2024–2026 累计", "value": f"{oos['tcn']['total_net']*100:+.2f}%", "sub": f"沪深300 {oos['tcn']['total_hs']*100:+.2f}% · 池等权 {oos['tcn']['total_pool']*100:+.2f}%", "tone": "teal"},
            {"label": "月均超额（vs HS300）", "value": f"{oos['tcn']['mean_excess_hs']*100:+.2f}%", "sub": f"月均净收益 {oos['tcn']['mean_net']*100:+.2f}%", "tone": "teal"},
            {"label": "年化IR（vs HS300）", "value": f"{oos['tcn']['ir_hs']:.2f}", "sub": f"t={oos['tcn']['t_excess_hs']:.2f} · Sharpe {metrics['tcn']['sharpe']:.2f}", "tone": "teal"},
            {"label": "最大回撤", "value": f"{oos['tcn']['mdd_net']*100:.1f}%", "sub": f"GBDT {oos['gbr']['mdd_net']*100:.1f}%", "tone": "rose"},
            {"label": "对GBDT", "value": "未胜出" if oos['tcn']['total_net'] < oos['gbr']['total_net'] else "胜出", "sub": f"GBDT {oos['gbr']['total_net']*100:+.2f}% / IR{oos['gbr']['ir_hs']:.2f}", "tone": "gold"},
        ],
        "oos_rows": oos_rows, "val_rows": val_rows,
        "metrics": metrics, "yearly": yr_rows, "monthly": monthly, "latest_holdings": holds,
        "latest_signal": str(last.date), "rebalances": rebalances,
        "revision": {
            "note": "旧表来自初版实现：2019-01行业全缺失导致行业cap把持仓压到约16只（非top30）；选池按amount_20并列无tie-break；且持有期只到10月。已修正PIT行业前填、确定性选池、补10/30信号至11月底，严格top30，共34个月。旧版数字作废。",
            "old": {"label": "旧版（作废）· 33个月", "cols": ["策略", "累计", "月均净", "超额HS300", "IR", "MDD", "换手"],
                    "rows": [["TCN", "+107.24%", "+2.59%", "+1.70%", "1.10", "−24.4%", "83%"],
                             ["GBDT", "+121.65%", "+2.74%", "+1.85%", "1.21", "−21.35%", "72%"],
                             ["base rank", "+86.12%", "+2.07%", "+1.18%", "1.00", "−18.01%", "61%"],
                             ["高流动池等权", "+57.02%", "—", "—", "—", "—", "—"],
                             ["沪深300", "+24.84%", "—", "—", "—", "—", "—"],
                             ["GQ等权（34月）", "+47.43%", "—", "—", "—", "—", "—"]]},
            "new": {"label": "现版（修正）· 34个月", "cols": ["策略", "累计", "月均净", "超额HS300", "IR", "MDD", "换手"],
                    "rows": [[r["label"], f"{r['total']*100:+.2f}%", (f"{r['mean_net']*100:+.2f}%" if r.get('mean_net') is not None else "—"),
                              (f"{r['excess_hs']*100:+.2f}%" if r.get('excess_hs') is not None else "—"),
                              (f"{r['ir']:.2f}" if r.get('ir') is not None else "—"),
                              (f"{r['mdd']*100:.1f}%" if r.get('mdd') is not None else "—"),
                              (f"{r['turnover']*100:.0f}%" if r.get('turnover') is not None else "—")] for r in oos_rows]},
        },
        "series": series,
        "notes": [
            "重要修正：原行业分类取2019-01首日全缺失→行业cap只买约16只；选池并列无tie-break→池不稳。已改用PIT行业前填、amount_20降序+code升序，修正后严格top30；修正前数字作废。",
            f"2024–2026 OOS月频{oos['tcn']['months']}个月，只读一次；没有按OOS调参；2023周频用于早停、月频用于Gate验证。修正后TCN验证{val['tcn']['total_net']*100:+.2f}%、OOS{oos['tcn']['total_net']*100:+.2f}% vs 池等权{oos['tcn']['total_pool']*100:+.2f}%，未过Gate。",
            "固定高流动500只（2019-01选池，之后不变），不是全A/官方沪深300成分；存在选池/幸存者偏差。",
            "组合：月频top30、buffer45、行业≤30%、等权、T+1、成本买7.5bp/卖12.5bp；月均换手170%；无杠杆。",
            "训练损失为top20% softmax超额（未计成本）；未模拟涨跌停/停牌不可交易；2 seeds；容量/冲击未计；TCN对选池/seed敏感。",
            f"GQ等权为同期2024-01~2026-11（34个月）参考；TCN {oos['tcn']['months']}个月。所有数字为研究记录，不构成投资建议。",
        ],
    }
    (rd / "tcn_strategy.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", rd / "tcn_strategy.json", "series", len(dates))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
