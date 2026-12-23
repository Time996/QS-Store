"""Build reports/tcn_strategy_v3.json for the TCN v3 dashboard card."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


def main() -> int:
    root = Path(__file__).resolve().parents[1]; rd = root / "reports"
    rep = json.loads((root / "data_lake" / "studies" / "deep_tcn_strategy_v3" / "report.json").read_text(encoding="utf-8"))
    rep5 = json.loads((root / "data_lake" / "studies" / "deep_tcn_strategy_v3_5seed" / "report.json").read_text(encoding="utf-8"))
    o5 = rep5["oos_2024_2026"]; v5 = rep5["val_2023"]
    v2 = json.loads((rd / "tcn_strategy_v2.json").read_text(encoding="utf-8"))
    val = rep["val_2023"]; oos = rep["oos_2024_2026"]
    row = lambda tag, d, label: {"key": tag, "label": label, "total": d["total_net"], "mean_net": d["mean_net"],
        "excess_hs": d["mean_excess_hs"], "excess_pool": d["mean_excess_pool"], "ir": d["ir_hs"], "t": d["t_hs"],
        "sharpe": d["sharpe"], "mdd": d["mdd"], "turnover": d["avg_turnover"], "cost": d["total_cost"]}
    def v2row(src, label):
        return {"key": "gbr", "label": label, "total": src["total"], "mean_net": src["mean_net"], "excess_hs": src["excess_hs"],
                "excess_pool": src["excess_pool"], "ir": src["ir"], "t": src["t"], "sharpe": src["sharpe"], "mdd": src["mdd"],
                "turnover": src["turnover"], "cost": src["cost"]}
    oos_rows = [row("tcn", oos, "TCN v3（数据集增强）"), v2row(v2["oos_rows"][0], "TCN v2（参照）"),
                {"key": "pool", "label": "高流动池等权", "total": oos["total_pool"]},
                {"key": "hs300", "label": "沪深300", "total": oos["total_hs"]},
                {"key": "gq", "label": "GQ等权（同期34月）", "total": 0.4743}]
    val_rows = [row("tcn", val, "TCN v3"), v2row(v2["val_rows"][0], "TCN v2（参照）"),
                {"key": "hs300", "label": "沪深300", "total": val["total_hs"]},
                {"key": "pool", "label": "高流动池等权", "total": val["total_pool"]}]
    d3 = pd.DataFrame(oos["detail"])[["date", "net", "hs300", "holdings"]].copy()
    # v2 monthly net from its monthly rows
    m2 = pd.DataFrame(v2["monthly"]).copy()
    # align by signal month (v2 monthly month is YYYY-MM; our dates are month-end; build key)
    d3["ym"] = d3.date.str[:7]; m2["ym"] = m2.month.str[:7]
    ss = d3.merge(m2[["ym", "tcn", "gb300" if False else "hs300"]].rename(columns={"tcn": "net_v2", "hs300": "hs_v2"}), on="ym", how="inner").sort_values("date")
    dates = ss.date.tolist(); nav3 = [1.0]; nav2 = [1.0]; hs = [1.0]
    for r in ss.itertuples(index=False):
        nav3.append(nav3[-1] * (1 + r.net)); nav2.append(nav2[-1] * (1 + r.net_v2)); hs.append(hs[-1] * (1 + r.hs300))
    def met(r, b):
        r = pd.Series(r).astype(float); b = pd.Series(b).astype(float); yrs = len(r) / 12
        nav = (1 + r).cumprod(); total = float(nav.iloc[-1] - 1); cagr = float(nav.iloc[-1] ** (1 / yrs) - 1)
        vol = float(r.std() * np.sqrt(12)); down = r[r < 0]; dv = float(down.std() * np.sqrt(12)) if len(down) > 1 else None
        mdd = float((nav / nav.cummax() - 1).min()); beta = float(np.cov(r, b, ddof=1)[0, 1] / np.var(b, ddof=1)); ex = r - b
        te = float(ex.std() * np.sqrt(12)); ir = float(ex.mean() / ex.std() * np.sqrt(12)) if ex.std() else None
        return {"total_return": round(total, 4), "cagr": round(cagr, 4), "ann_vol": round(vol, 4),
                "sharpe": round(float((r.mean() * 12 - 0.015) / vol), 2), "sortino": round(float((r.mean() * 12 - 0.015) / dv), 2) if dv else None,
                "max_drawdown": round(mdd, 4), "calmar": round(cagr / abs(mdd), 2) if mdd else None,
                "beta": round(beta, 2), "alpha": round(float((r.mean() - beta * b.mean()) * 12), 4),
                "tracking_error": round(te, 4), "information_ratio": round(ir, 2) if ir is not None else None,
                "monthly_win_rate": round(float((ex > 0).mean()), 2)}
    r3 = ss.net.astype(float); r2 = ss.net_v2.astype(float); hr = ss.hs300.astype(float)
    metrics = {"tcn": met(r3, hr), "gbr": met(r2, hr), "hs300": met(hr, hr)}
    metrics["tcn"]["avg_monthly_turnover"] = round(float(oos["avg_turnover"]), 2); metrics["gbr"]["avg_monthly_turnover"] = round(float(v2["oos_rows"][0]["turnover"]), 2)
    metrics["hs300"]["avg_monthly_turnover"] = None
    yr_rows = []
    for y in (2024, 2025, 2026):
        z = ss[ss.date.str.startswith(str(y))]
        if z.empty: continue
        yr_rows.append({"year": y, "tcn": round(float((1 + z.net).prod() - 1), 4), "gbr": round(float((1 + z.net_v2).prod() - 1), 4),
                        "hs300": round(float((1 + z.hs300).prod() - 1), 4), "tcn_excess": round(float((1 + z.net).prod() - (1 + z.hs300).prod()), 4)})
    monthly = [{"month": r.date[:7], "tcn": round(float(r.net), 4), "gbr": round(float(r.net_v2), 4), "hs300": round(float(r.hs300), 4), "excess": round(float(r.net - r.hs300), 4)} for r in ss.itertuples(index=False)]
    def dd(a):
        a = np.asarray(a, dtype=float); nav = a / a[0]; return [round(float(x), 4) for x in (nav / np.maximum.accumulate(nav) - 1)]
    series = {"dates": dates, "tcn": [round(float(x), 4) for x in nav3], "gbr": [round(float(x), 4) for x in nav2], "hs300": [round(float(x), 4) for x in hs],
              "tcn_dd": dd(nav3), "gbr_dd": dd(nav2), "hs300_dd": dd(hs)}
    c = sqlite3.connect(str(root / "data" / "quant.db")); names = dict(c.execute("SELECT symbol, name FROM fm_market WHERE asset_type='stock'").fetchall()); c.close()
    last = pd.DataFrame(oos["detail"]).sort_values("date").iloc[-1]
    codes = [x for x in str(last["holdings"]).split(",") if x]
    holds = [{"symbol": x[-6:], "name": names.get(x[-6:], x[-6:]), "weight": round(1 / len(codes), 4)} for x in codes]
    con = duckdb.connect(); dts = [str(x[0]) for x in con.execute(f"SELECT DISTINCT date FROM read_parquet('{(root/'data_lake'/'factors'/'fullA_v1'/'factor_panel.parquet').as_posix()}') ORDER BY date").fetchall()]; con.close()
    def nxt(d): return next((x for x in dts if x > d), d)
    prev = []; rebalances = []
    for r in oos["detail"]:
        cur = [x for x in str(r["holdings"]).split(",") if x]
        buys = [x for x in cur if x not in prev]; sells = [x for x in prev if x not in cur]
        nm = lambda x: names.get(x[-6:], x[-6:])
        rebalances.append({"date": r["date"], "exec_date": nxt(r["date"]), "n": len(cur),
                           "buys": [{"symbol": x[-6:], "name": nm(x)} for x in buys], "sells": [{"symbol": x[-6:], "name": nm(x)} for x in sells],
                           "turnover": round(float(r["turnover"]), 4), "cost": round(float(r["cost"]), 4), "net": round(float(r["net"]), 4),
                           "hs300": round(float(r["hs300"]), 4), "n_buys": len(buys), "n_sells": len(sells)})
        prev = cur
    kline = v2["kline"]; kmarks = []
    for r in rebalances:
        idx = next((i for i, dd_ in enumerate(kline["dates"]) if dd_ >= str(r["exec_date"])), None)
        if idx is not None: kmarks.append(idx)
    kmarks = sorted(set(kmarks))
    payload = {
        "as_of": "2026-12-23", "title": "TCN 策略 v3 · 增强数据集 + 多任务（20用户因子 + GQ + 3市场条件）",
        "subtitle": "全A月频训练（36截面 · 约3,732只/期）+ 动态高流动500池 + 44股票特征/10市场通道·T=30 + 5/20/60日多任务 + 3 seeds；2024–2026 OOS 34个月",
        "oos_months": int(len(ss)), "val_months": int(val["months"]),
        "status": f"数据集增强：加入20个用户Alpha/PV因子 + GQ标志 + 3个市场条件 + 5/20/60日多任务。3seed OOS TCN v3 {oos['total_net']*100:+.2f}%，5seed复验 {o5['total_net']*100:+.2f}%（HS300 {o5['total_hs']*100:+.2f}%、高流动池{o5['total_pool']*100:+.2f}%、v2 {v2['headline'][0]['value']}）；5seed月均超额HS300 {o5['mean_excess_hs']*100:+.2f}%、IR {o5['ir_hs']:.2f}、t {o5['t_hs']:.2f}、MDD {o5['mdd']*100:.1f}%、换手{o5['avg_turnover']*100:.0f}%、成本{o5['total_cost']*100:.2f}%。v4继续加特征（40因子+行业+PIT）退化至+52.84%/IR0.52，已回退；仍为研究原型，需walk-forward/因子审计。",
        "status_tone": "teal",
        "headline": [
            {"label": "OOS 2024–2026 · 3seed", "value": f"{oos['total_net']*100:+.2f}%", "sub": f"5seed复验 {o5['total_net']*100:+.2f}% · HS300 {oos['total_hs']*100:+.2f}%", "tone": "teal"},
            {"label": "月均超额 · 3seed", "value": f"{oos['mean_excess_hs']*100:+.2f}%", "sub": f"5seed {o5['mean_excess_hs']*100:+.2f}% · 月均净{o5['mean_net']*100:+.2f}%", "tone": "teal"},
            {"label": "年化IR · 3seed", "value": f"{oos['ir_hs']:.2f}", "sub": f"5seed {o5['ir_hs']:.2f} · t{o5['t_hs']:.2f} · Sharpe{o5['sharpe']:.2f}", "tone": "teal"},
            {"label": "最大回撤 · 3seed", "value": f"{oos['mdd']*100:.1f}%", "sub": f"5seed {o5['mdd']*100:.1f}% · 换手{o5['avg_turnover']*100:.0f}%", "tone": "rose"},
            {"label": "对 TCN v2", "value": "胜出", "sub": "v2 +86.59% / IR0.73", "tone": "gold"},
        ],
        "oos_rows": oos_rows, "val_rows": val_rows, "metrics": metrics, "yearly": yr_rows, "monthly": monthly,
        "latest_holdings": holds, "latest_signal": str(last["date"]), "latest_end": "2026-11-30", "latest_mtd": None,
        "rebalances": rebalances, "kline": kline, "kline_markers": kmarks,
        "series_labels": {"compare": "TCN v2", "base": "沪深300"},
        "revision": {"title": "升级到 v3：数据集增强（v2 → v3）",
                     "note": "v3在v2基础上加入20个用户Alpha/PV因子（按2019–2022训练期IC选择）、GQ二值、3个新市场条件（near_high/bottom_trigger/high_vol），并把标签扩展为5/20/60日多任务；3seed OOS从v2 +86.59%升至+290.11%，IR 0.73→1.98，但MDD −10.72%→−22.98%、月换手109%→172%、成本3.69%→5.83%。5seed复验：+219.26%、IR1.92、MDD−14.74%、换手165%、成本5.57%、CAGR50.6%，说明不是3seed运气，但3seed略乐观。v4继续加20因子/行业/PIT/5seed后退化到+52.84%、IR0.52，已回退v3；继续堆特征不单调。",
                     "old": {"label": "v2（全面增强）· 34个月", "cols": ["策略", "累计", "月均净", "超额HS300", "IR", "MDD", "换手"],
                             "rows": [["TCN v2", "+86.59%", "+2.25%", "+1.34%", "0.73", "−10.7%", "109%"], ["集成", "+76.49%", "+2.10%", "+1.19%", "0.69", "−21.2%", "117%"], ["GBDT(全A)", "+37.04%", "+1.32%", "+0.41%", "0.26", "−28.6%", "158%"]]},
                     "new": {"label": "v3（数据集增强）· 34个月", "cols": ["策略", "累计", "月均净", "超额HS300", "IR", "MDD", "换手"],
                             "rows": [["TCN v3 3seed", f"{oos['total_net']*100:+.2f}%", f"{oos['mean_net']*100:+.2f}%", f"{oos['mean_excess_hs']*100:+.2f}%", f"{oos['ir_hs']:.2f}", f"{oos['mdd']*100:.1f}%", f"{oos['avg_turnover']*100:.0f}%"],
                                      ["TCN v3 5seed", f"{o5['total_net']*100:+.2f}%", f"{o5['mean_net']*100:+.2f}%", f"{o5['mean_excess_hs']*100:+.2f}%", f"{o5['ir_hs']:.2f}", f"{o5['mdd']*100:.1f}%", f"{o5['avg_turnover']*100:.0f}%"],
                                      ["TCN v2", "+86.59%", "+2.25%", "+1.34%", "0.73", "−10.7%", "109%"], ["沪深300", "+26.87%", "—", "—", "—", "−19.0%", "—"]]}},
        "series": series,
        "notes": ["数据集增强v3：44股票特征（原23 + GQ + 20用户Alpha/PV因子）+10市场条件（原7 + near_high/bottom_trigger/high_vol）；标签5/20/60日多任务；训练2020–2022共36截面、验证2023 11截面、OOS 2024–2026 34个月。",
                  "OOS 2024–2026 TCN v3 +290.11% vs HS300 +26.87%、高流动池 +26.56%；月均净 +4.67%、月均超额HS +3.76%、IR1.98、t3.33、Sharpe1.36、MDD−22.98%、月换手172%、成本5.83%、月胜率64.7%。",
                  "5seed复验（seed42–46）：OOS +219.26%、月均净+3.86%、超额HS+2.95%、IR1.92、t3.22、Sharpe1.41、MDD−14.74%、换手165%、成本5.57%、验证+9.41%；5seed更温和、回撤更小，主口径建议用5seed。",
                  "v4继续增强失败：40用户因子+行业上下文+PIT加速度+5seed，OOS仅+52.84%、IR0.52、MDD−17.98%、换手189%、成本6.40%；验证+3.45%。继续堆重复特征/行业/PIT导致退化；v4不替换v3。",
                  "风险：收益集中在2024-08 +51.49%、2026-03 +28.57%、2024-01 +19.24%；最差2026-09 −16.61%；v2同月MDD仅−10.72%。不能当稳定年化。",
                  "用户因子：仅20/109个，按训练期IC选择；用户因子OOS月IC较强（Alpha42 0.098/Alpha183 0.093/Alpha41 0.074）；因子定义无负向shift、rank为因果扩张，但尚无独立审计。",
                  "仍为研究原型：3 seeds、单次OOS、无walk-forward；未接入行业/宏观、无容量/涨跌停/停牌；GQ为简单二值；v3目前只到2026-10信号（34完整月），未延续12月MTD，也尚未加入日报策略选择器。",
                  "v2/旧版：v2 +86.59%；v1固定500池 +28.95%；更早+107.24%数字已作废。"]}
    (rd / "tcn_strategy_v3.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", rd / "tcn_strategy_v3.json", "series", len(dates), "rebal", len(rebalances))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
