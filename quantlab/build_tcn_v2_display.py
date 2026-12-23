"""Build reports/tcn_strategy_v2.json for the TCN v2 card."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


def main() -> int:
    root = Path(__file__).resolve().parents[1]; rd = root / "reports"
    study = root / "data_lake" / "studies" / "deep_tcn_strategy_v2"
    rep = json.loads((study / "report.json").read_text(encoding="utf-8"))
    val = rep["val_2023"]; oos = rep["oos_2024_2026"]
    ext = rep.get("oos_extended", {}); mtd = ext.get("latest_detail", {}) or {}
    def row(tag, d, label):
        return {"key": tag, "label": label, "total": d["total_net"], "mean_net": d["mean_net"],
                "excess_hs": d["mean_excess_hs"], "excess_pool": d["mean_excess_pool"],
                "ir": d["ir_hs"], "t": d["t_hs"], "sharpe": d["sharpe"], "mdd": d["mdd"],
                "turnover": d["avg_turnover"], "cost": d["total_cost"]}
    oos_rows = [row("tcn", oos["tcn"], "TCN v2"), row("ens", oos["ens"], "TCN+GBDT集成"),
                row("gbr", oos["gbr"], "GBDT(全A训练)"), row("base", oos["base"], "base rank"),
                {"key": "pool", "label": "高流动池等权", "total": oos["tcn"]["total_pool"]},
                {"key": "hs300", "label": "沪深300", "total": oos["tcn"]["total_hs"]},
                {"key": "gq", "label": "GQ等权（同期34月）", "total": 0.4743},
                {"key": "v1gbr", "label": "v1 GBDT（固定500池）", "total": 0.7541},
                {"key": "v1tcn", "label": "v1 TCN（固定500池）", "total": 0.2895}]
    val_rows = [row("tcn", val["tcn"], "TCN v2"), row("ens", val["ens"], "TCN+GBDT集成"),
                row("gbr", val["gbr"], "GBDT(全A)"), row("base", val["base"], "base rank"),
                {"key": "hs300", "label": "沪深300", "total": val["tcn"]["total_hs"]},
                {"key": "pool", "label": "高流动池等权", "total": val["tcn"]["total_pool"]}]
    # series: TCN, GBDT, HS300 (v2)
    dt = pd.DataFrame(oos["tcn"]["detail"])[["date", "net", "hs300"]].copy()
    dg = pd.DataFrame(oos["gbr"]["detail"])[["date", "net"]].rename(columns={"net": "net_gbr"})
    ss = dt.merge(dg, on="date", how="inner").sort_values("date")
    dates = ss.date.tolist(); tcn = [1.0]; gbr = [1.0]; hs = [1.0]
    for r in ss.itertuples(index=False):
        tcn.append(tcn[-1] * (1 + r.net)); gbr.append(gbr[-1] * (1 + r.net_gbr)); hs.append(hs[-1] * (1 + r.hs300))
    def met(r, b):
        r = pd.Series(r).astype(float); b = pd.Series(b).astype(float); n = len(r); yrs = n / 12
        nav = (1 + r).cumprod(); total = float(nav.iloc[-1] - 1); cagr = float(nav.iloc[-1] ** (1 / yrs) - 1)
        vol = float(r.std() * np.sqrt(12)); down = r[r < 0]; dv = float(down.std() * np.sqrt(12)) if len(down) > 1 else None
        mdd = float((nav / nav.cummax() - 1).min()); beta = float(np.cov(r, b, ddof=1)[0, 1] / np.var(b, ddof=1))
        ex = r - b; te = float(ex.std() * np.sqrt(12)); ir = float(ex.mean() / ex.std() * np.sqrt(12)) if ex.std() else None
        return {"total_return": round(total, 4), "cagr": round(cagr, 4), "ann_vol": round(vol, 4),
                "sharpe": round(float((r.mean() * 12 - 0.015) / vol), 2), "sortino": round(float((r.mean() * 12 - 0.015) / dv), 2) if dv else None,
                "max_drawdown": round(mdd, 4), "calmar": round(cagr / abs(mdd), 2) if mdd else None,
                "beta": round(beta, 2), "alpha": round(float((r.mean() - beta * b.mean()) * 12), 4),
                "tracking_error": round(te, 4), "information_ratio": round(ir, 2) if ir is not None else None,
                "monthly_win_rate": round(float((ex > 0).mean()), 2)}
    tcnr = ss.net.astype(float); gbrr = ss.net_gbr.astype(float); hsr = ss.hs300.astype(float)
    metrics = {"tcn": met(tcnr, hsr), "gbr": met(gbrr, hsr), "hs300": met(hsr, hsr)}
    metrics["tcn"]["avg_monthly_turnover"] = round(float(oos["tcn"]["avg_turnover"]), 2)
    metrics["gbr"]["avg_monthly_turnover"] = round(float(oos["gbr"]["avg_turnover"]), 2)
    metrics["hs300"]["avg_monthly_turnover"] = None
    yr_rows = []
    for y in [2024, 2025, 2026]:
        z = ss[ss.date.str.startswith(str(y))]
        if z.empty: continue
        yr_rows.append({"year": y, "tcn": round(float((1 + z.net).prod() - 1), 4), "gbr": round(float((1 + z.net_gbr).prod() - 1), 4),
                        "hs300": round(float((1 + z.hs300).prod() - 1), 4),
                        "tcn_excess": round(float((1 + z.net).prod() - (1 + z.hs300).prod()), 4)})
    monthly = [{"month": r.date[:7], "tcn": round(float(r.net), 4), "gbr": round(float(r.net_gbr), 4),
                "hs300": round(float(r.hs300), 4), "excess": round(float(r.net - r.hs300), 4)} for r in ss.itertuples(index=False)]
    def dd(a):
        a = np.asarray(a, dtype=float); nav = a / a[0]; return [round(float(x), 4) for x in (nav / np.maximum.accumulate(nav) - 1)]
    series = {"dates": dates, "tcn": [round(float(x), 4) for x in tcn], "gbr": [round(float(x), 4) for x in gbr],
              "hs300": [round(float(x), 4) for x in hs], "tcn_dd": dd(tcn), "gbr_dd": dd(gbr), "hs300_dd": dd(hs)}
    latest_mtd = None
    if mtd:
        latest_mtd = {"signal": str(mtd.get("date", "")), "exec": str(mtd.get("exec_date", "")), "end": str(mtd.get("end_date", ext.get("latest_end_date", ""))),
                      "net": round(float(mtd.get("net", 0)), 4), "hs300": round(float(mtd.get("hs300", 0)), 4),
                      "pool": round(float(mtd.get("pool_ew", 0)), 4),
                      "excess_hs": round(float(mtd.get("net", 0) - mtd.get("hs300", 0)), 4),
                      "excess_pool": round(float(mtd.get("net", 0) - mtd.get("pool_ew", 0)), 4),
                      "turnover": round(float(mtd.get("turnover", 0)), 4)}
        series["dates"].append(str(ext.get("latest_end_date", "")))
        series["tcn"].append(round(tcn[-1] * (1 + float(mtd.get("net", 0))), 4))
        series["hs300"].append(round(hs[-1] * (1 + float(mtd.get("hs300", 0))), 4))
    ext_total = ext.get("total_net", oos["tcn"]["total_net"]); ext_hs = ext.get("total_hs", oos["tcn"]["total_hs"])
    ext_pool = ext.get("total_pool", oos["tcn"]["total_pool"]); ext_ex = ext.get("mean_excess_hs", oos["tcn"]["mean_excess_hs"])
    ext_ir = ext.get("ir_hs", oos["tcn"]["ir_hs"]); ext_mdd = ext.get("mdd", oos["tcn"]["mdd"])
    c = sqlite3.connect(str(root / "data" / "quant.db")); names = dict(c.execute("SELECT symbol, name FROM fm_market WHERE asset_type='stock'").fetchall()); c.close()
    last = pd.DataFrame(oos["tcn"]["detail"]).sort_values("date").iloc[-1]
    latest_row = mtd if mtd else last.to_dict()
    codes = [x for x in str(latest_row.get("holdings", "")).split(",") if x]
    holds = [{"symbol": x[-6:], "name": names.get(x[-6:], x[-6:]), "weight": round(1 / len(codes), 4)} for x in codes]
    con = duckdb.connect(); dts = [str(x[0]) for x in con.execute(f"SELECT DISTINCT date FROM read_parquet('{(root/'data_lake'/'factors'/'fullA_v1'/'factor_panel.parquet').as_posix()}') ORDER BY date").fetchall()]; con.close()
    def nxt(d): return next((x for x in dts if x > d), d)
    tdetail = {str(r["date"]): r for r in oos["tcn"]["detail"]}; prev = []; rebalances = []
    for r in ss.itertuples(index=False):
        td = tdetail.get(str(r.date), {}); cur = [x for x in str(td.get("holdings", "")).split(",") if x]
        buys = [x for x in cur if x not in prev]; sells = [x for x in prev if x not in cur]
        nm = lambda x: names.get(x[-6:], x[-6:])
        rebalances.append({"date": str(r.date), "exec_date": nxt(str(r.date)), "n": len(cur),
                           "buys": [{"symbol": x[-6:], "name": nm(x)} for x in buys],
                           "sells": [{"symbol": x[-6:], "name": nm(x)} for x in sells],
                           "turnover": round(float(td.get("turnover", 0)), 4), "cost": round(float(td.get("cost", 0)), 4),
                           "net": round(float(r.net), 4), "hs300": round(float(r.hs300), 4),
                           "n_buys": len(buys), "n_sells": len(sells)})
        prev = cur
    if mtd:
        cur = [x for x in str(mtd.get("holdings", "")).split(",") if x]
        buys = [x for x in cur if x not in prev]; sells = [x for x in prev if x not in cur]
        nm = lambda x: names.get(x[-6:], x[-6:])
        rebalances.append({"date": str(mtd["date"]), "exec_date": str(mtd.get("exec_date", nxt(str(mtd["date"])))), "n": len(cur),
                           "buys": [{"symbol": x[-6:], "name": nm(x)} for x in buys],
                           "sells": [{"symbol": x[-6:], "name": nm(x)} for x in sells],
                           "turnover": round(float(mtd.get("turnover", 0)), 4), "cost": round(float(mtd.get("cost", 0)), 4),
                           "net": round(float(mtd.get("net", 0)), 4), "hs300": round(float(mtd.get("hs300", 0)), 4),
                           "n_buys": len(buys), "n_sells": len(sells), "partial": True})
    # weekly HS300 K-line (2024-01-01 -> latest full-A trading day) for the TCN v2 card
    c = sqlite3.connect(str(root / "data" / "quant.db"))
    kx = pd.read_sql_query("SELECT date, open, high, low, close, volume FROM index_daily WHERE index_code='000300' ORDER BY date", c); c.close()
    kx["date"] = pd.to_datetime(kx["date"]); kx["_week"] = kx["date"].dt.to_period("W-FRI")
    kx = kx.groupby("_week").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                                  close=("close", "last"), volume=("volume", "sum"), date=("date", "last")).set_index("date")
    for w in (5, 10, 20, 30):
        kx[f"ma{w}"] = kx["close"].rolling(w).mean()
    kx = kx[kx.index >= "2024-01-01"]
    kline = {"dates": [d.strftime("%Y-%m-%d") for d in kx.index],
             "open": [round(float(x), 2) for x in kx.open], "high": [round(float(x), 2) for x in kx.high],
             "low": [round(float(x), 2) for x in kx.low], "close": [round(float(x), 2) for x in kx.close],
             "volume": [round(float(x), 0) for x in kx.volume],
             "ma5": [None if pd.isna(x) else round(float(x), 2) for x in kx.ma5],
             "ma10": [None if pd.isna(x) else round(float(x), 2) for x in kx.ma10],
             "ma20": [None if pd.isna(x) else round(float(x), 2) for x in kx.ma20],
             "ma30": [None if pd.isna(x) else round(float(x), 2) for x in kx.ma30]}
    kmarks = []
    for r in rebalances:
        idx = next((i for i, dd in enumerate(kline["dates"]) if dd >= str(r["exec_date"])), None)
        if idx is not None: kmarks.append(idx)
    kmarks = sorted(set(kmarks))
    payload = {
        "as_of": "2026-12-23", "title": "TCN 策略 v2 · 全面增强（全A训练 + 动态高流动池 + 3 seeds）",
        "subtitle": "全A可投月频训练（约3,721只/期·35截面）+ 动态高流动500池 + 23因子rank/7市场通道·T=30 + 3 seeds TCN(hidden48,3块) + GBDT基线 + 50/50 rank集成；2024–2026 OOS 34个月",
        "oos_months": int(len(ss)), "val_months": int(val["tcn"]["months"]),
        "status": f"全面增强：已延续到最新全A交易日 {ext.get('latest_end_date','2026-12-21')}（含12月MTD）。扩展示OOS TCN v2 {ext_total*100:+.2f}%（HS300 {ext_hs*100:+.2f}%、高流动池{ext_pool*100:+.2f}%、v1 TCN +28.95%、v1 GBDT +75.41%）；月均超额HS300 {ext_ex*100:+.2f}%、IR {ext_ir:.2f}、MDD {ext_mdd*100:.1f}%；12月MTD {mtd.get('net',0)*100:+.2f}% vs HS300 {mtd.get('hs300',0)*100:+.2f}%。仍为研究原型，未上线。",
        "status_tone": "teal",
        "headline": [
            {"label": "OOS 至12-21 累计", "value": f"{ext_total*100:+.2f}%", "sub": f"HS300 {ext_hs*100:+.2f}% · 高流动池 {ext_pool*100:+.2f}% · 34完整月+12月MTD", "tone": "teal"},
            {"label": "月均超额（vs HS300）", "value": f"{ext_ex*100:+.2f}%", "sub": f"含12月MTD；34完整月 {oos['tcn']['mean_excess_hs']*100:+.2f}%", "tone": "teal"},
            {"label": "年化IR（vs HS300）", "value": f"{ext_ir:.2f}", "sub": f"完整34月 t={oos['tcn']['t_hs']:.2f} · Sharpe {metrics['tcn']['sharpe']:.2f}", "tone": "teal"},
            {"label": "最大回撤", "value": f"{ext_mdd*100:.1f}%", "sub": f"v1 TCN −26.6% · v1 GBDT −12.5%", "tone": "rose"},
            {"label": "对v1 GBDT", "value": "胜出", "sub": f"v1 GBDT +75.41% / IR0.73", "tone": "gold"},
        ],
        "oos_rows": oos_rows, "val_rows": val_rows, "metrics": metrics, "yearly": yr_rows, "monthly": monthly,
        "latest_holdings": holds, "latest_signal": str(latest_row.get("date", last.date)), "latest_end": str(ext.get("latest_end_date", "")), "latest_mtd": latest_mtd, "rebalances": rebalances,
        "kline": kline, "kline_markers": kmarks,
        "revision": {"note": "v1为固定500池、2 seeds、旧回测（修正后+28.95%/IR0.00/MDD−26.6%/换手170%）。v2升级为全A训练、动态高流500池、3 seeds TCN；v1→v2 OOS +28.95%→+86.59%。更早的+107.24%表因2019行业全缺失致只买~16只、选池并列无tie-break，已作废。",
                     "old": {"label": "v1（固定500池）· 34个月", "cols": ["策略", "累计", "月均净", "超额HS300", "IR", "MDD", "换手"],
                             "rows": [["TCN", "+28.95%", "+0.91%", "−0.01%", "0.00", "−26.6%", "170%"], ["GBDT", "+75.41%", "+1.85%", "+0.93%", "0.73", "−12.5%", "86%"], ["base", "+28.86%", "+0.88%", "−0.04%", "−0.02", "−15.3%", "110%"]]},
                     "new": {"label": "v2（全面增强）· 34个月", "cols": ["策略", "累计", "月均净", "超额HS300", "IR", "MDD", "换手"],
                             "rows": [["TCN v2", f"{oos['tcn']['total_net']*100:+.2f}%", f"{oos['tcn']['mean_net']*100:+.2f}%", f"{oos['tcn']['mean_excess_hs']*100:+.2f}%", f"{oos['tcn']['ir_hs']:.2f}", f"{oos['tcn']['mdd']*100:.1f}%", f"{oos['tcn']['avg_turnover']*100:.0f}%"], ["集成", "+76.49%", "+2.10%", "+1.19%", "0.69", "−21.2%", "117%"], ["GBDT(全A)", "+37.04%", "+1.32%", "+0.41%", "0.26", "−28.6%", "158%"]]}},
        "series": series,
        "notes": [f"已延续到最新全A交易日 {ext.get('latest_end_date','2026-12-21')}：2026-11-30信号→12/1执行，12月MTD {mtd.get('net',0)*100:+.2f}% vs HS300 {mtd.get('hs300',0)*100:+.2f}%/池 {mtd.get('pool_ew',0)*100:+.2f}%；扩展示OOS 35期（34完整月+1MTD）累计 {ext_total*100:+.2f}%。全A日线最新12-21；12-22仅有核心/254候选数据，不纳入全A模型。",
                  "全A可投池月频训练（35个训练截面，约3,721只/期）→ 动态高流动500池（每信号按amount_20重选）→ top30；buffer45、行业≤30%、等权、T+1、成本7.5/12.5bp。",
                  "升级：v1固定500池→v2全A训练；2 seeds→3 seeds；hidden32/2块→hidden48/3块；加入GBDT基线与50/50 rank集成（集成OOS+76.49%，不如TCN单独）。",
                  "2023验证TCN绝对收益−10.62%（超额HS+0.96%/月、IR1.19），不是每年赚钱；v2 OOS 34个月只读一次，无调参。",
                  "限制：全A训练→高流动池有分布漂移；月频训练仅35截面；行业为最新静态；训练损失未计成本；未模拟涨跌停/停牌/容量；3 seeds；v1旧的数字不可混用。",
                  "v1/旧版说明：更早+107.24%表因行业缺失、选池并列已作废；v1修正后固定500池TCN +28.95%、GBDT +75.41%；v2在全A训练+动态池下TCN +86.59%。"]}
    (rd / "tcn_strategy_v2.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", rd / "tcn_strategy_v2.json", "series", len(dates), "rebal", len(rebalances))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
