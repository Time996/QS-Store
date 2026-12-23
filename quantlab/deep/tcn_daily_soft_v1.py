"""Daily-frequency TCN soft-rebalance backtest.

Rules: each day after close use previous close TCN v2 scores on dynamic high-liq top500.
Target: top30 = 1/30; existing rank 31-60 = 1/60; >60 = 0. Partial move alpha=25%,
no-trade band=1% NAV, daily buy cap=20% NAV, T+1 close execution, cost 7.5/12.5bp.
Validation 2023; OOS 2024-01-02..2026-12-21.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import torch

from ..config import load_settings
from ..utils import now_iso, write_json
from .tcn_strategy_v1 import TCN, STOCK_FEATURES, MKT_FEATURES, SEQ_LEN


ALPHA = 0.25; BAND = 0.01; CAP = 0.20; MIN_TURNOVER = 0.05; N_TOP = 30; N_BUFFER = 60; MAX_W = 1 / N_TOP; BUF_W = 1 / 60


def main() -> int:
    torch.set_grad_enabled(False); torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    s = load_settings(); repo = Path(s["paths"].root); lake = repo / "data_lake"
    outdir = lake / "studies" / "deep_tcn_daily_soft_v1"; outdir.mkdir(parents=True, exist_ok=True)
    v2dir = lake / "studies" / "deep_tcn_strategy_v2"
    panel = lake / "factors" / "fullA_v1" / "factor_panel.parquet"; bars = lake / "curated" / "daily_bars.parquet"
    t0 = time.time(); con = duckdb.connect(); con.execute("SET threads=8"); con.execute("SET memory_limit='10GB'")
    dates = [str(x[0]) for x in con.execute(f"SELECT DISTINCT date FROM read_parquet('{panel}') ORDER BY date").fetchall()]; D = len(dates); dmap = {d: i for i, d in enumerate(dates)}
    codes = [str(x[0]) for x in con.execute(f"SELECT DISTINCT code FROM read_parquet('{panel}') ORDER BY code").fetchall()]; smap = {c: i for i, c in enumerate(codes)}; S = len(codes)
    base = con.execute(f"""
        SELECT p.date, p.code, p.eligible_ic, p.pctChg, p.amount_20, p.industry,
               {', '.join(STOCK_FEATURES[:17])}, p.ret_250 - p.ret_20 AS mom_12_1,
               (CASE WHEN p.ma20_gap>0 THEN 1 ELSE 0 END + CASE WHEN p.ma60_gap>0 THEN 1 ELSE 0 END + CASE WHEN p.ma200_gap>0 THEN 1 ELSE 0 END)::DOUBLE AS trend_align,
               p.vol_20 / NULLIF(p.vol_60,0) AS vol_ratio
        FROM read_parquet('{panel}') p
    """).df()
    base["di"] = base.date.map(dmap); base["si"] = base.code.map(smap)
    A = np.full((D, S, len(STOCK_FEATURES)), np.nan, dtype=np.float32); e = np.zeros((D, S), dtype=np.float32); pct = np.full((D, S), np.nan, dtype=np.float32); amt = np.full((D, S), np.nan, dtype=np.float32)
    di = base.di.to_numpy(); si = base.si.to_numpy(); e[di, si] = base.eligible_ic.to_numpy(); pct[di, si] = base.pctChg.to_numpy(); amt[di, si] = base.amount_20.to_numpy()
    for j, c in enumerate(STOCK_FEATURES[:20]): A[di, si, j] = base[c].to_numpy()
    del base
    bd = con.execute(f"SELECT date, code, open, preclose, pctChg FROM read_parquet('{bars.as_posix()}')").df()
    bd["di"] = bd.date.map(dmap); bd["si"] = bd.code.map(smap); bd = bd.sort_values(["si", "di"]); g = bd.groupby("si", sort=False)
    bd["max_ret_20"] = g["pctChg"].transform(lambda x: x.rolling(20, min_periods=10).max())
    bd["limit_up_20"] = g["pctChg"].transform(lambda x: (x >= 9.5).rolling(20, min_periods=10).mean())
    bd["gap_open_20"] = (bd["open"] / bd["preclose"] - 1).groupby(bd["si"]).transform(lambda x: x.rolling(20, min_periods=10).mean())
    for j, c in enumerate(["max_ret_20", "limit_up_20", "gap_open_20"], start=20): A[bd.di.to_numpy(), bd.si.to_numpy(), j] = bd[c].to_numpy()
    del bd
    print(f"[daily] arrays loaded elapsed={time.time()-t0:.0f}s", flush=True)
    dc = pd.read_csv(lake / "studies" / "bottom_triggers_v1" / "daily_conditions.csv", index_col=0); dc["hs300_ret60"] = dc.close.pct_change(60)
    c2 = sqlite3.connect(str(repo / "data" / "quant.db"))
    px = pd.read_sql_query("SELECT symbol,date,pct_chg FROM prices_daily WHERE symbol IN ('512800','510880','159915') ORDER BY symbol,date", c2); c2.close()
    piv = px.pivot(index="date", columns="symbol", values="pct_chg").sort_index() / 100.0
    defr = piv[["512800", "510880"]].mean(axis=1).add(1).cumprod().pct_change(60); gro = (1 + piv["159915"]).cumprod().pct_change(60); dc["style_spread60"] = defr - gro
    M = np.full((D, len(MKT_FEATURES)), np.nan, dtype=np.float32)
    for j, c in enumerate(MKT_FEATURES): M[:, j] = dc.reindex(dates)[c].to_numpy(dtype=np.float32)
    tr_mask = np.array([d <= "2022-12-31" for d in dates]); mu = np.nanmean(M[tr_mask], axis=0); sd = np.nanstd(M[tr_mask], axis=0); sd[sd == 0] = 1
    M = np.nan_to_num(np.clip((M - mu) / sd, -4, 4), nan=0.0)
    print("[daily] computing all-A ranks ...", flush=True)
    R = np.zeros((D, S, len(STOCK_FEATURES)), dtype=np.float16)
    for d_ in range(D):
        Ad = A[d_]
        for j in range(Ad.shape[1]):
            x = Ad[:, j]; m = np.isfinite(x)
            if m.sum() > 30: R[d_, m, j] = ((pd.Series(x[m]).rank(pct=True).to_numpy() - 0.5) * 2.0).astype(np.float16)
    print(f"[daily] ranks done elapsed={time.time()-t0:.0f}s", flush=True)
    # load models
    models = []
    for sdct in torch.load(v2dir / "tcn_models.pt", map_location="cpu"):
        m = TCN(len(STOCK_FEATURES) + len(MKT_FEATURES), hidden=48, levels=3, drop=0.3).cuda(); m.load_state_dict(sdct); m.eval(); models.append(m)
    # scores for every signal date needed: previous day of each execution day from 2023-01-03..2026-12-21
    ex_start = next(i for i, d in enumerate(dates) if d >= "2023-01-03"); ex_end = D - 1
    sig_indices = list(range(ex_start - 1, ex_end))  # signal date for execution t+1
    sigs = {}
    for k, ti in enumerate(sig_indices):
        elig = np.where((e[ti] > 0) & (np.isfinite(A[ti]).sum(axis=1) >= 12))[0]
        if len(elig) < 80: continue
        top500 = elig[np.argsort(-amt[ti, elig])[:500]]
        Xs = R[ti - SEQ_LEN + 1: ti + 1, top500, :].transpose(1, 2, 0)
        Xm = np.broadcast_to(M[ti - SEQ_LEN + 1: ti + 1, :].T[None, :, :], (len(top500), len(MKT_FEATURES), SEQ_LEN))
        X = torch.tensor(np.concatenate([np.nan_to_num(Xs, nan=0.0).astype(np.float32), Xm], axis=1)).cuda()
        sc = np.mean([m(X).cpu().numpy() for m in models], axis=0)
        sigs[dates[ti]] = {"idx": top500, "sc": sc}
        if (k + 1) % 200 == 0: print(f"[daily] scored {k+1}/{len(sig_indices)} dates elapsed={time.time()-t0:.0f}s", flush=True)
    print(f"[daily] scores ready {len(sigs)} dates elapsed={time.time()-t0:.0f}s", flush=True)
    close_hs = dc.reindex(dates).close.astype(float).to_numpy()
    def simulate(start_date: str, end_date: str):
        si = next(i for i, d in enumerate(dates) if d >= start_date); ei = max(i for i, d in enumerate(dates) if d <= end_date)
        w = {}; nav = 1.0; rows = []; trades = []
        for ti in range(si, ei + 1):
            d = dates[ti]
            # day P&L on weights at previous close
            rp = float(sum(wt * (pct[ti, g] / 100.0) for g, wt in w.items() if np.isfinite(pct[ti, g]))) if w else 0.0
            nav *= (1 + rp)
            # drift weights after today's return
            if w:
                w = {g: wt * (1 + pct[ti, g] / 100.0) / (1 + rp) for g, wt in w.items() if np.isfinite(pct[ti, g])}
            # target from previous close's signal, execute at today's close
            sd = sigs.get(dates[ti - 1]) if ti > 0 else None
            buys = sells = 0.0; cost = 0.0; act = []; target = {}
            if sd is not None:
                idx = sd["idx"]; sc = sd["sc"]; order = np.argsort(-sc)
                rank = {int(idx[j]): r + 1 for r, j in enumerate(order)}
                # existing names: keep if rank<=60 at half target; top30 full target
                for g, wt in w.items():
                    rk = rank.get(int(g), 10 ** 9)
                    if rk <= N_TOP: target[int(g)] = MAX_W
                    elif rk <= N_BUFFER: target[int(g)] = BUF_W
                for j in order[:N_TOP]: target[int(idx[j])] = MAX_W
                tsum = sum(target.values())
                if tsum > 1.0: target = {g: v / tsum for g, v in target.items()}
                delta = {}
                for g in set(w) | set(target):
                    tgt = target.get(g, 0.0); wt = w.get(g, 0.0)
                    if tgt <= 0.0 and wt > 0.0:
                        # full exit for names ranked out (清仓，不留残余小仓)
                        delta[g] = -wt
                    else:
                        dlt = tgt - wt
                        if abs(dlt) < BAND: dlt = 0.0
                        dlt *= ALPHA
                        if dlt != 0.0: delta[g] = dlt
                b = sum(v for v in delta.values() if v > 0); s_ = -sum(v for v in delta.values() if v < 0)
                if b > CAP:
                    k_ = CAP / b; delta = {g: v * k_ for g, v in delta.items()}; b = CAP; s_ *= k_
                # cash / gross exposure constraint: buys cannot exceed cash after sells
                proj_sum = sum(w.values()) + sum(delta.values())
                if proj_sum > 1.0:
                    need = 1.0 - sum(w.values()) - sum(v for v in delta.values() if v < 0)
                    if b > 0 and need >= 0:
                        kk = min(1.0, need / b)
                        delta = {g: (v * kk if v > 0 else v) for g, v in delta.items()}; b *= kk
                    elif need < 0:
                        delta = {g: v for g, v in delta.items() if v < 0}; b = 0.0
                # "不一定调": if desired total two-way turnover is below 5% NAV, do nothing today
                if b + s_ < MIN_TURNOVER:
                    delta = {}; b = 0.0; s_ = 0.0
                if delta:
                    cost = b * 0.00075 + s_ * 0.00125
                    for g, dlt in delta.items():
                        w[g] = w.get(g, 0.0) + dlt
                        if w[g] <= 1e-6: w.pop(g, None)
                        elif dlt > 0: act.append((codes[g], "buy", dlt))
                        else: act.append((codes[g], "sell", -dlt))
                    nav *= (1 - cost)
                    buys, sells = b, s_
                    for c_, side, ww in act: trades.append({"date": d, "symbol": c_, "side": side, "weight": round(ww, 5), "price_ref": round(float(close_hs[ti]), 2)})
            hs_r = close_hs[ti] / close_hs[ti - 1] - 1 if ti > 0 else 0.0
            rows.append({"date": d, "ret": rp, "nav": nav, "turnover": buys + sells, "buys": buys, "sells": sells,
                         "n_buy": sum(1 for c_, s_, _ in act if s_ == "buy"), "n_sell": sum(1 for c_, s_, _ in act if s_ == "sell"),
                         "cost": cost, "hs300": hs_r, "n_hold": len(w), "cash": max(0.0, 1 - sum(w.values()))})
        per = pd.DataFrame(rows); per["net_ret"] = per.nav.pct_change().fillna(per.nav.iloc[0] - 1.0)
        per["excess"] = per.net_ret - per.hs300
        nav = per.nav; bnav = (1 + per.hs300).cumprod()
        yrs = len(per) / 252
        total = float(nav.iloc[-1] - 1); btotal = float(bnav.iloc[-1] - 1)
        vol = float(per.net_ret.std() * np.sqrt(252)); sh = float((per.net_ret.mean() * 252 - 0.015) / vol) if vol else None
        ex = per.excess; ir = float(ex.mean() / ex.std() * np.sqrt(252)) if ex.std() else None
        mdd = float((nav / nav.cummax() - 1).min())
        res = {"start": start_date, "end": end_date, "days": len(per), "total": round(total, 4), "hs300_total": round(btotal, 4),
               "cagr": round(float(nav.iloc[-1] ** (1 / yrs) - 1), 4) if yrs else None, "ann_vol": round(vol, 4),
               "sharpe": round(sh, 2) if sh is not None else None, "mdd": round(mdd, 4),
               "ann_excess": round(float(ex.mean() * 252), 4), "ir": round(ir, 2) if ir is not None else None,
               "t_excess": round(float(ex.mean() / ex.std() * np.sqrt(len(ex))), 2) if ex.std() else None,
               "trade_days": int((per.turnover > 0).sum()), "trade_day_pct": round(float((per.turnover > 0).mean()), 3),
               "avg_daily_two_way_turnover": round(float(per.turnover.mean()), 4), "ann_turnover": round(float(per.turnover.mean() * 252), 1),
               "total_cost": round(float(per.cost.sum()), 4), "avg_holdings": round(float(per.n_hold.mean()), 1),
               "last_holdings": [{"symbol": codes[g], "weight": round(float(wt), 4)} for g, wt in sorted(w.items(), key=lambda x: -x[1])],
               "last_action": {"date": str(per.date.iloc[-1]), "ret": round(float(per.net_ret.iloc[-1]), 5), "n_buy": int(per.n_buy.iloc[-1]),
                               "n_sell": int(per.n_sell.iloc[-1]), "turnover": round(float(per.turnover.iloc[-1]), 4), "cost": round(float(per.cost.iloc[-1]), 5)}}
        return res, per, pd.DataFrame(trades)
    val_res, val_daily, val_trades = simulate("2023-01-03", "2023-12-29")
    oos_res, oos_daily, oos_trades = simulate("2024-01-02", "2026-12-21")
    print("\n[DAILY SOFT VAL 2023]", val_res, flush=True)
    print("[DAILY SOFT OOS 2024-2026]", oos_res, flush=True)
    oos_daily.to_csv(outdir / "oos_daily.csv", index=False, encoding="utf-8-sig"); oos_trades.to_csv(outdir / "oos_trades.csv", index=False, encoding="utf-8-sig")
    val_daily.to_csv(outdir / "val_daily.csv", index=False, encoding="utf-8-sig"); val_trades.to_csv(outdir / "val_trades.csv", index=False, encoding="utf-8-sig")
    rep = {"generated_at": now_iso(), "type": "TCN v2 daily soft rebalance v1",
           "rules": {"score": "TCN v2 3-seed average, dynamic high-liq top500 at signal day", "target": "top30=1/30; existing rank31-60=1/60; >60=0",
                     "alpha": ALPHA, "no_trade_band": BAND, "daily_buy_cap": CAP, "min_total_turnover": MIN_TURNOVER, "buffer": N_BUFFER, "execution": "signal at t-1 close -> execute t close (T+1)", "cost": "buy 7.5bp / sell 12.5bp"},
           "val_2023": val_res, "oos_2024_2026": oos_res,
           "caveats": ["Thresholds fixed a priori (alpha .25/band 1%/cap 20%); not tuned on OOS.", "Same TCN v2 models trained monthly 2020-2022 + 2023 early stopping; daily scores are model inference, not retrained for daily labels.", "Daily soft rebalance is exploratory: no capacity/impact; no limit/suspend execution model; costs 7.5/12.5bp; industry cap not enforced in daily version (target top30 only); use half-weight buffer.",
                        "2023 validation is early-stopping period (model selection), not independent; 2024-2026 OOS read once.", "Not investment advice."]}
    write_json(outdir / "report.json", rep)
    print("saved", outdir, "elapsed", round(time.time() - t0, 0), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
