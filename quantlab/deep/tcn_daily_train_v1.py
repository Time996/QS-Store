"""D-TCN v1: daily-sampled training for full-A TCN (5d primary label).

Answers "日频训练": sample every trading day (2020-2022, ~730 dates), not month-end;
labels 1d / 5d / 20d, primary 5d. Evaluate:
  - monthly rebalance (same 34m as v3, direct comparison)
  - weekly rebalance (every 5 trading days, 5d label)
  - daily weak rebalance (25% partial / no-trade band / min turnover 5% / daily buy cap 20%)
"""
from __future__ import annotations

import json
import pickle
import sqlite3
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr

from ..config import load_settings
from ..utils import now_iso, write_json
from .tcn_strategy_v1 import CausalBlock, STOCK_FEATURES, MKT_FEATURES, SEQ_LEN


USER_SEL = ["Alpha42", "Alpha41", "Alpha48", "Alpha26", "Alpha52", "Alpha20", "Alpha14", "Alpha54", "Alpha183", "Alpha29",
            "Alpha27", "Alpha21", "PV_volume_change_5", "PV_high_close_pressure_6", "PV_price_position_9",
            "PV_abnormal_volume_20", "PV_ma_bias_24", "PV_true_range_mean_6", "PV_obv_6", "Alpha24"]
EXTRA_MKT = ["near_high", "bottom_trigger", "high_vol"]
ALL_MKT = MKT_FEATURES + EXTRA_MKT
ALL_STOCK = STOCK_FEATURES + ["gq_flag"] + USER_SEL
SEEDS = (42, 43)
EPOCHS = 10
BATCH_STOCKS = 900
ALPHA = 0.25; BAND = 0.01; CAP = 0.20; MIN_TO = 0.05; N_TOP = 30; N_BUF = 60


class TCNMulti(nn.Module):
    def __init__(self, nf, hidden=48, levels=3, drop=0.3):
        super().__init__(); self.inp = nn.Conv1d(nf, hidden, 1)
        self.blocks = nn.ModuleList([CausalBlock(hidden, hidden, 3, 2 ** i, drop) for i in range(levels)])
        self.head = nn.Linear(hidden, 3)
    def forward(self, x):
        h = self.inp(x)
        for b in self.blocks: h = b(h)
        return self.head(h[:, :, -1])


def main() -> int:
    t0 = time.time(); torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    s = load_settings(); repo = Path(s["paths"].root); lake = repo / "data_lake"; out = lake / "studies" / "deep_tcn_daily_train_v1"; out.mkdir(parents=True, exist_ok=True)
    panel = lake / "factors" / "fullA_v1" / "factor_panel.parquet"; bars = lake / "curated" / "daily_bars.parquet"
    uparts = (lake / "factors" / "user_alpha_v1" / "parts" / "*.parquet").as_posix()
    con = duckdb.connect(); con.execute("SET threads=8"); con.execute("SET memory_limit='10GB'")
    dates = [str(x[0]) for x in con.execute(f"SELECT DISTINCT date FROM read_parquet('{panel}') ORDER BY date").fetchall()]; D = len(dates); dmap = {d: i for i, d in enumerate(dates)}
    codes = [str(x[0]) for x in con.execute(f"SELECT DISTINCT code FROM read_parquet('{panel}') ORDER BY code").fetchall()]; S = len(codes)
    base = con.execute(f"""
        SELECT p.date, p.code, p.eligible_ic, p.pctChg, p.amount_20, p.industry,
               {', '.join(STOCK_FEATURES[:17])}, p.ret_250 - p.ret_20 AS mom_12_1,
               (CASE WHEN p.ma20_gap>0 THEN 1 ELSE 0 END + CASE WHEN p.ma60_gap>0 THEN 1 ELSE 0 END + CASE WHEN p.ma200_gap>0 THEN 1 ELSE 0 END)::DOUBLE AS trend_align,
               p.vol_20 / NULLIF(p.vol_60,0) AS vol_ratio
        FROM read_parquet('{panel}') p
    """).df()
    base["di"] = base.date.map(dmap); base["si"] = base.code.map({c: i for i, c in enumerate(codes)})
    nstock = len(ALL_STOCK); A = np.full((D, S, nstock), np.nan, dtype=np.float32); e = np.zeros((D, S), dtype=np.float32); pct = np.full((D, S), np.nan, dtype=np.float32); amt = np.full((D, S), np.nan, dtype=np.float32)
    di = base.di.to_numpy(); si = base.si.to_numpy(); e[di, si] = base.eligible_ic.to_numpy(); pct[di, si] = base.pctChg.to_numpy(); amt[di, si] = base.amount_20.to_numpy()
    for j, c in enumerate(STOCK_FEATURES[:20]): A[di, si, j] = base[c].to_numpy()
    A[di, si, 23] = ((base.revenue_yoy >= 15) & (base.net_profit_yoy >= 20) & (base.roe_ttm >= 15) & (base.gross_margin >= 20)).astype(np.float32).to_numpy()
    ind_stock = np.array(["未分类"] * S, dtype=object)
    for c, ind in base[["code", "industry"]].drop_duplicates("code", keep="last").itertuples(index=False): ind_stock[int(base.si[base.code == c].iloc[0]) if False else codes.index(c)] = str(ind) if pd.notna(ind) else "未分类"
    del base
    uf = con.execute(f"SELECT date, code, {', '.join(USER_SEL)} FROM read_parquet('{uparts}')").df()
    uf["di"] = uf.date.map(dmap); uf["si"] = uf.code.map({c: i for i, c in enumerate(codes)}); du = uf.di.to_numpy(); su = uf.si.to_numpy(); vu = np.isfinite(du) & np.isfinite(su) & (du >= 0) & (su >= 0)
    for j, c in enumerate(USER_SEL, start=24): A[du[vu].astype(int), su[vu].astype(int), j] = uf[c].to_numpy()[vu]
    del uf
    bd = con.execute(f"SELECT date, code, open, preclose, pctChg FROM read_parquet('{bars.as_posix()}')").df()
    bd["di"] = bd.date.map(dmap); bd["si"] = bd.code.map({c: i for i, c in enumerate(codes)}); bd = bd.sort_values(["si", "di"]); g = bd.groupby("si", sort=False)
    bd["max_ret_20"] = g["pctChg"].transform(lambda x: x.rolling(20, min_periods=10).max()); bd["limit_up_20"] = g["pctChg"].transform(lambda x: (x >= 9.5).rolling(20, min_periods=10).mean()); bd["gap_open_20"] = (bd["open"] / bd["preclose"] - 1).groupby(bd["si"]).transform(lambda x: x.rolling(20, min_periods=10).mean())
    for j, c in enumerate(["max_ret_20", "limit_up_20", "gap_open_20"], start=20): A[bd.di.to_numpy(), bd.si.to_numpy(), j] = bd[c].to_numpy()
    del bd
    dc = pd.read_csv(lake / "studies" / "bottom_triggers_v1" / "daily_conditions.csv", index_col=0); dc["hs300_ret60"] = dc.close.pct_change(60)
    c2 = sqlite3.connect(str(repo / "data" / "quant.db")); px = pd.read_sql_query("SELECT symbol,date,pct_chg FROM prices_daily WHERE symbol IN ('512800','510880','159915') ORDER BY symbol,date", c2); c2.close()
    piv = px.pivot(index="date", columns="symbol", values="pct_chg").sort_index() / 100.0; defr = piv[["512800", "510880"]].mean(axis=1).add(1).cumprod().pct_change(60); gro = (1 + piv["159915"]).cumprod().pct_change(60); dc["style_spread60"] = defr - gro
    dc["near_high"] = (dc.dd252 > -0.02).astype(float); dc["bottom_trigger"] = ((dc.dd252 <= -0.20) & (dc.breadth20 <= 0.20) & (dc.amt_z >= 0.5)).astype(float); dc["vol20"] = dc.close.pct_change().rolling(20).std() * np.sqrt(252); dc["high_vol"] = (dc.vol20 > dc.vol20.rolling(252).median()).astype(float)
    M = np.full((D, len(ALL_MKT)), np.nan, dtype=np.float32)
    for j, c in enumerate(ALL_MKT): M[:, j] = dc.reindex(dates)[c].to_numpy(dtype=np.float32)
    trmask = np.array([d <= "2022-12-31" for d in dates]); mu = np.nanmean(M[trmask], axis=0); sd = np.nanstd(M[trmask], axis=0); sd[sd == 0] = 1; M = np.nan_to_num(np.clip((M - mu) / sd, -4, 4), nan=0.0)
    print(f"[dcn] data loaded; computing {nstock} stock ranks", flush=True)
    R = np.zeros((D, S, nstock), dtype=np.float16)
    for d_ in range(D):
        Ad = A[d_]
        for j in range(nstock):
            x = Ad[:, j]; m = np.isfinite(x)
            if m.sum() > 30: R[d_, m, j] = ((pd.Series(x[m]).rank(pct=True).to_numpy() - 0.5) * 2.0).astype(np.float16)
    print(f"[dcn] ranks done elapsed={time.time()-t0:.0f}s", flush=True)
    month_ends = pd.Series(dates, index=pd.to_datetime(dates)).groupby(pd.to_datetime(dates).to_period("M")).max().tolist()
    train_days = [d for d in dates if "2020-01-01" <= d <= "2022-12-31"]
    val_m = [d for d in month_ends if "2023-01-01" <= d <= "2023-12-31" and dmap[d] + 21 < D and dates[dmap[d] + 21] <= "2023-12-31"]
    oos_m = [d for d in month_ends if "2024-01-01" <= d <= "2026-11-30" and dmap[d] + 21 < D]
    def labels(ti, h):
        seg = pct[ti + 2: ti + 2 + h, :]; ok = np.isfinite(seg).sum(axis=0) >= max(3, h - 2); lab = np.prod(1 + np.nan_to_num(seg, nan=0.0) / 100.0, axis=0) - 1.0
        return lab, ok
    def day_item(ti, need20=False):
        valid = (e[ti] > 0) & (np.isfinite(A[ti]).sum(axis=1) >= 12)
        l1, o1 = labels(ti, 1); l5, o5 = labels(ti, 5); l20, o20 = labels(ti, 20)
        valid &= o5 & np.isfinite(l5)
        if need20: valid &= o20 & np.isfinite(l20)
        idx = np.where(valid)[0]
        if len(idx) < 100: return None
        yy = np.full((len(idx), 3), np.nan, dtype=np.float32)
        for h, (lab, ok) in enumerate([(l1, o1), (l5, o5), (l20, o20)]):
            z = lab[idx]; m = ok[idx] & np.isfinite(z)
            if m.any(): yy[m, h] = z[m] - z[m].mean()
        return idx, yy
    train_items = []
    for d in train_days:
        it = day_item(dmap[d], need20=False)
        if it is not None: train_items.append((dmap[d], it[0], it[1]))
    val_items = {}
    for d in val_m:
        it = day_item(dmap[d], need20=False)
        if it is not None: val_items[d] = it
    print(f"[dcn] train days={len(train_items)} (every trading day 2020-2022), val months={len(val_items)}", flush=True)
    def build_X(ti, idx):
        Xs = R[ti - SEQ_LEN + 1: ti + 1, idx, :].transpose(1, 2, 0)
        Xm = np.broadcast_to(M[ti - SEQ_LEN + 1: ti + 1, :].T[None, :, :], (len(idx), len(ALL_MKT), SEQ_LEN))
        return np.concatenate([np.nan_to_num(Xs, nan=0.0).astype(np.float32), Xm], axis=1).astype(np.float32)
    def eval_val(model):
        exs = []
        with torch.no_grad():
            for d, (idx, yy) in val_items.items():
                sc = model(torch.tensor(build_X(dmap[d], idx)).cuda())[:, 1].cpu().numpy(); y = yy[:, 1]; ok = np.isfinite(y)
                if ok.sum() < 30: continue
                s = sc[ok]; y = y[ok]; k = max(10, int(0.2 * len(s))); exs.append(float(y[np.argsort(-s)[:k]].mean()))
        return float(np.mean(exs)) if exs else -9
    def train_seed(seed):
        torch.manual_seed(seed); np.random.seed(seed); model = TCNMulti(nstock + len(ALL_MKT), 48, 3, 0.3).cuda(); opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2e-3)
        rng = np.random.default_rng(seed); best = (-1e9, None, 0); bad = 0; hist = []
        for ep in range(1, EPOCHS + 1):
            model.train(); order = rng.permutation(len(train_items)); ls = []
            for ii in order:
                ti, idx, yy = train_items[ii]
                if len(idx) > BATCH_STOCKS: pos = rng.choice(len(idx), BATCH_STOCKS, replace=False)
                else: pos = np.arange(len(idx))
                xb = torch.tensor(build_X(ti, idx[pos])).cuda(); yb = torch.tensor(yy[pos]).cuda(); xb = xb + 0.03 * torch.randn_like(xb)
                opt.zero_grad(); sc = model(xb); loss = 0.0
                for h, wgt in [(0, 0.2), (1, 1.0), (2, 0.2)]:
                    yh = yb[:, h]; m = torch.isfinite(yh)
                    if int(m.sum()) < 20: continue
                    sh = sc[m, h]; yv = yh[m]; k = max(10, int(0.2 * len(sh))); top = torch.topk(sh, k).indices
                    w = torch.softmax(sh[top] / 0.2, dim=0); loss = loss - wgt * (w * yv[top]).sum()
                loss = loss + 2e-3 * (sc ** 2).mean(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step(); ls.append(float(loss.detach().cpu()))
            ex = eval_val(model); hist.append({"epoch": ep, "train_loss": round(float(np.mean(ls)), 4), "val_top20_5d_ex": round(ex, 5)})
            if ex > best[0] + 1e-5: best = (ex, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, ep); bad = 0
            else:
                bad += 1
                if bad >= 2: break
        model.load_state_dict(best[1]); print(f"[dcn] seed{seed} best_ep={best[2]} val_5d_ex={best[0]:+.2%}", flush=True); return model, best, hist
    models = []
    for seed in SEEDS:
        m, b, h = train_seed(seed); models.append(m)
    print(f"[dcn] training done elapsed={time.time()-t0:.0f}s; infer daily scores...", flush=True)
    # daily scores for all dates 2023-12-29..2026-12-18 (signals needed by daily/weekly/monthly OOS)
    score_dates = [d for d in dates if "2023-12-29" <= d <= "2026-12-18"]
    scores = {}
    for d in score_dates:
        ti = dmap[d]; valid = (e[ti] > 0) & (np.isfinite(A[ti]).sum(axis=1) >= 12); idx = np.where(valid)[0]
        X = build_X(ti, idx)
        with torch.no_grad(): sc = np.mean([m(torch.tensor(X).cuda()).cpu().numpy() for m in models], axis=0)[:, 1]
        scores[d] = (idx, sc)
    print(f"[dcn] scores {len(scores)} dates elapsed={time.time()-t0:.0f}s", flush=True)
    torch.save([m.state_dict() for m in models], out / "models.pt"); pickle.dump(scores, open(out / "scores.pkl", "wb"))
    hs_daily = dc.reindex(dates).close.astype(float).to_numpy()
    def run_rebalance(signal_dates, tag):
        old = []; rows = []; prev = None
        for k, d in enumerate(signal_dates):
            ti = dmap[d]; idx, sc = scores[d]; top500 = idx[np.argsort(-amt[ti, idx])[:500]]; pos = {int(g): i for i, g in enumerate(idx)}
            order = sorted([g for g in top500 if int(g) in pos], key=lambda g: -sc[pos[int(g)]]); gidx = np.array(order); rankmap = {int(g): r + 1 for r, g in enumerate(gidx)}
            new = [g for g in old if g in rankmap and rankmap[g] <= 45][:30]; indc = {}
            for g in new: indc[ind_stock[int(g)]] = indc.get(ind_stock[int(g)], 0) + 1
            for g in gidx:
                if len(new) >= 30: break
                if int(g) in new: continue
                nm = ind_stock[int(g)]
                if indc.get(nm, 0) >= 9: continue
                new.append(int(g)); indc[nm] = indc.get(nm, 0) + 1
            if not new: continue
            oldw = {int(g): 1 / len(old) for g in old} if old else {}; w = {int(g): 1 / len(new) for g in new}
            buy = sum(max(0, w.get(g, 0) - oldw.get(g, 0)) for g in set(w) | set(oldw)); sell = sum(max(0, oldw.get(g, 0) - w.get(g, 0)) for g in set(w) | set(oldw)); cost = buy * 0.00075 + sell * 0.00125
            if k + 1 < len(signal_dates): nd = signal_dates[k + 1]
            elif tag == "monthly": nd = next((x for x in month_ends if x > d), None)
            else: nd = None
            if nd is None: break
            ni = dmap[nd] + 1
            if ni + 1 >= D: break
            seg = pct[ti + 2: ni + 1, :]; rr = np.prod(1 + np.nan_to_num(seg, nan=0.0) / 100.0, axis=0) - 1.0; gross = float(np.mean([rr[g] for g in new])); pool_ew = float(np.mean(rr[top500])); hs_ret = float(hs_daily[ni] / hs_daily[ti + 1] - 1)
            rows.append({"date": d, "exec_date": dates[ti + 1], "n": len(new), "gross": gross, "cost": cost, "net": (1 + gross) * (1 - cost) - 1, "pool_ew": pool_ew, "hs300": hs_ret, "turnover": buy + sell, "holdings": ",".join(codes[g] for g in new)}); old = list(new)
        per = pd.DataFrame(rows); per["excess_hs"] = per.net - per.hs300; per["excess_pool"] = per.net - per.pool_ew; nav = (1 + per.net).cumprod()
        ppy = 12 if tag == "monthly" else 52
        return {"period": tag, "months_or_weeks": len(per), "mean_net": round(float(per.net.mean()), 4), "mean_excess_hs": round(float(per.excess_hs.mean()), 4), "mean_excess_pool": round(float(per.excess_pool.mean()), 4),
                "ir_hs": round(float(per.excess_hs.mean() / per.excess_hs.std() * np.sqrt(ppy)), 2), "t_hs": round(float(per.excess_hs.mean() / per.excess_hs.std() * np.sqrt(len(per))), 2),
                "sharpe": round(float(per.net.mean() / per.net.std() * np.sqrt(ppy)), 2), "mdd": round(float((nav / nav.cummax() - 1).min()), 4), "avg_turnover": round(float(per.turnover.mean()), 2), "total_cost": round(float(per.cost.sum()), 4),
                "total_net": round(float(nav.iloc[-1] - 1), 4), "total_hs": round(float((1 + per.hs300).prod() - 1), 4), "total_pool": round(float((1 + per.pool_ew).prod() - 1), 4), "detail": per.to_dict("records")}
    # weekly signal dates: last trading day of each ISO week in OOS, except final week (needs next signal)
    wk = []
    for i in range(D):
        if dates[i] < "2024-01-01": continue
        nxt = dates[i + 1] if i + 1 < D else ""
        if not nxt or pd.Timestamp(nxt).isocalendar().week != pd.Timestamp(dates[i]).isocalendar().week: wk.append(dates[i])
    wk = [d for d in wk if d <= "2026-12-11"]  # final 12/18 signal lacks next signal; use through 12/11 holding to 12/21
    print("[dcn] weekly signals", len(wk), wk[:2], wk[-2:], flush=True)
    monthly_res = run_rebalance(oos_m, "monthly"); weekly_res = run_rebalance(wk, "weekly")
    print("\n[DC-TCN MONTHLY OOS]", {k: v for k, v in monthly_res.items() if k != "detail"}, flush=True)
    print("[DC-TCN WEEKLY OOS]", {k: v for k, v in weekly_res.items() if k != "detail"}, flush=True)
    # ---- daily weak rebalance (same rules as tcn_daily_soft_v1) ----
    si0 = next(i for i, d in enumerate(dates) if d >= "2024-01-02"); ei = D - 1
    w = {}; nav = 1.0; drows = []; trades = []; pnl = []
    for ti in range(si0, ei + 1):
        d = dates[ti]; rp = float(sum(wt * (pct[ti, g] / 100.0) for g, wt in w.items() if np.isfinite(pct[ti, g]))) if w else 0.0; nav *= (1 + rp)
        if w: w = {g: wt * (1 + pct[ti, g] / 100.0) / (1 + rp) for g, wt in w.items() if np.isfinite(pct[ti, g])}
        sd = scores.get(dates[ti - 1]) if ti > 0 else None; buys = sells = cost = 0.0; act = []
        if sd is not None:
            idx, sc = sd; top500 = idx[np.argsort(-amt[ti - 1, idx])[:500]]; pos = {int(g): i for i, g in enumerate(idx)}; order = sorted([g for g in top500 if int(g) in pos], key=lambda g: -sc[pos[int(g)]]); rank = {int(g): r + 1 for r, g in enumerate(order)}; target = {}
            for g, wt in w.items():
                rk = rank.get(int(g), 10 ** 9)
                if rk <= N_TOP: target[int(g)] = 1 / N_TOP
                elif rk <= N_BUF: target[int(g)] = 1 / N_BUF
            for g in order[:N_TOP]: target[int(g)] = 1 / N_TOP
            tsum = sum(target.values())
            if tsum > 1: target = {g: v / tsum for g, v in target.items()}
            delta = {}
            for g in set(w) | set(target):
                tgt = target.get(g, 0.0); wt = w.get(g, 0.0)
                if tgt <= 0 and wt > 0: delta[g] = -wt
                else:
                    dlt = tgt - wt
                    if abs(dlt) < BAND: dlt = 0.0
                    dlt *= ALPHA
                    if dlt != 0.0: delta[g] = dlt
            b = sum(v for v in delta.values() if v > 0); s_ = -sum(v for v in delta.values() if v < 0)
            if b > CAP: k_ = CAP / b; delta = {g: v * k_ for g, v in delta.items()}; b = CAP; s_ *= k_
            proj = sum(w.values()) + sum(delta.values())
            if proj > 1:
                need = 1 - sum(w.values()) - sum(v for v in delta.values() if v < 0)
                if b > 0 and need >= 0: kk = min(1.0, need / b); delta = {g: v * kk if v > 0 else v for g, v in delta.items()}; b *= kk
                elif need < 0: delta = {g: v for g, v in delta.items() if v < 0}; b = 0
            if b + s_ < MIN_TO: delta = {}; b = s_ = 0.0
            if delta:
                cost = b * 0.00075 + s_ * 0.00125
                for g, dlt in delta.items():
                    w[g] = w.get(g, 0.0) + dlt
                    if w[g] <= 1e-6: w.pop(g, None)
                    elif dlt > 0: act.append((codes[g], "buy", dlt))
                    else: act.append((codes[g], "sell", -dlt))
                nav *= (1 - cost); buys, sells = b, s_
        hs_r = hs_daily[ti] / hs_daily[ti - 1] - 1 if ti > 0 else 0.0; pnl.append({"date": d, "ret": rp, "hs300": hs_r, "turnover": buys + sells, "cost": cost, "n_buy": sum(1 for x in act if x[1] == "buy"), "n_sell": sum(1 for x in act if x[1] == "sell"), "n_hold": len(w), "nav": nav, "cash": max(0.0, 1 - sum(w.values()))})
    dd = pd.DataFrame(pnl); dd["net_ret"] = dd.nav.pct_change().fillna(dd.nav.iloc[0] - 1); dd["excess"] = dd.net_ret - dd.hs300; dnav = dd.nav; dvol = float(dd.net_ret.std() * np.sqrt(252)); dex = dd.excess
    daily_res = {"period": "daily_weak", "days": len(dd), "total_net": round(float(dnav.iloc[-1] - 1), 4), "total_hs": round(float((1 + dd.hs300).prod() - 1), 4), "mean_daily_net": round(float(dd.net_ret.mean()), 5),
                 "ann_vol": round(dvol, 4), "ir_hs": round(float(dex.mean() / dex.std() * np.sqrt(252)), 2), "t_hs": round(float(dex.mean() / dex.std() * np.sqrt(len(dex))), 2), "sharpe": round(float((dd.net_ret.mean() * 252 - 0.015) / dvol), 2),
                 "mdd": round(float((dnav / dnav.cummax() - 1).min()), 4), "avg_daily_two_way_turnover": round(float(dd.turnover.mean()), 4), "ann_turnover": round(float(dd.turnover.mean() * 252), 1), "total_cost": round(float(dd.cost.sum()), 4), "trade_days": int((dd.turnover > 0).sum())}
    print("[DC-TCN DAILY WEAK OOS]", daily_res, flush=True)
    dd.to_csv(out / "daily_weak_detail.csv", index=False, encoding="utf-8-sig")
    v3 = json.loads((lake / "studies" / "deep_tcn_strategy_v3_5seed" / "report.json").read_text(encoding="utf-8")); old_daily = json.loads((lake / "studies" / "deep_tcn_daily_soft_v1" / "report.json").read_text(encoding="utf-8"))
    rep = {"generated_at": now_iso(), "type": "D-TCN v1: daily-sampled full-A TCN, 5d primary label",
           "config": {"train_dates": "every trading day 2020-01-02..2022-12-30", "n_train_days": len(train_items), "batch_stocks_per_day": BATCH_STOCKS, "seeds": list(SEEDS), "epochs_max": EPOCHS,
                      "labels": "1d/5d/20d, primary 5d; loss top20% 5d +0.2*1d +0.2*20d", "val": "2023 month-end top20 5d excess early stop", "oos": "2024-01-02..2026-12-21",
                      "portfolio": "dynamic high-liq top500 -> top30/buffer45/industry cap30%/equal/T+1/cost 7.5/12.5bp", "weekly": "last trading day of ISO week signal, next close exec, hold to next week", "daily_weak": "same weak rules: alpha25%, band1%, min turnover5%, buy cap20%, full exit >60"},
           "val_2023_top20_5d": None, "monthly_oos": monthly_res, "weekly_oos": weekly_res, "daily_weak_oos": daily_res,
           "v3_5seed_reference": {"oos_total": v3["oos_2024_2026"]["total_net"], "ir": v3["oos_2024_2026"]["ir_hs"], "mdd": v3["oos_2024_2026"]["mdd"]},
           "old_daily_soft_reference": {"oos_total": old_daily["oos_2024_2026"].get("total", old_daily["oos_2024_2026"].get("total_net")), "ir": old_daily["oos_2024_2026"].get("ir", old_daily["oos_2024_2026"].get("ir_hs")), "mdd": old_daily["oos_2024_2026"].get("mdd")},
           "caveats": ["Daily sampling with 5d primary label; overlapping labels (5d) remain: effective independent blocks ~730/5≈146 (not 730); OOS read once.", "Training uses random 900 stocks/day (not all ~3,700); model sees ~24% of cross-section each day; 2 seeds only.", "Same-day features; daily close signal; T+1 close; no limit-up/suspension/capacity; research log only.", "The 5mm ETF background was not used; this is full-A daily-equity data.", "Monthly OOS uses same 34 months as v3 for direct comparison; weekly has 154 signals; daily weak 719 days."]}
    write_json(out / "report.json", rep)
    print("saved", out / "report.json", "elapsed", round(time.time() - t0, 0), flush=True); return 0


if __name__ == "__main__":
    raise SystemExit(main())
