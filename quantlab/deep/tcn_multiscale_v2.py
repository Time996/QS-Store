"""Multi-scale compressed-bar TCN pilot (paper-grounded, audited v2 features only).

Daily branch  : T=30 daily bars, v2 23 stock ranks + 7 market = 30 channels
4-day branch  : T=60 trailing 4-trading-day compressed blocks (~240 trading days)
14-day branch : T=18 trailing 14-trading-day compressed blocks (~252 trading days)
Fusion: concat last hidden states -> MLP -> 20d excess; 3 seeds; 2023 val; 2024-2026 OOS.
Compressed blocks are TRAILING windows ending at t (causal; no future); not fixed calendar blocks.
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
import torch.nn as nn

from ..config import load_settings
from ..utils import now_iso, write_json
from .tcn_strategy_v1 import CausalBlock, STOCK_FEATURES, MKT_FEATURES, SEQ_LEN

ALL_STOCK = STOCK_FEATURES; ALL_MKT = MKT_FEATURES; SEEDS = (42, 43, 44)
T4 = 60; S4 = 4; T14 = 18; S14 = 14


class Branch(nn.Module):
    def __init__(self, nf, hidden=32, levels=2, drop=0.25):
        super().__init__(); self.inp = nn.Conv1d(nf, hidden, 1)
        self.blocks = nn.ModuleList([CausalBlock(hidden, hidden, 3, 2 ** i, drop) for i in range(levels)])
        self.dim = hidden
    def forward(self, x):
        h = self.inp(x)
        for b in self.blocks: h = b(h)
        return h[:, :, -1]


class MSTCN(nn.Module):
    def __init__(self, nd=30, n4=9, n14=9, hidden=48, levels=3, drop=0.3):
        super().__init__(); self.d = Branch(nd, hidden, levels, drop); self.b4 = Branch(n4, 32, 2, 0.25); self.b14 = Branch(n14, 32, 2, 0.25)
        self.head = nn.Sequential(nn.Linear(hidden + 64, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 1))
    def forward(self, xd, x4, x14):
        return self.head(torch.cat([self.d(xd), self.b4(x4), self.b14(x14)], dim=1)).squeeze(-1)


def _roll_max(a, w):
    return pd.DataFrame(a).rolling(w, min_periods=max(2, w // 2 + 1)).max().to_numpy(dtype=np.float32)
def _roll_min(a, w):
    return pd.DataFrame(a).rolling(w, min_periods=max(2, w // 2 + 1)).min().to_numpy(dtype=np.float32)
def _roll_mean(a, w):
    return pd.DataFrame(a).rolling(w, min_periods=max(2, w // 2 + 1)).mean().to_numpy(dtype=np.float32)
def _roll_std(a, w):
    return pd.DataFrame(a).rolling(w, min_periods=max(2, w // 2 + 1)).std().to_numpy(dtype=np.float32)
def _roll_sum(a, w):
    return pd.DataFrame(a).rolling(w, min_periods=max(2, w // 2 + 1)).sum().to_numpy(dtype=np.float32)


def strided_ma(A, step, n):
    """Trailing n-bar MA on a strided series (bars every `step` days), causal."""
    A = np.asarray(A); acc = np.zeros_like(A, dtype=np.float32); D = A.shape[0]
    for k in range(n):
        sh = k * step
        if sh == 0: acc += A
        else: acc[sh:] += A[:D - sh]
    out = np.full(A.shape, np.nan, dtype=np.float32); start = (n - 1) * step
    out[start:] = acc[start:] / n
    return out


def compressed_features(C, H, L, V, P, dc, window):
    """Causal trailing-window compressed bar features + MA family (stock & market)."""
    r = C / np.roll(C, window, axis=0) - 1.0; r[:window] = np.nan
    hh = _roll_max(H, window); ll = _roll_min(L, window)
    rng = (hh - ll) / C; cp = (C - ll) / (hh - ll + 1e-12)
    vm = _roll_mean(V, 20); vr = V / (vm + 1e-12)
    vol = _roll_std(P, window); am = _roll_mean(P, 20)
    base = [r, rng, cp, vr, vol, am]
    hc = dc.reindex(dates).close.astype(float).to_numpy(); hr = hc / np.roll(hc, window) - 1.0; hr[:window] = np.nan
    hh2 = _roll_max(hc[:, None], window)[:, 0]; ll2 = _roll_min(hc[:, None], window)[:, 0]
    mbase = [np.broadcast_to(hr[:, None], (len(hc), 1))[:, 0], ((hh2 - ll2) / hc), _roll_std(hc[:, None] / np.roll(hc, 1)[:, None] - 1.0, window)[:, 0]]
    # --- MA family on compressed stock bars (trailing blocks ending at t) ---
    ns = [5, 10, 20, 60] if window == 4 else [5, 10, 20]
    mas = {n: strided_ma(C, window, n) for n in ns}
    for n in ns: base.append(C / (mas[n] + 1e-12) - 1.0)
    for n in (5, 20):
        sl = mas[n] / (np.roll(mas[n], window, axis=0) + 1e-12) - 1.0; sl[:window] = np.nan; base.append(sl)
    base.append(mas[5] / (mas[10] + 1e-12) - 1.0)
    if window == 4:
        base.append(mas[20] / (mas[60] + 1e-12) - 1.0)
        align = (mas[5] > mas[10]).astype(np.float32) + (mas[10] > mas[20]).astype(np.float32) + (mas[20] > mas[60]).astype(np.float32)
    else:
        base.append(mas[10] / (mas[20] + 1e-12) - 1.0)
        align = (mas[5] > mas[10]).astype(np.float32) + (mas[10] > mas[20]).astype(np.float32)
    base.append(align)
    stock = np.stack(base, axis=2).astype(np.float32)
    # --- MA family on HS300 compressed bars ---
    hc1 = hc[:, None]; mns = [5, 10, 20, 60] if window == 4 else [5, 10, 20]
    mmas = {n: strided_ma(hc1, window, n) for n in mns}
    for n in (5, 20): mbase.append(hc / (mmas[n][:, 0] + 1e-12) - 1.0)
    for n in (5, 20):
        sl = mmas[n] / (np.roll(mmas[n], window, axis=0) + 1e-12) - 1.0; sl[:window] = np.nan; mbase.append(sl[:, 0])
    mkt = np.stack(mbase, axis=1).astype(np.float32)
    return stock, mkt


def main() -> int:
    t0 = time.time(); torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    s = load_settings(); repo = Path(s["paths"].root); lake = repo / "data_lake"; out = lake / "studies" / "deep_tcn_multiscale_v2"; out.mkdir(parents=True, exist_ok=True)
    panel = lake / "factors" / "fullA_v1" / "factor_panel.parquet"; bars = lake / "curated" / "daily_bars.parquet"
    con = duckdb.connect(); con.execute("SET threads=8"); con.execute("SET memory_limit='10GB'")
    global dates
    dates = [str(x[0]) for x in con.execute(f"SELECT DISTINCT date FROM read_parquet('{panel}') ORDER BY date").fetchall()]; D = len(dates); dmap = {d: i for i, d in enumerate(dates)}
    codes = [str(x[0]) for x in con.execute(f"SELECT DISTINCT code FROM read_parquet('{panel}') ORDER BY code").fetchall()]; S = len(codes); smap = {c: i for i, c in enumerate(codes)}
    base = con.execute(f"""
        SELECT p.date, p.code, p.eligible_ic, p.pctChg, p.amount_20, p.industry,
               {', '.join(STOCK_FEATURES[:17])}, p.ret_250 - p.ret_20 AS mom_12_1,
               (CASE WHEN p.ma20_gap>0 THEN 1 ELSE 0 END + CASE WHEN p.ma60_gap>0 THEN 1 ELSE 0 END + CASE WHEN p.ma200_gap>0 THEN 1 ELSE 0 END)::DOUBLE AS trend_align,
               p.vol_20 / NULLIF(p.vol_60,0) AS vol_ratio
        FROM read_parquet('{panel}') p
    """).df()
    base["di"] = base.date.map(dmap); base["si"] = base.code.map(smap); nstock = len(ALL_STOCK)
    A = np.full((D, S, nstock), np.nan, dtype=np.float32); e = np.zeros((D, S), dtype=np.float32); pct = np.full((D, S), np.nan, dtype=np.float32); amt = np.full((D, S), np.nan, dtype=np.float32)
    di = base.di.to_numpy(); si = base.si.to_numpy(); e[di, si] = base.eligible_ic.to_numpy(); pct[di, si] = base.pctChg.to_numpy(); amt[di, si] = base.amount_20.to_numpy()
    for j, c in enumerate(STOCK_FEATURES[:20]): A[di, si, j] = base[c].to_numpy()
    ind_stock = np.array(["未分类"] * S, dtype=object)
    for c, ind in base[["code", "industry"]].drop_duplicates("code", keep="last").itertuples(index=False): ind_stock[smap[c]] = str(ind) if pd.notna(ind) else "未分类"
    del base
    bd = con.execute(f"SELECT date, code, open, preclose, pctChg FROM read_parquet('{bars.as_posix()}')").df(); bd["di"] = bd.date.map(dmap); bd["si"] = bd.code.map(smap); bd = bd.sort_values(["si", "di"]); g = bd.groupby("si", sort=False)
    bd["max_ret_20"] = g["pctChg"].transform(lambda x: x.rolling(20, min_periods=10).max()); bd["limit_up_20"] = g["pctChg"].transform(lambda x: (x >= 9.5).rolling(20, min_periods=10).mean()); bd["gap_open_20"] = (bd["open"] / bd["preclose"] - 1).groupby(bd["si"]).transform(lambda x: x.rolling(20, min_periods=10).mean())
    for j, c in enumerate(["max_ret_20", "limit_up_20", "gap_open_20"], start=20): A[bd.di.to_numpy(), bd.si.to_numpy(), j] = bd[c].to_numpy()
    del bd
    dc = pd.read_csv(lake / "studies" / "bottom_triggers_v1" / "daily_conditions.csv", index_col=0); dc["hs300_ret60"] = dc.close.pct_change(60)
    c2 = sqlite3.connect(str(repo / "data" / "quant.db")); px = pd.read_sql_query("SELECT symbol,date,pct_chg FROM prices_daily WHERE symbol IN ('512800','510880','159915') ORDER BY symbol,date", c2); c2.close()
    piv = px.pivot(index="date", columns="symbol", values="pct_chg").sort_index() / 100.0; dc["style_spread60"] = piv[["512800", "510880"]].mean(axis=1).add(1).cumprod().pct_change(60) - (1 + piv["159915"]).cumprod().pct_change(60)
    M = np.full((D, len(ALL_MKT)), np.nan, dtype=np.float32)
    for j, c in enumerate(ALL_MKT): M[:, j] = dc.reindex(dates)[c].to_numpy(dtype=np.float32)
    trmask = np.array([d <= "2022-12-31" for d in dates]); mu = np.nanmean(M[trmask], axis=0); sd = np.nanstd(M[trmask], axis=0); sd[sd == 0] = 1; M = np.nan_to_num(np.clip((M - mu) / sd, -4, 4), nan=0.0)
    # raw daily OHLCV arrays
    bb = con.execute(f"SELECT date,code,high,low,close,volume FROM read_parquet('{bars.as_posix()}')").df(); bb["di"] = bb.date.map(dmap); bb["si"] = bb.code.map(smap)
    C = np.full((D, S), np.nan, dtype=np.float32); H = C.copy(); L = C.copy(); V = C.copy()
    C[bb.di, bb.si] = bb.close; H[bb.di, bb.si] = bb.high; L[bb.di, bb.si] = bb.low; V[bb.di, bb.si] = bb.volume; del bb
    print(f"[ms] OHLCV loaded elapsed={time.time()-t0:.0f}s; building compressed features", flush=True)
    F4, MK4 = compressed_features(C, H, L, V, pct, dc, S4); F14, MK14 = compressed_features(C, H, L, V, pct, dc, S14)
    print(f"[ms] compressed dims: 4d stock+MA={F4.shape[2]} mkt={MK4.shape[1]}; 14d stock+MA={F14.shape[2]} mkt={MK14.shape[1]}", flush=True)
    # 4d/14d sequences: for each signal t, 4d branch takes features at t-4k; 14d branch at t-14k
    R = np.zeros((D, S, nstock), dtype=np.float16)
    for d_ in range(D):
        Ad = A[d_]
        for j in range(nstock):
            x = Ad[:, j]; m = np.isfinite(x)
            if m.sum() > 30: R[d_, m, j] = ((pd.Series(x[m]).rank(pct=True).to_numpy() - 0.5) * 2.0).astype(np.float16)
    print(f"[ms] ranks/compressed ready elapsed={time.time()-t0:.0f}s", flush=True)
    month_ends = pd.Series(dates, index=pd.to_datetime(dates)).groupby(pd.to_datetime(dates).to_period("M")).max().tolist()
    train_m = [d for d in month_ends if "2020-01-01" <= d <= "2022-12-31" and dmap[d] + 21 < D]; val_m = [d for d in month_ends if "2023-01-01" <= d <= "2023-12-31" and dmap[d] + 21 < D and dates[dmap[d] + 21] <= "2023-12-31"]; oos_m = [d for d in month_ends if "2024-01-01" <= d <= "2026-11-30" and dmap[d] + 21 < D]
    def make_set(sig):
        res = {}
        for t in sig:
            ti = dmap[t]; valid = (e[ti] > 0) & (np.isfinite(A[ti]).sum(axis=1) >= 12); seg = pct[ti + 2: ti + 22, :]; ok = np.isfinite(seg).sum(axis=0) >= 18; lab = np.prod(1 + np.nan_to_num(seg, nan=0.0) / 100.0, axis=0) - 1.0; valid &= ok & np.isfinite(lab); idx = np.where(valid)[0]
            if len(idx) < 100: continue
            y = lab[idx]; y = y - y.mean()
            Xd = np.concatenate([np.nan_to_num(R[ti - SEQ_LEN + 1: ti + 1, idx, :].transpose(1, 2, 0), nan=0.0).astype(np.float32), np.broadcast_to(M[ti - SEQ_LEN + 1: ti + 1, :].T[None, :, :], (len(idx), len(ALL_MKT), SEQ_LEN))], axis=1).astype(np.float32)
            i4 = ti - S4 * np.arange(T4 - 1, -1, -1); i14 = ti - S14 * np.arange(T14 - 1, -1, -1)
            if i4[0] < 0 or i14[0] < 0: continue
            a4 = F4[i4][:, idx, :].transpose(1, 0, 2); m4 = np.broadcast_to(MK4[i4][:, None, :], (T4, len(idx), MK4.shape[1])).transpose(1, 0, 2)
            a14 = F14[i14][:, idx, :].transpose(1, 0, 2); m14 = np.broadcast_to(MK14[i14][:, None, :], (T14, len(idx), MK14.shape[1])).transpose(1, 0, 2)
            X4 = np.concatenate([a4, m4], axis=2).transpose(0, 2, 1).astype(np.float32)
            X14 = np.concatenate([a14, m14], axis=2).transpose(0, 2, 1).astype(np.float32)
            res[t] = {"Xd": torch.tensor(Xd), "X4": torch.tensor(X4), "X14": torch.tensor(X14), "y": torch.tensor(y.astype(np.float32)), "idx": idx, "ti": ti}
        return res
    trset = make_set(train_m); vaset = make_set(val_m); ooset = make_set(oos_m)
    print(f"[ms] sets train={len(trset)} val={len(vaset)} oos={len(ooset)}", flush=True)
    # standardize compressed branches using train windows only (per channel)
    for key in ("X4", "X14"):
        vals = torch.nan_to_num(torch.cat([v[key] for v in trset.values()], dim=0), nan=0.0)
        bm = vals.mean(dim=(0, 2), keepdim=False); bs = vals.std(dim=(0, 2), keepdim=False); bs = torch.where(bs > 1e-6, bs, torch.ones_like(bs))
        def _scale(v):
            v[key] = torch.clamp(torch.nan_to_num((v[key] - bm[None, :, None]) / bs[None, :, None], nan=0.0), -5, 5)
        for dst in (trset, vaset, ooset):
            for v in dst.values(): _scale(v)
        del vals
    print("[ms] compressed branches standardized (train stats only)", flush=True)
    def train_seed(seed):
        torch.manual_seed(seed); np.random.seed(seed); m = MSTCN(nstock + len(ALL_MKT), F4.shape[2] + MK4.shape[1], F14.shape[2] + MK14.shape[1]).cuda(); opt = torch.optim.AdamW(m.parameters(), lr=8e-4, weight_decay=2e-3); rng = np.random.default_rng(seed); best = (-1e9, None, 0); bad = 0
        for ep in range(1, 31):
            m.train(); order = rng.permutation(len(train_m)); ls = []
            for ii in order:
                d = train_m[ii]; v = trset[d]; xd = v["Xd"].cuda(); x4 = v["X4"].cuda(); x14 = v["X14"].cuda(); y = v["y"].cuda(); xd = xd + 0.04 * torch.randn_like(xd); x4 = x4 + 0.02 * torch.randn_like(x4); x14 = x14 + 0.02 * torch.randn_like(x14)
                opt.zero_grad(); sc = m(xd, x4, x14); k = max(10, int(0.2 * len(sc))); top = torch.topk(sc, k).indices; w = torch.softmax(sc[top] / 0.2, dim=0); loss = -(w * y[top]).sum() + 2e-3 * (sc ** 2).mean(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 2.0); opt.step(); ls.append(float(loss.detach().cpu()))
            if ep % 2 == 0 or ep == 1:
                m.eval(); exs = []
                with torch.no_grad():
                    for d in val_m:
                        v = vaset[d]; sc = m(v["Xd"].cuda(), v["X4"].cuda(), v["X14"].cuda()).cpu().numpy(); yy = v["y"].numpy(); k = max(10, int(0.2 * len(sc))); exs.append(float(yy[np.argsort(-sc)[:k]].mean()))
                ex = float(np.mean(exs))
                if ex > best[0]: best = (ex, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}, ep); bad = 0
                else:
                    bad += 1
                    if bad >= 6: break
        m.load_state_dict(best[1]); print(f"[ms] seed{seed} best_ep={best[2]} val_top20_ex={best[0]:+.2%}", flush=True); return m, best
    models = []
    for seed in SEEDS:
        m, b = train_seed(seed); models.append(m)
    def scores_for(ds):
        res = {}
        with torch.no_grad():
            for d, v in ds.items(): res[d] = np.mean([m(v["Xd"].cuda(), v["X4"].cuda(), v["X14"].cuda()).cpu().numpy() for m in models], axis=0)
        return res
    va_scores = scores_for(vaset); oos_scores = scores_for(ooset)
    hs_close = dc.reindex(dates).close.astype(float).to_numpy()
    def run_portfolio(scores_map, signal_dates, tag):
        old = []; rows = []
        for d in signal_dates:
            v = vaset.get(d) or ooset.get(d); ti = dmap[d]; idx = v["idx"]; sc = scores_map[d]; top500 = idx[np.argsort(-amt[ti, idx])[:500]]; pos = {int(g): i for i, g in enumerate(idx)}; order = sorted([g for g in top500 if int(g) in pos], key=lambda g: -sc[pos[int(g)]]); gidx = np.array(order); rankmap = {int(g): r + 1 for r, g in enumerate(gidx)}
            new = [g for g in old if g in rankmap and rankmap[g] <= 45][:30]; indc = {}
            for g in new: indc[ind_stock[int(g)]] = indc.get(ind_stock[int(g)], 0) + 1
            for g in gidx:
                if len(new) >= 30: break
                if int(g) in new: continue
                nm = ind_stock[int(g)]
                if indc.get(nm, 0) >= 9: continue
                new.append(int(g)); indc[nm] = indc.get(nm, 0) + 1
            oldw = {int(g): 1 / len(old) for g in old} if old else {}; wt = {int(g): 1 / len(new) for g in new}; buy = sum(max(0, wt.get(g, 0) - oldw.get(g, 0)) for g in set(wt) | set(oldw)); sell = sum(max(0, oldw.get(g, 0) - wt.get(g, 0)) for g in set(wt) | set(oldw)); cost = buy * 0.00075 + sell * 0.00125
            nxt = next((x for x in month_ends if x > d), None)
            if nxt is None or dmap[nxt] + 1 >= D: continue
            ni = dmap[nxt] + 1; seg = pct[ti + 2: ni + 1, :]; rr = np.prod(1 + np.nan_to_num(seg, nan=0.0) / 100.0, axis=0) - 1.0; gross = float(np.mean([rr[g] for g in new])); pool_ew = float(np.mean(rr[top500])); hs_ret = float(hs_close[ni] / hs_close[ti + 1] - 1)
            rows.append({"date": d, "n": len(new), "gross": gross, "cost": cost, "net": (1 + gross) * (1 - cost) - 1, "pool_ew": pool_ew, "hs300": hs_ret, "turnover": buy + sell, "holdings": ",".join(codes[g] for g in new)}); old = list(new)
        per = pd.DataFrame(rows); per["excess_hs"] = per.net - per.hs300; per["excess_pool"] = per.net - per.pool_ew; nav = (1 + per.net).cumprod()
        return {"period": tag, "months": len(per), "mean_net": round(float(per.net.mean()), 4), "mean_excess_hs": round(float(per.excess_hs.mean()), 4), "mean_excess_pool": round(float(per.excess_pool.mean()), 4), "ir_hs": round(float(per.excess_hs.mean() / per.excess_hs.std() * np.sqrt(12)), 2), "t_hs": round(float(per.excess_hs.mean() / per.excess_hs.std() * np.sqrt(len(per))), 2), "sharpe": round(float(per.net.mean() / per.net.std() * np.sqrt(12)), 2), "mdd": round(float((nav / nav.cummax() - 1).min()), 4), "avg_turnover": round(float(per.turnover.mean()), 2), "total_cost": round(float(per.cost.sum()), 4), "total_net": round(float(nav.iloc[-1] - 1), 4), "total_hs": round(float((1 + per.hs300).prod() - 1), 4), "total_pool": round(float((1 + per.pool_ew).prod() - 1), 4), "detail": per.to_dict("records")}
    val_res = run_portfolio(va_scores, val_m, "2023"); oos_res = run_portfolio(oos_scores, oos_m, "2024-2026")
    print("\n[MS VAL]", {k: v for k, v in val_res.items() if k != "detail"}, flush=True)
    print("[MS OOS]", {k: v for k, v in oos_res.items() if k != "detail"}, flush=True)
    v2 = json.loads((lake / "studies" / "deep_tcn_strategy_v2" / "report.json").read_text(encoding="utf-8"))
    rep = {"generated_at": now_iso(), "type": "Multi-scale compressed-bar TCN v2: daily T30 + 4d T60 + 14d T18 + MA family",
           "paper_basis": {"compression": "multi-timeframe input; TCN Bai et al. (2018); labels/portfolio v2", "train": "2020-2022", "val": "2023", "oos": "2024-2026"},
           "config": {"daily": {"T": 30, "features": "v2 23 stock ranks +7 market"}, "4d": {"T": T4, "step": S4, "approx_days": T4 * S4, "stock_features": F4.shape[2], "mkt_features": MK4.shape[1], "features": "6 compressed base + MA5/10/20/60 gaps + MA5/20 slopes + MA5/10 & MA20/60 gaps + alignment; market MA5/20 gaps/slopes"}, "14d": {"T": T14, "step": S14, "approx_days": T14 * S14, "stock_features": F14.shape[2], "mkt_features": MK14.shape[1], "features": "6 compressed base + MA5/10/20 gaps + MA5/20 slopes + MA5/10 & MA10/20 gaps + alignment; market MA5/20 gaps/slopes"}, "seeds": list(SEEDS), "fusion": "concat last hidden states -> MLP -> 20d excess", "portfolio": "v2 rules: dynamic high-liq top500→top30, buffer45, industry≤30%, equal, T+1, 7.5/12.5bp", "no_user_factors": True},
           "val_2023": val_res, "oos_2024_2026": oos_res,
           "v2_reference": {"oos_total": v2["oos_2024_2026"]["tcn"]["total_net"], "ir": v2["oos_2024_2026"]["tcn"]["ir_hs"], "mdd": v2["oos_2024_2026"]["tcn"]["mdd"], "val": v2["val_2023"]["tcn"]["total_net"]},
           "caveats": ["Pilot: monthly rebalance (no daily event-trigger yet); 3 seeds; 36 training months; OOS read once.", "Compressed features use TRAILING 4/14-day windows ending at signal t (causal); current bar includes up to t only; no future.", "4d T=60 / 14d T=18", "v2 20d label; no multi-task; no user factors/Alpha183; no capacity/limit-up.", "Compression loses daily microstructure; cannot tell if multi-scale helps before walk-forward."]}
    write_json(out / "report.json", rep); print("saved", out / "report.json", "elapsed", round(time.time() - t0, 0), flush=True); return 0


if __name__ == "__main__":
    raise SystemExit(main())
