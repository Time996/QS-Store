"""TCN v2 comprehensive enhancement.

Upgrades vs v1:
- train on ALL-A eligible (monthly, ~4k stocks/date) instead of fixed 500 pool;
- dynamic high-liquidity top500 for portfolio (design: high-liq sleeve);
- 3 TCN seeds + GBDT baseline + TCN/GBDT rank ensemble;
- same 23 stock ranks + 7 market/multi-condition channels, monthly T+1; costs/buffer/industry cap.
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
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor

from ..config import load_settings
from ..utils import now_iso, write_json
from .tcn_strategy_v1 import CausalBlock, TCN, STOCK_FEATURES, MKT_FEATURES, SEQ_LEN


SEED = 42


def main() -> int:
    torch.manual_seed(SEED); np.random.seed(SEED)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    s = load_settings(); repo = Path(s["paths"].root); lake = repo / "data_lake"
    panel = lake / "factors" / "fullA_v2" / "factor_panel.parquet"; bars = lake / "curated" / "daily_bars.parquet"
    outdir = lake / "studies" / "deep_tcn_strategy_v2_ttmfix"; outdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); con = duckdb.connect(); con.execute("SET threads=8"); con.execute("SET memory_limit='10GB'")
    dates = [str(x[0]) for x in con.execute(f"SELECT DISTINCT date FROM read_parquet('{panel}') ORDER BY date").fetchall()]
    dmap = {d: i for i, d in enumerate(dates)}; D = len(dates)
    codes = [str(x[0]) for x in con.execute(f"SELECT DISTINCT code FROM read_parquet('{panel}') ORDER BY code").fetchall()]
    smap = {c: i for i, c in enumerate(codes)}; S = len(codes)
    print(f"[v2] D={D} S={S} loading all-A features ...", flush=True)
    base = con.execute(f"""
        SELECT p.date, p.code, p.eligible_ic, p.pctChg, p.amount_20, p.industry,
               {', '.join(STOCK_FEATURES[:17])},
               p.ret_250 - p.ret_20 AS mom_12_1,
               (CASE WHEN p.ma20_gap>0 THEN 1 ELSE 0 END + CASE WHEN p.ma60_gap>0 THEN 1 ELSE 0 END + CASE WHEN p.ma200_gap>0 THEN 1 ELSE 0 END)::DOUBLE AS trend_align,
               p.vol_20 / NULLIF(p.vol_60,0) AS vol_ratio
        FROM read_parquet('{panel}') p
    """).df()
    base["di"] = base.date.map(dmap); base["si"] = base.code.map(smap)
    A = np.full((D, S, len(STOCK_FEATURES)), np.nan, dtype=np.float32)
    e = np.zeros((D, S), dtype=np.float32); pct = np.full((D, S), np.nan, dtype=np.float32); amt = np.full((D, S), np.nan, dtype=np.float32)
    di = base.di.to_numpy(); si = base.si.to_numpy()
    e[di, si] = base.eligible_ic.to_numpy(); pct[di, si] = base.pctChg.to_numpy(); amt[di, si] = base.amount_20.to_numpy()
    for j, c in enumerate(STOCK_FEATURES[:20]): A[di, si, j] = base[c].to_numpy()
    # static latest known PIT industry for cap (industry changes rare; documented)
    ind_stock = np.array(["未分类"] * S, dtype=object)
    for c, ind in base[["code", "industry"]].drop_duplicates("code", keep="last").itertuples(index=False):
        ind_stock[smap[c]] = str(ind) if pd.notna(ind) else "未分类"
    del base
    print(f"[v2] panel array loaded elapsed={time.time()-t0:.0f}s", flush=True)
    # daily new features for all-A
    bd = con.execute(f"SELECT date, code, open, preclose, pctChg FROM read_parquet('{bars.as_posix()}')").df()
    bd["di"] = bd.date.map(dmap); bd["si"] = bd.code.map(smap); bd = bd.sort_values(["si", "di"])
    g = bd.groupby("si", sort=False)
    bd["max_ret_20"] = g["pctChg"].transform(lambda x: x.rolling(20, min_periods=10).max())
    bd["limit_up_20"] = g["pctChg"].transform(lambda x: (x >= 9.5).rolling(20, min_periods=10).mean())
    bd["gap_open_20"] = (bd["open"] / bd["preclose"] - 1).groupby(bd["si"]).transform(lambda x: x.rolling(20, min_periods=10).mean())
    for j, c in enumerate(["max_ret_20", "limit_up_20", "gap_open_20"], start=20):
        A[bd.di.to_numpy(), bd.si.to_numpy(), j] = bd[c].to_numpy()
    del bd
    # market / multi-condition channels
    dc = pd.read_csv(lake / "studies" / "bottom_triggers_v1" / "daily_conditions.csv", index_col=0)
    dc["hs300_ret60"] = dc.close.pct_change(60)
    c2 = sqlite3.connect(str(repo / "data" / "quant.db"))
    px = pd.read_sql_query("SELECT symbol,date,pct_chg FROM prices_daily WHERE symbol IN ('512800','510880','159915') ORDER BY symbol,date", c2); c2.close()
    piv = px.pivot(index="date", columns="symbol", values="pct_chg").sort_index() / 100.0
    defr = piv[["512800", "510880"]].mean(axis=1).add(1).cumprod().pct_change(60); gro = (1 + piv["159915"]).cumprod().pct_change(60)
    dc["style_spread60"] = defr - gro
    M = np.full((D, len(MKT_FEATURES)), np.nan, dtype=np.float32)
    for j, c in enumerate(MKT_FEATURES): M[:, j] = dc.reindex(dates)[c].to_numpy(dtype=np.float32)
    tr_mask = np.array([d <= "2022-12-31" for d in dates]); mu = np.nanmean(M[tr_mask], axis=0); sd = np.nanstd(M[tr_mask], axis=0); sd[sd == 0] = 1
    M = np.nan_to_num(np.clip((M - mu) / sd, -4, 4), nan=0.0)
    # all-A daily ranks (float16)
    print("[v2] computing all-A daily ranks ...", flush=True)
    R = np.zeros((D, S, len(STOCK_FEATURES)), dtype=np.float16)
    for d_ in range(D):
        Ad = A[d_]
        for j in range(Ad.shape[1]):
            x = Ad[:, j]; m = np.isfinite(x)
            if m.sum() > 30:
                R[d_, m, j] = ((pd.Series(x[m]).rank(pct=True).to_numpy() - 0.5) * 2.0).astype(np.float16)
    print(f"[v2] ranks done elapsed={time.time()-t0:.0f}s", flush=True)
    # monthly dates
    ds = pd.Series(dates, index=pd.to_datetime(dates)); month_ends = ds.groupby(pd.to_datetime(dates).to_period("M")).max().tolist()
    val_m = [d for d in month_ends if "2023-01-01" <= d <= "2023-12-31" and dmap[d] + 21 < D and dates[dmap[d] + 21] <= "2023-12-31"]
    oos_m = [d for d in month_ends if "2024-01-01" <= d <= "2026-11-30" and dmap[d] + 21 < D]
    train_m = [d for d in month_ends if "2020-01-01" <= d <= "2022-12-31" and dmap[d] + 21 < D and dates[dmap[d] + 21] <= "2022-12-31"]
    def make_set(sig: list[str]):
        out = {}
        for t in sig:
            ti = dmap[t]
            if ti < SEQ_LEN - 1 or ti + 21 >= D: continue
            seg = pct[ti + 2: ti + 22, :]; ok = np.isfinite(seg).sum(axis=0) >= 18
            label = np.prod(1 + np.nan_to_num(seg, nan=0.0) / 100.0, axis=0) - 1.0
            valid = (e[ti] > 0) & ok & np.isfinite(label) & (np.isfinite(A[ti]).sum(axis=1) >= 12)
            idx = np.where(valid)[0]
            if len(idx) < 100: continue
            y = label[idx] - label[idx].mean()
            Xs = R[ti - SEQ_LEN + 1: ti + 1, idx, :].transpose(1, 2, 0)
            Xm = np.broadcast_to(M[ti - SEQ_LEN + 1: ti + 1, :].T[None, :, :], (len(idx), len(MKT_FEATURES), SEQ_LEN))
            X = np.concatenate([np.nan_to_num(Xs, nan=0.0).astype(np.float32), Xm], axis=1).astype(np.float32)
            out[t] = {"X": torch.tensor(X), "y": torch.tensor(y.astype(np.float32)), "raw": label[idx], "n": len(idx), "idx": idx, "ti": ti}
        return out
    def make_infer(t: str):
        """Inference-only X for latest signal date (no forward label needed)."""
        ti = dmap[t]
        valid = (e[ti] > 0) & (np.isfinite(A[ti]).sum(axis=1) >= 12)
        idx = np.where(valid)[0]
        Xs = R[ti - SEQ_LEN + 1: ti + 1, idx, :].transpose(1, 2, 0)
        Xm = np.broadcast_to(M[ti - SEQ_LEN + 1: ti + 1, :].T[None, :, :], (len(idx), len(MKT_FEATURES), SEQ_LEN))
        X = np.concatenate([np.nan_to_num(Xs, nan=0.0).astype(np.float32), Xm], axis=1).astype(np.float32)
        return {"X": torch.tensor(X), "idx": idx, "ti": ti, "n": len(idx)}
    trset = make_set(train_m); vaset = make_set(val_m); ooset = make_set(oos_m)
    print(f"[v2] sets train={len(trset)} val={len(vaset)} oos={len(ooset)} avg_n={np.mean([v['n'] for v in trset.values()]):.0f} elapsed={time.time()-t0:.0f}s", flush=True)
    # save dataset stats
    # ---- train 3 TCN seeds ----
    def train_seed(seed):
        torch.manual_seed(seed); np.random.seed(seed)
        model = TCN(len(STOCK_FEATURES) + len(MKT_FEATURES), hidden=48, levels=3, drop=0.3).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2e-3)
        rng = np.random.default_rng(seed); best = (-1e9, None, 0)
        for ep in range(1, 31):
            model.train(); order = rng.permutation(len(train_m)); losses = []
            for ii in order:
                d = train_m[ii]; x = trset[d]["X"].cuda(); y = trset[d]["y"].cuda()
                x = x + 0.04 * torch.randn_like(x)
                opt.zero_grad(); sc = model(x); k = max(10, int(0.2 * len(sc)))
                top = torch.topk(sc, k).indices; w = torch.softmax(sc[top] / 0.2, dim=0); port = (w * y[top]).sum()
                loss = -port + 2e-3 * (sc ** 2).mean(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step(); losses.append(float(loss.detach().cpu()))
            if ep % 2 == 0 or ep == 1:
                model.eval(); exs = []; ics = []
                with torch.no_grad():
                    for d in val_m:
                        x = vaset[d]["X"].cuda(); y = vaset[d]["y"].cpu().numpy(); sc = model(x).cpu().numpy()
                        k = max(10, int(0.2 * len(sc))); top = np.argsort(-sc)[:k]; exs.append(float(y[top].mean())); ics.append(float(spearmanr(sc, y).statistic))
                ex = float(np.mean(exs)); ic = float(np.mean(ics))
                if ex > best[0]: best = (ex, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, ep)
        model.load_state_dict(best[1]); return model, best
    models = []
    for seed in (42, 43, 44):
        m, b = train_seed(seed); models.append(m); print(f"[v2] seed{seed} best_ep={b[2]} val_top20_ex={b[0]:+.2%}", flush=True)
    torch.save([m.state_dict() for m in models], outdir / "tcn_models.pt")
    def scores(dset):
        res = {}
        for d, v in dset.items():
            with torch.no_grad(): res[d] = np.mean([m(v["X"].cuda()).cpu().numpy() for m in models], axis=0)
        return res
    tr_scores = scores(trset); va_scores = scores(vaset); oos_scores = scores(ooset)
    # ---- GBDT ----
    Xtr = np.concatenate([trset[d]["X"][:, :, -1].numpy() for d in train_m]); ytr = np.concatenate([trset[d]["y"].numpy() for d in train_m])
    gb = HistGradientBoostingRegressor(max_iter=200, max_depth=3, learning_rate=0.05, l2_regularization=2.0, random_state=SEED).fit(Xtr, ytr)
    gb_va = {d: gb.predict(v["X"][:, :, -1].numpy()) for d, v in vaset.items()}
    gb_oos = {d: gb.predict(v["X"][:, :, -1].numpy()) for d, v in ooset.items()}
    # rank ensemble
    def rank(s): return pd.Series(s).rank(pct=True).to_numpy()
    ens_va = {d: 0.5 * rank(va_scores[d]) + 0.5 * rank(gb_va[d]) for d in val_m}
    ens_oos = {d: 0.5 * rank(oos_scores[d]) + 0.5 * rank(gb_oos[d]) for d in oos_m}
    # base rank score (same fixed signs)
    signs = {"range_20": -1, "vol_20": -1, "turn_20": -1, "ret_20": -1, "ret_60": -1, "ma60_gap": -1, "ma200_gap": -1,
             "bp": 1, "ep_ttm": 1, "roe_ttm": 1, "gross_margin": 1, "ocf_to_eps": 1, "revenue_yoy": 1, "net_profit_yoy": 1,
             "high_250_gap": 1, "rsi_14": -1, "amihud_20": 1, "mom_12_1": 1, "trend_align": 1, "vol_ratio": -1,
             "max_ret_20": -1, "limit_up_20": -1, "gap_open_20": 1}
    def base_scores(dset):
        return {d: np.mean([signs[c] * v["X"][:, j, -1].numpy() for j, c in enumerate(STOCK_FEATURES)], axis=0) for d, v in dset.items()}
    base_va = base_scores(vaset); base_oos = base_scores(ooset)
    # ---- portfolio: dynamic top500 high-liquidity at signal; top30; buffer45; industry cap30%; T+1; cost ----
    def run_portfolio(scores_map, month_dates, tag):
        old = []; rows = []
        for d in month_dates:
            v = vaset.get(d) or ooset.get(d)
            if v is None: continue
            ti = dmap[d]; idx = v["idx"]; sc = scores_map[d]
            # dynamic high-liquidity top500 at this signal
            elig_idx = idx; am = amt[ti, elig_idx]; top500 = elig_idx[np.argsort(-am)[:500]]
            pos = {int(g): i for i, g in enumerate(elig_idx)}
            sub = [g for g in top500 if int(g) in pos]
            order = sorted(sub, key=lambda g: -sc[pos[int(g)]]); gidx = np.array(order)
            rankmap = {int(g): r + 1 for r, g in enumerate(gidx)}; new = [g for g in old if g in rankmap and rankmap[g] <= 45][:30]
            indc = {}
            for g in new: indc[ind_stock[int(g)]] = indc.get(ind_stock[int(g)], 0) + 1
            for g in gidx:
                if len(new) >= 30: break
                if int(g) in new: continue
                nm = ind_stock[int(g)]
                if indc.get(nm, 0) >= 9: continue
                new.append(int(g)); indc[nm] = indc.get(nm, 0) + 1
            oldw = {int(g): 1 / len(old) for g in old} if old else {}; w = {int(g): 1 / len(new) for g in new}
            buy = sum(max(0, w.get(g, 0) - oldw.get(g, 0)) for g in set(w) | set(oldw)); sell = sum(max(0, oldw.get(g, 0) - w.get(g, 0)) for g in set(w) | set(oldw))
            cost = buy * 0.00075 + sell * 0.00125
            nxt = next((x for x in month_ends if x > d), None)
            if nxt is None or dmap[nxt] + 1 >= D: continue
            ni = dmap[nxt] + 1; seg = pct[ti + 2: ni + 1, :]; rr = np.prod(1 + np.nan_to_num(seg, nan=0.0) / 100.0, axis=0) - 1.0
            gross = float(np.mean([rr[g] for g in new])) if new else 0.0
            pool_ew = float(np.mean(rr[top500]))
            h0 = float(dc.reindex(dates).close.iloc[ti + 1]); h1 = float(dc.reindex(dates).close.iloc[ni]); hs_ret = h1 / h0 - 1
            rows.append({"date": d, "n": len(new), "gross": gross, "cost": cost, "net": (1 + gross) * (1 - cost) - 1,
                         "pool_ew": pool_ew, "hs300": hs_ret, "turnover": buy + sell,
                         "holdings": ",".join(codes[g] for g in new)})
            old = list(new)
        per = pd.DataFrame(rows)
        if per.empty: return {}
        per["excess_hs"] = per.net - per.hs300; per["excess_pool"] = per.net - per.pool_ew
        nav = (1 + per.net).cumprod()
        return {"period": tag, "months": len(per), "mean_net": round(float(per.net.mean()), 4), "mean_excess_hs": round(float(per.excess_hs.mean()), 4),
                "mean_excess_pool": round(float(per.excess_pool.mean()), 4),
                "ir_hs": round(float(per.excess_hs.mean() / per.excess_hs.std() * np.sqrt(12)), 2) if per.excess_hs.std() else None,
                "t_hs": round(float(per.excess_hs.mean() / per.excess_hs.std() * np.sqrt(len(per))), 2) if per.excess_hs.std() else None,
                "sharpe": round(float(per.net.mean() / per.net.std() * np.sqrt(12)), 2) if per.net.std() else None,
                "mdd": round(float((nav / nav.cummax() - 1).min()), 4), "avg_turnover": round(float(per.turnover.mean()), 2),
                "total_cost": round(float(per.cost.sum()), 4), "total_net": round(float(nav.iloc[-1] - 1), 4),
                "total_hs": round(float((1 + per.hs300).prod() - 1), 4), "total_pool": round(float((1 + per.pool_ew).prod() - 1), 4),
                "avg_n": round(float(per.n.mean()), 1), "detail": per.to_dict("records")}
    val_res = {k: run_portfolio(s, val_m, "2023") for k, s in [("tcn", va_scores), ("gbr", gb_va), ("ens", ens_va), ("base", base_va)]}
    oos_res = {k: run_portfolio(s, oos_m, "2024-2026") for k, s in [("tcn", oos_scores), ("gbr", gb_oos), ("ens", ens_oos), ("base", base_oos)]}
    print("\n[V2 VAL 2023]");
    for k, v in val_res.items(): print(k, {kk: vv for kk, vv in v.items() if kk != "detail"})
    print("\n[V2 OOS 2024-2026]")
    for k, v in oos_res.items(): print(k, {kk: vv for kk, vv in v.items() if kk != "detail"})
    # ---- extend to latest full-A trading day (2026-12-21): 2026-11-30 signal -> 12/1 close -> 12/21 close (MTD partial) ----
    latest_td = dates[-1]
    last_signal = "2026-11-30"
    ext_detail = None
    if last_signal in dmap and dmap[last_signal] + 1 < D:
        infer = make_infer(last_signal)
        with torch.no_grad():
            ext_sc = np.mean([m(infer["X"].cuda()).cpu().numpy() for m in models], axis=0)
        ti = dmap[last_signal]; idx = infer["idx"]; am = amt[ti, idx]; top500 = idx[np.argsort(-am)[:500]]
        pos = {int(g): i for i, g in enumerate(idx)}
        order = sorted([g for g in top500 if int(g) in pos], key=lambda g: -ext_sc[pos[int(g)]]); gidx = np.array(order)
        prev = [smap[c] for c in str(oos_res["tcn"]["detail"][-1]["holdings"]).split(",") if c in smap]
        rankmap = {int(g): r + 1 for r, g in enumerate(gidx)}
        new = [int(g) for g in prev if int(g) in rankmap and rankmap[int(g)] <= 45][:30]
        indc = {}
        for g in new: indc[ind_stock[g]] = indc.get(ind_stock[g], 0) + 1
        for g in gidx:
            if len(new) >= 30: break
            if int(g) in new: continue
            nm = ind_stock[int(g)]
            if indc.get(nm, 0) >= 9: continue
            new.append(int(g)); indc[nm] = indc.get(nm, 0) + 1
        oldw = {int(g): 1 / len(prev) for g in prev} if prev else {}; wt = {int(g): 1 / len(new) for g in new}
        buy = sum(max(0, wt.get(g, 0) - oldw.get(g, 0)) for g in set(wt) | set(oldw)); sell = sum(max(0, oldw.get(g, 0) - wt.get(g, 0)) for g in set(wt) | set(oldw))
        cost = buy * 0.00075 + sell * 0.00125
        ni = D - 1; seg = pct[ti + 2: ni + 1, :]; rr = np.prod(1 + np.nan_to_num(seg, nan=0.0) / 100.0, axis=0) - 1.0
        gross = float(np.mean([rr[g] for g in new])) if new else 0.0
        pool_ew = float(np.mean(rr[top500]))
        h0 = float(dc.reindex(dates).close.iloc[ti + 1]); h1 = float(dc.reindex(dates).close.iloc[ni]); hs_ret = h1 / h0 - 1
        ext_detail = {"date": last_signal, "n": len(new), "gross": gross, "cost": cost, "net": (1 + gross) * (1 - cost) - 1,
                      "pool_ew": pool_ew, "hs300": hs_ret, "turnover": buy + sell,
                      "holdings": ",".join(codes[g] for g in new), "partial": True, "end_date": latest_td,
                      "exec_date": dates[ti + 1]}
        print(f"[v2] latest MTD {ext_detail['exec_date']}->{latest_td}: net {ext_detail['net']:+.2%} hs {hs_ret:+.2%} pool {pool_ew:+.2%} n={len(new)}")
    # extended stats
    all_detail = pd.DataFrame(oos_res["tcn"]["detail"] + ([ext_detail] if ext_detail else []))
    all_detail["excess_hs"] = all_detail.net - all_detail.hs300; all_detail["excess_pool"] = all_detail.net - all_detail.pool_ew
    ext = {"months": len(all_detail), "full_months": len(oos_res["tcn"]["detail"]), "partial_months": 1 if ext_detail else 0,
           "total_net": round(float((1 + all_detail.net).prod() - 1), 4), "total_hs": round(float((1 + all_detail.hs300).prod() - 1), 4),
           "total_pool": round(float((1 + all_detail.pool_ew).prod() - 1), 4),
           "mean_net": round(float(all_detail.net.mean()), 4), "mean_excess_hs": round(float(all_detail.excess_hs.mean()), 4),
           "mean_excess_pool": round(float(all_detail.excess_pool.mean()), 4),
           "ir_hs": round(float(all_detail.excess_hs.mean() / all_detail.excess_hs.std() * np.sqrt(12)), 2),
           "mdd": round(float(((1 + all_detail.net).cumprod() / (1 + all_detail.net).cumprod().cummax() - 1).min()), 4),
           "latest_end_date": latest_td, "latest_signal": last_signal, "latest_detail": ext_detail}
    rep = {"generated_at": now_iso(), "type": "TCN strategy v2 comprehensive enhancement",
           "upgrades": ["train on ALL-A eligible monthly (~4k names/date; 148k-ish samples) instead of fixed 500 pool", "dynamic high-liquidity top500 pool at each signal; top30; buffer45; industry cap30%", "3 TCN seeds (42/43/44) + GBDT baseline + 50/50 rank ensemble", "23 stock features + 7 market/multi-condition channels, T=30; same conditions"],
           "train": "monthly 2020-2022", "val": "monthly 2023", "oos": "monthly 2024-01~2026-10 signals, holds to 2026-11-30 (34 months)", "loss": "top20% softmax excess; no cost in training",
           "portfolio": "dynamic top500 amount20; top30; buffer45; industry cap30%; equal weight; T+1; cost 7.5/12.5bp; no leverage",
           "val_2023": val_res, "oos_2024_2026": oos_res, "oos_extended": ext,
           "caveats": ["all-A training + high-liq evaluation is a distribution shift; documented", "industry static latest known (not daily PIT) for portfolio cap", "monthly training only 36 dates; 3 seeds; 34-month OOS", "no capacity/impact; no limit/suspend execution model; OOS read once (no tuning)"]}
    write_json(outdir / "report.json", rep)
    print("saved", outdir, "elapsed", round(time.time() - t0, 0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
