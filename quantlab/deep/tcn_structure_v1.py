"""Structure-conditioned TCN pilot (paper-grounded).

Market regimes (PIT, at signal close):
  vol_high: HS300 20d realized vol > train-period median (Moreira & Muir 2017 vol-managed)
  trend_down: HS300 close <= MA200 (Moskowitz, Ooi & Pedersen 2012 time-series momentum)
  4 regimes = vol_low/high × trend_up/down.
Model: TCN (Bai, Kolter & Koltun 2018) + FiLM conditioning (Perez et al. 2018).
Features: v2 audited feature set only: 23 self stock factors + 7 market channels. NO user factors (Alpha183 leak removed).
Labels/portfolio: 20d excess, top20% loss, monthly dynamic high-liq top500 -> top30; 3 seeds 42-44; val 2023; OOS 2024-2026.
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
from scipy.stats import spearmanr

from ..config import load_settings
from ..utils import now_iso, write_json
from .tcn_strategy_v1 import CausalBlock, STOCK_FEATURES, MKT_FEATURES, SEQ_LEN

ALL_STOCK = STOCK_FEATURES
ALL_MKT = MKT_FEATURES
SEEDS = (42, 43, 44)


class TCNFiLM(nn.Module):
    def __init__(self, nf, hidden=48, levels=3, drop=0.3, nreg=4):
        super().__init__(); self.inp = nn.Conv1d(nf, hidden, 1)
        self.blocks = nn.ModuleList([CausalBlock(hidden, hidden, 3, 2 ** i, drop) for i in range(levels)])
        self.head = nn.Linear(hidden, 1); self.levels = levels; self.hidden = hidden
        self.film_g = nn.Embedding(nreg, levels * hidden); self.film_b = nn.Embedding(nreg, levels * hidden)
        nn.init.zeros_(self.film_g.weight); nn.init.zeros_(self.film_b.weight)
    def forward(self, x, reg):
        h = self.inp(x); gg = self.film_g(reg).view(len(x), self.levels, self.hidden); bb = self.film_b(reg).view(len(x), self.levels, self.hidden)
        for i, b in enumerate(self.blocks):
            h = b(h); h = h * (1 + gg[:, i, :, None]) + bb[:, i, :, None]
        return self.head(h[:, :, -1]).squeeze(-1)


def main() -> int:
    t0 = time.time(); torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    s = load_settings(); repo = Path(s["paths"].root); lake = repo / "data_lake"; out = lake / "studies" / "deep_tcn_structure_v1"; out.mkdir(parents=True, exist_ok=True)
    panel = lake / "factors" / "fullA_v1" / "factor_panel.parquet"; bars = lake / "curated" / "daily_bars.parquet"
    con = duckdb.connect(); con.execute("SET threads=8"); con.execute("SET memory_limit='10GB'")
    dates = [str(x[0]) for x in con.execute(f"SELECT DISTINCT date FROM read_parquet('{panel}') ORDER BY date").fetchall()]; D = len(dates); dmap = {d: i for i, d in enumerate(dates)}
    codes = [str(x[0]) for x in con.execute(f"SELECT DISTINCT code FROM read_parquet('{panel}') ORDER BY code").fetchall()]; S = len(codes); smap = {c: i for i, c in enumerate(codes)}
    base = con.execute(f"""
        SELECT p.date, p.code, p.eligible_ic, p.pctChg, p.amount_20, p.industry,
               {', '.join(STOCK_FEATURES[:17])}, p.ret_250 - p.ret_20 AS mom_12_1,
               (CASE WHEN p.ma20_gap>0 THEN 1 ELSE 0 END + CASE WHEN p.ma60_gap>0 THEN 1 ELSE 0 END + CASE WHEN p.ma200_gap>0 THEN 1 ELSE 0 END)::DOUBLE AS trend_align,
               p.vol_20 / NULLIF(p.vol_60,0) AS vol_ratio
        FROM read_parquet('{panel}') p
    """).df()
    base["di"] = base.date.map(dmap); base["si"] = base.code.map(smap)
    nstock = len(ALL_STOCK); A = np.full((D, S, nstock), np.nan, dtype=np.float32); e = np.zeros((D, S), dtype=np.float32); pct = np.full((D, S), np.nan, dtype=np.float32); amt = np.full((D, S), np.nan, dtype=np.float32)
    di = base.di.to_numpy(); si = base.si.to_numpy(); e[di, si] = base.eligible_ic.to_numpy(); pct[di, si] = base.pctChg.to_numpy(); amt[di, si] = base.amount_20.to_numpy()
    for j, c in enumerate(STOCK_FEATURES[:20]): A[di, si, j] = base[c].to_numpy()
    ind_stock = np.array(["未分类"] * S, dtype=object)
    for c, ind in base[["code", "industry"]].drop_duplicates("code", keep="last").itertuples(index=False):
        ind_stock[smap[c]] = str(ind) if pd.notna(ind) else "未分类"
    del base
    bd = con.execute(f"SELECT date, code, open, preclose, pctChg FROM read_parquet('{bars.as_posix()}')").df()
    bd["di"] = bd.date.map(dmap); bd["si"] = bd.code.map(smap); bd = bd.sort_values(["si", "di"]); g = bd.groupby("si", sort=False)
    bd["max_ret_20"] = g["pctChg"].transform(lambda x: x.rolling(20, min_periods=10).max()); bd["limit_up_20"] = g["pctChg"].transform(lambda x: (x >= 9.5).rolling(20, min_periods=10).mean()); bd["gap_open_20"] = (bd["open"] / bd["preclose"] - 1).groupby(bd["si"]).transform(lambda x: x.rolling(20, min_periods=10).mean())
    for j, c in enumerate(["max_ret_20", "limit_up_20", "gap_open_20"], start=20): A[bd.di.to_numpy(), bd.si.to_numpy(), j] = bd[c].to_numpy()
    del bd
    dc = pd.read_csv(lake / "studies" / "bottom_triggers_v1" / "daily_conditions.csv", index_col=0); dc["hs300_ret60"] = dc.close.pct_change(60)
    c2 = sqlite3.connect(str(repo / "data" / "quant.db")); px = pd.read_sql_query("SELECT symbol,date,pct_chg FROM prices_daily WHERE symbol IN ('512800','510880','159915') ORDER BY symbol,date", c2); c2.close()
    piv = px.pivot(index="date", columns="symbol", values="pct_chg").sort_index() / 100.0; defr = piv[["512800", "510880"]].mean(axis=1).add(1).cumprod().pct_change(60); gro = (1 + piv["159915"]).cumprod().pct_change(60); dc["style_spread60"] = defr - gro
    M = np.full((D, len(ALL_MKT)), np.nan, dtype=np.float32)
    for j, c in enumerate(ALL_MKT): M[:, j] = dc.reindex(dates)[c].to_numpy(dtype=np.float32)
    tr_mask = np.array([d <= "2022-12-31" for d in dates]); mu = np.nanmean(M[tr_mask], axis=0); sd = np.nanstd(M[tr_mask], axis=0); sd[sd == 0] = 1; M = np.nan_to_num(np.clip((M - mu) / sd, -4, 4), nan=0.0)
    # PIT market regimes: vol high relative to TRAIN median; trend above/below MA200
    mkt_ret = dc.close.pct_change(); vol20 = mkt_ret.rolling(20).std() * np.sqrt(252); ma200 = dc.close.rolling(200, min_periods=100).mean(); trend_up = (dc.close > ma200)
    vol_thr = float(vol20[dc.index <= "2022-12-31"].median()); vol_hi = vol20 > vol_thr
    reg = (vol_hi.astype(int) * 2 + (~trend_up).astype(int)).reindex(dates).ffill().fillna(0).astype(int).to_numpy()
    reg_names = ["低波-上行", "低波-下行", "高波-上行", "高波-下行"]
    print(f"[struct] data loaded; vol_thr={vol_thr:.3f}; regime counts all={np.bincount(reg,minlength=4).tolist()}", flush=True)
    print(f"[struct] computing {nstock} stock ranks", flush=True)
    R = np.zeros((D, S, nstock), dtype=np.float16)
    for d_ in range(D):
        Ad = A[d_]
        for j in range(nstock):
            x = Ad[:, j]; m = np.isfinite(x)
            if m.sum() > 30: R[d_, m, j] = ((pd.Series(x[m]).rank(pct=True).to_numpy() - 0.5) * 2.0).astype(np.float16)
    print(f"[struct] ranks done elapsed={time.time()-t0:.0f}s", flush=True)
    month_ends = pd.Series(dates, index=pd.to_datetime(dates)).groupby(pd.to_datetime(dates).to_period("M")).max().tolist()
    train_m = [d for d in month_ends if "2020-01-01" <= d <= "2022-12-31" and dmap[d] + 21 < D]
    val_m = [d for d in month_ends if "2023-01-01" <= d <= "2023-12-31" and dmap[d] + 21 < D and dates[dmap[d] + 21] <= "2023-12-31"]
    oos_m = [d for d in month_ends if "2024-01-01" <= d <= "2026-11-30" and dmap[d] + 21 < D]
    def make_set(sig):
        out_ = {}
        for t in sig:
            ti = dmap[t]; valid = (e[ti] > 0) & (np.isfinite(A[ti]).sum(axis=1) >= 12); seg = pct[ti + 2: ti + 22, :]; ok = np.isfinite(seg).sum(axis=0) >= 18
            lab = np.prod(1 + np.nan_to_num(seg, nan=0.0) / 100.0, axis=0) - 1.0; valid &= ok & np.isfinite(lab); idx = np.where(valid)[0]
            if len(idx) < 100: continue
            z = lab[idx]; yy = z - z.mean(); Xs = R[ti - SEQ_LEN + 1: ti + 1, idx, :].transpose(1, 2, 0); Xm = np.broadcast_to(M[ti - SEQ_LEN + 1: ti + 1, :].T[None, :, :], (len(idx), len(ALL_MKT), SEQ_LEN))
            X = np.concatenate([np.nan_to_num(Xs, nan=0.0).astype(np.float32), Xm], axis=1).astype(np.float32); out_[t] = {"X": torch.tensor(X), "y20": torch.tensor(yy.astype(np.float32)), "idx": idx, "ti": ti}
        return out_
    trset = make_set(train_m); vaset = make_set(val_m); ooset = make_set(oos_m)
    print(f"[struct] sets train={len(trset)} val={len(vaset)} oos={len(ooset)}", flush=True)
    def train_seed(seed):
        torch.manual_seed(seed); np.random.seed(seed); model = TCNFiLM(nstock + len(ALL_MKT), 48, 3, 0.3, 4).cuda(); opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2e-3)
        rng = np.random.default_rng(seed); best = (-1e9, None, 0); bad = 0
        for ep in range(1, 31):
            model.train(); order = rng.permutation(len(train_m)); losses = []
            for ii in order:
                d = train_m[ii]; x = trset[d]["X"].cuda(); y = trset[d]["y20"].cuda(); r = torch.full((len(y),), int(reg[dmap[d]]), dtype=torch.long, device="cuda"); x = x + 0.04 * torch.randn_like(x)
                opt.zero_grad(); sc = model(x, r); k = max(10, int(0.2 * len(sc))); top = torch.topk(sc, k).indices; w = torch.softmax(sc[top] / 0.2, dim=0); loss = -(w * y[top]).sum() + 2e-3 * (sc ** 2).mean()
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step(); losses.append(float(loss.detach().cpu()))
            if ep % 2 == 0 or ep == 1:
                model.eval(); exs = []
                with torch.no_grad():
                    for d in val_m:
                        r = torch.full((len(vaset[d]["y20"]),), int(reg[dmap[d]]), dtype=torch.long, device="cuda"); sc = model(vaset[d]["X"].cuda(), r).cpu().numpy(); yy = vaset[d]["y20"].numpy(); k = max(10, int(0.2 * len(sc))); exs.append(float(yy[np.argsort(-sc)[:k]].mean()))
                ex = float(np.mean(exs));
                if ex > best[0]: best = (ex, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, ep); bad = 0
                else:
                    bad += 1
                    if bad >= 6: break
        model.load_state_dict(best[1]); print(f"[struct] seed{seed} best_ep={best[2]} val_top20_ex={best[0]:+.2%}", flush=True); return model, best
    models = []
    for seed in SEEDS:
        m, b = train_seed(seed); models.append(m)
    def scores_for(ds):
        res = {}
        with torch.no_grad():
            for d, v in ds.items():
                r = torch.full((len(v["y20"]),), int(reg[dmap[d]]), dtype=torch.long, device="cuda"); res[d] = np.mean([m(v["X"].cuda(), r).cpu().numpy() for m in models], axis=0)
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
    print("\n[STRUCT VAL]", {k: v for k, v in val_res.items() if k != "detail"}, flush=True)
    print("[STRUCT OOS]", {k: v for k, v in oos_res.items() if k != "detail"}, flush=True)
    v2 = json.loads((lake / "studies" / "deep_tcn_strategy_v2" / "report.json").read_text(encoding="utf-8"))
    rep = {"generated_at": now_iso(), "type": "Paper-grounded structure-conditioned TCN pilot: market regime FiLM (v2 features only, no user factors/Alpha183)",
           "paper_basis": {"regime": "Moreira & Muir (2017) volatility-managed; Moskowitz, Ooi & Pedersen (2012) time-series momentum; Hamilton (1989) regime state", "architecture": "TCN Bai, Kolter & Koltun (2018); FiLM Perez et al. (2018)", "labels": "20d excess (v2 baseline)"},
           "features": ALL_STOCK, "market_channels": ALL_MKT, "n_features": nstock + len(ALL_MKT), "n_stock": nstock, "n_market": len(ALL_MKT),
           "regime": {"def": "vol_high = HS300 20d vol > train median; trend_down = close <= MA200", "vol_threshold": round(vol_thr, 4), "names": reg_names, "counts_all": np.bincount(reg, minlength=4).tolist(), "counts_train_months": np.bincount([reg[dmap[d]] for d in train_m], minlength=4).tolist(), "counts_oos_months": np.bincount([reg[dmap[d]] for d in oos_m], minlength=4).tolist()},
           "seeds": list(SEEDS), "val_2023": val_res, "oos_2024_2026": oos_res,
           "v2_reference": {"oos_total": v2["oos_2024_2026"]["tcn"]["total_net"], "ir": v2["oos_2024_2026"]["tcn"]["ir_hs"], "mdd": v2["oos_2024_2026"]["tcn"]["mdd"], "val": v2["val_2023"]["tcn"]["total_net"]},
           "caveats": ["Pilot: v2 features only (23 stock +7 market); no user factors/GQ/Alpha183; audited baseline v2.", "Regimes are simple PIT rules (vol/trend), not HMM; 4 states; no stock-structure clusters yet.", "3 seeds; monthly 36 train cross-sections; OOS read once; no walk-forward; no capacity/limit-up/suspend.", "FiLM initialized to identity (gamma/beta zero); could overfit small regime samples.", "Research only; not investment advice."]}
    write_json(out / "report.json", rep)
    print("saved", out / "report.json", "elapsed", round(time.time() - t0, 0), flush=True); return 0


if __name__ == "__main__":
    raise SystemExit(main())
