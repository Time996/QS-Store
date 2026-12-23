"""TCN strategy v1: high-liquidity pool, weekly training, monthly portfolio evaluation.

Pool: 500 most-liquid stocks at 2019-01-02 (fixed, high-liquidity universe).
Input: 23 stock factor ranks + 7 market/multi-condition channels, T=30 days.
Train weekly 2020-2022, validate 2023, OOS 2024-2026 (monthly portfolios, T+1).
Portfolio loss: top20% softmax excess return; 2 seeds; cost in backtest.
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
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor

from ..config import load_settings
from ..utils import now_iso, write_json


STOCK_FEATURES = ["range_20", "vol_20", "turn_20", "ret_20", "ret_60", "ma60_gap", "ma200_gap", "bp", "ep_ttm",
                  "roe_ttm", "gross_margin", "ocf_to_eps", "revenue_yoy", "net_profit_yoy", "high_250_gap",
                  "rsi_14", "amihud_20", "mom_12_1", "trend_align", "vol_ratio", "max_ret_20", "limit_up_20", "gap_open_20"]
MKT_FEATURES = ["hs300_ret60", "below200", "dd252", "rsi14", "breadth20", "amt_z", "style_spread60"]
SEQ_LEN = 30
N_STOCKS = 500
SEED = 42


class CausalBlock(nn.Module):
    def __init__(self, cin, cout, k=3, d=1, drop=0.3):
        super().__init__(); self.pad = (k - 1) * d
        self.conv1 = nn.Conv1d(cin, cout, k); self.norm1 = nn.GroupNorm(4, cout)
        self.conv2 = nn.Conv1d(cout, cout, k); self.norm2 = nn.GroupNorm(4, cout)
        self.down = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity(); self.drop = nn.Dropout(drop)
    def forward(self, x):
        h = F.pad(x, (self.pad, 0)); h = self.conv1(h); h = self.norm1(h); h = F.gelu(h); h = self.drop(h)
        h = F.pad(h, (self.pad, 0)); h = self.conv2(h); h = self.norm2(h)
        h = h[:, :, -x.size(-1):] + self.down(x)
        return self.drop(F.gelu(h))


class TCN(nn.Module):
    def __init__(self, nf, hidden=32, levels=2, drop=0.3):
        super().__init__(); self.inp = nn.Conv1d(nf, hidden, 1)
        self.blocks = nn.ModuleList([CausalBlock(hidden, hidden, 3, 2 ** i, drop) for i in range(levels)])
        self.head = nn.Linear(hidden, 1)
    def forward(self, x):
        h = self.inp(x)
        for b in self.blocks: h = b(h)
        return self.head(h[:, :, -1]).squeeze(-1)


def _metrics(r: pd.Series) -> dict:
    if len(r) == 0: return {}
    nav = (1 + r).cumprod()
    return {"months": int(len(r)), "total": round(float(nav.iloc[-1] - 1), 4), "mean_month": round(float(r.mean()), 4),
            "t": round(float(r.mean() / r.std() * np.sqrt(len(r))), 2) if r.std() else None,
            "sharpe": round(float(r.mean() / r.std() * np.sqrt(12)), 2) if r.std() else None,
            "mdd": round(float((nav / nav.cummax() - 1).min()), 4)}


def main() -> int:
    torch.manual_seed(SEED); np.random.seed(SEED)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    s = load_settings(); repo = Path(s["paths"].root); lake = repo / "data_lake"
    panel = lake / "factors" / "fullA_v1" / "factor_panel.parquet"; bars = lake / "curated" / "daily_bars.parquet"
    outdir = lake / "studies" / "deep_tcn_strategy_v1"; outdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); con = duckdb.connect(); con.execute("SET threads=8"); con.execute("SET memory_limit='10GB'")
    dates = [str(x[0]) for x in con.execute(f"SELECT DISTINCT date FROM read_parquet('{panel}') ORDER BY date").fetchall()]
    dmap = {d: i for i, d in enumerate(dates)}; D = len(dates)
    pool = con.execute(f"""SELECT code, avg(amount_20) a FROM read_parquet('{panel}') WHERE date='2019-01-02' AND eligible_ic=1 GROUP BY code ORDER BY a DESC, code ASC LIMIT {N_STOCKS}""").df()
    stocks = pool.code.tolist(); smap = {c: i for i, c in enumerate(stocks)}; S = len(stocks)
    con.register("stk", pd.DataFrame({"code": stocks}))
    # panel features
    base = con.execute(f"""
        SELECT p.date, p.code, p.eligible_ic, p.pctChg, p.industry,
               {', '.join(STOCK_FEATURES[:17])},
               p.ret_250 - p.ret_20 AS mom_12_1,
               (CASE WHEN p.ma20_gap>0 THEN 1 ELSE 0 END + CASE WHEN p.ma60_gap>0 THEN 1 ELSE 0 END + CASE WHEN p.ma200_gap>0 THEN 1 ELSE 0 END)::DOUBLE AS trend_align,
               p.vol_20 / NULLIF(p.vol_60,0) AS vol_ratio
        FROM read_parquet('{panel}') p JOIN stk USING(code)
    """).df()
    base["di"] = base.date.map(dmap); base["si"] = base.code.map(smap)
    A = np.full((D, S, len(STOCK_FEATURES)), np.nan, dtype=np.float32)
    e = np.zeros((D, S), dtype=np.float32); pct = np.full((D, S), np.nan, dtype=np.float32)
    ind = np.empty((D, S), dtype=object)
    for r in base[["di", "si", "industry"]].itertuples(index=False):
        ind[int(r.di), int(r.si)] = str(r.industry) if pd.notna(r.industry) else None
    # forward-fill PIT industry per stock; fallback 未分类 (early dates before first report)
    for s_ in range(S):
        ser = pd.Series(ind[:, s_]).ffill()
        ind[:, s_] = ser.fillna("未分类").to_numpy()
    di = base.di.to_numpy(); si = base.si.to_numpy()
    e[di, si] = base.eligible_ic.to_numpy(); pct[di, si] = base.pctChg.to_numpy()
    for j, c in enumerate(STOCK_FEATURES[:20]): A[di, si, j] = base[c].to_numpy()
    # new daily features from bars (max_ret_20, limit_up_20, gap_open_20)
    bd = con.execute(f"SELECT date, code, open, preclose, pctChg FROM read_parquet('{bars.as_posix()}') JOIN stk USING(code)").df()
    bd["di"] = bd.date.map(dmap); bd["si"] = bd.code.map(smap); bd = bd.sort_values(["si", "di"])
    g = bd.groupby("si", sort=False)
    bd["max_ret_20"] = g["pctChg"].transform(lambda x: x.rolling(20, min_periods=10).max())
    bd["limit_up_20"] = g["pctChg"].transform(lambda x: (x >= 9.5).rolling(20, min_periods=10).mean())
    bd["gap_open_20"] = (bd["open"] / bd["preclose"] - 1).groupby(bd["si"]).transform(lambda x: x.rolling(20, min_periods=10).mean())
    for j, c in enumerate(["max_ret_20", "limit_up_20", "gap_open_20"], start=20):
        A[bd.di.to_numpy(), bd.si.to_numpy(), j] = bd[c].to_numpy()
    # market / multi-condition channels
    dc = pd.read_csv(lake / "studies" / "bottom_triggers_v1" / "daily_conditions.csv", index_col=0)
    dc["hs300_ret60"] = dc.close.pct_change(60)
    c2 = sqlite3.connect(str(repo / "data" / "quant.db"))
    px = pd.read_sql_query("SELECT symbol,date,pct_chg FROM prices_daily WHERE symbol IN ('512800','510880','159915') ORDER BY symbol,date", c2); c2.close()
    piv = px.pivot(index="date", columns="symbol", values="pct_chg").sort_index() / 100.0
    defr = piv[["512800", "510880"]].mean(axis=1).add(1).cumprod().pct_change(60)
    gro = (1 + piv["159915"]).cumprod().pct_change(60)
    dc["style_spread60"] = defr - gro
    M = np.full((D, len(MKT_FEATURES)), np.nan, dtype=np.float32)
    for j, c in enumerate(MKT_FEATURES):
        M[:, j] = dc.reindex(dates)[c].to_numpy(dtype=np.float32)
    # normalize market features using 2019-2022 stats
    tr_mask = np.array([d <= "2022-12-31" for d in dates])
    mu = np.nanmean(M[tr_mask], axis=0); sd = np.nanstd(M[tr_mask], axis=0); sd[sd == 0] = 1
    M = np.clip((M - mu) / sd, -4, 4); M = np.nan_to_num(M, nan=0.0)
    print(f"[tcn-v1] base loaded {len(base):,} rows pool={S} dates={D} elapsed={time.time()-t0:.0f}s", flush=True)
    # daily ranks within fixed pool (causal)
    R = np.zeros_like(A)
    for d_ in range(D):
        for j in range(A.shape[2]):
            x = A[d_, :, j]; m = np.isfinite(x)
            if m.sum() > 30:
                R[d_, m, j] = (pd.Series(x[m]).rank(pct=True).to_numpy() - 0.5) * 2.0
    # labels and dataset builder
    def make_set(sig_dates: list[str]):
        out = {}
        for t in sig_dates:
            ti = dmap[t]
            if ti < SEQ_LEN - 1 or ti + 21 >= D: continue
            seg = pct[ti + 2: ti + 22, :]
            ok = np.isfinite(seg).sum(axis=0) >= 18
            label = np.prod(1 + np.nan_to_num(seg, nan=0.0) / 100.0, axis=0) - 1.0
            valid = (e[ti] > 0) & ok & np.isfinite(A[ti, :, 0]) & np.isfinite(label) & (np.isfinite(A[ti]).sum(axis=1) >= 12)
            idx = np.where(valid)[0]
            if len(idx) < 80: continue
            y = label[idx] - label[idx].mean()
            Xs = R[ti - SEQ_LEN + 1: ti + 1, idx, :].transpose(1, 2, 0)  # n,F,T
            Xm = np.broadcast_to(M[ti - SEQ_LEN + 1: ti + 1, :].T[None, :, :], (len(idx), len(MKT_FEATURES), SEQ_LEN))
            X = np.concatenate([np.nan_to_num(Xs, nan=0.0), Xm], axis=1).astype(np.float32)
            out[t] = {"X": torch.tensor(X, device="cuda"), "y": torch.tensor(y.astype(np.float32), device="cuda"),
                      "raw": label[idx], "n": len(idx), "idx": idx, "ti": ti}
        return out
    # weekly signal grid: every 5 trading days; monthly grid for portfolio
    start_i = next(i for i, d in enumerate(dates) if d >= "2020-01-02")
    weekly_idx = list(range(start_i, D - 21, 5))
    weekly_dates = [dates[i] for i in weekly_idx]
    train_dates = [d for d in weekly_dates if d <= "2022-12-31" and dates[dmap[d] + 21] <= "2022-12-31"]
    val_dates = [d for d in weekly_dates if "2023-01-01" <= d <= "2023-12-31" and dates[dmap[d] + 21] <= "2023-12-31"]
    # monthly dates
    ds = pd.Series(dates, index=pd.to_datetime(dates))
    month_ends = ds.groupby(pd.to_datetime(dates).to_period("M")).max().tolist()
    val_m = [d for d in month_ends if "2023-01-01" <= d <= "2023-12-31" and dmap[d] + 21 < D and dates[dmap[d] + 21] <= "2023-12-31"]
    oos_m = [d for d in month_ends if "2024-01-01" <= d <= "2026-11-30" and dmap[d] + 21 < D]
    trset = make_set(train_dates); vaset = make_set(val_dates); vamset = make_set(val_m); ooset = make_set(oos_m)
    print(f"[tcn-v1] sets train={len(trset)}/{len(train_dates)} valW={len(vaset)}/{len(val_dates)} valM={len(vamset)} oosM={len(ooset)} avg_n={np.mean([v['n'] for v in trset.values()]):.0f} elapsed={time.time()-t0:.0f}s", flush=True)
    # Save arrays/stats for debugging
    # Train TCN (2 seeds)
    def train_seed(seed):
        torch.manual_seed(seed); np.random.seed(seed)
        model = TCN(len(STOCK_FEATURES) + len(MKT_FEATURES), hidden=32, levels=2, drop=0.3).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2e-3)
        rng = np.random.default_rng(seed); best = (-1e9, None, 0); hist = []
        for ep in range(1, 36):
            model.train(); order = rng.permutation(len(trset)); losses = []
            for ii in order:
                d = train_dates[ii]; x, y = trset[d]["X"], trset[d]["y"]
                x = x + 0.04 * torch.randn_like(x)
                opt.zero_grad(); sc = model(x); k = max(10, int(0.2 * len(sc)))
                top = torch.topk(sc, k).indices; w = torch.softmax(sc[top] / 0.2, dim=0)
                port = (w * y[top]).sum(); loss = -port + 2e-3 * (sc ** 2).mean()
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step(); losses.append(float(loss.detach().cpu()))
            if ep % 2 == 0 or ep == 1:
                model.eval(); exs = []; ics = []
                with torch.no_grad():
                    for d in val_dates:
                        x, y = vaset[d]["X"], vaset[d]["y"]; sc = model(x).cpu().numpy(); yy = y.cpu().numpy()
                        k = max(10, int(0.2 * len(sc))); top = np.argsort(-sc)[:k]
                        exs.append(float(yy[top].mean())); ics.append(float(spearmanr(sc, yy).statistic))
                ex = float(np.mean(exs)); ic = float(np.mean(ics)); hist.append({"ep": ep, "loss": np.mean(losses), "val_ic": ic, "val_ex": ex})
                if ex > best[0]: best = (ex, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, ep)
        model.load_state_dict(best[1]); return model, best, hist
    models = []
    for seed in (42, 43):
        m, best, hist = train_seed(seed)
        models.append(m); print(f"[tcn-v1] seed{seed} best_ep={best[2]} val_weekly_top20_ex={best[0]:+.2%}", flush=True)
    def scores_for(dset, models):
        # return dict date -> score np array
        res = {}
        for d, v in dset.items():
            with torch.no_grad():
                sc = np.mean([m(v["X"]).cpu().numpy() for m in models], axis=0)
            res[d] = sc
        return res
    tr_scores = scores_for(trset, models); va_scores = scores_for(vaset, models); vam_scores = scores_for(vamset, models); oos_scores = scores_for(ooset, models)
    # Baseline rank composite + GBDT
    signs = {"range_20": -1, "vol_20": -1, "turn_20": -1, "ret_20": -1, "ret_60": -1, "ma60_gap": -1, "ma200_gap": -1,
             "bp": 1, "ep_ttm": 1, "roe_ttm": 1, "gross_margin": 1, "ocf_to_eps": 1, "revenue_yoy": 1, "net_profit_yoy": 1,
             "high_250_gap": 1, "rsi_14": -1, "amihud_20": 1, "mom_12_1": 1, "trend_align": 1, "vol_ratio": -1,
             "max_ret_20": -1, "limit_up_20": -1, "gap_open_20": 1, "mkt": 0}
    nstock = len(STOCK_FEATURES)
    def base_scores(dset):
        res = {}
        for d, v in dset.items():
            X = v["X"].cpu().numpy()
            sc = np.mean([signs[c] * X[:, j, -1] for j, c in enumerate(STOCK_FEATURES)], axis=0)
            res[d] = sc
        return res
    # GBDT baseline
    Xtr = np.concatenate([trset[d]["X"][:, :, -1].cpu().numpy() for d in train_dates]); ytr = np.concatenate([trset[d]["y"].cpu().numpy() for d in train_dates])
    gb = HistGradientBoostingRegressor(max_iter=150, max_depth=3, learning_rate=0.05, l2_regularization=2.0, random_state=SEED).fit(Xtr, ytr)
    gb_scores = {d: gb.predict(v["X"][:, :, -1].cpu().numpy()) for d, v in {**vaset, **vamset, **ooset}.items()}
    # ---------------- monthly portfolio backtest ----------------
    con.execute("SET threads=4")
    # industry for portfolio cap: latest static ind from base; equal weight; top30; buffer45; cap30%
    def run_portfolio(scores, month_dates, tag):
        old = []; rows = []
        allm = [d for d in month_ends if d in scores]
        for i, d in enumerate(month_dates):
            v = (vamset if d in vamset else ooset if d in ooset else {}).get(d)
            if v is None: continue
            idx = v["idx"]; sc = scores[d]; k = 30
            order = np.argsort(-sc)
            # map local index -> global stock index
            gidx = idx[order]; rank = {int(g): r + 1 for r, g in enumerate(gidx)}
            oldg = [int(g) for g in old]
            new = [g for g in oldg if g in rank and rank[g] <= 45][:k]
            ti0 = dmap[d]; ind_t = ind[ti0]
            indc = {}
            for g in new: indc[ind_t[g]] = indc.get(ind_t[g], 0) + 1
            for g in gidx:
                if len(new) >= k: break
                if int(g) in new: continue
                nm = ind_t[int(g)]
                if indc.get(nm, 0) >= 9: continue
                new.append(int(g)); indc[nm] = indc.get(nm, 0) + 1
            oldw = {g: 1 / len(old) for g in old} if old else {}; w = {g: 1 / len(new) for g in new} if new else {}
            buy = sum(max(0, w.get(g, 0) - oldw.get(g, 0)) for g in set(w) | set(oldw))
            sell = sum(max(0, oldw.get(g, 0) - w.get(g, 0)) for g in set(w) | set(oldw))
            cost = buy * 0.00075 + sell * 0.00125
            # return: exec t+1 close -> next month's t+1 close
            ti = dmap[d]
            nxt = next((x for x in month_ends if x > d), None)
            if nxt is None or dmap[nxt] + 1 >= D: continue
            ni = dmap[nxt] + 1
            seg = pct[ti + 2: ni + 1, :]
            rr = np.prod(1 + np.nan_to_num(seg, nan=0.0) / 100.0, axis=0) - 1.0
            gross = float(np.mean([rr[g] for g in new])) if new else 0.0
            pool_ew = float(np.mean(rr[idx]))
            # HS300 return same window
            h0 = float(dc.reindex(dates).close.iloc[ti + 1]); h1 = float(dc.reindex(dates).close.iloc[ni])
            bench = h1 / h0 - 1
            rows.append({"date": d, "n": len(new), "gross": gross, "cost": cost, "net": (1 + gross) * (1 - cost) - 1,
                         "pool_ew": pool_ew, "hs300": bench, "turnover": buy + sell,
                         "holdings": ",".join(stocks[g] for g in new)})
            old = new
        per = pd.DataFrame(rows)
        if per.empty: return {}
        per["excess_hs"] = per.net - per.hs300; per["excess_pool"] = per.net - per.pool_ew
        return {"period": tag, "months": len(per), "mean_net": round(per.net.mean(), 4), "mean_excess_hs": round(per.excess_hs.mean(), 4),
                "mean_excess_pool": round(per.excess_pool.mean(), 4), "ir_hs": round(per.excess_hs.mean() / per.excess_hs.std() * np.sqrt(12), 2) if per.excess_hs.std() else None,
                "t_excess_hs": round(per.excess_hs.mean() / per.excess_hs.std() * np.sqrt(len(per)), 2) if per.excess_hs.std() else None,
                "sharpe_net": round(per.net.mean() / per.net.std() * np.sqrt(12), 2) if per.net.std() else None,
                "mdd_net": round(float(((1 + per.net).cumprod() / (1 + per.net).cumprod().cummax() - 1).min()), 4),
                "avg_turnover": round(per.turnover.mean(), 2), "total_cost": round(per.cost.sum(), 4),
                "total_net": round(float((1 + per.net).prod() - 1), 4), "total_hs": round(float((1 + per.hs300).prod() - 1), 4),
                "total_pool": round(float((1 + per.pool_ew).prod() - 1), 4), "detail": per.to_dict("records")}
    # validation gate: monthly 2023
    val_res = {"tcn": run_portfolio(vam_scores, val_m, "2023"), "gbr": run_portfolio(gb_scores, val_m, "2023"), "base": run_portfolio(base_scores(vamset), val_m, "2023")}
    print("\n[VAL 2023 monthly]")
    for k, v in val_res.items(): print(k, {kk: vv for kk, vv in v.items() if kk != "detail"})
    # OOS monthly 2024-2026 (one look, fixed config)
    oos_res = {"tcn": run_portfolio(oos_scores, oos_m, "2024-2026"), "gbr": run_portfolio(gb_scores, oos_m, "2024-2026"), "base": run_portfolio(base_scores(ooset), oos_m, "2024-2026")}
    print("\n[OOS 2024-2026 monthly]")
    for k, v in oos_res.items(): print(k, {kk: vv for kk, vv in v.items() if kk != "detail"})
    # report
    rep = {"generated_at": now_iso(), "type": "TCN strategy v1 high-liquidity",
           "pool": f"{S} most-liquid stocks at 2019-01-02 (fixed); avg eligible/month ~?",
           "features": STOCK_FEATURES + MKT_FEATURES, "seq_len": SEQ_LEN, "training": "weekly 2020-2022 (purged labels end<=2022-12-31)",
           "validation": "weekly 2023 for early stopping; monthly 2023 gate", "oos": "monthly 2024-01~2026-11; OOS read once; no tuning after",
           "loss": "top20% softmax excess return per date; 2 seeds; no cost in training",
           "portfolio": "monthly top30; buffer45; industry cap30%; equal weight; T+1; cost buy7.5/sell12.5bp; no leverage",
           "val_2023": val_res, "oos_2024_2026": oos_res,
           "gate": "not pre-registered hard stop; inspect OOS net excess/IR, MDD, vs GBR/base/pool/HS300",
           "caveats": ["Fixed pool chosen using 2019-01 liquidity; not official index/HS300 constituents.", "Weekly training labels overlap (20d horizon); purge only split boundaries; validation early-stopped.", "OOS monthly 35 months; single config; no tuning after OOS; but exploratory.", "Costs 7.5/12.5bp; no capacity/impact; no limit-up/down execution beyond signal-date eligible; no shorting.", "Pool is 500 high-liquidity; not full-A; GQ/style overlays not included in TCN input except factors."]}
    write_json(outdir / "report.json", rep)
    print("saved", outdir, "elapsed", round(time.time() - t0, 0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
