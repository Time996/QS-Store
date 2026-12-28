"""TCN v3 dataset enhancement + multi-task retrain.

v3 adds to v2: 20 selected user Alpha/PV factors, GQ flag, 3 extra market condition
channels (near_high / bottom_trigger / high_vol), and 5d/20d/60d multi-task labels.
Primary evaluation remains 20d; monthly dynamic high-liq top500; T+1; costs.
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
from ..fetch_etf_5min_broad import GROUPS


USER_SEL = ["Alpha42", "Alpha41", "Alpha48", "Alpha26", "Alpha52", "Alpha20", "Alpha14", "Alpha54", "Alpha183", "Alpha29",
            "Alpha27", "Alpha21", "PV_volume_change_5", "PV_high_close_pressure_6", "PV_price_position_9",
            "PV_abnormal_volume_20", "PV_ma_bias_24", "PV_true_range_mean_6", "PV_obv_6", "Alpha24"]
EXTRA_MKT = ["near_high", "bottom_trigger", "high_vol"]
ALL_MKT = MKT_FEATURES + EXTRA_MKT
ALL_STOCK = STOCK_FEATURES + ["gq_flag"] + USER_SEL
SEED = 42
SECTORS = ["financial_realestate", "consumer", "healthcare", "cyclical", "manufacturing_energy", "comm_tech"]


def build_etf_daily_features(lake: Path, target_dates: list[str]) -> pd.DataFrame:
    """79 industry ETF daily background, aligned to signal dates (same-day close known at signal close)."""
    d = pd.read_parquet(lake / "intraday" / "etf_5min_baostock" / "etf_daily_baostock.parquet")
    px = d.pivot(index="date", columns="code", values="close").sort_index().astype(float)
    ret = px.pct_change()
    f = {}
    for g, codes in GROUPS.items():
        cs = [c for c in codes if c in px.columns]
        r = ret[cs].mean(axis=1, skipna=True)
        for k in (5, 20):
            f[f"etf_{g}_ret{k}"] = (1 + r.fillna(0)).rolling(k, min_periods=max(2, k - 2)).apply(np.prod, raw=True) - 1
        f[f"etf_{g}_breadth"] = (ret[cs] > 0).mean(axis=1)
    sec_codes = [c for g in SECTORS for c in GROUPS[g]]
    r1 = ret[sec_codes].mean(axis=1, skipna=True)
    f["etf_allsec_ret5"] = (1 + r1.fillna(0)).rolling(5, min_periods=3).apply(np.prod, raw=True) - 1
    f["etf_allsec_ret20"] = (1 + r1.fillna(0)).rolling(20, min_periods=10).apply(np.prod, raw=True) - 1
    f["etf_allsec_breadth"] = (ret[sec_codes] > 0).mean(axis=1)
    sec20 = pd.DataFrame({g: (1 + ret[[c for c in GROUPS[g] if c in px.columns]].mean(axis=1, skipna=True).fillna(0)).rolling(20, min_periods=10).apply(np.prod, raw=True) - 1 for g in SECTORS})
    f["etf_sector_disp20"] = sec20.std(axis=1); f["etf_sector_best20"] = sec20.max(axis=1); f["etf_sector_worst20"] = sec20.min(axis=1)
    f["etf_comm_rank20"] = sec20.rank(axis=1, ascending=False)["comm_tech"]; f["etf_comm_rel20"] = sec20["comm_tech"] - sec20.mean(axis=1)
    # style spreads (same definitions as 5-min background)
    growth = ret[[c for c in ["159949", "159967", "588000", "159915"] if c in px.columns]].mean(axis=1, skipna=True)
    value = ret[[c for c in ["510880", "512890", "512800"] if c in px.columns]].mean(axis=1, skipna=True)
    small = ret[[c for c in ["512100", "159915"] if c in px.columns]].mean(axis=1, skipna=True)
    large = ret[[c for c in ["510300", "510050"] if c in px.columns]].mean(axis=1, skipna=True)
    cyc = ret[[c for c in ["512400", "515220", "159870", "515210"] if c in px.columns]].mean(axis=1, skipna=True)
    defensive = ret[[c for c in ["512800", "159611", "562550", "512010"] if c in px.columns]].mean(axis=1, skipna=True)
    risk = ret[[c for c in ["512880", "512000", "512070"] if c in px.columns]].mean(axis=1, skipna=True)
    spreads = {"growth_minus_value": growth - value, "small_minus_large": small - large, "cyclical_minus_defensive": cyc - defensive, "risk_minus_div": risk - value}
    for nm, sp in spreads.items():
        for k in (5, 20):
            f[f"etf_style_{nm}_{k}"] = (1 + sp.fillna(0)).rolling(k, min_periods=max(2, k - 2)).apply(np.prod, raw=True) - 1
    broad_codes = ["510300", "510500", "512100", "159915", "588000"]
    for c in broad_codes:
        if c in ret.columns:
            r = ret[c].fillna(0); f[f"etf_broad_{c}_ret20"] = (1 + r).rolling(20, min_periods=10).apply(np.prod, raw=True) - 1
    out = pd.DataFrame(f).reindex(target_dates)
    return out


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
    torch.manual_seed(SEED); np.random.seed(SEED); torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    s = load_settings(); repo = Path(s["paths"].root); lake = repo / "data_lake"
    outdir = lake / "studies" / "deep_tcn_strategy_v3_etf"; outdir.mkdir(parents=True, exist_ok=True)
    dsdir = lake / "factors" / "tcn_dataset_v3_etf"; dsdir.mkdir(parents=True, exist_ok=True)
    panel = lake / "factors" / "fullA_v1" / "factor_panel.parquet"; bars = lake / "curated" / "daily_bars.parquet"
    uparts = (lake / "factors" / "user_alpha_v1" / "parts" / "*.parquet").as_posix()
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
    nstock = len(ALL_STOCK)
    A = np.full((D, S, nstock), np.nan, dtype=np.float32); e = np.zeros((D, S), dtype=np.float32); pct = np.full((D, S), np.nan, dtype=np.float32); amt = np.full((D, S), np.nan, dtype=np.float32)
    di = base.di.to_numpy(); si = base.si.to_numpy(); e[di, si] = base.eligible_ic.to_numpy(); pct[di, si] = base.pctChg.to_numpy(); amt[di, si] = base.amount_20.to_numpy()
    for j, c in enumerate(STOCK_FEATURES[:20]): A[di, si, j] = base[c].to_numpy()
    # GQ flag
    gq = ((base.revenue_yoy >= 15) & (base.net_profit_yoy >= 20) & (base.roe_ttm >= 15) & (base.gross_margin >= 20)).astype(np.float32)
    A[di, si, 23] = gq.to_numpy()
    ind_stock = np.array(["未分类"] * S, dtype=object)
    for c, ind in base[["code", "industry"]].drop_duplicates("code", keep="last").itertuples(index=False):
        ind_stock[smap[c]] = str(ind) if pd.notna(ind) else "未分类"
    del base
    # user factors
    uf = con.execute(f"SELECT date, code, {', '.join(USER_SEL)} FROM read_parquet('{uparts}')").df()
    uf["di"] = uf.date.map(dmap); uf["si"] = uf.code.map(smap)
    du = uf.di.to_numpy(); su = uf.si.to_numpy(); valid_u = (du >= 0) & (su >= 0) & np.isfinite(du) & np.isfinite(su)
    for j, c in enumerate(USER_SEL, start=24): A[du[valid_u].astype(int), su[valid_u].astype(int), j] = uf[c].to_numpy()[valid_u]
    del uf
    print(f"[v3] stock+user base loaded ({len(USER_SEL)} user; {nstock} stock features) elapsed={time.time()-t0:.0f}s", flush=True)
    # daily new features
    bd = con.execute(f"SELECT date, code, open, preclose, pctChg FROM read_parquet('{bars.as_posix()}')").df()
    bd["di"] = bd.date.map(dmap); bd["si"] = bd.code.map(smap); bd = bd.sort_values(["si", "di"]); g = bd.groupby("si", sort=False)
    bd["max_ret_20"] = g["pctChg"].transform(lambda x: x.rolling(20, min_periods=10).max())
    bd["limit_up_20"] = g["pctChg"].transform(lambda x: (x >= 9.5).rolling(20, min_periods=10).mean())
    bd["gap_open_20"] = (bd["open"] / bd["preclose"] - 1).groupby(bd["si"]).transform(lambda x: x.rolling(20, min_periods=10).mean())
    for j, c in enumerate(["max_ret_20", "limit_up_20", "gap_open_20"], start=20): A[bd.di.to_numpy(), bd.si.to_numpy(), j] = bd[c].to_numpy()
    del bd
    # market channels + 3 extra conditions
    dc = pd.read_csv(lake / "studies" / "bottom_triggers_v1" / "daily_conditions.csv", index_col=0); dc["hs300_ret60"] = dc.close.pct_change(60)
    c2 = sqlite3.connect(str(repo / "data" / "quant.db"))
    px = pd.read_sql_query("SELECT symbol,date,pct_chg FROM prices_daily WHERE symbol IN ('512800','510880','159915') ORDER BY symbol,date", c2); c2.close()
    piv = px.pivot(index="date", columns="symbol", values="pct_chg").sort_index() / 100.0
    defr = piv[["512800", "510880"]].mean(axis=1).add(1).cumprod().pct_change(60); gro = (1 + piv["159915"]).cumprod().pct_change(60); dc["style_spread60"] = defr - gro
    dc["near_high"] = (dc.dd252 > -0.02).astype(float); dc["bottom_trigger"] = ((dc.dd252 <= -0.20) & (dc.breadth20 <= 0.20) & (dc.amt_z >= 0.5)).astype(float)
    dc["vol20"] = dc.close.pct_change().rolling(20).std() * np.sqrt(252); dc["high_vol"] = (dc.vol20 > dc.vol20.rolling(252).median()).astype(float)
    M0 = np.full((D, len(ALL_MKT)), np.nan, dtype=np.float32)
    for j, c in enumerate(ALL_MKT): M0[:, j] = dc.reindex(dates)[c].to_numpy(dtype=np.float32)
    etf_daily = build_etf_daily_features(lake, dates)
    ETF_FEATS = list(etf_daily.columns)
    M = np.column_stack([M0, etf_daily.reindex(dates).to_numpy(dtype=np.float32)])
    n_mkt = M.shape[1]
    print(f"[v3_etf] market channels {n_mkt} = base {len(ALL_MKT)} + ETF daily {len(ETF_FEATS)}", flush=True)
    tr_mask = np.array([d <= "2022-12-31" for d in dates]); mu = np.nanmean(M[tr_mask], axis=0); sd = np.nanstd(M[tr_mask], axis=0); sd[sd == 0] = 1
    M = np.nan_to_num(np.clip((M - mu) / sd, -4, 4), nan=0.0)
    # ranks
    print(f"[v3] data loaded; computing {nstock} stock feature ranks ...", flush=True)
    R = np.zeros((D, S, nstock), dtype=np.float16)
    for d_ in range(D):
        Ad = A[d_]
        for j in range(nstock):
            x = Ad[:, j]; m = np.isfinite(x)
            if m.sum() > 30: R[d_, m, j] = ((pd.Series(x[m]).rank(pct=True).to_numpy() - 0.5) * 2.0).astype(np.float16)
    print(f"[v3] ranks done elapsed={time.time()-t0:.0f}s", flush=True)
    ds = pd.Series(dates, index=pd.to_datetime(dates)); month_ends = ds.groupby(pd.to_datetime(dates).to_period("M")).max().tolist()
    train_m = [d for d in month_ends if "2020-01-01" <= d <= "2022-12-31" and dmap[d] + 61 < D]
    val_m = [d for d in month_ends if "2023-01-01" <= d <= "2023-12-31" and dmap[d] + 21 < D and dates[dmap[d] + 21] <= "2023-12-31"]
    oos_m = [d for d in month_ends if "2024-01-01" <= d <= "2026-11-30" and dmap[d] + 21 < D]
    def make_labels(ti, h):
        seg = pct[ti + 2: ti + 2 + h, :]; ok = np.isfinite(seg).sum(axis=0) >= max(3, h - 2)
        lab = np.prod(1 + np.nan_to_num(seg, nan=0.0) / 100.0, axis=0) - 1.0; return lab, ok
    def make_set(sig):
        out = {}
        for t in sig:
            ti = dmap[t]; valid = (e[ti] > 0) & (np.isfinite(A[ti]).sum(axis=1) >= 12)
            lab20, ok20 = make_labels(ti, 20); lab5, ok5 = make_labels(ti, 5); lab60, ok60 = make_labels(ti, 60)
            valid &= ok20 & np.isfinite(lab20)
            idx = np.where(valid)[0]
            if len(idx) < 100: continue
            yy = np.full((len(idx), 3), np.nan, dtype=np.float32)
            for h, (lab, ok) in enumerate([(lab5, ok5), (lab20, ok20), (lab60, ok60)]):
                z = lab[idx]; m = ok[idx] & np.isfinite(z); yy[m, h] = z[m] - z[m].mean()
            Xs = R[ti - SEQ_LEN + 1: ti + 1, idx, :].transpose(1, 2, 0)
            Xm = np.broadcast_to(M[ti - SEQ_LEN + 1: ti + 1, :].T[None, :, :], (len(idx), n_mkt, SEQ_LEN))
            X = np.concatenate([np.nan_to_num(Xs, nan=0.0).astype(np.float32), Xm], axis=1).astype(np.float32)
            out[t] = {"X": torch.tensor(X), "y": torch.tensor(yy), "y20": torch.tensor(yy[:, 1]), "idx": idx, "ti": ti, "n": len(idx)}
        return out
    trset = make_set(train_m); vaset = make_set(val_m); ooset = make_set(oos_m)
    print(f"[v3] sets train={len(trset)} val={len(vaset)} oos={len(ooset)} avg_n={np.mean([v['n'] for v in trset.values()]):.0f} elapsed={time.time()-t0:.0f}s", flush=True)
    write_json(dsdir / "manifest.json", {"generated_at": now_iso(), "features_stock": ALL_STOCK, "features_market": ALL_MKT + ETF_FEATS,
               "n_stock": nstock, "n_market": n_mkt, "seq_len": SEQ_LEN, "horizons": ["5d", "20d", "60d"],
               "user_selected": USER_SEL, "gq_flag": "rev_yoy>=15 & np_yoy>=20 & roe_ttm>=15 & gross_margin>=20",
               "train_dates": train_m, "val_dates": val_m, "oos_dates": oos_m, "rows": {"train": int(sum(v['n'] for v in trset.values())), "val": int(sum(v['n'] for v in vaset.values())), "oos": int(sum(v['n'] for v in ooset.values()))}})
    # ---- train multi-task TCN ----
    def train_seed(seed):
        torch.manual_seed(seed); np.random.seed(seed)
        model = TCNMulti(nstock + n_mkt, hidden=48, levels=3, drop=0.3).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2e-3); rng = np.random.default_rng(seed); best = (-1e9, None, 0)
        for ep in range(1, 31):
            model.train(); order = rng.permutation(len(train_m)); losses = []
            for ii in order:
                d = train_m[ii]; x = trset[d]["X"].cuda(); y = trset[d]["y"].cuda(); x = x + 0.04 * torch.randn_like(x)
                opt.zero_grad(); sc = model(x); loss = 0.0; cnt = 0
                for h, wgt in [(0, 0.2), (1, 1.0), (2, 0.2)]:
                    yh = y[:, h]; m = torch.isfinite(yh)
                    if int(m.sum()) < 50: continue
                    sh = sc[m, h]; yy = yh[m]; k = max(10, int(0.2 * len(sh))); top = torch.topk(sh, k).indices
                    w = torch.softmax(sh[top] / 0.2, dim=0); loss = loss - wgt * (w * yy[top]).sum(); cnt += 1
                if cnt: loss = loss + 2e-3 * (sc ** 2).mean(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step(); losses.append(float(loss.detach().cpu()))
            if ep % 2 == 0 or ep == 1:
                model.eval(); exs = []; ics = []
                with torch.no_grad():
                    for d in val_m:
                        x = vaset[d]["X"].cuda(); sc = model(x)[:, 1].cpu().numpy(); yy = vaset[d]["y20"].numpy()
                        k = max(10, int(0.2 * len(sc))); top = np.argsort(-sc)[:k]; exs.append(float(yy[top].mean())); ics.append(float(spearmanr(sc, yy).statistic))
                ex = float(np.mean(exs)); ic = float(np.mean(ics))
                if ex > best[0]: best = (ex, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, ep)
        model.load_state_dict(best[1]); return model, best
    models = []
    for seed in (42, 43, 44, 45, 46):
        m, b = train_seed(seed); models.append(m); print(f"[v3] seed{seed} best_ep={b[2]} val_top20_ex={b[0]:+.2%}", flush=True)
    def scores(dset):
        res = {}
        for d, v in dset.items():
            with torch.no_grad(): res[d] = np.mean([m(v["X"].cuda())[:, 1].cpu().numpy() for m in models], axis=0)
        return res
    va_scores = scores(vaset); oos_scores = scores(ooset)
    # ---- backtest: same dynamic high-liq top500; top30; buffer45; industry cap30%; costs ----
    dc_close = dc.reindex(dates).close.astype(float).to_numpy()
    def run_portfolio(scores_map, month_dates, tag):
        old = []; rows = []
        for d in month_dates:
            v = vaset.get(d) or ooset.get(d)
            if v is None: continue
            ti = dmap[d]; idx = v["idx"]; sc = scores_map[d]; am = amt[ti, idx]; top500 = idx[np.argsort(-am)[:500]]
            pos = {int(g): i for i, g in enumerate(idx)}; order = sorted([g for g in top500 if int(g) in pos], key=lambda g: -sc[pos[int(g)]]); gidx = np.array(order)
            rankmap = {int(g): r + 1 for r, g in enumerate(gidx)}; new = [g for g in old if g in rankmap and rankmap[g] <= 45][:30]
            indc = {}
            for g in new: indc[ind_stock[int(g)]] = indc.get(ind_stock[int(g)], 0) + 1
            for g in gidx:
                if len(new) >= 30: break
                if int(g) in new: continue
                nm = ind_stock[int(g)]
                if indc.get(nm, 0) >= 9: continue
                new.append(int(g)); indc[nm] = indc.get(nm, 0) + 1
            oldw = {int(g): 1 / len(old) for g in old} if old else {}; wt = {int(g): 1 / len(new) for g in new}
            buy = sum(max(0, wt.get(g, 0) - oldw.get(g, 0)) for g in set(wt) | set(oldw)); sell = sum(max(0, oldw.get(g, 0) - wt.get(g, 0)) for g in set(wt) | set(oldw))
            cost = buy * 0.00075 + sell * 0.00125
            nxt = next((x for x in month_ends if x > d), None)
            if nxt is None or dmap[nxt] + 1 >= D: continue
            ni = dmap[nxt] + 1; seg = pct[ti + 2: ni + 1, :]; rr = np.prod(1 + np.nan_to_num(seg, nan=0.0) / 100.0, axis=0) - 1.0
            gross = float(np.mean([rr[g] for g in new])) if new else 0.0; pool_ew = float(np.mean(rr[top500]))
            hs_ret = float(dc_close[ni] / dc_close[ti + 1] - 1)
            rows.append({"date": d, "n": len(new), "gross": gross, "cost": cost, "net": (1 + gross) * (1 - cost) - 1,
                         "pool_ew": pool_ew, "hs300": hs_ret, "turnover": buy + sell, "holdings": ",".join(codes[g] for g in new)})
            old = list(new)
        per = pd.DataFrame(rows); per["excess_hs"] = per.net - per.hs300; per["excess_pool"] = per.net - per.pool_ew
        nav = (1 + per.net).cumprod()
        return {"period": tag, "months": len(per), "mean_net": round(float(per.net.mean()), 4), "mean_excess_hs": round(float(per.excess_hs.mean()), 4),
                "mean_excess_pool": round(float(per.excess_pool.mean()), 4), "ir_hs": round(float(per.excess_hs.mean() / per.excess_hs.std() * np.sqrt(12)), 2),
                "t_hs": round(float(per.excess_hs.mean() / per.excess_hs.std() * np.sqrt(len(per))), 2),
                "sharpe": round(float(per.net.mean() / per.net.std() * np.sqrt(12)), 2), "mdd": round(float((nav / nav.cummax() - 1).min()), 4),
                "avg_turnover": round(float(per.turnover.mean()), 2), "total_cost": round(float(per.cost.sum()), 4),
                "total_net": round(float(nav.iloc[-1] - 1), 4), "total_hs": round(float((1 + per.hs300).prod() - 1), 4), "total_pool": round(float((1 + per.pool_ew).prod() - 1), 4),
                "avg_n": round(float(per.n.mean()), 1), "detail": per.to_dict("records")}
    val_res = run_portfolio(va_scores, val_m, "2023"); oos_res = run_portfolio(oos_scores, oos_m, "2024-2026")
    print("\n[V3_ETF VAL 2023]", {k: v for k, v in val_res.items() if k != "detail"}, flush=True)
    print("[V3_ETF OOS 2024-2026]", {k: v for k, v in oos_res.items() if k != "detail"}, flush=True)
    v3 = json.loads((lake / "studies" / "deep_tcn_strategy_v3_5seed" / "report.json").read_text(encoding="utf-8"))
    rep = {"generated_at": now_iso(), "type": "TCN v3 + industry-ETF daily background (5-seed)",
           "enhancements": [f"v3 unchanged (44 stock features, 20 user factors + GQ) + {len(ETF_FEATS)} daily industry-ETF background features from 79 ETFs", "8 groups: broad, financial/realestate, consumer, healthcare, cyclical, manufacturing/energy, style, comm_tech",
                             "features: group ret5/20/breadth, all-sector ret5/20/breadth/dispersion/best-worst, comm rank/relative, style spreads (growth-value/small-large/cyclical-defensive/risk-div), broad ret20", "multi-task labels 5d/20d/60d; 5 seeds; 34m OOS; same portfolio rules"],
           "features_stock": ALL_STOCK, "features_market": ALL_MKT + ETF_FEATS, "n_market": n_mkt, "seq_len": SEQ_LEN,
           "train": "monthly 2020-2022 (36 dates)", "val": "monthly 2023 (11 dates)", "oos": "monthly 2024-01~2026-10 signals, 34 months",
           "val_2023": val_res, "oos_2024_2026": oos_res,
           "v3_oos_comparison": {"oos_total": v3["oos_2024_2026"]["total_net"], "ir": v3["oos_2024_2026"]["ir_hs"], "mdd": v3["oos_2024_2026"]["mdd"], "turnover": v3["oos_2024_2026"]["avg_turnover"]},
           "caveats": ["Only adds daily ETF background to v3; does NOT add extra user factors/PIT (v4 failed).", "ETF daily data uses same-day close at monthly signal (known at close; label starts T+1/t+2). No 5-min ETF in training (5-min history only 2023-08+/2026+).", "Some ETFs listed later; group means skip missing; early 2020 coverage thinner.", "OOS read once; no tuning; 5 seeds; no walk-forward; no capacity/limit-up/suspend simulation; research only."]}
    write_json(outdir / "report.json", rep)
    print("saved", outdir, "elapsed", round(time.time() - t0, 0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
