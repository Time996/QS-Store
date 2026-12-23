"""TCN small-batch smoke test (NOT the full OOS evaluation).

Protocol: 500 liquid full-history A-share stocks (fixed small pool), 20 causal
factor-rank channels, T=30 days, monthly signals 2020-01~2023-12; train 2020-2022,
validate 2023; top20% soft-portfolio loss; single seed; no costs; no 2024-2026 OOS.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

from ..config import load_settings
from ..utils import now_iso, write_json


FEATURES = ["range_20", "vol_20", "turn_20", "ret_20", "ret_60", "ma60_gap", "ma200_gap", "bp", "ep_ttm",
            "roe_ttm", "gross_margin", "ocf_to_eps", "revenue_yoy", "net_profit_yoy", "high_250_gap",
            "rsi_14", "amihud_20", "mom_12_1", "trend_align", "vol_ratio"]
SEQ_LEN = 30
N_STOCKS = 500
SEED = 42


class CausalBlock(nn.Module):
    def __init__(self, cin, cout, k=3, d=1, drop=0.12):
        super().__init__(); self.pad = (k - 1) * d
        self.conv1 = nn.Conv1d(cin, cout, k); self.norm1 = nn.GroupNorm(4, cout)
        self.conv2 = nn.Conv1d(cout, cout, k); self.norm2 = nn.GroupNorm(4, cout)
        self.down = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()
        self.drop = nn.Dropout(drop)
    def forward(self, x):
        h = F.pad(x, (self.pad, 0)); h = self.conv1(h); h = self.norm1(h); h = F.gelu(h); h = self.drop(h)
        h = F.pad(h, (self.pad, 0)); h = self.conv2(h); h = self.norm2(h)
        h = h[:, :, -x.size(-1):] + self.down(x)
        return self.drop(F.gelu(h))


class TCN(nn.Module):
    def __init__(self, nf, hidden=48, levels=3):
        super().__init__(); self.inp = nn.Conv1d(nf, hidden, 1)
        self.blocks = nn.ModuleList([CausalBlock(hidden, hidden, 3, 2 ** i, 0.12) for i in range(levels)])
        self.head = nn.Linear(hidden, 1)
    def forward(self, x):  # x: (N, F, T)
        h = self.inp(x)
        for b in self.blocks: h = b(h)
        return self.head(h[:, :, -1]).squeeze(-1)


def main() -> int:
    torch.manual_seed(SEED); np.random.seed(SEED)
    s = load_settings(); repo = Path(s["paths"].root); lake = repo / "data_lake"; panel = lake / "factors" / "fullA_v1" / "factor_panel.parquet"
    outdir = lake / "studies" / "deep_tcn_smoke_v1"; outdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); con = duckdb.connect(); con.execute("SET threads=8")
    dates = [str(x[0]) for x in con.execute(f"SELECT DISTINCT date FROM read_parquet('{panel}') ORDER BY date").fetchall()]
    # fixed small pool: 500 most liquid stocks present at start
    stock_df = con.execute(f"""
        SELECT code, avg(amount_20) a FROM read_parquet('{panel}')
        WHERE date='2019-01-02' AND eligible_ic=1 GROUP BY code ORDER BY a DESC LIMIT {N_STOCKS}
    """).df()
    stocks = stock_df.code.tolist()
    con.register("stk", pd.DataFrame({"code": stocks}))
    q = con.execute(f"""
        SELECT p.date, p.code, p.eligible_ic, p.pctChg,
               {', '.join(FEATURES[:17])},
               p.ret_250 - p.ret_20 AS mom_12_1,
               (CASE WHEN p.ma20_gap>0 THEN 1 ELSE 0 END + CASE WHEN p.ma60_gap>0 THEN 1 ELSE 0 END + CASE WHEN p.ma200_gap>0 THEN 1 ELSE 0 END)::DOUBLE AS trend_align,
               p.vol_20 / NULLIF(p.vol_60,0) AS vol_ratio
        FROM read_parquet('{panel}') p JOIN stk USING(code)
        WHERE p.date <= '2024-02-29'
    """).df()
    print(f"[tcn-smoke] raw rows={len(q):,} stocks={len(stocks)} dates={len(dates)} elapsed={time.time()-t0:.0f}s", flush=True)
    dmap = {d: i for i, d in enumerate(dates)}; smap = {c: i for i, c in enumerate(stocks)}
    q["di"] = q.date.map(dmap); q["si"] = q.code.map(smap)
    D, S, Fn = len(dates), len(stocks), len(FEATURES)
    A = np.full((D, S, Fn), np.nan, dtype=np.float32); e = np.zeros((D, S), dtype=np.float32); pct = np.full((D, S), np.nan, dtype=np.float32)
    di = q.di.to_numpy(); si = q.si.to_numpy()
    e[di, si] = q.eligible_ic.to_numpy(); pct[di, si] = q.pctChg.to_numpy()
    for j, c in enumerate(FEATURES): A[di, si, j] = q[c].to_numpy()
    # causal feature ranks per date across the fixed pool
    R = np.zeros_like(A)
    for d_ in range(D):
        for j in range(Fn):
            x = A[d_, :, j]; m = np.isfinite(x)
            if m.sum() > 10:
                r = pd.Series(x[m]).rank(pct=True).to_numpy()
                R[d_, m, j] = (r - 0.5) * 2.0
    # monthly signal dates 2020-01..2023-12
    ds = pd.Series(dates, index=pd.to_datetime(dates))
    me = ds.groupby(pd.to_datetime(dates).to_period("M")).max().tolist()
    sig = [d for d in me if "2020-01-01" <= d <= "2023-12-31"]
    # build date tensors
    dset = {}
    for t in sig:
        ti = dmap[t]
        if ti < SEQ_LEN - 1 or ti + 21 >= D: continue
        # T+1 20d: rows ti+2..ti+21 pctChg
        seg = pct[ti + 2: ti + 22, :]
        ok = np.isfinite(seg).sum(axis=0) >= 18
        label = np.prod(1 + np.nan_to_num(seg, nan=0.0) / 100.0, axis=0) - 1.0
        valid = (e[ti] > 0) & ok & np.isfinite(A[ti, :, 0]) & np.isfinite(label)
        # require at least 12 of 20 features observed at t
        valid &= np.isfinite(A[ti]).sum(axis=1) >= 12
        idx = np.where(valid)[0]
        if len(idx) < 40: continue
        y = label[idx] - label[idx].mean()
        X = R[ti - SEQ_LEN + 1: ti + 1, idx, :].transpose(1, 2, 0)  # (n,F,T)
        X = np.nan_to_num(X, nan=0.0).astype(np.float32)
        dset[t] = {"X": torch.tensor(X, device="cuda"), "y": torch.tensor(y.astype(np.float32), device="cuda"),
                   "raw": label[idx], "n": len(idx)}
    train_dates = sorted([d for d in dset if d <= "2022-12-31"]); val_dates = sorted([d for d in dset if d >= "2023-01-01"])
    print(f"[tcn-smoke] usable dates train={len(train_dates)} val={len(val_dates)} avg_names={np.mean([dset[d]['n'] for d in dset]):.0f} elapsed={time.time()-t0:.0f}s", flush=True)
    torch.cuda.empty_cache()
    model = TCN(Fn, hidden=48, levels=3).cuda()
    print("[tcn-smoke] params", sum(p.numel() for p in model.parameters()), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    rng = np.random.default_rng(SEED)
    def evaluate():
        model.eval(); ics = []; exs = []; all_sc = []; all_y = []
        with torch.no_grad():
            for d in val_dates:
                x, y, raw = dset[d]["X"], dset[d]["y"], dset[d]["raw"]
                sc = model(x).cpu().numpy(); yy = y.cpu().numpy()
                k = max(10, int(0.2 * len(sc))); top = np.argsort(-sc)[:k]
                exs.append(float(yy[top].mean())); ics.append(float(spearmanr(sc, yy).statistic))
                all_sc.append(sc); all_y.append(yy)
        return float(np.mean(ics)), float(np.mean(exs)), float(np.mean(np.array(exs) > 0)), ics
    best = (-1e9, None); best_epoch = 0; hist = []
    EPOCHS = 45
    for ep in range(1, EPOCHS + 1):
        model.train(); order = rng.permutation(len(train_dates)); losses = []
        for ii in order:
            d = train_dates[ii]; x, y = dset[d]["X"], dset[d]["y"]
            opt.zero_grad(); sc = model(x); k = max(10, int(0.2 * len(sc)))
            top = torch.topk(sc, k).indices; w = torch.softmax(sc[top] / 0.15, dim=0)
            port = (w * y[top]).sum()
            loss = -port + 1e-3 * (sc ** 2).mean()
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
            losses.append(float(loss.detach().cpu()))
        if ep % 3 == 0 or ep == 1:
            ic, ex, win, _ = evaluate()
            hist.append({"epoch": ep, "train_loss": float(np.mean(losses)), "val_ic": ic, "val_top20_excess": ex})
            print(f"[tcn-smoke] ep{ep:02d} loss={np.mean(losses):+.4f} valIC={ic:+.4f} top20excess={ex:+.2%} win={win:.0%}", flush=True)
            if ex > best[0]: best = (ex, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}); best_epoch = ep
    model.load_state_dict(best[1]); ic, ex, win, ics = evaluate()
    print(f"[tcn-smoke] BEST ep={best_epoch} valIC={ic:+.4f} top20excess={ex:+.2%} win={win:.0%} elapsed={time.time()-t0:.0f}s", flush=True)
    # simple baseline: equal-weight rank composite of same features with train IC signs? use fixed economically-known signs (avoid OOS tuning)
    signs = {"range_20": -1, "vol_20": -1, "turn_20": -1, "ret_20": -1, "ret_60": -1, "ma60_gap": -1, "ma200_gap": -1,
             "bp": 1, "ep_ttm": 1, "roe_ttm": 1, "gross_margin": 1, "ocf_to_eps": 1, "revenue_yoy": 1, "net_profit_yoy": 1,
             "high_250_gap": 1, "rsi_14": -1, "amihud_20": 1, "mom_12_1": 1, "trend_align": 1, "vol_ratio": -1}
    bics = []; bexs = []
    for d in val_dates:
        X = dset[d]["X"].cpu().numpy(); yy = dset[d]["y"].cpu().numpy()
        score = np.mean([signs[c] * X[:, j, -1] for j, c in enumerate(FEATURES)], axis=0)
        k = max(10, int(0.2 * len(score))); top = np.argsort(-score)[:k]
        bics.append(float(spearmanr(score, yy).statistic)); bexs.append(float(yy[top].mean()))
    rep = {"generated_at": now_iso(), "type": "TCN small-batch smoke test — NOT the full OOS evaluation",
           "pool": f"fixed {N_STOCKS} most-liquid stocks present at 2019-01-02", "features": FEATURES, "seq_len": SEQ_LEN,
           "train": "monthly 2020-01~2022-12", "val": "monthly 2023", "oos_2024_2026": "NOT evaluated in smoke test",
           "loss": "top20% softmax portfolio excess (T+1 20d) within each date; single seed; no costs/turnover penalty",
           "params": sum(p.numel() for p in model.parameters()), "best_epoch": best_epoch,
           "val": {"mean_rank_ic": ic, "top20_excess_mean": ex, "top20_win_rate": win, "monthly_ic": ics},
           "baseline_equal_weight_rank": {"mean_rank_ic": float(np.mean(bics)), "top20_excess_mean": float(np.mean(bexs)), "top20_win_rate": float(np.mean(np.array(bexs) > 0))},
           "history": hist,
           "caveats": ["Small fixed liquid pool of 500, not full-A; ranks within this pool.", "Single seed; 2023 validation used for early stopping, so not an untouched OOS.", "No transaction cost, no industry/size neutralization beyond rank transforms, no benchmark HS300; top20 excess vs equal-weight sample.",
                       "Smoke test only: validates data tensor / causal TCN / portfolio loss / eval loop; cannot support a strategy claim."]}
    write_json(outdir / "report.json", rep)
    pd.DataFrame(hist).to_csv(outdir / "training_history.csv", index=False, encoding="utf-8-sig")
    print("saved", outdir, "elapsed", round(time.time() - t0, 0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
