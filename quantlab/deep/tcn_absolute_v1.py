"""TCN for absolute (market-level) turning points / dynamic exposure.

Daily HS300 state -> future 20d absolute return; sequence 60d; train 2019-2022, test 2023-2026.
Historical research only; monthly exposure comparison on HS300 and paper_only.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from ..core.paths import LAKE, REPORTS
from ..evaluation.metrics import max_drawdown, sharpe


class CausalBlock(nn.Module):
    def __init__(self, c_in, c_out, k=3, d=1, dropout=0.15):
        super().__init__(); self.k = k; self.d = d; self.pad = (k - 1) * d
        self.conv = nn.Conv1d(c_in, c_out, k, dilation=d); self.drop = nn.Dropout(dropout); self.act = nn.ReLU(); self.down = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        y = torch.nn.functional.pad(x, (self.pad, 0)); y = self.conv(y)[:, :, :x.shape[-1]]
        return self.act(self.down(x) + self.drop(y))


class TCN(nn.Module):
    def __init__(self, nf, hid=24, levels=2, dropout=0.15):
        super().__init__(); layers = []; c = nf
        for i in range(levels): layers.append(CausalBlock(c, hid, 3, 2 ** i, dropout)); c = hid
        self.net = nn.Sequential(*layers); self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hid, 1))

    def forward(self, x):
        h = self.net(x.transpose(1, 2)); return self.head(h[:, :, -1]).squeeze(-1)


def _met(x):
    nav = (1 + x).cumprod(); return {"months": len(x), "total": round(float(nav.iloc[-1] - 1), 4), "sharpe": round(sharpe(x, 12), 2), "mdd": round(max_drawdown(nav.to_numpy()), 4)}


def main() -> int:
    torch.manual_seed(42); np.random.seed(42)
    d = pd.read_csv(LAKE / "studies" / "bottom_triggers_v1" / "daily_conditions.csv"); d["date"] = pd.to_datetime(d.date); d = d.sort_values("date").reset_index(drop=True)
    c = d.close.astype(float); ret = c.pct_change()
    d["ret1"] = ret; d["ret5"] = c.pct_change(5); d["ret20"] = c.pct_change(20); d["ret60"] = c.pct_change(60)
    d["vol20"] = ret.rolling(20).std() * np.sqrt(252); d["vol60"] = ret.rolling(60).std() * np.sqrt(252); d["ma200_gap"] = c / c.rolling(200, min_periods=100).mean() - 1
    feats = ["ret1", "ret5", "ret20", "ret60", "vol20", "vol60", "rsi14", "dd252", "dd750", "below200", "breadth20", "breadth60", "amt_z", "n_limitdown", "n_limitup", "ep_pct", "bp_pct", "low250_gap", "ma200_gap"]
    d[feats] = d[feats].replace([np.inf, -np.inf], np.nan)
    d[feats] = d[feats].ffill().fillna(0.0)
    d["y"] = d["fwd20"]; d = d.sort_values("date").reset_index(drop=True)
    train = d[d.date <= "2022-11-30"].copy(); val = train[train.date >= "2022-06-01"].copy(); tr = train[train.date < "2022-06-01"].copy()
    test = d[(d.date >= "2023-01-01") & (d.date <= "2026-10-30")].copy()
    seq = 60
    scaler = StandardScaler().fit(tr[feats].to_numpy()); Xtr = np.clip(scaler.transform(tr[feats].to_numpy()), -6, 6); Xva = np.clip(scaler.transform(val[feats].to_numpy()), -6, 6); Xte = np.clip(scaler.transform(test[feats].to_numpy()), -6, 6)
    ytr = tr.y.to_numpy(); yva = val.y.to_numpy(); ystd = float(np.nanstd(ytr)); ymu = float(np.nanmean(ytr))

    def seqs(X, y, dates):
        xs, ys, ds = [], [], []; dates = np.asarray(dates); y = np.asarray(y)
        for i in range(seq - 1, len(X)):
            xs.append(X[i - seq + 1:i + 1]); ys.append(y[i] / ystd if y is not None else 0.0); ds.append(dates[i])
        return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.float32), np.array(ds)

    Xt, yt, dt = seqs(Xtr, ytr, tr.date); Xv, yv, dv = seqs(Xva, yva, val.date)
    # test sequences must include prior 59 days (not drop the first 3 test months)
    allX = np.clip(scaler.transform(d[feats].to_numpy()), -6, 6); all_y = d.y.to_numpy(); all_dt = d.date.to_numpy(); test_pos = np.where(d.date.to_numpy() >= np.datetime64("2023-01-01"))[0]
    Xs = np.array([allX[i - seq + 1:i + 1] for i in test_pos], dtype=np.float32); ys_ = np.array([all_y[i] / ystd if np.isfinite(all_y[i]) else np.nan for i in test_pos], dtype=np.float32); ds = all_dt[test_pos]
    preds = []
    for seed in range(3):
        torch.manual_seed(seed); model = TCN(len(feats)); opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3); lossf = nn.MSELoss()
        best = (1e9, None); patience = 0
        for ep in range(120):
            model.train(); idx = torch.randperm(len(Xt)); tot = 0.0
            for i in range(0, len(Xt), 64):
                j = idx[i:i + 64]; xb = torch.tensor(Xt[j]); yb = torch.tensor(yt[j]); opt.zero_grad(); loss = lossf(model(xb), yb); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); tot += loss.item() * len(j)
            model.eval()
            with torch.no_grad(): pv = model(torch.tensor(Xv)); vl = lossf(pv, torch.tensor(yv)).item()
            if vl < best[0] - 1e-5: best = (vl, {k: v.detach().clone() for k, v in model.state_dict().items()}); patience = 0
            else: patience += 1
            if patience >= 15: break
        model.load_state_dict(best[1]); model.eval()
        with torch.no_grad(): pr = model(torch.tensor(Xs)).numpy() * ystd + ymu
        preds.append(pr)
    pred = np.mean(preds, axis=0); ens = pd.DataFrame({"date": ds, "pred": pred, "y": ys_}); ens["pred"] = ens["pred"].astype(float)
    # daily IC / directional accuracy on test (non-overlapping month-ends later)
    ev = ens.dropna(subset=["y"]); ic = float(ev[["pred", "y"]].corr().iloc[0, 1]); acc = float((np.sign(ev.pred) == np.sign(ev.y)).mean())
    # monthly exposure at month-end: use latest daily prediction at month end
    ens["date"] = pd.to_datetime(ens.date); ens["m"] = ens.date.dt.to_period("M"); me = ens.groupby("m").tail(1).copy()
    me["ym"] = me.date.dt.strftime("%Y-%m")
    # HS300 monthly return from daily close
    cseries = d.set_index("date").close.astype(float); hs_me = cseries.groupby(cseries.index.to_period("M")).last(); hs_ret = hs_me.pct_change(); hs_map = {p.strftime("%Y-%m"): float(v) for p, v in hs_ret.items()}
    # paper_only monthly
    pt = pd.read_csv(REPORTS / "paper_enhance_v1_trades.csv"); pt = pt[pt.variant == "paper_only"].reset_index(drop=True); pt["ym"] = pt.date.str[:7]; pt = pt[["ym", "net"]].rename(columns={"net": "paper"})
    me["ym"] = me.date.dt.strftime("%Y-%m"); m = me.merge(pt, on="ym", how="inner"); m["hs"] = m.ym.map(hs_map); m["bin"] = (m.pred > 0).astype(float); m["cont"] = np.clip(0.5 + m.pred / (2 * ystd), 0, 1)
    out = {"schema": "tcn_absolute_v1", "features": feats, "seq_len": seq, "train": "2019-2022", "test": "2023-2026", "daily_ic": round(ic, 3), "daily_direction_acc": round(acc, 3), "seeds": 3,
           "hs_exposure": {}, "paper_exposure": {}}
    for typ, col in [("hs", "hs"), ("paper", "paper")]:
        out[typ + "_exposure"]["always"] = _met(m[col]); out[typ + "_exposure"]["tcn_bin"] = _met(m["bin"] * m[col]); out[typ + "_exposure"]["tcn_cont"] = _met(m["cont"] * m[col])
    out["monthly"] = m[["ym", "pred", "hs", "paper", "bin", "cont"]].round(4).to_dict("records")
    (REPORTS / "tcn_absolute_v1.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ["daily_ic", "daily_direction_acc", "hs_exposure", "paper_exposure"]}, ensure_ascii=False, indent=2)); print("saved reports/tcn_absolute_v1.json"); return 0


if __name__ == "__main__":
    raise SystemExit(main())
