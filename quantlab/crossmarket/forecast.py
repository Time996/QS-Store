"""Expanding annual forecasts with liquidity controls and gated cross-sectional learning."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from torch import nn

from ..intraday.sources import digest
from . import END, FIRST, REPORT, ROOT
from .ranks import TECHNICAL, center, load_ranks, sections, split
from .signals import DAILY_FACTORS, VALUATION, verify
from .source import Market

YEARS = tuple(range(int(FIRST[:4]), END.year + 1))
SEEDS = (19, 43, 71)
EPOCHS = 8
CONTEXT = ("breadth", "advance", "move", "dispersion", "risk", "size_rotation", "trend_rotation", "activity_rotation")
PREDICTORS = ("daily", "ridge", "tree", "ungated", "network", "fusion", "value", "turnover_control")


def environment(data, raw):
    """State descriptors are computed independently within each decision timestamp."""
    if not raw[["t", "sid"]].equals(data[["t", "sid"]]):
        raise ValueError("Context and rank keys differ")
    shocks = raw.shock.clip(-.20, .20)
    part = pd.DataFrame({"t": data.t, "breadth": raw.uptrend.astype(float), "advance": (shocks > 0).astype(float),
                         "move": shocks, "risk": -raw.calm})
    by = part.groupby("t")
    env = by.mean()
    env["breadth"] = (env.breadth - .5) * 3
    env["advance"] = (env.advance - .5) * 3
    env["move"] *= 50
    env["risk"] = (env.risk - .025) * 65
    env["dispersion"] = (by.move.std() - .015) * 80
    for col, key in (("size", "size_rotation"), ("trend20", "trend_rotation"), ("quiet", "activity_rotation")):
        upper = shocks.where(data[col] >= .6).groupby(data.t).mean()
        lower = shocks.where(data[col] <= -.6).groupby(data.t).mean()
        env[key] = 100 * (upper - lower)
    env = env[list(CONTEXT)].clip(-3, 3).fillna(0.)
    return env.astype("float32")


def equal_clock(t):
    _, inverse, count = np.unique(t, return_inverse=True, return_counts=True)
    return 1. / count[inverse] / len(count)


def stratified(t, limit=512, seed=37):
    rng = np.random.default_rng(seed)
    return np.concatenate([np.sort(rng.choice(np.arange(s.start, s.stop),
                                              min(s.stop - s.start, limit), replace=False)) for s in sections(t)])


def ridge(x, y, t, test, penalty=.05):
    if not (x.shape[0] == len(y) == len(t)) or penalty <= 0:
        raise ValueError("Unexpected linear fit")
    weights = equal_clock(t)
    xy, xx = np.zeros(x.shape[1]), np.zeros((x.shape[1], x.shape[1]))
    for first in range(0, len(x), 65536):
        s = slice(first, first + 65536)
        rows = x[s].astype(float)
        weighted = rows.T * weights[s]
        xy += weighted @ y[s]
        xx += weighted @ rows
    return test @ np.linalg.solve(xx + penalty * np.eye(len(xy)), xy)


class StateGate(nn.Module):
    """A common market regime changes feature loadings. Only the stock tower is ranked."""
    def __init__(self, inputs, context):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(context, 16), nn.SiLU(), nn.Linear(16, inputs), nn.Sigmoid())
        self.stock = nn.Sequential(nn.Linear(inputs, 64), nn.SiLU(), nn.Dropout(.12), nn.Linear(64, 24),
                                   nn.SiLU(), nn.Linear(24, 1))

    def forward(self, x, state):
        return self.stock(x * (.5 + self.gate(state))).squeeze(1)


def neural(x, state, labels, t, xt, ct, seed):
    torch.manual_seed(seed)
    model = StateGate(x.shape[1], state.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.03)
    data, env, y = map(torch.from_numpy, (x, state, labels))
    weights = torch.from_numpy((equal_clock(t) * len(t)).astype("float32"))
    for _ in range(EPOCHS):
        model.train()
        for group in torch.randperm(len(y)).split(4096):
            prediction = model(data[group], env[group])
            loss = ((prediction - y[group]).square() * weights[group]).mean()
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
    model.eval()
    with torch.no_grad():
        return torch.cat([model(torch.from_numpy(xt[i:i+8192]), torch.from_numpy(ct[i:i+8192]))
                          for i in range(0, len(xt), 8192)]).numpy()


def ranked(t, values):
    x = np.asarray(values)
    if x.ndim != 2 or len(x) != len(t) or not np.isfinite(x).all():
        raise ValueError("Invalid predictions")
    out = np.empty_like(x, dtype=np.float32)
    for s in sections(t):
        out[s] = center(x[s])
    return out


def forecast(m, data, env, year):
    all_t = data.t.to_numpy()
    train, test = split(m, all_t, year)
    if not train.any() or not test.any() or all_t[train].max() + 20 >= all_t[test].min():
        raise ValueError("No valid annual split")
    train_ix = np.flatnonzero(train)
    sample_ix = train_ix[stratified(all_t[train])]
    test_ix = np.flatnonzero(test)
    t, tt = all_t[sample_ix], all_t[test_ix]
    fields = [*TECHNICAL, *VALUATION]
    tr = data.iloc[sample_ix]
    pred = data.iloc[test_ix]
    y = tr.y20.to_numpy(dtype=np.float32)
    if not np.isfinite(y).all() or not env.index.is_unique:
        raise ValueError("Unmatured labels or duplicated state")
    x, xt = [f[fields].fillna(0).to_numpy(dtype=np.float32) for f in (tr, pred)]
    state, ct = [env.loc[no].to_numpy(dtype=np.float32) for no in (t, tt)]
    n, p = len(DAILY_FACTORS), len(TECHNICAL)
    scores = dict(daily=ridge(x[:, :n], y, t, xt[:, :n]), ridge=ridge(x[:, :p], y, t, xt[:, :p]),
                  value=ridge(x, y, t, xt), turnover_control=-pred.money.to_numpy())
    x, xt = np.ascontiguousarray(x[:, :p]), np.ascontiguousarray(xt[:, :p])
    tree = HistGradientBoostingRegressor(learning_rate=.055, max_iter=64, max_leaf_nodes=15,
                                          min_samples_leaf=500, l2_regularization=10., max_bins=64,
                                          early_stopping=False, random_state=19)
    tree.fit(np.c_[x, state], y, sample_weight=equal_clock(t) * len(t))
    scores["tree"] = tree.predict(np.c_[xt, ct])
    for method, c, ctest in (("ungated", np.zeros_like(state), np.zeros_like(ct)), ("network", state, ct)):
        scores[method] = np.mean([neural(x, c, y, t, xt, ctest, seed) for seed in SEEDS], axis=0)
    out = pred[["t", "sid"]].copy()
    out[list(scores)] = ranked(tt, np.column_stack(list(scores.values())))
    average = out[["ridge", "tree", "network"]].mean(axis=1)
    out["fusion"] = ranked(tt, average.to_numpy()[:, None])[:, 0]
    if out.duplicated().any() or not np.isfinite(out.to_numpy()).all():
        raise ValueError("Invalid model output")
    summary = dict(year=year, train_rows=len(train_ix), fit_rows=len(t), train_dates=len(np.unique(t)),
                   latest_label=m.dates[t.max()+20].date().isoformat(),
                   first_test=m.dates[tt.min()].date().isoformat(), test_rows=len(tt),
                   test_dates=len(np.unique(tt)), test_stocks=pred.sid.nunique(),
                   value_training_rows=int(tr.ep.notna().sum()))
    return out, summary


def directory(root):
    sig = dict(code=digest(Path(__file__)), ranks=digest(root / "ranks.json"),
               sklearn=sklearn.__version__, torch=torch.__version__, seeds=list(SEEDS), epochs=EPOCHS)
    dest = root / "models"
    path = dest / "spec.json"
    dest.mkdir(parents=True, exist_ok=True)
    if path.exists() and json.loads(path.read_text(encoding="utf8")) != sig:
        raise ValueError("Different annual fit version, use a fresh model directory")
    path.write_text(json.dumps(sig, sort_keys=True) + "\n", encoding="utf8")
    return dest


def read_predictions(root, data, m):
    folder = directory(root)
    predictions = []
    for year in YEARS:
        path = folder / f"{year}.parquet"
        record = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
        if digest(path) != record["sha"] or record["latest_label"] >= record["first_test"]:
            raise ValueError("Changed or overlapping fold")
        predictions.append(pd.read_parquet(path))
    f = pd.concat(predictions, ignore_index=True)
    expected = data.loc[data.t >= m.dates.searchsorted(FIRST), ["t", "sid"]].reset_index(drop=True)
    if not f[["t","sid"]].equals(expected):
        raise ValueError("Model calendar or coverage mismatch")
    return f


def run(root, report):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    m = Market(root)
    data = load_ranks(root)
    raw = pd.read_parquet(verify(root), columns=["t", "sid", "uptrend", "shock", "calm"],
                          use_threads=False).sort_values(["t", "sid"]).reset_index(drop=True)
    env = environment(data, raw)
    del raw
    folder = directory(root)
    folds = []
    for year in YEARS:
        path = folder / f"{year}.parquet"
        receipt = path.with_suffix(".json")
        if receipt.exists():
            record = json.loads(receipt.read_text(encoding="utf8"))
            if digest(path) != record["sha"]:
                raise ValueError("Changed predictions")
        else:
            pred, record = forecast(m, data, env, year)
            tmp = path.with_suffix(".tmp")
            pred.to_parquet(tmp, index=False)
            tmp.replace(path)
            record["sha"] = digest(path)
            receipt.write_text(json.dumps(record, sort_keys=True) + "\n", encoding="utf8")
        folds.append({k: v for k, v in record.items() if k != "sha"})
        print(year, record["train_rows"], record["fit_rows"], record["test_rows"], flush=True)
    result = read_predictions(root, data, m)
    print(len(result), result.sid.nunique(), flush=True)
    report.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(folds).to_csv(report / "folds.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    run(args.root, args.report)
