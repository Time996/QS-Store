"""Walk-forward conditional distributions of stock returns at the 10:06 label clock."""

from __future__ import annotations

import argparse
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from ..intraday.sources import digest
from . import MINUTES, PRIMARY, ROOT
from .deep_data import make_arrays, raw_minutes
from .deep_policy import EPOCHS, HORIZONS, SEEDS, SCALES, PositionNet, annual_mask, utility
from .evaluate import read_data
from .features import outcomes, risk_scale
from .train import spec, YEARS

CUTS = (-3.5,-2.5,-1.5,-1.,-.5,-.25,0.,.25,.5,1.,1.5,2.5,3.5)
EDGES = np.array([-4., *CUTS, 4.])
CENTERS = (EDGES[:-1] + EDGES[1:]) / 2
WIDTH = len(CENTERS)
IMPORTANCE = (.20, .50, .30)
MODELS = ("distribution", "joint_distribution")


def ordinal(z):
    """Right-closed bins. Up means strictly positive. The left tail includes exactly -1 sigma."""
    if not np.isfinite(z).all():
        raise ValueError("Non-finite normalized outcomes")
    return np.searchsorted(CUTS, z, side="left")


def prior(counts):
    """Empirical probabilities with a half observation per class, fit on the training prefix."""
    return (counts + .5) / (counts.sum(-1, keepdims=True) + .5 * WIDTH)


def encode(labels):
    if labels.ndim != 2 or labels.shape[1] != len(HORIZONS):
        raise ValueError("Expected one column per horizon")
    return F.one_hot(torch.as_tensor(ordinal(labels),dtype=torch.long), WIDTH).float()


def moments(pdf):
    """Expected normalized move and twice the lower partial second moment."""
    values = torch.as_tensor(CENTERS,dtype=pdf.dtype,device=pdf.device)
    weights = torch.as_tensor(IMPORTANCE,dtype=pdf.dtype,device=pdf.device)
    mu = (pdf @ values) @ weights
    downside = (pdf @ (2 * values.clamp(max=0).square())) @ weights
    return mu, downside


def inventory(pdf):
    mu, downside = moments(pdf)
    raw = .05 + .9 * torch.sigmoid(6 * mu)
    # Only scale down. A standardized symmetric distribution with variance one is neutral.
    return raw, raw / downside.clamp(min=1.)


class DistributionNet(nn.Module):
    def __init__(self, context, state, base):
        super().__init__()
        trunk = PositionNet(context, state, "robust")
        self.encoders = trunk.encoders
        self.context = trunk.context
        self.selector = trunk.selector
        self.head = nn.Sequential(*list(trunk.head.children())[:-1], nn.Linear(20,len(HORIZONS)*WIDTH))
        self.register_buffer("offset", base.log())

    def forward(self, x):
        state = x["regime"]
        gate = self.selector(state).softmax(dim=-1)
        context = self.context(torch.cat([x["context"],state],dim=1))
        codes = torch.stack([net(x[k]) for k,net in zip(SCALES,self.encoders,strict=True)],dim=1)
        signal = (codes * gate.unsqueeze(-1)).sum(1)
        logits = self.head(torch.cat([context,signal],dim=1)).reshape(-1,len(HORIZONS),WIDTH)
        return logits + self.offset


def objective(logits, actual):
    logp = logits.log_softmax(-1)
    # Ranked probability score (sum across ordered thresholds) and log score are both proper.
    rps = (logp.exp() - actual).cumsum(-1)[...,:-1].square().sum(-1)
    entropy = -(actual * logp).sum(-1)
    return (.5 * rps + .5 * entropy).mean()


def fit(data, train, test, labels, returns, base, variant, seed, epochs=EPOCHS):
    if variant not in MODELS:
        raise ValueError("Unknown loss")
    torch.manual_seed(seed)
    net = DistributionNet(data["context"].shape[1], data["regime"].shape[1], base)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.004, weight_decay=.025)
    index = torch.as_tensor(train,dtype=torch.long)
    pack = {k:x[index] for k,x in data.items()}
    actual = encode(labels[train])
    moves = torch.as_tensor(returns[train],dtype=torch.float32)
    if not torch.isfinite(moves).all():
        raise ValueError("Missing one-day training returns")
    for _ in range(epochs):
        logits = net(pack)
        loss = objective(logits, actual)
        if variant == "joint_distribution":
            w, _ = inventory(logits.softmax(-1))
            loss = loss - .025 * utility(w, moves, index, True)
        if not torch.isfinite(loss):
            raise ArithmeticError("Unstable distribution fit")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.)
        optimizer.step()
    net.eval()
    with torch.no_grad():
        logits = net({k:x[test] for k,x in data.items()})
    return logits.softmax(-1)


def target_frame(d):
    y = outcomes(d, HORIZONS)
    normalized = y.to_numpy() / risk_scale(d).to_numpy()[:,None] / np.sqrt(HORIZONS)
    return y[1].to_numpy(), normalized


def directory(root, meta):
    record = {**spec(meta,PRIMARY), "model":list(MODELS),"source":digest(Path(__file__))}
    key = hashlib.sha256(json.dumps(record,sort_keys=True).encode()).hexdigest()[:16]
    return root/"distribution"/key, record


def check(pdf):
    if (pdf.ndim != 3 or pdf.shape[1:] != (len(HORIZONS), WIDTH) or not np.isfinite(pdf).all()
            or (pdf < 0).any() or not np.allclose(pdf.sum(-1),1.,atol=1e-6)):
        raise ValueError("Invalid predictive distribution")


def read_output(file, dates):
    with np.load(file,allow_pickle=False) as z:
        if (not np.array_equal(z["test"], dates.to_numpy(dtype="datetime64[D]")) or
                not z["last_exit"].item() < dates[0].date() or z["n"] < 500):
            raise ValueError("Wrong prediction dates or unmatured labels")
        predictions = {name:z[name] for name in (*MODELS,"base")}
    for pdf in predictions.values():
        check(pdf)
        if len(pdf)!=len(dates):
            raise ValueError("Prediction length mismatch")
    return predictions


def train(root, minutes):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    meta, panel, market = read_data(root)
    d = panel.loc[PRIMARY]
    inputs,_ = make_arrays(d,market,raw_minutes(minutes,meta,"SZ"+PRIMARY))
    data = {k:torch.from_numpy(x) for k,x in inputs.items()}
    ret, labels = target_frame(d)
    folder, record = directory(root, meta)
    folder.mkdir(exist_ok=True,parents=True)
    manifest = folder/"training.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf8"))!=record:
        raise ValueError("Incompatible checkpoint")
    manifest.write_text(json.dumps(record,sort_keys=True,indent=2)+"\n",encoding="utf8")
    for year in YEARS:
        file = folder/f"{year}.npz"
        tr = annual_mask(d,year,labels)
        te = np.flatnonzero(d.index.year==year)
        if len(tr)<500 or not len(te):
            raise ValueError("Insufficient history")
        if file.exists():
            read_output(file,d.index[te])
            continue
        last_exit = d.index[tr.max()+max(HORIZONS)]
        if last_exit >= d.index[te[0]]:
            raise ValueError("Overlapping labels")
        base = prior(encode(labels[tr]).sum(0))
        output = {"base":base.expand(len(te),-1,-1).numpy()}
        for variant in MODELS:
            preds = [fit(data,tr,te,labels,ret,base,variant,seed) for seed in SEEDS]
            output[variant] = torch.stack(preds).mean(0).numpy()
            check(output[variant])
        tmp = file.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f, test=d.index[te].to_numpy(dtype="datetime64[D]"),
                                last_exit=np.datetime64(last_exit.date()), n=len(tr), **output)
        read_output(tmp,d.index[te])
        tmp.replace(file)
        print(year, len(tr), last_exit.date(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--minutes",type=Path,default=MINUTES)
    args = parser.parse_args()
    train(args.root,args.minutes)
