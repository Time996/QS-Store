"""Annual walk-forward neural policies with time-ordered cost and downside objectives."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from .execution import tradable
from .features import outcomes, risk_scale

SEEDS = (19,43,71)
VARIANTS = ("flat","patch","gate","net","robust")
SCALES = ("tape","short","week","long")
EPOCHS = 28
HORIZONS = (1,5,20)
RF = 1.015**(1/252)-1


class TapeEncoder(nn.Module):
    """Non-overlapping patches, temporal attention and a dedicated last-patch path."""
    def __init__(self, length, step, hidden=12):
        super().__init__()
        self.step = step
        self.projection = nn.Linear(step*6,hidden)
        self.time = nn.Parameter(torch.randn(length//step,hidden)*.02)
        self.attention = nn.Linear(hidden,1,bias=False)
        self.readout = nn.Linear(2*hidden,hidden)

    def forward(self, x):
        h = torch.tanh(self.projection(x.reshape(len(x),-1,6*self.step))+self.time)
        weights = self.attention(h).softmax(dim=1)
        return self.readout(torch.cat([(weights*h).sum(dim=1),h[:,-1]],dim=1))


class PositionNet(nn.Module):
    def __init__(self, context, state, variant):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant = variant
        self.encoders = nn.ModuleList([TapeEncoder(length,step) for length,step in ((30,5),(20,4),(24,4),(24,4))])
        self.selector = nn.Sequential(nn.Linear(state,12),nn.Tanh(),nn.Linear(12,4))
        self.context = nn.Sequential(nn.Linear(context+state,20),nn.SiLU())
        self.head = nn.Sequential(nn.Linear(32,20),nn.SiLU(),nn.Dropout(.1),nn.Linear(20,3))

    def forward(self, x):
        n = len(x["context"])
        context = self.context(torch.cat((x["context"],x["regime"]),dim=1))
        weights = context.new_full((n,4),.25)
        if self.variant == "flat":
            embedding = context.new_zeros((n,12))
        else:
            encoded = torch.stack([m(x[k]) for k,m in zip(SCALES,self.encoders,strict=True)],dim=1)
            if self.variant != "patch":
                weights = self.selector(x["regime"]).softmax(dim=-1)
            embedding = (encoded*weights.unsqueeze(-1)).sum(1)
        pred = self.head(torch.cat((context,embedding),dim=1))
        signal = .2*pred[:,0]+.5*pred[:,1]+.3*pred[:,2]
        target = .05+.9*torch.sigmoid(6*signal)
        return pred,target,weights


def sharpe_tensor(r):
    return math.sqrt(252)*(r.mean(dim=-1)-RF)/torch.sqrt(r.var(dim=-1,unbiased=False)+1e-6)


def utility(weights, moves, day, robust):
    """Differentiable training proxy. Actual fills and fees are independently replayed."""
    prev = weights[:-1]*(1+moves[:-1])/(1+weights[:-1]*moves[:-1]).clamp(min=.1)
    delta = weights[1:]-prev
    costs = .00125*delta.abs()
    pnl = (weights[1:]*moves[1:]-costs)[day[1:]-day[:-1]==1]
    if pnl.numel()<126:
        raise ValueError("Insufficient adjacent days")
    total = sharpe_tensor(pnl)
    if not robust:
        return total
    periods = pnl.numel()//126
    local = sharpe_tensor(pnl[-periods*126:].reshape(periods,126))
    lower = -(torch.logsumexp(-local,dim=0)-math.log(periods))
    return .7*total+.3*lower


def fit_predict(data, train, test, targets, moves, variant, seed, epochs=EPOCHS):
    torch.manual_seed(seed)
    network = PositionNet(data["context"].shape[1],data["regime"].shape[1],variant)
    optimizer = torch.optim.AdamW(network.parameters(),lr=.004,weight_decay=.025)
    index = torch.as_tensor(train,dtype=torch.long)
    pack = {k:v[index] for k,v in data.items()}
    labels = torch.as_tensor(targets[train],dtype=torch.float32)
    returns = torch.as_tensor(moves[train],dtype=torch.float32)
    if not torch.isfinite(labels).all() or not torch.isfinite(returns).all():
        raise ValueError("Invalid targets")
    network.train()
    for _ in range(epochs):
        pred,weight,_ = network(pack)
        supervised = F.smooth_l1_loss(pred,labels,beta=.7)
        loss = supervised
        if variant in ("net","robust"):
            loss = supervised-.025*utility(weight,returns,index,variant=="robust")
        if not torch.isfinite(loss):
            raise ValueError("Non-finite training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(network.parameters(),1.)
        optimizer.step()
    network.eval()
    with torch.no_grad():
        pred,weight,gates = network({k:v[test] for k,v in data.items()})
    return np.column_stack([pred.numpy(),weight.numpy(),gates.numpy()])


def annual_mask(d, year, targets):
    # Labels end at the 10:06 fill clock. All three must have matured last year.
    past = d.index.year<year
    label_end = d.index.to_series().shift(-max(HORIZONS))
    eligible = tradable(d)&d.is_st.eq(False)&label_end.dt.year.lt(year)
    return np.flatnonzero(past & eligible.to_numpy(dtype=bool) & np.isfinite(targets).all(axis=1))


def fit_walk(d, inputs, folder, years, variants=VARIANTS, seeds=SEEDS, epochs=EPOCHS):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = {k:torch.from_numpy(arr) for k,arr in inputs.items()}
    future = outcomes(d,HORIZONS)
    target = (future.to_numpy()/risk_scale(d).to_numpy()[:,None]/np.sqrt(HORIZONS)).clip(-3,3)
    columns = ["one","five","twenty","weight",*SCALES]
    folder.mkdir(exist_ok=True,parents=True)
    for year in years:
        train = annual_mask(d,year,target)
        test = np.flatnonzero(d.index.year==year)
        if len(train)<500 or not len(test):
            raise ValueError("Insufficient history or empty test")
        for key in variants:
            for seed in seeds:
                dest = folder/f"{year}_{key}_{seed}.parquet"
                if dest.exists():
                    continue
                result = fit_predict(data,train,test,target,future[1].to_numpy(),key,seed,epochs)
                f = pd.DataFrame(result,index=d.index[test],columns=columns)
                f["train_n"] = len(train)
                f["label_exit"] = d.index[train.max()+max(HORIZONS)]
                if not np.isfinite(result).all() or not f.label_exit.lt(f.index.min()).all():
                    raise ArithmeticError("Invalid predictions or training horizon")
                temp = dest.with_suffix(".tmp")
                f.to_parquet(temp)
                temp.replace(dest)
            print(year,key,len(train),flush=True)
