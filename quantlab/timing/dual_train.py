"""Joint T+1 policy for two clocks with isolated morning and afternoon projections."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from ..intraday.sources import digest
from . import END, MINUTES, PRIMARY, ROOT
from .deep_data import make_arrays, raw_minutes
from .deep_policy import SEEDS, EPOCHS, PositionNet, TapeEncoder, sharpe_tensor
from .dual_clock import PM, aligned, afternoon_input, clocks
from .evaluate import read_data
from .execution import tradable
from .features import risk_scale, outcomes

ARCHITECTURES=("direction","joint")
YEARS=tuple(range(2019,END.year+1))


class DualPosition(nn.Module):
    """The morning branch has no route from any afternoon observation."""
    def __init__(self,n_context,n_state,n_pm):
        super().__init__()
        self.am=PositionNet(n_context,n_state,"robust")
        self.afternoon=TapeEncoder(42,6)
        self.pm=nn.Sequential(nn.Linear(12+n_context+n_state+n_pm+3,32),nn.SiLU(),nn.Dropout(.12),
                              nn.Linear(32,16),nn.SiLU(),nn.Linear(16,2))

    def forward(self,x):
        prior,_,_=self.am(x)
        pm=self.pm(torch.cat([x["context"],x["regime"],x["pm_context"],self.afternoon(x["afternoon"]),prior],dim=1))
        # Separate chronological forecast heads. Shared five-day information reduces round trips.
        logits=torch.stack([.5*prior[:,0]+.25*prior[:,1]+.25*prior[:,2],.6*pm[:,0]+.4*pm[:,1]],dim=1)
        weights=.05+.9*torch.sigmoid(5*logits)
        return torch.cat([prior,pm],dim=1),weights


def proxy(weights, moves, days):
    """Prior-day target provides a conservative sale budget. Realised inventory is replayed separately."""
    before,after=weights[:,0],weights[:,1]
    intraday,overnight=moves[:,0],moves[:,1]
    # A morning purchase can't be unwound in the afternoon. The denominator accounts
    # for the move between the two decision prices. Never fill through a missing day.
    morning_nav=(1+before*intraday).clamp(min=.2)
    am_end=before*(1+intraday)/morning_nav
    old_pm=after[:-1]*(1+overnight[:-1])/(1+after[:-1]*overnight[:-1]).clamp(min=.2)
    locked=F.relu(before[1:]-old_pm)*(1+intraday[1:])/morning_nav[1:]
    close_w=torch.maximum(locked,after[1:])
    turn=(before[1:]-old_pm).abs() + (close_w-am_end[1:]).abs()*morning_nav[1:]
    pnl=morning_nav[1:]*(1+close_w*overnight[1:])-1-.00125*turn
    valid=days[1:]-days[:-1]==1
    return pnl[valid],turn[valid],locked,close_w


def objective(weights,moves,days):
    pnl,turn,_,_=proxy(weights,moves,days)
    blocks=pnl.numel()//126
    if not blocks:
        raise ValueError("Insufficient complete windows")
    segments=sharpe_tensor(pnl[-blocks*126:].reshape(blocks,126))
    weak=np.log(blocks)-torch.logsumexp(-segments,dim=0)
    return .7*sharpe_tensor(pnl)+.3*weak-.25*turn.mean()


def fit(data,truth,moves,train,test,seed,architecture):
    if architecture not in ARCHITECTURES:
        raise ValueError(architecture)
    torch.manual_seed(seed)
    model=DualPosition(data["context"].shape[1],data["regime"].shape[1],data["pm_context"].shape[1])
    opt=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.025)
    idx=torch.as_tensor(train,dtype=torch.long)
    pack={k:x[idx] for k,x in data.items()}
    y=torch.tensor(truth[train],dtype=torch.float32)
    r=torch.tensor(moves[train],dtype=torch.float32)
    model.train()
    for _ in range(EPOCHS):
        pred,w=model(pack)
        loss=F.smooth_l1_loss(pred,y,beta=.7)
        if architecture=="joint":
            loss=loss-.025*objective(w,r,idx)
        if not torch.isfinite(loss):
            raise ValueError("Unstable objective")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
    model.eval()
    with torch.no_grad():
        pred,w=model({k:v[test] for k,v in data.items()})
    return np.column_stack([w.numpy(),pred.numpy()])


def windows(g,d):
    realised=clocks(g,d)
    sigma=risk_scale(d)
    longer=outcomes(d)
    afternoon=(pd.Series(g.price[:,PM+6],index=g.dates).where(g.quantity[:,PM+6]>0)*d.factor)
    carry=afternoon.shift(-5)/afternoon-1
    truth=pd.DataFrame(dict(daytime=realised.am/(sigma*.60), day=realised.day/sigma, five=longer[5]/sigma/np.sqrt(5.),
                            night=realised.pm/(sigma*.75), carry5=carry/sigma/np.sqrt(5.)))
    return truth.clip(-3,3).to_numpy(),realised[["am","pm"]].to_numpy()


def prepare(root,minutes,code):
    meta,panel,market=read_data(root)
    d=panel.loc[code]
    raw=raw_minutes(minutes,meta,("SH" if code.startswith("6") else "SZ")+code)
    grid=aligned(raw,d.index)
    return meta,d,market,raw,grid


def contract(meta,code):
    sources=("dual_train","dual_clock","deep_policy","deep_data","features","execution")
    return dict(code=code,cutoff=END.isoformat(),sessions=meta["sessions"],style=meta["style"],
                revision=meta["minute_revision"],architectures=list(ARCHITECTURES),seeds=list(SEEDS),epochs=EPOCHS,
                files={k:digest(Path(__file__).with_name(k+".py")) for k in sources},torch=torch.__version__)


def run(root,minutes,code):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    meta,d,market,raw,g=prepare(root,minutes,code)
    arrays,_=make_arrays(d,market,raw)
    arrays.update(afternoon_input(g,d))
    data={k:torch.from_numpy(a) for k,a in arrays.items()}
    del raw
    truth,moves=windows(g,d)
    folder=root/"dual"/code
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/"contract.json"
    record=contract(meta,code)
    if path.exists() and json.loads(path.read_text(encoding="utf8"))!=record:
        raise ValueError("Changed experiment")
    path.write_text(json.dumps(record,indent=2)+"\n",encoding="utf8")
    eligible=(tradable(d) & d.is_st.eq(False)).to_numpy(dtype=bool)&np.isfinite(truth).all(axis=1)
    for year in YEARS:
        test=np.flatnonzero(d.index.year==year)
        train=np.flatnonzero(eligible & (np.arange(len(d))+5<test[0]))
        if len(train)<500:
            raise ValueError("Insufficient samples")
        for architecture in ARCHITECTURES:
            dest=folder/f"{architecture}_{year}.parquet"
            if dest.exists():
                continue
            trials=[fit(data,truth,moves,train,test,seed,architecture) for seed in SEEDS]
            out=pd.DataFrame(np.mean(np.stack(trials).astype(float),axis=0),index=d.index[test],
                             columns="am pm daytime day five night carry5".split())
            out["last_label"]=d.index[train.max()+5]
            if not np.isfinite(out.drop(columns="last_label")).all().all() or out.last_label.max()>=out.index.min():
                raise ValueError("Invalid annual output")
            tmp=dest.with_suffix(".tmp")
            out.to_parquet(tmp)
            tmp.replace(dest)
            print(year,architecture,len(train),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--minutes",type=Path,default=MINUTES)
    p.add_argument("--code",default=PRIMARY)
    args=p.parse_args()
    run(args.root,args.minutes,args.code)
