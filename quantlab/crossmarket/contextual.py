"""Condition each security on currently observable market, peer and mature style returns."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .forecast import CONTEXT, environment
from .perception import compress, load
from .ranks import TECHNICAL, load_ranks, sections
from .source import Market

PEERS=("fade5","trend20","calm","volume_jump","shock","last15")
STYLES=("size","money","fade5","trend20","distance52","low_rv")
CONDITIONS=len(CONTEXT)+len(PEERS)+len(STYLES)


def peers(size,liquidity,values):
    """Leave the security itself out of the peer mean. Shrink sparse groups towards neutral."""
    if not np.isfinite(size).all() or not np.isfinite(liquidity).all():
        raise ValueError("Unknown peer bucket")
    def bucket(x):
        return np.floor((x+1)*2.5).astype(int).clip(0,4)
    groups=5*bucket(size)+bucket(liquidity)
    result=np.empty_like(values,dtype=np.float32)
    for k,x in enumerate(values.T):
        ok=np.isfinite(x)
        numbers=np.bincount(groups,weights=ok.astype(float))[groups]-ok
        individual=np.where(ok,x,0)
        sums=np.bincount(groups,weights=individual)[groups]-individual
        result[:,k]=sums/(numbers+8.)
    return result


def mature_styles(clocks,observed,profiles,lookback=13,horizon=20):
    """A cohort closed on t enters the state only on the next trading date."""
    if (np.any(np.diff(observed)<=0) or np.any(np.diff(clocks)<=0) or horizon<1
            or lookback<1 or len(observed)!=len(profiles)):
        raise ValueError("Invalid style calendar")
    out=np.zeros((len(clocks),profiles.shape[1]),dtype=np.float32)
    stops=np.searchsorted(observed+horizon,clocks,side="left")
    for i,stop in enumerate(stops):
        if stop:
            block=profiles[max(0,stop-lookback):stop]
            if not np.isfinite(block).all():
                raise ValueError("Missing matured style statistic")
            out[i]=np.tanh(8*block.mean(axis=0))
    return out


def contexts(m,data,raw):
    env=environment(data,raw)
    t=data.t.to_numpy(dtype=int)
    groups=sections(t)
    week=~m.dates.to_period("W-FRI").duplicated()
    effects=[]
    schedule=[]
    factors=data[list(STYLES)].to_numpy(dtype=np.float32)
    y=data.y20.to_numpy(dtype=np.float32)
    local=data[list(PEERS)].to_numpy(dtype=np.float32)
    size=data["size"].to_numpy()
    amount=data.money.to_numpy()
    other=np.empty_like(local)
    for sl in groups:
        i=t[sl.start]
        other[sl]=peers(size[sl],amount[sl],local[sl])
        if week[i] and i+20<len(m.dates):
            # Relative return-rank difference between style tails on a completed cohort.
            z=factors[sl]
            masks=(z>=.6,z<=-.6)
            def avg(mask):
                return (y[sl]@mask)/np.maximum(mask.sum(axis=0),1.)
            effects.append(avg(masks[0])-avg(masks[1]))
            schedule.append(i)
    dates,lookup=np.unique(t,return_inverse=True)
    memo=mature_styles(dates,np.array(schedule),np.array(effects))
    state=np.column_stack([env.loc[dates].to_numpy()/3.,memo])
    out=np.column_stack([state[lookup],other])
    if not np.isfinite(out).all():
        raise ValueError("Non-finite context")
    return compress(out)


def targets(data):
    """5d rank, 20d rank, clipped excess return, and the event of a loss of 8% or more."""
    r=data.r20.to_numpy(dtype=float)
    excess=r-data.groupby("t").r20.transform("mean").to_numpy()
    return np.column_stack((data.y5,data.y20,np.clip(excess/.12,-2.,2.),
                            np.where(np.isfinite(r),r<=-.08,np.nan))).astype(np.float32)


def prepare(root,folder):
    m=Market(root)
    data=load_ranks(root)
    cols=["t","sid","shock","uptrend","calm"]
    raw=pd.read_parquet(root/"signals.parquet",columns=cols).sort_values(["t","sid"]).reset_index(drop=True)
    context=contexts(m,data,raw)
    del raw
    encoded=load(root,folder,len(data))
    core=compress(data[list(TECHNICAL)].to_numpy(dtype=np.float32))
    y=targets(data)
    return m,data[["t","sid"]].copy(),np.column_stack([encoded,core,context]),y
