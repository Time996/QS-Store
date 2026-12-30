"""Aligned multi-resolution price, activity, disclosure and morning tokens for conditional learning."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ..intraday.sources import digest
from . import DAILY, MINUTES, REPORT, ROOT
from .ranks import center, sections
from .reversals import ages, filings, INPUT
from .source import Market
from .windows import CAPACITY, parts

STEPS=(1,5,21,126)
PATCHES=6
CHANNELS=("return","variation","downside","activity","pressure")
TAPE=("early_turn","last_share","imbalance","locus","relative_mean","range","jumps",
      "morning_risk","down_share","push","coverage")
EVENT=("recent","month","older","unknown")
N_PATH=len(STEPS)*PATCHES*len(CHANNELS)
WIDTH=N_PATH+len(TAPE)+len(EVENT)
MISSING=-128


def compress(x):
    """Separate missing code. Unit-scaled values use at most half a bin of quantization error."""
    return np.where(np.isfinite(x),np.rint(np.clip(x,-1.,1.)*127.),MISSING).astype(np.int8)


def curves(close,amount,turn):
    """Prefix i contains data with index < i. A halt cannot look like a flat zero return."""
    r=np.diff(np.log(np.where(close>0.,close,np.nan)),axis=0,prepend=np.nan)
    good=np.isfinite(r)&(amount>0)&np.isfinite(turn)&(turn>=0)
    def cumulative(x):
        return np.vstack((np.zeros(close.shape[1]),np.cumsum(np.where(good,x,0.),axis=0,dtype=float)))
    return [cumulative(x) for x in (good,r,r*r,np.minimum(r,0.)**2,np.log1p(np.maximum(0,turn)),
                                     np.sign(r)*amount,amount)]


def patch(sums,t,j,w,lag):
    """Aggregate a completed patch. All scales end no later than the prior close."""
    if w<1 or lag<0 or np.any(t<0) or np.any(t>=len(sums[0])):
        raise ValueError("Invalid history")
    right=t-w*lag
    left=right-w
    n,move,risk,down,activity,pressure,volume=[v[right.clip(min=0),j]-v[left.clip(min=0),j] for v in sums]
    visible=(left>=0)&(n>=np.ceil(w*.8))
    count=np.maximum(1.,n)
    energy=np.maximum(risk,0.)
    scaled=np.column_stack((np.tanh(move/(.04*np.sqrt(w))),
                            np.tanh((np.sqrt(energy/count)-.023)/.026),
                            np.where(energy>1.e-12,2*down/np.maximum(energy,1.e-12)-1,0.),
                            np.tanh((activity/count-1.)/1.25),
                            pressure/np.maximum(volume,1.)))
    scaled[~visible]=np.nan
    return compress(scaled)


def paths(m,keys,result):
    """Block by symbol so short and multi-year windows can share the same prefix sums."""
    js=keys.sid.to_numpy(dtype=np.int32)
    ts=keys.t.to_numpy(dtype=np.int32)
    for start in range(0,len(m.symbols),128):
        sl=slice(start,start+128)
        index=np.flatnonzero((js>=start)&(js<sl.stop))
        if not len(index):
            continue
        t,j=ts[index],js[index]-start
        close=m.close[:,sl].astype(float)*m.factor[:,sl]
        sums=curves(close,m.amount[:,sl].astype(float),m.turn[:,sl].astype(float))
        column=0
        for w in STEPS:
            for lag in range(PATCHES-1,-1,-1):
                result[index,column:column+len(CHANNELS)]=patch(sums,t,j,w,lag)
                column+=len(CHANNELS)


def morning_features(frame,reference,adv):
    """Bar-direction proxies. No quote, trade-side, closing amount, or future fill inputs."""
    x=frame
    amt=x.early_qty.to_numpy(dtype=float)
    risk=x.risk_bp.to_numpy(dtype=float)
    with np.errstate(invalid="ignore",divide="ignore"):
        raw=np.column_stack((amt*reference/adv,x.last_qty/amt,x.imbalance,x.locus,x.relative_mean,
                             x.range_bp,x.jumps,risk,(x.down_bp/np.where(risk>0,risk,np.nan))**2,
                             x.late_push))
    raw[~np.isfinite(raw)]=np.nan
    raw[x.seen.to_numpy()<24]=np.nan
    return raw


def early(m,keys,files):
    clock=keys.t.to_numpy()
    ticker=keys.sid.to_numpy()
    lookup=np.full(m.shape,-1,dtype=np.int32)
    lookup[clock,ticker]=np.arange(len(keys))
    tape=np.full((len(keys),len(TAPE)),np.nan,dtype=np.float32)
    adv=keys.adv.to_numpy()
    for file in files:
        for b in pq.ParquetFile(file).iter_batches(batch_size=64000,use_threads=False):
            f=b.to_pandas()
            t,j=m.coordinates(pd.to_datetime(f.date),f.symbol)
            row=lookup[t,j]
            ok=row>=0
            loc=row[ok]
            if not ok.any():
                continue
            if np.isfinite(tape[loc,-1]).any():
                raise ValueError("Duplicate eligible morning")
            keep=f.loc[ok]
            tape[loc,:-1]=morning_features(keep,m.p1000[t[ok],j[ok]],adv[loc])
            tape[loc,-1]=keep.seen.to_numpy()/29.
    coverage=tape[:,-1].copy()
    for sl in sections(clock):
        tape[sl,:-1]=center(tape[sl,:-1])
    return compress(tape),coverage


def events(age):
    return compress(np.column_stack(((age>0)&(age<=5),(age>=6)&(age<=20),age>20,age<0)))


def contract(root,folder):
    return dict(source=digest(Path(__file__)),event_code=digest(Path(__file__).with_name("reversals.py")),
                event=INPUT.sha,calendar=digest(root/"calendar.json"),ranks=digest(root/"ranks.json"),
                lineage=digest(folder/"windows.json"),shape=[*STEPS,PATCHES,WIDTH])


def load(root,folder,n):
    saved=json.loads((root/"perception.json").read_text())
    dest=root/"perception.npy"
    if saved["input"]!=contract(root,folder) or saved["output"]!=digest(dest):
        raise ValueError("Multi-resolution panel does not match the inputs")
    a=np.load(dest,mmap_mode="r",allow_pickle=False)
    if a.shape!=(n,WIDTH) or a.dtype!=np.int8:
        raise ValueError("Invalid tensor layout")
    return a


def run(root,folder,source,filing_path,report):
    m=Market(root)
    m.verify()
    inputs=parts(m,folder,source)
    index=json.loads((root/"ranks.json").read_text())
    if digest(root/"ranks.parquet")!=index["result"]:
        raise ValueError("Rank cache changed")
    keys=pd.read_parquet(root/"ranks.parquet",columns=["t","sid","adv"])
    if keys.duplicated(["t","sid"]).any() or not keys.t.is_monotonic_increasing:
        raise ValueError("Invalid schedule")
    a=ages(m,filings(filing_path))[0]
    age=a[keys.t,keys.sid]
    del a
    temp=root/"perception.partial"
    result=np.lib.format.open_memmap(temp,mode="w+",dtype=np.int8,shape=(len(keys),WIDTH))
    result[:,-len(EVENT):]=events(age)
    print("disclosures",len(age),flush=True)
    paths(m,keys,result)
    print("multi-scale history complete",flush=True)
    tape,coverage=early(m,keys,inputs["history"])
    result[:,N_PATH:N_PATH+len(TAPE)]=tape
    seen=dict(rows=np.ones(len(keys),int),morning=np.isfinite(coverage),morning24=coverage>=24/29,
              file_date=age>0,post5=(age>0)&(age<=5))
    for i,w in enumerate(STEPS):
        ix=i*len(CHANNELS)*PATCHES
        valid=result[:,ix:ix+PATCHES*len(CHANNELS):len(CHANNELS)]!=MISSING
        seen[f"all_{w}d"]=valid.all(axis=1)
        seen[f"last_{w}d"]=valid[:,-1]
    result.flush()
    del result
    path=root/"perception.npy"
    temp.replace(path)
    meta=dict(input=contract(root,folder),output=digest(path))
    (root/"perception.json").write_text(json.dumps(meta,sort_keys=True)+"\n")
    coverage=pd.DataFrame(seen).groupby(m.dates[keys.t].year).sum().rename_axis("year")
    report.mkdir(parents=True,exist_ok=True)
    coverage.to_csv(report/"perception_coverage.csv")
    print(coverage.sum().to_dict(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--capacity",type=Path,default=CAPACITY)
    p.add_argument("--source",type=Path,default=MINUTES)
    p.add_argument("--filings",type=Path,default=DAILY/"fundamentals.parquet")
    p.add_argument("--report",type=Path,default=REPORT)
    a=p.parse_args()
    run(a.root,a.capacity,a.source,a.filings,a.report)
