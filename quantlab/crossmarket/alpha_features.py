"""At-decision Alpha158 features, checked against the existing time-series implementation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ..alpha158 import _alpha158_defs, WINDOWS
from ..intraday.sources import digest
from . import DAILY, REPORT, ROOT
from .ranks import center, sections
from .source import Market

FIELDS = tuple(d["name"] for d in _alpha158_defs())
SCALE = 127


def features(o,h,l,c,v,vwap):
    """Each row has 61 chronologically ordered sessions ending strictly before t."""
    if c.ndim != 2 or c.shape[1]!=61 or not all(a.shape == c.shape for a in (o,h,l,v,vwap)):
        raise ValueError("Expected equally shaped 61-session inputs")
    first, high, low, last, volume, mean = (x[:,-1] for x in (o,h,l,c,v,vwap))
    width = high-low+1.e-12
    top = high-np.maximum(first,last)
    base = np.minimum(first,last)-low
    middle = 2*last-high-low
    res = dict(KMID=(last-first)/first,KLEN=(high-low)/first,KMID2=(last-first)/width,
               KUP=top/first,KUP2=top/width,KLOW=base/first,KLOW2=base/width,KSFT=middle/first,
               KSFT2=middle/width,OPEN0=first/last,HIGH0=high/last,LOW0=low/last,VWAP0=mean/last)
    def corr(x,y):
        a = x-x.mean(axis=1,keepdims=True)
        b = y-y.mean(axis=1,keepdims=True)
        z = np.sqrt((a*a).sum(axis=1)*(b*b).sum(axis=1))
        nonconstant = (np.ptp(x,axis=1)>0) & (np.ptp(y,axis=1)>0)
        return (a*b).sum(axis=1)/np.where(nonconstant & (z>0),z,np.nan)
    def signed(dx):
        total = np.abs(dx).sum(axis=1)+1.e-12
        pos = np.maximum(dx,0.).sum(axis=1)/total
        neg = np.maximum(-dx,0.).sum(axis=1)/total
        return pos,neg,pos-neg
    for w in WINDOWS:
        close,vol = c[:,-w:],v[:,-w:]
        dc,dv = (np.diff(a[:,-w-1:],axis=1) for a in (c,v))
        pct = close / c[:,-w-1:-1]
        jump = np.log1p(vol / v[:,-w-1:-1])
        pos = np.abs(pct-1)*vol
        maximum, minimum = h[:,-w:].max(axis=1),l[:,-w:].min(axis=1)
        price = close.mean(axis=1)
        time = np.arange(w,dtype=float)-(w-1)/2
        deviation = close-price[:,None]
        slope = (deviation*time).sum(axis=1)/(time@time)
        ss = (deviation**2).sum(axis=1)
        r2 = slope*slope*(time@time)/np.where(np.ptp(close,axis=1)>0,ss,np.nan)
        rank = ((close<last[:,None]).sum(axis=1)+((close==last[:,None]).sum(axis=1)+1)*.5)/w
        imax = (h[:,-w:].argmax(axis=1)+1)/w
        imin = (l[:,-w:].argmin(axis=1)+1)/w
        imax[~np.isfinite(maximum)] = np.nan
        imin[~np.isfinite(minimum)] = np.nan
        rank[~np.isfinite(price)] = np.nan
        quant = np.quantile(close,[.8,.2],axis=1)
        up, down = (dc>0).mean(axis=1),(dc<0).mean(axis=1)
        sump,sumn,sumd = signed(dc)
        vp,vn,vd = signed(dv)
        terms = dict(ROC=c[:,-w-1]/last,MA=price/last,STD=close.std(axis=1,ddof=1)/last,
                     BETA=slope/last,RSQR=r2,RESI=(last-price-slope*time[-1])/last,
                     MAX=maximum/last,MIN=minimum/last,QTLU=quant[0]/last,QTLD=quant[1]/last,
                     RANK=rank,RSV=(last-minimum)/(maximum-minimum+1.e-12),IMAX=imax,IMIN=imin,
                     IMXD=imax-imin,CORR=corr(close,np.log1p(vol)),CORD=corr(pct,jump),CNTP=up,CNTN=down,
                     CNTD=up-down,SUMP=sump,SUMN=sumn,SUMD=sumd,VMA=vol.mean(axis=1)/(volume+1.e-12),
                     VSTD=vol.std(ddof=1,axis=1)/(volume+1.e-12),
                     WVMA=pos.std(ddof=1,axis=1)/(pos.mean(axis=1)+1.e-12),VSUMP=vp,VSUMN=vn,VSUMD=vd)
        res.update({key+str(w):val for key,val in terms.items()})
    if tuple(res) != FIELDS:
        raise ValueError("Unexpected feature contract")
    a = np.column_stack(list(res.values()))
    return np.where(np.isfinite(a),a,np.nan)


def extra(m, path):
    meta = json.loads((m.root/"calendar.json").read_text())
    if digest(path) != meta["daily"]["daily"]:
        raise ValueError("Daily source changed")
    op,vol = [np.full(m.shape,np.nan,dtype=np.float32) for _ in range(2)]
    count = 0
    for b in pq.ParquetFile(path).iter_batches(batch_size=200000,columns=["date","stock_code","open","volume"],
                                              use_threads=False):
        frame=b.to_pandas()
        ids="SZ"+frame.stock_code
        sh=frame.stock_code.str.startswith("6")
        ids.loc[sh]="SH"+frame.stock_code[sh]
        t,j=m.coordinates(frame.date,ids)
        op[t,j]=frame.open.where(frame.open>0)
        vol[t,j]=frame.volume.where(frame.volume>0)
        count+=len(frame)
    if count != meta["daily_count"]:
        raise ValueError("Inconsistent stock histories")
    return op,vol


def histories(m, op, vol, t, ids):
    if t < 61:
        raise ValueError("Insufficient history")
    def take(x):
        return x[t-61:t,ids].T.astype(float)
    f = take(m.factor)
    volume = take(vol)
    return (take(op)*f,take(m.high)*f,take(m.low)*f,take(m.close)*f,volume/f,take(m.amount)/volume*f)


def spec(root):
    return dict(implementation=digest(Path(__file__)), baseline=digest(Path(__file__).parents[1]/"alpha158.py"),
                columns=list(FIELDS), scale=SCALE, ranks=digest(root/"ranks.parquet"),
                market=digest(root/"calendar.json"))


def load(root,n):
    check = json.loads((root/"alpha158.json").read_text())
    path=root/"alpha158.npy"
    if check["input"] != spec(root) or check["sha"] != digest(path):
        raise ValueError("Stale rank cache")
    scores = np.load(path,mmap_mode="r",allow_pickle=False)
    if scores.shape!=(n,len(FIELDS)) or scores.dtype!=np.int8:
        raise ValueError("Mismatched features")
    return scores


def run(root,daily,report):
    m=Market(root)
    m.verify()
    paths=pd.read_parquet(root/"ranks.parquet",columns=["t","sid"])
    op,vol=extra(m,daily/"daily.parquet")
    groups=sections(paths.t.to_numpy())
    path=root/"alpha158.tmp"
    out=np.lib.format.open_memmap(path,mode="w+",dtype=np.int8,shape=(len(paths),len(FIELDS)))
    seen=np.zeros(len(FIELDS),dtype=np.int64)
    worst=0.
    missing=0
    for n,sl in enumerate(groups,1):
        frame=paths.iloc[sl]
        t=int(frame.t.iloc[0])
        values=features(*histories(m,op,vol,t,frame.sid.to_numpy()))
        available=np.isfinite(values)
        seen+=available.sum(axis=0)
        missing+=(~available).sum()
        ranked=np.nan_to_num(center(values),nan=0.)
        out[sl]=np.rint(ranked*SCALE).astype(np.int8)
        worst=max(worst,float(abs(out[sl]/SCALE-ranked).max()))
        if n%75==0:
            print(n,len(groups),m.dates[t].date(),flush=True)
    out.flush()
    del out
    path.replace(root/"alpha158.npy")
    receipt=dict(input=spec(root),sha=digest(root/"alpha158.npy"),rows=len(paths),max_error=worst)
    (root/"alpha158.json").write_text(json.dumps(receipt,sort_keys=True)+"\n")
    result=pd.DataFrame(dict(field=FIELDS,observed=seen,total=len(paths),coverage=seen/len(paths)))
    report.mkdir(exist_ok=True,parents=True)
    result.to_csv(report/"alpha158_coverage.csv",index=False,float_format="%.8f")
    print(len(paths),"clocks",len(groups),"missing",missing,"rank error",worst)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--daily",type=Path,default=DAILY)
    p.add_argument("--report",type=Path,default=REPORT)
    a=p.parse_args()
    run(a.root,a.daily,a.report)
