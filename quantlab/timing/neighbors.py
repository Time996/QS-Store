"""Point-in-time stock neighborhoods for individual signals. No present-day industry list."""

from __future__ import annotations

from pathlib import Path
import argparse
import json

import duckdb
import numpy as np
import pandas as pd

from ..intraday.sources import digest
from . import DAILY, ROOT, PRIMARY, END

K = 20


def residuals(returns, market):
    """OLS exposure estimated from the current window only, without forward filling suspensions."""
    enough=np.isfinite(returns)&np.isfinite(market[:,None])
    n=enough.sum(axis=0).clip(min=1)
    x=np.where(enough,market[:,None],0.)
    y=np.where(enough,returns,0.)
    mx=x.sum(axis=0)/n
    my=y.sum(axis=0)/n
    xx=np.where(enough,x-mx,0.)
    yy=np.where(enough,y-my,0.)
    beta=(xx*yy).sum(axis=0)/(xx*xx).sum(axis=0).clip(min=1e-9)
    return np.where(enough,yy-xx*beta,np.nan)


def correlations(residual,anchor):
    ok=np.isfinite(residual)&np.isfinite(residual[:,anchor:anchor+1])
    n=ok.sum(axis=0)
    a=np.where(ok,residual,0)
    b=np.where(ok,residual[:,anchor:anchor+1],0)
    a=np.where(ok,a-a.sum(axis=0)/n.clip(min=1),0.)
    b=np.where(ok,b-b.sum(axis=0)/n.clip(min=1),0.)
    denom=np.sqrt((a*a).sum(axis=0)*(b*b).sum(axis=0))
    return np.where((n>=90)&(denom>1e-8),(a*b).sum(axis=0)/denom.clip(min=1e-8),np.nan)


def choose(codes,anchor,r,amount,st,market,k=K):
    if len(r)!=120:
        raise ValueError("Need exactly 120 historical sessions")
    ix=codes.get_loc(anchor)
    corr=correlations(residuals(r,market),ix)
    count=np.isfinite(amount[-20:]).sum(axis=0)
    adv=np.nansum(amount[-20:],axis=0)/count.clip(min=1)
    sd=np.sqrt(np.nansum(r*r,axis=0)/np.isfinite(r).sum(axis=0).clip(min=1))
    ok=np.isfinite(corr)&(st[-1]==0)&(adv>=20_000_000)&(count>=16)&(sd>0)
    if not (sd[ix]>0 and adv[ix]>0):
        return None
    ok[ix]=False
    valid=np.flatnonzero(ok)
    if len(valid)<2*k:
        return None
    peers=valid[np.argsort(-corr[valid],kind="stable")[:k]]
    pool=valid[~np.isin(valid,peers)]
    cost=(np.log(adv[pool]/adv[ix])**2 + 4*np.log(sd[pool]/sd[ix])**2)
    matched=pool[np.argsort(cost,kind="stable")[:k]]
    order=np.r_[peers,matched]
    return pd.DataFrame(dict(code=codes[order],kind=np.repeat(["peer","matched"],k),
                             rank=np.tile(np.arange(k)+1,2),rho=corr[order],eligible=len(valid)))


def make(panel,root,code=PRIMARY):
    meta = json.loads((root/"inputs.json").read_text(encoding="utf8"))
    if meta["daily"]["panel.parquet"]!=digest(panel) or meta["style"]!=digest(root/"style.parquet"):
        raise ValueError("Panel or style history has changed")
    market=pd.read_parquet(root/"style.parquet").market
    dates=market.index
    if dates[-1]!=pd.Timestamp(END):
        raise ValueError("Inconsistent coverage")
    results=[]
    with duckdb.connect(config={"threads":1,"memory_limit":"800MB"}) as db:
        db.read_parquet(str(panel)).create_view("src")
        for year in range(2011,END.year+1):
            grid=np.flatnonzero(dates.year==year)
            sample=dates[grid[0]-121:grid[-1]+1]
            f=db.execute("""select date,stock_code,close*factor as px,amount,is_st from src
              where date between ? and ? and left(stock_code,2) in ('00','30','60','68')""",
              [sample[0],sample[-1]]).df()
            if f.duplicated(["stock_code","date"]).any():
                raise ValueError("Duplicate input")
            days=sample.get_indexer(f.date)
            if (days<0).any():
                raise ValueError("Unexpected date outside style calendar")
            cols,names=pd.factorize(f.stock_code,sort=True)
            def matrix(key):
                a=np.full((len(sample),len(names)),np.nan)
                a[days,cols]=f[key].to_numpy(dtype=float,na_value=np.nan)
                return a
            px=matrix("px")
            returns=(px[1:]/px[:-1]-1).clip(-.25,.25)
            adv,st=matrix("amount"),matrix("is_st")
            idx=market.reindex(sample).to_numpy()
            for month in dates[grid].to_period("M").unique():
                t=np.flatnonzero(sample.to_period("M")==month)[0]
                # Row t is the first signal day. returns[t-2] ends on t-1.
                selected=choose(names,code,returns[t-121:t-1],adv[t-120:t],st[t-120:t],idx[t-120:t])
                if selected is not None:
                    results.append(selected.assign(month=str(month),asof=sample[t-1],first=sample[t]))
            print(code,year,len(results),flush=True)
    if not results:
        raise ValueError("No eligible historical months")
    out=pd.concat(results,ignore_index=True)
    if not (out["asof"]<out["first"]).all():
        raise AssertionError("Selection clock violation")
    path=root/f"neighbors_{code}.parquet"
    out.to_parquet(path)
    receipt=dict(panel=meta["daily"]["panel.parquet"],style=meta["style"],code=code,
                 source=digest(Path(__file__)),result=digest(path))
    path.with_suffix(".json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf8")
    print(out.groupby("kind").rho.agg(["count","mean","median"]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",type=Path,default=DAILY/"panel.parquet")
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--code",default=PRIMARY)
    args=p.parse_args()
    make(args.panel,args.root,args.code)
