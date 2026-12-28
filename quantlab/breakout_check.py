"""Separate prior momentum and event-day move from the breakout itself."""
import numpy as np
import pandas as pd
from .expanded import panel,prepare,REPORT,mean,shift,duckdb,percentile


def compare(mask,eligible,ret,buckets):
    """Exclude signal stocks from controls. Require >= 5 controls per cell."""
    n,m=mask.shape
    keys=(np.arange(n)[:,None]*128+np.nan_to_num(buckets)).astype(int)
    ctr=eligible&~mask
    weights=np.bincount(keys[ctr],minlength=n*128)
    amounts=np.bincount(keys[ctr],weights=ret[ctr],minlength=n*128)
    ok=eligible&mask&(weights[keys]>=5)
    control=(amounts/weights.clip(min=1))[keys]
    def avg(a):
        return np.where(ok,a,0).sum(1)/ok.sum(1).clip(min=1)
    return ok.sum(1),avg(ret),avg(control)


def year(db,dates,yr):
    a=dates.searchsorted(str(yr));b=dates.searchsorted(str(yr+1))
    idx=dates[a-90:b+6]
    df=db.execute("select * from base where date between ? and ?",[idx[0],idx[-1]]).df()
    j,codes=pd.factorize(df.stock_code)
    i=idx.get_indexer(df.date)
    def mat(col):
        v=np.full((len(idx),len(codes)),np.nan)
        v[i,j]=df[col].to_numpy(dtype=float,na_value=np.nan)
        return v
    close=mat('close')*mat('factor')
    high=mat('high')*mat('factor')
    amount=mat('amount')
    cap=mat('circ_mv')
    r=close/shift(close)-1
    liquid=(mat('is_st')==0)&(mean(amount,20)>=5e7)&(amount>0)&np.isfinite(shift(close,60))&np.isfinite(mean(r,20))
    move=shift(close)/shift(close,21)-1
    valid=liquid&np.isfinite(move)
    peak=shift(pd.DataFrame(high).rolling(20).max().values)
    breakout=close>peak
    def bins(x,n):
        return np.ceil(percentile(x,valid)*n)-1
    size=bins(cap,4)
    momentum=bins(move,4)
    daily=bins(r,6)
    cash=bins(mean(amount,20),4)
    exitpx=shift(close,-6)
    net=exitpx/shift(close,-1)*.999/1.001-1
    tradable=np.isfinite(net)&(shift(amount,-1)>0)&(shift(amount,-6)>0)&(shift(r,-1)<.098)&(shift(r,-6)>-.098)
    rows=[]
    for label,group in [('市值',size),('市值和前期动量',size*4+momentum),
                         ('市值和前期动量及当日涨幅',(size*4+momentum)*6+daily),
                         ('成交额和前期动量及当日涨幅',(cash*4+momentum)*6+daily)]:
        n,t,c=compare(breakout,valid&np.isfinite(group)&tradable,net,group)
        table=pd.DataFrame(dict(date=idx,exit_date=pd.Series(idx).shift(-6),method=label,n=n,net=t,matched=c,excess=t-c))
        rows.append(table[(idx.year==yr)&(n>=10)])
    return pd.concat(rows)


if __name__=='__main__':
    with duckdb.connect() as db:
        dates=panel(db)
        prepare(db,dates)
        frames=[]
        for yr in range(2011,2027):
            frames.append(year(db,dates,yr))
            print(yr,flush=True)
        pd.concat(frames).to_csv(REPORT/'breakout.csv',index=False)
