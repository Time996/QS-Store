"""Event study on lagged, date-and-size matched Shanghai/Shenzhen daily returns."""
import duckdb
import numpy as np
import pandas as pd
from .expand_data import ROOT

REPORT=ROOT.parents[2]/'reports'/'expanded'
END='2026-12-10'


def panel(db):
    db.execute("set threads=2;set memory_limit='3200MB';set enable_progress_bar=false")
    for name in ['daily','valuation','adj_factor','stock_basic']:
        db.execute(f"create view {name} as select * from '{ROOT}/{name}.parquet'")
    dates=db.sql("select distinct date from daily order by date").df().date
    return pd.DatetimeIndex(dates)


def group_returns(r,group,good):
    matched=np.full(r.shape,np.nan)
    for bucket in range(5):
        mask=good&(group==bucket)
        means=np.divide(np.where(mask,r,0).sum(1),mask.sum(1).clip(min=1))
        matched=np.where(mask,means[:,None],matched)
    return matched


def shift(a,n=1):
    return pd.DataFrame(a).shift(n).values


def mean(a,n):
    return pd.DataFrame(a).rolling(n).mean().values


def percentile(a,valid):
    return pd.DataFrame(np.where(valid,a,np.nan)).rank(axis=1,pct=True).values


def lagged_any(mask,n):
    return pd.DataFrame(mask).rolling(n).max().shift().fillna(0).values.astype(bool)


def prepare(db,dates):
    cache=ROOT/'panel.parquet'
    if not cache.exists():
        db.execute(f"""copy (
          select d.date,d.stock_code,d.high,d.low,d.close,d.amount,
                 v.is_st,v.circ_mv,coalesce(a.back_factor,1) as factor
          from daily d join valuation v using(stock_code,date)
          asof left join adj_factor a on d.stock_code=a.stock_code and d.date>=a.ex_date
          order by d.date,d.stock_code) to '{ROOT}/panel.tmp' (format parquet,compression zstd)""")
        (ROOT/'panel.tmp').replace(cache)
    db.execute(f"create view base as select * from '{cache}'")
    print(db.sql('select count(*),count(distinct stock_code),min(date),max(date) from base').fetchall(),flush=True)


def year_study(db,dates,year):
    first=dates.searchsorted(f'{year}-01-01')
    stop=dates.searchsorted(f'{year+1}-01-01')
    window=dates[first-90:stop+6]
    raw=db.execute("""select * from base where date between ? and ?""",
                   [window[0],window[-1]]).df()
    ids,codes=pd.factorize(raw.stock_code,sort=True)
    times=window.get_indexer(raw.date)
    if raw.duplicated(['date','stock_code']).any():
        raise ValueError('duplicate daily key')
    def wide(col):
        a=np.full((len(window),len(codes)),np.nan)
        a[times,ids]=raw[col].to_numpy(dtype=float,na_value=np.nan)
        return a
    adj=wide('factor')
    close=wide('close')*adj
    high=wide('high')*adj
    low=wide('low')*adj
    amount=wide('amount')
    cap=wide('circ_mv')
    st=wide('is_st')
    del raw,adj
    r=close/shift(close)-1
    ma=mean(close,20)
    base=(st==0)&(cap>0)&(mean(amount,20)>=5e7)&(amount>0)&np.isfinite(shift(close,60))
    base&=np.isfinite(mean(r,20))
    # All cohorts and state tags use information no later than the signal day.
    bucket=np.ceil(percentile(cap,base)*5)-1
    trend=shift(close)>shift(ma)
    prior=shift(base)==1
    breadth=(prior&trend).sum(1)/prior.sum(1).clip(min=1)
    strong=breadth>=.5
    prev=shift(close)
    loc=(close-low)/np.where(high>low,high-low,np.nan)
    unusual=amount>1.5*shift(mean(amount,20))
    down=prev<shift(close,6)*.97
    absorption=down&unusual&(low<prev*.985)&(loc>.7)&(r<.015)
    exhaustion=unusual&(high>prev*1.015)&(loc<.3)&(r>-.015)
    follow=lagged_any(absorption,3)&(close>shift(high))&(r>0)
    rally=(close>shift(high))&(r>0)
    maxret=pd.DataFrame(r).rolling(20).max().values
    amp=mean((high-low)/prev,20)
    high20=shift(pd.DataFrame(high).rolling(20).max().values)
    events={'低振幅':percentile(amp,base)<=.2,'低极端收益':percentile(maxret,base)<=.2,
            '五日反转':percentile(close/shift(close,5),base)<=.2,
            '放量收复':absorption,'放量冲高回落':exhaustion,'突破前日高点':rally,
            '收复后三日内突破':follow,'突破二十日高点':close>high20}
    limits=np.where(np.array(codes.str.startswith('688'))[None,:] |
                    ((window>='2020-08-24')[:,None]&np.array(codes.str.startswith('30'))[None,:]),.198,.098)
    entry=shift(close,-1)
    exit_price=shift(close,-6)
    skip=~(shift(amount,-1)>0)|(shift(r,-1)>=limits)
    stuck=~(shift(amount,-6)>0)|(shift(r,-6)<=-limits)
    mark=pd.DataFrame(close).ffill().shift(-6).values
    gross=np.where(skip,0,mark/entry-1)
    target=np.where(skip,0,(gross+1)*.999/1.001-1)
    usable=base&np.isfinite(target)
    matched=group_returns(target,bucket,usable)
    sample=(window.year==year)&(window<=dates[-7])
    records=[]
    for name,event in events.items():
        for tag,flag in [('全体',True),('均线上',trend),('均线下',~trend)]:
            take=event&usable&flag
            n=take.sum(1)
            def avg(v):
                return np.where(take,v,0).sum(1)/n.clip(min=1)
            row=pd.DataFrame(dict(date=window,exit_date=pd.Series(window).shift(-6),
                offset=dates.get_indexer(window)%5,signal=name,trend=tag,
                context=np.where(strong,'强','弱'),n=n,net=avg(target),matched=avg(matched),
                gross=avg(gross),no_buy=avg(skip),locked=avg(stuck&~skip)))
            records.append(row[sample & (n>=10)])
    return pd.concat(records),len(codes),int(base[sample].sum())


def run():
    REPORT.mkdir(exist_ok=True,parents=True)
    with duckdb.connect() as db:
        dates=panel(db)
        prepare(db,dates)
        rows=[]; counts=[]
        for yr in range(2011,2027):
            frame,n,total=year_study(db,dates,yr)
            rows.append(frame)
            counts.append(dict(year=yr,codes_with_buffer=n,eligible_days=total))
            print(yr,n,total,len(frame),flush=True)
        pd.concat(rows).to_csv(REPORT/'events.csv',index=False)
        pd.DataFrame(counts).to_csv(REPORT/'counts.csv',index=False)


if __name__=='__main__':
    run()
