"""Time-series uncertainty for daily equal-weight event cohorts."""
from math import erfc, sqrt
import pandas as pd
import numpy as np
from .expanded import REPORT,ROOT


def hac(values,lag=10):
    v=np.asarray(values,dtype=float)
    if len(v)<30:
        return np.nan
    x=v-v.mean()
    var=x@x
    for k in range(1,lag+1):
        var+=2*(1-k/(lag+1))*(x[k:]@x[:-k])
    return sqrt(max(0,var))/len(x)


def summarize(events,by):
    rows=[]
    for key,g in events.groupby(by):
        g=g.sort_values('date')
        excess=g.net-g.matched
        err=hac(excess)
        offset=excess.groupby(g.offset).mean()
        yearly=excess.groupby(g.date.str[:4]).mean()
        rows.append(dict(zip(by,key),sessions=len(g),stock_events=g.n.sum(),net=g.net.mean(),
            matched=g.matched.mean(),excess=excess.mean(),low=excess.mean()-1.96*err,
            high=excess.mean()+1.96*err,positive_years=int((yearly>0).sum()),years=len(yearly),
            offset_min=offset.min(),offset_max=offset.max(),locked=g.locked.mean(),no_buy=g.no_buy.mean(),
            net20=(g.gross+(g.gross-g.net)*(-2*1.001/1.002)).mean(),
            p=erfc(abs(excess.mean()/err)/sqrt(2)) if err>0 else np.nan))
    return pd.DataFrame(rows)


def single():
    # Independent intraday check: 5-minute selling pressure with and without price resilience.
    pack=np.load(ROOT.parent/'public/study/wall_net/bars.npz')
    dates=pack['dates']
    assert max(dates)<='2026-12-18'
    x=pack['x']
    sell=(x[:,:,2]<-.25)&(x[:,:,-1]>0)
    price=x[:,:,0]
    # Positive next-bar flow and price, excluding lunch and overnight.
    confirm=(x[:,1:,2]>0)&(price[:,1:]>.001)
    confirm[:,23]=False
    resilient=sell&(price>=-.001)
    day=pd.DataFrame(dict(resilient=resilient.sum(1)/sell.sum(1).clip(min=1),
        confirmed=(resilient[:,:-1]&confirm).sum(1)/sell.sum(1).clip(min=1),
        late=x[:,-6:,2].mean(1)),index=dates)
    day.loc[sell.sum(1)==0,['resilient','confirmed']]=np.nan
    day.loc[x[:,:,-1].sum(1)<40,:]=np.nan
    px=pd.read_csv(ROOT.parent/'public/study/behavior/close.csv',index_col='date').close
    assert px.index.equals(day.index)
    day['three_day']=day.confirmed.rolling(3).mean()
    rows=[]
    for col in day:
        threshold=day[col].rolling(40,min_periods=35).quantile(.75).shift()
        for h in [1,3,5]:
            outcome=px.shift(-1-h)/px.shift(-1)*.999/1.001-1
            for start,end in [('2026-04-01','2026-08-31'),('2026-09-01','2026-12-18')]:
                valid=day[col].notna()&threshold.notna()&(px.index>=start)&(px.index<=end)
                valid &= pd.Series(px.index<=end,index=px.index).shift(-1-h,fill_value=False)
                subset=outcome[valid]
                flag=day.loc[valid,col]>threshold[valid]
                a,b=subset[flag],subset[~flag]
                rows.append(dict(signal=col,h=h,start=start,n=len(a),other_n=len(b),
                    net=a.mean(),other=b.mean(),diff=a.mean()-b.mean(),win=(a>0).mean()))
    pd.DataFrame(rows).to_csv(REPORT/'single.csv',index=False)


def run():
    events=pd.read_csv(REPORT/'events.csv')
    events['period']=np.select([events.date<'2021',events.date<'2024'],['2011-20','2021-23'],'2024-26')
    events=events[~(((events.date<'2021')&(events.exit_date>='2021'))|
                    ((events.date<'2024')&(events.exit_date>='2024')))].copy()
    whole=events[events.trend=='全体']
    s=summarize(whole,['period','signal'])
    s['p_adjusted']=(s.p*8).clip(upper=1)
    s.to_csv(REPORT/'summary.csv',index=False)
    state=summarize(events,['period','signal','context','trend'])
    state['p_adjusted']=(state.p*48).clip(upper=1)
    state.to_csv(REPORT/'state.csv',index=False)
    overlap=whole[whole.signal.isin(['收复后三日内突破','突破前日高点'])].pivot(
        index=['period','date'],columns='signal',values='net').dropna()
    overlap['delta']=overlap['收复后三日内突破']-overlap['突破前日高点']
    print(overlap.groupby(level=0).delta.agg(['count','mean',hac]))
    overlap.to_csv(REPORT/'paired.csv')
    single()


if __name__=='__main__':
    run()
