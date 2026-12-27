"""Single-stock time-series research for 002130. Prices and trade dates are separate."""
from pathlib import Path
import numpy as np
import pandas as pd
from .wall_ticks import OUT, ROOT, calendar

FACTORS = ['large_flow','runs','absorption','late_flow']
SPLIT = '2026-09-01'
REPORT = ROOT/'study'


def imbalance(values):
    denom = values.abs().sum()
    return values.sum()/denom if denom else 0.


def daily(frame):
    frame = frame.sort_values(['time_s','tran_id'])
    clock = frame.time_s
    valid = clock.between(34200,41399) | clock.between(46800,53819)
    q = frame.loc[valid].copy()
    if q.empty or not q.side.isin(['B','S']).all():
        raise ValueError('Invalid continuous session or trade side')
    q['sign'] = q.side.map({'B':1,'S':-1})
    q['order'] = np.where(q.sign==1,q.buy_order_id,q.sale_order_id)
    q['signed'] = q.sign*q.volume*q.price_x10000/10000.
    # The source sometimes renumbers orders. Use side, never ID magnitude, for direction.
    groups = q.groupby(['side','order'],sort=False)
    orders = groups.agg(sign=('sign','first'),first=('time_s','first'),
                        amount=('signed','sum'))
    large = orders.amount[orders.amount.abs()>=500000]
    # At least three consecutive distinct initiating orders, gaps <=3 seconds.
    block = (orders.sign.ne(orders.sign.shift()) | orders['first'].diff().gt(3)).cumsum()
    streak = orders.amount[block.groupby(block).transform('size')>=3]
    m = q.groupby(q.time_s//60).agg(start=('price_x10000','first'),
        end=('price_x10000','last'),net=('signed','sum'))
    sell = m[m.net<0]
    absorption = (sell.end/sell.start-1).mean()
    return dict(rows=len(frame),shares=frame.volume.sum(),distinct=frame.tran_id.nunique(),
        id_direction_agreement=((q.buy_order_id>q.sale_order_id)==(q.sign==1)).mean(),
        large_orders=len(large),large_flow=imbalance(large),runs=imbalance(streak),
        absorption=absorption,late_flow=imbalance(q.loc[q.time_s>=52200,'signed']))


def build_panel():
    prices=pd.read_csv(ROOT.parent/'daily.csv',dtype={'code':str})
    prices=prices.loc[prices.code=='002130'].sort_values('date').set_index('date')
    cols=['time_s','tran_id','side','volume','price_x10000','buy_order_id','sale_order_id']
    rows=[]
    for record in calendar():
        day=record['trade_date']
        p=OUT/(day+'.parquet')
        row=dict(date=day,expected=record['row_count'],usable=False)
        if p.exists():
            f=pd.read_parquet(p,columns=cols)
            if f.isna().any().any() or (f.volume<=0).any() or (f.price_x10000<=0).any():
                row['issue']='invalid fields'
            else:
                row.update(daily(f))
                row['volume_error']=abs(row['shares']/(100*prices.at[day,'volume'])-1)
                row['usable']=row['rows']==row['distinct']==row['expected'] and row['volume_error']<.001
        rows.append(row)
    df=pd.DataFrame(rows).set_index('date').sort_index()
    df.to_csv(REPORT/'coverage.csv')
    print(len(df),df.usable.sum(),df.rows.sum(),flush=True)
    prices.loc["2026-04-01":,["close","volume"]].to_csv(REPORT/"prices.csv")
    return prices,df[df.usable]


def signals(panel):
    # Use only the recent 2026 block. Earlier scattered dates are for coverage checks.
    values=panel.loc['2026-04-01':,FACTORS]
    ranks=values.rolling(41,min_periods=41).rank(method='average')
    scores=(ranks-1)/40
    scores['combined']=scores.mean(axis=1,skipna=False)
    return scores


def simulate(prices,score,horizon,fee,start,end):
    moves=prices.close.pct_change(fill_method=None)
    valid=score.dropna().loc[start:end]
    free=0
    events=[]
    for date,value in valid.items():
        i=prices.index.get_loc(date)
        entry=i+1
        exit_pos=entry+horizon
        if (value<.75 or entry<free or exit_pos>=len(prices)
                or prices.index[exit_pos]>end or moves.iloc[entry]>=.098):
            continue
        while exit_pos<len(prices) and moves.iloc[exit_pos]<=-.098:
            exit_pos+=1
        if exit_pos>=len(prices) or prices.index[exit_pos]>end:
            continue
        ratio=prices.close.iloc[exit_pos]/prices.close.iloc[entry]
        events.append(dict(signal=date,entry=prices.index[entry],exit=prices.index[exit_pos],
                           score=value,net=ratio*(1-fee)/(1+fee)-1))
        free=exit_pos
    return events


def mark_to_market(close,events,fee):
    multipliers=pd.Series(1.,index=close.index)
    held=0
    for event in events:
        entry,exit_day=event['entry'],event['exit']
        path=close.loc[entry:exit_day]
        held+=len(path)-1
        multipliers.loc[entry]/=1+fee
        multipliers.loc[path.index[1:]]*=(1+path.pct_change(fill_method=None).iloc[1:])
        multipliers.loc[exit_day]*=1-fee
    equity=multipliers.cumprod()
    drawdown=equity/equity.cummax().clip(lower=1)-1
    return equity,drawdown.min(),held


def matched_exposure(close,first,fee,events):
    """One-day trades only. Uniform random schedules with identical trade count."""
    daily=(close.shift(-1)/close).iloc[first:-1].to_numpy()*(1-fee)/(1+fee)
    rng=np.random.default_rng(2130)
    draws=rng.random((10000,len(daily)))
    selected=np.argpartition(draws,len(events)-1,axis=1)[:,:len(events)]
    samples=daily[selected].prod(axis=1)-1
    observed=np.prod([1+e['net'] for e in events])-1
    return dict(random_median=np.median(samples),random_p05=np.quantile(samples,.05),
                random_p95=np.quantile(samples,.95),fraction_at_least=(samples>=observed).mean())


def evaluate(prices,panel):
    scores=signals(panel)
    scores.to_csv(REPORT/'signals.csv')
    groups=[('development','2026-04-01','2026-08-31'),('holdout',SPLIT,prices.index[-1])]
    rows,ledger,curves=[],[],[]
    for stage,start,end in groups:
        dates=scores.dropna().loc[start:end].index
        if len(dates)<2:
            continue
        first=prices.index.get_loc(dates[0])+1
        close=prices.close.loc[:end]
        for cost in [10,20]:
            fee=cost/10000
            bench=close.iloc[-1]/close.iloc[first]*(1-fee)/(1+fee)-1
            for h in [1,3,5,10]:
                forward=close.shift(-1-h)/close.shift(-1)*(1-fee)/(1+fee)-1
                avg=forward.reindex(dates).mean()
                for name in scores:
                    events=simulate(prices,scores[name],h,fee,start,end)
                    key=dict(stage=stage,factor=name,horizon=h,bps=cost)
                    ledger.extend([{**key,**e} for e in events])
                    net=np.array([e['net'] for e in events])
                    curve=np.r_[1.,np.cumprod(1+net)]
                    equity,dd,held=mark_to_market(close.iloc[first:],events,fee)
                    if not np.isclose(equity.iloc[-1],curve[-1]):
                        raise ValueError((key, equity.iloc[-1],curve[-1],close.index[first],events[:2]))
                    if cost==10:
                        curves.append(equity.rename(f"{stage}_{name}_{h}"))
                    comparison={}
                    if stage=="holdout" and h==1 and events:
                        comparison=matched_exposure(close,first,fee,events)
                    rows.append(dict(**key,**comparison,daily_drawdown=dd,held_days=held,trades=len(net),cumulative=curve[-1]-1,
                        buy_hold=bench,win=(net>0).mean() if len(net) else None,
                        mean_net=net.mean() if len(net) else None,all_start_mean=avg,
                        exit_drawdown=(curve/np.maximum.accumulate(curve)-1).min(),
                        without_best=(curve[-1]/(1+net.max())-1) if len(net)>1 else None))
    if curves:
        pd.concat(curves,axis=1).to_csv(REPORT/"equity.csv")
    pd.DataFrame(ledger).to_csv(REPORT/'ledger.csv',index=False)
    pd.DataFrame(rows).to_csv(REPORT/'results.csv',index=False)


if __name__=='__main__':
    REPORT.mkdir(exist_ok=True,parents=True)
    evaluate(*build_panel())
