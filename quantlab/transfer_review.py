"""Score only information available before each order. VWAP is a benchmark, not a fill."""
import numpy as np
import pandas as pd
from .evidence_data import TICKS,second
from .evidence_lab import auc,EVENTS,OUT as PRIOR
from .research_review import inference, stationary

OUT=PRIOR.parent/'transfer'
NAMES={'ridge':'正则回归','full':'正则回归＋背景','linear':'线性层','self':'单股注意力','transfer':'跨股预训练','context':'单股＋背景','both':'跨股＋背景'}
TIMES=[1800,3660,7380,9240,11100]


def vwap(ticks,anchor):
    ok,t=second(ticks.time_s.to_numpy())
    price=ticks.price_x10000.to_numpy()[ok]/10000
    volume=ticks.volume.to_numpy()[ok]
    choose=(t>=anchor+3)&(t<anchor+33)
    if not choose.any() or volume[choose].sum()==0:
        return np.nan
    return np.average(price[choose],weights=volume[choose])


def quotes(d):
    frames=[]
    for date,g in d[d.second.isin(TIMES)].groupby('date'):
        ticks=pd.read_parquet(TICKS/'002130'/f'{date}.parquet',columns=['time_s','price_x10000','volume'])
        a=g.copy()
        a['now']=[vwap(ticks,t) for t in a.second]
        a['later']=[vwap(ticks,t+1800) for t in a.second]
        frames.append(a)
    result=pd.concat(frames)
    result[['pool','date','second','now','later']].to_csv(OUT/'execution_inputs.csv',index=False)


def metrics(d):
    rows,dayrows=[],[]
    for pool,g in d.groupby('pool'):
        for event in EVENTS:
            f=g[g.rising] if event in ['reversal','held_down'] else g
            actual=f[event].astype(float)
            for model in NAMES:
                score=f[model+'_'+event]
                err=(actual-score)**2
                rows.append(dict(pool=pool,event=event,model=model,n=len(f),days=f.date.nunique(),
                    prevalence=actual.mean(),avg_probability=score.mean(),auc=auc(f[event],score),
                    brier=err.mean(),daily_brier=err.groupby(f.date).mean().mean()))
                for date,v in err.groupby(f.date).mean().items():
                    dayrows.append(dict(pool=pool,event=event,date=date,model=model,brier=v))
    pd.DataFrame(rows).to_csv(OUT/'metrics.csv',index=False)
    panel=pd.DataFrame(dayrows)
    panel.to_csv(OUT/'day_errors.csv',index=False)
    test=panel[panel.pool=='trade'].pivot(index='date',columns=['event','model'],values='brier')
    pairs=[('ridge','self'),('full','both'),('self','transfer'),('self','context'),('context','both')]
    diffs={(event,b,a):test[event,a]-test[event,b] for event in EVENTS for a,b in pairs}
    paired=pd.DataFrame(diffs).dropna()
    paired.columns.names=['event','candidate','baseline']
    if len(paired)<30:
        raise ValueError('insufficient paired days')
    summary=inference(paired,5)
    summary['better_days']=(paired>0).sum()
    summary.reset_index().to_csv(OUT/'paired.csv',index=False)


def clock_interval(g,wait,move):
    # Re-estimate the clock-specific wait rate inside each resampled history.
    if g.date.nunique()<30:
        return np.nan,np.nan
    table=g.assign(wait=wait,move=move).pivot(index='date',columns='second',values=['wait','move'])
    idx=stationary(len(table),5)
    w=table.wait.to_numpy()[idx]
    m=table.move.to_numpy()[idx]
    diff=(w-np.nanmean(w,axis=1,keepdims=True))*m
    return np.nanquantile(np.nanmean(diff,axis=(1,2)),[.025,.975])


def execution(d):
    rows=[]
    for pool,raw in d.groupby('pool'):
        g=raw.dropna(subset=['now','later'])
        move=(g.later/g.now-1)*1e4
        for model in NAMES:
            pred=g[model+'_return']
            for side,sign in [('buy',-1),('sell',1)]:
                wait=(pred*sign>0).astype(float)
                delta=wait*move*sign
                random=(wait-wait.mean())*move*sign
                clock=(wait-wait.groupby(g.second).transform('mean'))*move*sign
                by_day=clock.groupby(g.date).mean()
                lo,hi=clock_interval(g,wait,move*sign)
                rows.append(dict(clock_lo=lo,clock_hi=hi,pool=pool,model=model,side=side,n=len(g),missing=len(raw)-len(g),
                    wait_rate=wait.mean(),vs_immediate=delta.mean(),vs_random=random.mean(),
                    vs_clock=clock.mean(),after_1bp=clock.mean()-1,days=len(by_day),positive_days=(by_day>0).sum()))
    pd.DataFrame(rows).to_csv(OUT/'execution.csv',index=False)


def run(args):
    if args.fit:
        from .transfer_model import run as fit
        fit()
    if not args.report:
        scores=pd.read_csv(OUT/'scores.csv.gz')
        if args.fit or not (OUT/'execution_inputs.csv').exists():
            quotes(scores)
        metrics(scores)
        keys=['pool','date','second']
        prices=pd.read_csv(OUT/'execution_inputs.csv')[keys+['now','later']]
        orders=scores[scores.second.isin(TIMES)].merge(prices,on=keys,how='left',validate='one_to_one')
        execution(orders)
    from .transfer_report import render
    render()
    print(OUT)
    return 0
