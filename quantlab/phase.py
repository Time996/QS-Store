"""Observable phases and replay of a single-stock T+1 inventory."""
import numpy as np
import pandas as pd
from .transfer_review import OUT as PRIOR, TIMES, EVENTS
from .research_review import inference

OUT = PRIOR.parent/'phase'
PHASES = ['常态','低位整理','波动收缩','卖压缓和','试探突破','回踩承接','二次突破','加速上涨','高位分歧','放量下跌']
MODELS = ['flat','memory','phase']


def identify(d):
    # Compare with the preceding observed 30-minute high, never today's final high.
    prior = d.groupby('date').high30.shift()
    cross = d.price > prior
    width = (d.high30-d.low30)/d.price
    loc = (d.price-d.low30)/(d.high30-d.low30).replace(0,np.nan)
    codes = np.select([
        (d.ret_300 < -.003)&(d.flow_300 < -.1)&(d.intensity_300>d.intensity_1800),
        (loc>.7)&(d.ret_1800>0)&(d.flow_60<-.2),
        (d.ret_300>.004)&(d.flow_300>.12)&(d.ret_60>.001),
        cross,
        (d.flow_900<-.08)&(d.flow_60>0)&(d.ret_60>=0),
        width<.006,
        (d.peak240<-.25)&(d.floor240<.2)&(d.mom20.abs()<.06)
    ],[9,8,7,4,3,2,1],default=0)
    level = None
    for i,(gap,price,hit,base,flow) in enumerate(zip(
            d.second.diff(),d.price,cross,prior,d.flow_60)):
        if gap!=60:
            level=None
            if hit and codes[i]==4:
                codes[i]=0
            continue
        if level is not None and (i-start>30 or price<level*.997):
            level=None
        if hit:
            if level is not None and retested and price>peak:
                codes[i]=6
                level=None
            elif level is None:
                level,start,retested,peak=base,i,False,price
                codes[i]=4
            else:
                peak=max(peak,price)
        elif level is not None and level<=price<peak and price<=level*1.002 and flow>=0:
            codes[i]=5
            retested=True
    return codes


def inventory(g,targets,bp,band=0):
    cash=1_000_000.
    shares=available=0
    date=None
    rows=[]
    fee=bp/10000
    for row,target in zip(g.itertuples(),targets,strict=True):
        if date!=row.date:
            date=row.date
            available=shares
        p=row.now
        desired=shares if target==1 and shares else int(target*(cash+shares*p)/p/100)*100
        if abs(shares*p/(cash+shares*p)-target)<band:
            desired=shares
        delta=desired-shares
        trade=max(-available,min(delta,int(cash/(100*p*(1+fee)))*100))
        if (trade>0 and p>=row.prev*1.099) or (trade<0 and p<=row.prev*.901):
            trade=0
        cost=abs(trade)*p*fee
        cash-=trade*p+cost
        shares+=trade
        available+=min(0,trade)
        nav=cash+shares*p
        rows.append((date,row.second,target,trade,delta-trade,shares,cash,shares*p/nav,cost,nav/1e6))
    return pd.DataFrame(rows,columns='date second target trade unfilled shares cash exposure cost nav'.split())


def next_state_review(d):
    future=d.groupby('date').state.shift(-5)
    valid=d.groupby('date').second.shift(-5).sub(d.second).eq(300)
    actual=future[valid]
    rows=[]
    for name,pred in [('unchanged',d.state),('network',d.next_state),('blend',d.blend),('balanced',d.balanced)]:
        pred=pred[valid]
        for state in PHASES:
            hit=((actual==state)&(pred==state)).sum()
            n=(actual==state).sum()
            count=(pred==state).sum()
            rows.append((name,state,n,count,hit,hit/n if n else np.nan,hit/count if count else np.nan))
    pd.DataFrame(rows,columns='model state actual predicted hits recall precision'.split()).to_csv(
        OUT/'next.csv',index=False)
    # One example per state, selected by time without filtering subsequent performance.
    d.drop_duplicates('state')[['date','second','state','next_state','phase_breakout','phase_held_up',
        'rising','phase_reversal','phase_return','phase_target','ret30']].to_csv(OUT/'examples.csv',index=False)


def evaluate(d):
    next_state_review(d)
    metrics=[]
    daily={}
    for model in MODELS:
        for event in EVENTS:
            f=d[d.rising] if event in ('reversal','held_down') else d
            pred=f[model+'_'+event]
            error=(pred-f[event].astype(float))**2
            daily[model,event]=error.groupby(f.date).mean()
            metrics.append((model,event,len(f),error.mean(),daily[model,event].mean()))
    pd.DataFrame(metrics,columns=['model','event','n','brier','daily']).to_csv(OUT/'metrics.csv',index=False)
    diff=pd.DataFrame({b+'_'+e:daily[a,e]-daily[b,e] for a,b in zip(MODELS,MODELS[1:]) for e in EVENTS})
    inference(diff.dropna(),5).to_csv(OUT/'paired.csv')
    groups=d.assign(risk=d.reversal.where(d.rising).astype(float)).groupby('state')
    stats=groups.agg(n=('date','size'),days=('date','nunique'),breakout=('breakout','mean'),
                     held_up=('held_up','mean'),rising=('rising','sum'),reversal=('risk','mean'),
                     ret30=('ret30','mean'),forecast=('phase_return','mean'),target=('phase_target','mean'))
    stats.reindex(PHASES).to_csv(OUT/'stages.csv')
    valid=d.second.diff().eq(60)&d.date.eq(d.date.shift())
    pd.crosstab(d.state.shift()[valid],d.state[valid]).to_csv(OUT/'transitions.csv')
    orders=d[d.second.isin(TIMES)].merge(
        pd.read_csv(PRIOR/'execution_inputs.csv').query("pool=='trade'"),on=['date','second'],
        how='left',validate='one_to_one')
    if orders.now.isna().any() or not orders.groupby('date').size().eq(5).all():
        raise ValueError('incomplete execution prices')
    paths=[]
    results=[]
    for bp in [0,5,10]:
        for name in ['hold','half','fixed45']+MODELS+[k+'_band' for k in MODELS]:
            key=name.removesuffix('_band')
            target=orders[key+'_target'] if key in MODELS else np.full(len(orders),{'hold':1,'half':.5,'fixed45':.45}[name])
            path=inventory(orders,target,bp,.1 if name.endswith("_band") else 0)
            paths.append(path.assign(model=name,bp=bp))
            results.append((name,bp,path.nav.iloc[-1]-1,(path.nav/path.nav.cummax().clip(lower=1)-1).min(),
                            path.exposure.mean(),path.trade.ne(0).sum(),path.unfilled.ne(0).sum(),path.cost.sum()))
    pd.concat(paths).to_csv(OUT/'inventory.csv',index=False)
    pd.DataFrame(results,columns='model bp return drawdown mean_exposure trades constrained fees'.split()).to_csv(
        OUT/'portfolio.csv',index=False)


def run(args):
    if args.fit:
        from .phase_net import train
        train()
    evaluate(pd.read_csv(OUT/'scores.csv.gz'))
    from .phase_report import render
    render()
    print(pd.read_csv(OUT/'portfolio.csv').query('bp==5').to_string(index=False))
    return 0
