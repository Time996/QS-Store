"""Evaluate archived forecasts with delayed prices, paired days and T+1 inventory."""
import numpy as np
import pandas as pd
from .phase import OUT as PHASE, PRIOR, TIMES, MODELS, inventory
from .research_review import stationary

OUT=PHASE.parent/'signal_quality'
RF=1.015**(1/252)-1


def load_orders():
    scores=pd.read_csv(PHASE/'scores.csv.gz')
    prices=pd.read_csv(PRIOR/'execution_inputs.csv').query("pool=='trade'")
    orders=scores[scores.second.isin(TIMES)].merge(prices,on=['date','second'],how='outer',
                                                  validate='one_to_one').sort_values(['date','second'])
    columns=['prev','now','later']+[m+'_return' for m in MODELS]
    if (not np.isfinite(orders[columns]).all().all() or (orders[['prev','now','later']]<=0).any().any()
            or not orders.groupby('date').second.apply(lambda s:list(s)==TIMES).all()):
        raise ValueError('check prices or signal alignment')
    return orders.reset_index(drop=True)


def consensus(orders):
    # Only use forecasts. Later prices are reserved for evaluation.
    p=orders[[m+'_return' for m in MODELS]].to_numpy()
    direction=np.where((p>0).all(1),1,np.where((p<0).all(1),-1,0))
    return np.where(np.abs(np.median(p,axis=1))>=.001,direction,0)


def sharpe(r):
    r=np.asarray(r)
    sd=r.std(axis=-1,ddof=1)
    return np.divide((r.mean(axis=-1)-RF)*np.sqrt(252),sd,
                     out=np.full_like(sd,np.nan),where=sd>1e-12)


def interval(values):
    return np.nanquantile(values,[.025,.975])


def evaluate(orders):
    daily=[]
    scores=[]
    stats=[]
    forecasts={name:np.sign(orders[name+'_return'].values) for name in MODELS}
    forecasts['consensus']=consensus(orders)
    move=(orders.later/orders.now-1).values
    blocks=stationary(orders.date.nunique(),5)
    for name,signal in forecasts.items():
        for side,sign in [('buy',1),('reduce',-1)]:
            selected=signal==sign
            correct=(sign*move>0)&selected
            paired=pd.DataFrame(dict(n=selected,hit=correct)).groupby(orders.date).sum()
            n=paired.n.values[blocks].sum(axis=1)
            hit=paired.hit.values[blocks].sum(axis=1)
            lo,hi=interval(hit[n>0]/n[n>0]) if n.any() else (np.nan,np.nan)
            scores.append(dict(model=name,side=side,calls=selected.sum(),days=(paired.n>0).sum(),
                               coverage=selected.mean(),accuracy=correct.sum()/selected.sum() if selected.any() else np.nan,
                               lo=lo,hi=hi,base=(sign*move>0).mean(),
                               mean_signed_bp=1e4*sign*move[selected].mean() if selected.any() else np.nan))
    for bp in (0,5,10):
        targets={'fixed45':np.full(len(orders),.45),'fixed40':np.full(len(orders),.40)}
        targets.update({name:orders[name+'_target'] for name in MODELS})
        targets['consensus']=.45+.20*forecasts['consensus']
        for name,target in targets.items():
            path=inventory(orders,target,bp,0 if name.startswith('fixed') else .10)
            nav=path.groupby('date').nav.last()
            ret=nav.div(nav.shift(fill_value=1)).sub(1).values
            if name=='fixed45':
                base45=ret
            if name=='fixed40':
                base40=ret
            baseline='fixed40' if name in ('fixed40','consensus') else 'fixed45'
            base=base40 if baseline=='fixed40' else base45
            daily.append(pd.DataFrame(dict(date=nav.index,model=name,bp=bp,nav=nav.values,net=ret)))
            s=sharpe(ret[blocks])
            lo,hi=interval(s)
            diff=s-sharpe(base[blocks])
            dlo,dhi=interval(diff)
            stats.append(dict(model=name,bp=bp,days=len(ret),total=nav.iloc[-1]-1,sharpe=float(sharpe(ret)),
                              lo=lo,hi=hi,baseline=baseline,vs_fixed=float(sharpe(ret)-sharpe(base)),diff_lo=dlo,diff_hi=dhi,
                              drawdown=(path.nav/path.nav.cummax().clip(lower=1)-1).min(),
                              exposure=path.exposure.mean(),trades=path.trade.ne(0).sum(),
                              turnover=(path.trade.abs()*orders.now/(1e6*path.nav)).sum(),
                              constrained=path.unfilled.ne(0).sum(),fees=path.cost.sum()))
    return pd.DataFrame(scores),pd.DataFrame(stats),pd.concat(daily)


def run():
    orders=load_orders()
    scores,stats,daily=evaluate(orders)
    OUT.mkdir(exist_ok=True)
    scores.to_csv(OUT/'directions.csv',index=False)
    stats.to_csv(OUT/'sharpe.csv',index=False)
    daily.to_csv(OUT/'daily.csv',index=False)
    print(scores.round(4).to_string(index=False))
    print(stats[stats.bp==5].round(4).to_string(index=False))


if __name__=='__main__':
    run()
