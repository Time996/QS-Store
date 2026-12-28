"""Paired stationary bootstrap on common dates; never resample names independently."""
import numpy as np
import pandas as pd
from .research_cost import OUT, RULES


def stationary(n, length, repetitions=4999, seed=3107):
    if n<2 or length<1 or repetitions<1:
        raise ValueError('invalid bootstrap size')
    rng = np.random.default_rng(seed)
    idx = rng.integers(n,size=(repetitions,n),dtype=np.int32)
    for j in range(1,n):
        follow = rng.random(repetitions) >= 1/length
        idx[follow,j] = (idx[follow,j-1]+1)%n
    return idx


def adjustment(p, method):
    p = np.asarray(p,float)
    order = np.argsort(p)
    ranked = p[order]
    m = len(p)
    if method=='holm':
        q = np.maximum.accumulate(ranked*np.arange(m,0,-1))
    elif method=='bh':
        q = np.minimum.accumulate((ranked*m/np.arange(1,m+1))[::-1])[::-1]
    else:
        raise ValueError(method)
    return q[np.argsort(order)].clip(0,1)


def inference(panel,length):
    if not np.isfinite(panel.to_numpy()).all() or not panel.index.is_unique:
        raise ValueError('need complete paired observations')
    a = panel.sort_index().to_numpy()
    obs = a.mean(0)
    idx = stationary(len(a),length)
    means = np.vstack([a[block].mean(axis=1) for block in np.array_split(idx,50)])
    noise = means-obs
    p = (1+(noise>=obs).sum(0))/(len(means)+1)
    lo,hi = np.quantile(means,[.025,.975],axis=0)
    return pd.DataFrame(dict(mean=obs,lo=lo,hi=hi,p=p,holm=adjustment(p,'holm'),
                             bh=adjustment(p,'bh'),n=len(a),block=length),index=panel.columns)


def evaluate():
    paths = pd.read_csv(OUT/'paths.csv')
    stats,tests = [],[]
    for period,g in paths.groupby('period'):
        series = {}
        for (bp,rule),frame in g.groupby(['bp','rule']):
            frame = frame.sort_values('date')
            v = frame.nav.to_numpy()
            daily = pd.Series(np.diff(np.log(np.r_[1.,v])),index=frame.date)
            series[bp,rule] = daily
            stats.append(dict(period=period,rule=rule,bp=bp,total=v[-1]-1,
                              ann=v[-1]**(242/(len(v)-1))-1,
                              drawdown=(v/np.maximum.accumulate(v).clip(min=1)-1).min(),
                              turnover=frame.traded.sum()/frame.decisions.iloc[0],
                              names=frame.names.mean(),exposure=frame.exposure.mean()))
        diff = pd.DataFrame({(bp,rule):242*(series[bp,rule]-series[bp,'full'])
                             for bp in [0,10,20,30] for rule in RULES[1:]})
        diff.columns.names = ['bp','rule']
        for length in [10,20,40]:
            test = inference(diff,length).reset_index()
            test['period'] = period
            tests.append(test)
    pd.DataFrame(stats).to_csv(OUT/'costs.csv',index=False)
    pd.concat(tests).to_csv(OUT/'paired.csv',index=False)
    raw = pd.read_csv(OUT.parent/'signals'/'cohorts.csv')
    rows = []
    for period,g in raw[raw.h==5].groupby('period'):
        # Positive top-quintile excess is the only direction evaluated.
        panel = g.assign(excess=g.net-g.base).pivot(index='date',columns='factor',values='excess').dropna()
        test = inference(panel,5).reset_index()
        test['period'] = period
        rows.append(test)
    pd.concat(rows).to_csv(OUT/'screen.csv',index=False)


if __name__=='__main__':
    evaluate()
