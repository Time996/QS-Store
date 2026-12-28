"""Diagnostics for timing, cost and overlap in the classic-case policy."""
import pandas as pd
import numpy as np
from .wall_policy import BASE, SOURCE, CODE, START, END, account


def audit():
    cases=pd.read_csv(BASE/'all_cases.csv',dtype={'code':str})
    assert cases.confirmed.max()<START
    stats=[]
    for name,g in cases.groupby('pattern'):
        counts=g.outcome.value_counts()
        wall=g[g.code==CODE]
        stats.append(dict(pattern=name,source=g.source.iloc[0],strong=counts.get('走强',0),
            weak=counts.get('走弱',0),stocks=g.code.nunique(),dates=g.signal.nunique(),
            wall_strong=(wall.outcome=='走强').sum(),wall_weak=(wall.outcome=='走弱').sum(),
            examples=g.representative.sum()))
    quality=pd.DataFrame(stats)
    quality.to_csv(BASE/'quality.csv',index=False)
    print('Two sides >=20:',(quality[['strong','weak']].min(axis=1)>=20).sum())
    px=pd.read_csv(SOURCE,dtype={'code':str}).query('code==@CODE').set_index('date').close.sort_index().loc[START:END]
    pred=pd.read_csv(BASE/'targets.csv',index_col='date')
    assert pred.index.equals(px.index)
    rows=[]
    for name in ['policy','daily','no_label']:
        values=pred[name].iloc[:-1]
        for fee in [10,20]:
            def simulate(w):
                return account(px,w.diff().fillna(w),fee,0.,True)
            log=simulate(values)
            avg=log.actual.iloc[:-1].mean()
            baseline=account(px,{},fee,avg,True)
            # Circularly shift the exposure path; the last close is marked to market.
            shifted=[]
            for shift in range(1,len(values)):
                v=pd.Series(np.roll(values.to_numpy(),shift),index=values.index)
                shifted.append(simulate(v).nav.iloc[-1]-1)
            rows.append(dict(name=name,bps=fee,net=log.nav.iloc[-1]-1,avg=avg,
                matched=baseline.nav.iloc[-1]-1,excess=log.nav.iloc[-1]-baseline.nav.iloc[-1],
                shift_median=np.median(shifted),shift_ge=(np.array(shifted)>=log.nav.iloc[-1]-1).mean()))
    result=pd.DataFrame(rows)
    result.to_csv(BASE/'timing.csv',index=False)
    print(result.round(4).to_string(index=False))


if __name__=='__main__':
    audit()
