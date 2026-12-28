"""Quote-change OFI proxy. Three-second snapshots cannot recover individual orders."""
import numpy as np
import pandas as pd
from .depth_fill import DEST
from .research_cost import OUT


def signed_flow(b,a,q,r):
    # At unchanged price, both comparisons are true and give the queue change.
    return ((b>=b.shift())*q-(b<=b.shift())*q.shift()
            -(a<=a.shift())*r+(a>=a.shift())*r.shift())


def windows(raw):
    f = raw.sort_values('time_ms').drop_duplicates('time_ms').copy()
    clock = f.time_ms
    f = f[clock.between(34200000,41399999)|clock.between(46800000,53819999)]
    b,a = f.bid_price_1_x10000.astype(float),f.ask_price_1_x10000.astype(float)
    q,r = f.bid_volume_1.astype(float),f.ask_volume_1.astype(float)
    good = (b>0)&(a>b)&(q>0)&(r>0)
    b,a,q,r = [v[good] for v in (b,a,q,r)]
    segment = f.time_ms[good].diff().ne(3000).cumsum()
    mid = (b+a)/2
    flow = signed_flow(b,a,q,r)
    tab = pd.DataFrame(dict(imbalance=(q-r)/(q+r),spread=10000*(a-b)/mid))
    for k in [1,3,10,20]:
        tab[f'flow{k}'] = flow.rolling(k).sum()/(q+r).rolling(k).mean()
    tab['past'] = (mid/mid.shift(10)-1)*10000
    tab['future'] = (mid.shift(-10)/mid-1)*10000
    tab['delay'] = (mid.shift(-11)/mid.shift(-1)-1)*10000
    tab['cross'] = (b.shift(-10)/a-1)*10000
    tab['late_cross'] = (b.shift(-11)/a.shift(-1)-1)*10000
    anchor = segment.groupby(segment).cumcount().mod(10).eq(0)
    return tab[anchor & segment.shift(20).eq(segment.shift(-11))].copy()


def build():
    files = sorted(DEST.glob('2026-*_snapshots.parquet'))
    files = [p for p in files if p.name[:10]<='2026-07-30']
    if len(files)!=30:
        raise ValueError('expected the 30 audited 002130 sessions')
    frame = pd.concat([windows(pd.read_parquet(p)).assign(date=p.name[:10]) for p in files],
                      ignore_index=True)
    train = frame[frame.date<'2026-07-17']
    test = frame[frame.date>='2026-07-17']
    rows = []
    for cols in [['imbalance','spread'],['imbalance','spread','flow1','flow3','flow10','flow20']]:
        mu,sd = train[cols].mean(),train[cols].std()
        def design(d):
            x = ((d[cols]-mu)/sd).clip(-5,5)
            return np.column_stack([np.ones(len(x)),x])
        x = design(train)
        for h in ['future','delay']:
            w = np.linalg.lstsq(x,train[h],rcond=None)[0]
            level = np.quantile(x@w,.8)
            for date,g in test.groupby('date'):
                score = design(g)@w
                selected = score>=level
                cross = 'cross' if h=='future' else 'late_cross'
                rows.append(dict(date=date,model='flow' if len(cols)>2 else 'state',
                    horizon=h,n=len(g),signals=selected.sum(),
                    impact_ic=g.flow10.rank().corr(g.past.rank()),
                    flow_ic=g.flow10.rank().corr(g[h].rank()),
                    ic=pd.Series(score,index=g.index).rank().corr(g[h].rank()),
                    mse=np.mean((g[h]-score)**2),mid_bp=g.loc[selected,h].mean(),
                    cross_bp=g.loc[selected,cross].mean()))
    pd.DataFrame(rows).to_csv(OUT/'flow.csv',index=False)


if __name__=='__main__':
    build()
