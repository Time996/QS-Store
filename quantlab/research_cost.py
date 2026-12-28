"""Matched execution experiments using frozen cross-sectional forecasts."""
import numpy as np
import pandas as pd
from .multiscale import ROOT, SCORED
from .signal_portfolio import execute, market

OUT = ROOT.parents[2]/'reports'/'papers'
RULES = ['full','retain','partial','combined']


def target(scores,held,rule):
    # Rank is observed at the signal close. Membership uses actual prior positions.
    if rule not in RULES or not np.isfinite(scores).all() or not len(scores):
        raise ValueError('invalid rule or scores')
    ranks = pd.Series(scores).rank(pct=True).to_numpy()
    picks = ranks>.8
    if not picks.any():
        raise ValueError('no eligible top group')
    if rule in ('retain','combined'):
        priority = ranks + ((held>0)&(ranks>.65))
        order = np.argsort(-priority,kind='stable')
        picks = np.isin(np.arange(len(ranks)),order[:picks.sum()])
    weights = picks/picks.sum()
    if rule in ('partial','combined') and held.sum()>0:
        weights = .5*weights+.5*held/held.sum()
    return weights


def simulate(data,signals,rule,bp):
    dates,codes,changes,buy,sell = data
    held = np.zeros(len(codes))
    cash = 1.
    rows = []
    first,last = min(signals),max(signals)
    goal = None
    for t in range(first,last+7):
        held *= 1+changes[t]
        traded = 0.
        if goal is not None:
            held,cash,traded,_ = execute(held,cash,goal,buy[t],sell[t],bp/10000)
            goal = None
        nav = cash+held.sum()
        if t>first:
            rows.append((dates[t],nav,traded/nav,held.sum()/nav,np.count_nonzero(held>1e-12)))
        if t in signals:
            ids,x = signals[t]
            goal = np.zeros(len(codes))
            goal[ids] = target(x,held[ids],rule)
    return pd.DataFrame(rows,columns=['date','nav','traded','exposure','names'])


def build():
    data = market()
    dates,codes = data[:2]
    frame = pd.read_parquet(SCORED,columns=['period','date','entry','code','joint'])
    paths = []
    for period,g in frame.groupby('period'):
        signals = {}
        for date,f in g.groupby('date'):
            t = dates.get_loc(date)
            ids = codes.get_indexer(f.code)
            if ids.min()<0 or f.code.duplicated().any() or not f.entry.eq(dates[t+1]).all():
                raise ValueError('inconsistent signal grid')
            signals[t] = ids,f.joint.to_numpy()
        for bp in [0,10,20,30]:
            for rule in RULES:
                p = simulate(data,signals,rule,bp)
                p['rule'],p['period'],p['bp'],p['decisions'] = rule,period,bp,len(signals)
                paths.append(p)
    OUT.mkdir(parents=True,exist_ok=True)
    pd.concat(paths,ignore_index=True).to_csv(OUT/'paths.csv',index=False)


if __name__=='__main__':
    build()
