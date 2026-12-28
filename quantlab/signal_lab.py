"""Signal evaluation and offline reporting."""
import numpy as np
import pandas as pd
from .expanded_audit import hac
from .multiscale import SCORED, OUT, FEATURES
from .signal_portfolio import portfolios

MODELS = ['static','short','long','joint','fast','slow','safety']


def evaluate(d):
    periods = []
    for period,g in d.groupby('period'):
        for family,cols in [('core',FEATURES+MODELS),('value',['earnings','book'])]:
            f = g if family=='core' else g.dropna(subset=cols)
            if f.empty:
                continue
            ranks = f.groupby('date')[cols].rank(pct=True)
            ranks.index = f.date
            mask = ranks>.8
            for h in [1,5,20]:
                y = f.set_index('date')[f'ret{h}']
                yrank = y.groupby(level=0).rank(pct=True)
                yrank -= yrank.groupby(level=0).transform('mean')
                centered = ranks-ranks.groupby(level=0).transform('mean')
                def total(frame):
                    return frame.groupby(level=0).sum()
                ic = total(centered.mul(yrank,axis=0)).div(
                    np.sqrt(total(centered**2).mul(total(yrank**2),axis=0)))
                top = total(mask.mul(y,axis=0))/total(mask)
                base = y.groupby(level=0).mean()
                for name in cols:
                    frame = pd.DataFrame(dict(ic=ic[name],net=top[name],base=base))
                    frame['period'],frame['factor'],frame['h'] = period,name,h
                    periods.append(frame.reset_index())
    daily = pd.concat(periods,ignore_index=True)
    daily.to_csv(OUT/'cohorts.csv',index=False)
    d[d.code=='002130'].to_csv(OUT/'wooer.csv',index=False)
    portfolios(d)


def summarize():
    daily = pd.read_csv(OUT/'cohorts.csv')
    rows,comparisons = [],[]
    for (p,h),g in daily.groupby(['period','h']):
        for factor,f in g.groupby('factor'):
            diff = (f.net-f.base).dropna()
            err = 1.96*hac(diff,5)
            rows.append(dict(period=p,h=h,factor=factor,days=len(diff),ic=f.ic.mean(),
                             net=f.net.mean(),excess=diff.mean(),lo=diff.mean()-err,hi=diff.mean()+err))
        table = g.pivot(index='date',columns='factor',values='net')
        for name in ['static','short','long']:
            delta = (table.joint-table[name]).dropna()
            err = 1.96*hac(delta,5)
            comparisons.append(dict(period=p,h=h,versus=name,mean=delta.mean(),
                                    lo=delta.mean()-err,hi=delta.mean()+err))
    pd.DataFrame(rows).to_csv(OUT/'summary.csv',index=False)
    pd.DataFrame(comparisons).to_csv(OUT/'comparison.csv',index=False)


def run(args):
    from .signal_report import render
    if args.book:
        from .book_language import run as study_book
        study_book()
        render()
        return 0
    if args.rebuild:
        from .signal_panel import build
        build()
    if args.fit or args.rebuild:
        from .multiscale import run as train
        train()
    OUT.mkdir(exist_ok=True,parents=True)
    if not args.report:
        if not SCORED.exists():
            raise FileNotFoundError('请先运行 python -m quantlab.expand_data 和 python -m quantlab signals --rebuild')
        evaluate(pd.read_parquet(SCORED))
    summarize()
    render()
    print(OUT)
    return 0
