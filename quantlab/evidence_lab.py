"""Historical alert diagnostics with training-only cutoffs."""
import numpy as np
import pandas as pd
from .evidence_data import OUT

NAMES = {'geometry':'区间位置基准','short':'近五分钟','setup':'＋半小时形态','session':'＋全日路径',
         'year':'＋历史走势','context':'＋市场与估值','depth':'＋盘口与订单','ten':'＋十档失衡','local':'日内＋盘口订单（独立对照）'}
EVENTS = {'breakout':'五分钟突破','held_up':'突破且半小时仍在高点上方',
          'reversal':'高位转跌','held_down':'转跌且半小时仍低于判断价'}


def independent(frame):
    keep = []
    last = {}
    for r in frame.sort_values(['date','code','second']).itertuples():
        key = (r.date,r.code)
        if r.second-last.get(key,-1800)>=1800:
            keep.append(r.Index)
            last[key] = r.second
    return frame.loc[keep]


def geometry(f,y):
    loc = (f.price-f.low30)/(f.high30-f.low30).replace(0,np.nan)
    group = np.floor(loc.fillna(.5)*10).clip(0,9)
    data = f[f.train].groupby(group)[y].agg(['sum','size'])
    rate = (data['sum']+10*f.loc[f.train,y].mean())/(data['size']+10)
    return group.map(rate).fillna(f.loc[f.train,y].mean())


def auc(y,x):
    n = y.sum()
    return (x.rank()[y].sum()-n*(n+1)/2)/(n*(len(y)-n)) if 0<n<len(y) else np.nan


def evaluate(scores):
    stats,alerts,daily = [],[],[]
    for name,g in scores.groupby('pool'):
        for y in EVENTS:
            f = g[g.rising].copy() if y in ('reversal','held_down') else g.copy()
            for key in NAMES:
                if (key in ('depth','local') and name=='wooer') or (key=='ten' and name!='wooer_l2'):
                    continue
                p = geometry(f,y) if key=='geometry' else f[key+'_'+y]
                line = p[f.train].quantile(.9)
                test = f[~f.train].copy()
                test['prob'] = p[~f.train]
                test['hit'] = test[y]
                for (date,code),part in test.groupby(['date','code']):
                    pred = part.prob>=line
                    daily.append(dict(pool=name,event=y,branch=key,date=date,code=code,
                        n=len(part),positives=part.hit.sum(),alerts=pred.sum(),
                        correct=(pred & part.hit).sum(),false_alarms=(pred & ~part.hit).sum(),
                        misses=(~pred & part.hit).sum(),auc=auc(part.hit,part.prob),
                        brier=((part.hit.astype(float)-part.prob)**2).mean()))
                selected = test[test.prob>=line]
                unique = independent(selected)
                use = unique[['date','code','second','price','high30','low30','prob','hit','ret5','ret30']].copy()
                use['pool'],use['event'],use['branch'] = name,y,key
                alerts.append(use)
                actual = test[y].astype(float)
                stats.append(dict(pool=name,event=y,branch=key,n=len(test),days=test.date.nunique(),
                    positives=test[y].sum(),base=actual.mean(),auc=auc(test[y],test.prob),
                    brier=((actual-test.prob)**2).mean(),constant=((actual-f.loc[f.train,y].mean())**2).mean(),
                    cutoff=line,selected=len(selected),precision=selected.hit.mean(),
                    recall=selected.hit.sum()/test.hit.sum() if test.hit.sum() else np.nan,
                    false_alarms=int((~selected.hit).sum()),misses=int(test.hit.sum()-selected.hit.sum()),separate=len(unique),wins=unique.hit.sum(),rate=unique.hit.mean(),
                    mean30=unique.ret30.mean(),median30=unique.ret30.median()))
    pd.DataFrame(daily).to_csv(OUT/'daily.csv',index=False)
    pd.concat(alerts).to_csv(OUT/'alerts.csv',index=False)
    result = pd.DataFrame(stats)
    result.to_csv(OUT/'evaluation.csv',index=False)
    return result


def run(args):
    if args.rebuild:
        from .evidence_data import build
        build()
    if args.fit or args.rebuild:
        from .evidence_net import run as fit
        fit()
    if args.report:
        result = pd.read_csv(OUT/'evaluation.csv')
    else:
        result = evaluate(pd.read_parquet(OUT/'scores.parquet'))
    from .evidence_report import render
    render(result)
    print(OUT)
    return 0
