"""Paired evaluation on the same timestamps across all information sets."""
import pandas as pd
import numpy as np
from .tape_windows import OUT, STAGES, HORIZONS, FLAGS

NAMES = ['当前五档','＋9 秒','＋1 分钟','＋5 分钟','＋日内位置','＋历史日线']


def scores(f,h,stage):
    p = f[[stage+h+k for k in ['down','flat','up']]].to_numpy(float)
    if not np.allclose(p.sum(1),1) or not np.isfinite(p).all() or (p<0).any():
        raise ValueError('invalid predicted probabilities')
    y = f[h+'mid'].to_numpy()
    target = np.sign(y).astype(int)+1
    opinion = p[:,2]-p[:,0]
    pred = p.argmax(1)
    conf = p.max(1)
    acc = (pred==target)
    ece = sum(abs((conf-acc)[np.floor(conf*10)==k].sum()) for k in range(11))/len(p)
    wait = opinion<-.1
    ask = f[h+'wait'].to_numpy()
    bid = f[h+'sell'].to_numpy()
    bullish = opinion>.1
    ic = pd.Series(opinion).rank().corr(pd.Series(y).rank()) if np.ptp(y) and np.ptp(opinion) else np.nan
    return dict(n=len(p),ic=ic,accuracy=acc.mean(),flat=(target==1).mean(),ece=ece,
                brier=np.square(p-np.eye(3)[target]).sum(1).mean(),
                wait_rate=wait.mean(),saving_bp=-(wait*ask).mean(),
                sell_bp=(bullish*bid).mean(),sell_random_bp=(bullish*bid).mean()-bullish.mean()*bid.mean(),
                vs_random_bp=-(wait*ask).mean()+wait.mean()*ask.mean(),
                bullish_n=bullish.sum(),cross_bp=f.loc[bullish,h+'lift'].mean())


def evaluate(d):
    if d.duplicated(['split','date','code','time']).any() or d.train.any():
        raise ValueError('duplicate or in-sample observations')
    d = d.copy()
    d.loc[d.code=='002130','split'] = 'wooer'
    rows = []
    for (split,date,code),f in d.groupby(['split','date','code']):
        for h in HORIZONS:
            for stage in STAGES:
                rows.append(dict(split=split,date=date,code=code,h=h,stage=stage,**scores(f,h,stage)))
    by_day = pd.DataFrame(rows)
    by_day.to_csv(OUT/'daily.csv',index=False)
    all_rows = []
    for (split,h),frame in by_day.groupby(['split','h']):
        for j,stage in enumerate(STAGES):
            a = frame[frame.stage==stage].set_index(['date','code'])
            b = frame[frame.stage==STAGES[max(j-1,0)]].set_index(['date','code'])
            delta = b.brier-a.brier
            per_date = delta.groupby(level=0).mean()
            per_stock = delta.groupby(level=1).mean()
            avg = a.mean(numeric_only=True).drop(['n','bullish_n']).to_dict()
            all_rows.append(dict(split=split,h=h,stage=stage,stock_days=len(a),n=a.n.sum(),
                 **avg,gain=delta.mean(),days_up=(per_date>0).sum(),days=len(per_date),
                 names_up=(per_stock>0).sum(),names=len(per_stock),bullish_n=a.bullish_n.sum()))
    summary = pd.DataFrame(all_rows)
    summary.to_csv(OUT/'scorecard.csv',index=False)
    events = []
    wooer = d[d.split=='wooer']
    for flag in FLAGS:
        part = wooer[wooer[flag].eq(True)]
        if len(part):
            for h in HORIZONS:
                for stage in ('snapshot','minutes','daily'):
                    key = stage+h
                    events.append(dict(event=flag,h=h,stage=stage,mid_bp=part[h+'mid'].mean(),
                        forecast=(part[key+'up']-part[key+'down']).mean(),**scores(part,h,stage)))
    pd.DataFrame(events).to_csv(OUT/'order_check.csv',index=False)
    return summary


def run(args):
    if args.report:
        from .tape_report import render
        render(pd.read_csv(OUT/"scorecard.csv"))
        return 0
    if args.rebuild or args.fit:
        if args.rebuild:
            from .tape_windows import build
            build()
        from .tape_train import train, order_probe
        train()
        order_probe()
    path = OUT/'predictions.parquet'
    if not path.exists():
        raise FileNotFoundError('请准备五档、日线与逐笔样本后执行 python -m quantlab tape --rebuild')
    summary = evaluate(pd.read_parquet(path))
    from .tape_report import render
    render(summary)
    print(OUT)
    return 0
