"""Expanding-window ETF selection. Fund NAV changes are research proxies."""
import json
import sqlite3
from collections import Counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from history import DB, OUT, END

STEP=20
START='2024-01-01'


def trading_days(d):
    # Fund accounting includes weekend quarter-ends. Compound into next session.
    day=pd.to_datetime(d.index).dayofweek<5
    block=pd.Series(day,index=d.index).iloc[::-1].cumsum().iloc[::-1]
    merged=(1+d).groupby(block,sort=False).prod(min_count=1)-1
    merged.index=d.index[day]
    return merged.where(d.loc[day].notna())


def panels(d,offset=0):
    z=np.log1p(d)
    features=[]
    for n in (5,20,60,120,240):
        features.extend([z.rolling(n).sum(),d.rolling(n).std()])
    x=np.stack([v.to_numpy() for v in features],axis=2)
    cumulative=(1+d.fillna(0)).cumprod()
    records=[]
    for i in range(240+offset,len(d)-STEP-1,STEP):
        available=np.isfinite(x[i]).all(axis=1)
        if available.sum()<8:
            continue
        raw=x[i,available]
        ranks=pd.DataFrame(raw).rank(pct=True).values-.5
        begin,end=i+1,i+1+STEP
        if d.iloc[begin:end+1,available].isna().any().any():
            raise ValueError('Missing holding-period NAV '+d.index[i])
        ret=(cumulative.iloc[end]/cumulative.iloc[begin]-1)[available]
        records.append(dict(date=d.index[i],entry=d.index[begin],exit=d.index[end],
                            x=ranks,y=ret, ids=np.flatnonzero(available)))
    return records


def predict(records, year):
    train=[r for r in records if r['exit']<year+'-01-01']
    test=[r for r in records if r['date'].startswith(year)]
    if not test or len(train)<12:
        raise ValueError('insufficient research windows')
    x=torch.tensor(np.vstack([r['x'] for r in train]),dtype=torch.float32)
    y=torch.tensor(np.hstack([r['y'].rank(pct=True)-.5 for r in train]),dtype=torch.float32)
    inputs=torch.tensor(np.vstack([r['x'] for r in test]),dtype=torch.float32)
    outputs=[]
    for seed in [11,29,71]:
        torch.manual_seed(seed)
        net=nn.Sequential(nn.Linear(10,24),nn.SiLU(),nn.Linear(24,12),nn.SiLU(),nn.Linear(12,1))
        opt=torch.optim.AdamW(net.parameters(),lr=.005)
        for _ in range(60):
            loss=(net(x).flatten()-y).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        outputs.append(net(inputs).detach().numpy().flatten())
    preds=np.mean(outputs,axis=0)
    for r in test:
        r['score']=preds[:len(r['ids'])]
        preds=preds[len(r['ids']):]
        r['trained']=train[-1]['exit']


def allocation(n,ids,score=None):
    target=np.zeros(n)
    chosen=ids if score is None else ids[np.argsort(-score,kind='stable')[:5]]
    target[chosen]=1/len(chosen)
    return target


def simulate(records,columns,bp):
    names=['基准 510300','候选等权','60日动量','神经网络','动态切换']
    held={name:np.zeros(len(columns)) for name in names}
    history=[]
    for r in records:
        if r['date']<START:
            continue
        ids=r['ids']
        weights=[allocation(len(columns),[columns.get_loc('510300')]),allocation(len(columns),ids),
                 allocation(len(columns),ids,r['x'][:,4]),allocation(len(columns),ids,r['score'])]
        # At signal time the preceding interval has one day left. Ignore it.
        recent=[a for a in history if a['exit']<r['date']][-12:]
        use=len(recent)==12 and np.prod([1+a[names[3]] for a in recent])>np.prod([1+a[names[1]] for a in recent])
        weights.append(weights[3] if use else weights[1])
        row={key:r[key] for key in ('date','entry','exit','trained')}
        row.update(count=len(ids),target='神经网络' if use else '候选等权',
                   picks=' / '.join(columns[weights[3]>0]),momentum=' / '.join(columns[weights[2]>0]))
        returns=r['y'].reindex(columns)
        for name,w in zip(names,weights):
            if returns[w>0].isna().any():
                raise ValueError('missing selected return')
            turnover=np.abs(w-held[name]).sum()
            drift=w*(1+returns.fillna(0).values)
            row[name]=float((1-turnover*bp/1e4)*drift.sum()-1)
            held[name]=drift/drift.sum()
        history.append(row)
    summaries=[]
    for name in names:
        wealth=np.cumprod([1]+[1+r[name] for r in history])
        returns=np.array([r[name] for r in history])
        excess=returns-((1.015)**(STEP/252)-1)
        sharpe=float(np.sqrt(252/STEP)*excess.mean()/returns.std(ddof=1))
        summaries.append(dict(name=name,bp=bp,total=wealth[-1]-1,sharpe=sharpe,
                              dd=float((wealth/np.maximum.accumulate(wealth)-1).min()),
                              win=float(np.mean([r[name]>0 for r in history]))))
    return history,summaries


def run():
    torch.set_num_threads(1)
    with sqlite3.connect(DB) as db:
        d=pd.read_sql('select * from daily',db).pivot(index='date',columns='code',values='ret')
        info=[json.loads(x[0]) for x in db.execute('select payload from disclosures order by code')]
    count=int(d.count().sum())
    d=trading_days(d)
    rec=panels(d)
    for year in sorted({r['date'][:4] for r in rec if r['date']>=START}):
        predict(rec,year)
    stats=[]
    for cost in [0,7.5,15]:
        rows,summary=simulate(rec,d.columns,cost)
        if cost==7.5:
            history=rows
        stats.extend(summary)
    robustness=[]
    for offset in range(STEP):
        sample=panels(d,offset)
        for year in sorted({r['date'][:4] for r in sample if r['date']>=START}):
            predict(sample,year)
        periods,results=simulate(sample,d.columns,7.5)
        for row in results:
            robustness.append(dict(offset=offset,rule=row['name'],total=row['total'],
                                   start=periods[0]['entry'],end=periods[-1]['exit']))
    report=json.loads((OUT.parent/'reports/report_data.json').read_text())
    core=[x['symbol'] for x in report['snapshot']['candidates'] if x['asset_type']=='etf']
    fixed=d[sorted(core)]
    for offset in range(STEP):
        sample=panels(fixed,offset)
        # Static rules need no network training. Compare both in the same fixed universe.
        for rule in ['固定池等权','固定池动量']:
            wealth=1.
            held=np.zeros(len(core))
            for r in sample:
                if r['date']<START:
                    continue
                w=allocation(len(core),r['ids'],r['x'][:,4] if rule=='固定池动量' else None)
                drift=w*(1+r['y'].reindex(fixed.columns).fillna(0).values)
                wealth*=(1-.00075*np.abs(w-held).sum())*drift.sum()
                held=drift/drift.sum()
            robustness.append(dict(offset=offset,rule=rule,total=wealth-1))
    for r in info:
        s=d[r['code']]
        r.update(start=s.first_valid_index(),days=int(s.count()))
        for n in [20,60,120,240]:
            r['r'+str(n)]=float((1+s.tail(n)).prod()-1) if s.tail(n).count()==n else None
    payload=dict(start=d.index[0],end=END,count=count,robustness=robustness,stats=stats,history=history,info=info)
    (OUT/'rotation.json').write_text(json.dumps(payload,ensure_ascii=False,allow_nan=False,indent=1))
    print(len(history),history[0]['entry'],history[-1]['exit'],Counter(r['target'] for r in history))
    print(pd.DataFrame(stats).round(4))
    print(Counter(r['holdings']['date'] if r['holdings'] else None for r in info))


if __name__=='__main__':
    run()
