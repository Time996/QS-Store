"""Single-stock expanding forecasts, five-session targets and next-close fills."""
import argparse
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from .signal_quality import sharpe, interval, stationary

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/daily_walk'
CODES=['002130','002475','002281','002463','300308','300502']
END='2026-12-10'


def load(path):
    with duckdb.connect() as db:
        d=db.execute("""select stock_code,date,close*factor px,amount,is_st
                        from read_parquet(?) where stock_code in (select unnest(?))
                        and date<=? order by date""",[str(path),CODES,END]).df()
        calendar=db.execute("""select distinct date from read_parquet(?) where date<=?
                               order by date""",[str(path),END]).df().date
    if set(d.stock_code)!=set(CODES) or d.duplicated(['date','stock_code']).any():
        raise ValueError('check panel')
    return {k:f.set_index('date').reindex(calendar) for k,f in d.groupby('stock_code')}


def features(d):
    p=d.px.ffill()
    r=p.pct_change(fill_method=None)
    x={}
    for n in [5,20,60,120,240]:
        x['momentum'+str(n)]=p/p.shift(n)-1
        x['vol'+str(n)]=r.rolling(n).std()
        x['high'+str(n)]=p/p.rolling(n).max()-1
    x['volume']=d.amount.rolling(5).mean()/d.amount.rolling(60).mean()-1
    return pd.DataFrame(x).replace([np.inf,-np.inf],np.nan)


def forecasts(d):
    x=features(d)
    p=d.px.ffill()
    y=p.shift(-6)/p.shift(-1)-1
    result=pd.Series(np.nan,index=d.index)
    # Last label used to fit a year must exit before January 1.
    exits=d.index.to_series().shift(-6)
    for year in sorted(set(d.index.year[d.index.year>=2020])):
        train=(exits.dt.year<year)&x.notna().all(axis=1)&y.notna()
        sample=x.loc[train]
        if len(sample)<400:
            raise ValueError('insufficient history')
        z=((x-sample.mean())/sample.std().replace(0,1)).clip(-4,4)
        a=z.loc[train].to_numpy()
        b=np.sign(y[train].to_numpy())
        beta=np.linalg.solve(a.T@a+len(a)*.05*np.eye(a.shape[1]),a.T@(b-b.mean()))
        test=d.index.year==year
        result.loc[test]=z.loc[test].to_numpy()@beta+b.mean()
    return result


def simulate(p,liquid,limit,targets,bp):
    # Portfolio values in units of starting capital. A rebalance is at most once per day.
    ret=p.pct_change(fill_method=None).fillna(0).values
    cash,held,blocked,turnover=1.,0.,0,0.
    nav=[]
    exposure=[]
    for move,ok,cap,goal in zip(ret,liquid,limit,targets,strict=True):
        held*=1+move
        if np.isfinite(goal):
            total=held+cash
            delta=goal*total-held
            if not ok or (delta>0 and move>=cap) or (delta<0 and move<=-cap):
                blocked+=1
            else:
                delta=min(delta,cash/(1+bp/1e4))
                cash-=delta+abs(delta)*bp/1e4
                held+=delta
                turnover+=abs(delta)/total
        nav.append(cash+held)
        exposure.append(held/nav[-1])
    return np.array(nav),np.mean(exposure),blocked,turnover


def evaluate(code,d):
    p=d.px.ffill()
    score=forecasts(d)
    y=p.shift(-6)/p.shift(-1)-1
    start=d.index.searchsorted('2020-01-01')
    limit=np.where((d.index>='2020-08-24') & code.startswith('30'),.198,.098)
    ok=(d.amount.gt(0)&d.is_st.eq(False)&d.px.notna()).values
    if d.is_st.iloc[start:].eq(True).any():
        raise ValueError('ST rule outside study scope')
    rules={'fixed':pd.Series(0.,index=d.index),
           'trend':np.sign(p/p.shift(60)-1),
           'ridge':np.sign(score).where(score.abs()>=.10,0)}
    rules['risk_cap']=rules['ridge']
    cap=(.2/(p.pct_change(fill_method=None).rolling(60).std()*np.sqrt(252))).clip(0,1)
    stats=[]
    alerts=[]
    for offset in range(5):
        idx=np.arange(start+offset,len(d)-6,5)
        for name,rule in rules.items():
            sig=rule.iloc[idx].fillna(0).values
            sig=np.where(ok[idx],sig,0)
            targets=np.full(len(d),np.nan)
            targets[idx+1]=.5+.3*sig
            if name=='risk_cap':
                targets[idx+1]=np.minimum(targets[idx+1],cap.iloc[idx].values)
            if offset==0 and name in ['trend','ridge']:
                for i,v in zip(idx,sig):
                    alerts.append((code,name,d.index[i],d.index[i+1],d.index[i+6],v,y.iloc[i]))
            for bp in [5,10,20]:
                wealth,exposure,blocked,turn=simulate(p.iloc[start-1:],ok[start-1:],limit[start-1:],targets[start-1:],bp)
                net=wealth[1:]/wealth[:-1]-1
                pred=sig!=0
                actual=y.iloc[idx].values
                row=dict(code=code,model=name,offset=offset,bp=bp,days=len(net),
                         calls=int(pred.sum()),coverage=pred.mean(),
                         hit=(sig[pred]*actual[pred]>0).mean() if pred.any() else np.nan,
                         total=wealth[-1]-1,sharpe=float(sharpe(net)),
                         drawdown=(wealth/np.maximum.accumulate(wealth)-1).min(),
                         exposure=exposure,blocked=blocked,turnover=turn)
                for direction,label in [(1,'buy'),(-1,'reduce')]:
                    selected=sig==direction
                    row[label+'_n']=int(selected.sum())
                    row[label+'_hit']=(direction*actual[selected]>0).mean() if selected.any() else np.nan
                    row[label+'_base']=(direction*actual>0).mean()
                if offset==0 and bp==10:
                    # Descriptive counterfactual, never an input to trading decisions.
                    matched=np.full(len(d),np.nan)
                    matched[idx+1]=exposure
                    benchmark=simulate(p.iloc[start-1:],ok[start-1:],limit[start-1:],matched[start-1:],bp)[0]
                    base=benchmark[1:]/benchmark[:-1]-1
                    row['matched_sharpe']=float(sharpe(base))
                    ix=stationary(len(net),20,repetitions=999)
                    row['diff_lo'],row['diff_hi']=interval(sharpe(net[ix])-sharpe(base[ix]))
                stats.append(row)
    return stats,alerts


def main(path):
    stats,alerts=[],[]
    for code,d in load(path).items():
        rows,signals=evaluate(code,d)
        stats.extend(rows)
        alerts.extend(signals)
    OUT.mkdir(exist_ok=True)
    panel=pd.DataFrame(stats)
    panel.to_csv(OUT/'results.csv',index=False)
    pd.DataFrame(alerts,columns='code model signal entry exit direction forward'.split()).to_csv(OUT/'signals.csv',index=False)
    print(panel.query('offset==0 and bp==10').round(3).to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--panel',type=Path,default=ROOT/'data/research/expanded/panel.parquet')
    main(parser.parse_args().panel)
