"""Long-only marked portfolios. Rebalance at the close after a signal."""
import duckdb
import numpy as np
import pandas as pd
from .multiscale import OUT, ROOT


def execute(held,cash,target,buy,sell,fee):
    delta = target*(held.sum()+cash)-held
    sold = np.where(sell,np.maximum(-delta,0),0)
    cash += sold.sum()*(1-fee)
    want = np.where(buy,np.maximum(delta,0),0)
    bought = want*min(1,cash/(max(want.sum(),1e-12)*(1+fee)))
    return (held-sold+bought,cash-bought.sum()*(1+fee),sold.sum()+bought.sum(),
            np.abs(delta[(~sell&(delta<0))|(~buy&(delta>0))]).sum())


def market():
    with duckdb.connect() as db:
        db.execute("set threads=2;set memory_limit='1GB'")
        db.execute(f"create view px as select * from '{ROOT}/panel.parquet' where date>='2020-12-01'")
        dates = pd.DatetimeIndex(db.sql('select distinct date from px order by date').df().date)
        codes = pd.Index(db.sql('select distinct stock_code from px').df().stock_code)
        prices = np.full((len(dates),len(codes)),np.nan)
        liquid = np.zeros_like(prices,dtype=bool)
        for yr in dates.year.unique():
            f = db.execute('select date,stock_code,close*factor p,amount from px where year(date)=?',[int(yr)]).df()
            i,j = dates.get_indexer(f.date),codes.get_indexer(f.stock_code)
            prices[i,j] = f.p
            liquid[i,j] = f.amount>0
    changes = pd.DataFrame(prices).ffill().pct_change(fill_method=None).fillna(0).values
    limit = np.where(codes.str.startswith(('30','688')),.198,.098)
    return dates,codes,changes,liquid&(changes<limit),liquid&(changes>-limit)


def simulate(data,targets,stop,fee):
    dates,codes,changes,buy,sell = data
    held = np.zeros(len(codes))
    cash = 1.
    rows = []
    for i in range(dates.get_loc(min(targets)),dates.get_loc(stop)+1):
        held *= 1+changes[i]
        date = dates[i]
        traded = blocked = 0.
        if date in targets:
            idx,weights = targets[date]
            goal = np.zeros(len(codes))
            goal[idx] = weights
            held,cash,traded,blocked = execute(held,cash,goal,buy[i],sell[i],fee)
        nav = cash+held.sum()
        rows.append((date,nav,held.sum()/nav,traded/nav,blocked/nav))
    return pd.DataFrame(rows,columns=['date','nav','exposure','traded','blocked'])


def portfolios(d):
    data = market()
    dates,codes = data[:2]
    stats,streams = [],[]
    for period,g in d.groupby('period'):
        targets = {k:{} for k in ['market','static','short','long','joint','tilt','timed','constant']}
        budget = .75
        for day,f in g.groupby('entry'):
            idx = codes.get_indexer(f.code)
            if idx.min()<0:
                raise ValueError('unknown code')
            targets['market'][day] = idx,np.ones(len(f))/len(f)
            for key in ['static','short','long','joint']:
                selected = (f[key].rank(pct=True)>.8).to_numpy()
                targets[key][day] = idx,selected/selected.sum()
            w = np.ceil(f.joint.rank(pct=True).to_numpy()*5)
            w /= w.sum()
            for key,b in [('tilt',1),('timed',.5+.5*f.breadth.iloc[0]),('constant',budget)]:
                targets[key][day] = idx,w*b
        stop = dates[dates.get_loc(g.entry.max())+5]
        for name,goal in targets.items():
            for bp in [10,20]:
                path = simulate(data,goal,stop,bp/10000)
                path['period'],path['strategy'],path['bp'] = period,name,bp
                streams.append(path)
                v = path.nav.to_numpy()
                stats.append(dict(period=period,strategy=name,bp=bp,start=path.date.iloc[0],
                    end=stop,total=v[-1]-1,annual=v[-1]**(242/(len(v)-1))-1,
                    drawdown=(v/np.maximum.accumulate(v).clip(min=1)-1).min(),
                    exposure=path.exposure.mean(),turnover=path.traded.sum()/len(goal),
                    blocked=path.blocked.sum()/len(goal)))
    pd.DataFrame(stats).to_csv(OUT/'portfolios.csv',index=False)
    pd.concat(streams).to_csv(OUT/'nav.csv',index=False)
