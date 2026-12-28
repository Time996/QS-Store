"""Signal-day features and forward paths. Run after quantlab.expanded."""
import duckdb
import pandas as pd
import numpy as np
from .expanded import ROOT, mean, shift, panel, prepare

CACHE = ROOT / 'breakout_paths.parquet'


def year(db, dates, yr):
    start = dates.searchsorted(str(yr))
    stop = dates.searchsorted(str(yr+1))
    idx = dates[start-90:stop+21]
    raw = db.execute('select * from base where date between ? and ?', [idx[0], idx[-1]]).df()
    j, codes = pd.factorize(raw.stock_code, sort=True)
    i = idx.get_indexer(raw.date)

    def wide(col):
        x = np.full((len(idx), len(codes)), np.nan)
        x[i,j] = raw[col].to_numpy(dtype=float, na_value=np.nan)
        return x

    f = wide('factor')
    c, high, low = [wide(k)*f for k in ('close','high','low')]
    amount, cap = wide('amount'), wide('circ_mv')
    prev = shift(c)
    ret = c/prev-1
    avg = mean(amount,20)
    ok = ((wide('is_st')==0)&(cap>0)&(avg>=5e7)&(amount>0)
          &np.isfinite(shift(c,60))&np.isfinite(mean(ret,20)))
    ceiling = shift(pd.DataFrame(high).rolling(20).max().values)
    event = c>ceiling
    t,s = np.where(event & ok & (idx.year==yr)[:,None] & (idx<=dates[-22])[:,None])
    d = pd.DataFrame(dict(date=idx[t], end=idx[t+21], code=codes[s], session=start-90+t))
    d['breadth'] = ((ok & (c>mean(c,20))).sum(1)/ok.sum(1).clip(min=1))[t]
    d['density'] = ((ok & event).sum(1)/ok.sum(1).clip(min=1))[t]
    d['rise'] = ret[t,s]
    d['extension'] = c[t,s]/ceiling[t,s]-1
    d['cap'] = np.log(cap[t,s])
    prior = np.where(avg[t-1,s]>0,avg[t-1,s],np.nan)
    d['cash'] = np.log(prior)
    d['volume'] = amount[t,s]/prior
    d['dry'] = mean(amount,5)[t-1,s]/prior
    amp = (high-low)/prev
    d['range'] = mean(amp,20)[t-1,s]
    d['squeeze'] = mean(amp,5)[t-1,s]/np.maximum(d['range'],1e-8)
    d['close_loc'] = ((c-low)/np.where(high>low,high-low,np.nan))[t,s]
    d['prior_hits'] = mean(event,10)[t-1,s]*10
    for h in (5,20,59):
        d[f'mom{h}'] = c[t-1,s]/c[t-1-h,s]-1
    limits = np.where(np.array(codes.str.startswith('688'))[None,:] |
                      ((idx>='2020-08-24')[:,None]&np.array(codes.str.startswith('30'))[None,:]),.198,.098)
    skip = ~(shift(amount,-1)>0)|(shift(ret,-1)>=limits)
    mark = pd.DataFrame(c).ffill().values
    d['skip'] = skip[t,s]
    d['locked'] = ~d['skip'] & (~(amount[t+21,s]>0)|(ret[t+21,s]<=-limits[t+21,s]))
    for h in (5,20):
        net = np.where(skip,0,shift(mark,-1-h)/shift(c,-1)*.999/1.001-1)
        d[f'net{h}'] = net[t,s]
        d[f'base{h}'] = (np.where(ok,net,0).sum(1)/ok.sum(1).clip(min=1))[t]
    path = mark[t[:,None]+np.arange(2,22),s[:,None]]/c[t+1,s,None]*.999/1.001-1
    path[skip[t,s]] = 0
    d['worst'] = path.min(1)
    d['peak'] = path.max(1)
    return d


def run():
    with duckdb.connect() as db:
        dates = panel(db)
        prepare(db, dates)
        frames = []
        for yr in range(2011,2027):
            frames.append(year(db,dates,yr))
            print(yr,len(frames[-1]),flush=True)
        pd.concat(frames,ignore_index=True).to_parquet(CACHE,index=False)


if __name__=='__main__':
    run()
