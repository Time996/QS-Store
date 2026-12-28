"""Five-session decision grid with features known by the signal close."""
import duckdb
import numpy as np
import pandas as pd
from .expanded import ROOT, panel, prepare, shift, mean

CACHE = ROOT/'signal_panel.parquet'
GROUPS = {
    'trend': ['momentum','near_high','efficiency'],
    'reversal': ['fade1','fade5','pullback'],
    'pressure': ['location','flow','support'],
    'activity': ['quiet','liquidity','dry'],
    'defense': ['stable','downside','low_max'],
}
FEATURES = sum(GROUPS.values(), [])


def year(db, dates, yr):
    start = dates.searchsorted(str(yr))-90
    idx = dates[start:dates.searchsorted(str(yr+1))+21]
    raw = db.execute("""select b.*,v.pe_ttm,v.pb_mrq from base b
        left join valuation v using(stock_code,date) where b.date between ? and ?""",
        [idx[0],idx[-1]]).df()
    if raw.duplicated(['date','stock_code']).any():
        raise ValueError('duplicate ticker date')
    j,codes = pd.factorize(raw.stock_code,sort=True)
    i = idx.get_indexer(raw.date)

    def wide(name):
        x = np.full((len(idx),len(codes)),np.nan)
        x[i,j] = raw[name].to_numpy(dtype=float,na_value=np.nan)
        return x

    adj = wide('factor')
    c,h,l = [wide(k)*adj for k in ['close','high','low']]
    a,cap = wide('amount'),wide('circ_mv')
    prev = shift(c)
    r = c/prev-1
    avg = mean(a,20)
    valid = ((wide('is_st')==0)&(cap>0)&(avg>=5e7)&(a>0)
             &np.isfinite(shift(c,60))&np.isfinite(mean(r,20)))
    grid = (idx.year==yr)&((np.arange(len(idx))+start)%5==0)&(idx<=dates[-22])
    t,s = np.where(valid & grid[:,None])
    d = pd.DataFrame(dict(date=idx[t],entry=idx[t+1],end=idx[t+21],code=codes[s]))
    breadth = (valid&(c>mean(c,20))).sum(1)/valid.sum(1).clip(min=1)
    d['breadth'] = breadth[t]
    d['size'] = cap[t,s]
    d['momentum'] = c[t-5,s]/c[t-60,s]-1
    ceiling = pd.DataFrame(h).rolling(20).max().values
    d['near_high'] = c[t,s]/ceiling[t,s]
    d['breakout'] = c[t,s]>ceiling[t-1,s]
    d['efficiency'] = mean(r,20)[t,s]/mean(abs(r),20)[t,s].clip(min=1e-9)
    d['fade1'] = -r[t,s]
    d['fade5'] = 1-c[t,s]/c[t-5,s]
    d['pullback'] = mean(c,20)[t,s]/c[t,s]-1
    loc = (c-l)/np.where(h>l,h-l,np.nan)
    d['location'] = loc[t,s]
    d['flow'] = mean(np.where(h>l,loc-.5,0)*a,5)[t,s]/mean(a,5)[t,s]
    d['support'] = mean(np.maximum((c-l)/prev,0)*(r<0),10)[t,s]
    d['quiet'] = -avg[t,s]/cap[t,s]
    d['liquidity'] = avg[t,s]
    d['dry'] = -mean(a,5)[t,s]/avg[t,s]
    d['stable'] = -mean((h-l)/prev,20)[t,s]
    d['downside'] = -mean(np.minimum(r,0)**2,20)[t,s]
    d['low_max'] = -pd.DataFrame(r).rolling(20).max().values[t,s]
    for col,name in [('pe_ttm','earnings'),('pb_mrq','book')]:
        vals = wide(col)[t,s]
        d[name] = 1/np.where(vals>0,vals,np.nan)
    limit = np.where(codes[s].str.startswith('688') |
                     ((idx[t]>='2020-08-24')&codes[s].str.startswith('30')),.198,.098)
    skip = ~(a[t+1,s]>0)|(r[t+1,s]>=limit)
    d['skip'] = skip
    mark = pd.DataFrame(c).ffill().values
    path = mark[t[:,None]+np.arange(2,22),s[:,None]]/c[t+1,s,None]*.999/1.001-1
    path[skip] = 0
    d['loss'] = (path.min(1)<=-.10).astype(float)
    for horizon in [1,5,20]:
        d[f'ret{horizon}'] = path[:,horizon-1]
    return d


def build():
    with duckdb.connect() as db:
        dates = panel(db)
        prepare(db,dates)
        frames = []
        for yr in range(2011,2027):
            frames.append(year(db,dates,yr))
            print(yr,len(frames[-1]),flush=True)
        d = pd.concat(frames,ignore_index=True)
        if not np.isfinite(d[['ret1','ret5','ret20']]).all().all():
            raise ValueError('invalid return')
        d.to_parquet(CACHE,index=False)


if __name__=='__main__':
    build()
