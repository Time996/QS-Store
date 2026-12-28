"""Point-in-time evidence for pre-breakout and downside reversal decisions."""
import duckdb
import numpy as np
import pandas as pd
from .book_language import BOOK,TICKS,changes
from .expand_data import ROOT

OUT = ROOT.parents[2]/'reports'/'evidence'
CACHE = ROOT/'evidence.parquet'
SPANS = [9,30,60,300,900,1800,3600,7200,14400]


def clock(sec):
    return np.where(sec<46800,sec-34200,sec-46800+7200)


def ticks(path):
    if path.parent.name=='002130':
        tr = pd.read_parquet(path)
        t = tr.time_s.to_numpy()
        sign = np.where(tr.side=='B',1,np.where(tr.side=='S',-1,0))
        return t,tr.price_x10000.to_numpy()/10000,tr.volume.to_numpy(),sign,None
    f = duckdb.read_parquet(str(path)).df()
    ts = (f.ts.to_numpy()+28800000)%86400000
    k = f.kind.to_numpy()
    add = np.abs(k)==1
    cancel = k==0
    lookup = pd.Series(k[add],index=f.id.to_numpy()[add])
    births = pd.Series(ts[add],index=lookup.index)
    valid = ~lookup.index.duplicated(keep=False)
    ids = f.id.to_numpy()[cancel]
    seen = births[valid].reindex(ids).to_numpy()<=ts[cancel]
    direction = np.where(seen,lookup[valid].reindex(ids).fillna(0).to_numpy(),0)
    order = (ts[add]//1000,k[add]*f.qty.to_numpy()[add],
             ts[cancel]//1000,direction*f.qty.to_numpy()[cancel])
    hit = k==2
    idx = np.flatnonzero(hit)
    idx = idx[np.lexsort((f.seq.to_numpy()[idx],ts[idx]))]
    return (ts[idx]//1000,f.px.to_numpy()[idx]/100,f.qty.to_numpy()[idx],
            np.where(f.id.to_numpy()[idx]>f.other.to_numpy()[idx],1,-1),order)


def second(sec):
    ok = ((sec>=34200)&(sec<41400))|((sec>=46800)&(sec<53820))
    return ok,clock(sec[ok]).astype(int)


def sums(idx,v):
    return np.r_[0.,np.bincount(idx,weights=v,minlength=14220).cumsum()]


def label(p,i,high,low):
    # End-exclusive indices. Price series is marked at the last trade.
    start = p[i-1]
    span = high-low
    barrier = np.maximum.reduce([np.full(len(i),.02),.0015*start,.25*span])
    up = np.maximum(high+.01,start+barrier)
    down = start-barrier
    future = p[i[:,None]+np.arange(300)]
    crossed = (future.max(1)>=up-1e-8)
    fell = (future.min(1)<=down+1e-8)
    return dict(breakout=crossed,reversal=fell,up_barrier=up,down_barrier=down,
                held_up=crossed&(p[i+1799]>high),held_down=fell&(p[i+1799]<start),
                ret5=p[i+299]/start-1,ret30=p[i+1799]/start-1)


def day(path,code,date,book):
    sec,price,qty,sign,order = ticks(path)
    if code=='002130':
        from .depth_fill import DEST
        orders = DEST/f'{date}_orders.parquet'
        snapshots = DEST/f'{date}_snapshots.parquet'
        if orders.exists() and snapshots.exists():
            z = pd.read_parquet(orders)
            snap = pd.read_parquet(snapshots).sort_values('time_ms').reset_index(drop=True)
            if snap.cumulative_volume.max()!=qty.sum() or not z.ticker.eq(code).all():
                raise ValueError(f'inconsistent {date}')
            streams = []
            for event in ['ADD','CANCEL']:
                subset = z[z.event_type==event]
                streams.extend([subset.time_ms.to_numpy()//1000,
                    subset.volume.to_numpy()*subset.side.map({'B':1,'S':-1}).to_numpy()])
            order = tuple(streams)
            raw = pd.DataFrame({'source_time':pd.Timestamp(date)+pd.to_timedelta(snap.time_ms,unit='ms')})
            for side in ('bid','ask'):
                for j in range(1,6):
                    raw[f'{side}{j}_price'] = snap[f'{side}_price_{j}_x10000']/10000
                    raw[f'{side}{j}_size'] = snap[f'{side}_volume_{j}']
            book = changes(raw)
            for side in ('bid','ask'):
                book[side+'10'] = snap[[f'{side}_volume_{j}' for j in range(1,11)]].sum(axis=1).to_numpy()[book.index]
            book['obi10'] = (book.bid10-book.ask10)/(book.bid10+book.ask10)
    ok,t = second(sec)
    px,q,sgn = price[ok],qty[ok],sign[ok]
    ix = np.argsort(t,kind='stable')
    t,px,q,sgn = t[ix],px[ix],q[ix],sgn[ix]
    if len(t)<100:
        return pd.DataFrame()
    last = np.full(14220,np.nan)
    last[t] = px
    p = pd.Series(last).ffill().to_numpy()
    i = np.r_[np.arange(1800,5401,60),np.arange(7260,12421,60)]
    i = i[np.isfinite(p[i-1800])]
    past = p[i[:,None]-1800+np.arange(1800)]
    high,low = past.max(1),past.min(1)
    now = p[i-1]
    data = dict(date=date,code=code,second=i,price=now,high30=high,low30=low,
                rising=(now>past[:,0])&(now>=low+.7*(high-low)),
                **label(p,i,high,low))
    val = px*q
    v,cash,net,large,count = [sums(t,x) for x in (q,val,val*sgn,val*sgn*(val>=100000),np.ones(len(t)))]
    if order is not None:
        add,aq,cancel,cq = order
        streams = []
        for stamp,vol in [(add,aq),(cancel,cq)]:
            keep,idx = second(stamp)
            streams.extend([sums(idx,vol[keep]),sums(idx,abs(vol[keep]))])
    if book is not None:
        time = book.source_time.dt
        bt = clock((time.hour*3600+time.minute*60+time.second).to_numpy())
        depth = [sums(bt,x) for x in (np.ones(len(bt)),book.obi1,book.obi5,book.spread_bps)]
    for span in SPANS:
        # Short windows restart at lunch. Longer windows use trading seconds.
        start = np.maximum(i-span,0)
        if span<=300:
            start = np.maximum(start,np.where(i>7200,7200,0))
        def delta(x):
            return x[i]-x[start]
        turnover = delta(cash)
        def emit(key,values):
            data[f'{key}_{span}'] = values
        emit('ret',now/p[start]-1)
        emit('flow',delta(net)/turnover.clip(min=1))
        emit('large',delta(large)/turnover.clip(min=1))
        emit('intensity',np.log1p(turnover/(i-start)))
        emit('frequency',np.log1p(delta(count)/(i-start)))
        emit('vwap',np.where(turnover>0,now*delta(v)/turnover.clip(min=1)-1,0))
        emit('coverage',(i-start)/span)
        if order is not None:
            a,b,c,d = map(delta,streams)
            emit('add',a/b.clip(min=1))
            emit('cancel',c/d.clip(min=1))
            emit('net_order',(a-c)/(b+d).clip(min=1))
        if book is not None:
            n,b1,b5,spread = map(delta,depth)
            for name,arr in [('obi1',b1),('obi5',b5),('spread',spread)]:
                emit(name,arr/np.where(n>0,n,np.nan))
            emit('depth_valid',3*n/(i-start))
            if 'obi10' in book:
                emit('obi10',delta(sums(bt,book.obi10))/np.where(n>0,n,np.nan))
    return pd.DataFrame(data)


def build():
    parts = []
    for path in sorted((TICKS/'002130').glob('2026-*.parquet')):
        if '2026-04-01'<=path.stem<='2026-12-10':
            parts.append(day(path,'002130',path.stem,None))
    print('wooer',len(parts),flush=True)
    for file in sorted((BOOK/'L1_snapshot').glob('*/*.parquet')):
        date = file.parent.name
        path = BOOK/'events'/('code='+file.stem)/('day='+date)/'*.parquet'
        raw = pd.read_parquet(file).sort_values(['ts','source_seq']).drop_duplicates('ts')
        raw['source_time'] = pd.to_datetime(raw.ts,unit='ms',utc=True).dt.tz_convert('Asia/Shanghai')
        parts.append(day(path,file.stem[:6],date,changes(raw)))
        if len(parts)%20==0:
            print(date,flush=True)
    d = pd.concat(parts,ignore_index=True)
    print(d.groupby('code').size(),flush=True)
    d.to_parquet(CACHE,index=False)


if __name__=='__main__':
    build()
