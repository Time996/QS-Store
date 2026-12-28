"""Causal multi-horizon inputs for the snapshot sequence experiment."""
import duckdb
import numpy as np
import pandas as pd
from .book_language import changes, wooer, BOOK
from .expand_data import ROOT

OUT = ROOT.parents[2]/'reports'/'tape'
CACHE = ROOT/'tape_windows.npz'
STAGES = ['snapshot','seconds','minute','minutes','session','daily']
HORIZONS = ['3s','30s','delayed']
FLAGS = ['sell_hold','sell_break','buy_capped','buy_push','bid_cancel_pressure','ask_cancel_pressure']


def context(codes):
    with duckdb.connect() as db:
        db.execute("set threads=2")
        frame = db.execute(f"""select stock_code,date,close*factor as px,close as raw_close,amount
            from '{ROOT}/panel.parquet' where date between '2025-01-01' and '2026-07-24'
            and stock_code in (select unnest(?)) order by date""",[codes]).df()
    return {k:v.set_index('date') for k,v in frame.groupby('stock_code')}


def daily_input(frame,date):
    history = frame.loc[frame.index<pd.Timestamp(date)]
    p = history.px
    if len(p)<241:
        raise ValueError('need 241 historical closes')
    x = [np.log(p.iloc[-1]/p.iloc[-1-h])/(.025*np.sqrt(h)) for h in (1,5,20,60,120,240)]
    x += [p.pct_change(fill_method=None).tail(h).std()/.03 for h in (5,20,60)]
    x += [np.log(history.amount.tail(5).mean()/history.amount.tail(60).mean())]
    return np.array(x),history.raw_close.iloc[-1]


def anchors(f,step):
    # Only labels use future data. Keep identical, uninterrupted windows in all arms.
    seg = f.segment.to_numpy()
    i = np.arange(100,len(f)-11)
    valid = i[seg[i-100]==seg[i+11]]
    offset = f.groupby("segment").cumcount().to_numpy()
    return valid[(offset[valid]-100)%(step//3)==0]


def inputs(f,i,daily,prev):
    mid = f.mid.to_numpy()
    bid = f[[f'bid{k}_size' for k in range(1,6)]].to_numpy(float)
    ask = f[[f'ask{k}_size' for k in range(1,6)]].to_numpy(float)
    imbalance = (bid-ask)/(bid+ask)
    price = f[['bid1_price','ask1_price']].to_numpy()
    depth = np.column_stack([bid[:,0],ask[:,0],bid.sum(1),ask.sum(1)])
    shape = np.column_stack([imbalance,f.obi5,bid[:,0]/bid.sum(1),ask[:,0]/ask.sum(1),
                             np.log1p(f.spread_bps),np.log(mid)/4])
    # Ordered blocks. Capture both the end state and the changes during each block.
    def windows(n,stride):
        end = i[:,None]-np.arange(n-1,-1,-1)*stride
        start = end-stride
        return np.concatenate([shape[end,:6], (price[end]-price[start])/.01,
                               np.log(depth[end]/depth[start]),
                               (shape[end,:2]-shape[start,:2])],axis=2).reshape(len(i),n*14)
    m = pd.Series(mid)
    elapsed = f.source_time.dt.hour*60+f.source_time.dt.minute
    today = np.column_stack([np.log(mid/prev)*20,np.log(mid/mid[0])*20,
                             np.log(mid/m.cummax())*30,np.log(mid/m.cummin())*30,
                             f.obi5.expanding().mean(),(elapsed-720)/180,
                             (elapsed>=780).astype(float)])
    arrays = [shape[i],windows(3,1),windows(10,2),windows(10,10),today[i],
              np.broadcast_to(daily,(len(i),len(daily)))]
    return [np.nan_to_num(x).clip(-5,5).astype('float32') for x in arrays]


def build():
    files = sorted((BOOK/'L1_snapshot').glob('*/*.parquet'))
    if not files:
        raise FileNotFoundError('请先运行 python -m quantlab book history')
    history = context(sorted({p.stem[:6] for p in files}|{'002130'}))
    batches,rows = [],[]
    for path in files+[None]:
        if path is None:
            f,date,code = wooer(),'2026-07-24','002130'
        else:
            date,code = path.parent.name,path.stem[:6]
            raw = pd.read_parquet(path).sort_values(['ts','source_seq']).drop_duplicates('ts')
            raw['source_time'] = pd.to_datetime(raw.ts,unit='ms',utc=True).dt.tz_convert('Asia/Shanghai')
            f = changes(raw)
        train = date<'2026-05-22'
        i = anchors(f, 9 if train else 30)
        if not len(i):
            continue
        batches.append(inputs(f,i,*daily_input(history[code],date)))
        row = pd.DataFrame(dict(code=code,date=date,train=train,time=f.source_time.iloc[i].dt.strftime('%H:%M:%S').values))
        for name,a,b in zip(HORIZONS,[0,0,1],[1,10,11]):
            for col,u,v in [('mid','mid','mid'),('lift','ask1_price','bid1_price'),
                            ('wait','ask1_price','ask1_price'),('sell','bid1_price','bid1_price')]:
                row[name+col] = (f[v].to_numpy()[i+b]/f[u].to_numpy()[i+a]-1)*10000
        if path is None:
            for flag in FLAGS:
                row[flag] = f[flag].to_numpy()[i]
        rows.append(row)
    meta = pd.concat(rows,ignore_index=True)
    meta.to_parquet(ROOT/'tape_meta.parquet',index=False)
    np.savez(CACHE,**{k:np.concatenate(v) for k,v in zip(STAGES,zip(*batches))})
    print(meta.groupby(['train','code']).size())


if __name__=='__main__':
    build()
