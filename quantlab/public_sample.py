"""Extract the pinned 002130 trading day from phields public files."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
import requests
import duckdb

ROOT = Path(__file__).resolve().parents[1]/'data/research/public'
DEPTH = 'a-share-l2-market-depth/resolve/a4e9d04144f152f49ce77f75b40d099cb89bb7de'
TRADES = 'a-share-l2-trades/resolve/4b1b5c714a344959c496162d97f979e48b2739a4'


def extract(table):
    repo=TRADES if table=='trades' else DEPTH
    expected={'orders':71747,'trades':37643,'snapshots':4810}[table]
    name=f'data/l2_{table}/trade_date=2026-07-24/code_prefix=00/part-00000.parquet'
    url='https://huggingface.co/datasets/phields/'+repo+'/'+name
    out=ROOT/f'{table}_0.parquet'
    with TemporaryDirectory() as tmp, duckdb.connect() as db:
        db.execute("set threads=2")
        if out.exists() and db.read_parquet(str(out)).shape[0]==expected:
            return
        path=Path(tmp)/'remote.parquet'
        with requests.get(url,stream=True,timeout=120) as r:
            r.raise_for_status()
            with path.open('wb') as f:
                for chunk in r.iter_content(1024*1024):
                    f.write(chunk)
        df=db.read_parquet(str(path)).filter("ticker='002130'").df()
        if len(df)!=expected:
            raise ValueError(f"{table} {len(df)}/{expected}")
        db.from_df(df).write_parquet(str(out))
        print(table,len(df),flush=True)


def audit():
    import pandas as pd
    import numpy as np
    import json

    with duckdb.connect() as db:
        def read(table):
            return db.read_parquet(str(ROOT/f'{table}_0.parquet')).df()
        orders, trades, book = map(read,['orders','trades','snapshots'])
    if not all(x.ticker.eq('002130').all() for x in (orders,trades,book)):
        raise ValueError('ticker mismatch')
    adds = orders[orders.event_type=='ADD']
    cancels = orders[orders.event_type=='CANCEL'].merge(
        adds[['side','order_id','time_ms']],on=['side','order_id'],how='left',
        suffixes=('','_add'),validate='many_to_one')
    lifetime = cancels.time_ms-cancels.time_ms_add
    buy = trades.buy_order_id.isin(adds.loc[adds.side=='B','order_id'])
    sell = trades.sale_order_id.isin(adds.loc[adds.side=='S','order_id'])
    book = book.sort_values('time_ms')
    last = book.iloc[-1]
    value = trades.volume*trades.price_x10000/10000
    info = dict(ticker='002130',date='2026-07-24',add=len(adds),cancel=len(cancels),
        unmatched_cancel=int(lifetime.isna().sum()),fast_cancel=int(lifetime.between(0,1000).sum()),
        trades=len(trades),unique_trades=trades.tran_id.nunique(),both=int((buy&sell).sum()),
        buy_linked=int(buy.sum()),sell_linked=int(sell.sum()),volume=int(trades.volume.sum()),
        amount=round(float(value.sum()),2),snapshots=len(book),last_volume=int(last.cumulative_volume),
        last_count=int(last.trade_count),last_value=int(last.cumulative_value),
        close=last.last_price_x10000/10000,trade_seconds=trades.time_s.nunique())
    continuous = lambda t: t.between(34200,41399.999) | t.between(46800,53819.999)
    active = continuous(trades.time_s)
    signed = value*trades.side.map({'B':1,'S':-1})
    info['net_continuous_yuan'] = round(float(signed[active].sum()),2)
    t = book.time_ms/1000
    mask = continuous(t) & (book.ask_price_1_x10000>book.bid_price_1_x10000)
    for side,sign in [('ask',1),('bid',-1)]:
        prices = book[[f'{side}_price_{i}_x10000' for i in range(1,11)]]
        volumes = book[[f'{side}_volume_{i}' for i in range(1,11)]]
        mask &= (prices>0).all(axis=1) & (volumes>0).all(axis=1)
        mask &= (sign*np.diff(prices.to_numpy(),axis=1)>0).all(axis=1)
        book[side] = volumes.sum(axis=1)
    clean = book[mask]
    obi = (clean.bid-clean.ask)/(clean.bid+clean.ask)
    info.update(valid_depth=len(clean),median_gap_ms=clean.time_ms.diff().median(),
                mean_obi10=obi.mean(),mean_spread=((clean.ask_price_1_x10000-clean.bid_price_1_x10000)/10000).mean())
    by_hour = pd.DataFrame({'hour':trades.time_s//3600,'net':signed,'volume':trades.volume})
    hourly = by_hour[active].groupby('hour').sum()
    hourly['mean_obi10']=obi.groupby(clean.time_ms//3600000).mean()
    hourly.to_csv(ROOT/'hourly.csv')
    (ROOT/'audit.json').write_text(json.dumps(info,indent=2),encoding="utf8")
    print(info)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(extract,['orders','trades','snapshots']))
    audit()
