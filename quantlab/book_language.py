"""Observable L1 transitions and separately aligned L2 order/trade events."""
import numpy as np
import pandas as pd
from .book_history import ROOT as BOOK
from .public_sample import ROOT as TICKS
from .orderbook import features
from .multiscale import OUT


def changes(f):
    """Single instrument-day. No signal crosses a gap or a session boundary."""
    f = features(f.sort_values('source_time').reset_index(drop=True))
    f = f[f.continuous & f.valid_book].copy()
    f['mid'] = (f.bid1_price+f.ask1_price)/2
    gap = f.source_time.diff().dt.total_seconds()
    f['segment'] = gap.ne(3).cumsum()
    same = gap.eq(3)
    f['state'] = 'neutral'
    f.loc[f.obi1>.5,'state'] = 'bid_heavy'
    f.loc[f.obi1<-.5,'state'] = 'ask_heavy'
    for side in ['bid','ask']:
        price,qty = f[side+'1_price'],f[side+'1_size']
        flat = same & price.eq(price.shift())
        f[side+'_build'] = flat & (qty>=qty.shift()*1.5)
        f[side+'_thin'] = flat & (qty<=qty.shift()*.5)
        f[side+'_recover'] = (flat & f[side+'_thin'].shift(fill_value=False)
                              & (qty>=qty.shift(2)*.9))
    f['bid_retreat'] = same & (f.bid1_price<f.bid1_price.shift())
    f['ask_lift'] = same & (f.ask1_price>f.ask1_price.shift())
    f['bid_stack'] = (f.obi1>.5)&(f.obi5>.25)
    f['ask_stack'] = (f.obi1<-.5)&(f.obi5<-.25)
    f['bid_conflict'] = (f.obi1>.5)&(f.obi5<-.25)
    f['ask_conflict'] = (f.obi1<-.5)&(f.obi5>.25)
    f['persistent_bid'] = f.bid_stack.rolling(3).sum().eq(3)&f.segment.eq(f.segment.shift(2))
    f['persistent_ask'] = f.ask_stack.rolling(3).sum().eq(3)&f.segment.eq(f.segment.shift(2))
    # Compare the last 9 seconds with the preceding 51, conditional on current depth.
    ready = f.segment.eq(f.segment.shift(20))
    recent = f.obi5.rolling(3).mean()
    prior = f.obi5.shift(3).rolling(17).mean()
    for label,sign in [('bid',1),('ask',-1)]:
        active = ready & f[label+'_stack']
        f[label+'_surge'] = active & ((recent-prior)*sign>.2)
        f[label+'_fade'] = active & ((recent-prior)*sign<-.2)
        f[label+'_fresh'] = active & (prior*sign<=0)
        f[label+'_old'] = active & (prior*sign>.25)
    f['wide'] = same & (f.spread_bps>1.5*f.spread_bps.shift())
    f['all'] = True
    return f


def prior_sum(t,stamp,value,window=9):
    """Half-open [t-window,t), excluding incomplete current-second records."""
    order = np.argsort(stamp)
    x = np.asarray(stamp)[order]
    total = np.r_[0.,np.asarray(value,dtype=float)[order].cumsum()]
    return total[np.searchsorted(x,t)]-total[np.searchsorted(x,t-window)]


def wooer():
    book,orders,trades = [pd.read_parquet(TICKS/f'{k}_0.parquet') for k in ('snapshots','orders','trades')]
    if not all(x.ticker.eq('002130').all() for x in (book,orders,trades)):
        raise ValueError('unexpected ticker')
    raw = pd.DataFrame({'source_time':pd.Timestamp('2026-07-24')+pd.to_timedelta(book.time_ms,unit='ms')})
    for side in ['bid','ask']:
        for i in range(1,6):
            raw[f'{side}{i}_price'] = book[f'{side}_price_{i}_x10000']/10000
            raw[f'{side}{i}_size'] = book[f'{side}_volume_{i}']
    f = changes(raw)
    t = (f.source_time-f.source_time.dt.normalize()).dt.total_seconds().to_numpy()
    for side,letter in [('bid','B'),('ask','S')]:
        for event in ['ADD','CANCEL']:
            z = orders[(orders.side==letter)&(orders.event_type==event)]
            f[side+'_'+event] = prior_sum(t,z.time_ms.to_numpy()/1000,z.volume)
        z = trades[trades.side==letter]
        f[side+'_trade'] = prior_sum(t,z.time_s.to_numpy(),z.volume)
    eligible = f.segment.eq(f.segment.shift(3))
    bid,ask = f.bid_trade,f.ask_trade
    sell = eligible & (ask>3*bid)
    buy = eligible & (bid>3*ask)
    hold = f.bid1_price>=f.bid1_price.shift(3)
    cap = f.ask1_price<=f.ask1_price.shift(3)
    f['sell_hold'] = sell & hold
    f['sell_break'] = sell & ~hold
    f['buy_capped'] = buy & cap
    f['buy_push'] = buy & ~cap
    f['sell_hold_add'] = sell & hold & (f.bid_ADD>f.bid_CANCEL+ask)
    f['buy_capped_add'] = buy & cap & (f.ask_ADD>f.ask_CANCEL+bid)
    f['bid_cancel_pressure'] = eligible & (f.bid_CANCEL>f.bid_ADD)&(f.bid_CANCEL>ask)
    f['ask_cancel_pressure'] = eligible & (f.ask_CANCEL>f.ask_ADD)&(f.ask_CANCEL>bid)
    return f


def outcomes(f,date,code):
    rows = []
    for horizon in (3,30,60):
        g = f.shift(-horizon//3)
        ok = f.segment.eq(g.segment)
        mid = (g.mid/f.mid-1)*10000
        cross = (g.bid1_price/f.ask1_price-1)*10000
        for key in f.select_dtypes(include='bool').columns:
            if key in ('continuous','valid_book'):
                continue
            mask = ok & f[key]
            if mask.any():
                rows.append(dict(date=date,code=code,seconds=horizon,event=key,n=int(mask.sum()),
                    mid_bp=mid[mask].mean(),cross_bp=cross[mask].mean(),
                    up=(mid[mask]>0).mean(),down=(mid[mask]<0).mean()))
    return rows


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    files = sorted((BOOK/'L1_snapshot').glob('*/*.parquet'))
    if not files:
        raise ValueError('请先运行 python -m quantlab book history')
    rows = []
    for path in files:
        raw = pd.read_parquet(path).sort_values(['ts','source_seq']).drop_duplicates('ts')
        raw['source_time'] = pd.to_datetime(raw.ts,unit='ms',utc=True).dt.tz_convert('Asia/Shanghai')
        rows.extend(outcomes(changes(raw),path.parent.name,path.stem))
    daily = pd.DataFrame(rows)
    daily.to_csv(OUT/'book_days.csv',index=False)
    daily['period'] = np.where(daily.date<'2026-05-18','early','late')
    summary = daily.groupby(['period','seconds','event']).agg(
        stock_days=('date','size'),events=('n','sum'),mid_bp=('mid_bp','mean'),
        cross_bp=('cross_bp','mean'),up=('up','mean'),down=('down','mean'))
    summary.to_csv(OUT/'book_summary.csv')
    case = wooer()
    case[['source_time','mid','obi1','obi5','state','bid_ADD','bid_CANCEL','ask_ADD',
          'ask_CANCEL','bid_trade','ask_trade']+list(case.select_dtypes(include='bool'))].to_csv(
              OUT/'wooer_tape.csv',index=False)
    pd.DataFrame(outcomes(case,'2026-07-24','002130')).to_csv(OUT/'wooer_book.csv',index=False)


if __name__=='__main__':
    run()
