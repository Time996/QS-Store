"""002130: confirmed intraday sequences and a persistent cash/stock account."""
import argparse
import numpy as np
import pandas as pd
from .wall_study import REPORT, OUT, SPLIT

DEST = REPORT/'behavior'
LABELS = ['卖压承接','买入受阻','上破回落','下破收复','持续买入','持续卖出','尾盘转强','尾盘转弱']
SIGNS = np.array([1,-1,-1,1,1,-1,1,-1])


def windows(ticks):
    t=ticks.sort_values(['time_s','tran_id'])
    s=t.time_s
    t=t[(s.between(34200,41399)) | (s.between(46800,53819))].copy()
    t['amt']=t.price_x10000*t.volume/10000
    t['net']=t.amt*t.side.map({'B':1,'S':-1})
    t['session']=(t.time_s>=46800).astype(int)
    t['slot']=(t.time_s-34200-12600*t.session)//300
    bars=t.groupby(['session','slot']).agg(open=('price_x10000','first'),
        close=('price_x10000','last'),high=('price_x10000','max'),low=('price_x10000','min'),
        net=('net','sum'),amount=('amt','sum'))
    bars['flow']=bars.net/bars.amount
    return bars


def classify(bars):
    # Compare three consecutive complete five-minute bars in the same session.
    main=bars.loc[bars.index.get_level_values(1)<24]
    main=main.drop(index=(1,23),errors='ignore')
    a=main.groupby(level=0).shift(2)
    b=main.groupby(level=0).shift()
    c=main
    slots=pd.Series(main.index.get_level_values(1),index=main.index)
    ready=(slots-slots.groupby(level=0).shift(2)==2) & (b.amount>=main.amount.median())
    buy=b.flow>=.25
    sell=b.flow<=-.25
    events=[
        ready & sell & (b.close>=b.open*.999) & (c.flow>0) & (c.close>b.open*1.001),
        ready & buy & (b.close<=b.open*1.001) & (c.flow<0) & (c.close<b.open*.999),
        ready & buy & (b.close>a.high*1.001) & (c.close<a.high) & (c.flow<0),
        ready & sell & (b.close<a.low*.999) & (c.close>a.low) & (c.flow>0),
        ready & (a.flow>0) & buy & (c.flow>0) & (b.close>a.close*1.001) & (c.close>=b.close),
        ready & (a.flow<0) & sell & (c.flow<0) & (b.close<a.close*.999) & (c.close<=b.close)]
    counts=[int(e.sum()) for e in events]
    # Afternoon slots 18..23 span 14:30 through 14:56:59, excluding closing auction.
    tail=bars.loc[1].reindex(range(18,24)) if 1 in bars.index.levels[0] else pd.DataFrame()
    up=down=False
    if len(tail)==6 and not tail.isna().any().any():
        f=[tail.net.iloc[j:j+2].sum()/tail.amount.iloc[j:j+2].sum() for j in (0,2,4)]
        up=f[0]<0 and f[1]>.1 and f[2]>0 and tail.close.iloc[-1]>tail.open.iloc[0]
        down=f[0]>0 and f[1]<-.1 and f[2]<0 and tail.close.iloc[-1]<tail.open.iloc[0]
    return dict(zip(LABELS,counts+[int(up),int(down)]))


def decisions(counts):
    # One vote per family; contradictory events in a family offset one another.
    votes=(counts[LABELS]*SIGNS).to_numpy().reshape(-1,4,2).sum(axis=2)
    today=pd.Series(np.sign(votes).sum(axis=1),index=counts.index)
    memory=today.rolling(3,min_periods=3).apply(lambda x:np.dot(x,[1,2,3])/6,raw=True)
    # Require current confirmation. A neutral day keeps the previous position.
    step=np.where(memory.abs()>=1.5,.50,.25)
    delta=np.where((memory*today>0)&(memory.abs()>=.5),np.sign(today)*step,0.)
    return pd.DataFrame(dict(votes=today,memory=memory,delta=delta),index=counts.index)


def account(prices,delta,bps=10,initial=.5,constant=False):
    fee=bps/10000
    cash,units,target=1.,0.,initial
    rows=[]
    for i in range(1,len(prices)):
        signal,date=prices.index[i-1:i+1]
        price=prices.iloc[i]
        change=price/prices.iloc[i-1]-1
        before=units*price+cash
        old=units*price/before
        move=delta.get(signal,0.)
        next_target=np.clip(target+move,0.,1.)
        adjust=constant or i==1 or next_target!=target
        gap=next_target*before-units*price if adjust else 0.
        blocked=(gap>0 and change>=.098) or (gap<0 and change<=-.098)
        # Solve for post-fee target weight. Blocked instructions expire at the close.
        order=0. if blocked else gap/(1+np.sign(gap)*fee*next_target)
        if not blocked:
            target=next_target
        elif i==1:
            target=0.
        cost=abs(order)*fee
        cash-=order+cost
        units+=order/price
        nav=cash+units*price
        if min(cash,units)<-1e-9 or not np.isclose(nav,before-cost):
            raise ArithmeticError('账户对账失败')
        rows.append(dict(signal=signal,date=date,price=price,step=move,target=next_target,
            before=old,actual=units*price/nav,trade=order,fee=cost,blocked=blocked,
            cash=cash,units=units,nav=nav))
    return pd.DataFrame(rows)


def study(counts,prices):
    d=decisions(counts)
    counts.join(d).to_csv(DEST/'events.csv')
    logs=[]; summary=[]
    for period,px in [('前段',prices[prices.index<SPLIT]),('后段',prices[prices.index>=SPLIT])]:
        for name,delta,start in [('行为调仓',d.delta,.5),('半仓持有',{},.5),('满仓持有',{},1.),('同平均仓位对照',{},0.)]:
            for bps in (10,20):
                constant=name=='同平均仓位对照'
                if constant:
                    start=next(x['avg_position'] for x in summary if x['period']==period
                               and x['bps']==bps and x['strategy']=='行为调仓')
                log=account(px,delta,bps,start,constant)
                key=dict(period=period,strategy=name,bps=bps)
                logs.append(log.assign(**key))
                summary.append(dict(**key,net=log.nav.iloc[-1]-1,
                    drawdown=(log.nav/log.nav.cummax().clip(lower=1)-1).min(),
                    avg_position=log.actual.iloc[:-1].mean(),buys=(log.trade>1e-9).sum(),
                    sells=(log.trade< -1e-9).sum(),fees=log.fee.sum()))
    pd.concat(logs).to_csv(DEST/'ledger.csv',index=False)
    result=pd.DataFrame(summary)
    result.to_csv(DEST/'summary.csv',index=False)
    print(result.round(4).to_string(index=False))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--offline',action='store_true')
    args=parser.parse_args()
    DEST.mkdir(exist_ok=True)
    if args.offline:
        counts=pd.read_csv(DEST/'events.csv',index_col='date')[LABELS]
        prices=pd.read_csv(DEST/'close.csv',index_col='date').close
    else:
        prices=pd.read_csv(REPORT/'prices.csv',index_col='date').close.iloc[:-5]
        prices.to_csv(DEST/'close.csv')
        coverage=pd.read_csv(REPORT/'coverage.csv',index_col='date')
        rows={}
        for day in prices.index:
            if day in coverage.index and coverage.at[day,'usable']:
                ticks=pd.read_parquet(OUT/(day+'.parquet'),columns=['time_s','tran_id','price_x10000','volume','side'])
                rows[day]=classify(windows(ticks))
        counts=pd.DataFrame.from_dict(rows,orient='index').reindex(prices.index)
        counts.index.name='date'
    study(counts,prices)


if __name__=='__main__':
    main()
