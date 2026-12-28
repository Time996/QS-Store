"""Causal event library and multi-stock, cost-aware exposure learning for 002130."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from .wall_net import SAVE, SEEDS, START, END
from ..wall_behavior import account

BASE = SAVE.parent/'policy'
SOURCE = BASE/'inputs.csv'
CODE = '002130'


def patterns(g):
    o,h,l,c,v=[g[k] for k in ['open','high','low','close','volume']]
    r=c.pct_change(fill_method=None)
    vol=r.rolling(20).std().shift().clip(.01,.06)
    hi=h.rolling(20).max().shift()
    lo=l.rolling(20).min().shift()
    ma=c.rolling(20).mean().shift()
    fast=c.rolling(5).mean()
    vr=v/v.rolling(20).median().shift()
    gap=o/c.shift()-1
    width=(h-l)/c.shift()
    loc=(c-l)/(h-l).replace(0,np.nan)
    upper=(h-np.maximum(c,o))/c.shift()
    lower=(np.minimum(c,o)-l)/c.shift()
    ret5=c.pct_change(5,fill_method=None)
    squeeze=width.rolling(5).mean()<width.rolling(20).mean()*.65
    highvol=vr>=1.5
    ev={
        '收盘突破前高': c>hi,'收盘跌破前低': c<lo,
        '冲高回落':(h>hi)&(c<=hi),'下破回收':(l<lo)&(c>=lo),
        '跳空高开':gap>.7*vol,'跳空低开':gap<-.7*vol,
        '高开低走':(gap>.4*vol)&(c<c.shift()),'低开高走':(gap<-.4*vol)&(c>c.shift()),
        '放量上攻':highvol&(r>vol),'放量急跌':highvol&(r< -vol),
        '放量滞涨':highvol&(r.abs()<.4*vol)&(c>ma),
        '放量止跌候选':highvol&(r.abs()<.4*vol)&(c<ma),
        '缩量上涨':(vr<.7)&(r>.4*vol),'缩量回落':(vr<.7)&(r<-.4*vol),
        '长上影':upper>.8*vol,'长下影':lower>.8*vol,
        '三连阳':(c>o).rolling(3).sum()==3,'三连阴':(c<o).rolling(3).sum()==3,
        '急涨偏离':ret5>3*vol,'急跌偏离':ret5< -3*vol,
        '均线向上穿越':(fast>ma)&(fast.shift()<=ma.shift()),
        '均线向下穿越':(fast<ma)&(fast.shift()>=ma.shift()),
        '上升趋势回踩':(ma>ma.shift(5))&(l<=ma)&(c>=ma)&(c.shift()>ma),
        '下降趋势反抽':(ma<ma.shift(5))&(h>=ma)&(c<ma)&(c.shift()<ma),
        '波动收缩':squeeze,'宽幅震荡':(width>2*vol)&(r.abs()<.5*vol),
        '阳线反包':(c.shift()<o.shift())&(o<=c.shift())&(c>o.shift()),
        '阴线反包':(c.shift()>o.shift())&(o>=c.shift())&(c<o.shift()),
        '强势收盘':(loc>=.9)&(r>vol),'弱势收盘':(loc<=.1)&(r< -vol)}
    x=pd.DataFrame(dict(r=r/vol,r5=ret5/(2*vol),gap=gap/vol,width=width/vol,
        location=loc.fillna(.5)-.5,volume=np.log(vr),trend=(c/ma-1)/(3*vol),
        volatility=vol*40,upper=upper/vol,lower=lower/vol))
    # Directional outcome is known at t+4: enter next close, hold three sessions.
    fwd=c.shift(-4)/c.shift(-1)-1
    z=fwd/(vol*np.sqrt(3))
    return x, pd.DataFrame(ev), z


def load():
    if not SOURCE.exists():
        raw=pd.read_csv(SAVE.parents[2]/'daily.csv',dtype={'code':str})
        raw=raw[raw.date.between('2024-05-13',END)]
        raw.to_csv(SOURCE,index=False)
    raw=pd.read_csv(SOURCE,dtype={'code':str})
    raw=raw[raw.date<=END]
    dates=pd.Index(sorted(raw.date.unique()),name='date')
    blocks=[]; cases=[]
    for code,g in raw.groupby('code'):
        g=g.set_index('date').reindex(dates)
        if g.close.isna().any():
            continue
        feat,ev,z=patterns(g)
        blocks.append((code,g,feat,ev,z))
    blocks.sort(key=lambda x:x[0]==CODE)
    assert blocks[-1][0]==CODE
    ret=pd.concat([b[1].close.pct_change(fill_method=None) for b in blocks[:-1]],axis=1)
    market=np.stack([ret.mean(axis=1)*50,(ret>0).mean(axis=1)-.5,
                     ret.std(axis=1)*40],axis=1)
    for code,g,feat,ev,z in blocks:
        for name in ev:
            for i in np.flatnonzero(ev[name].to_numpy() & z.notna().to_numpy()):
                if i<30 or dates[i+4]>=START:
                    continue
                val=z.iloc[i]
                if abs(val)<.5:
                    continue
                cases.append(dict(code=code,signal=dates[i],entry=dates[i+1],confirmed=dates[i+4],
                    pattern=name,outcome='走强' if val>0 else '走弱',strength=val,
                    ret=g.close.iloc[i+4]/g.close.iloc[i+1]-1,**feat.iloc[i].to_dict()))
    cf=pd.DataFrame(cases)
    cols=list(blocks[0][2])+['strength']
    groups=cf.groupby(['pattern','outcome'])
    center=groups[cols].transform('median')
    dist=((cf[cols]-center).abs()/groups[cols].transform('std').clip(lower=.1)).mean(axis=1)
    cf['distance']=dist
    cf['representative']=False
    # Favor central examples, limiting overlap among the same stock's nearby events.
    for _,part in groups:
        chosen=[]
        for j,row in part.sort_values('distance').iterrows():
            k=dates.get_loc(row.signal)
            if all(sym!=row.code or abs(k-t)>24 for sym,t in chosen):
                chosen.append((row.code,k))
                cf.at[j,'representative']=True
            if len(chosen)==3:
                break
    cf.to_csv(BASE/'labels.csv',index=False)
    cf[cf.representative].to_csv(BASE/'examples.csv',index=False)
    counts=groups.size().unstack(fill_value=0)
    counts.to_csv(BASE/'counts.csv')
    print(len(cf),counts.shape,cf.representative.sum(),flush=True)
    def array(k):
        return np.stack([b[k].to_numpy() for b in blocks],axis=0)
    x=np.concatenate([array(2),np.broadcast_to(market,(len(blocks),*market.shape)),array(3)],axis=2)
    prices=pd.DataFrame({b[0]:b[1].close for b in blocks})
    return dates,prices,torch.tensor(np.nan_to_num(x).clip(-6,6),dtype=torch.float32),torch.tensor(array(4),dtype=torch.float32)


def micro(dates):
    b=np.load(SAVE/'bars.npz')
    x=b['x']
    assert max(b['dates'])<=END
    flow=x[:,:,2]
    big=x[:,:,5]
    ret=x[:,:,0]
    run=x[:,:,6]
    def mean(a):
        return a.mean(axis=1)
    events={
        '尾盘买盘反转':(mean(flow[:,-6:])>.1)&(mean(flow[:,:-6])<0),
        '尾盘卖盘反转':(mean(flow[:,-6:])<-.1)&(mean(flow[:,:-6])>0),
        '买入价弱':mean((flow>.25)&(ret<0))>=.06,
        '卖出价强':mean((flow<-.25)&(ret>0))>=.06,
        '大额主动买入集中':(big>.25).sum(1)>=2,
        '大额主动卖出集中':(big<-.25).sum(1)>=2,
        '开盘买入午后转弱':(mean(flow[:,:6])>.1)&(mean(flow[:,24:])<0),
        '开盘卖出午后转强':(mean(flow[:,:6])<-.1)&(mean(flow[:,24:])>0),
        '连续买盘增强':mean(run[:,-6:])-mean(run[:,:6])>.08,
        '连续卖盘增强':mean(run[:,-6:])-mean(run[:,:6])<-.08,
        '卖压后承接':((flow[:,:-1]<-.25)&(ret[:,:-1]>=-.001)&(flow[:,1:]>0)&(ret[:,1:]>.001))[:,np.arange(47)!=23].any(1),
        '买盘后受阻':((flow[:,:-1]>.25)&(ret[:,:-1]<=.001)&(flow[:,1:]<0)&(ret[:,1:]<-.001))[:,np.arange(47)!=23].any(1)}
    table=pd.DataFrame(events,index=b['dates']).astype(float)
    table.loc[x[:,:,-1].sum(1)<40,:]=np.nan
    table.to_csv(BASE/'intraday.csv',index_label='date')
    raw=x.copy()
    raw[:,:,0:2]*=200
    raw[:,:,3]=(raw[:,:,3]-16)/2
    raw[:,:,4]=(raw[:,:,4]-6)/2
    raw[x[:,:,-1]==0]=0
    vals=np.zeros((len(dates),48,9),dtype=np.float32)
    vals[dates.get_indexer(b['dates'])]=raw
    return torch.tensor(vals),torch.tensor(table.reindex(dates).fillna(0).values,dtype=torch.float32)


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.daily=nn.Sequential(nn.Conv1d(43,16,5),nn.GELU(),nn.Conv1d(16,12,5,dilation=2),nn.GELU())
        self.inner=nn.Sequential(nn.Conv1d(9,8,3),nn.GELU(),nn.Conv1d(8,8,3),nn.GELU())
        self.combine=nn.Linear(12+16+12,12,bias=False)
        self.action=nn.Linear(12,1)
        self.labels=nn.Linear(12,42)

    def forward(self,x,minute=None):
        d=self.daily(nn.functional.pad(x.transpose(1,2),(12,0))).transpose(1,2)
        if minute is not None:
            bars,flags=minute
            z=self.inner(bars.reshape(-1,24,9).transpose(1,2)).mean(-1).reshape(1,-1,16)
            d=d+self.combine(torch.cat([d,z,flags.unsqueeze(0)],dim=-1))*bars[:,:,-1].mean(1)[None,:,None]
        return self.action(d).squeeze(-1).sigmoid(),self.labels(d)


def net_reward(target,returns,fee=.001):
    # returns[t] covers t+1 close to t+2 close. Drift before the next trade.
    drift=target*(1+returns)/(1+target*returns)
    gap=target-nn.functional.pad(drift[:,:-1],(1,0))
    traded=gap.abs()/(1+fee*target*gap.sign())
    # Charge at execution, then mark the position through the following close.
    logret=nn.functional.pad(torch.log1p(target*returns),(1,0))
    logret=logret+nn.functional.pad(torch.log1p(-fee*traded),(0,1))
    path=nn.functional.pad(logret.cumsum(1),(1,0))
    dd=1-(path-path.cummax(1).values).exp()
    return logret.sum(1)-.25*dd.amax(1)


def fit_stage(model,x,z,r,minute,aux,epochs,lr):
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.02)
    events=x[:,:,13:]
    if minute is not None:
        events=torch.cat([events,minute[1].unsqueeze(0)],2)
    # Four-session confirmation lag; last four outcomes are excluded.
    weight=events[:,:-4]*(z[:,:-4].abs()>=.5).unsqueeze(-1)
    denom=weight.sum((0,1)).clamp(min=8)
    targets=(z[:,:-4]>0).float()
    for _ in range(epochs):
        w,labels=model(x,minute)
        loss=-net_reward(w[:,12:-2],r[:,12:-2]).mean()
        if aux:
            scores=labels[:,:-4,:events.shape[-1]]
            err=nn.functional.binary_cross_entropy_with_logits(scores,targets.unsqueeze(-1).expand_as(scores),reduction='none')
            loss=loss+1.5*((err*weight).sum((0,1))/denom).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()


def train(dates,prices,x,z,micro_data):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    bars,flags=micro_data
    r=torch.tensor((prices.shift(-2)/prices.shift(-1)-1).T.values,dtype=torch.float32)
    start=dates.get_loc('2026-04-01')
    predictions=[]
    for month in ('09','10','11','12'):
        ids=np.flatnonzero(dates.str.startswith('2026-'+month))
        i,j=ids[0],ids[-1]+1
        fold=pd.DataFrame(index=dates[ids])
        for seed in SEEDS:
            for aux in (True,False):
                torch.manual_seed(seed)
                model=Policy()
                fit_stage(model,x[:-1,:i],z[:-1,:i],r[:-1,:i],None,aux,22,.005)
                for use_micro in ([True,False] if aux else [True]):
                    import copy
                    net=copy.deepcopy(model)
                    m=(bars[start:i],flags[start:i]) if use_micro else None
                    fit_stage(net,x[-1:,start:i],z[-1:,start:i],r[-1:,start:i],m,aux,12,.003)
                    name='daily' if not use_micro else ('policy' if aux else 'no_label')
                    with torch.no_grad():
                        data=(bars[start:j],flags[start:j]) if use_micro else None
                        w,_=net(x[-1:,start:j],data)
                        fold[f'{name}_{seed}']=w[0,i-start:].numpy()
                    if name=='policy':
                        torch.save(dict(weights=net.state_dict(),train_end=dates[i-1]),BASE/f'{month}_{seed}.pt')
        print(month,dates[i-1],flush=True)
        predictions.append(fold)
    pred=pd.concat(predictions)
    for name in ('policy','daily','no_label'):
        pred[name]=pred[[f'{name}_{seed}' for seed in SEEDS]].mean(axis=1)
    pred.to_csv(BASE/'targets.csv')
    return pred


def evaluate(px,pred):
    ledgers=[]; metrics=[]
    old=pd.read_csv(SAVE/'predictions.csv',index_col='date').target
    for fee in (10,20):
        for name in ['policy','daily','no_label','matched','original','hold']+[f'policy_{s}' for s in SEEDS]:
            if name=='matched':
                log=account(px,{},fee,average,True)
            elif name=='hold':
                log=account(px,{},fee,1.)
            else:
                w=old if name=='original' else pred[name]
                log=account(px,w.diff().fillna(w),fee,0.)
            avg=log.actual.iloc[:-1].mean()
            if name=='policy':
                average=avg
            if log.blocked.any():
                raise ValueError('Blocked trade requires re-evaluation of target')
            ledgers.append(log.assign(strategy=name,bps=fee))
            metrics.append(dict(strategy=name,bps=fee,net=log.nav.iloc[-1]-1,
                drawdown=(log.nav/log.nav.cummax().clip(lower=1)-1).min(),
                avg=avg,turnover=log.trade.abs().sum(),cost=log.fee.sum()))
    pd.concat(ledgers).to_csv(BASE/'ledger.csv',index=False)
    table=pd.DataFrame(metrics)
    table.to_csv(BASE/'summary.csv',index=False)
    print(table.round(4).to_string(index=False))


def main():
    BASE.mkdir(exist_ok=True)
    dates,prices,x,z=load()
    pred=train(dates,prices,x,z,micro(dates))
    evaluate(prices.loc[START:,CODE],pred)


if __name__=='__main__':
    main()
