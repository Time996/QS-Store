"""Walk-forward 002130 sizing from five-minute transaction sequences."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from ..wall_behavior import DEST, OUT, account

SAVE = DEST.parent/'wall_net'
FEATURES = ['ret','range','flow','amount','frequency','big_flow','runs','location','observed']
SEEDS = (17,31,53,79,101)
HORIZON = 3
END = '2026-12-18'
START = '2026-09-01'


def bars(t):
    t=t.sort_values(['time_s','tran_id'])
    s=t.time_s
    t=t[s.between(34200,41399)|s.between(46800,53819)].copy()
    t['slot']=np.where(t.time_s<41400,(t.time_s-34200)//300,24+(t.time_s-46800)//300)
    sign=t.side.map({'B':1,'S':-1})
    t['amount']=t.volume*t.price_x10000/10000.
    t['signed']=t.amount*sign
    t['order']=np.where(sign==1,t.buy_order_id,t.sale_order_id)
    # Order size known within this bar only, no later fills.
    size=t.groupby(['slot','side','order']).amount.transform('sum')
    t['large']=t.signed.where(size>=100000,0)
    t['run']=t.signed.where(sign.eq(sign.shift()) & t.slot.eq(t.slot.shift()) &
                             t.order.ne(t.order.shift()) & t.time_s.diff().le(3),0)
    b=t.groupby('slot').agg(first=('price_x10000','first'),last=('price_x10000','last'),
        low=('price_x10000','min'),high=('price_x10000','max'),amt=('amount','sum'),
        n=('amount','size'),net=('signed','sum'),big=('large','sum'),run=('run','sum'))
    x=pd.DataFrame(dict(ret=np.log(b['last']/b['first']),range=np.log(b.high/b.low),
        flow=b.net/b.amt,amount=np.log1p(b.amt),frequency=np.log1p(b.n),
        big_flow=b.big/b.amt,runs=b.run/b.amt,
        location=(b['last']-(b.high+b.low)/2)/(b.high-b.low).clip(lower=1),observed=1.))
    return x.reindex(range(48)).fillna(0)[FEATURES].to_numpy(dtype=np.float32)


def inputs(close):
    path=SAVE/'bars.npz'
    if path.exists():
        data=np.load(path)
        if not np.array_equal(data['dates'],close.index.to_numpy(dtype=str)):
            raise ValueError('行情日期不一致')
        return data['x']
    x=[]
    for day in close.index:
        f=OUT/(day+'.parquet')
        if f.exists():
            x.append(bars(pd.read_parquet(f)))
        else:
            x.append(np.zeros((48,len(FEATURES)),dtype=np.float32))
    x=np.stack(x)
    np.savez_compressed(path,x=x,dates=close.index.to_numpy(dtype=str))
    return x


class WallNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.tcn=nn.Sequential(nn.ConstantPad1d((2,0),0),nn.Conv1d(len(FEATURES),12,3),
            nn.GELU(),nn.ConstantPad1d((4,0),0),nn.Conv1d(12,12,3,dilation=2),nn.GELU())
        self.aux=nn.Linear(12,1)
        self.gru=nn.GRU(24,8,batch_first=True)
        self.head=nn.Sequential(nn.Dropout(.2),nn.Linear(8,1),nn.Tanh())

    def forward(self,x):
        # Reset at lunch. No convolution across sessions.
        z=self.tcn(x.reshape(-1,24,len(FEATURES)).transpose(1,2))
        z=z.transpose(1,2).reshape(len(x),48,12)
        daily=torch.cat([z.mean(1),z[:,-6:].mean(1)],dim=-1)
        seq=daily.unfold(0,5,1).transpose(1,2)
        _,h=self.gru(seq)
        return self.head(h[0]).flatten(),self.aux(z).squeeze(-1)


def split_data(x,close,start):
    good=x[:,:,-1]>0
    mask=good.sum(1)>=40
    valid=np.convolve(mask.astype(int),np.ones(5,dtype=int),'valid')==5
    # Last training entry at i+1 and exit at i+4 must both predate the fold.
    ids=np.arange(4,len(close))
    train=valid & (ids+HORIZON+1<start)
    raw=x[:start][good[:start]]
    mean=raw.mean(0)
    scale=raw.std(0).clip(min=1e-6)
    mean[-1],scale[-1]=0,1
    data=np.where(good[:,:,None],np.clip((x-mean)/scale,-5,5),0)
    y=(close.shift(-1-HORIZON)/close.shift(-1)-1).to_numpy()[4:]
    return torch.tensor(data,dtype=torch.float32),train,valid,y,mean,scale


def fit(x,close,start,seed):
    torch.manual_seed(seed)
    data,train,valid,y,mean,scale=split_data(x,close,start)
    net=WallNet()
    opt=torch.optim.AdamW(net.parameters(),lr=.006,weight_decay=.02)
    target=torch.tensor(np.clip(y[train]/.06,-1,1),dtype=torch.float32)
    # Auxiliary next-bar signed flow task, known before fold start.
    auxmask=(data[:start,:-1,-1]*data[:start,1:,-1]).bool()
    auxmask[:,23]=False
    aux_target=torch.tensor(x[:start,1:,2])
    for _ in range(35):
        pred,aux=net(data[:start])
        main_loss=(pred[train[:start-4]]-target).square().mean()
        flow_loss=(aux[:,:-1][auxmask]-aux_target[auxmask]).square().mean()
        loss=main_loss+.25*flow_loss
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
    net.eval()
    with torch.no_grad():
        pred=net(data)[0].numpy()
    pred[~valid]=np.nan
    return np.r_[np.full(4,np.nan),pred],dict(weights=net.state_dict(),mean=torch.tensor(mean),
        scale=torch.tensor(scale),train_n=int(train.sum()),seed=seed,last_label=close.index[np.flatnonzero(train)[-1]+8])


def forecast(close,x):
    out=[]
    for month in sorted(set(d[:7] for d in close.index if d>=START)):
        idx=np.flatnonzero(close.index.str.startswith(month))
        fold=pd.DataFrame(index=close.index[idx])
        for seed in SEEDS:
            pred,state=fit(x[:idx[-1]+1],close.iloc[:idx[-1]+1],idx[0],seed)
            assert state['last_label']<fold.index[0]
            torch.save(state,SAVE/f'{month}-{seed}.pt')
            fold[str(seed)]=pred[idx]
        fold['ensemble']=fold.mean(axis=1,skipna=False)
        fold['train_n']=state['train_n']
        fold['last_label']=state['last_label']
        print(month,state['train_n'],state['last_label'],flush=True)
        out.append(fold)
    return pd.concat(out)


def exposure(scores):
    # Network outputs clipped three-day returns in units of 6%.
    # A score of +/- 1/3 (roughly +/- 2%) maps to full exposure or cash.
    return (0.5+1.5*scores).clip(0,1).round(1).ffill().fillna(0)


def evaluate(close,pred):
    px=close.loc[START:]
    old=pd.read_csv(DEST/'events.csv',index_col='date').delta
    logs=[]; results=[]
    for bps in (10,20):
        def record(name,log):
            log=log.assign(strategy=name,bps=bps)
            logs.append(log)
            results.append(dict(strategy=name,bps=bps,net=log.nav.iloc[-1]-1,
                drawdown=(log.nav/log.nav.cummax().clip(lower=1)-1).min(),
                mean_position=log.actual.iloc[:-1].mean(),buys=(log.trade>1e-9).sum(),
                sells=(log.trade< -1e-9).sum(),fees=log.fee.sum()))
        for name in [str(s) for s in SEEDS]+['ensemble']:
            target=exposure(pred[name])
            record(name,account(px,target.diff().fillna(target),bps,initial=0))
        avg=results[-1]['mean_position']
        record('matched',account(px,{},bps,avg,True))
        record('rules',account(px,old,bps,.5))
        record('hold',account(px,{},bps,1.))
    pd.concat(logs).to_csv(SAVE/'ledger.csv',index=False)
    table=pd.DataFrame(results)
    table.to_csv(SAVE/'summary.csv',index=False)
    print(table.round(4).to_string(index=False))


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    SAVE.mkdir(exist_ok=True)
    close=pd.read_csv(DEST/'close.csv',index_col='date').close.loc[:END]
    pred=forecast(close,inputs(close))
    pred['target']=exposure(pred.ensemble)
    pred.to_csv(SAVE/'predictions.csv')
    evaluate(close,pred)


if __name__=='__main__':
    main()
