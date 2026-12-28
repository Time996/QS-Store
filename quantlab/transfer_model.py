"""Matched-budget cross-symbol transfer with nested event probabilities."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from .evidence_data import CACHE, SPANS, OUT as EVIDENCE
from .evidence_net import TRADE, LEVEL, TARGETS

OUT = EVIDENCE.parent/'transfer'
SEEDS = (11,29,71)
VARIANTS = ['linear','self','transfer','context','both']


def partition(d,depth):
    cut = '2026-07-17' if depth else '2026-09-01'
    target = d.code.eq('002130')
    available = d.add_300.notna() if depth else pd.Series(True,index=d.index)
    return (~target & (d.date<cut) & available,
            target & (d.date<cut) & available, target & d.date.between(cut,'2026-07-30' if depth else '2026-12-10') & available)


def nested(out):
    up,keep,down,stay = out[:,:4].sigmoid().unbind(1)
    return torch.stack((up,up*keep,down,down*stay),1)


def inputs(d,train,depth):
    fields = TRADE+(LEVEL if depth else [])
    scales = [f'{field}_{span}' for span in SPANS for field in fields]
    pos = (d.price-d.low30)/(d.high30-d.low30).replace(0,np.nan)
    state = pd.DataFrame(dict(position=pos.fillna(.5),amplitude=(d.high30-d.low30)/d.price,
                              time=d.second,rising=d.rising,session=d.price/d.prev-1))
    # Prior completed day only. The first three windows below describe the broad index.
    extra = d[['index_000300_1','index_000300_5','index_000300_20','breadth1',
               'breadth5','breadth20','mom5','mom20','mom60','mom240','peak240','floor240']]
    def normalize(x):
        x=x.astype(float).replace([np.inf,-np.inf],np.nan)
        stats=x.loc[train]
        z=(x-stats.mean())/stats.std().replace(0,1)
        return torch.tensor(z.fillna(0).clip(-5,5).values,dtype=torch.float32)
    seq=normalize(d[scales]).reshape(len(d),len(SPANS),-1)
    return seq,normalize(state),normalize(extra)


class ScaleNet(nn.Module):
    def __init__(self,width,variant):
        super().__init__()
        self.variant=variant
        self.context=variant in ('both','context')
        if variant=='linear':
            self.head=nn.Linear(width*len(SPANS)+5,5)
            return
        self.encode=nn.Sequential(nn.Linear(width,24),nn.SiLU(),nn.Linear(24,24))
        self.scale=nn.Parameter(torch.randn(1,len(SPANS),24)*.1)
        self.query=nn.Linear(5+12*int(self.context),24)
        self.head=nn.Sequential(nn.Linear(48,32),nn.SiLU(),nn.Linear(32,5))

    def forward(self,seq,state,extra):
        if self.variant=='linear':
            return self.head(torch.cat((seq.flatten(1),state),1))
        query=self.query(torch.cat([state,extra],1) if self.context else state)
        encoded=self.encode(seq)+self.scale
        weights=((encoded*query[:,None,:]).sum(2)/np.sqrt(24)).softmax(1)
        pooled=(weights[:,:,None]*encoded).sum(1)
        return self.head(torch.cat([query,pooled],1))


def logistic(x,y,penalty):
    beta=np.zeros(x.shape[1])
    def objective(b):
        z=x@b
        return np.mean(np.logaddexp(0,z)-y*z)+.5*b@(penalty@b)
    for _ in range(60):
        p=np.exp(-np.logaddexp(0,-x@beta))
        grad=x.T@(p-y)/len(y)+penalty@beta
        if np.max(np.abs(grad))<1e-8:
            return beta
        h=x.T@((p*(1-p))[:,None]*x)/len(y)+penalty
        step=np.linalg.solve(h,grad)
        rate=1.
        while objective(beta-rate*step)>objective(beta):
            rate*=.5
            if rate<1e-10:
                raise ValueError('line search failed')
        beta-=rate*step
    raise ValueError('logistic regression failed to converge')


def ridge(x,y,mask,returns,train,test):
    design=np.column_stack([np.ones(len(y))]+[v.flatten(1).numpy() for v in x])
    penalty=.005*np.eye(design.shape[1])
    penalty[0,0]=0
    prob=[]
    for i in range(4):
        use=train.to_numpy() & mask[:,i].numpy().astype(bool)
        beta=logistic(design[use],y[:,i].numpy()[use],penalty)
        prob.append(np.exp(-np.logaddexp(0,-design[test]@beta)))
    a=design[train]
    b=np.linalg.solve(a.T@a+len(a)*penalty,a.T@returns.numpy()[train])
    up,keep,down,stay=prob
    return np.column_stack([up,up*keep,down,down*stay,design[test]@b/100])


def fit(d,depth):
    source,train,test=partition(d,depth)
    x=inputs(d,train,depth)
    y=torch.tensor(d[TARGETS].values,dtype=torch.float32)
    mask=torch.ones_like(y)
    mask[:,1]=y[:,0]
    mask[:,2]=torch.tensor(d.rising.to_numpy(),dtype=torch.float32)
    mask[:,3]=mask[:,2]*y[:,2]
    # Estimate the conditional continuation rate only after a barrier is reached.
    returns=torch.tensor(d.ret30.clip(-.04,.04).to_numpy()*100,dtype=torch.float32)
    result=d.loc[test,['date','second','rising','ret30']+TARGETS].copy()
    result['pool']='depth' if depth else 'trade'
    print(result.pool.iloc[0],source.sum(),train.sum(),test.sum(),flush=True)
    for name,features in [('ridge',x[:2]),('full',x)]:
        result[[name+'_'+label for label in TARGETS+['return']]]=ridge(features,y,mask,returns,train,test)
    for name in VARIANTS:
        forecasts=[]
        for seed in SEEDS:
            torch.manual_seed(seed)
            net=ScaleNet(x[0].shape[-1],name)
            # Both stages draw the same number of rows regardless of data source.
            for stage in range(2):
                base=source if stage==0 and name in ('transfer','both') else train
                ids=torch.from_numpy(np.flatnonzero(base))
                rng=torch.Generator().manual_seed(seed+stage*100)
                opt=torch.optim.AdamW(net.parameters(),lr=.004 if stage==0 else .002)
                for _ in range(5):
                    batch=ids[torch.randint(len(ids),(int(train.sum()),),generator=rng)]
                    for b in batch.split(512):
                        logits=net(*(v[b] for v in x))
                        loss=nn.functional.binary_cross_entropy_with_logits(logits[:,:4],y[b],reduction='none')
                        loss=(loss*mask[b]).sum()/mask[b].sum()
                        loss+=.2*nn.functional.smooth_l1_loss(logits[:,4],returns[b])
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
            with torch.no_grad():
                vi=torch.from_numpy(np.flatnonzero(test))
                out=net(*(v[vi] for v in x))
                forecasts.append(torch.cat([nested(out),out[:,4:]/100],1).numpy())
        result[[name+'_'+label for label in TARGETS+['return']]]=np.mean(forecasts,axis=0)
        print(name,flush=True)
    return result


def run():
    torch.set_num_threads(2)
    d=pd.read_parquet(CACHE)
    history=pd.read_csv(EVIDENCE/'history.csv',dtype={'code':str})
    d=d.merge(history,on=['date','code'],how='left',validate='many_to_one')
    if not (d.context_date<d.date).all() or d.duplicated(['code','date','second']).any():
        raise ValueError('invalid information date or duplicate')
    OUT.mkdir(parents=True,exist_ok=True)
    pd.concat([fit(d,k) for k in (False,True)],ignore_index=True).to_csv(
        OUT/'scores.csv.gz',index=False,compression={'method':'gzip','mtime':0})


if __name__=='__main__':
    run()
