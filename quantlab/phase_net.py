"""Compare per-minute scoring, causal recurrent memory and phase supervision."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from .phase import PHASES, MODELS, OUT, identify
from .transfer_model import inputs, nested, SEEDS, TARGETS, CACHE, EVIDENCE


class Model(nn.Module):
    def __init__(self,width,mode):
        super().__init__()
        self.mode=mode
        self.embed=nn.Sequential(nn.Linear(width,48),nn.SiLU())
        self.memory=nn.GRU(48,32,batch_first=True) if mode!='flat' else nn.Sequential(nn.Linear(48,32),nn.Tanh())
        self.head=nn.Linear(32,5+len(PHASES))

    def forward(self,x):
        h=self.memory(self.embed(x))
        return self.head(h if self.mode=='flat' else h[0])


def train():
    torch.set_num_threads(2)
    d=pd.read_parquet(CACHE,filters=[('code','==','002130'),('date','<=','2026-12-10')])
    hist=pd.read_csv(EVIDENCE/'history.csv',dtype={'code':str})
    d=d.merge(hist,on=['code','date'],validate='many_to_one').sort_values(['date','second']).reset_index(drop=True)
    if not (d.context_date<d.date).all() or not all(
            np.array_equal(g.second,np.r_[1800:5401:60,7260:12421:60]) for _,g in d.groupby('date')):
        raise ValueError('invalid history or session grid')
    train_mask=d.date<'2026-09-01'
    n=d.loc[train_mask,'date'].nunique()
    state=identify(d)
    d['state']=np.array(PHASES)[state]
    x=torch.cat([v.flatten(1) for v in inputs(d,train_mask,False)],1)
    y=torch.tensor(d[TARGETS].values,dtype=torch.float32)
    mask=torch.ones_like(y)
    mask[:,1]=y[:,0]
    mask[:,2]=torch.tensor(d.rising.values)
    mask[:,3]=mask[:,2]*y[:,2]
    r=torch.tensor(d.ret30.clip(-.04,.04).values*100,dtype=torch.float32)
    phases=torch.tensor(state,dtype=torch.long)
    future=phases.roll(-5)
    future[torch.tensor((d.second.shift(-5)-d.second).ne(300).values)]=-100
    out=d.loc[~train_mask,['date','second','prev','state','rising','ret30']+TARGETS].copy()
    for mode in MODELS:
        features=x
        if mode=='phase':
            features=torch.cat([x,nn.functional.one_hot(phases,len(PHASES)).float()],1)
        seq=features.reshape(-1,148,features.size(1))
        predictions=[]
        for seed in SEEDS:
            torch.manual_seed(seed)
            model=Model(features.size(1),mode)
            opt=torch.optim.AdamW(model.parameters(),lr=.003)
            rng=torch.Generator().manual_seed(seed)
            for _ in range(10):
                for days in torch.randperm(n,generator=rng).split(16):
                    idx=(days[:,None]*148+torch.arange(148)).flatten()
                    z=model(seq[days]).flatten(0,1)
                    bce=nn.functional.binary_cross_entropy_with_logits(z[:,:4],y[idx],reduction='none')
                    loss=(bce*mask[idx]).sum()/mask[idx].sum()+.2*nn.functional.smooth_l1_loss(z[:,4],r[idx])
                    if mode=='phase':
                        loss+=.05*nn.functional.cross_entropy(z[:,5:],future[idx])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                z=model(seq[n:]).flatten(0,1)
                predictions.append(torch.cat([nested(z),z[:,4:5]/100,z[:,5:].softmax(1)],1).numpy())
        pred=np.mean(predictions,axis=0)
        out[[mode+'_'+k for k in TARGETS+['return']]]=pred[:,:5]
        out[mode+'_target']=np.clip(.5+pred[:,4]/.01,.1,.9)
        if mode=='phase':
            out['next_state']=np.array(PHASES)[pred[:,5:].argmax(1)]
            out[['p_'+k for k in PHASES]]=pred[:,5:]
            # Smooth the training transition matrix and correct for rare classes
            # only for the macro-recall decision, never for probability scores.
            counts=np.ones((len(PHASES),len(PHASES)))
            valid=train_mask.to_numpy() & (future.numpy()>=0)
            np.add.at(counts,(state[valid],future.numpy()[valid]),1)
            prior=counts.sum(0)/counts.sum()
            empirical=(counts/counts.sum(1,keepdims=True))[state[~train_mask]]
            blend=(pred[:,5:]+empirical)/2
            out['blend']=np.array(PHASES)[blend.argmax(1)]
            out['balanced']=np.array(PHASES)[(blend/prior).argmax(1)]
        print(mode,flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    out.to_csv(OUT/'scores.csv.gz',index=False,compression={'method':'gzip','mtime':0})
