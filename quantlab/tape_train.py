"""Nested temporal encoders trained on a strictly earlier period."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from .tape_windows import STAGES, HORIZONS, ROOT, CACHE, OUT

WIDTHS = [10,42,140,140,7,10]


class Temporal(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.n = n
        self.shared = nn.Sequential(nn.Linear(14,12),nn.SiLU())
        self.order = nn.Sequential(nn.Linear(n*12,16),nn.SiLU())

    def forward(self,x):
        return self.order(self.shared(x.reshape(-1,self.n,14)).flatten(1))


class TapeNet(nn.Module):
    def __init__(self,depth):
        super().__init__()
        self.encoders = nn.ModuleList([
            Temporal(w//14) if w>=42 else nn.Sequential(nn.Linear(w,16),nn.SiLU())
            for w in WIDTHS[:depth]])
        self.fusion = nn.Sequential(nn.Linear(16*depth,48),nn.SiLU(),nn.Dropout(.1),
                                    nn.Linear(48,24),nn.SiLU(),nn.Linear(24,9))

    def forward(self,x):
        return self.fusion(torch.cat([encoder(x[k]) for k,encoder in enumerate(self.encoders)],1)).view(-1,3,3)


def splits(meta):
    earlier = meta.train
    yield 'time',earlier,~earlier
    codes = sorted(meta.loc[earlier,'code'].unique())
    for held in (codes[::2],codes[1::2]):
        test = meta.code.isin(held)
        yield 'unseen',earlier & ~test,~earlier & test


def train():
    torch.set_num_threads(2)
    meta = pd.read_parquet(ROOT/'tape_meta.parquet')
    with np.load(CACHE) as cache:
        data = [torch.from_numpy(cache[k]) for k in STAGES]
    targets = torch.tensor(np.sign(meta[[h+'mid' for h in HORIZONS]].to_numpy())+1,dtype=torch.long)
    results = []
    for fold,(name,train_mask,test_mask) in enumerate(splits(meta)):
        train_idx,test_idx = [torch.from_numpy(np.flatnonzero(m)) for m in (train_mask,test_mask)]
        detail = meta.loc[test_mask].copy()
        detail['split'] = name
        for depth,stage in enumerate(STAGES,1):
            preds = []
            for seed in (11,29):
                torch.manual_seed(seed)
                net = TapeNet(depth)
                opt = torch.optim.AdamW(net.parameters(),lr=.004)
                rng = torch.Generator().manual_seed(seed)
                for epoch in range(6):
                    order = train_idx[torch.randperm(len(train_idx),generator=rng)]
                    for idx in order.split(1024):
                        logits = net([v[idx] for v in data[:depth]])
                        loss = nn.functional.cross_entropy(logits.flatten(0,1),targets[idx].flatten())
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                net.eval()
                with torch.no_grad():
                    preds.append(torch.cat([net([v[idx] for v in data[:depth]]).softmax(2)
                                            for idx in test_idx.split(4096)]).numpy())
                if fold==0:
                    torch.save(net.state_dict(),ROOT/f'tape_{stage}_{seed}.pt')
            p = np.mean(preds,axis=0)
            pred = pd.DataFrame({stage+h+direction:p[:,j,k] for j,h in enumerate(HORIZONS)
                                 for k,direction in enumerate(['down','flat','up'])},index=detail.index)
            detail = pd.concat([detail,pred],axis=1)
            print(fold,stage,flush=True)
        results.append(detail)
    OUT.mkdir(exist_ok=True,parents=True)
    pd.concat(results,ignore_index=True).to_parquet(OUT/'predictions.parquet',index=False)




def order_probe():
    """Sensitivity only. Preserve latest snapshot, permute earlier blocks per branch."""
    torch.set_num_threads(2)
    meta = pd.read_parquet(ROOT/'tape_meta.parquet')
    idx = np.flatnonzero(~meta.train)
    d = meta.iloc[idx].copy().reset_index(drop=True)
    with np.load(CACHE) as cache:
        inputs = [torch.from_numpy(cache[k][idx]) for k in STAGES[:4]]
    nets = []
    for seed in (11,29):
        net = TapeNet(4)
        net.load_state_dict(torch.load(ROOT/f'tape_minutes_{seed}.pt',weights_only=True))
        nets.append(net.eval())
    rng = np.random.default_rng(1024)
    tests = []
    with torch.no_grad():
        for branch in range(4):
            for rep in range(5 if branch else 1):
                data = inputs.copy()
                if branch:
                    seq = inputs[branch].reshape(len(d),-1,14)
                    perm = rng.random(seq.shape[:2]).argsort(1)
                    data[branch] = seq[np.arange(len(d))[:,None],perm].flatten(1)
                p = torch.stack([m(data).softmax(2) for m in nets]).mean(0).numpy()
                frame = d[['date','code']].copy()
                frame['branch'],frame['rep'] = STAGES[branch] if branch else 'ordered',rep
                for j,h in enumerate(HORIZONS):
                    target = (np.sign(d[h+'mid'])+1).astype(int)
                    frame[h] = np.square(p[:,j]-np.eye(3)[target]).sum(1)
                tests.append(frame.groupby(['date','code','branch','rep'])[HORIZONS].mean().reset_index())
    scores = pd.concat(tests).groupby(['date','code','branch'])[HORIZONS].mean().reset_index()
    scores.to_csv(OUT/'order_probe.csv',index=False)


if __name__=='__main__':
    train()
    order_probe()
