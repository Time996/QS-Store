"""Frozen multi-task MLP ensemble. All predictors observable at signal close."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from .breakout_paths import CACHE, ROOT

FEATURES = 'breadth density rise extension cap cash volume dry range squeeze close_loc prior_hits mom5 mom20 mom59'.split()
SCORES = ROOT / 'path_scores.parquet'


def split(d):
    return np.select([d.end<'2021-01-01',
                      (d.date>='2021-01-01') & (d.end<'2024-01-01'),
                      d.date>='2024-01-01'], ['train','valid','test'], 'purge')


def targets(d):
    return np.column_stack([(d.net20>=.15)&(d.worst>=-.08), d.worst<=-.10,
                            (d.net20-d.base20).clip(-.4,.4)*10]).astype('float32')


def inputs(d, train):
    frame = d[FEATURES].replace([np.inf,-np.inf],np.nan)
    med = frame.loc[train].median()
    scale = (frame.loc[train].quantile(.75)-frame.loc[train].quantile(.25)).replace(0,1)
    x = ((frame-med)/scale).clip(-5,5)
    return torch.tensor(pd.concat([x.fillna(0),x.isna().astype(float)],axis=1).values,
                        dtype=torch.float32), med, scale


def network():
    return nn.Sequential(nn.Linear(len(FEATURES)*2,64), nn.SiLU(), nn.Dropout(.1),
                         nn.Linear(64,32), nn.SiLU(), nn.Linear(32,16), nn.SiLU(), nn.Linear(16,3))


def run():
    torch.set_num_threads(2)
    d = pd.read_parquet(CACHE)
    d['period'] = split(d)
    train = d.period.eq('train')
    x, med, scale = inputs(d,train)
    y = torch.from_numpy(targets(d))
    ids = torch.from_numpy(np.flatnonzero(train))
    preds = []
    for seed in (13,37,71):
        torch.manual_seed(seed)
        model = network()
        opt = torch.optim.AdamW(model.parameters(),lr=.002)
        for _ in range(12):
            for b in ids[torch.randperm(len(ids))].split(1024):
                out = model(x[b])
                loss = nn.functional.binary_cross_entropy_with_logits(out[:,:2],y[b,:2])
                loss += .25*nn.functional.mse_loss(out[:,2],y[b,2])
                opt.zero_grad()
                loss.backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            p = torch.cat([model(b) for b in x.split(8192)])
            p[:,:2] = p[:,:2].sigmoid()
            p[:,2] /= 10
            preds.append(p.numpy())
        torch.save(dict(state=model.state_dict(),features=FEATURES,median=med.tolist(),
                        scale=scale.tolist()),ROOT/f'breakout_{seed}.pt')
    d[['up','risk','alpha']] = np.mean(preds,axis=0)
    d[['success','loss10']] = y[:,:2].numpy()
    d.loc[d.period.isin(['valid','test'])].to_parquet(SCORES,index=False)


if __name__=='__main__':
    run()
