"""Frozen network audit. Perturb only time order, keeping each day's bars intact."""
import numpy as np
import pandas as pd
import torch
from .wall_net import WallNet,SAVE,SEEDS,DEST,END,START,HORIZON,inputs,exposure,account


def main():
    torch.set_num_threads(1)
    prices=pd.read_csv(DEST/'close.csv',index_col='date').close.loc[:END]
    x=inputs(prices)
    px=prices.loc[START:]
    original=pd.read_csv(SAVE/'predictions.csv',index_col='date')
    rng=np.random.default_rng(2130)
    out=[]
    models={}
    for path in sorted(SAVE.glob('2026-*.pt')):
        state=torch.load(path,weights_only=True,map_location='cpu')
        net=WallNet()
        net.load_state_dict(state['weights'])
        models[path.stem]=(net.eval(),state)
    future=px.shift(-1-HORIZON)/px.shift(-1)-1
    for rep in range(101):
        raw=x.copy()
        if rep:
            for day in raw:
                rng.shuffle(day[:24])
                rng.shuffle(day[24:])
        predictions=[]
        with torch.no_grad():
            for month in sorted(set(d[:7] for d in px.index)):
                ids=np.flatnonzero(prices.index.str.startswith(month))
                part=torch.tensor(raw[ids[0]-4:ids[-1]+1])
                scores=[]
                for seed in SEEDS:
                    net,state=models[f'{month}-{seed}']
                    assert state['last_label']<month+'-01'
                    z=((part-state['mean'])/state['scale']).clamp(-5,5)
                    scores.append(net(z)[0].numpy())
                predictions.extend(np.mean(scores,axis=0))
        score=pd.Series(predictions,index=px.index,dtype=float)
        if not rep:
            np.testing.assert_allclose(score,original.ensemble,atol=1e-6)
        target=exposure(score)
        log=account(px,target.diff().fillna(target),10,0)
        avg=log.actual.iloc[:-1].mean()
        fixed=account(px,{},10,avg,True)
        paired=pd.concat([score,future],axis=1).dropna()
        out.append(dict(repetition=rep,net=log.nav.iloc[-1]-1,avg=avg,
            excess=log.nav.iloc[-1]-fixed.nav.iloc[-1],rank_ic=paired.rank().corr().iloc[0,1]))
    df=pd.DataFrame(out)
    df.to_csv(SAVE/'order_check.csv',index=False)
    print(df.head(1),df.iloc[1:].median(),(df.excess.iloc[1:]>=df.excess.iloc[0]).mean())


if __name__=='__main__':
    main()
