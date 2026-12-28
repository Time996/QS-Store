"""Two resolutions of causal history, with controls sharing the same static inputs."""
import duckdb
import numpy as np
import pandas as pd
from .signal_panel import FEATURES, ROOT, CACHE

SCORED = ROOT/'signal_scores.parquet'
WINDOWS = {'short': (20,1), 'long': (24,10)}
OUT = ROOT.parents[2]/'reports'/'signals'


def blocks(c,h,l,a,steps,stride):
    """Inputs are oldest first, including one initial reference close."""
    n = steps*stride
    def view(x):
        return x[:,-n:].reshape(len(x),steps,stride)
    close = view(c)
    ref = c[:,-n-1:-1:stride]
    cash = view(a).mean(2)
    with np.errstate(invalid='ignore',divide='ignore'):
        ret = np.log(close[:,:,-1]/ref)/(.03*np.sqrt(stride))
        amp = np.log(view(h).max(2)/view(l).min(2))/(.04*np.sqrt(stride))
        flow = np.log(cash/np.maximum(a[:,-20:].mean(1)[:,None],1))
        loc = (close[:,:,-1]-view(l).min(2))/np.maximum(view(h).max(2)-view(l).min(2),1e-6)
    good = (np.isfinite(ret)&np.isfinite(amp)&np.isfinite(flow)&np.isfinite(loc)
            &(view(a)>0).all(2)&np.isfinite(close).all(2))
    values = np.stack([ret,amp-1,flow,loc*2-1,good],axis=-1)
    return np.where(good[:,:,None],values,0).clip(-5,5).astype('float32')


def histories(d):
    with duckdb.connect() as db:
        db.execute("set threads=2; set memory_limit='1400MB'")
        db.execute(f"create view prices as select * from '{ROOT}/panel.parquet'")
        dates = pd.DatetimeIndex(db.sql('select distinct date from prices order by date').df().date)
        codes = pd.Index(db.sql('select distinct stock_code from prices').df().stock_code)
        prices = np.full((4,len(codes),len(dates)),np.nan,dtype='float32')
        for year in dates.year.unique():
            f = db.execute('''select date,stock_code,close*factor c,high*factor h,
                               low*factor l,amount a from prices where year(date)=?''',[int(year)]).df()
            prices[:,codes.get_indexer(f.stock_code),dates.get_indexer(f.date)] = f[['c','h','l','a']].values.T
    t,s = dates.get_indexer(d.date),codes.get_indexer(d.code)
    if t.min()<240 or s.min()<0:
        raise ValueError('insufficient history or missing code')
    result = {k:np.empty((len(d),steps*5),dtype='float32') for k,(steps,_) in WINDOWS.items()}
    for start in range(0,len(d),4096):
        sl = slice(start,start+4096)
        raw = prices[:,s[sl,None],t[sl,None]+np.arange(-240,1)]
        for k,params in WINDOWS.items():
            result[k][sl] = blocks(*raw,*params).reshape(len(t[sl]),-1)
    return result


def partition(d):
    return np.select([d.end<'2021-01-01',
                      (d.date>='2021-01-01')&(d.end<'2024-01-01'),
                      d.date>='2024-01-01'],['train','valid','test'],'purge')


def features(d):
    # Rank within the same date and size band, keeping the market context separate.
    band = np.ceil(d.groupby('date')['size'].rank(pct=True)*5)
    x = d.groupby([d.date,band])[FEATURES].rank(pct=True).fillna(.5)*2-1
    x['breadth'] = 2*d.breadth-1
    return x.to_numpy('float32')


def fit(d,seq):
    import torch
    from torch import nn
    torch.set_num_threads(2)
    x = {'base':torch.from_numpy(features(d))}
    x.update({k:torch.from_numpy(v) for k,v in seq.items()})
    train = np.flatnonzero(d.period=='train')
    test = np.flatnonzero(d.period.isin(['valid','test']))
    labels = d[['ret5','ret20','loss']].clip([-0.20,-0.4,0],[.20,.4,1],axis=1)
    labels -= labels.groupby(d.date).transform('mean')
    y = torch.tensor((labels*[15,8,2]).values,dtype=torch.float32)
    result = d.iloc[test].copy()

    class Fusion(nn.Module):
        def __init__(self,keys):
            super().__init__()
            self.encoders = nn.ModuleDict({k:nn.Sequential(nn.Linear(x[k].shape[1],48),
                nn.SiLU(),nn.Linear(48,24),nn.SiLU()) for k in keys})
            self.head = nn.Sequential(nn.Linear(24*len(keys),32),nn.SiLU(),nn.Linear(32,3))

        def forward(self,b):
            return self.head(torch.cat([m(x[k][b]) for k,m in self.encoders.items()],1))

    for name,extra in [('static',[]),('short',['short']),('long',['long']),('joint',['short','long'])]:
        torch.manual_seed(42)
        model = Fusion(['base']+extra)
        opt = torch.optim.AdamW(model.parameters(),lr=.003)
        rng = np.random.default_rng(42)
        for _ in range(5):
            order = torch.from_numpy(rng.permutation(train))
            for b in order.split(4096):
                loss = nn.functional.mse_loss(model(b),y[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            z = torch.cat([model(b) for b in torch.from_numpy(test).split(8192)]).numpy()
        result[name] = (z[:,0]+z[:,1])/2
        if name=='joint':
            result['fast'],result['slow'],result['safety'] = z[:,0],z[:,1],-z[:,2]
        torch.save(model.state_dict(),ROOT/f'signal_{name}.pt')
        print(name,flush=True)
    result.to_parquet(SCORED,index=False)


def run():
    d = pd.read_parquet(CACHE)
    d['period'] = partition(d)
    print(d.period.value_counts(),flush=True)
    seq = histories(d)
    print('history ready',flush=True)
    fit(d,seq)


if __name__=='__main__':
    run()
