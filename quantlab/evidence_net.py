"""Nested models for event probabilities. Fit transforms only on earlier dates."""
import duckdb
import numpy as np
import pandas as pd
import torch
from torch import nn
from .evidence_data import ROOT,OUT,CACHE,SPANS

TARGETS = ['breakout','held_up','reversal','held_down']
TRADE = ['ret','flow','large','intensity','frequency','vwap','coverage']
LEVEL = ['obi1','obi5','spread','depth_valid','add','cancel','net_order']


def history(d):
    with duckdb.connect() as db:
        db.execute('set threads=2')
        raw = db.execute(f"""select b.stock_code,date,close*factor px,high*factor hi,
            low*factor lo,close,amount,v.turn,v.pe_ttm,v.pb_mrq,v.ps_ttm,b.circ_mv
            from '{ROOT}/panel.parquet' b join '{ROOT}/valuation.parquet' v using(stock_code,date)
            where date>='2025-01-01' and stock_code in (select unnest(?)) order by date""",
            [d.code.unique().tolist()]).df()
        volumes = db.sql(f"select date,volume from '{ROOT}/daily.parquet' where stock_code='002130'").df()
        index = db.sql(f"""select date,index_code,close from '{ROOT}/index_daily.parquet'
                       where date>='2025-01-01' order by date""").df().pivot(
                           index='date',columns='index_code',values='close')
        market = db.sql(f"""with p as (select date,close*factor px,avg(close*factor)
            over(partition by stock_code order by date rows between 19 preceding and current row) ma
            from '{ROOT}/panel.parquet' where date>='2025-08-01')
            select date,avg((px>ma)::int) breadth from p group by date order by date""").df().set_index('date')
    rows = []
    for code,date in d[['code','date']].drop_duplicates().itertuples(index=False):
        cut = pd.Timestamp(date)
        f = raw[(raw.stock_code==code)&(raw.date<cut)]
        if len(f)<241:
            raise ValueError((code,date))
        rec = dict(code=code,date=date,context_date=f.date.iloc[-1],prev=f.close.iloc[-1])
        p = f.px
        for k in (1,5,10,20,60,120,240):
            rec[f'mom{k}'] = p.iloc[-1]/p.iloc[-1-k]-1
            rec[f'peak{k}'] = p.iloc[-1]/f.hi.tail(k).max()-1
            rec[f'floor{k}'] = p.iloc[-1]/f.lo.tail(k).min()-1
        for j in range(24):
            b = f.iloc[len(f)-240+j*10:len(f)-230+j*10]
            rec[f'path_ret{j}'] = b.px.iloc[-1]/p.iloc[-241+j*10]-1
            rec[f'path_range{j}'] = b.hi.max()/b.lo.min()-1
            rec[f'path_cash{j}'] = np.log1p(b.amount.mean())
        for k in ['pe_ttm','pb_mrq','ps_ttm','turn','circ_mv']:
            rec[k] = f[k].iloc[-1]
        rec['estimated'] = False
        if code=='002130' and pd.isna(rec['circ_mv']) and rec['turn']>0:
            volume = volumes.loc[volumes.date==rec['context_date'],'volume'].iloc[0]
            rec['circ_mv'] = volume*100/rec['turn']*rec['prev']
            rec['estimated'] = True
        m = index[index.index<cut]
        for h in [1,5,20,60]:
            for name in m:
                rec[f'index_{name}_{h}'] = m[name].iloc[-1]/m[name].iloc[-1-h]-1
            rec[f'breadth{h}'] = market[market.index<cut].breadth.tail(h).mean()
        rows.append(rec)
    return pd.DataFrame(rows)


def design(d,depth):
    d = d.copy()
    d['range30'] = (d.high30-d.low30)/d.price
    d['location30'] = (d.price-d.low30)/(d.high30-d.low30).replace(0,np.nan)
    d.loc[d.high30==d.low30,'location30'] = .5
    d['today'] = d.price/d.prev-1
    def spans(cols,windows):
        return [f'{col}_{n}' for n in windows for col in cols]
    groups = dict(short=spans(TRADE,SPANS[:4]),
                  setup=['range30','location30','second','rising']+spans(TRADE,SPANS[4:6]),
                  session=spans(TRADE,SPANS[6:])+['today'],
                  year=[c for c in d if c.startswith(('path_','mom','peak','floor'))],
                  context=[c for c in d if c.startswith(('index_','breadth'))]+
                  ['pe_ttm','pb_mrq','ps_ttm','turn','circ_mv'])
    if depth:
        groups['depth'] = spans(LEVEL,SPANS)
    if depth and 'obi10_9' in d and d.code.eq('002130').all():
        groups['ten'] = spans(['obi10'],SPANS)
    return d,groups


def normalize(x,train):
    x = x.astype(float).replace([np.inf,-np.inf],np.nan)
    m,s = x.loc[train].mean(),x.loc[train].std()
    z = (x-m)/s.replace(0,1)
    return torch.tensor(np.hstack([z.fillna(0).clip(-5,5),x.isna()]),dtype=torch.float32)


class Pool(nn.Module):
    def __init__(self,widths):
        super().__init__()
        self.enc = nn.ModuleList([nn.Sequential(nn.Linear(w,32),nn.SiLU(),nn.Linear(32,16),
                                                nn.SiLU()) for w in widths])
        self.gate = nn.Sequential(nn.Linear(16*len(widths),24),nn.SiLU(),nn.Linear(24,len(widths)))
        self.head = nn.Sequential(nn.Linear(16,16),nn.SiLU(),nn.Linear(16,4))

    def forward(self,x):
        branches = torch.stack([m(v) for m,v in zip(self.enc,x)],1)
        weights = self.gate(branches.flatten(1)).softmax(1)
        return self.head((branches*weights.unsqueeze(-1)).sum(1))


def fit(frame,depth,cut,only_local=False):
    d,groups = design(frame,depth)
    train = d.date<cut
    x = [normalize(d[cols],train) for cols in groups.values()]
    labels = torch.tensor(d[TARGETS].values,dtype=torch.float32)
    mask = torch.ones_like(labels)
    mask[:,2:] = torch.tensor(d.rising.to_numpy()[:,None],dtype=torch.float32)
    ti,vi = map(lambda z:torch.from_numpy(np.flatnonzero(z)),(train,~train))
    out = d[['date','code','second','price','high30','low30','rising','ret5','ret30']+TARGETS].copy()
    out['train'] = train
    variants = {key:x[:j] for j,key in enumerate(groups,1) if not only_local}
    if depth:
        variants['local'] = x[:3]+x[5:]
    for key,components in variants.items():
        preds = []
        for seed in (11,29,71):
            torch.manual_seed(seed)
            model = Pool([a.shape[1] for a in components])
            opt = torch.optim.AdamW(model.parameters(),lr=.004)
            rng = torch.Generator().manual_seed(seed)
            for _ in range(8):
                for b in ti[torch.randperm(len(ti),generator=rng)].split(512):
                    logits = model([a[b] for a in components])
                    loss = nn.functional.binary_cross_entropy_with_logits(logits,labels[b],reduction='none')
                    loss = (loss*mask[b]).sum()/mask[b].sum()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                preds.append(model(components).sigmoid().numpy())
        out[[key+'_'+t for t in TARGETS]] = np.mean(preds,axis=0)
        print(depth,key,len(components),len(ti),len(vi),flush=True)
    return out


def run():
    torch.set_num_threads(2)
    OUT.mkdir(parents=True,exist_ok=True)
    raw = pd.read_parquet(CACHE)
    ctx = history(raw)
    d = raw.merge(ctx,on=['code','date'],validate='many_to_one')
    assert (d.context_date<pd.to_datetime(d.date)).all()
    d,groups = design(d,True)
    ctx.to_csv(OUT/'history.csv',index=False)
    parts,inventory = [],[]
    for pool,eligible,cut in [
            ('wooer',d.code.eq('002130'),'2026-09-01'),
            ('six',d.code.ne('002130'),'2026-05-22'),
            ('wooer_l2',d.code.eq('002130')&d.add_300.notna(),'2026-07-17')]:
        frame = d[eligible].reset_index(drop=True)
        if frame.empty or not (frame.date<cut).any() or not (frame.date>=cut).any():
            raise ValueError(f'insufficient data for {pool}')
        _,groups = design(frame,pool!='wooer')
        inventory.extend((pool,k,col,float(frame[col].isna().mean())) for k,v in groups.items() for col in v)
        pred = fit(frame,pool!='wooer',cut)
        pred['pool'] = pool
        parts.append(pred)
    pd.DataFrame(inventory,columns=['pool','branch','name','missing']).to_csv(OUT/'inputs.csv',index=False)
    pd.concat(parts,ignore_index=True).to_parquet(OUT/'scores.parquet',index=False)


if __name__=='__main__':
    run()
