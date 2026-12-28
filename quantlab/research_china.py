"""Size and weighting sensitivity, using point-in-time floating cap as a proxy."""
import pandas as pd
import numpy as np
from .research_cost import OUT,SCORED
from .research_review import inference

FACTORS = ['joint','static','low_max','stable','pullback','fade5']


def compare(g):
    main = g.code.str.startswith(('000','001','002','003','600','601','603','605'))
    if main.sum()<50 or (g['size']<=0).any():
        raise ValueError('insufficient main-board universe or invalid cap')
    rows = []
    for cut in [False,True]:
        f = g[g['size']>=g.loc[main,'size'].quantile(.3)] if cut else g
        ref = f[f.code.str.startswith(('000','001','002','003','600','601','603','605'))]
        for factor in FACTORS:
            if f[factor].isna().any():
                raise ValueError(factor)
            selected = f[factor]>ref[factor].quantile(.8)
            for style in ['equal','float']:
                weights = f['size'].to_numpy() if style=='float' else np.ones(len(f))
                base = np.average(f.ret5,weights=weights)
                top = np.average(f.ret5[selected],weights=weights[selected])
                rows.append(dict(cut=cut,style=style,factor=factor,n=int(selected.sum()),
                                 universe=len(f),top=top,base=base,excess=top-base))
    return pd.DataFrame(rows)


def build():
    d = pd.read_parquet(SCORED,columns=['period','date','code','size','ret5']+FACTORS)
    results = [compare(g).assign(period=p,date=day) for (p,day),g in d.groupby(['period','date'])]
    pd.concat(results,ignore_index=True).to_csv(OUT/'china_days.csv',index=False)


def review():
    days = pd.read_csv(OUT/'china_days.csv')
    parts=[]
    for p,g in days.groupby('period'):
        panel = g.pivot(index='date',columns=['factor','cut','style'],values='excess')
        parts.append(inference(panel,5).reset_index().assign(period=p))
    pd.concat(parts,ignore_index=True).to_csv(OUT/'china.csv',index=False)


if __name__=='__main__':
    build()
    review()
