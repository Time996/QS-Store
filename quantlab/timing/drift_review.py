"""Exploratory after the first v1 run. Includes every drift rule tried."""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd

from ..research_review import stationary
from . import FIRST, ROOT, REPORT, PRIMARY
from .execution import Assumptions, Ledger
from .evaluate import match, read_data, score
from .features import rolling_style, outcomes


def attribution(d, market, start, end):
    sample = d.loc[:end]
    close = sample.close*sample.factor
    style = rolling_style(close.ffill().pct_change(fill_method=None),market.loc[:end]).shift()
    price = (sample.px606*sample.factor).where(sample.qty606>0)
    raw = pd.DataFrame(dict(prior=price/close.shift()-1, rest=close/price-1,
                            overnight=price.shift(-1)/close-1, day=price.shift(-1)/price-1,
                            five=price.shift(-5)/price-1))
    raw = raw.loc[start:].where(style.drift_trigger.notna() & style.drift.notna())
    flag = (style.drift>style.drift_trigger).reindex(raw.index)
    ix = stationary(len(raw),20,1999)
    rows = []
    for name, values in raw.items():
        on = values.where(flag).to_numpy()
        off = values.where(~flag).to_numpy()
        samples = np.nanmean(on[ix],axis=1)-np.nanmean(off[ix],axis=1)
        lo,hi = np.nanquantile(samples,[.025,.975])
        rows.append(dict(start=start,end=end,interval=name,n_high=int(np.isfinite(on).sum()),
                         n_normal=int(np.isfinite(off).sum()),high_bp=np.nanmean(on)*1e4,
                         normal_bp=np.nanmean(off)*1e4,delta_bp=(np.nanmean(on)-np.nanmean(off))*1e4,
                         lo_bp=lo*1e4,hi_bp=hi*1e4))
    return rows


def alternatives(scores):
    high = scores.drift>scores.drift_trigger
    held = scores.w_legacy.ffill().fillna(.5)
    adaptive = scores.w_adaptive
    return pd.DataFrame(dict(legacy_cont=held, simple_shift=.25+.55*high,
                             transition=held.where(~high,adaptive),
                             upgrade=held.where(~high,(.55+.45*adaptive)),
                             rank=.15+.70*scores.drift_rank))


def run(root, report):
    _,panel,m = read_data(root)
    d = panel.loc[PRIMARY]
    cuts = [("2013-01-01","2019-12-31"),(FIRST,d.index.max().date().isoformat())]
    attribution_rows = [row for a,b in cuts for row in attribution(d,m,a,b)]
    report.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(attribution_rows).to_csv(report/"clock.csv",index=False,float_format="%.6f")
    scores = pd.read_parquet(root/"predictions"/"002130_2020.parquet")
    y = outcomes(d)[5]
    rows = []
    ix = stationary(len(d.loc[FIRST:]),20,1999)
    for capital in [1_000_000,100_000]:
        ledger = Ledger(PRIMARY,d,FIRST,cfg=Assumptions(capital=capital))
        for name,w in alternatives(scores).items():
            path = ledger.run(w)
            counterfactual = match(ledger,w,path,1.)
            rows.append(dict(model=name,capital=capital,**score(path,counterfactual,y,ix)))
    pd.DataFrame(rows).to_csv(report/"exploratory.csv",index=False,float_format="%.8f")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--report", type=Path, default=REPORT)
    args = p.parse_args()
    run(args.root, args.report)
