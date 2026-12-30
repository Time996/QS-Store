"""Evaluate realized active returns and isolate enhancement from passive replication errors."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import ROOT, REPORT
from .index_data import load, PRICE, FUNDS, ETFS
from .index_review import paired, summarize_one, metrics


def relative_tests(paths,ref,targets):
    """One shared family across both mandates, their replication portfolios and public funds."""
    pairs=[]
    for key,index in PRICE.items():
        f=paths.loc[paths.code==index].pivot(index="date",columns="model",values="ret")
        if not f.index.equals(ref.index) or not np.isfinite(f).all().all():
            raise ValueError("Missing day in benchmark comparison")
        for candidate,other in targets.items():
            controls=[key,"clone",*other,*FUNDS[key]]
            if candidate in controls or len(set(controls))!=len(controls):
                raise ValueError("Self or duplicate comparison")
            for name in controls:
                control=ref[name] if name in ref else f[name]
                pairs.append((index+"_"+candidate,name,f[candidate],control))
    return paired(pairs)


def attribution(paths,ref):
    """Split log-relative performance into tracking and security/weight selection."""
    rows=[]
    for key,code in PRICE.items():
        parts=paths[paths.code==code]
        wide=parts.pivot(index="date",columns="model",values="ret")
        if not ref.index.equals(wide.index) or not np.isfinite(wide).all().all():
            raise ValueError("Unmatched index paths")
        b=ref[key]
        passive=wide["clone"]
        replicating=np.log1p(passive)-np.log1p(b)
        for model,r in wide.items():
            variant=parts[parts.model==model]
            active=np.log1p(r)-np.log1p(passive)
            total=np.log1p(r)-np.log1p(b)
            if not np.allclose(total,active+replicating,atol=1e-14,rtol=0.):
                raise ArithmeticError("Missing active contribution")
            buy=variant.buy_goal.sum()
            sell=variant.sell_goal.sum()
            baseline=metrics(r,passive)
            rows.append(dict(code=code,model=model,annual_log_total=252*total.mean(),
                annual_log_replication=252*replicating.mean(),annual_log_selection=252*active.mean(),
                relative_to_clone=baseline["annual_relative"],te_to_clone=baseline["tracking_error"],
                ir_to_clone=baseline["information"],holdings=variant.holdings.mean(),
                exposure=variant.exposure.mean(),two_way_turnover=variant.turnover.mean()*252,
                costs=variant.fee.sum(),lost=variant.lost.sum(),
                executed_buys=variant.buy_done.sum()/buy if buy else np.nan,
                executed_sells=variant.sell_done.sum()/sell if sell else np.nan))
    return pd.DataFrame(rows)


def evaluate(paths,ref,report,prefix,targets):
    rows=[]
    for key,code in PRICE.items():
        f=paths.loc[paths.code==code].pivot(index="date",columns="model",values="ret")
        for name,x in f.items():
            rows.extend(summarize_one(name,x,key,ref[key],"simulation"))
        for name in [key,ETFS[key],*FUNDS[key]]:
            rows.extend(summarize_one(name,ref[name],key,ref[key],"reference"))
    levels=pd.DataFrame(rows)
    for name,x in (("results",levels),("components",attribution(paths,ref)),
                   ("pairs",relative_tests(paths,ref,targets))):
        x.to_csv(report/f"{prefix}_{name}.csv",index=False,float_format="%.9f")
    print(levels.query("sample=='all' and kind=='simulation'")[
        ["benchmark","model","annual","sharpe","drawdown","annual_relative","tracking_error",
         "information","relative_drawdown","years_ahead"]].round(4).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--report",type=Path,default=REPORT)
    a=p.parse_args()
    evaluate(pd.read_parquet(a.root/"enhance_paths.parquet"),load(a.root),a.report,"enhance",
             {"gated":("simple","fusion","low_adv","frictionless_target")})
