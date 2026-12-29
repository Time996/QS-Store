"""Local-only, common-valuation-date comparisons for authorized net-of-fee NAV files."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..timing.evaluate import drawdown
from . import ROOT
from .index_data import PRICE, load
from .index_review import PRIMARY, paths

KEYS = ("manager","product","benchmark")
TARGETS = ("幻方","九坤","明汯","灵均")
SUFFIX = ("date","net_nav")


def verify(data):
    if not set(data.columns)==set(KEYS+SUFFIX) or data.empty or data.isna().any().any():
        raise ValueError("Need complete product, benchmark and net NAV information")
    f=data.copy()
    f["date"]=pd.to_datetime(f.date,format="%Y-%m-%d",errors="raise")
    f["net_nav"]=pd.to_numeric(f.net_nav,errors="raise")
    if (not f.benchmark.isin(PRICE).all() or not (np.isfinite(f.net_nav)&(f.net_nav>0)).all()
            or f.duplicated(["manager","product","date"]).any()
            or (f.groupby(["manager","product"]).benchmark.nunique()!=1).any()):
        raise ValueError("Invalid net NAV or inconsistent series")
    for field in ("manager","product"):
        if not f[field].map(lambda v: isinstance(v,str) and bool(v.strip())
                            and v==v.strip() and v[0] not in "=+-@").all():
            raise ValueError("Unsafe or blank product identifier")
    return f.sort_values([*KEYS,"date"])


def compare(data,simulation,benchmarks):
    """Use valuation dates without interpolation. Do not reuse adjacent stale prices."""
    f=verify(data)
    if (not simulation.index.equals(benchmarks.index) or not simulation.index.is_unique or
            not simulation.index.is_monotonic_increasing or not np.isfinite(simulation.to_numpy()).all() or
            (simulation<=-1).any().any()):
        raise ValueError("Inconsistent reference calendar")
    calendar=simulation.index
    levels=(1+pd.concat([simulation,benchmarks[list(PRICE)]],axis=1)).cumprod()
    out=[]
    for key, series in f.groupby(list(KEYS),sort=False):
        stamp=series.loc[series.date.between(calendar[0],calendar[-1])].set_index("date").net_nav
        ids=calendar.get_indexer(stamp.index)
        if len(ids)<3 or (ids<0).any():
            raise ValueError("Provide at least three dated net NAVs on common trading days")
        n=ids[-1]-ids[0]
        gaps=np.diff(ids)
        c=levels.iloc[ids]
        reference=c[key[-1]]
        annual=lambda x: (x.iloc[-1]/x.iloc[0])**(252/n)-1
        base=dict(zip(KEYS,key))
        for k in simulation:
            ratio=c[k]/stamp
            # Annualized wealth ratios use actual elapsed market days. Risk statistics
            # use only the shared disclosure grid and remain distinct from daily ones.
            a=c[k].pct_change(fill_method=None).iloc[1:]
            b=stamp.pct_change(fill_method=None).iloc[1:]
            e=a-b
            periods=252*len(e)/n
            te=e.std()*np.sqrt(periods)
            out.append(dict(**base,model=k,first=stamp.index.min(),last=stamp.index.max(),
                            dates=len(stamp),market_days=n,max_gap=gaps.max(),
                            sim_annual=annual(c[k]),product_annual=annual(stamp),
                            index_annual=annual(reference),relative_annual=annual(ratio),
                            tracking_vs_product=te,ir_vs_product=e.mean()*periods/te if te>1.e-10 else np.nan,
                            product_dd=drawdown(b),sim_dd=drawdown(a),relative_dd=drawdown((1+a)/(1+b)-1),
                            fraction_positive=(e>0).mean()))
    return pd.DataFrame(out)


def run(root,source):
    records=pd.read_csv(source,dtype={"manager":str,"product":str,"benchmark":str},encoding="utf-8-sig")
    daily=paths(root)[list(PRIMARY)]
    result=compare(records,daily,load(root))
    # This is deliberately independent of the public report destination.
    output=root/"local_product_comparison.parquet"
    result.to_parquet(output,index=False)
    print("Private product comparisons stored locally",len(result))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--input",required=True,type=Path)
    args=parser.parse_args()
    run(args.root,args.input)
