"""Test the incremental value of Alpha158 using equal samples and annual label cutoffs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..intraday.sources import digest
from . import ROOT
from .alpha_features import load, SCALE
from .forecast import YEARS, equal_clock, ranked, read_predictions, ridge, stratified
from .ranks import TECHNICAL, load_ranks, split
from .source import Market

METHODS=("q158","ridge193","lgb35","lgb158","lgb193","mix158")


def boosting(x,y,t,xt):
    from lightgbm import LGBMRegressor
    # Qlib public LightGBM example parameters. Fixed rounds avoid touching the test year.
    model=LGBMRegressor(objective="regression",colsample_bytree=.8879,learning_rate=.2,
                       subsample=.8789,reg_alpha=205.6999,reg_lambda=580.9768,
                       max_depth=8,num_leaves=210,n_estimators=100,n_jobs=1,
                       random_state=19,deterministic=True,force_col_wise=True,verbosity=-1)
    model.fit(x,y,sample_weight=equal_clock(t)*len(t))
    return model.booster_.predict(xt,num_threads=1)


def design(data,encoded,index,features):
    a=data.iloc[index][list(TECHNICAL)].fillna(0.).to_numpy(dtype=np.float32)
    if features=="base":
        return np.ascontiguousarray(a)
    q=encoded[index].astype(np.float32)/SCALE
    if features=="alpha":
        return q
    if features!="joint":
        raise ValueError("Unknown alpha design")
    return np.column_stack([a,q])


def fit(m,data,encoded,ref,year):
    t=data.t.to_numpy(dtype=int)
    train,test=split(m,t,year)
    sample=np.flatnonzero(train)[stratified(t[train])]
    forecast=np.flatnonzero(test)
    if t[sample].max()+20 >= t[forecast].min():
        raise ValueError("Immature observation")
    stamp,tt=t[sample],t[forecast]
    y=data.y20.to_numpy(dtype=np.float32)[sample]
    if not np.isfinite(y).all():
        raise ValueError("Missing target")
    prior=ref[ref.t.isin(np.unique(tt))].reset_index(drop=True)
    expected=data.iloc[forecast][["t","sid"]].reset_index(drop=True)
    if not prior[["t","sid"]].equals(expected):
        raise ValueError("Forecast schedule changed")
    output={}
    for group,linear,tree in (("base","ridge","lgb35"),("alpha","q158","lgb158"),("joint","ridge193","lgb193")):
        x=design(data,encoded,sample,group)
        xt=design(data,encoded,forecast,group)
        raw=ridge(x,y,stamp,xt)
        out=ranked(tt,raw[:,None])[:,0]
        if linear=="ridge":
            if not np.allclose(out,prior.ridge,atol=1.e-6):
                raise ArithmeticError("Control ridge differs from locked predictions")
        else:
            output[linear]=out
        output[tree]=ranked(tt,boosting(x,y,stamp,xt)[:,None])[:,0]
        del xt,x
    combined=(output["lgb158"]+prior.fusion.to_numpy())*.5
    output["mix158"]=ranked(tt,combined[:,None])[:,0]
    result=expected.copy()
    for key in METHODS:
        result[key]=output[key]
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("Nonfinite Alpha158 forecasts")
    return result


def load_predictions(root):
    output=[]
    for year in YEARS:
        path=root/"alpha_models"/f"{year}.parquet"
        record=json.loads(path.with_suffix(".json").read_text())
        if record["sha"]!=digest(path) or record["version"]!=version(root):
            raise ValueError("Mismatched Alpha158 models")
        output.append(pd.read_parquet(path))
    return pd.concat(output,ignore_index=True)


def version(root):
    return dict(code=digest(Path(__file__)),alpha=digest(root/"alpha158.json"),base=digest(root/"models"/"spec.json"))


def run(root):
    import lightgbm
    m=Market(root)
    data=load_ranks(root)
    extra=load(root,len(data))
    ref=read_predictions(root,data,m)
    output=root/"alpha_models"
    output.mkdir(exist_ok=True)
    for year in YEARS:
        path=output/f"{year}.parquet"
        mark=path.with_suffix(".json")
        if mark.is_file():
            old=json.loads(mark.read_text())
            if old["version"]!=version(root) or old["sha"]!=digest(path) or old["engine"]!=lightgbm.__version__:
                raise ValueError("Incompatible fold")
        else:
            piece=fit(m,data,extra,ref,year)
            piece.to_parquet(path,index=False,compression="zstd")
            mark.write_text(json.dumps(dict(version=version(root),sha=digest(path),
                                            engine=lightgbm.__version__),sort_keys=True)+"\n")
        print(year,"complete",flush=True)
    result=load_predictions(root)
    if not ref[["t","sid"]].equals(result[["t","sid"]]):
        raise ValueError("Incomplete out-of-year predictions")
    print(len(result),result.sid.nunique(),list(METHODS))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    run(p.parse_args().root)
