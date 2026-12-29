"""Apply the frozen robust architecture to other stocks without refitting any settings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..intraday.ingest import read_state
from ..intraday.store import load
from ..intraday.sources import digest
from . import CORE, ROOT, REPORT, MINUTES, PRIMARY, FIRST, END
from .deep_data import make_arrays
from .deep_policy import HORIZONS, SEEDS, annual_mask, fit_predict
from .execution import Ledger
from .evaluate import read_data, score, match
from .features import outcomes, risk_scale
from .train import spec


def variants(meta):
    for code in CORE:
        if code != PRIMARY:
            yield code, FIRST, END.isoformat(),"other_core"
    years=sorted(map(int,meta["cohorts"]))
    for i,year in enumerate(years):
        until=f"{years[i+1]-1}-12-31" if i+1<len(years) else END.isoformat()
        for code in meta["cohorts"][str(year)]:
            yield code,f"{year}-01-01",until,"vintage"


def walk_policy(d,market,raw,first,last):
    """A calendar year with insufficient history stays in cash. Keep it in the denominator."""
    d = d.loc[:last]
    inputs, _ = make_arrays(d,market.loc[:last],raw)
    data = {k:torch.from_numpy(x) for k,x in inputs.items()}
    labels=outcomes(d,HORIZONS)
    z=(labels.to_numpy()/risk_scale(d).to_numpy()[:,None]/np.sqrt(HORIZONS)).clip(-3,3)
    votes = pd.Series(index=d.index,dtype=float)
    start_year=int(first[:4])
    missing=[]
    for year in range(start_year-1,int(last[:4])+1):
        train=annual_mask(d,year,z)
        test=np.flatnonzero(d.index.year==year)
        if len(train)<500:
            if year>=start_year:
                missing.append(year)
            continue
        w=[fit_predict(data,train,test,z,labels[1].to_numpy(),"robust",seed)[:,3] for seed in SEEDS]
        votes.iloc[test]=np.mean(np.asarray(w,dtype=float),axis=0)
    return votes.ewm(span=5,adjust=False).mean().where(votes.notna()),missing


def validate_stock(d,market,raw,first,last,code):
    d=d.loc[:last]
    votes,missing=walk_policy(d,market,raw,first,last)
    labels=outcomes(d,HORIZONS)
    targets=votes.fillna(0.)
    book=Ledger(code,d,first)
    path=book.run(targets)
    control=match(book,targets,path,1.)
    return dict(missing_years="|".join(map(str,missing)),
                modeled_days=int(votes.loc[first:].notna().sum()), **score(path,control,labels[5]))


def run(root,minutes,report):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    meta,panel,market=read_data(root)
    state,_=read_state(minutes)
    state["shards"]={k:state["shards"][k] for k in meta["files"]}
    for key,sha in meta["files"].items():
        if digest(minutes/"minutes"/(key+".parquet"))!=sha:
            raise ValueError("Minute checksum mismatch")
    dest=root/"neural"/"peers"/digest(Path(__file__))[:12]
    dest.mkdir(parents=True,exist_ok=True)
    records=[]
    for code,first,last,kind in variants(meta):
        contract={**spec(meta,code),"first":first,"last":last,"script":digest(Path(__file__))}
        path=dest/f"{code}_{first[:4]}.json"
        if path.exists():
            result=json.loads(path.read_text(encoding="utf8"))
            if result["contract"]!=contract:
                raise ValueError("Cached validation differs from the current contract")
            row=result["row"]
        else:
            symbol=("SH" if code.startswith("6") else "SZ")+code
            raw=load(minutes,state,"minutes",symbol)
            metrics=validate_stock(panel.loc[code],market,raw,first,last,code)
            row=dict(code=code,start=first,end=last,sample=kind,**metrics)
            tmp=path.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(contract=contract,row=row)),encoding="utf8")
            tmp.replace(path)
            del raw
        records.append(row)
        print(first,code,row["missing_years"],round(row["sharpe"],3),round(row["matched"],3),flush=True)
    report.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(records).to_csv(report/"neural_validation.csv",index=False,float_format="%.8f")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--minutes",type=Path,default=MINUTES)
    p.add_argument("--report",type=Path,default=REPORT)
    args=p.parse_args()
    run(args.root,args.minutes,args.report)
