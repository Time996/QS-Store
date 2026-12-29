"""Stress one fixed reducing rule across stocks, adjacent thresholds and risk sizes."""

from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
import torch

from ..intraday.ingest import read_state
from ..intraday.sources import digest
from ..intraday.store import load
from ..research_review import stationary
from ..signal_quality import sharpe
from . import FIRST, MINUTES, PRIMARY, REPORT, ROOT
from . import deep_validate
from .dual_clock import DualBook, aligned
from .dual_review import match, statistics
from .evaluate import read_data
from .execution import tradable
from .risk_budget import threshold_signal
from .train import spec


def actionable(votes, d):
    """Keep raw prediction caches. An unusable 10:00 cannot switch the retained state."""
    if not votes.index.equals(d.index):
        raise ValueError("Prediction calendar mismatch")
    return votes.where(tradable(d))


def empirical(book, target, original):
    path=book.run(target,np.nan)
    control=match(book,path,(target,np.nan),1.)
    stats=statistics(path,control)
    stats["early"]=float(sharpe(original.ret))
    stats["increment"]=stats["sharpe"]-stats["early"]
    stats["recent"]=float(sharpe(path.ret[path.index.year>=2025])) if path.index.year.max()>=2025 else np.nan
    stats["excluding_2024"]=float(sharpe(path.ret[path.index.year!=2024])) if np.any(path.index.year!=2024) else np.nan
    return stats


def check_primary(panel,root,grid,report):
    d=panel.loc[PRIMARY]
    w=pd.read_parquet(root/"neural"/PRIMARY/"policy.parquet").target_robust
    book=DualBook(PRIMARY,d,grid,FIRST,minutes=10)
    early=book.run(w,np.nan)
    records=[]
    for low in (.30,.35,.40):
        for high in (.45,.50,.55):
            signal=threshold_signal(w,low,high)
            for fraction in ((1.,.75,.60,.5) if (low,high)==(.35,.50) else (1.,)):
                row=empirical(book,signal*fraction,early)
                records.append(dict(reduce_at=low,reenter_at=high,fraction=fraction,**row))
    pd.DataFrame(records).to_csv(report/"trim_thresholds.csv",index=False,float_format="%.8f")
    route=threshold_signal(w)
    stress=[]
    all_paths=[]
    ix=stationary(len(book.index),20,1999)
    for size in (1.,.6):
        for label,slices,cost,delay in [("ten",10,1.,6),("double",10,2.,6),("delay",10,1.,16),("one",1,1.,6)]:
            b=DualBook(PRIMARY,d,grid,FIRST,minutes=slices,delay=delay)
            target=route*size
            p=b.run(target,np.nan,cost)
            ref=match(b,p,(target,np.nan),cost)
            row=statistics(p,ref,ix)
            stress.append(dict(fraction=size,scenario=label,**row))
            if label=="ten":
                all_paths.append(p.assign(fraction=size,matched_ret=ref.ret))
    pd.DataFrame(stress).to_csv(report/"trim_stress.csv",index=False,float_format="%.8f")
    pd.concat(all_paths).to_parquet(root/"trim_paths.parquet")


def run(root, minutes, report, only_primary=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    meta,panel,market=read_data(root)
    state,_=read_state(minutes)
    state["shards"]={k:state["shards"][k] for k in meta["files"]}
    for k,v in meta["files"].items():
        if digest(minutes/"minutes"/(k+".parquet"))!=v:
            raise ValueError("Changed source files")
    dest=root/"trim"
    dest.mkdir(exist_ok=True)
    report.mkdir(parents=True,exist_ok=True)
    g=aligned(load(minutes,state,"minutes","SZ"+PRIMARY),market.index)
    check_primary(panel,root,g,report)
    del g
    if only_primary:
        return
    rows=[]
    for code,first,last,kind in deep_validate.variants(meta):
        symbol=("SH" if code.startswith("6") else "SZ")+code
        raw=load(minutes,state,"minutes",symbol)
        d=panel.loc[code].loc[:last]
        stamp={**spec(meta,code),"source":digest(Path(deep_validate.__file__)),"first":first,"last":last}
        key=f"{code}_{first[:4]}"
        file=dest/(key+".parquet")
        log=dest/(key+".json")
        if file.exists() and log.exists():
            info=json.loads(log.read_text(encoding="utf8"))
            if info["stamp"]!=stamp or info["sha"]!=digest(file):
                raise ValueError("Incompatible validation cache")
            votes=pd.read_parquet(file).weight
            missing=info["missing"]
        else:
            votes,missing=deep_validate.walk_policy(d,market,raw,first,last)
            votes.rename("weight").to_frame().to_parquet(file)
            log.write_text(json.dumps(dict(stamp=stamp,sha=digest(file),missing=missing)),encoding="utf8")
        votes=actionable(votes,d)
        b=DualBook(code,d,aligned(raw,d.index),first,minutes=10)
        early=b.run(votes.fillna(0),np.nan)
        gate=threshold_signal(votes)
        for fraction in (1.,.60):
            row=empirical(b,(gate*fraction).fillna(0),early)
            rows.append(dict(code=code,sample=kind,start=first,end=last,missing_years="|".join(map(str,missing)),
                             fraction=fraction,**row))
        print(key,round(rows[-2]["sharpe"],3),round(row["sharpe"],3),flush=True)
        del raw,b
    pd.DataFrame(rows).to_csv(report/"trim_validation.csv",index=False,float_format="%.8f")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--minutes",type=Path,default=MINUTES)
    p.add_argument("--report",type=Path,default=REPORT)
    p.add_argument("--only-primary",action="store_true")
    args=p.parse_args()
    run(args.root,args.minutes,args.report,args.only_primary)
