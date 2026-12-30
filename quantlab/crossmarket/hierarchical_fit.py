"""Time-isolated multi-task training, fold receipts, tensor provenance and conditional outputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from ..intraday.sources import digest
from . import ROOT
from .contextual import prepare
from .forecast import EPOCHS, SEEDS, YEARS, ranked, stratified
from .hierarchy import EXPERTS, HEADS, VARIANTS, forecast, train
from .perception import STEPS
from .ranks import split
from .windows import CAPACITY

TREATMENTS=tuple([("full",s) for s in SEEDS]+[(key,SEEDS[0]) for key in VARIANTS[1:]])
AUXILIARY=("h5","h_excess","h_defensive","h_balance")
PRIMARY=("hierarchy",*AUXILIARY)
REPLICAS=tuple(f"seed{s}" for s in SEEDS)
REDUCED=tuple("h_"+k for k in VARIANTS[1:])
METHODS=(*PRIMARY,*REPLICAS,*REDUCED)
ATTENTION=[f"stride_{s}" for s in STEPS]+[f"expert_{i}" for i in range(EXPERTS)]


def signature(root):
    files=("hierarchical_fit.py","hierarchy.py","contextual.py","forecast.py","ranks.py","perception.py")
    return dict(source={k:digest(Path(__file__).with_name(k)) for k in files},
                tensor=digest(root/"perception.json"),ranks=digest(root/"ranks.json"),
                signals=digest(root/"signals.parquet"),seeds=list(SEEDS),epochs=EPOCHS,
                torch=str(torch.__version__),numpy=str(np.__version__),threads=1)


def treatment(variant,seed):
    if (variant,seed) not in TREATMENTS:
        raise ValueError("Unknown ablation or seed")
    return f"{variant}_{seed}"


def indices(m,keys,year):
    t=keys.t.to_numpy(dtype=int)
    train_mask,test_mask=split(m,t,year)
    sel=np.flatnonzero(train_mask)[stratified(t[train_mask])]
    target=np.flatnonzero(test_mask)
    if not len(target) or not len(sel) or t[sel].max()+20>=t[target].min():
        raise ValueError("Labels not mature")
    receipt=dict(year=int(year),fit_rows=len(sel),test_rows=len(target),fit_clocks=len(np.unique(t[sel])),
                 latest_label=str(m.dates[t[sel].max()+20].date()),first_test=str(m.dates[t[target].min()].date()))
    return sel,target,receipt


def verify(folder,name,source,summary):
    record=json.loads((folder/f"{name}.json").read_text())
    if (record["source"]!=source or record["fold"]!=summary or record["name"]!=name or
            record["sha"]!=digest(folder/f"{name}.npy") or summary["latest_label"]>=summary["first_test"]):
        raise ValueError("Changed experiment or outcome date")
    return record


def run(root,capacity,stage="all"):
    torch.set_num_threads(1)
    m,keys,x,y=prepare(root,capacity)
    source=signature(root)
    print("ready",x.shape,y.shape,flush=True)
    for first in (True,False):
        if (stage=="main" and not first) or (stage=="controls" and first):
            continue
        for year in YEARS:
            folder=root/"hierarchy"/str(year)
            folder.mkdir(exist_ok=True,parents=True)
            sel,test,summary=indices(m,keys,year)
            clock=keys.t.to_numpy()[sel]
            sample,labels,unseen=x[sel],y[sel],x[test]
            for variant,seed in TREATMENTS:
                if (variant=="full")!=first:
                    continue
                name=treatment(variant,seed)
                if (folder/f"{name}.json").is_file():
                    verify(folder,name,source,summary)
                    continue
                started=time.monotonic()
                model=train(sample,labels,clock,seed,variant)
                result=forecast(model,unseen,variant)
                keep=result[:,:len(HEADS)] if first else result[:,int(variant!="single"):int(variant!="single")+1]
                cols=result[:,-len(ATTENTION):]
                p=folder/f"{name}.npy"
                np.save(p,keep,allow_pickle=False)
                record=dict(name=name,sha=digest(p),source=source,fold=summary,
                            gate=dict(zip(ATTENTION,cols.mean(axis=0,dtype=float).tolist())),
                            gate_std=dict(zip(ATTENTION,cols.std(axis=0,dtype=float).tolist())))
                tmp=folder/f"{name}.tmp"
                tmp.write_text(json.dumps(record,sort_keys=True)+"\n")
                tmp.replace(folder/f"{name}.json")
                print(year,name,len(sel),len(test),f"{time.monotonic()-started:.2f}s",flush=True)
            del sample,labels,unseen


def read(root,m,keys,main_only=False):
    source=signature(root)
    frames,diagnostics=[],[]
    for year in YEARS:
        folder=root/"hierarchy"/str(year)
        _,test,summary=indices(m,keys,year)
        block=keys.iloc[test].copy()
        t=block.t.to_numpy()
        raw,extra=[],{}
        for variant,seed in TREATMENTS:
            if main_only and variant!="full":
                continue
            name=treatment(variant,seed)
            record=verify(folder,name,source,summary)
            a=np.load(folder/f"{name}.npy",allow_pickle=False)
            if a.shape!=(len(test),len(HEADS) if variant=="full" else 1) or not np.isfinite(a).all():
                raise ValueError("Unknown network output")
            diagnostics.append(dict(model=name,**summary,**record["gate"],
                                    **{"sd_"+k:v for k,v in record["gate_std"].items()}))
            if variant=="full":
                raw.append(a)
                extra[f"seed{seed}"]=a[:,1]
            else:
                extra["h_"+variant]=a[:,0]
        x=np.mean(raw,axis=0)
        # A high tail event probability is an adverse prediction. Risk-adjusted score uses
        # contemporaneous ranks, so its scale is unaffected by changes in the baseline rate.
        rank5,rank20,rel,defense=ranked(t,np.column_stack((x[:,:3],-x[:,3]))).T
        blend=ranked(t,(.5*rank20+.3*rel+.2*defense)[:,None])[:,0]
        block[list(PRIMARY)]=np.column_stack([rank20,rank5,rel,defense,blend])
        block[list(extra)]=ranked(t,np.column_stack(list(extra.values())))
        for i,head in enumerate(HEADS):
            block["estimate_"+head]=x[:,i]
        frames.append(block)
    return pd.concat(frames,ignore_index=True),pd.DataFrame(diagnostics)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--capacity",type=Path,default=CAPACITY)
    p.add_argument("--stage",choices=("all","main","controls"),default="all")
    a=p.parse_args()
    run(a.root,a.capacity,a.stage)
