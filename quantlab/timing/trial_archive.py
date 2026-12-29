"""Collect complete ledgers from this research series and reconstruct the omitted parameter runs."""

from __future__ import annotations

from pathlib import Path
import argparse
import re

import numpy as np
import pandas as pd

from ..signal_quality import sharpe
from . import FIRST, MINUTES, PRIMARY, REPORT, ROOT
from .deep_review import read_predictions
from .drift_review import alternatives
from .dual_clock import DualBook
from .dual_train import prepare
from .evaluate import drawdown
from .execution import Ledger
from .reversal_stress import response, starts
from .risk_budget import threshold_signal
from .train import YEARS

BASE = "risk/trim"
EARLY = "risk/early"
HALF = "dual/ten/half"


class Archive:
    def __init__(self, dates):
        if not dates.is_unique or not dates.is_monotonic_increasing:
            raise ValueError("Expected chronological trading days")
        self.dates = dates
        self.paths = {}
        self.register = []

    def add(self, name, ledger):
        if name in {x["trial"] for x in self.register} or not ledger.index.equals(self.dates):
            raise ValueError(f"Duplicate trial or incomplete calendar {name}")
        if not np.isfinite(ledger[["ret","nav","fee","exposure"]].to_numpy()).all():
            raise ValueError("Missing daily accounting data")
        r = ledger.ret.to_numpy(dtype=float)
        if ((r<=-1).any() or ledger.fee.lt(0).any() or not ledger.exposure.between(-1e-10,1+1e-10).all()
                or not np.allclose((1+r).cumprod(),ledger.nav,rtol=1e-10,atol=1e-10)):
            raise ValueError(f"Invalid cash and stock path {name}")
        same = next((k for k,v in self.paths.items() if np.max(np.abs(v-r))<=1e-12),None)
        if same is None:
            self.paths[name] = r
        self.register.append(dict(trial=name,canonical=same or name,unique=same is None,days=len(r),
                                  sharpe=float(sharpe(r)),net=ledger.nav.iloc[-1]-1.,drawdown=drawdown(r),
                                  exposure=ledger.exposure.mean(),fee=ledger.fee.sum()))

    def load(self, prefix, path, scenarios=None, key="model"):
        f = pd.read_parquet(path)
        if "date" in f.columns:
            f = f.set_index("date")
        if scenarios is None:
            if "scenario" in f.columns and f.scenario.nunique()!=1:
                raise ValueError("Choose an explicit execution scenario")
            for name,path in f.groupby(key,sort=True):
                self.add(f"{prefix}/{name}",path)
        else:
            for scenario in scenarios:
                selected = f.loc[f.scenario.eq(scenario)]
                if selected.empty:
                    raise ValueError(f"Missing {prefix} {scenario}")
                for name,path in selected.groupby(key,sort=True):
                    self.add(f"{prefix}/{scenario}/{name}",path)

    def publish(self, root, report, stem):
        returns = pd.DataFrame(self.paths,index=self.dates)
        register = pd.DataFrame(self.register)
        for name in (BASE,EARLY,HALF):
            if name not in returns:
                raise ValueError("Missing reference path")
        if not stem.isidentifier():
            raise ValueError("Invalid research identifier")
        report.mkdir(exist_ok=True,parents=True)
        returns.to_parquet(root/(stem+"_trials.parquet"))
        register.to_csv(report/(stem+"_register.csv"),index=False,float_format="%.10f")
        print("submitted",len(register),"distinct",len(returns.columns),"days",len(returns),flush=True)
        print(register.loc[register.unique].nlargest(6,"sharpe")[["trial","sharpe","drawdown"]].to_string(index=False))


def reconstruct(a, root, d, grid):
    book = DualBook(PRIMARY,d,grid,FIRST,minutes=10)
    weights = pd.read_parquet(root/"neural"/PRIMARY/"policy.parquet").target_robust
    for low in (.30,.35,.40):
        for high in (.45,.50,.55):
            gate = threshold_signal(weights,low,high)
            for size in ((1.,.75,.6,.5) if (low,high)==(.35,.50) else (1.,)):
                a.add(f"threshold/{low}/{high}/{size}",book.run(gate*size,np.nan))
    gate = threshold_signal(weights)
    for window in (20,55,110):
        first = starts(d,window)
        for n in (1,5,10):
            for size in ((1.,.6,.5) if window==55 and n==5 else (1.,)):
                target = response(gate,first,n,size)
                a.add(f"failure/{window}/{n}/{size}",book.run(target,np.nan))
    one = Ledger(PRIMARY,d,FIRST)
    scores = pd.read_parquet(root/"predictions"/"002130_2020.parquet")
    for name,target in alternatives(scores).items():
        a.add(f"drift/{name}",one.run(target))
    dates = d.index[d.index.year>=min(YEARS)]
    seeds,_,_ = read_predictions(root/"neural"/PRIMARY,dates)
    for name,target in seeds.ewm(span=5,adjust=False).mean().items():
        a.add(f"seed/{name}",one.run(target))


def archive(root,minutes,report,stem="history",extras=()):
    _,d,_,raw,grid = prepare(root,minutes,PRIMARY)
    del raw
    a = Archive(d.loc[FIRST:].index)
    a.load("risk",root/"risk_paths.parquet")
    a.load("dual",root/"dual"/PRIMARY/"paths.parquet",("ten","one"))
    a.load("linear",root/"paths.parquet")
    a.load("neural",root/"neural"/PRIMARY/"paths.parquet")
    a.load("trim",root/"trim_paths.parquet",key="fraction")
    for prefix in ("distribution","shrink","context","trend","reversal"):
        a.load(prefix,root/(prefix+"_paths.parquet"))
    a.load("prints",root/"print_paths.parquet",("vendor","vwap","strict"))
    reconstruct(a,root,d,grid)
    for prefix in extras:
        if not re.fullmatch(r"[a-z][a-z0-9_]*",prefix):
            raise ValueError("Unexpected extra ledger name")
        a.load(prefix,root/(prefix+"_paths.parquet"))
    a.publish(root,report,stem)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--minutes",type=Path,default=MINUTES)
    p.add_argument("--report",type=Path,default=REPORT)
    p.add_argument("--stem",default="history")
    p.add_argument("--extra",action="append",default=[])
    args=p.parse_args()
    archive(args.root,args.minutes,args.report,args.stem,args.extra)
