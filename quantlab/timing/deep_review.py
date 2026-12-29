"""Same portfolio contract for the annual neural ablations and a delayed-loss router."""

from __future__ import annotations

import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd

from ..research_review import stationary
from ..signal_quality import sharpe
from . import ROOT, REPORT, PRIMARY, FIRST
from .deep_policy import SEEDS, VARIANTS
from .evaluate import evaluate, read_data
from .execution import Ledger, tradable
from .features import outcomes, risk_scale, rolling_style
from .train import YEARS, spec


def delayed_router(forecasts, actual, horizon=5):
    """At t=10:00, the latest eligible 10:06 price belongs to t-1."""
    loss = forecasts.sub(actual,axis=0).abs()
    realized = loss.rank(axis=1,pct=True).shift(horizon+1)
    state = realized.ewm(halflife=42,min_periods=20,adjust=False).mean().fillna(.5)
    preference = np.exp(-3*state)
    return preference.div(preference.sum(axis=1),axis=0)


def read_predictions(folder, dates):
    by_seed, averages, gates = {},{},[]
    for model in VARIANTS:
        trials=[]
        for seed in SEEDS:
            x=pd.concat([pd.read_parquet(folder/f"{year}_{model}_{seed}.parquet") for year in YEARS])
            if not x.index.equals(dates) or not x.label_exit.lt(x.index).all() or not np.isfinite(x.weight).all():
                raise ValueError("Annual prediction ledger incomplete or misaligned")
            by_seed[f"{model}_{seed}"] = x.weight
            trials.append(x)
        mean = sum(x[["weight","five","tape","short","week","long"]].astype(float) for x in trials)/len(trials)
        averages[model] = mean
        if model in ("gate","net","robust"):
            gates.append(mean[["tape","short","week","long"]].assign(model=model))
    return pd.DataFrame(by_seed), averages, pd.concat(gates)


def contrasts(paths, reps=1999):
    """Paired block bootstrap difference and familywise lower bound versus the same-clock baseline."""
    frame = paths.pivot(columns="model",values="ret")
    if frame.isna().any().any():
        raise ValueError("Unpaired returns")
    ix = stationary(len(frame),20,repetitions=reps)
    ref = frame.legacy.to_numpy()
    centers, deltas = {},{}
    base_boot = sharpe(ref[ix])
    for name in frame:
        if name=="legacy":
            continue
        r = frame[name].to_numpy()
        centers[name]=float(sharpe(r)-sharpe(ref))
        deltas[name]=sharpe(r[ix])-base_boot
    offsets = pd.DataFrame(deltas)-pd.Series(centers)
    critical=float(np.quantile(offsets.abs().max(axis=1),.95))
    return pd.DataFrame([dict(model=k,improvement=x,lower=x-critical,upper=x+critical,
                              adjusted_p=(1+(offsets.abs().max(axis=1)>=abs(x)).sum())/(reps+1))
                         for k,x in centers.items()])


def review(root, report, code=PRIMARY):
    meta,panel,market=read_data(root)
    d=panel.loc[code]
    folder=root/"neural"/code
    if json.loads((folder/"training.json").read_text(encoding="utf8"))!=spec(meta,code):
        raise ValueError("Training contract changed")
    dates=d.index[d.index.year>=min(YEARS)]
    seeds, forecasts, gates = read_predictions(folder,dates)
    policy=pd.DataFrame({k:v.weight for k,v in forecasts.items()})
    five=pd.DataFrame({k:v.five for k,v in forecasts.items()})
    y=outcomes(d)
    actual=(y[5]/np.sqrt(5)/risk_scale(d)).clip(-3,3).reindex(dates)
    routing=delayed_router(five,actual)
    policy["mix"]=policy.mean(axis=1)
    policy["router"]=(policy[list(VARIANTS)]*routing).sum(axis=1)
    targets=policy.ewm(span=5,adjust=False).mean().where(tradable(d).reindex(dates))
    from .models import legacy
    targets["legacy"]=legacy(d).reindex(dates)
    style=rolling_style((d.factor*d.close).ffill().pct_change(fill_method=None),market).shift()
    result,parts,paths=evaluate(code,d,FIRST,targets,style,y[5],True,tuple(targets.columns))
    report.mkdir(parents=True,exist_ok=True)
    paths=pd.concat(paths)
    paths.to_parquet(folder/"paths.parquet")
    (pd.concat([targets.add_prefix("target_"),routing.add_prefix("route_")],axis=1)).to_parquet(folder/"policy.parquet")
    contrasts(paths).to_csv(report/"neural_paired.csv",index=False,float_format="%.8f")
    pd.DataFrame(parts).to_csv(report/"neural_periods.csv",index=False,float_format="%.8f")
    results=pd.DataFrame(result)
    results.to_csv(report/"neural.csv",index=False,float_format="%.8f")
    ledger=Ledger(code,d,FIRST)
    diagnostic=[]
    for k,weight in seeds.ewm(span=5,adjust=False).mean().items():
        path=ledger.run(weight)
        arch,seed=k.split("_")
        diagnostic.append(dict(model=arch,seed=seed,sharpe=float(sharpe(path.ret)),exposure=path.exposure.mean()))
    pd.DataFrame(diagnostic).to_csv(report/"neural_seeds.csv",index=False,float_format="%.8f")
    gate=gates.loc[gates.index>=FIRST].copy()
    gate["state"]=np.where(style.drift.reindex(gate.index)>style.drift_trigger.reindex(gate.index),"high","normal")
    gate.groupby(["model","state"]).mean().to_csv(report/"neural_gates.csv",float_format="%.8f")
    print(results.loc[results.scenario.eq("base"),["model","sharpe","drawdown","matched","lo","hi","exposure","fills"]].round(3).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--report",type=Path,default=REPORT)
    p.add_argument("--code",default=PRIMARY)
    args=p.parse_args()
    review(args.root,args.report,args.code)
