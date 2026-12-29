"""Calibration, downside separation and execution-adjusted returns of ordinal models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import FIRST, MINUTES, PRIMARY, REPORT, ROOT
from .comparison import reference, policies, replay
from .distribution import (CUTS, HORIZONS, MODELS, WIDTH, directory, inventory, ordinal, read_output,
                           target_frame)
from .dual_train import prepare
from .execution import tradable
from .train import YEARS


def metrics(pred, realized):
    if not len(realized):
        raise ValueError("No labels")
    bins = ordinal(realized)
    y = np.eye(WIDTH)[bins]
    rps = np.square((pred-y).cumsum(axis=1)[:,:-1]).sum(axis=1)
    loss = -(np.log(pred.clip(min=1e-12))*y).sum(axis=1)
    up = pred[:,CUTS.index(0.)+1:].sum(axis=1)
    left = pred[:,:CUTS.index(-1.)+1].sum(axis=1)
    return dict(n=len(realized),rps=rps.mean(),nll=loss.mean(),
                up_brier=np.square(up-(realized>0)).mean(),up_prob=up.mean(),up_rate=(realized>0).mean(),
                left_brier=np.square(left-(realized<=-1)).mean(),left_prob=left.mean(),left_rate=(realized<=-1).mean())


def diagnostics(predictions, dates, d):
    _, labels = target_frame(d)
    z = pd.DataFrame(labels,index=d.index,columns=HORIZONS).reindex(dates)
    primary = tradable(d).reindex(dates) & (dates>=FIRST)
    rows = []
    for name,p in predictions.items():
        for j,h in enumerate(HORIZONS):
            pred = p[:,j]
            valid = primary & z[h].notna()
            risk = pd.Series(pred[:,:CUTS.index(-1.)+1].sum(1),index=dates)
            hist = risk.rolling(252,min_periods=120)
            masks = {"all":valid, "since_2025":valid & (dates.year>=2025)}
            if name != "base":
                masks["high_tail_risk"] = valid & (risk>hist.quantile(.8).shift())
                masks["low_tail_risk"] = valid & (risk<hist.quantile(.2).shift())
            for period,mask in masks.items():
                if mask.any():
                    rows.append(dict(model=name,period=period,horizon=h,**metrics(pred[mask],z.loc[mask,h].to_numpy())))
    return pd.DataFrame(rows)


def read(root, meta, d):
    folder, record = directory(root,meta)
    if json.loads((folder/"training.json").read_text(encoding="utf8"))!=record:
        raise ValueError("Unexpected prediction contract")
    by_year = [read_output(folder/f"{y}.npz",d.index[d.index.year==y]) for y in YEARS]
    return {k:np.concatenate([t[k] for t in by_year]) for k in (*MODELS,"base")}


def review(root, minutes, report):
    torch.set_num_threads(1)
    meta, d, _, raw, grid = prepare(root,minutes,PRIMARY)
    del raw
    dates = d.index[d.index.year>=min(YEARS)]
    prediction = read(root,meta,d)
    diag = diagnostics(prediction,dates,d)
    report.mkdir(exist_ok=True,parents=True)
    diag.to_csv(report/"distribution_forecasts.csv",float_format="%.8f",index=False)
    votes = {"robust":reference(root,meta,dates)}
    for key in MODELS:
        plain, safe = inventory(torch.as_tensor(prediction[key],dtype=torch.float64))
        votes[key] = plain.numpy()
        votes[key+"_safe"] = safe.numpy()
    targets = policies(pd.DataFrame(votes,index=dates),d)
    pairs = [(name,"robust"+suffix) for suffix in ("","_trim") for key in MODELS
             for name in (key+suffix,key+"_safe"+suffix)]
    pairs.extend((key+"_safe"+suffix,key+suffix) for key in MODELS for suffix in ("","_trim"))
    replay(d,grid,targets,pairs,root,report,"distribution")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--minutes",type=Path,default=MINUTES)
    parser.add_argument("--report",type=Path,default=REPORT)
    args = parser.parse_args()
    review(args.root,args.minutes,args.report)
