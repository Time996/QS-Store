"""Post-hoc shrinkage diagnostic. Only strictly matured labels can affect forecast mixing."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import FIRST, MINUTES, PRIMARY, REPORT, ROOT
from .comparison import policies, reference, replay
from .distribution import HORIZONS, WIDTH, MODELS, check, inventory, ordinal, target_frame
from .distribution_review import diagnostics, read
from .dual_train import prepare
from .execution import tradable
from .train import YEARS


def shrink(base, pred, labels, length=756, minimum=126):
    """Non-negative RPS-optimal mixing, with 63 pseudo-days of zero predictive improvement."""
    check(base)
    check(pred)
    if (base.shape != pred.shape or pred.shape[:2] != labels.shape
            or not (0 < minimum <= length)):
        raise ValueError("Incompatible calibration input")
    valid = np.isfinite(labels)
    observed = np.eye(WIDTH)[ordinal(np.where(valid,labels,0))]
    err = (observed - base).cumsum(-1)[...,:-1]
    addition = (pred - base).cumsum(-1)[...,:-1]
    num = (err * addition).sum(-1)
    den = np.square(addition).sum(-1)
    alpha = np.zeros_like(num)
    for j,h in enumerate(HORIZONS):
        v = pd.DataFrame(dict(num=num[:,j],den=den[:,j],n=1.)).where(pd.Series(valid[:,j]),axis=0)
        # On day t the label for t-h ends at 10:06, six minutes after the observation.
        totals = v.shift(h+1).rolling(length,min_periods=minimum).sum()
        ratio = totals.num / (totals.den * (1 + 63 / totals.n)).replace(0,np.nan)
        alpha[:,j] = ratio.clip(0,1).fillna(0.)
    pdf = base + alpha[:,:,None] * (pred - base)
    check(pdf)
    return pdf, alpha


def review(root,minutes,report):
    torch.set_num_threads(1)
    meta,d,_,raw,grid = prepare(root,minutes,PRIMARY)
    del raw
    dates = d.index[d.index.year>=min(YEARS)]
    forecast = read(root,meta,d)
    _,labels = target_frame(d)
    z = pd.DataFrame(labels,index=d.index).where(tradable(d),axis=0).reindex(dates).to_numpy()
    mixed, rows = {"base":forecast["base"]},[]
    for name in MODELS:
        mixed[name], alpha = shrink(forecast["base"],forecast[name],z)
        for j,h in enumerate(HORIZONS):
            x = alpha[dates>=FIRST,j]
            rows.append(dict(model=name,horizon=h,average=x.mean(),unused=(x==0).mean(),maximum=x.max()))
    report.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(rows).to_csv(report/"shrink_usage.csv",index=False,float_format="%.8f")
    diag = diagnostics(mixed,dates,d)
    diag.to_csv(report/"shrink_forecasts.csv",float_format="%.8f",index=False)
    votes = {"robust":reference(root,meta,dates)}
    for key,v in mixed.items():
        votes[key] = inventory(torch.as_tensor(v,dtype=torch.float64))[0].numpy()
    targets = policies(pd.DataFrame(votes,index=dates),d)
    pairs = [(key+suffix,ref+suffix) for key in MODELS for ref in ("base","robust") for suffix in ("","_trim")]
    replay(d,grid,targets,pairs,root,report,"shrink")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--minutes",type=Path,default=MINUTES)
    parser.add_argument("--report",type=Path,default=REPORT)
    args = parser.parse_args()
    review(args.root,args.minutes,args.report)
