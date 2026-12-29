"""Familywise Sharpe diagnostics and the Hansen SPA test for mean utility differentials."""

from __future__ import annotations

from pathlib import Path
import argparse

import numpy as np
import pandas as pd

from ..research_review import stationary
from ..signal_quality import RF, sharpe
from . import FIRST, REPORT, ROOT
from .evaluate import read_data
from .trial_archive import BASE, EARLY, HALF

REFERENCES = (BASE, EARLY, HALF)
BLOCKS = (5,20,63)


def probabilities(sample, statistic):
    return (1+np.count_nonzero(sample>=statistic))/(1+len(sample))


def frequencies(ix,n):
    """One vector of draw counts per bootstrap sample, shared by every strategy."""
    if ix.ndim!=2 or ix.shape[1]!=n or ix.min()<0 or ix.max()>=n:
        raise ValueError("Invalid resampling calendar")
    return np.asarray([np.bincount(row,minlength=n) for row in ix],dtype=float)/n


def resample(returns, rates):
    n = len(returns)
    means = rates @ returns
    second = rates @ (returns**2)
    var = (second-means**2)*n/(n-1)
    if not np.isfinite(var).all() or np.any(var<=1.e-24):
        raise ValueError("Degenerate resampled path")
    return means,second,(means-RF)*np.sqrt(252./var)


def long_run_variance(x,block):
    """Stationary bootstrap kernel and circular sample autocovariances, computed by FFT."""
    n = len(x)
    if x.ndim!=2 or not 1<=block<=n or not np.isfinite(x).all():
        raise ValueError("Invalid loss differential")
    centered = x-x.mean(0)
    freq = np.fft.rfft(centered,axis=0)
    cov = np.fft.irfft(freq.real**2+freq.imag**2,n=n,axis=0)/n
    lag = np.arange(n)
    rho = 1.-1./block
    kernel = (1.-lag/n)*rho**lag+(lag/n)*rho**(n-lag)
    result = kernel @ cov
    if np.any(result<=1.e-24):
        raise ValueError("Zero long-run variance. Remove identical paths before evaluating.")
    return result


def spa(differential, bootstrap_means, block):
    """Null: no candidate has better expected utility. Positive values favor the candidate."""
    n,k = differential.shape
    if n<10 or not k or bootstrap_means.shape[1]!=k or not np.isfinite(bootstrap_means).all():
        raise ValueError("Unpaired or short sample")
    mean = differential.mean(0)
    se = np.sqrt(long_run_variance(differential,block)/n)
    t = mean/se
    # Under the consistent null, very poor alternatives retain their negative mean.
    centers = {"lower":np.maximum(mean,0.),
               "consistent":np.where(t>=-np.sqrt(2*np.log(np.log(n))),mean,0.),
               "upper":mean}
    positive_max = max(0.,float(t.max()))
    row = dict(candidates=k,statistic=positive_max,best_daily_difference_bp=mean.max()*10000)
    for key,center in centers.items():
        null = np.maximum(0.,((bootstrap_means-center)/se).max(axis=1))
        row["spa_"+key] = probabilities(null,positive_max)
    centered = (bootstrap_means-mean).max(axis=1)
    row["white_rc"] = probabilities(np.maximum(centered,0.), max(0.,float(mean.max())))
    return row


def family(names,center,boot,ref):
    """Simultaneous inference for a nonlinear Sharpe functional, separate from SPA."""
    if len(names)!=len(center) or boot.shape[1]!=len(names) or ref not in names:
        raise ValueError("Wrong benchmark")
    reference = names.index(ref)
    keep = np.arange(len(names))!=reference
    deltas = center[keep]-center[reference]
    diffs = boot[:,keep]-boot[:,reference:reference+1]
    errors = diffs-deltas
    extremes = errors.max(axis=1)
    simultaneous = np.quantile(np.abs(errors).max(axis=1),.95)
    lo,hi = np.quantile(diffs,[.025,.975],axis=0)
    active = np.array(names)[keep]
    return pd.DataFrame([dict(control=ref,trial=active[i],delta=x,point_low=lo[i],point_high=hi[i],
                              family_low=x-simultaneous,family_high=x+simultaneous,
                              unadjusted=probabilities(errors[:,i],x),family_p=probabilities(extremes,x))
                         for i,x in enumerate(deltas)])


def analyze(frame,block,reps=4999,benchmarks=REFERENCES):
    if (not frame.columns.is_unique or not frame.index.is_unique or not frame.index.is_monotonic_increasing
            or len(frame)<max(block,10) or not np.isfinite(frame.to_numpy()).all()):
        raise ValueError("Need complete daily ledgers")
    names = frame.columns.tolist()
    y = frame.to_numpy(dtype=float)
    rates = frequencies(stationary(len(frame),block,reps),len(frame))
    avg, sq, scores = resample(y,rates)
    center = sharpe(y.T)
    inference = []
    tests = []
    for ref in benchmarks:
        inference.append(family(names,center,scores,ref).assign(block=block))
        j = names.index(ref)
        keep = np.arange(len(names))!=j
        for risk in (0.,5.):
            utility = y-.5*risk*y**2
            uboot = avg-.5*risk*sq
            diff = utility[:,keep]-utility[:,j:j+1]
            draws = uboot[:,keep]-uboot[:,j:j+1]
            tests.append(dict(control=ref,risk_aversion=risk,days=len(y),block=block,reps=reps,
                              **spa(diff,draws,block)))
    return pd.concat(inference,ignore_index=True),pd.DataFrame(tests)


def run(root,report,stem="history",reps=4999):
    if not stem.isidentifier():
        raise ValueError("Invalid report prefix")
    _,_,market = read_data(root)
    paths = pd.read_parquet(root/(stem+"_trials.parquet"))
    log = pd.read_csv(report/(stem+"_register.csv"))
    declared = log.loc[log.unique].set_index("trial").sharpe
    if (not paths.index.equals(market.loc[FIRST:].index) or not paths.columns.equals(declared.index)
            or not np.allclose(declared,sharpe(paths.to_numpy().T),rtol=0,atol=1e-9)):
        raise ValueError("Trial catalog or reported returns changed")
    rows,tests = [],[]
    for block in BLOCKS:
        estimates,diagnostics = analyze(paths,block,reps)
        rows.append(estimates)
        tests.append(diagnostics)
        print(block,"sessions; families",len(paths.columns)-1,flush=True)
    bounds = pd.concat(rows)
    utility = pd.concat(tests)
    bounds.to_csv(report/(stem+"_selection.csv"),index=False,float_format="%.8f")
    utility.to_csv(report/(stem+"_spa.csv"),index=False,float_format="%.8f")
    name = declared.idxmax()
    print(bounds.loc[bounds.trial==name].to_string(index=False))
    print(utility.loc[utility.block==20].to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--report",type=Path,default=REPORT)
    p.add_argument("--stem",default="history")
    p.add_argument("--reps",type=int,default=4999)
    args=p.parse_args()
    run(args.root,args.report,args.stem,args.reps)
