"""Purged monthly refits. Each specialist is trained on this security's prior outcomes."""

import numpy as np
import pandas as pd

from ..daily_walk import forecasts
from .features import features, outcomes, risk_scale
from .execution import tradable

HORIZONS = (1,5,20)
BLEND = (.20,.50,.30)


def regress(x, y, ii, half, penalty):
    n = len(ii)
    if n < 360:
        return None
    df = x[ii]
    w = np.exp2((ii-ii[-1])/half)
    w = w/w.sum()
    finite = np.isfinite(df)
    z = np.where(finite,df,0.)
    denom = (w @ finite).clip(1e-8)
    center = (w @ z)/denom
    scale = np.sqrt((w@np.where(finite,(z-center)**2,0.))/denom)
    scale[(scale < 1e-8) | (denom < .75)] = np.inf
    z = np.where(finite, (z-center)/scale, 0.).clip(-3,3)
    penalty = penalty*np.eye(z.shape[1])
    beta = np.linalg.solve((z.T*w)@z+penalty,(z.T*w)@(y[ii]-w@y[ii]))
    return center,scale,beta


def predict(x, fit):
    center,scale,beta = fit
    z = np.where(np.isfinite(x), (x-center)/scale, 0.).clip(-3,3)
    return z@beta


def walk(x, d, y, start="2017-01-01"):
    """No label ending on the refit date may participate, even at the shortest horizon."""
    full = pd.concat(x,axis=1).to_numpy(dtype=float)
    slow = x[0].to_numpy(dtype=float)
    morning = np.c_[slow,x[1].to_numpy(dtype=float)]
    clocks = d.index.to_period("M")
    ok = (tradable(d)&d.is_st.eq(False)&x[0].notna().mean(axis=1).gt(.90)).to_numpy(dtype=bool)
    sig = risk_scale(d).to_numpy()
    out = {k:np.full(len(d),np.nan) for k in ("daily","morning","long","short")}
    for period in clocks[d.index >= start].unique():
        test = np.flatnonzero(clocks==period)
        for key, mat, half, penalty in [
            ("daily",slow,756,.55), ("morning",morning,756,.75),
            ("long",full,756,1.), ("short",full,168,2.),
        ]:
            scores = []
            for h in HORIZONS:
                target = (y[h].to_numpy()/sig/np.sqrt(h)).clip(-3,3)
                ix = np.flatnonzero((np.arange(len(d))+h < test[0]) & ok & np.isfinite(target))
                fit = regress(mat,target,ix,half,penalty)
                if fit is None:
                    break
                scores.append(predict(mat[test],fit))
            if len(scores) == len(HORIZONS):
                out[key][test] = np.average(scores,axis=0,weights=BLEND)
    return pd.DataFrame(out,index=d.index).where(ok[:,None].repeat(len(out),axis=1))


def allocate(score, base):
    # Three daily decisions smooth small sign flips. No condition uses the subsequent fill.
    direction = np.tanh(score.ewm(span=3,adjust=False).mean()/.15)
    return (base*(1+.90*direction)).clip(.0,.95).where(score.notna())


def legacy(d):
    day = d.assign(px=d.close*d.factor)
    score = forecasts(day).shift()
    sample = (d.index >= "2020-01-01")
    rule = .5+.3*np.sign(score).where(score.abs()>=.10,0.)
    # Previous close signal, first actionable 10:00 session next day; refresh every fifth session.
    old = pd.Series(np.nan,index=d.index)
    idx = np.flatnonzero(sample)[1::5]
    old.iloc[idx] = rule.iloc[idx]
    return old


def model(d, market, start="2017-01-01", use_legacy=True):
    x, style = features(d,market)
    y = outcomes(d)
    signals = walk(x,d,y,start)
    sig = risk_scale(d)
    speed = .2+.6*style.drift_rank
    signals["adaptive"] = (1-speed)*signals["long"] + speed*signals["short"]
    targets = pd.DataFrame(index=d.index)
    targets["half"] = .50
    if use_legacy:
        targets["legacy"] = legacy(d)
    targets["risk"] = (.20/(np.sqrt(252)*sig)).clip(.18,.60)
    for key in ("daily","morning","long","adaptive"):
        targets[key] = allocate(signals[key],targets.risk)
    return targets, signals, style, y
