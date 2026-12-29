"""Single-security multiscale input windows. No target, clock or ticker mixing."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..intraday.ingest import read_state
from ..intraday.store import load
from ..intraday.sources import digest
from .features import features, risk_scale


def past_z(frame, n=252):
    stats = frame.rolling(n, min_periods=60)
    return ((frame-stats.mean().shift())/stats.std().shift().replace(0,np.nan)).clip(-4,4)


def clock_tape(t, dates):
    """30 local minutes, with no 09:30 observation or prices after the signal."""
    t = t[t.minute.between(571,600)].copy()
    t["date"] = pd.to_datetime(t.date)
    if t.duplicated(["date","minute"]).any():
        raise ValueError("Duplicate minute")
    def grid(k):
        return t.pivot(index="date",columns="minute",values=k).reindex(index=dates,columns=range(571,601)).astype(float)
    o,h,l,c,v = (grid(k) for k in ("open","high","low","close","shares"))
    price_ok = (l>0) & (o>=l) & (o<=h) & (c>=l) & (c<=h)
    previous = c.shift(1,axis=1)
    previous[571] = o[571]
    baseline = v.rolling(20,min_periods=10).median().shift()
    flow = np.log((v+100)/(baseline+100))
    values = [
        (c/previous.where(previous>0)-1)*200,
        (c/o.where(o>0)-1)*200,
        (h/l.where(l>0)-1)*100,
        (c.div(o[571].where(o[571]>0),axis=0)-1)*50,
        flow,
        np.sign(c-o)*(v>0),
    ]
    return np.stack([v.where(price_ok).to_numpy() for v in values],axis=-1)


def window(series, n, width=20):
    """At row t use t-1, t-1-n, ... in chronological order. Never wrap indices."""
    x = np.asarray(series)
    selection = np.arange(len(x))[:,None]-1-n*np.arange(width-1,-1,-1)
    return np.where((selection>=0)[:,:,None], x[selection.clip(min=0)],np.nan)


def history(d,step,width):
    p = (d.close*d.factor).ffill()
    r = p.pct_change(fill_method=None)
    high = (d.high*d.factor).rolling(step).max()
    low = (d.low*d.factor).rolling(step).min()
    vol = r.rolling(60).std().shift().clip(lower=.008)*np.sqrt(step)
    move = (p/p.shift(step)-1)/vol
    volume = d.amount.rolling(step).mean()/d.amount.rolling(60).median().shift().replace(0,np.nan)
    left = (d.down_rv_bps/d.rv_bps.replace(0,np.nan)).rolling(step).mean()
    columns = [move,(high/low-1)/vol,(2*p-high-low)/(high-low).replace(0,np.nan),
               np.log(volume.where(volume>0)),(left-.65)*5,(d.late_bps-d.early_bps).rolling(step).mean()/1000]
    return window(np.stack(columns,axis=1),step,width)


def make_arrays(d, market, minutes):
    parts, style = features(d,market)
    daily,morning,regime = parts
    scale = risk_scale(d)
    inputs = {
        "tape":clock_tape(minutes,d.index),
        "short":history(d,1,20),
        "week":history(d,5,24),
        "long":history(d,21,24),
        "context":past_z(pd.concat([daily,morning],axis=1)).to_numpy(),
        "regime":past_z(regime).to_numpy(),
        "volatility":scale.to_numpy()[:,None],
    }
    return {k:np.nan_to_num(np.clip(x,-5,5),nan=0.).astype("float32") for k,x in inputs.items()},style


def raw_minutes(root, meta, symbol):
    state,_ = read_state(root)
    # Reuse exactly the detail shards used in the v1 experiment.
    if state["policy"]["revision"] != meta["minute_revision"]:
        raise ValueError("Changed minute input revision")
    state["shards"] = {k:state["shards"][k] for k in meta["files"]}
    for k,h in meta["files"].items():
        if digest(root/"minutes"/(k+".parquet"))!=h:
            raise ValueError("Changed minute data")
    return load(root,state,"minutes",symbol)
