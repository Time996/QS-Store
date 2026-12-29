"""Observable breakouts, failures and rebounds. Future paths are used only for scoring."""

from __future__ import annotations

from pathlib import Path
import argparse

import numpy as np
import pandas as pd

from ..research_review import stationary
from . import FIRST, PRIMARY, REPORT, ROOT
from .alerts import disjoint
from .deep_validate import variants
from .evaluate import read_data
from .execution import tradable
from .features import outcomes, rolling_style

DIRECTION = {"breakout":1,"failed_high":-1,"recovery":1,"breakdown":-1}


def classify(d, high_window=55, low_window=20):
    """Compare the prior session and current morning with the range ending two days ago."""
    if not d.index.is_unique or not d.index.is_monotonic_increasing:
        raise ValueError("Invalid calendar")
    if min(high_window,low_window)<1:
        raise ValueError('Need positive lookbacks')
    high,low = d.high*d.factor,d.low*d.factor
    resistance = high.rolling(high_window).max().shift(2)
    support = low.rolling(low_window).min().shift(2)
    top = np.maximum(high.shift(),d.am_high*d.factor)
    bottom = np.minimum(low.shift(),d.am_low*d.factor)
    mark = d.px600*d.factor
    valid = (tradable(d)&d.is_st.eq(False)&resistance.notna()&support.notna()&
             top.notna()&bottom.notna()&mark.notna())
    up,down = (top>resistance).fillna(False),(bottom<support).fillna(False)
    labels = pd.Series("inside",index=d.index,dtype="string")
    labels[up] = "failed_high"
    labels[up & (mark>resistance)] = "breakout"
    labels[down] = "recovery"
    labels[down & (mark<support)] = "breakdown"
    labels[up&down] = "both"
    return labels.where(valid)


def bounds(net, event, eligible, ix):
    """Use a shared calendar sample for both event and unconditional mean return."""
    def average(mask):
        n = mask.to_numpy()[ix].sum(axis=1)
        total = net.where(mask,0.).to_numpy()[ix].sum(axis=1)
        return total/np.where(n>0,n,np.nan)
    diff = average(event)-average(eligible)
    finite = diff[np.isfinite(diff)]
    return np.quantile(finite,[.025,.975]) if len(finite) else (np.nan,np.nan)


def study(d, first, last, group, code, market=None):
    d = d.loc[:last]
    phase = classify(d)
    # First changes are computed before slicing, so the first evaluation date cannot fake a trigger.
    new = phase.isin(DIRECTION) & phase.ne(phase.shift().fillna("missing"))
    phase = phase.loc[first:]
    fresh = new.reindex(phase.index)
    path = outcomes(d,(1,2,3,4,5)).loc[first:]
    valid = phase.notna() & path.notna().all(axis=1)
    allowed = {"all":valid}
    samples = {"session":phase.isin(DIRECTION), "event":fresh, "disjoint":disjoint(fresh,5)}
    if market is not None:
        drift = rolling_style((d.factor*d.close).ffill().pct_change(fill_method=None),market.reindex(d.index)).shift()
        high = (drift.drift>drift.drift_trigger).reindex(phase.index)
        known = drift.drift_trigger.notna().reindex(phase.index)
        allowed.update(since_2025=valid&(phase.index.year>=2025),
                       ex_2024=valid&phase.index.to_series().dt.year.ne(2024)
                                &phase.index.to_series().shift(-5).dt.year.ne(2024),
                       high_drift=valid&known&high,normal=valid&known&~high)
    rows = []
    for sample, trigger in samples.items():
        for period, base in allowed.items():
            if sample!="event" and period!="all":
                continue
            for name,side in DIRECTION.items():
                on = phase.eq(name).fillna(False)
                selection = trigger & on & base
                move = path[5] * side
                affected = move[selection]
                favorable = (path[selection]*side).max(axis=1).clip(lower=0)
                adverse = (path[selection]*side).min(axis=1).clip(upper=0)
                rows.append(dict(code=code,group=group,start=first,end=last,sample=sample,period=period,
                                 phase=name,side=side,eligible=int(base.sum()),events=int(selection.sum()),
                                 hits=int((affected>0).sum()),rate=(affected>0).mean(),
                                 unconditional=(move[base]>0).mean(),mean_signed=affected.mean(),
                                 median_signed=affected.median(),raw_return=side*affected.mean(),
                                 mean_adverse=adverse.mean(),p10_adverse=adverse.quantile(.10),
                                 mean_favorable=favorable.mean(),excess=affected.mean()-move[base].mean()))
    if market is not None:
        ix = stationary(len(phase),20,1999)
        for row in rows:
            if row["period"]=="all" and row["sample"] in ("disjoint","event"):
                on = phase.eq(row["phase"]).fillna(False)
                event = valid & samples[row["sample"]] & on
                row["low"],row["high"] = bounds(path[5]*row["side"],event,valid,ix)
    return rows


def run(root,report):
    meta,panel,market = read_data(root)
    rows = study(panel.loc[PRIMARY],FIRST,meta["end"],"primary",PRIMARY,market)
    rows.extend(study(panel.loc[PRIMARY],"2011-01-01","2019-12-31","early",PRIMARY))
    for code,start,last,group in variants(meta):
        rows.extend(study(panel.loc[code],start,last,group,code))
    results = pd.DataFrame(rows)
    report.mkdir(parents=True,exist_ok=True)
    results.to_csv(report/"trend_events.csv",index=False,float_format="%.8f")
    x = results.query("sample=='event' and period=='all'")
    print(x.groupby(["group","phase"]).agg(events=("events","sum"),hits=("hits","sum"),
          median_return=("raw_return","median"),median_excess=("excess","median"),
          better=("excess",lambda a:(a>0).sum()),scored=("excess","count")).to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--report",type=Path,default=REPORT)
    args=p.parse_args()
    run(args.root,args.report)
