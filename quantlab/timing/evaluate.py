"""Single-name net Sharpe, matched exposure, directional denominators and costs."""

from __future__ import annotations

from pathlib import Path
import argparse
from dataclasses import replace
import json

import numpy as np
import pandas as pd

from ..intraday.sources import digest
from ..research_review import stationary
from ..signal_quality import sharpe
from . import CORE, END, FIRST, PRIMARY, REPORT, ROOT
from .execution import Assumptions, Ledger, FILL, LATE
from .models import model


def drawdown(returns):
    nav = np.r_[1., np.cumprod(1+np.asarray(returns))]
    return float((nav/np.maximum.accumulate(nav)-1).min())


def match(ledger, target, path, multiplier):
    """Ex-post attribution. No strategy input reads the matched position."""
    level = path.exposure.mean()
    wanted = level
    best, error = None, np.inf
    mask = target.reindex(ledger.index).notna()
    for _ in range(5):
        candidate = ledger.run(pd.Series(level,index=ledger.index).where(mask),multiplier)
        diff = wanted-candidate.exposure.mean()
        if abs(diff) < error:
            best, error = candidate, abs(diff)
        if error < .002:
            break
        level = np.clip(level+diff,0.,1.)
    return best


def score(path, control, y, ix=None):
    if not path.index.equals(control.index):
        raise ValueError("Different benchmark calendar")
    r, b = path.ret.to_numpy(),control.ret.to_numpy()
    realized = path.fill.ne(0)
    requested = path.request.ne(0)
    metrics = dict(days=len(r), net=float(np.prod(1+r)-1), sharpe=float(sharpe(r)), matched=float(sharpe(b)),
                   delta=float(sharpe(r)-sharpe(b)), drawdown=drawdown(r), exposure=path.exposure.mean(),
                   control_exposure=control.exposure.mean(), turnover=path.turnover.sum(), fees=path.fee.sum(),
                   orders=int(requested.sum()), fills=int(realized.sum()), blocked=int((requested&~realized).sum()),
                   partial=int(path.status.eq("partial").sum()), same_day_sum=path.fill_to_close.sum(),
                   fee_sum=path.cost_fraction.sum(), active_return_sum=float((r-b).sum()))
    if ix is not None:
        delta = sharpe(r[ix])-sharpe(b[ix])
        metrics["lo"], metrics["hi"] = np.quantile(delta,[.025,.975])
    future = y.reindex(path.index)
    for side,direction in (("buy",1),("reduce",-1)):
        signals = (path.request*direction>0)
        priced = (direction*future).dropna()
        picked = priced[signals.loc[priced.index]]
        metrics[side+"_calls"] = int(signals.sum())
        metrics[side+"_n"] = len(picked)
        metrics[side+"_hits"] = int((picked>0).sum())
        metrics[side+"_hit"] = (picked>0).mean()
        metrics[side+"_base"] = (priced>0).mean()
    return metrics


def windows(frame, control, style, y, tag):
    drift = style.drift.gt(style.drift_trigger).where(style.drift_trigger.notna() & style.drift.notna())
    groups = {"year":pd.Series(frame.index.year,index=frame.index),
              "drift":drift.reindex(frame.index).map({True:"high",False:"normal"}).fillna("unknown"),
              "driver":style.driver.reindex(frame.index).fillna("unknown")}
    rows = []
    for axis, values in groups.items():
        for key, dates in values.groupby(values):
            cut = frame.loc[dates.index]
            res = score(cut,control.loc[dates.index],y)
            if axis != "year":
                # A subset of non-contiguous days is an attribution, not a path.
                for k in ("drawdown","net"):
                    res.pop(k)
            rows.append(dict(**tag,axis=axis,group=str(key),**res))
    return rows


def evaluate(code,d,start,targets,style,y,primary=True,stress_names=(),reps=1999):
    rows,parts,paths = [],[],[]
    ix = stationary(len(d.loc[start:]),20,repetitions=reps) if primary else None
    settings = [("base",1.,FILL,Assumptions())]
    if primary:
        settings.extend([
            ("double",2.,FILL,Assumptions()), ("delay",1.,LATE,Assumptions()),
            ("gross",0.,FILL,Assumptions()), ("capacity",1.,FILL,replace(Assumptions(),minute_fraction=.01)),
        ])
    for scenario, multiplier, clock, cfg in settings:
        book = Ledger(code,d,start,clock,cfg)
        for name, target in targets.items():
            if scenario != "base" and name not in stress_names:
                continue
            path = book.run(target, multiplier)
            control = match(book,target,path,multiplier)
            tag = dict(code=code, model=name, scenario=scenario)
            row = score(path,control,y,ix if scenario=="base" else None)
            rows.append(dict(**tag,**row))
            if primary and scenario=="base":
                parts.extend(windows(path,control,style,y,tag))
                paths.append(path.assign(model=name,matched_ret=control.ret,
                    drift=style.drift,drift_trigger=style.drift_trigger,driver=style.driver))
    return rows,parts,paths


def read_data(root):
    meta = json.loads((root/"inputs.json").read_text(encoding="utf8"))
    if meta["end"] != END.isoformat() or any(digest(root/(n+".parquet")) != meta[n] for n in ("sessions","style")):
        raise ValueError("Unexpected data or cutoff")
    return meta,pd.read_parquet(root/"sessions.parquet"),pd.read_parquet(root/"style.parquet")


def run(root, report, controls=False):
    meta, panel, market = read_data(root)
    report.mkdir(parents=True,exist_ok=True)
    (root/"predictions").mkdir(exist_ok=True)
    spans = [(c,FIRST,END.isoformat(),"core") for c in CORE]
    if controls:
        years = sorted(map(int,meta["cohorts"]))
        for i, year in enumerate(years):
            last = str(years[i+1]-1)+"-12-31" if i+1 < len(years) else END.isoformat()
            for code in meta["cohorts"][str(year)]:
                spans.append((code,f"{year}-01-01",last,"control"))
    stats,groups = [],[]
    for code, first, last, kind in spans:
        d = panel.loc[code].loc[:last]
        targets,signals,style,forward = model(d,market.loc[:last],start=first,use_legacy=kind=="core")
        if kind=="control":
            targets = targets[["half","risk","adaptive"]]
        pd.concat([targets.add_prefix("w_"),signals.add_prefix("z_"),style,forward.add_prefix("r_")],axis=1).to_parquet(
            root/"predictions"/(code+"_"+first[:4]+".parquet"))
        rows,parts,paths = evaluate(code,d,first,targets,style,forward[5],primary=code==PRIMARY,
                                    stress_names=("legacy","risk","daily","morning","long","adaptive"))
        for row in rows:
            row.update(sample=kind, start=first, end=last)
        stats.extend(rows)
        groups.extend(parts)
        if paths:
            pd.concat(paths).rename_axis("date").reset_index().to_parquet(root/"paths.parquet")
        print(code,first,last,{row["model"]:round(row["sharpe"],3) for row in rows if row["scenario"]=="base"},flush=True)
        if code == PRIMARY:
            pd.DataFrame(rows).to_csv(root/"pilot.csv",index=False)
            pd.DataFrame(groups).to_csv(root/"groups.csv",index=False)
    pd.DataFrame(stats).to_csv(report/"scores.csv",index=False,float_format="%.8f")
    pd.DataFrame(groups).to_csv(report/"breakdown.csv",index=False,float_format="%.8f")
    (report/"source.json").write_text(json.dumps({k:v for k,v in meta.items() if k!="files"},indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--report", type=Path, default=REPORT)
    p.add_argument("--controls", action="store_true")
    args=p.parse_args()
    run(args.root,args.report,args.controls)
