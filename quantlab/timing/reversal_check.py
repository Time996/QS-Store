"""Exploratory long-only tests after the negative channel result. Preserve all controls."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..intraday.ingest import read_state
from ..intraday.store import load
from ..signal_quality import sharpe
from . import FIRST, MINUTES, PRIMARY, REPORT, ROOT
from .alert_transfer import cached
from .comparison import policies, reference, replay
from .deep_validate import variants
from .dual_clock import DualBook, aligned
from .dual_train import prepare
from .evaluate import drawdown
from .execution import tradable
from .price_events import classify
from .risk_budget import threshold_signal
from .train import YEARS
from .trim_check import actionable


def past_channel(d, up, down):
    if up <= down or down < 1:
        raise ValueError("Invalid channel lengths")
    close = d.close*d.factor
    resistance = (d.high*d.factor).rolling(up).max().shift()
    support = (d.low*d.factor).rolling(down).min().shift()
    event = pd.Series(np.nan,index=d.index)
    event[close>resistance] = 1.
    event[close<support] = 0.
    return event.ffill().fillna(0.).where(resistance.notna() & support.notna() & close.notna()).ffill().shift()


def failed_window(phase):
    new = phase.eq("failed_high").fillna(False) & phase.shift().fillna("missing").ne("failed_high")
    return new.astype(float).rolling(5,min_periods=1).max()


def rules(d, base):
    if not base.index.isin(d.index).all():
        raise ValueError("Unexpected baseline dates")
    fail = failed_window(classify(d)).reindex(base.index)
    long = past_channel(d,55,20).reindex(base.index)
    signals = {
        "trim":base,
        "half":pd.Series(.5,index=base.index),
        "inverse_half":.5*(1-long),
        "avoid":base*(1-.8*long),
        "failure":base*(1-.8*fail),
        "both":base*(1-.8*np.maximum(long,fail)),
    }
    for up,down in [(20,10),(110,40)]:
        signals[f"avoid_{up}_{down}"] = base*(1-.8*past_channel(d,up,down).reindex(base.index))
    return pd.DataFrame(signals).where(tradable(d).reindex(base.index),axis=0)


def transfer(root,minutes,meta,panel):
    state,_ = read_state(minutes)
    state["shards"] = {key:state["shards"][key] for key in meta["files"]}
    rows = []
    for code,start,last,group in variants(meta):
        d = panel.loc[code].loc[:last]
        vote = actionable(cached(root,meta,code,start,last),d)
        signals = rules(d,threshold_signal(vote))
        symbol = ("SH" if code.startswith("6") else "SZ")+code
        raw = load(minutes,state,"minutes",symbol)
        book = DualBook(code,d,aligned(raw,d.index),start,minutes=10)
        base = {}
        for key in ("trim","half","inverse_half","avoid","failure","both"):
            path = book.run(signals[key],np.nan)
            score = float(sharpe(path.ret))
            base[key] = score
            ref = "half" if key in ("half","inverse_half") else "trim"
            rows.append(dict(code=code,start=start,end=last,group=group,model=key,
                             control=ref,days=len(path),net=path.nav.iloc[-1]-1,sharpe=score,
                             delta=score-base[ref],drawdown=drawdown(path.ret),
                             exposure=path.exposure.mean(),turnover=path.turnover.sum()))
        print(start,code,flush=True)
        del book,raw
    return pd.DataFrame(rows)


def run(root,minutes,report,primary_only):
    meta,d,_,raw,grid = prepare(root,minutes,PRIMARY)
    del raw
    dates = d.index[d.index.year>=min(YEARS)]
    policy = policies(reference(root,meta,dates).rename("net").to_frame(),d).net_trim
    signals = rules(d,policy)
    pairs = [(key,"trim") for key in signals if key not in {"trim","half","inverse_half"}]
    pairs += [("inverse_half","half"),("both","avoid"),("avoid","inverse_half")]
    replay(d,grid,signals,pairs,root,report,"reversal")
    if not primary_only:
        from .evaluate import read_data
        _,panel,_ = read_data(root)
        f = transfer(root,minutes,meta,panel)
        f.to_csv(report/"reversal_transfer.csv",index=False,float_format="%.8f")
        print(f.groupby(["group","model"]).delta.agg(["median",lambda x:(x>0).sum()]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--minutes",type=Path,default=MINUTES)
    p.add_argument("--report",type=Path,default=REPORT)
    p.add_argument("--primary-only",action="store_true")
    args=p.parse_args()
    run(args.root,args.minutes,args.report,args.primary_only)
