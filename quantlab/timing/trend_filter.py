"""Simple long-horizon trend controls with a full-day lag and unchanged morning execution."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..signal_quality import sharpe
from . import FIRST, MINUTES, PRIMARY, REPORT, ROOT
from .comparison import policies, reference, replay
from .dual_train import prepare
from .execution import tradable
from .features import risk_scale, rolling_style
from .train import YEARS


def history(d):
    if not d.index.is_monotonic_increasing or not d.index.is_unique:
        raise ValueError("Need unique chronological sessions")
    close = d.close * d.factor
    high,low = d.high*d.factor,d.low*d.factor
    moves = pd.concat([close/close.shift(t)-1 for t in (63,126,252)],axis=1)
    momentum = (moves > 0).where(moves.notna()).astype(float).mean(axis=1,skipna=False)
    avg = close.rolling(200).mean()
    level = (close>avg).astype(float).where(avg.notna()&close.notna())
    resistance = high.rolling(55).max().shift()
    support = low.rolling(20).min().shift()
    channel = pd.Series(np.nan,index=d.index)
    channel[close>resistance] = 1.
    channel[close<support] = 0.
    channel = channel.ffill().fillna(0.).where(resistance.notna()&support.notna()&close.notna())
    signals = pd.DataFrame(dict(momentum=momentum,ma200=level,channel=channel))
    signals["trend"] = signals.mean(axis=1,skipna=False)
    # An absent observation cannot update the state. Require a full historical lookback once.
    lagged = signals.ffill().shift()
    lagged["cap"] = (.14/(np.sqrt(252)*risk_scale(d))).clip(0.,1.)
    return lagged


def targets(d, raw, cut):
    if not raw.index.equals(cut.index) or not raw.index.isin(d.index).all():
        raise ValueError("Incompatible policy calendars")
    f = history(d).reindex(raw.index)
    out = {
        "robust":raw,"trim":cut,"half":pd.Series(.50,index=raw.index),
        **{name:.5*f[name] for name in ("momentum","ma200","channel","trend")},
        "vol14":f.cap,
        "robust_trend":raw*f.trend,"trim_trend":cut*f.trend,
        "robust_capped":np.minimum(raw,f.cap),"trim_capped":np.minimum(cut,f.cap),
        "robust_both":np.minimum(raw*f.trend,f.cap),"trim_both":np.minimum(cut*f.trend,f.cap),
    }
    return pd.DataFrame(out).where(tradable(d).reindex(raw.index),axis=0)


def diagnostics(d, market, results):
    regime = rolling_style((d.factor*d.close).ffill().pct_change(fill_method=None),market).shift()
    drift = regime.drift.gt(regime.drift_trigger)
    state = history(d).trend
    # Close-to-close P&L includes overnight carry-in. These are conditional diagnostics only.
    rows = []
    for name,g in results.groupby("model"):
        for bucket, mask in [("strong",state.ge(2/3)),("middle",state.between(1/3,2/3,inclusive="neither")),
                             ("weak",state.le(1/3)),("high_drift",drift),("ordinary",~drift)]:
            sample = g.loc[mask.reindex(g.index)]
            rows.append(dict(model=name,group=bucket,days=len(sample),exposure=sample.exposure.mean(),
                             mean_bp=sample.ret.mean()*10000,total_log=np.log1p(sample.ret).sum(),
                             worst=sample.ret.min(),turnover=sample.turnover.sum()))
    return pd.DataFrame(rows)


def run(root,minutes,report):
    meta,d,market,raw,grid = prepare(root,minutes,PRIMARY)
    del raw
    dates = d.index[d.index.year>=min(YEARS)]
    a = policies(reference(root,meta,dates).rename("robust").to_frame(),d)
    t = targets(d,a.robust,a.robust_trim)
    pairs = [(k+"_"+suffix,k) for k in ("robust","trim") for suffix in ("trend","capped","both")]
    pairs.extend((k,"half") for k in ("momentum","ma200","channel","trend","vol14"))
    pairs.extend([("robust_trend","trend"),("trim_trend","trend")])
    replay(d,grid,t,pairs,root,report,"trend")
    path = pd.read_parquet(root/"trend_paths.parquet")
    diagnostics(d,market,path).to_csv(report/"trend_states.csv",index=False,float_format="%.8f")
    # Zero-interest cash has zero return and undefined Sharpe. Do not assign a made-up score.
    if np.isfinite(sharpe(np.zeros(len(d.loc[FIRST:])))):
        raise ValueError("Invalid cash reference")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--minutes",type=Path,default=MINUTES)
    p.add_argument("--report",type=Path,default=REPORT)
    args=p.parse_args()
    run(args.root,args.minutes,args.report)
