"""Five-session signal attribution by stock, prior style drift and calendar period."""

import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd

from ..intraday.sources import digest
from . import END, FIRST, PRIMARY, REPORT, ROOT
from .alerts import switches, disjoint
from . import deep_validate
from .evaluate import read_data
from .features import outcomes, rolling_style
from .train import spec
from .trim_check import actionable


def cached(root, meta, code, first, last):
    path = root/"trim"/f"{code}_{first[:4]}.parquet"
    log = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
    stamp = {**spec(meta, code), "source":digest(Path(deep_validate.__file__)), "first":first, "last":last}
    if stamp != log["stamp"] or log["sha"] != digest(path):
        raise ValueError("Unexpected validation predictions")
    return pd.read_parquet(path).weight


def profile(weight, d, market, first, code, group, split):
    # d must already stop at the last day of this vintage. Never score the next vintage.
    r = outcomes(d, (5,))[5].loc[first:]
    changes = switches(weight).reindex(r.index)
    if changes.isna().any():
        raise ValueError("Missing clock")
    masks = {"all":pd.Series(True,index=r.index)}
    if split:
        hist = (d.close*d.factor).ffill().pct_change(fill_method=None)
        regime = rolling_style(hist, market.reindex(d.index)).shift().reindex(r.index)
        valid = regime.drift.notna() & regime.drift_trigger.notna()
        high = regime.drift > regime.drift_trigger
        masks.update(high_drift=valid & high, normal_drift=valid & ~high,
                     pre_2025=r.index.to_series().shift(-5).dt.year < 2025, since_2025=r.index.year >= 2025)
    rows = []
    for sample, keep in [("all",changes.ne(0)), ("disjoint",disjoint(changes,5))]:
        for period, mask in masks.items():
            valid = r.notna() & mask
            for side, direction in [("restore",1), ("reduce",-1)]:
                alert = valid & keep & changes.eq(direction)
                hit = (r*direction > 0)
                rows.append(dict(code=code, start=first, end=str(d.index[-1].date()), group=group,
                                 period=period, sample=sample, signal=side,
                                 eligible=int(valid.sum()), events=int(alert.sum()), hits=int(hit[alert].sum()),
                                 rate=hit[alert].mean(), unconditional=hit[valid].mean(),
                                 lift=hit[alert].mean()-hit[valid].mean(), signed_ret=direction*r[alert].mean()))
    return rows


def run(root, report):
    meta, panel, market = read_data(root)
    weight = pd.read_parquet(root/"neural"/PRIMARY/"policy.parquet").target_robust
    rows = profile(weight, panel.loc[PRIMARY].loc[:END.isoformat()], market, FIRST, PRIMARY, "primary", True)
    for code, first, last, group in deep_validate.variants(meta):
        votes = cached(root, meta, code, first, last)
        d = panel.loc[code].loc[:last]
        rows.extend(profile(actionable(votes,d),d,market,first,code,group,False))
    f = pd.DataFrame(rows)
    report.mkdir(exist_ok=True, parents=True)
    f.to_csv(report/"trim_alert_transfer.csv",index=False,float_format="%.8f")
    g = f.query("sample=='all' and period=='all'").groupby(["group","signal"])
    print(g.agg(events=("events","sum"),hits=("hits","sum"),median_lift=("lift","median"),
                better=("lift",lambda x:(x>0).sum()),available=("lift","count")))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--report",type=Path,default=REPORT)
    args = parser.parse_args()
    run(args.root,args.report)
