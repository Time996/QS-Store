"""Point-in-time market versus peer and matched-basket signals, with equal-width controls."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..intraday.ingest import read_state
from ..intraday.store import available
from ..intraday.sources import digest
from . import context, neighbors, FIRST, MINUTES, PRIMARY, REPORT, ROOT
from .comparison import policies, reference, replay
from .deep_data import make_arrays, past_z
from .deep_policy import SEEDS, fit_walk
from .dual_train import prepare
from .train import spec, YEARS

VARIANTS = ("zero","market","matched","peer")
MEASURES = ("r25","r15","r5","dispersion","breadth","up_tail","down_tail","up_run","down_run")


def additions(frame):
    """Compare market-relative breadth and returns. Zero unused columns AFTER normalization."""
    def block(group):
        return frame[[group+"_"+name for name in MEASURES]].set_axis(MEASURES,axis=1)
    market = block("market")
    def normalize(x):
        return past_z(x).fillna(0).to_numpy(dtype="float32")
    broad = normalize(market)
    zero = np.zeros_like(broad)
    return {"zero":np.c_[zero,zero], "market":np.c_[broad,zero],
            "matched":np.c_[broad,normalize(block("matched")-market)],
            "peer":np.c_[broad,normalize(block("peer")-market)]}


def validate(root, minutes, meta, dates):
    state,_ = read_state(minutes)
    available(state)
    inputs = root/f"context_{PRIMARY}.parquet"
    names = root/f"neighbors_{PRIMARY}.parquet"
    recipe = json.loads(names.with_suffix(".json").read_text(encoding="utf8"))
    ledger = json.loads(inputs.with_suffix(".json").read_text(encoding="utf8"))
    if (recipe != dict(panel=meta["daily"]["panel.parquet"],style=meta["style"],code=PRIMARY,
                       source=digest(Path(neighbors.__file__)),result=digest(names))
            or ledger["roster"] != recipe["result"] or ledger["reducer"] != digest(Path(context.__file__))
            or ledger["code"] != PRIMARY or ledger["source"] != state["policy"]
            or ledger["files"] != {k:v["days"] for k,v in state["shards"].items() if "days" in v}
            or ledger["result"] != digest(inputs)):
        raise ValueError("Market or basket inputs changed")
    frame = pd.read_parquet(inputs)
    if not frame.index.equals(dates):
        raise ValueError("Incorrect market calendar")
    contract = dict(**spec(meta,PRIMARY), script=digest(Path(__file__)), market=ledger["result"],
                    roster=recipe, controls=list(VARIANTS))
    return frame, contract


def coverage(frame, roster):
    rows = []
    for group in ("peer","matched"):
        old = None
        for month,c in roster.loc[roster.kind==group].groupby("month",sort=True):
            subset = frame.loc[month]
            now = set(c.code)
            overlap = len(old & now) if old is not None else np.nan
            old = now
            if subset.index[0] != c["first"].iloc[0] or c["asof"].max() >= subset.index[0]:
                raise ValueError("Look-ahead in basket membership")
            rows.append(dict(month=month,group=group,names=len(now),mean_rho=c.rho.mean(),overlap=overlap,
                             candidates=c.eligible.min(),days=len(subset),market=subset.market_count.mean(),
                             observed=subset[group+"_count"].mean(),min_observed=subset[group+"_count"].min()))
    return pd.DataFrame(rows)


def predictions(folder, dates):
    rows = []
    for seed in SEEDS:
        votes = pd.concat([pd.read_parquet(folder/f"{y}_robust_{seed}.parquet") for y in YEARS])
        if not dates.equals(votes.index) or not (votes.label_exit.dt.year < votes.index.year).all():
            raise ValueError("Misaligned clock or training label leakage")
        rows.append(votes.weight.astype(float))
    return sum(rows) / len(rows)


def run(root, minutes, report):
    meta,d,market,raw,grid = prepare(root,minutes,PRIMARY)
    frame, signature = validate(root,minutes,meta,d.index)
    arrays,_ = make_arrays(d,market,raw)
    del raw
    roster = pd.read_parquet(root/f"neighbors_{PRIMARY}.parquet")
    stats = coverage(frame,roster)
    report.mkdir(exist_ok=True,parents=True)
    stats.to_csv(report/"context_coverage.csv",index=False,float_format="%.8f")
    print(stats.loc[stats.month>=FIRST[:7]].groupby("group")[["mean_rho","overlap","observed"]].mean(),flush=True)
    key = hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()[:16]
    directory = root/"market_clock"/key
    directory.mkdir(parents=True,exist_ok=True)
    manifest = directory/"contract.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf8"))!=signature:
        raise ValueError("Incompatible model directory")
    manifest.write_text(json.dumps(signature,sort_keys=True,indent=2)+"\n",encoding="utf8")
    dates = d.index[d.index.year>=min(YEARS)]
    votes = {"robust":reference(root,meta,dates)}
    extra = additions(frame)
    for variant in VARIANTS:
        print(variant, flush=True)
        inputs = {**arrays,"regime":np.c_[arrays["regime"],extra[variant]]}
        fit_walk(d, inputs, directory/variant, YEARS, variants=("robust",))
        votes[variant] = predictions(directory/variant,dates)
    targets = policies(pd.DataFrame(votes,index=dates),d)
    pairs = [(a+suffix,b+suffix) for suffix in ("","_trim") for a,b in [
        ("peer","matched"),("peer","market"),("matched","market"),("market","zero"),
        ("peer","zero"),("peer","robust"),("zero","robust")]]
    replay(d,grid,targets,pairs,root,report,"context")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--minutes",type=Path,default=MINUTES)
    parser.add_argument("--report",type=Path,default=REPORT)
    args = parser.parse_args()
    run(args.root,args.minutes,args.report)
