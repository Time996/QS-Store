"""Fit each year, architecture and seed once, with restart-safe provenance."""

import argparse
import json
from pathlib import Path

import torch

from ..intraday.sources import digest
from . import ROOT, MINUTES, PRIMARY, END
from .deep_data import make_arrays, raw_minutes
from .deep_policy import fit_walk, VARIANTS, SEEDS, EPOCHS
from .evaluate import read_data

YEARS=tuple(range(2019,END.year+1))
CODE=("train","deep_policy","deep_data","features","execution")


def spec(meta, code):
    return dict(code=code,sessions=meta["sessions"],style=meta["style"],minutes=meta["minute_revision"],
                variant=list(VARIANTS),seeds=list(SEEDS),epochs=EPOCHS,years=list(YEARS),
                version=torch.__version__,files={name:digest(Path(__file__).with_name(name+".py")) for name in CODE})


def train(root, minutes, code=PRIMARY):
    meta,panel,market = read_data(root)
    d = panel.loc[code]
    symbols = raw_minutes(minutes,meta,("SH" if code.startswith("6") else "SZ")+code)
    arrays,_ = make_arrays(d,market,symbols)
    del symbols
    folder = root/"neural"/code
    folder.mkdir(parents=True,exist_ok=True)
    path = folder/"training.json"
    record = spec(meta,code)
    if path.exists() and json.loads(path.read_text(encoding="utf8"))!=record:
        raise ValueError("The training contract changed. Use a new output directory.")
    path.write_text(json.dumps(record,indent=2)+"\n",encoding="utf8")
    fit_walk(d,arrays,folder,YEARS)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--minutes",type=Path,default=MINUTES)
    p.add_argument("--code",default=PRIMARY)
    args=p.parse_args()
    train(args.root,args.minutes,args.code)
