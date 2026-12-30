"""Compare Qlib-inspired Alpha158 inputs, LightGBM and the market gate on identical timestamps."""
from __future__ import annotations

import argparse
from pathlib import Path

from . import DAILY, ROOT, REPORT
from .alpha_models import load_predictions, METHODS
from .challenger import compare
from .windows import CAPACITY

PAIRS=(("q158","ridge"),("ridge193","ridge"),("lgb35","ridge"),("lgb158","lgb35"),
       ("lgb193","lgb35"),("lgb158","q158"),("lgb193","ridge193"),("mix158","fusion"),
       ("lgb193","network"),("lgb158","network"),("mix158","network"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--daily",type=Path,default=DAILY)
    p.add_argument("--capacity",type=Path,default=CAPACITY)
    p.add_argument("--report",type=Path,default=REPORT)
    a=p.parse_args()
    compare(a.root,a.daily,a.capacity,a.report,"alpha",load_predictions(a.root),METHODS,PAIRS,
            stresses=("q158","lgb158","lgb193","mix158"))
