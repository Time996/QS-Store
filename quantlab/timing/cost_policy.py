"""Compare implementable partial adjustment and buy/hold buffers on frozen signals."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import MINUTES, PRIMARY, REPORT, ROOT
from .comparison import policies, reference, replay
from .dual_clock import MorningResponse
from .dual_train import prepare
from .train import YEARS


def persistence(signal, length=126, minimum=63):
    """One-step persistence and equilibrium estimated no later than yesterday."""
    if not signal.index.is_unique or not signal.index.is_monotonic_increasing:
        raise ValueError("Signals must have strictly ordered dates")
    if not signal.dropna().between(0., 1.).all():
        raise ValueError("Invalid long-only target")
    past = signal.shift()
    history = past.rolling(length, min_periods=minimum)
    prior = past.shift()
    variable = (history.std() > 1e-8) & (prior.rolling(length, min_periods=minimum).std() > 1e-8)
    rho = history.corr(prior).where(variable).replace([np.inf, -np.inf], np.nan)
    # A steady or insufficient history leaves the original aim and a half step.
    rho = rho.clip(0, 1)
    speed = (.25 + .5 * rho).fillna(.5)
    center = history.mean()
    weight = sum((.8 * rho) ** k for k in range(5)) / sum(.8 ** k for k in range(5))
    aim = (center + weight * (signal - center)).where(weight.notna(), signal)
    aim = aim.clip(0, 1).where(signal.ne(0), 0.).where(signal.notna())
    return pd.DataFrame({"speed": speed, "aim": aim, "rho": rho})


def designs(bases):
    goals, responses, comparisons = {}, {}, []
    for key, raw in bases.items():
        lagged = persistence(raw)
        goals[key] = raw
        for method, target, response in [
            ("partial", raw, MorningResponse(.5)),
            ("speed", raw, MorningResponse(lagged.speed)),
            ("aim", lagged.aim, MorningResponse(.5)),
            ("entry", raw, MorningResponse(buy_buffer=.04)),
        ]:
            name = key + "_" + method
            goals[name], responses[name] = target, response
            comparisons.append((name, key))
        comparisons.extend([(key + "_speed", key + "_partial"), (key + "_aim", key + "_partial")])
    return pd.DataFrame(goals), responses, comparisons


def run(root, minutes, report):
    meta, d, _, raw, grid = prepare(root, minutes, PRIMARY)
    del raw
    dates = d.index[d.index.year >= min(YEARS)]
    votes = pd.DataFrame({"robust": reference(root, meta, dates)})
    bases = policies(votes, d).rename(columns={"robust_trim": "trim"})
    goals, responses, comparisons = designs(bases)
    return replay(d, grid, goals, comparisons, root, report, "cost", responses=responses)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--minutes", type=Path, default=MINUTES)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    run(args.root, args.minutes, args.report)
