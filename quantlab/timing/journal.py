"""Equal-width tests of price paths and overnight/intraday history at 10:00."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..intraday.sources import digest
from . import FIRST, MINUTES, PRIMARY, REPORT, ROOT
from .comparison import policies, reference, replay
from .deep_data import make_arrays, past_z
from .deep_policy import fit_walk
from .dual_clock import AM
from .dual_train import prepare
from .market_clock import predictions
from .reversal_check import rules
from .train import spec, YEARS

VARIANTS = ("zero", "path", "clock", "both")


def price_path(price):
    """Formation at the close of each row. A missing close breaks the return series."""
    p = price.where(price > 0)
    r = p.pct_change(fill_method=None)
    form = r.shift(21).rolling(231)
    pret = (p.shift(21) / p.shift(252) - 1).where(form.count().eq(231))
    imbalance = -np.sign(r).shift(21).rolling(231).mean()
    discrete = np.sign(pret) * imbalance
    return pd.DataFrame({
        "high52": p / p.rolling(252).max(),
        "max21": r.rolling(21).max(),
        "pret": pret,
        "id": discrete,
        "continuous_momentum": -pret * discrete,
    })


def intraday_history(d, end):
    """At the close, split adjusted returns and compare like half-hours across days."""
    if not end.index.equals(d.index):
        raise ValueError("Different half-hour calendar")
    f = d.factor.where(d.factor > 0)
    p = d.close.where(d.close > 0) * f
    opening = d.open.where(d.open > 0) * f
    usable = p.notna() & opening.notna() & p.shift().notna()
    gap = np.log(opening / p.shift()).where(usable)
    day = np.log(p / opening).where(usable)
    interval = np.log(end.where(end > 0) / d.px600.where(d.px600 > 0)).where(usable)
    out = {"overnight_1": gap, "day_1": day, "same_slot_1": interval}
    for n in (5, 21, 63):
        out[f"overnight_{n}"] = gap.rolling(n).sum()
        out[f"day_{n}"] = day.rolling(n).sum()
        out[f"same_slot_{n}"] = interval.rolling(n).sum()
    return pd.DataFrame(out)


def observations(d, end):
    """Only completed trading days t-1 and earlier are used at the t clock."""
    if not d.index.is_unique or not d.index.is_monotonic_increasing:
        raise ValueError("Expected ordered, unique sessions")
    path = price_path(d.close.where(d.close > 0) * d.factor.where(d.factor > 0))
    clock = intraday_history(d, end)
    return path.shift(), clock.shift()


def additions(path, clock):
    if not path.index.equals(clock.index):
        raise ValueError("Feature calendar mismatch")
    price, session = [past_z(f).fillna(0).to_numpy(dtype=np.float32) for f in (path, clock)]
    empty_p, empty_s = np.zeros_like(price), np.zeros_like(session)
    return {"zero": np.c_[empty_p, empty_s], "path": np.c_[price, empty_s],
            "clock": np.c_[empty_p, session], "both": np.c_[price, session]}


def experiment_directory(root, meta, script, variants, inputs):
    """Hash the realized feature matrices too, including row order and scale."""
    def fingerprint(a):
        return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()
    signature = dict(**spec(meta, PRIMARY), script=digest(script), controls=list(variants),
                     inputs={k: fingerprint(a) for k, a in inputs.items()})
    encoded = json.dumps(signature, sort_keys=True, indent=2) + "\n"
    directory = root / script.stem / hashlib.sha256(encoded.encode()).hexdigest()[:16]
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "contract.json"
    if manifest.exists() and manifest.read_text(encoding="utf8") != encoded:
        raise ValueError("Incompatible model directory")
    manifest.write_text(encoded, encoding="utf8")
    return directory


def fit_controls(d, meta, root, arrays, variants, script):
    widths = {a.shape for a in variants.values()}
    if len(widths) != 1 or next(iter(widths))[0] != len(d):
        raise ValueError("Input widths or calendars differ")
    dates = d.index[d.index.year >= min(YEARS)]
    votes = {"robust": reference(root, meta, dates)}
    directory = experiment_directory(root, meta, script, variants, {**arrays, **variants})
    for name, features in variants.items():
        print(name, flush=True)
        inputs = {**arrays, "regime": np.c_[arrays["regime"], features]}
        fit_walk(d, inputs, directory / name, YEARS, variants=("robust",))
        votes[name] = predictions(directory / name, dates)
    targets = policies(pd.DataFrame(votes, index=dates), d)
    for name in votes:
        targets[name + "_failure"] = rules(d, targets[name + "_trim"]).failure
    return targets


def run(root, minutes, report):
    meta, d, market, raw, grid = prepare(root, minutes, PRIMARY)
    arrays, _ = make_arrays(d, market, raw)
    del raw
    path, clock = observations(d, pd.Series(grid.price[:, AM + 30], index=grid.dates))
    report.mkdir(parents=True, exist_ok=True)
    features = pd.concat([path, clock], axis=1).loc[FIRST:]
    pd.DataFrame({"observed": features.count(), "scaled": past_z(pd.concat([path, clock], axis=1))
                  .loc[FIRST:].count(), "sessions": len(features)}).to_csv(report / "journal_availability.csv")
    targets = fit_controls(d, meta, root, arrays, additions(path, clock), Path(__file__))
    pairs = [(a + suffix, b + suffix) for suffix in ("", "_trim", "_failure") for a, b in [
        ("both", "zero"), ("path", "zero"), ("clock", "zero"), ("both", "path"),
        ("both", "clock"), ("both", "robust"), ("zero", "robust")]]
    return replay(d, grid, targets, pairs, root, report, "journal")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--minutes", type=Path, default=MINUTES)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    run(args.root, args.minutes, args.report)
