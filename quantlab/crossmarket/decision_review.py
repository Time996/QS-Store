"""Validate annual conditional models, a tail forecast and the common weekly account experiment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..brokerage import STANDARD
from ..intraday.sources import digest
from . import DAILY, REPORT, ROOT
from .alpha_models import load_predictions
from .challenger import align
from .forecast import YEARS
from .hierarchical_fit import METHODS, REDUCED, indices, read, signature
from .names import run as accounts
from .predictive import aggregate, evaluate, panel
from .source import Market
from .windows import CAPACITY, Windows


CONTROLS = ("network", "fusion", "turnover_control", "lgb158", "mix158")
PAIRS = (("hierarchy", "network"), ("hierarchy", "fusion"), ("hierarchy", "lgb158"),
         ("hierarchy", "mix158"), ("hierarchy", "turnover_control"),
         *((k, "hierarchy") for k in ("h5", "h_excess", "h_defensive", "h_balance")),
         *(("seed19", k) for k in REDUCED),
         *((k, "network") for k in ("seed19", "seed43", "seed71")))
KEYS = ["t", "sid"]
STOCKS = ("hierarchy", "h5", "h_excess", "h_balance", "lgb158", "mix158")


def schedule(root):
    path = root / "ranks.parquet"
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
    if digest(path) != meta["result"] or digest(root/"signals.json") != meta["signals"]:
        raise ValueError("Changed ranking schedule")
    return pd.read_parquet(path, columns=[*KEYS, "r20"], use_threads=False)


def cache(root, m):
    data = schedule(root)
    scores, audit = read(root, m, data[KEYS])
    path = root / "decision_scores.parquet"
    scores.to_parquet(path, compression="zstd", index=False)
    path.with_suffix(".json").write_text(json.dumps(dict(sha=digest(path), source=signature(root),
        first=int(scores.t.min()), last=int(scores.t.max()), rows=len(scores)), sort_keys=True)+"\n")
    return data, scores, audit


def verified(root, fields=METHODS):
    path = root / "decision_scores.parquet"
    record = json.loads(path.with_suffix(".json").read_text())
    if digest(path) != record["sha"] or record["source"] != signature(root):
        raise ValueError("Decision output does not match the annual experiment")
    scores = pd.read_parquet(path, columns=[*KEYS, *fields])
    if len(scores) != record["rows"] or scores.duplicated(KEYS).any():
        raise ValueError("Repeated decision or incomplete calendar")
    return scores


def attach(data, extra, methods):
    """Require an exact ordered join. A shifted row must never turn into a new forecast."""
    align(data, extra, tuple(methods))
    return data


def scores_for(root, m, methods, alpha=()):
    data = panel(root, m)
    if methods:
        attach(data, verified(root, methods), methods)
    if alpha:
        attach(data, load_predictions(root), alpha)
    return data


def calibration(date, y, risk, prior):
    """Event probability versus a frozen frequency measured in the same year's training sample."""
    y, risk, prior = (np.asarray(x, dtype=float) for x in (y, risk, prior))
    if (not len(y) or any(len(x) != len(y) for x in (date, risk, prior))
            or not np.isfinite(np.stack([y, risk, prior])).all()
            or not ((risk >= 0) & (risk <= 1) & (prior > 0) & (prior < 1)).all()):
        raise ValueError("Unusable tail data")
    actual = (y <= -.08).astype(float)
    f = pd.DataFrame(dict(date=date, observed=actual, predicted=risk, prior=prior,
                          brier=(actual-risk)**2, reference=(actual-prior)**2))
    # Cross-sectional risk buckets, formed before the outcome. Low predicted risk comes first.
    f["bucket"] = np.ceil(f.groupby("date").predicted.rank(pct=True)*10).astype(int)
    def summary(block, year):
        out = block.groupby("bucket").agg(n=("date", "size"), weeks=("date", "nunique"),
            predicted=("predicted", "mean"), observed=("observed", "mean"),
            brier=("brier", "mean"), reference=("reference", "mean")).reset_index()
        out.loc[len(out)] = [0, len(block), block.date.nunique(), block.predicted.mean(),
                             block.observed.mean(), block.brier.mean(), block.reference.mean()]
        return out.assign(year=year, skill=1-out.brier/out.reference)
    return pd.concat([summary(f, "all"), *(summary(x, str(k)) for k, x in f.groupby(f.date.dt.year))],
                     ignore_index=True)


def tails(m, raw, scores):
    rates = {}
    for year in YEARS:
        train, _, _ = indices(m, raw, year)
        left = raw.r20.to_numpy()[train]
        if not np.isfinite(left).all():
            raise ValueError("Incomplete training outcomes")
        rates[year] = (left <= -.08).mean()
    t = scores.t.to_numpy()
    use = (~m.dates.to_period("W-FRI").duplicated())[t] & (t+20 < len(m.dates))
    held = scores.loc[use]
    date = m.dates[held.t]
    return calibration(date, held.r20, held.estimate_tail, date.year.map(rates))


def review(root, report):
    report.mkdir(parents=True, exist_ok=True)
    m = Market(root)
    raw, extra, folds = cache(root, m)
    data = panel(root, m)
    attach(data, extra, METHODS)
    data["estimate_tail"] = extra.estimate_tail
    attach(data, load_predictions(root), ("lgb158", "mix158"))
    panel_stats = pd.concat([evaluate(m, data, h, (*CONTROLS, *METHODS)) for h in (5, 20)],
                            ignore_index=True)
    summary, pairs = aggregate(panel_stats, PAIRS)
    annual = panel_stats.groupby(["model", "horizon", panel_stats.date.dt.year]).agg(
        weeks=("ic", "size"), rank_ic=("ic", "mean"), high=("high", "mean"),
        low=("low", "mean"), size_adj=("size_adj", "mean")).reset_index()
    risk = tails(m, raw, data)
    for name, table in (("signals", summary), ("pairs", pairs), ("years", annual), ("folds", folds),
                        ("calibration", risk)):
        table.to_csv(report/f"decision_{name}.csv", index=False, float_format="%.9f")
    print(summary.query("horizon==20")[["model", "ic", "high", "size_adj", "recent",
                                         "years_positive"]].round(5).to_string(index=False), flush=True)
    print(risk.query("bucket==0").round(5).to_string(index=False), flush=True)


def weekly(root, daily, capacity, report):
    m = Market(root)
    scores = scores_for(root, m, STOCKS[:-2], STOCKS[-2:])
    store = Windows(m, capacity)
    accounts(root, daily, report, volume=store.volume, prefix="broker",
             scores=scores, extra=STOCKS, tariff=STANDARD)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--daily", type=Path, default=DAILY)
    p.add_argument("--capacity", type=Path, default=CAPACITY)
    p.add_argument("--report", type=Path, default=REPORT)
    p.add_argument("--stage", choices=("scores", "accounts", "both"), default="both")
    args = p.parse_args()
    if args.stage != "accounts":
        review(args.root, args.report)
    if args.stage != "scores":
        weekly(args.root, args.daily, args.capacity, args.report)
