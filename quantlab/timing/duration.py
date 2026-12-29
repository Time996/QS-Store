"""Entry-age and lagged-risk overlays on the unchanged failed-high inventory rule."""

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
from .evaluate import drawdown, read_data
from .features import risk_scale
from .market_overlay import action_summary
from .reversal_check import rules
from .risk_budget import threshold_signal
from .train import YEARS
from .trim_check import actionable

CANDIDATES = ("failure", "front5", "park5", "boost5", "front10", "inverse_vol",
              "inverse_var", "scaled", "front5_scaled", "inverse_vol_scaled", "inverse_var_scaled")


def age(weight):
    """Count exchange sessions since the most recent restoration to the normal risk level."""
    if not weight.index.is_unique or not weight.index.is_monotonic_increasing:
        raise ValueError("Unordered signal dates")
    prior = weight.ffill().shift()
    reset = weight.ge(.55) & (weight - prior).gt(.10)
    ix = pd.Series(np.arange(len(weight)), index=weight.index)
    return ix - ix.where(reset).ffill()


def targets(d, trim):
    base = rules(d, trim).failure
    if not base.index.equals(d.loc[base.index.min():base.index.max()].index):
        raise ValueError("Ages must count all sessions")
    elapsed = age(base)
    normal = base.ge(.55)
    first = normal & elapsed.lt(5)
    sigma = risk_scale(d).reindex(base.index) * np.sqrt(252)
    factor = (.40 / sigma).fillna(1.)
    vol = base * factor.clip(.4, 1.2)
    var = base * (factor**2).clip(.4, 1.2)
    early = base.where(~(normal & elapsed.ge(5)), base * .5)
    out = dict(failure=base, front5=early, park5=base.where(~(normal & elapsed.ge(5)), .10),
               boost5=base+.20*first.astype(float), front10=base.where(~(normal & elapsed.ge(10)), base*.5),
               inverse_vol=vol, inverse_var=var, scaled=base*.6, front5_scaled=early*.6,
               inverse_vol_scaled=vol*.6, inverse_var_scaled=var*.6)
    result = pd.DataFrame(out)
    if list(result) != list(CANDIDATES) or not ((result.fillna(0.) >= 0.) & (result.fillna(0.) <= 1.)).all().all():
        raise ValueError("Unexpected strategy outputs")
    return result


def transfer(root, minutes):
    meta, panel, _ = read_data(root)
    info, _ = read_state(minutes)
    info["shards"] = {k: info["shards"][k] for k in meta["files"]}
    records = []
    for code, start, last, group in variants(meta):
        d = panel.loc[code].loc[:last]
        votes = actionable(cached(root, meta, code, start, last), d)
        signals = targets(d, threshold_signal(votes))
        symbol = ("SH" if code.startswith("6") else "SZ") + code
        raw = load(minutes, info, "minutes", symbol)
        book = DualBook(code, d, aligned(raw, d.index), start, minutes=10)
        baseline = {}
        for name, intent in signals.items():
            path = book.run(intent, np.nan)
            base = "scaled" if name.endswith("_scaled") else "failure"
            value = float(sharpe(path.ret))
            baseline[name] = value
            records.append(dict(code=code, start=start, end=last, group=group, model=name,
                                control=base, days=len(path), sharpe=value, net=path.nav.iloc[-1]-1,
                                delta=value-baseline[base], drawdown=drawdown(path.ret),
                                exposure=path.exposure.mean(), turnover=path.turnover.sum()))
        print(start, code, flush=True)
        del book, raw
    return pd.DataFrame(records)


def run(root, minutes, report, primary_only=False):
    meta, d, _, raw, grid = prepare(root, minutes, PRIMARY)
    del raw
    dates = d.index[d.index.year >= min(YEARS)]
    w = reference(root, meta, dates)
    signals = targets(d, policies(pd.DataFrame({"net": w}), d).net_trim)
    pairs = [(name, "scaled" if name.endswith("_scaled") else "failure")
             for name in CANDIDATES if name != "failure"]
    replay(d, grid, signals, pairs, root, report, "duration")
    paths = pd.read_parquet(root / "duration_paths.parquet")
    end = pd.Series(grid.price[:,45], index=d.index)
    price = (end.where(grid.quantity[:,45] > 0) * d.factor).loc[FIRST:]
    action_summary(paths, price).to_csv(report / "duration_actions.csv", index=False, float_format="%.8f")
    if not primary_only:
        stats = transfer(root, minutes)
        stats.to_csv(report / "duration_transfer.csv", index=False, float_format="%.8f")
        print(stats.groupby(["model","group"]).delta.agg(["count","median"]).round(4))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--minutes", type=Path, default=MINUTES)
    p.add_argument("--report", type=Path, default=REPORT)
    p.add_argument("--primary-only", action="store_true")
    args = p.parse_args()
    run(args.root, args.minutes, args.report, args.primary_only)
