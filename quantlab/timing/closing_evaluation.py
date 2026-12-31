"""Walk-forward tests of a next-day screen, using identical ledgers and observed fills."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..research_review import stationary
from ..signal_quality import sharpe
from . import CORE, END, FIRST, MINUTES, PRIMARY, REPORT, ROOT
from .closing_model import VARIANTS, history, walk
from .growth import SCENARIOS
from .growth_book import GrowthBook
from .growth_inputs import inputs, morning_grid, peer_windows, frozen_peer, frozen_primary
from .growth_review import actions, match, stability, stats


def next_targets(p, calendar):
    if not p.index.is_unique or not p.index.is_monotonic_increasing or not p.index.isin(calendar).all():
        raise ValueError("Unexpected score dates")
    if not p.dropna().between(0, 1).all():
        raise ValueError("Invalid closing score")
    # Shift on the full exchange clock. Never carry a Friday forecast through a missing Monday.
    known = p.reindex(calendar).shift(1)
    targets = pd.Series(.50, index=calendar).mask(known >= .55, .80).mask(known <= .45, .20)
    return targets.where(known.notna()).loc[FIRST:]


def changes(target, price):
    """Count changes of forecast class separately from orders that actually got filled."""
    prior = target.ffill().shift(1)
    event = target.notna() & target.ne(prior)
    move = price.shift(-5)/price-1
    row = dict(signals=int(target.notna().sum()), days=len(target),
               neutral=int(target.eq(.5).sum()), distinct=int(event.sum()))
    for label, weight, side in (("strong", .8, 1), ("weak", .2, -1)):
        sample = event & target.eq(weight)
        x = side*move[sample].dropna()
        row.update({label+"_days": int((target == weight).sum()), label+"_calls": int(sample.sum()),
                    label+"_scored": len(x), label+"_hits": int((x > 0).sum())})
    return row


def compare(paths, draws=1999):
    """All 18 exposure matches share the same time blocks and multiplicity correction."""
    first = next(iter(paths.values()))[0].index
    ix = stationary(len(first), 20, draws)
    summary, errors = [], []
    for (code, name), (x, b) in paths.items():
        if not first.equals(x.index) or not first.equals(b.index):
            raise ValueError("Different clocks")
        point = float(sharpe(x)-sharpe(b))
        boot = sharpe(x.to_numpy()[ix])-sharpe(b.to_numpy()[ix])
        if not np.isfinite(boot).all():
            raise ArithmeticError("Degenerate paired block")
        errors.append(boot-point)
        lo, hi = np.quantile(boot, [.025, .975])
        summary.append(dict(code=code, model=name, delta=point, lo=lo, hi=hi))
    extreme = np.max(np.abs(errors), axis=0)
    width = np.quantile(extreme, .95)
    return pd.DataFrame([dict(**r, sim_lo=r["delta"]-width, sim_hi=r["delta"]+width,
                              p=(1+(extreme >= abs(r["delta"])).sum())/(draws+1)) for r in summary])


def run(root, minutes, report):
    sample = history(root)
    predictions, traces = [], []
    for variant in VARIANTS:
        # The first morning in 2020 receives the last valid calendar session of 2019.
        p, t = walk(sample, variant, range(2019, END.year+1))
        predictions.append(p)
        traces.append(t)
    frame = pd.concat(predictions)
    meta, _, tape = inputs(root, minutes)
    peers = {c:(first, last) for c, first, last, _ in peer_windows(meta) if c in CORE}
    results, effects, events, counts, yearly, paths = [], {}, [], [], [], []
    for code, d in sample.items():
        grid = morning_grid(tape, code, d)
        raw = frame.loc[frame.code == code].pivot(index="date", columns="model", values="score")
        goal = {key: next_targets(raw[key], d.index) for key in VARIANTS}
        plan = pd.DataFrame(goal)
        if not plan.notna().eq(plan.joint.notna(), axis=0).all().all():
            raise ValueError("Ablations on different dates")
        plan["half"] = .5
        old = frozen_primary(root, meta, d) if code == PRIMARY else frozen_peer(root, meta, d, code, *peers[code])
        plan["failure"] = old.failure.reindex(plan.index)
        price = (d.px606*d.factor).where((d.px606 > 0) & (d.qty606 > 0)
                   & d.flags606.fillna(33).astype(int).map(lambda n: (n & 33) == 0)).reindex(plan.index)
        for variant in VARIANTS:
            counts.append(dict(code=code, model=variant, **changes(plan[variant], price)))
        for scenario, duration, delay, fee, cfg in SCENARIOS:
            if scenario not in ("ten", "double", "delay", "thin"):
                continue
            ledger = GrowthBook(code, d, grid, FIRST, minutes=duration, delay=delay, cfg=cfg)
            for key, target in plan.items():
                path = ledger.replay(target, multiplier=fee)
                row = dict(code=code, scenario=scenario, model=key, **stats(path), **stability(path))
                if scenario == "ten":
                    for year, part in path.groupby(path.index.year):
                        yearly.append(dict(code=code, year=year, model=key, **stats(part)))
                    for a in actions(path, price):
                        if a["days"] == 5:
                            events.append(dict(code=code, model=key, **a, fill_coverage=a["filled"]/len(path),
                                               sample_coverage=a["orders"]/len(path), scored_coverage=a["priced"]/len(path)))
                    if key in VARIANTS:
                        control, ref = match(ledger, path, target, "exposure")
                        effects[code, key] = path.ret, control.ret
                        row.update({"ref_"+k: v for k, v in ref.items() if k not in ("metric", "desired")})
                        path["matched_ret"] = control.ret
                    paths.append(path.assign(code=code, model=key))
                results.append(row)
        print("ledger", code, len(plan), flush=True)
    summary = pd.DataFrame(results)
    pairs = compare(effects)
    report.mkdir(exist_ok=True, parents=True)
    for name, data in (("results", summary), ("training", pd.concat(traces)),
                       ("years", pd.DataFrame(yearly)), ("pairs", pairs),
                       ("actions", pd.DataFrame(events)), ("coverage", pd.DataFrame(counts))):
        data.to_csv(report/f"closing_{name}.csv", index=False, float_format="%.9f")
    pd.concat(paths).to_parquet(root/"closing_paths.parquet", compression="zstd")
    print(summary.query("scenario=='ten' and code==@PRIMARY")[
        ["model", "cagr", "sharpe", "drawdown", "ref_cagr", "ref_sharpe", "exposure", "turnover"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--minutes", type=Path, default=MINUTES)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    run(args.root, args.minutes, args.report)
