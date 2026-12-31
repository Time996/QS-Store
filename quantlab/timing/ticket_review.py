"""Paired comparisons for preplanned child-order execution under unchanged signals."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..research_review import stationary
from ..signal_quality import sharpe
from .growth_review import cagr, stats
from .ticket_book import POLICIES

SIGNALS = ("failure", "conditional")
SCENARIOS = (("standard", 1.), ("double", 2.))


def costs(path):
    """Daily log-return identity conditional on the actual fills and starting cash."""
    net = np.log1p(path.ret)
    no_floor = np.log1p(path.ret + path.floor_fraction)
    gross = np.log1p(path.ret + path.fee_fraction)
    return pd.DataFrame(dict(net=net, gross=gross, floor=no_floor - net, other=gross - no_floor))


def compare(path, baseline):
    if not path.index.equals(baseline.index):
        raise ValueError("Unpaired ticket outcomes")
    delta = (costs(path) - costs(baseline)).mean() * 252 * 10_000
    if not np.isclose(delta.net, delta.gross - delta.floor - delta.other, atol=1.e-8, rtol=0.):
        raise ArithmeticError("Costs do not explain the account difference")
    return dict(delta_cagr=float(cagr(path.ret) - cagr(baseline.ret)),
                delta_sharpe=float(sharpe(path.ret) - sharpe(baseline.ret)),
                delta_log_bp=delta.net, gross_delta_bp=delta.gross, floor_saved_bp=-delta.floor,
                other_saved_bp=-delta.other, floor_cost=path.floor_cost.sum(),
                floor_saved=baseline.floor_cost.sum() - path.floor_cost.sum(),
                planned_days=int(path.planned.gt(0).sum()), planned_slots=int(path.planned.sum()),
                affected_days=int(path.removed.gt(0).sum()), skipped_slots=int(path.removed.sum()),
                changed_fill_days=int(path.am_fill.ne(baseline.am_fill).sum()),
                requested_shares=int(path.am_order.abs().sum()), filled_shares=int(path.am_fill.abs().sum()),
                **stats(path))


def same_exposure(book, intent, path, baseline, multiplier):
    """Ex-post attribution. Only the all-minute control's normal 55% level may move."""
    if not path.index.equals(book.index) or not intent.index.equals(book.index) or not path.index.equals(baseline.index):
        raise ValueError("Inconsistent matching clocks")
    wanted = path.exposure.mean()
    lower, level, upper = .11, .55, 1.
    best, smallest = None, np.inf
    candidate = baseline
    for _ in range(16):
        observed = candidate.exposure.mean()
        error = abs(observed - wanted)
        if error < smallest:
            smallest = error
            best = dict(level=level, desired=wanted, achieved=observed, error=error,
                        matched_cagr=float(cagr(candidate.ret)), matched_sharpe=float(sharpe(candidate.ret)),
                        excess_cagr=float(cagr(path.ret) - cagr(candidate.ret)),
                        excess_sharpe=float(sharpe(path.ret) - sharpe(candidate.ret)))
        if error < .0001 or not intent.eq(.55).any():
            break
        if observed < wanted:
            lower = level
        else:
            upper = level
        level = (lower + upper) / 2
        candidate = book.replay(intent.mask(intent.eq(.55), level), multiplier=multiplier)
    if best is None:
        raise ValueError("No feasible control")
    return best


def isolated(book, intent, policy, path, baseline, multiplier):
    """Attribute the daily execution change holding the opening account and parent fixed."""
    same_start = book.route(intent, policy, multiplier, anchor=baseline)
    direct = costs(same_start) - costs(baseline)
    affected = same_start.removed.gt(0)
    changed = same_start.am_fill.ne(baseline.am_fill)
    if changed[~affected].any() or not np.allclose(direct.loc[~affected], 0., rtol=0., atol=1.e-12):
        raise ArithmeticError("Unexplained difference when every needed minute was available")
    annual = 252 * 10_000 / len(path)
    annual_direct = annual * direct.net.sum()
    actual = annual * (np.log1p(path.ret) - np.log1p(baseline.ret)).sum()
    return dict(days=len(path), parents=int(baseline.am_order.ne(0).sum()), affected=int(affected.sum()),
                same_quantity=int((affected & ~changed).sum()), changed_quantity=int(changed.sum()),
                smaller_fill=int(same_start.am_fill.abs().lt(baseline.am_fill.abs()).sum()),
                larger_fill=int(same_start.am_fill.abs().gt(baseline.am_fill.abs()).sum()),
                floor_saved=(baseline.floor_cost - same_start.floor_cost).sum(),
                same_quantity_gross_bp=annual * direct.gross[~changed].sum(),
                changed_quantity_gross_bp=annual * direct.gross[changed].sum(),
                floor_saved_bp=-annual * direct.floor.sum(), other_saved_bp=-annual * direct.other.sum(),
                direct_log_bp=annual_direct, subsequent_log_bp=actual - annual_direct, path_log_bp=actual)


def intervals(paths, reps=1999):
    """The four comparisons share every draw of stationary blocks, including both baselines."""
    from .selection import frequencies, resample

    names = [(model, policy) for model in SIGNALS for policy in POLICIES]
    days = paths[names[0]].index
    if (not days.is_unique or not days.is_monotonic_increasing or len(days) < 20
            or any(not paths[key].index.equals(days) for key in names)):
        raise ValueError("Need synchronized daily ledgers")
    y = np.column_stack([paths[key].ret.to_numpy() for key in names])
    weights = frequencies(stationary(len(y), 20, repetitions=reps), len(y))
    comparisons = [(i, names.index((model, "all"))) for i, (model, policy) in enumerate(names) if policy != "all"]
    trial, control = np.asarray(comparisons).T
    rows = []
    for metric, point, simulations in (("cagr", cagr(y), np.expm1(252 * (weights @ np.log1p(y)))),
                                       ("sharpe", sharpe(y.T), resample(y, weights)[2])):
        shift = point[trial] - point[control]
        samples = simulations[:, trial] - simulations[:, control]
        errors = samples - shift
        width = np.quantile(np.abs(errors).max(axis=1), .95)
        lo, hi = np.quantile(samples, [.025, .975], axis=0)
        for j, ix in enumerate(trial):
            model, policy = names[ix]
            rows.append(dict(model=model, policy=policy, metric=metric, delta=shift[j],
                             low=lo[j], high=hi[j], simultaneous_low=shift[j] - width,
                             simultaneous_high=shift[j] + width, draws=reps, block=20,
                             unadjusted=(1 + (errors[:, j] >= shift[j]).sum()) / (reps + 1),
                             family_p=(1 + (errors.max(axis=1) >= shift[j]).sum()) / (reps + 1)))
    return rows


def pooled_actions(rows):
    group = ["group", "model", "scenario", "policy", "days", "side", "sample"]
    counts = ["requested", "filled", "blocked", "orders", "censored", "quote_missing", "priced", "flat",
              "hits", "base_priced", "base_hits"]
    summary = pd.DataFrame(rows).groupby(group, as_index=False)[counts].sum()
    summary["hit"] = summary.hits / summary.priced.where(summary.priced > 0)
    summary["unconditional"] = summary.base_hits / summary.base_priced.where(summary.base_priced > 0)
    summary["lift"] = summary.hit - summary.unconditional
    return summary
