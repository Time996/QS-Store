"""Fixed-signal execution research. All calendars stop at the original 2026-12-10 cutoff."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from . import END, FIRST, MINUTES, PRIMARY, REPORT, ROOT
from .execution import tradable
from .growth_inputs import frozen_peer, frozen_primary, inputs, morning_grid, peer_windows, sessions
from .growth_review import actions, prices, stability
from .growth_signals import observe
from .ticket_book import LOOKBACK, POLICIES, TicketBook, reconcile
from .ticket_review import SCENARIOS, SIGNALS, compare, intervals, isolated, pooled_actions, same_exposure


def publish(report, key, rows):
    data = pd.DataFrame(rows)
    if not len(data):
        raise ValueError("Empty execution comparison")
    data.to_csv(report / f"ticket_{key}.csv", index=False, float_format="%.10f")


def fixed(d, style, reference, start):
    """Reconstruct the two existing rules without fitting or loading a new model."""
    flags = observe(d, style.loc[d.index]).flags.loc[start:]
    base = reference.failure.loc[start:]
    if not flags.index.equals(base.index):
        raise ValueError("Missing frozen targets")
    normal = base.eq(.55) & flags.usable
    conditional = base.mask(normal & flags.pullback, .85).mask(normal & flags.broken, .10)
    return pd.DataFrame(dict(failure=base, conditional=conditional))


def prepare(root, data, code, first, last):
    meta, style, tape = data
    if END != date(2026, 12, 10) or pd.Timestamp(last).date() > END or first > last:
        raise ValueError("Outside the locked ticket window")
    start = max(FIRST, first)
    d = sessions(root, code, style, last)
    if code == PRIMARY:
        reference = frozen_primary(root, meta, d)
    else:
        reference = frozen_peer(root, meta, d, code, first, last)
    intents = fixed(d, style, reference, start)
    if code == PRIMARY:
        saved = pd.read_parquet(root / "growth_weights.parquet", columns=list(SIGNALS))
        pd.testing.assert_frame_equal(intents, saved, check_exact=True)
    first_ix = d.index.get_loc(intents.index[0])
    warmup = d.index[max(0, first_ix - LOOKBACK)]
    grid = morning_grid(tape, code, d, warmup)
    book = TicketBook(code, d, grid, start)
    mark = prices(d, grid).reindex(book.index)
    block = d.loc[start:]
    ready = tradable(block)
    restricted = ready & block.is_st.eq(True)
    coverage = dict(days=len(book.index), missing_clock=int((~ready).sum()), restricted=int(restricted.sum()),
                    tradable=int((ready & ~restricted).sum()), missing_target=int(intents.failure.isna().sum()),
                    complete_history=int(np.isfinite(book.capacity).all(axis=1).sum()),
                    prices_1015=int(mark.notna().sum()), paired_5d=int((mark.notna() & mark.shift(-5).notna()).sum()))
    return book, intents, mark, coverage


def check_peer(prior, result, code, name):
    original = prior.loc[(code, name)]
    for key in ("days", "net", "cagr", "sharpe", "drawdown", "exposure", "turnover"):
        if not np.isclose(result[key], original[key], rtol=0., atol=1.e-9, equal_nan=True):
            raise ValueError(f"Changed peer baseline {code}/{name}/{key}")


def evaluate(book, intents, mark, code, prior):
    scores, directional, matches, years, tests = [], [], [], [], []
    diagnostics = []
    primary = code == PRIMARY
    for scenario, multiplier in SCENARIOS:
        paths = {}
        for name in SIGNALS:
            target = intents[name]
            for policy in POLICIES:
                tag = dict(model=name, policy=policy, scenario=scenario)
                path = book.route(target, policy, multiplier)
                paths[name, policy] = path
                baseline = paths[name, "all"]
                result = compare(path, baseline)
                if policy == "all":
                    reconcile(path, book.replay(target, multiplier=multiplier))
                    if scenario == "standard":
                        if primary:
                            reconcile(path, prior[prior.model.eq(name)])
                        else:
                            check_peer(prior, result, code, name)
                else:
                    paired = same_exposure(book, target, path, baseline, multiplier)
                    matches.append(dict(**tag, **paired))
                    if primary:
                        diagnostics.append(dict(**tag, **isolated(book, target, policy, path, baseline, multiplier)))
                if primary:
                    result.update(stability(path))
                    for year, part in path.groupby(path.index.year):
                        years.append(dict(**tag, year=year, **compare(part, baseline.loc[part.index])))
                scores.append(dict(**tag, **result))
                directional.extend(dict(**tag, **row) for row in actions(path, mark) if primary or row["days"] == 5)
        if primary:
            tests.extend(dict(scenario=scenario, **row) for row in intervals(paths))
    return scores, directional, matches, years, tests, diagnostics


def run(root=ROOT, minutes=MINUTES, report=REPORT, *, primary_only=False):
    if END != date(2026, 12, 10):
        raise ValueError("The frozen cutoff changed")
    report.mkdir(exist_ok=True, parents=True)
    data = inputs(root, minutes)
    book, intents, mark, coverage = prepare(root, data, PRIMARY, FIRST, END.isoformat())
    if len(book.index) != 1682 or book.index[0].date() != date(2020, 1, 2):
        raise ValueError("Changed reference period")
    prior = pd.read_parquet(root / "growth_paths.parquet")
    scores, events, matches, annual, tests, diagnostics = evaluate(book, intents, mark, PRIMARY, prior)
    for label, rows in (("scores", scores), ("actions", events), ("matches", matches), ("annual", annual),
                        ("pairs", tests), ("isolated", diagnostics)):
        publish(report, label, rows)
    columns = ["model", "policy", "cagr", "sharpe", "minima", "affected_days", "floor_saved", "delta_log_bp", "gross_delta_bp"]
    print(pd.DataFrame(scores).query("scenario=='standard'")[columns].round(5).to_string(index=False), flush=True)
    del book, prior
    if primary_only:
        return
    source = report if (report / "growth_transfer.csv").exists() else REPORT
    original = pd.read_csv(source / "growth_transfer.csv", dtype={"code": str}).set_index(["code", "model"], verify_integrity=True)
    sample = [dict(code=PRIMARY, group="primary", start=FIRST, end=END.isoformat(), **coverage)]
    peers, actions_by_name, controls = [], [], []
    for code, first, last, group in peer_windows(data[0]):
        tag = dict(code=code, group=group, start=max(FIRST, first), end=last)
        book, intents, mark, coverage = prepare(root, data, code, first, last)
        results, trades, matched, _, _, _ = evaluate(book, intents, mark, code, original)
        sample.append(dict(**tag, **coverage))
        peers.extend(dict(**tag, **row) for row in results)
        actions_by_name.extend(dict(group=group, **row) for row in trades)
        controls.extend(dict(**tag, **row) for row in matched)
        del book
        pa.default_memory_pool().release_unused()
        print("ticket", code, flush=True)
    if len(sample) != 36 or len({row["code"] for row in sample}) != 36:
        raise ValueError("The comparison window requires all 35 peers")
    publish(report, "coverage", sample)
    publish(report, "transfer", peers)
    publish(report, "peer_actions", pooled_actions(actions_by_name))
    publish(report, "peer_matches", controls)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--minutes", type=Path, default=MINUTES)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--primary-only", action="store_true")
    args = parser.parse_args()
    run(args.root, args.minutes, args.report, primary_only=args.primary_only)
