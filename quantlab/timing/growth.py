"""Replay causal single-name allocation with a dated tariff and matched account controls."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pyarrow as pa

from . import END, FIRST, MINUTES, PRIMARY, REPORT, ROOT
from .execution import Assumptions
from .growth_book import GrowthBook, parity
from .growth_inputs import frozen_peer, frozen_primary, inputs, morning_grid, peer_windows, sessions
from .growth_review import actions, archive, attribution, coverage, intervals, match, prices, stability, stats
from .growth_signals import MODELS, observe, targets

BASE = Assumptions()
SCENARIOS = (
    ("ten", 10, 6, 1., BASE),
    ("double", 10, 6, 2., BASE),
    ("delay", 10, 16, 1., BASE),
    ("one", 1, 6, 1., BASE),
    ("thin", 10, 6, 1., replace(BASE, minute_fraction=.01)),
    ("large", 10, 6, 1., replace(BASE, capital=10_000_000)),
)


def publish(report, key, rows):
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError(f"No results for {key}")
    frame.to_csv(report / f"growth_{key}.csv", index=False, float_format="%.10f")


def decisions(d, style, frozen, start):
    from .growth_model import walk

    state = observe(d, style.loc[d.index])
    predictions, audit = walk(d, state, start)
    signals = targets(state, frozen, predictions.weight)
    return signals, predictions, audit, state.flags.reindex(signals.index)


def evaluate(d, grid, signals, flags, root, report):
    scores, annual, controls, events, attribution_rows = [], [], [], [], []
    base, legacy = {}, {}
    mark = prices(d, grid)
    for scenario, minutes, delay, multiplier, cfg in SCENARIOS:
        book = GrowthBook(PRIMARY, d, grid, FIRST, minutes=minutes, delay=delay, cfg=cfg)
        for name, intent in signals.items():
            path = book.replay(intent, multiplier=multiplier)
            scores.append(dict(model=name, scenario=scenario, **stats(path), **stability(path)))
            if scenario != "ten":
                continue
            base[name] = path
            legacy[name] = book.replay(intent, legacy=True).ret
            for year, part in path.groupby(path.index.year):
                annual.append(dict(model=name, year=year, **stats(part)))
            events.extend(dict(model=name, **record) for record in actions(path, mark))
            for key, frozen in (("constant", None), ("fixed_normal", signals.failure)):
                if frozen is not None and name not in ("adaptive", "conditional", "deep"):
                    continue
                for metric in ("exposure", "volatility"):
                    control, comparison = match(book, path, intent, metric, frozen=frozen)
                    controls.append(dict(model=name, control=key, **comparison))
                    if metric == "exposure" and frozen is None:
                        path["matched_ret"] = control.ret
        print("growth", scenario, flush=True)
    for name, path in base.items():
        attribution_rows.extend(dict(model=name, **row) for row in attribution(path, base["failure"], flags))
    paths = pd.concat([path.assign(model=name) for name, path in base.items()])
    paths.to_parquet(root / "growth_paths.parquet", compression="zstd")
    publish(report, "scores", scores)
    publish(report, "annual", annual)
    publish(report, "matches", controls)
    publish(report, "actions", events)
    publish(report, "parts", attribution_rows)
    fee_paths = pd.DataFrame({name: path.ret for name, path in base.items()})
    source = report if (report / "duration_all_register.csv").exists() else REPORT
    old_paths = archive(root, source, pd.DataFrame(legacy))
    tests = pd.concat([intervals(frame, current=MODELS).assign(fees=key)
                       for key, frame in (("dated", fee_paths), ("legacy_archive", old_paths))])
    publish(report, "pairs", tests)
    columns = ["model", "cagr", "sharpe", "drawdown", "exposure", "recent", "excluding_2024"]
    print(pd.DataFrame(scores).query("scenario == 'ten'")[columns].round(4).to_string(index=False), flush=True)


def transfer(root, meta, style, tape):
    """Use the original cohort boundaries. Each account starts with cash, even in a partial cohort."""
    rows, comparisons, coverage_rows, directional = [], [], [], []
    for code, first, last, group in peer_windows(meta):
        start = max(FIRST, first)
        d = sessions(root, code, style, last)
        frozen = frozen_peer(root, meta, d, code, first, last)
        signals, _, audit, flags = decisions(d, style, frozen, start)
        book = GrowthBook(code, d, morning_grid(tape, code, d, start), start, minutes=10)
        tag = dict(code=code, start=start, end=last, group=group)
        coverage_rows.append(dict(**tag, **coverage(d, book.grid, signals, flags, audit)))
        mark = prices(d, book.grid)
        records = {}
        for name, intent in signals.items():
            path = book.replay(intent)
            records[name] = stats(path)
            if name in ("adaptive", "conditional"):
                for metric in ("exposure", "volatility"):
                    _, ref = match(book, path, intent, metric, frozen=signals.failure)
                    comparisons.append(dict(**tag, model=name, control="fixed_normal", **ref,
                                            delta_cagr=records[name]["cagr"] - ref["cagr"],
                                            delta_sharpe=records[name]["sharpe"] - ref["sharpe"]))
            if name in ("failure", "adaptive", "conditional", "lifted"):
                directional.extend(dict(group=group, model=name, **r) for r in actions(path, mark) if r["days"] == 5)
        for name, result in records.items():
            control = "failure" if name in ("adaptive", "conditional", "failure", "lifted", "boost5") else "half"
            ref = records[control]
            rows.append(dict(**tag, model=name, control=control,
                             delta_cagr=result["cagr"] - ref["cagr"], delta_sharpe=result["sharpe"] - ref["sharpe"],
                             fits=audit.fits.sum(), fallback_days=audit.fallback_days.sum(),
                             **{k: result[k] for k in ("days", "net", "cagr", "sharpe", "drawdown", "exposure", "turnover")}))
        del book
        pa.default_memory_pool().release_unused()
        print("growth transfer", code, start, flush=True)
    groups = ["group", "model", "days", "side", "sample"]
    totals = ["requested", "filled", "blocked", "orders", "censored", "quote_missing", "priced",
              "flat", "hits", "base_priced", "base_hits"]
    summary = pd.DataFrame(directional).groupby(groups, as_index=False)[totals].sum()
    summary["hit"] = summary.hits / summary.priced.where(summary.priced > 0)
    summary["unconditional"] = summary.base_hits / summary.base_priced.where(summary.base_priced > 0)
    summary["lift"] = summary.hit - summary.unconditional
    return pd.DataFrame(rows), comparisons, coverage_rows, summary


def run(root=ROOT, minutes=MINUTES, report=REPORT, *, primary_only=False):
    report.mkdir(parents=True, exist_ok=True)
    meta, style, tape = inputs(root, minutes)
    d = sessions(root, PRIMARY, style, END.isoformat())
    grid = morning_grid(tape, PRIMARY, d)
    if d.loc[FIRST:].index[0] != pd.Timestamp("2020-01-02") or len(d.loc[FIRST:]) != 1682:
        raise ValueError("Primary sample differs from the frozen protocol")
    frozen = frozen_primary(root, meta, d)
    checked = parity(GrowthBook(PRIMARY, d, grid, FIRST, minutes=10),
                     pd.read_parquet(root / "duration_paths.parquet"), frozen)
    publish(report, "parity", checked)
    print("growth parity", len(checked), flush=True)
    signals, predictions, audit, flags = decisions(d, style, frozen, FIRST)
    primary = dict(code=PRIMARY, start=FIRST, end=END.isoformat(), group="primary",
                   **coverage(d, grid, signals, flags, audit))
    publish(report, "training", audit)
    signals.to_parquet(root / "growth_weights.parquet", compression="zstd")
    predictions.join(flags).to_parquet(root / "growth_decisions.parquet", compression="zstd")
    evaluate(d, grid, signals, flags, root, report)
    del grid
    if not primary_only:
        peers, comparisons, peer_coverage, summary = transfer(root, meta, style, tape)
        publish(report, "transfer", peers)
        publish(report, "peer_matches", comparisons)
        publish(report, "peer_actions", summary)
        publish(report, "coverage", [primary, *peer_coverage])
        print(peers.loc[peers.model.eq("adaptive")].groupby("group")[["delta_cagr", "delta_sharpe"]].median())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--minutes", type=Path, default=MINUTES)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--primary-only", action="store_true")
    args = parser.parse_args()
    run(args.root, args.minutes, args.report, primary_only=args.primary_only)
