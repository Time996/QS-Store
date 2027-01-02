"""Replay the ten frozen PR 89 quarterly allocations. No network, fitting or prediction."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from ..intraday.focus_windows import DEFAULT, FOLDER, build, universe
from ..intraday.ingest import read_state
from ..intraday.sources import digest
from . import DAILY, MINUTES, REPORT, ROOT
from .focus_tape import restore_tape, stocks
from .index_review import paired
from .source import Market
from .v5_calendar import FIRST, LAST, ends, old_cost, reprice, weights
from .v5_cash import Case, marks, replay
from .v5_replay import evaluate, index_returns

PICKS = "7286e0c9c2335a8fe3e01286ad2993c32cda8098c7ab84bbf7b7ab1e7a851f27"
V6 = "1e47ba94805b7a9ea320c69f45654e66e702ab0fa1aa582963cf15764c8281ff"
PERIODS = "fb0bd04c9e5ddcaf3a1bcf4b6b5c6c38c76ae409c63492e0b5645123aa79b412"
CAP = {"high": .20, "balanced": .10}
ML = tuple(f"{algo}_{profile}" for algo in ("ridge", "gbdt", "mlp", "fusion") for profile in CAP)
MODELS = (*ML, "v6_high", "v6_balanced")


def records(folder=DEFAULT.parent):
    ml = folder / "ml_selection_picks.csv"
    v6 = folder / "composite_enhance_v6_selections.csv"
    if digest(ml) != PICKS or digest(v6) != V6:
        raise ValueError("Expected the archived PR 89 targets")
    fields = ["signal_date", "picks", "weights"]
    x = pd.read_csv(ml, usecols=[*fields, "strategy", "n_picks"], parse_dates=["signal_date"])
    y = pd.read_csv(v6, usecols=[*fields, "cycle", "profile", "selection_date", "hold_n"],
                    parse_dates=["signal_date", "selection_date"])
    y = y[y.cycle == "quarterly"]
    if not (y.selection_date <= y.signal_date).all():
        raise ValueError("Late v6 selection")
    y = y.assign(strategy="v6_"+y.profile, n_picks=y.hold_n)
    return pd.concat([x, y[x.columns]], ignore_index=True)


def targets(frame, quarters=None):
    """Check both representations of each roster. Never normalize or replace weights."""
    dates = pd.DatetimeIndex(sorted(frame.signal_date.unique()))
    if (not dates.to_period("Q").equals(pd.period_range(FIRST, periods=16, freq="Q"))
            or (quarters is not None and not dates.equals(quarters))
            or set(frame.strategy) != set(MODELS) or not frame.n_picks.eq(30).all()):
        raise ValueError("Unexpected quarterly family")
    plans = {}
    for model in MODELS:
        rows = frame[frame.strategy == model].sort_values("signal_date")
        if not pd.DatetimeIndex(rows.signal_date).equals(dates):
            raise ValueError("Missing or repeated quarterly target")
        plan = {}
        for row in rows.itertuples():
            roster = row.picks.split("|")
            names = sorted(s.upper().replace(".", "") for s in roster)
            w = weights(row.weights, CAP[model.rsplit("_", 1)[1]], names)
            if sorted(roster) != [s[:2].lower()+"."+s[2:] for s in w.index]:
                raise ValueError("Picks and allocations differ")
            plan[row.signal_date] = w
        plans[model] = plan
    return plans


def inventory(plans, base=DEFAULT):
    """The union includes future names. It is used only to locate archived observations."""
    names = {s for plan in plans.values() for w in plan.values() for s in w.index}
    original = set(universe(base))
    extra = names-original
    if (len(names), len(original), len(extra)) != (308, 183, 145):
        raise ValueError("Unexpected execution tape partition")
    return sorted(original | names), sorted(extra)


def write_plan(path, extra):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8", newline="") as f:
        f.write("picks\n"+"|".join(s[:2].lower()+"."+s[2:] for s in extra)+"\n")


def load_tapes(market, stamp, plans, minutes, folder, extra_folder):
    info, _ = read_state(minutes)
    parts = {key: row["days"] for key, row in info["shards"].items() if "days" in row}
    if info["policy"] != stamp["policy"] or parts != stamp["minute"]:
        raise ValueError("Minute and market sources differ")
    names, extra = inventory(plans)
    files = build(minutes, DEFAULT, folder)
    with TemporaryDirectory() as tmp:
        plan = Path(tmp)/"extra89.csv"
        write_plan(plan, extra)
        files.extend(build(minutes, plan, extra_folder))
    m = stocks(market, names)
    store, coverage = restore_tape(m, files)
    return m, store, coverage


def experiments():
    for model in MODELS:
        yield Case(model)
        yield Case(model, "double", costs=2.)
        yield Case(model, "thin", participation=.01)


def compare(paths, *, draws=2999):
    """One eight-comparison family. Stress tests do not participate in model selection."""
    if set(paths) != {case.key for case in experiments()}:
        raise ValueError("Missing or extra cash paths")
    pairs = []
    for model in ML:
        v6 = "v6_"+model.rsplit("_", 1)[1]
        pairs.append((model, v6, paths[model, "standard"].ret, paths[v6, "standard"].ret))
    return paired(pairs, trials=draws)


def published(path, dates):
    """Use only published aggregate quarters ending at or before the last signal."""
    if digest(path) != PERIODS:
        raise ValueError("Expected the archived PR 89 period aggregates")
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["end_date"] > dates[-1].date().isoformat():
                continue
            key = row["strategy"], pd.Timestamp(row["signal_date"]), pd.Timestamp(row["end_date"])
            if key in rows or int(row["missing_fwd"]) or int(row["n_picks"]) != 30:
                raise ValueError("Repeated or incomplete published quarter")
            rows[key] = float(row["net"]), float(row["cost"])
    if set(rows) != {(model, a, b) for model in MODELS for a, b in zip(dates[:-1], dates[1:], strict=True)}:
        raise ValueError("Mismatched published quarters")
    return rows


def missing_amount_proxy(ratios, w, amount, cost):
    """Diagnostic only. Unavailable turnover is an imperfect proxy for a NULL pctChg."""
    missing = (~np.isfinite(amount) | (amount <= 0)).sum(axis=0)
    # DuckDB greatest(1 + NULL/100, 1e-6) yields the floor. Do not feed this into the book.
    proxy = float(w @ (ratios * np.power(1.e-6, missing))) * (1.-cost) - 1.
    return dict(inactive_names=int((missing > 0).sum()), inactive_days=int(missing.sum()),
                null_proxy_net=proxy)


def reconcile(m, plans, paths, archive):
    """Separate changes in close-based returns from the subsequent execution simulation."""
    dates = ends(m.dates)[::3]
    ix = m.dates.get_indexer(dates)
    px = m.close[ix].astype(float)*m.factor[ix].astype(float)
    mark = pd.DataFrame(np.where(px > 0., px, np.nan), index=dates, columns=m.symbols)
    observed = published(archive, dates)
    expected = m.dates[(m.dates > dates[0]) & (m.dates <= dates[-1])]
    rows = []
    for model, plan in plans.items():
        repriced = reprice(mark, dates, plan, fixed=False)
        cash = paths[model, "standard"].ret
        if not cash.loc[:dates[-1]].index.equals(expected) or not np.isfinite(cash).all():
            raise ValueError("Incomplete cash history")
        old = pd.Series(dtype=float)
        for i, close_net in enumerate(repriced):
            a, b = dates[i:i+2]
            net, cost = observed[model, a, b]
            w = plan[a]
            if not (np.isfinite(net) and net > -1. and abs(old_cost(old, w)-cost) < 1.e-10):
                raise ValueError("Published cost or return mismatch")
            old = w
            ids = m.symbols.get_indexer(w.index)
            ratios = px[i+1, ids]/px[i, ids]
            proxy = missing_amount_proxy(ratios, w.to_numpy(), m.amount[ix[i]+1:ix[i+1]+1, ids], cost)
            cash_net = float((1.+cash[(cash.index > a) & (cash.index <= b)]).prod()-1.)
            rows.append(dict(model=model, signal_date=a, end_date=b, published_net=net, close_net=close_net,
                             cash_net=cash_net, close_gap=close_net-net, execution_gap=cash_net-close_net,
                             **proxy, proxy_gap=proxy["null_proxy_net"]-net))
    frame = pd.DataFrame(rows)
    totals = frame.groupby("model")[["published_net", "close_net", "cash_net"]].agg(lambda x: (1.+x).prod()-1.)
    totals = totals.assign(first=dates[0], last=dates[-1], quarters=len(dates)-1,
                           close_gap=totals.close_net-totals.published_net,
                           execution_gap=totals.cash_net-totals.close_net)
    return frame, totals.reset_index()


def run(root, daily, minutes, folder, extra_folder, report, daily_paths=None):
    market = Market(root)
    stamp = market.verify()
    for name in ("stock_basic", "index_daily"):
        if digest(daily/(name+".parquet")) != stamp["daily"][name]:
            raise ValueError("Unexpected benchmark or delisting input")
    plans = targets(records(), ends(market.dates)[::3])
    m, store, coverage = load_tapes(market, stamp, plans, minutes, folder, extra_folder)
    del market
    index = index_returns(daily/"index_daily.parquet", m.dates)
    paths, trades, audit = replay(m, store, plans, daily/"stock_basic.parquet", experiments=experiments())
    tables = evaluate(paths, trades, marks(m, store), index)
    tables["index_pairs"] = tables.pop("pairs")
    tables["pairs"] = compare(paths)
    tables["quarters"], tables["reconciliation"] = reconcile(
        m, plans, paths, DEFAULT.with_name("ml_selection_trades.csv"))
    tables.update(audit=audit, coverage=coverage)
    if len(index) != 946 or index.index[-1] != pd.Timestamp(LAST) or len(tables["actions"]) != 120:
        raise ArithmeticError("Unexpected observation count")
    if daily_paths is not None:
        pd.concat([v[["ret", "exposure"]].rename_axis("date").reset_index().assign(model=k, scenario=s)
                   for (k, s), v in paths.items()], ignore_index=True).to_parquet(daily_paths, index=False)
    report.mkdir(exist_ok=True, parents=True)
    for name, frame in tables.items():
        frame.to_csv(report / ("ml_cash_"+name+".csv"), index=False, float_format="%.9f")
    f = tables["results"]
    print(f.loc[f.scenario == "standard", ["model", "annual", "sharpe", "drawdown", "turnover",
                                          "exposure", "fees"]].round(5).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--daily", type=Path, default=DAILY)
    p.add_argument("--minutes", type=Path, default=MINUTES)
    p.add_argument("--folder", type=Path, default=FOLDER)
    p.add_argument("--extra-folder", type=Path, default=FOLDER.parent/"focus89")
    p.add_argument("--report", type=Path, default=REPORT)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--write-plan", type=Path, help="Only write the private incremental roster and exit")
    modes.add_argument("--daily-paths", type=Path, help="Optional local research Parquet, do not publish")
    args = vars(p.parse_args())
    plan_path = args.pop("write_plan")
    if plan_path is not None:
        write_plan(plan_path, inventory(targets(records()))[1])
    else:
        run(**args)
