"""Compare turnover, diversification and volatility budgets on the same rolling forecasts."""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..signal_quality import sharpe
from ..timing.evaluate import drawdown
from . import DAILY, REPORT, ROOT
from .attribution import audit, liquidity
from .portfolio import Policy, pairing, replay, selection, statistics
from .predictive import panel
from .source import Market


@dataclass(frozen=True)
class RiskPolicy(Policy):
    # Bucket quotas are targets, not ex-post constraints on the held stocks.
    bucket: str = ""
    replacements: int | None = None
    budget: str = ""


def policies(signal):
    return (
        RiskPolicy(signal, signal),
        RiskPolicy(signal+"_500", signal, retain=500),
        RiskPolicy(signal+"_300", signal, count=300, retain=600),
        RiskPolicy(signal+"_slow", signal, replacements=20),
        RiskPolicy(signal+"_size", signal, bucket="size"),
        RiskPolicy(signal+"_amount", signal, bucket="amount"),
        RiskPolicy(signal+"_both", signal, bucket="both"),
        RiskPolicy(signal+"_scaled", signal, budget="scaled"),
        RiskPolicy(signal+"_vol", signal, budget="vol"),
    )


CANDIDATES = (RiskPolicy("stable", "stable"), RiskPolicy("equal", "equal"),
              *policies("fusion"), *policies("network"))
CODES = ("000001", "000300", "000905", "399001", "399006")


def load_indices(path, dates):
    x = pd.read_parquet(path, columns=["date", "index_code", "close"])
    x["date"] = pd.to_datetime(x.date)
    f = x.loc[x.date <= dates[-1]].pivot(index="date", columns="index_code", values="close")
    f = f.loc[:, list(CODES)].reindex(dates)
    if f["000001"].isna().any() or (f <= 0).any().any():
        raise ValueError("Missing Shanghai close or invalid prices")
    return f.pct_change(fill_method=None)


def budgets(returns):
    """The allowance on t depends only on closes observed through t-1."""
    r = returns.shift(1)
    sigma = .5 * (r.rolling(20).std() + r.rolling(60).std()) * np.sqrt(252)
    return (.15 / sigma.clip(lower=.01)).clip(lower=.35, upper=1.)


def quotas(groups, count):
    """Proportional allocation with largest remainders and deterministic ties."""
    if count < 1 or len(groups) < 1:
        raise ValueError("Empty quota")
    g, n = np.unique(groups, return_counts=True)
    count = min(count, n.sum())
    units, frac = np.divmod(n * count, n.sum())
    allocation = np.lexsort((g, -frac))[:count - units.sum()]
    units[allocation] += 1
    return dict(zip(g, units))


def stratified(f, policy, held):
    if not policy.bucket or policy.bucket not in ("size", "amount", "both"):
        raise ValueError("Unknown stratum")
    ids = f.sid.to_numpy(dtype=int)
    x = f[policy.signal].to_numpy()
    if (len(np.unique(ids)) != len(ids) or
            not np.isfinite(f[[policy.signal, "size", "adv"]].to_numpy()).all()):
        raise ValueError("Bad ranking pool")
    # Rank security IDs as a deterministic tiebreaker, never future returns.
    def quintile(v):
        order = np.lexsort((ids, np.asarray(v)))
        return np.argsort(order) * 5 // len(order)
    size, activity = quintile(f["size"]), quintile(f.adv)
    groups = {"size": size, "amount": activity, "both": 5*size+activity}[policy.bucket]
    picks = []
    for k, places in quotas(groups, policy.count).items():
        if places == 0:
            continue
        idx = np.flatnonzero(groups == k)
        top = idx[np.lexsort((ids[idx], -x[idx]))][:math.ceil(places*policy.retain/policy.count)]
        old = top[held[ids[top]] > 0]
        new = top[held[ids[top]] == 0]
        picks.extend(np.concatenate((old, new))[:places])
    # Cash rationing follows global rank, not the order of groups.
    return {int(ids[i]): .99/policy.count for i in sorted(picks, key=lambda i: (-x[i], ids[i]))}


def select(f, policy, held, symbols):
    if policy.bucket:
        return stratified(f, policy, held)
    if policy.replacements is not None:
        if not 0 <= policy.replacements <= policy.count or f.sid.duplicated().any():
            raise ValueError("Invalid replacement limit")
        ranked = f.sort_values([policy.signal, "sid"], ascending=[False, True]).sid.to_numpy(dtype=int)
        # Retain the best eligible incumbents first. A forced exit releases a slot.
        keep = set(ranked[held[ranked] > 0][:policy.count - policy.replacements])
        for j in ranked:
            if len(keep) >= policy.count:
                break
            keep.add(j)
        return {int(j): .99/policy.count for j in ranked if j in keep}
    target = selection(f, policy, held, symbols)
    if not policy.budget:
        return target
    scale = .65 if policy.budget == "scaled" else float(f.allowance.iloc[0])
    if policy.budget not in ("scaled", "vol") or not 0 < scale <= 1:
        raise ValueError("Risk budget unavailable")
    return {j: v*scale for j,v in target.items()}


def versus_indices(paths, benchmarks):
    curves = paths.pivot(index="date", columns="model", values="ret")
    records = []
    for code in CODES:
        b = benchmarks[code].reindex(curves.index)
        start = b.first_valid_index()
        if start is None or b.loc[start:].isna().any() or curves.isna().any().any():
            raise ValueError("Benchmark gap in common interval")
        b = b.loc[start:]
        base = (1+b).prod()
        for k, x in curves.loc[start:].items():
            er = x-b
            beta = x.cov(b)/b.var()
            net = (1+x).prod()
            records.append(dict(code=code, model=k, first=start, last=b.index[-1], n=len(b),
                                bench_net=base-1, bench_annual=base**(252/len(b))-1,
                                bench_sharpe=float(sharpe(b)), bench_dd=drawdown(b.to_numpy()),
                                net=net-1, annual=net**(252/len(x))-1, sharpe=float(sharpe(x)),
                                dd=drawdown(x.to_numpy()), beta=beta, relative=net/base-1,
                                annual_spread=net**(252/len(b))-base**(252/len(b)),
                                ir=np.sqrt(252)*er.mean()/er.std()))
    return pd.DataFrame(records)


def compare(paths, schemes):
    pairs = [(p.key, p.signal) for p in schemes if p.signal in ("fusion", "network") and p.key != p.signal]
    pairs.extend((name+"_vol", name+"_scaled") for name in ("fusion", "network"))
    return pairing(paths, pairs)


def summarize(paths):
    records = []
    for name, x in paths.groupby("model", sort=False):
        f = x.set_index("date")
        records.append(dict(model=name, **statistics(f), recent=float(sharpe(f.ret[f.index.year >= 2025])),
                            without_2024=float(sharpe(f.ret[f.index.year != 2024])),
                            worst_year=((1+f.ret).groupby(f.index.year).prod()-1).min()))
    return pd.DataFrame(records)


def inputs(root, daily):
    m = Market(root)
    meta = m.verify()
    from ..intraday.sources import digest
    for field in ("stock_basic", "index_daily"):
        if digest(daily / (field + ".parquet")) != meta["daily"][field]:
            raise ValueError("Changed daily inputs")
    benchmarks = load_indices(daily/"index_daily.parquet", m.dates)
    scores = panel(root, m)
    scores["allowance"] = budgets(benchmarks["000001"]).to_numpy()[scores.t]
    return m, scores, benchmarks


def run(root, daily, report):
    m, scores, benchmarks = inputs(root, daily)
    basic = daily/"stock_basic.parquet"
    paths, trades = replay(m, basic, scores, CANDIDATES, "p1010", 1., .01, keep=True, selector=select)
    paths.to_parquet(root/"risk.parquet", compression="zstd", index=False)
    portfolio = summarize(paths)
    audited, _ = audit(m, pd.read_parquet(basic), paths, trades)
    info = audited.merge(liquidity(m, trades, scores), on="model", validate="one_to_one")
    result = portfolio.merge(info, on="model", validate="one_to_one")
    report.mkdir(parents=True, exist_ok=True)
    for key, table in (("risk", result), ("risk_pairs", compare(paths, CANDIDATES)),
                       ("risk_indices", versus_indices(paths, benchmarks))):
        table.to_csv(report/(key+".csv"), index=False, float_format="%.9f")
    print(result[["model","sharpe","annual","drawdown","turnover","exposure","below_100m",
                  "recent","without_2024"]].round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--daily", type=Path, default=DAILY)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    run(args.root, args.daily, args.report)
