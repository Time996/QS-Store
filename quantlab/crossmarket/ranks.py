"""Within-clock positions and diagnostics. The feature direction is learned before 2020."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..intraday.sources import digest
from ..research_review import stationary
from . import FIRST, REPORT, ROOT
from .signals import FACTORS, VALUATION, clocks, verify
from .source import Market

HORIZONS = (5, 20)
TECHNICAL = tuple(k for k in FACTORS if k not in VALUATION)


def sections(t):
    if not len(t) or (np.diff(t) < 0).any():
        raise ValueError("Expected sorted nonempty observations")
    bounds = np.r_[0, np.flatnonzero(t[1:] != t[:-1]) + 1, len(t)]
    return [slice(a, b) for a, b in zip(bounds[:-1], bounds[1:], strict=True)]


def center(x):
    """Centered percentile, finite-only, with average ranks for ties."""
    a = pd.DataFrame(x)
    numbers = a.count().replace(0, np.nan)
    return ((a.rank(method="average") - .5) * (2 / numbers) - 1).to_numpy(dtype=np.float32)


def rank_all(data):
    cols = [*FACTORS, "r5", "r20"]
    data = data.sort_values(["t", "sid"]).reset_index(drop=True)
    t = data.t.to_numpy()
    rows = data[cols].to_numpy(dtype=np.float32, copy=True)
    for sl in sections(t):
        rows[sl] = center(rows[sl])
    keys = data.drop(columns=list(FACTORS))
    return pd.concat([keys, pd.DataFrame(rows, columns=[*FACTORS, "y5", "y20"])], axis=1)


def split(m, t, year, horizon=20):
    """Weekly estimation and all decision clocks for this calendar year."""
    now = m.dates.searchsorted(pd.Timestamp(year, 1, 1))
    later = m.dates.searchsorted(pd.Timestamp(year + 1, 1, 1))
    weeks = ~m.dates.to_period("W-FRI").duplicated()
    train = (t + horizon < now) & weeks[t]
    test = (t >= now) & (t < later)
    return train, test


def rank_ic(x, y):
    """Pairwise complete correlation. The target rank is relative to the full pool."""
    keep = np.isfinite(x)
    a = np.where(keep, x, 0.)
    b = np.where(keep, y[:, None], 0.)
    count = keep.sum(axis=0).clip(min=1)
    cov = (a * b).sum(axis=0) - a.sum(axis=0) * b.sum(axis=0) / count
    var = [(z**2).sum(axis=0) - z.sum(axis=0)**2 / count for z in (a, b)]
    denom = np.sqrt(np.maximum(0., var[0] * var[1]))
    return cov / np.where(denom > 1.e-9, denom, np.nan)


def direction(m, data, horizon):
    t = data.t.to_numpy()
    train, _ = split(m, t, int(FIRST[:4]), horizon)
    x = data.loc[train, list(TECHNICAL)].to_numpy(dtype=float)
    y = data.loc[train, f"y{horizon}"].to_numpy(dtype=float)
    if not np.isfinite(y).all():
        raise ValueError("Missing training outcomes")
    stats = np.array([rank_ic(x[s], y[s]) for s in sections(t[train])])
    mu = np.nanmean(stats, axis=0)
    if not np.isfinite(mu).all():
        raise ValueError("No valid train observations for a factor")
    return mu, np.where(mu < 0, -1., 1.)


def cross_diagnostics(x, y, ret, size):
    """Right tail versus the entire eligible pool and a size quintile control."""
    n = len(y)
    if n < 5 or not np.isfinite(ret).all() or not np.isfinite(y).all() or not np.isfinite(size).all():
        raise ValueError("Unusable cross-section labels")
    valid = np.isfinite(x)
    q = np.floor((x + 1.) * 2.5)
    groups = np.floor((size + 1.) * 2.5).clip(0, 4).astype(int)
    mean = np.bincount(groups, weights=ret, minlength=5) / np.bincount(groups, minlength=5).clip(min=1)
    def avg(mask, values):
        count = mask.sum(axis=0)
        return (mask.T @ values) / np.where(count > 0, count, np.nan)
    top, bottom = q == 4, q == 0
    pool = ret.mean()
    record = dict(ic=rank_ic(x, y), coverage=valid.mean(axis=0), pool=np.full(x.shape[1], pool),
                  high=avg(top, ret)-pool, low=avg(bottom, ret)-pool,
                  size_adj=avg(top, ret-mean[groups]), positive=avg(top, (ret > 0).astype(float)))
    for k in range(5):
        record[f"q{k+1}"] = avg(q == k, ret)
    return record


def daily_stats(m, data, horizon, value=False):
    factors = VALUATION if value else TECHNICAL
    if value:
        # No P/E or P/B before May 2021. Test the explicit high-yield orientation.
        mu, signs = np.full(len(factors), np.nan), np.ones(len(factors))
    else:
        mu, signs = direction(m, data, horizon)
    t = data.t.to_numpy()
    week = ~m.dates.to_period("W-FRI").duplicated()
    start = "2021-05-18" if value else FIRST
    test = (m.dates[t] >= start) & week[t] & (t + horizon < len(m.dates))
    subset = data.loc[test]
    rows = []
    for sl in sections(t[test]):
        block = subset.iloc[sl]
        values = cross_diagnostics(block[list(factors)].to_numpy(dtype=float) * signs,
                                   block[f"y{horizon}"].to_numpy(dtype=float),
                                   block[f"r{horizon}"].to_numpy(dtype=float), block["size"].to_numpy())
        stamp = m.dates[block.t.iloc[0]]
        rows.append(pd.DataFrame(dict(factor=factors, date=stamp, horizon=horizon, train_ic=mu,
                                      family="valuation" if value else "price_volume",
                                      sign=signs.astype(int), **values)))
    return pd.concat(rows, ignore_index=True)


def bounds(panel):
    """Average 13-week blocks. Studentization is not implied by the max-difference band."""
    if panel.isna().any().any():
        raise ValueError("Incomplete factor schedule")
    ix = stationary(len(panel), 13, repetitions=4999)
    counts = np.zeros((len(ix), len(panel)), dtype=np.float32)
    np.add.at(counts, (np.arange(len(ix))[:, None], ix), 1. / len(panel))
    values = panel.to_numpy()
    mu = values.mean(axis=0)
    centered = counts @ values - mu
    lo, hi = np.quantile(centered + mu, [.025, .975], axis=0)
    maximum = abs(centered).max(axis=1)
    width = np.quantile(maximum, .95)
    p = (1 + (maximum[:, None] >= abs(mu)).sum(axis=0)) / (len(maximum) + 1)
    return pd.DataFrame(dict(lo=lo, hi=hi, sim_lo=mu-width, sim_hi=mu+width,
                             adjusted_p=p), index=panel.columns)


def summarize(daily):
    records = []
    for (horizon, family), part in daily.groupby(["horizon","family"]):
        avg = part.groupby("factor").mean(numeric_only=True)
        avg["family"] = family
        avg["weeks"] = part.groupby("factor").date.nunique()
        high = part.pivot(index="date", columns="factor", values="high")
        avg["beat_pool"] = (high > 0).mean()
        avg["years_positive"] = (high.groupby(high.index.year).mean() > 0).sum()
        avg["recent"] = high[high.index.year >= 2025].mean()
        avg["without_2024"] = high[high.index.year != 2024].mean()
        avg["train_sign"] = avg.pop("sign").astype(int)
        for key in ("high", "ic", "size_adj"):
            values = part.pivot(index="date", columns="factor", values=key)
            avg = avg.join(bounds(values).add_prefix(key + "_"))
        records.append(avg.sort_values("high", ascending=False).reset_index())
    return pd.concat(records, ignore_index=True)


def run(root, report):
    m = Market(root)
    data = rank_all(pd.read_parquet(verify(root), use_threads=False))
    if not np.array_equal(data.t.unique(), clocks(m.dates).t):
        raise ValueError("Unexpected time sample")
    file = root / "ranks.parquet"
    data.to_parquet(file, compression="zstd", index=False)
    record = dict(signals=digest(root / "signals.json"), code=digest(Path(__file__)), result=digest(file))
    file.with_suffix(".json").write_text(json.dumps(record, sort_keys=True) + "\n", encoding="utf8")
    stats = pd.concat([daily_stats(m, data, h, value) for h in HORIZONS for value in (False, True)],
                      ignore_index=True)
    stats.to_parquet(root / "factor_details.parquet", index=False)
    summary = summarize(stats)
    annual = stats.groupby(["factor", "horizon", stats.date.dt.year]).agg(
        weeks=("ic", "count"), rank_ic=("ic", "mean"), high=("high", "mean"),
        low=("low", "mean"), size_adj=("size_adj", "mean"), coverage=("coverage", "mean"))
    report.mkdir(parents=True, exist_ok=True)
    summary.to_csv(report / "factors.csv", index=False, float_format="%.9f")
    annual.to_csv(report / "factor_years.csv", float_format="%.9f")
    print(summary.query("horizon==20")[["factor", "train_sign", "ic", "high", "low", "size_adj",
                                        "high_adjusted_p", "years_positive"]].head(8).round(5).to_string(index=False))


def load_ranks(root):
    file = root / "ranks.parquet"
    info = json.loads(file.with_suffix(".json").read_text(encoding="utf8"))
    if (digest(root / "signals.json") != info["signals"] or digest(Path(__file__)) != info["code"]
            or digest(file) != info["result"]):
        raise ValueError("Incompatible ranks")
    return pd.read_parquet(file, use_threads=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--report", type=Path, default=REPORT)
    args = p.parse_args()
    run(args.root, args.report)
