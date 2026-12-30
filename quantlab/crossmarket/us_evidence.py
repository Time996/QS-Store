"""Compare realized long portfolios on a common US calendar, with no synthetic short leg."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..research_review import adjustment, stationary
from . import REPORT
from .us_source import LAGS, load_panel

WEIGHTS = ("VW", "EW")
RECENT = "2020-01"
REPETITIONS = 9999
SEED = 3107


def legs(horizon, group):
    """Names of the favored portfolio and its opposite, both independently long."""
    family = f"{horizon}_{group}_"
    low, high = ("D1", "D10") if group in WEIGHTS else ("Q1", "Q5")
    if horizon not in LAGS:
        raise ValueError("Unknown formation window")
    return (family + high, family + low) if horizon == "12_2" else (family + low, family + high)


def lagged_context(panel, decisions, *, available_at, max_age_days=7, windows=(5, 20, 60)):
    """US close state strictly public before timestamped A-share decisions.

    Requires an external point-in-time daily panel and the actual release time of
    each row, in chronological order. Never infer these from the French archive.
    Values are trailing log growth, or log growth relative to the opposite tail.
    Unavailable, stale and incomplete features stay missing.
    """
    days = panel.index
    if (panel.attrs.get("frequency") != "daily" or not isinstance(days, pd.DatetimeIndex)
            or days.tz is not None or not days.equals(days.normalize()) or days.empty
            or not days.is_unique or not days.is_monotonic_increasing):
        raise ValueError("Expected ordered US session labels on a daily panel")
    if not isinstance(available_at, pd.Series) or not available_at.index.equals(days):
        raise ValueError("Provide release timestamps indexed by US sessions")
    released = pd.DatetimeIndex(available_at)
    if (not isinstance(decisions, pd.DatetimeIndex) or decisions.tz is None or decisions.hasnans
            or released.tz is None or released.hasnans or not released.is_monotonic_increasing):
        raise ValueError("Provide timezone-aware decisions and chronological release timestamps")
    if (not np.isfinite(max_age_days) or max_age_days <= 0 or not windows
            or any(type(w) is not int or w < 1 for w in windows) or len(set(windows)) != len(windows)):
        raise ValueError("Invalid freshness limit or context windows")
    # Conservative on early-close days. Localize after adding the hour to handle DST.
    close = (days + pd.Timedelta(hours=16)).tz_localize("America/New_York")
    if (released < close).any():
        raise ValueError("Release precedes the conservative US close")
    if not np.isfinite(panel.to_numpy()).all() or (panel <= -1).any().any():
        raise ValueError("Need complete daily portfolio returns")
    features = {"market": np.log1p(panel.market)}
    for horizon in LAGS:
        for weight in WEIGHTS:
            pick, opposite = legs(horizon, weight)
            features[f"{horizon}_{weight}"] = np.log1p(panel[pick]) - np.log1p(panel[opposite])
    log_returns = pd.DataFrame(features)
    history = pd.concat([log_returns.rolling(w).sum().add_suffix(f"_{w}d") for w in windows], axis=1)
    pos = released.searchsorted(decisions, side="left") - 1
    chosen = np.maximum(pos, 0)
    missing = (pos < 0) | (decisions - close[chosen] > pd.Timedelta(days=max_age_days))
    result = history.iloc[chosen].set_axis(decisions)
    result.insert(0, "us_close", close[chosen])
    result.insert(1, "released_at", released[chosen])
    return result.where(~pd.Series(missing, index=decisions), axis=0)


def monthly_panel(frame):
    """Compound separately for each portfolio, including RF and market."""
    monthly = np.expm1(np.log1p(frame).groupby(frame.index.to_period("M")).sum())
    monthly.index = monthly.index.to_timestamp("M")
    return monthly


def metrics(months):
    """Month-end gross results, starting NAV 1. Sharpe uses matched monthly RF."""
    logs = np.log1p(months)
    wealth = logs.cumsum()
    excess = months.sub(months.rf, axis=0)
    sigma = excess.std(ddof=1)
    return pd.DataFrame({
        "cagr": np.expm1(12 * logs.mean()),
        "sharpe": np.sqrt(12) * excess.mean() / sigma.where(sigma > 0),
        "drawdown": np.expm1(wealth - wealth.cummax().clip(lower=0)).min(),
    })


def periods(months):
    yield "full", months
    yield "recent", months.loc[RECENT:]
    for decade in sorted(set(months.index.year // 10 * 10)):
        if decade < 2020:
            yield f"{decade}s", months[months.index.year // 10 * 10 == decade]


def fragility(part, pick, observations):
    """Gross growth tolerance per re-formation and leave-one-calendar-year-out range."""
    log_returns = np.log1p(part[[pick, "market"]])
    by_year = log_returns.groupby(log_returns.index.year)
    total = log_returns.sum()
    left = (total - by_year.sum()).mul(12 / (len(part) - by_year.size()), axis=0)
    reduced = np.expm1(left[pick]) - np.expm1(left.market)
    # g_pick * (1 - drag)^observations = g_market. This is NOT a per-trade fee.
    drag = -np.expm1((total.market - total[pick]) / observations)
    return dict(periods=observations, drag_bp=10_000 * drag,
                omit_year_min=reduced.min(), omit_year_max=reduced.max())


def comparisons(source, sample):
    """Descriptive diagnostics. Inference below uses only the two prespecified periods."""
    months = monthly_panel(source)
    counts = source.groupby(source.index.to_period("M")).size()
    size = sample == "size"
    groups = [f"ME{i}" for i in range(1, 6)] if size else WEIGHTS
    rows = []
    for period, part in periods(months):
        stats = metrics(part)
        observations = int(counts.loc[part.index.to_period("M")].sum())
        for horizon in LAGS:
            for group in groups:
                pick, opposite = legs(horizon, group)
                row = dict(sample=sample, period=period, first=part.index[0].strftime("%Y-%m"),
                           last=part.index[-1].strftime("%Y-%m"), months=len(part),
                           horizon=horizon, group=group, favored="high" if horizon == "12_2" else "low")
                portfolios = {"pick": pick, "opposite": opposite, "market": "market"}
                if size:
                    portfolios["middle"] = f"{horizon}_{group}_Q3"
                else:
                    row.update(fragility(part, pick, observations))
                for label, name in portfolios.items():
                    for metric, value in stats.loc[name].items():
                        row[f"{label}_{metric}"] = value
                    if label != "pick":
                        row[f"vs_{label}"] = stats.cagr[pick] - stats.cagr[name]
                rows.append(row)
    return pd.DataFrame(rows)


def paired_gaps(monthly, daily):
    """Annualized log growth relative to independently held alternatives, paired by month."""
    if not monthly.index.equals(daily.index):
        raise ValueError("Require identical months after daily compounding")
    cols = {}
    for sample, panel in [("monthly", monthly), ("daily", daily)]:
        for horizon in LAGS:
            for weight in WEIGHTS:
                pick, opposite = legs(horizon, weight)
                for label, ref in [("market", "market"), ("opposite", opposite)]:
                    cols[sample, horizon, weight, label] = 12 * (np.log1p(panel[pick]) - np.log1p(panel[ref]))
    return pd.DataFrame(cols)


def paired_inference(gaps, length=12, repetitions=REPETITIONS):
    """Same month blocks for all portfolios. Correct jointly across samples and eras."""
    if (not gaps.index.is_unique or not gaps.index.is_monotonic_increasing
            or not np.isfinite(gaps.to_numpy()).all()):
        raise ValueError("Need a complete paired panel")
    rows = []
    for period, frame in [("full", gaps), ("recent", gaps.loc[RECENT:])]:
        x = frame.to_numpy()
        idx = stationary(len(x), length, repetitions, seed=SEED)
        obs = x.mean(axis=0)
        boot = np.vstack([x[idx[i:i + 64]].mean(axis=1) for i in range(0, len(idx), 64)])
        lower, upper = np.quantile(boot, [0.025, 0.975], axis=0)
        # One-sided positive relative growth under a centered bootstrap null.
        p = (1 + ((boot - obs) >= obs).sum(axis=0)) / (1 + repetitions)
        for j, (sample, horizon, weight, ref) in enumerate(gaps.columns):
            rows.append(dict(period=period, sample=sample, horizon=horizon, group=weight, reference=ref,
                             months=len(x), mean_block=length, draws=repetitions, seed=SEED,
                             annual_log_gap=obs[j], lo=lower[j], hi=upper[j], p=p[j]))
    result = pd.DataFrame(rows)
    result["holm"] = adjustment(result.p, "holm")
    return result


def run(cache, out, *, size_cache=None, download=False):
    panels, summary = {}, {}
    for frequency in ("monthly", "daily", "size"):
        source = load_panel(cache, frequency, size_cache=size_cache, download=download)
        summary[frequency] = comparisons(source, frequency)
        panels[frequency] = monthly_panel(source)
        print(f"{frequency} {source.index.min().date()} .. {source.index.max().date()}  n={len(source)}")
    gaps = paired_gaps(panels["monthly"], panels["daily"])
    results = {
        "us_performance": pd.concat([summary["monthly"], summary["daily"]]),
        "us_size": summary["size"],
        "us_pairs": pd.concat([paired_inference(gaps, length) for length in (12, 6)]),
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in results.items():
        frame.to_csv(out / f"{name}.csv", index=False, float_format="%.9f", lineterminator="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="Directory of the 11 pinned US ZIPs")
    parser.add_argument("--size-cache", type=Path, help="Optional separate directory for the three 5x5 ZIPs")
    parser.add_argument("--download", action="store_true", help="Download missing ZIPs, verify pinned digests")
    parser.add_argument("--out", type=Path, default=REPORT)
    args = parser.parse_args()
    run(args.cache, args.out, size_cache=args.size_cache, download=args.download)
