"""Cash-account diagnostics, risk controls, action attribution and paired uncertainty."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..research_review import stationary
from ..signal_quality import sharpe
from .dual_clock import AM
from .evaluate import drawdown
from .execution import tradable

BLOCKS = (5, 20, 63)


def cagr(returns):
    x = np.asarray(returns, dtype=float)
    if not x.size or not np.isfinite(x).all() or (x <= -1.).any():
        raise ValueError("Invalid net returns")
    return np.expm1(np.log1p(x).mean(axis=0) * 252)


def stats(path):
    r = path.ret
    if not r.index.is_unique or not r.index.is_monotonic_increasing:
        raise ValueError("Invalid performance calendar")
    requests, filled = path.am_order.abs(), path.am_fill.abs()
    return dict(days=len(path), net=np.prod(1 + r) - 1., cagr=float(cagr(r)), sharpe=float(sharpe(r)),
                drawdown=drawdown(r), volatility=float(r.std() * np.sqrt(252)), exposure=path.exposure.mean(),
                turnover=path.turnover.sum(), fees=path.fee.sum(), orders=int(requests.gt(0).sum()),
                blocked=int((requests.gt(0) & filled.eq(0)).sum()), partial=int((filled.gt(0) & filled.lt(requests)).sum()),
                fills=int(path.fills.sum()), fill_fraction=filled.sum() / requests.sum() if requests.sum() else np.nan,
                minima=int(path.minima.sum()), **{k: path[k].sum() for k in ("commission", "transfer", "stamp", "slippage", "impact")})


def stability(path):
    recent = path.ret[path.index.year >= 2025]
    rest = path.ret[path.index.year != 2024]
    return dict(recent=float(sharpe(recent)), recent_cagr=float(cagr(recent)),
                excluding_2024=float(sharpe(rest)), excluding_2024_cagr=float(cagr(rest)))


def match(book, path, target, metric, *, frozen=None):
    """Post-hoc replay for attribution. The forecast never sees a fitted matching level."""
    if metric not in ("exposure", "volatility") or not path.index.equals(book.index):
        raise ValueError("Invalid control specification")

    def measure(frame):
        if metric == "exposure":
            return frame.exposure.mean()
        return frame.ret.std() * np.sqrt(252)

    goal = measure(path)
    level = path.exposure.mean()
    best = None
    error = np.inf
    lower, upper = (0. if frozen is None else .11), 1.
    level = float(np.clip(level, lower, upper))
    for step in range(24):
        if frozen is None:
            intent = pd.Series(level, index=target.index).where(target.notna())
        else:
            intent = frozen.mask(frozen.eq(.55), level)
        alternative = book.replay(intent)
        achieved = measure(alternative)
        gap = abs(achieved - goal)
        if gap < error:
            best = alternative, dict(metric=metric, level=level, desired=goal, achieved=achieved, error=gap,
                                     cagr=float(cagr(alternative.ret)), sharpe=float(sharpe(alternative.ret)),
                                     drawdown=drawdown(alternative.ret), exposure=alternative.exposure.mean())
            error = gap
        if error < .001:
            break
        # A normal-tier target only applies on some days. Refine slow fixed-point
        # updates by bisecting the remaining interval, keeping the closest replay.
        if achieved < goal:
            lower = level
        else:
            upper = level
        subsequent = level * goal / achieved if metric == "volatility" and achieved > 0 else level + goal - achieved
        if step >= 7 or not lower <= subsequent <= upper:
            subsequent = (lower + upper) / 2
        following = float(np.clip(subsequent, lower, upper))
        if abs(following - level) < 1e-8:
            break
        level = following
    if best is None:
        raise ArithmeticError("Degenerate risk control")
    return best


def prices(d, grid):
    """A post-execution reference for directional scoring only."""
    j = AM + 15
    px = pd.Series(grid.price[:, j], index=grid.dates)
    valid = (grid.quantity[:, j] > 0) & np.isfinite(grid.flag[:, j]) & ((np.nan_to_num(grid.flag[:, j]).astype(int) & 33) == 0)
    return px.where(valid) * d.factor


def coverage(d, grid, signals, flags, audit):
    """Keep unavailable sessions in every account and reconcile usable decision and mark counts."""
    dates = signals.index
    if (not dates.equals(flags.index) or not d.index.equals(grid.dates)
            or not dates.equals(d.loc[dates[0]:dates[-1]].index)):
        raise ValueError("Inconsistent coverage dates")
    block = d.loc[dates]
    clock = tradable(block)
    st = clock & block.is_st.eq(True)
    usable = flags.usable
    forecast = signals.deep.notna()
    fallback = int(audit.fallback_days.sum())
    if (not forecast.equals(usable) or int(audit.forecasts.sum()) != int(usable.sum())
            or fallback > int(usable.sum()) or (usable & (~clock | st)).any()):
        raise ValueError("Missing or unexplained forecast coverage")
    later = prices(d, grid).loc[dates]
    return dict(days=len(dates), clock_missing=int((~clock).sum()), st_restricted=int(st.sum()),
                insufficient_history=int((clock & ~st & ~usable).sum()), usable=int(usable.sum()),
                forecasts=int(forecast.sum()) - fallback, fallback_days=fallback,
                frozen_missing_on_usable=int((usable & signals.failure.isna()).sum()),
                adaptive_available=int((usable & signals.adaptive.notna()).sum()), price_1015=int(later.notna().sum()),
                paired_5d=int((later.notna() & later.shift(-5).notna()).sum()))


def actions(path, price):
    """Count filled parent instructions once. Thin before observing future returns."""
    px = price.reindex(path.index)
    sign = np.sign(path.am_fill.to_numpy())
    request = np.sign(path.am_order.to_numpy())
    if ((sign != 0) & (sign != request)).any() or path.am_fill.abs().gt(path.am_order.abs()).any():
        raise ValueError("Executed side or size differs from the parent request")
    events = np.flatnonzero(sign)
    for days in (1, 5, 20):
        future = px.shift(-days) / px - 1
        valid = future.notna()
        censored = np.arange(len(path)) + days >= len(path)
        disjoint = np.zeros(len(path), dtype=bool)
        next_day = 0
        for pos in events:
            if pos >= next_day:
                disjoint[pos] = True
                next_day = pos + days
        for side, direction in (("buy", 1), ("reduce", -1)):
            signed = direction * future
            baseline = float(signed[valid].gt(0).mean())
            requested, filled = int((request == direction).sum()), int((sign == direction).sum())
            for sample, selected in (("all", sign == direction), ("disjoint", (sign == direction) & disjoint)):
                measured = signed[selected & valid]
                hit = float(measured.gt(0).mean())
                yield dict(days=days, side=side, sample=sample, requested=requested, filled=filled,
                           blocked=requested - filled, orders=int(selected.sum()), censored=int((selected & censored).sum()),
                           quote_missing=int((selected & ~censored & ~valid).sum()), priced=len(measured),
                           flat=int(measured.eq(0).sum()), hits=int(measured.gt(0).sum()), hit=hit,
                           base_priced=int(valid.sum()), base_hits=int(signed[valid].gt(0).sum()),
                           unconditional=baseline, lift=hit - baseline,
                           signed_return=measured.mean())


def attribution(path, baseline, flags):
    """Attribute close-to-close differences, including the overnight carry before a morning order."""
    if not path.index.equals(baseline.index) or not path.index.equals(flags.index):
        raise ValueError("Misaligned attribution")
    state = np.select([~flags.usable, flags.broken, flags.pullback, flags.rising],
                      ["unavailable", "broken", "pullback", "rising"], default="other")
    drift = np.select([~flags.known_drift, flags.drift], ["unknown", "high"], default="normal")
    active = np.log1p(path.ret) - np.log1p(baseline.ret)
    for axis, labels in (("state", state), ("style_drift", drift)):
        for key in np.unique(labels):
            keep = labels == key
            yield dict(axis=axis, group=key, days=int(keep.sum()), mean_exposure=path.exposure[keep].mean(),
                       mean_exposure_difference=(path.exposure - baseline.exposure)[keep].mean(),
                       trades=int(path.am_fill[keep].ne(0).sum()), sum_log_difference=active[keep].sum())


def archive(root, report, reconstructed):
    """Use legacy fees for *all* models in the expanded family and remove duplicate paths."""
    history = pd.read_parquet(root / "duration_all_trials.parquet")
    register = pd.read_csv(report / "duration_all_register.csv")
    declared = register.loc[register.unique].set_index("trial").sharpe
    if (not history.index.equals(reconstructed.index) or not history.columns.equals(declared.index)
            or not np.allclose(declared, sharpe(history.to_numpy().T), rtol=0., atol=1.e-9)):
        raise ValueError("The historical selection archive changed")
    aliases = {"failure": "reversal/failure", "boost5": "duration/boost5", "half": "dual/ten/half"}
    for key, name in aliases.items():
        if not np.array_equal(reconstructed[key].to_numpy(), history[name].to_numpy()):
            raise ValueError("Failed to reconcile prior paths")
    keep = []
    fresh = reconstructed.to_numpy()
    for name, values in history.items():
        if not (np.max(np.abs(fresh - values.to_numpy()[:, None]), axis=0) <= 1.e-12).any():
            keep.append(name)
    return pd.concat([reconstructed, history[keep]], axis=1, verify_integrity=True)


def intervals(frame, *, current, reps=1999, blocks=BLOCKS):
    """Shared stationary resamples preserve paired dates and serial dependence."""
    from .selection import family, frequencies, resample

    if (not frame.index.is_unique or not frame.index.is_monotonic_increasing or not frame.columns.is_unique
            or not {"failure", "half", "adaptive"}.issubset(frame.columns) or not set(current).issubset(frame.columns)
            or len(frame) < max(blocks)):
        raise ValueError("Bad paired account paths")
    y = frame.to_numpy(dtype=float)
    logs = np.log1p(y)
    centers = {"cagr": cagr(y), "sharpe": sharpe(y.T)}
    result = []
    for block in blocks:
        weights = frequencies(stationary(len(frame), block, repetitions=reps), len(frame))
        simulated = {"cagr": np.expm1(252 * (weights @ logs)), "sharpe": resample(y, weights)[2]}
        for metric, point in centers.items():
            for benchmark in ("failure", "half"):
                bounds = family(frame.columns.tolist(), point, simulated[metric], benchmark)
                result.append(bounds[bounds.trial.isin(current)].assign(metric=metric, block=block,
                                                                      total_paths=len(frame.columns), draws=reps))
    return pd.concat(result, ignore_index=True)
