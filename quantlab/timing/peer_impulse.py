"""Frozen monthly price neighborhoods and 10:00 timing hypotheses.

See docs/同伴扩散择时设计.md. No outcome, position or fitting dependency.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import END

LOOKBACK = 126
K = 20
COLUMNS = ("peer_impulse", "peer_breadth", "peer_drift", "peer_catchup",
           "peer_rotation", "peer_strength", "peer_exhaustion", "peer_signal")


def _returns(m, eligible):
    """Consecutive 10:00 prints only. Bound temporary arrays on a full-market cache."""
    r = np.full((len(m.dates), len(m.symbols)), np.nan, dtype=np.float32)
    for first in range(1, len(r), 128):
        stop = min(first + 128, len(r))
        p = m.p1000[first - 1:stop]
        f = m.factor[first - 1:stop]
        ok = (p > 0) & (f > 0) & np.isfinite(p) & np.isfinite(f) & eligible
        px = np.multiply(p, f, dtype=np.float64, where=ok, out=np.full(p.shape, np.nan))
        r[first:stop] = np.log(px[1:] / px[:-1]).clip(-.30, .30)
    return r


def _market(r, targets):
    """One benchmark per target, independent of which other targets were requested."""
    own = r[:, targets].astype(float)
    count = np.isfinite(r).sum(axis=1)[:, None] - np.isfinite(own)
    total = np.nansum(r, axis=1, dtype=float)[:, None] - np.nan_to_num(own)
    return total / np.where(count >= K, count, np.nan)


def _rosters(history, market, targets):
    """Pairwise-complete correlations, excluding the target even in the benchmark.

    Each target has a different market series. Expand the moments of y = stock - market
    so no target × session × stock tensor needs to be materialized.
    """
    if len(history) != LOOKBACK:
        raise ValueError("A full prior window is required")
    a = (history[:, targets] - market).T
    valid = np.isfinite(a).astype(float)
    x = np.nan_to_num(a)
    mu = np.where(valid > 0, market.T, 0.)
    observed = np.isfinite(history).astype(float)
    stock = np.nan_to_num(history).astype(float)
    n = valid @ observed
    sx = x @ observed
    sy = valid @ stock - mu @ observed
    xx = (x*x) @ observed - sx*sx / n.clip(min=1)
    yy = (valid @ (stock*stock) - 2 * (mu @ stock) + (mu*mu) @ observed
          - sy*sy / n.clip(min=1))
    xy = x @ stock - (x*mu) @ observed - sx*sy / n.clip(min=1)
    recent = observed[-20:].sum(axis=0) >= 16
    ok = ((n >= 90) & (xx > 1e-10) & (yy > 1e-10) & (xy > 0)
          & recent & recent[targets, None])
    ok[np.arange(len(targets)), targets] = False
    keep = np.flatnonzero(ok.sum(axis=1) >= K)
    corr = np.where(ok, xy / np.sqrt(xx.clip(min=1e-10)*yy.clip(min=1e-10)), -np.inf)
    return keep, np.argsort(-corr[keep], axis=1, kind="stable")[:, :K]


def _scale(series):
    hist = series[:LOOKBACK]
    count = np.isfinite(hist).sum(axis=0)
    mean = np.nansum(hist, axis=0) / count.clip(min=1)
    variance = np.nansum((hist - mean)**2, axis=0) / count.clip(min=1)
    return np.where(count >= 63, np.sqrt(variance).clip(min=.005), np.nan)


def _z(series, scale, length=1, lag=0):
    start = LOOKBACK - lag - length + 1
    block = series[start:len(series) - lag]
    windows = np.lib.stride_tricks.sliding_window_view(block, length, axis=0)
    n = np.isfinite(windows).sum(axis=-1)
    norm = np.sqrt(np.where(5*n >= 4*length, n, np.nan)) * scale
    return np.tanh(np.nansum(windows, axis=-1) / norm)


def _confirm(a, b):
    return np.sign(a) * (a*b > 0) * np.minimum(np.abs(a), np.abs(b))


def _signals(block, market, targets, peers):
    relative = block[:, peers] - market[:, :, None]
    count = np.isfinite(relative).sum(axis=-1)
    denom = np.where(count >= 12, count, np.nan)
    group = np.nansum(relative, axis=-1) / denom
    spread = block[:, targets] - market - group
    gs, rs = _scale(group), _scale(spread)
    impulse = _z(group, gs)
    breadth = (np.nansum(np.sign(relative), axis=-1) / denom)[LOOKBACK:]
    drift = _z(group, gs, 5)
    today = _z(spread, rs)
    catchup = _confirm(_confirm(impulse, breadth), -today)
    rotation = _confirm(drift, -_z(group, gs, 60, 5))
    strength = _z(spread, rs, 15, 5)
    exhaustion = _confirm(today, -_z(spread, rs, 5, 1))
    parts = np.stack((impulse, breadth, drift, catchup, rotation, strength, exhaustion), axis=-1)
    parts[~np.isfinite(spread[LOOKBACK:])] = np.nan
    return np.concatenate((parts, parts.mean(axis=-1, keepdims=True)), axis=-1)


def build(m, codes):
    """Return all dates for each six-digit target. Unknown or duplicate targets fail closed."""
    codes = list(codes)
    dates = m.dates
    if (not dates.is_unique or not dates.is_monotonic_increasing or not len(dates)
            or dates[-1].date() > END or not m.symbols.is_unique
            or not m.symbols.is_monotonic_increasing):
        raise ValueError("Unexpected market axes or research cutoff")
    eligible = m.symbols.str.startswith(("SH60", "SH68", "SZ00", "SZ30"))
    universe = np.flatnonzero(eligible)
    targets = m.symbols[universe].str[2:].get_indexer(codes)
    if not codes or len(set(codes)) != len(codes) or (targets < 0).any():
        raise ValueError("Expected distinct six-digit Shanghai or Shenzhen stock codes")
    targets = universe[targets]
    r = _returns(m, eligible)
    market = _market(r, targets)
    out = np.full((len(dates), len(codes), len(COLUMNS)), np.nan)
    starts = np.flatnonzero(~dates.to_period("M").duplicated())
    for first, stop in zip(starts, np.r_[starts[1:], len(dates)]):
        if first < LOOKBACK:
            continue
        past = slice(first - LOOKBACK, first)
        keep, peers = _rosters(r[past], market[past], targets)
        if len(keep):
            span = slice(first - LOOKBACK, stop)
            out[first:stop, keep] = _signals(r[span], market[span, keep], targets[keep], peers)
    index = pd.MultiIndex.from_product((codes, dates), names=["code", "date"])
    return pd.DataFrame(out.swapaxes(0, 1).reshape(-1, len(COLUMNS)), index=index, columns=COLUMNS)
