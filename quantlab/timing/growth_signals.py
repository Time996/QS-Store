"""Multi-horizon context and predeclared position experts, observable at 10:00."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .execution import tradable
from .features import risk_scale, rolling_style
from .style import DRIVERS

RULES = ("trend", "reversal", "pullback", "broken")
EXPERTS = (*RULES, "cash", "half", "full")
CONTROLS = ("full", "half", "failure", "boost5", "lifted")
MODELS = (*CONTROLS, *RULES, "conditional", "deep", "adaptive")


@dataclass(frozen=True)
class State:
    context: pd.DataFrame
    experts: pd.DataFrame
    flags: pd.DataFrame


def smooth(values, usable):
    """An unusable observation cannot change the next valid target."""
    if not values.index.equals(usable.index):
        raise ValueError("Mismatched inventory clock")
    return values.where(usable).ewm(span=5, adjust=False, ignore_na=True).mean().where(usable)


def _hold_until_recovery(breakdown, recovered, usable):
    events = pd.Series(np.nan, index=usable.index)
    events.loc[recovered & usable] = 0.
    events.loc[breakdown & usable] = 1.
    return events.ffill().fillna(0.).eq(1.)


def observe(d, market):
    """Daily inputs use t−1. On t only the adjustment, ST state and first 30 minutes enter."""
    if not d.index.is_unique or not d.index.is_monotonic_increasing or not d.index.equals(market.index):
        raise ValueError("Need one ordered market row per exchange session")
    valid = tradable(d) & d.is_st.eq(False)
    today = (d.px600 * d.factor).where(valid)
    hist = (d.close * d.factor).ffill().shift()
    prior_low = (d.low * d.factor).shift().rolling(20).min()
    m20, m55, m126 = (hist.rolling(n).mean() for n in (20, 55, 126))
    scale = risk_scale(d)
    usable = valid & m55.notna() & scale.notna()
    pieces = {}
    for start, skip in ((55, 5), (126, 21), (252, 21), (756, 252)):
        # No look-ahead normalization, and no double use of the most recent month in 12–1.
        pieces[f"trend_{start}_{skip}"] = np.log(hist.shift(skip) / hist.shift(start)) / (scale * np.sqrt(start - skip))
    pieces["distance_55"] = np.log(today / m55) / (scale * np.sqrt(55))
    momentum = np.tanh(pd.DataFrame(pieces)).mean(axis=1).where(usable)
    short = {f"ret_{n}": np.log(hist / hist.shift(n)) / (scale * np.sqrt(n)) for n in (1, 5, 21)}
    short["morning"] = np.log(today / hist) / scale
    reversion = -np.tanh(pd.DataFrame(short)).mean(axis=1).where(usable)
    rising = (momentum > 0) & (today > m126) & (m55.diff(5) > 0)
    broken = _hold_until_recovery((today < prior_low) & (m55.diff(5) < 0),
                                  (today > m20) & (m20.diff(5) > 0), usable)
    pullback = rising & (reversion > 0) & ~broken
    trend = smooth(.50 + .40 * momentum, usable)
    reversal = smooth(.50 + .40 * reversion, usable)
    dip = (.50 + .20 * momentum).where(~rising, .65 + .25 * reversion)
    experts = pd.DataFrame(dict(trend=trend, reversal=reversal, pullback=smooth(dip, usable).mask(broken, .10),
                                broken=trend.mask(broken, 0.), cash=0., half=.50, full=1.)).where(usable, axis=0)

    returns = hist.pct_change(fill_method=None)
    prior = market.shift()
    style = rolling_style(returns, prior)
    amount_5 = d.amount.rolling(5).mean().shift()
    amount_60 = d.amount.rolling(60).mean().shift()
    features = {
        **pieces, **short,
        "position_20": np.log(today / m20) / (scale * np.sqrt(20)),
        "slope_55": np.log(m55 / m55.shift(5)) / scale,
        "draw_252": np.log(hist / hist.rolling(252).max()) / (scale * np.sqrt(63)),
        "draw_756": np.log(hist / hist.rolling(756).max()) / (scale * np.sqrt(252)),
        "annual_risk": scale * np.sqrt(252),
        "vol_change": np.log(returns.rolling(20).std().clip(.005) / returns.rolling(120).std().clip(.005)),
        "amount_change": np.log(amount_5.where(amount_5 > 0) / amount_60.where(amount_60 > 0)),
        "early": np.log(d.px585 / d.px571) / scale,
        "late": np.log(d.px600 / d.px585) / scale,
        "flow": d.signed_bar_vol / d.am_vol,
        "relative_volume": np.log((100 + d.am_vol) / (100 + d.am_vol.rolling(20).median().shift())),
        "range": np.log(d.am_high / d.am_low) / scale,
        "vs_marks": (d.px600 * d.am_vol / d.marked_cash - 1) / scale,
        "market_21": prior.market.rolling(21).sum() * 10,
        "market_126": prior.market.rolling(126).sum() * 4,
        "breadth": prior.breadth,
        "stress": prior.panic * 10,
        "drift": style.drift_rank,
        "pullback": pullback.astype(float),
        "broken": broken.astype(float),
    }
    for key in DRIVERS:
        features[f"corr_{key}"] = style[f"corr_{key}"]
        features[f"shift_{key}"] = style[f"shift_{key}"]
        features[f"flow_{key}"] = prior[key].rolling(5).sum() * 25
    context = pd.DataFrame(features).replace([np.inf, -np.inf], np.nan).clip(-4., 4.).fillna(0.)
    flags = pd.DataFrame(dict(usable=usable, rising=rising, pullback=pullback, broken=broken,
                              drift=style.drift.gt(style.drift_trigger), known_drift=style.drift_trigger.notna()
                              & style.drift.notna()))
    return State(context, experts, flags)


def targets(state, frozen, allocation):
    """In the adaptive policy, the frozen network retains its veto on every warning day."""
    dates = allocation.index
    if (not dates.is_unique or not dates.is_monotonic_increasing or not dates.isin(frozen.index).all()
            or not dates.isin(state.context.index).all()):
        raise ValueError("Mismatch between forecast and signal clocks")
    base = frozen.loc[dates, "failure"]
    flags, experts = state.flags.loc[dates], state.experts.loc[dates]
    if allocation.loc[flags.usable].isna().any() or ((allocation < 0.) | (allocation > 1.)).any():
        raise ValueError("Invalid network allocation")
    normal = base.eq(.55) & flags.usable
    adaptive = base.where(~normal, .55 + .8 * (allocation - .5))
    conditional = base.mask(normal & flags.pullback, .85).mask(normal & flags.broken, .10)
    result = pd.DataFrame(dict(full=1., half=.5, failure=base, boost5=frozen.loc[dates, "boost5"],
                               lifted=base.where(~normal, .95), **{k: experts[k] for k in RULES},
                               conditional=conditional, deep=allocation.where(flags.usable), adaptive=adaptive))
    if tuple(result) != MODELS or ((result < 0.) | (result > 1.)).any().any():
        raise ValueError("Bad target matrix")
    return result
