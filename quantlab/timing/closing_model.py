"""Small, fixed close-to-next-morning forecaster with a genuine twenty-session gap."""
from __future__ import annotations

from dataclasses import dataclass
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from ..intraday.sources import digest
from . import CORE, END

DELAY = 20
HORIZON = 5
MINIMUM = 252
PENALTY = .01
VARIANTS = ("joint", "today", "slow")
BARS = ("open", "high", "low", "close", "amount")


def history(root):
    """Only the already archived research sample. Never append the withheld span."""
    path = root/"sessions.parquet"
    info = json.loads((root/"inputs.json").read_text(encoding="utf8"))
    if info["end"] != END.isoformat() or digest(path) != info["sessions"]:
        raise ValueError("Unexpected research archive")
    data = pd.read_parquet(path, filters=[("code", "in", list(CORE))], use_threads=False)
    series = {code: data.loc[code] for code in CORE}
    calendar = series[CORE[0]].index
    if (calendar[-1].date() != END or not calendar.is_unique or not calendar.is_monotonic_increasing
            or not all(d.index.equals(calendar) for d in series.values())):
        raise ValueError("Historical alignment failed")
    return series


def fast(bars):
    o, h, l, c, v = (bars[k].astype(float).where(bars[k] > 0) for k in BARS)
    p = bars.previous.where(bars.previous > 0)
    spread = (h-l).where(h > l, .01)
    valid = ((l <= np.minimum(o, c)) & (np.maximum(o, c) <= h) & v.notna() & p.notna())
    return pd.DataFrame(dict(gap=o/p-1, intraday=c/o-1, move=c/p-1, span=(h-l)/p,
                             location=(2*c-h-l)/spread, body=(c-o)/spread,
                             upper=(h-np.maximum(c, o))/spread, lower=(np.minimum(c, o)-l)/spread,
                             log_amount=np.log(v))).where(valid)


def slow(frame):
    """Statistics ending on the row itself. The caller must apply the historical gap."""
    c = (frame.close*frame.factor).where((frame.close > 0) & (frame.factor > 0))
    r = c.pct_change(fill_method=None)
    values = {}
    for n in (20, 60, 120, 252):
        window = c.rolling(n, min_periods=int(.8*n))
        values[f"r{n}"] = c/c.shift(n)-1
        values[f"vol{n}"] = r.rolling(n, min_periods=int(.8*n)).std()
        values[f"peak{n}"] = c/window.max()-1
        values[f"level{n}"] = c/window.mean()-1
    adv = frame.amount.where(frame.amount > 0).rolling(20, min_periods=16).mean()
    values["log_adv"] = np.log(adv)
    return pd.DataFrame(values, index=frame.index)


def combine(current, background, variant):
    if not current.index.equals(background.index) or variant not in VARIANTS:
        raise ValueError("Check date alignment and variant")
    if variant == "today":
        return current.copy()
    if variant == "slow":
        return background.copy()
    volume = current.log_amount-background.log_adv
    # Continuation, pullback and volume-conditioned reversal are distinct regressors.
    return pd.concat([current, background, pd.DataFrame(dict(
        surge=volume, active_move=volume*current.move, active_location=volume*current.location,
        rising_pullback=background.r120.clip(lower=0)*current.move.clip(upper=0),
        falling_rally=background.r120.clip(upper=0)*current.move.clip(lower=0),
        closing_trend=background.level60*current.location, volatile_gap=background.vol20*current.gap,
    ))], axis=1)


def response(d):
    """Target is the quoted change between session i+1 and i+6 at 10:06, not a realized P&L."""
    price = (d.px606*d.factor).where((d.px606 > 0) & (d.factor > 0))
    p, q = price.shift(-1), price.shift(-1-HORIZON)
    return pd.DataFrame(dict(y=(q > p).astype(float).where(q.notna() & p.notna()),
                             mature=d.index.to_series().shift(-1-HORIZON)))


def examples(d, variant):
    ref = (d.close*d.factor).shift(1)/d.factor.where(d.factor > 0)
    fast_values = fast(d.assign(previous=ref))
    slow_values = slow(d).shift(DELAY)
    features = combine(fast_values, slow_values, variant)
    # Same observations for the two restricted models and their joint version.
    ok = (d.is_st.eq(False) & fast_values.notna().all(axis=1) & slow_values.notna().all(axis=1))
    return features.where(ok), response(d)


def point(d, quote, background_day, day, variant):
    """Use only the actual current close and the dated slow vector. Missing days stay missing."""
    if not (pd.Timestamp(background_day) <= d.index[-1] < pd.Timestamp(day)):
        raise ValueError("Unavailable or misordered historical cutoff")
    b = pd.DataFrame([quote], index=[pd.Timestamp(day)])
    end = pd.Timestamp(background_day)
    if end not in d.index:
        raise ValueError("Missing background day")
    prior = slow(d.loc[:end]).loc[[end]].set_axis(b.index)
    now = fast(b)
    if not np.isfinite(np.concatenate([prior.to_numpy().ravel(), now.to_numpy().ravel()])).all():
        raise ValueError("Incomplete background or snapshot")
    return combine(now, prior, variant)


@dataclass(frozen=True)
class Fit:
    columns: tuple
    mean: np.ndarray
    sd: np.ndarray
    beta: np.ndarray
    counts: dict
    last_outcome: pd.Timestamp
    first_year: int

    def score(self, data):
        if tuple(data.columns) != self.columns:
            raise ValueError("Model fields shifted")
        if len(data) and data.index.min().year < self.first_year:
            raise ValueError("Cannot score the fit period")
        x = data.to_numpy(dtype=float)
        z = ((x-self.mean)/self.sd).clip(-6., 6.)
        return pd.Series(expit(z@self.beta[1:]+self.beta[0]), index=data.index).where(np.isfinite(x).all(axis=1))


def fit(data, year):
    start = pd.Timestamp(year, 1, 1)
    xs, ys, ws, latest, counts = [], [], [], [], {}
    fields = None
    for code, (x, labels) in data.items():
        if (not labels.index.equals(x.index) or not x.index.is_unique or not x.index.is_monotonic_increasing
                or (fields is not None and tuple(x.columns) != fields)):
            raise ValueError("Overlapping or misaligned samples")
        fields = tuple(x.columns)
        in_time = (x.index < start) & (labels.mature < start) & (labels.mature > x.index)
        keep = in_time & np.isfinite(x.to_numpy(dtype=float)).all(axis=1) & labels.y.isin((0., 1.))
        n = int(keep.sum())
        if n < MINIMUM:
            continue
        counts[code] = n
        latest.append(labels.mature[keep].max())
        xs.append(x[keep].to_numpy(dtype=float))
        ys.append(labels.y[keep].to_numpy(dtype=float))
        ws.append(np.full(n, 1./n))
    if not xs:
        raise ValueError("Insufficient completed history")
    x, y, w = np.vstack(xs), np.concatenate(ys), np.concatenate(ws)/len(xs)
    if not 0 < y@w < 1 or y.min() == y.max():
        raise ValueError("No variation in target")
    mean = w@x
    sd = np.sqrt(w@((x-mean)**2)).clip(min=1.e-7)
    z = np.column_stack([np.ones(len(x)), ((x-mean)/sd).clip(-6., 6.)])

    def objective(beta):
        pred = z@beta
        loss = w@(np.logaddexp(0., pred)-y*pred)+.5*PENALTY*(beta[1:]@beta[1:])
        grad = z.T@(w*(expit(pred)-y))
        grad[1:] += PENALTY*beta[1:]
        return loss, grad

    solution = minimize(objective, np.zeros(z.shape[1]), method="L-BFGS-B", jac=True,
                        options={"gtol": 1.e-9, "ftol": 1.e-13, "maxiter": 500})
    if not solution.success or not np.isfinite(solution.x).all() or max(latest) >= start:
        raise ArithmeticError("Could not train a clean vintage")
    return Fit(fields, mean, sd, solution.x, counts, max(latest), year)


def decision(p):
    """These are research labels only. A missing forecast cannot trigger a trade."""
    if not np.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("Invalid score")
    return "strong" if p >= .55 else "weak" if p <= .45 else "neutral"


def walk(series, variant, years):
    data = {code: examples(d, variant) for code, d in series.items()}
    rows, trace = [], []
    for year in years:
        model = fit(data, year)
        for code, (x, outcomes) in data.items():
            index = x.index[x.index.year == year]
            signals = model.score(x.loc[index])
            rows.append(pd.DataFrame(dict(date=index, code=code, model=variant, score=signals.to_numpy(),
                         label=outcomes.y.loc[index].to_numpy(), mature=outcomes.mature.loc[index].to_numpy())))
            trace.append(dict(model=variant, code=code, year=year, train=model.counts.get(code, 0),
                              latest_label=model.last_outcome, decisions=len(index),
                              observed=signals.count(), unscored=signals.isna().sum()))
    return pd.concat(rows, ignore_index=True), pd.DataFrame(trace)
