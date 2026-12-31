"""Annual walk-forward allocation across long-only trend, reversal and cash experts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from .deep_policy import EPOCHS, HORIZONS, SEEDS, annual_mask
from .features import outcomes, risk_scale
from .growth_signals import EXPERTS, State

MIN_HISTORY = 500
PROXY_RATE = .00125


class Allocator(nn.Module):
    """Shared return forecasts and an independent distribution over seven feasible actions."""

    def __init__(self, width):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(width, 24), nn.SiLU(), nn.Dropout(.10),
                                    nn.Linear(24, 12), nn.SiLU())
        self.labels = nn.Linear(12, len(HORIZONS))
        self.router = nn.Linear(12, len(EXPERTS))

    def forward(self, context, actions):
        code = self.shared(context)
        mix = self.router(code).softmax(dim=-1)
        return self.labels(code), (mix * actions).sum(dim=-1), mix


def net_proxy(weight, move, day):
    """Approximate next 10:06 wealth change for adjacent training days only."""
    adjacent = day[1:] - day[:-1] == 1
    held = weight[:-1] * (1 + move[:-1]) / (1 + weight[:-1] * move[:-1]).clamp(min=.01)
    churn = (weight[1:] - held).abs()
    return (weight[1:] * move[1:] - PROXY_RATE * churn)[adjacent]


def loss(forecast, truth, weight, moves, days):
    pnl = net_proxy(weight, moves, days)
    if not len(pnl):
        raise ValueError("No adjacent outcomes")
    utility = 252 * (torch.log1p(pnl) - pnl.clamp(max=0).square()).mean()
    return F.smooth_l1_loss(forecast, truth, beta=.7) - .25 * utility


def fit(data, actions, truth, moves, train, test, seed, epochs=EPOCHS):
    if epochs < 1 or not len(test) or train[-1] + max(HORIZONS) >= test[0]:
        raise ValueError("Overlapping label or empty training contract")
    torch.manual_seed(seed)
    model = Allocator(data.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.025)
    ix = torch.as_tensor(train, dtype=torch.long)
    x, strategies = data[ix], actions[ix]
    observed, change = truth[ix], moves[ix]
    for _ in range(epochs):
        pred, weights, _ = model(x, strategies)
        objective = loss(pred, observed, weights, change, ix)
        if not torch.isfinite(objective):
            raise ArithmeticError("Nonfinite growth loss")
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
    model.eval()
    with torch.no_grad():
        forecasts, weights, gates = model(data[test], actions[test])
    return np.column_stack([weights.numpy(), forecasts.numpy(), gates.numpy()])


def walk(d, state: State, start, *, seeds=SEEDS, epochs=EPOCHS):
    """Incomplete years keep their denominator. A missing fit uses the neutral 50% expert."""
    if (not d.index.is_monotonic_increasing or not d.index.is_unique or not seeds
            or not all(d.index.equals(frame.index) for frame in (state.context, state.experts, state.flags))
            or tuple(state.experts) != EXPERTS):
        raise ValueError("Missing or mismatched features")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    future = outcomes(d, HORIZONS)
    z = (future.to_numpy() / risk_scale(d).to_numpy()[:, None] / np.sqrt(HORIZONS)).clip(-3., 3.)
    x = torch.as_tensor(state.context.to_numpy(dtype=np.float32))
    actions = torch.as_tensor(state.experts.fillna(0.).to_numpy(dtype=np.float32))
    y = torch.as_tensor(z, dtype=torch.float32)
    moves = torch.as_tensor(future[1].to_numpy(), dtype=torch.float32)
    usable = state.flags.usable.to_numpy(dtype=bool)
    dates = d.loc[start:].index
    if not len(dates):
        raise ValueError("Empty forecast calendar")
    cols = ["weight", "one", "five", "twenty", *("mix_" + name for name in EXPERTS)]
    result = pd.DataFrame(index=dates, columns=cols, dtype=float)
    audit = []
    for year in dates.year.unique():
        idx = annual_mask(d, year, z)
        train = idx[usable[idx]]
        test = np.flatnonzero((d.index.year == year) & (d.index >= dates[0]) & usable)
        adjacent = int(np.count_nonzero(np.diff(train) == 1))
        ready = len(train) >= MIN_HISTORY and adjacent >= MIN_HISTORY // 2 and len(test) > 0
        through = d.index[train[-1] + max(HORIZONS)] if len(train) else None
        if through is not None and through.year >= year:
            raise ValueError("A training label crossed the forecast boundary")
        if ready:
            votes = [fit(x, actions, y, moves, train, test, seed, epochs) for seed in seeds]
            values = np.mean(votes, axis=0, dtype=float)
            if (not np.isfinite(values).all() or not np.allclose(values[:, 4:].sum(axis=1), 1., atol=1e-6)
                    or np.any((values[:, 0] < 0.) | (values[:, 0] > 1.))):
                raise ArithmeticError("Invalid expert mixture")
            result.loc[d.index[test], :] = values
        elif len(test):
            result.loc[d.index[test], ["weight", "mix_half"]] = (.5, 1.)
        audit.append(dict(year=int(year), train=len(train), adjacent=adjacent, forecasts=len(test),
                          label_end=through.date().isoformat() if through is not None else "",
                          fits=len(seeds) if ready else 0, fallback_days=0 if ready else len(test)))
    return result, pd.DataFrame(audit)
