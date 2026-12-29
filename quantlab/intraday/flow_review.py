"""Day-weighted, delayed tests of supply and demand on common quote clocks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import CORE, END, order_flow
from .audit import REPORT
from .depth import DEPTH_REV
from .order_flow import HISTORY, HORIZONS, LEVELS, RESULT, SESSIONS, WINDOWS
from .prints import TICKER
from .sources import digest

TEST_START = "2026-07-17"
PRIMARY = (3, 60)
STAMP = ["date", "ticker", "time_s"]


def read_panel(folder):
    path = folder / "samples.parquet"
    info = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
    if (info["revision"] != DEPTH_REV or info["cutoff"] != END.isoformat()
            or info["code"] != digest(Path(order_flow.__file__)) or digest(path) != info["result"]):
        raise ValueError("Rebuild changed observations before scoring")
    x = pd.read_parquet(path)
    x["date"] = pd.to_datetime(x.date)
    calendar = sorted(x.date.unique())
    if (x.duplicated(STAMP).any() or len(calendar) != 30 or calendar[20] != pd.Timestamp(TEST_START)
            or x.date.max().date() > END or set(x.ticker) != set(CORE)
            or not x.groupby(["date", "ticker"]).size().eq(454).all()
            or not x.groupby("ticker").date.nunique().eq(30).all()):
        raise ValueError("Broken shared calendar")
    return x.sort_values(STAMP).reset_index(drop=True)


def feature_sets(tape, contemporaneous=False):
    base = ["spread"] + ([] if contemporaneous else [f"past{w}" for w in HISTORY])
    static = [f"obi{k}" for k in WINDOWS]
    prints = [f"signed{w}" for w in HISTORY] if tape else []
    events = [f"ofi{h}_{k}" for h in HISTORY for k in range(1, LEVELS + 1)]
    best = [f"ofi{h}_1" for h in HISTORY]
    return {
        "flat": [], "price": base, "static": static, "ofi60": ["ofi60_1"], "level1": best,
        "ten": events, **({"tape": prints} if tape else {}),
        "quotes": base + static, "base": base + static + prints,
        "best": base + static + prints + best, "all": base + static + prints + events,
    }


def equal_days(dates):
    s = pd.Series(np.asarray(dates))
    if not len(s) or s.isna().any():
        raise ValueError("Missing trading dates")
    return (1. / (s.groupby(s).transform("size") * s.nunique())).to_numpy()


def ridge(train, test, label, features, penalty=.1):
    """Day-balanced population scaling. Test labels never enter this function."""
    if (not len(train) or not len(test) or train.date.max() >= test.date.min() or penalty <= 0
            or any(k.startswith(("future_", "buy_", "sell_", "vwap_")) or k == label for k in features)):
        raise ValueError("Invalid split, features or penalty")
    if not features:
        return np.zeros(len(test))
    x = train[features].to_numpy(dtype=float)
    xt = test[features].to_numpy(dtype=float)
    y = train[label].to_numpy(dtype=float)
    if not all(np.isfinite(a).all() for a in (x, xt, y)):
        raise ValueError("Non-finite regression inputs")
    w = equal_days(train.date)
    mean = w @ x
    sigma = np.sqrt(w @ (x - mean)**2)
    sigma[sigma < 1e-10] = 1.
    x, xt = (x - mean) / sigma, (xt - mean) / sigma
    intercept = w @ y
    weighted = x.T * w
    system = weighted @ x + penalty * np.eye(len(features))
    slopes = np.linalg.solve(system, weighted @ (y - intercept))
    return intercept + xt @ slopes


def opportunity(y, score):
    """Positive y means executing the buy now saves money. Reverse for an existing sale."""
    if y.shape != score.shape or not np.isfinite(score).all():
        raise ValueError("Invalid timing scores")
    return np.where(score < 0, -y, 0.)


def execution_metrics(day, score, suffix):
    buy = day["buy" + suffix].to_numpy()
    sell = day["sell" + suffix].to_numpy()
    ok = np.isfinite(buy) & np.isfinite(sell)
    def avg(x, mask=ok):
        return x[mask].mean() if mask.any() else np.nan
    b, s = opportunity(buy, score), opportunity(sell, -score)
    savings = .5 * (b + s)
    delay = .5 * (score != 0)
    stats = dict(quotes=int(ok.sum()), buy_bp=avg(b), sell_bp=avg(s), equal_bp=avg(savings),
                 versus_split_bp=avg(savings + .25 * (buy + sell)), delayed=avg(delay),
                 penalty_1bp=avg(savings - delay), penalty_5bp=avg(savings - 5 * delay))
    if day.ticker.iloc[0] == TICKER:
        vwap = day["vwap" + suffix].to_numpy()
        valid = np.isfinite(vwap)
        weighted = .5 * (opportunity(vwap, score) + opportunity(-vwap, -score))
        stats.update(vwaps=int(valid.sum()), vwap_bp=avg(weighted, valid))
    return stats


def metrics(test, forecasts, label, suffix):
    """One record per stock, day and method. All methods use the very same row set."""
    if not test.index.is_unique or test.ticker.nunique() != 1 or not forecasts.index.equals(test.index):
        raise ValueError("Prediction rows do not match observed clocks")
    if not np.isfinite(forecasts.to_numpy()).all() or not np.isfinite(test[label]).all():
        raise ValueError("Missing predictions or labels")
    rows = []
    for day, group in test.groupby("date", sort=True):
        y = group[label].to_numpy(dtype=float)
        changed = y != 0.
        for name, pred in forecasts.loc[group.index].items():
            score = pred.to_numpy(dtype=float)
            rho = np.corrcoef(y, score)[0, 1] if score.std() > 1e-12 and y.std() > 1e-12 else np.nan
            hit = (y[changed] * score[changed] > 0).mean() if changed.any() and name != "flat" else np.nan
            execution = execution_metrics(group, score, suffix) if suffix else {}
            rows.append(dict(ticker=group.ticker.iloc[0], date=day, task=label, method=name,
                             observations=len(y), moves=int(changed.sum()), corr=rho, hit=hit,
                             mse=np.mean((y - score)**2), mae=np.mean(abs(y - score)), **execution))
    return pd.DataFrame(rows)


def compare(daily, reference="base"):
    """Paired percentile ranges over observed dates. No independent-clock assumption."""
    results = []
    for (code, label), table in daily.groupby(["ticker", "task"], sort=True):
        matrix = table.pivot(index="date", columns="method", values="mse")
        n = len(matrix)
        if matrix.isna().any().any() or n < 2 or matrix[reference].min() <= 0:
            raise ValueError("Incomplete or degenerate matched daily errors")
        ix = np.random.default_rng(1729).integers(n, size=(9999, n))
        base = matrix[reference].to_numpy()
        base_draw = base[ix].mean(axis=1)
        for name, model in table.groupby("method", sort=True):
            error = matrix[name].to_numpy()
            low, high = np.quantile(1 - error[ix].mean(axis=1) / base_draw, [.025, .975])
            drops = 1 - (error.sum() - error) / (base.sum() - base)
            row = dict(ticker=code, task=label, method=name, control=reference, days=n,
                       observations=model.observations.sum(), moves=model.moves.sum(),
                       rmse=np.sqrt(error.mean()), mae=model.mae.mean(), corr=model["corr"].mean(),
                       hit=model.hit.mean(), improvement=1 - error.mean() / base.mean(), lo=low, hi=high,
                       won=int((error < base).sum()), omit_min=drops.min(), omit_max=drops.max())
            for key in ("quotes", "vwaps", "equal_bp", "versus_split_bp", "buy_bp", "sell_bp",
                        "penalty_1bp", "penalty_5bp", "delayed", "vwap_bp"):
                if key in model and model[key].notna().any():
                    row[key] = model[key].sum() if key in ("quotes", "vwaps") else model[key].mean()
            if "equal_bp" in model and model.equal_bp.notna().all():
                gains = model.sort_values("date").equal_bp.to_numpy()
                row["bp_lo"], row["bp_hi"] = np.quantile(gains[ix].mean(axis=1), [.025, .975])
            results.append(row)
    return pd.DataFrame(results)


def aligned(frame, columns, label, delay=0, horizon=0):
    stop = np.where(frame.time_s < SESSIONS[0][1], SESSIONS[0][1], SESSIONS[1][1])
    grid = frame.loc[frame.time_s + delay + horizon < stop]
    features = grid.dropna(subset=columns)
    usable = features.dropna(subset=[label])
    n = pd.concat([x.groupby("date").size().rename(key) for x, key in [
        (grid, "grid"), (features, "observed"), (usable, "labeled")]], axis=1).fillna(0).astype(int)
    n["test"] = n.index >= pd.Timestamp(TEST_START)
    train = usable[usable.date < TEST_START]
    test = usable[usable.date >= TEST_START]
    return train, test, n.reset_index().assign(ticker=frame.ticker.iloc[0], task=label)


def run(folder, report):
    panel = read_panel(folder)
    days, coverage, predictions = [], [], []
    for code, frame in panel.groupby("ticker", sort=True):
        for delay, horizon in ((0, 0), *HORIZONS):
            suffix = f"_{delay}_{horizon}" if delay else ""
            label = "future" + suffix if delay else "past60"
            groups = feature_sets(code == TICKER, not delay)
            train, test, n = aligned(frame, groups["all"], label, delay, horizon)
            coverage.append(n)
            if train.date.nunique() < 2 or test.date.nunique() < 2:
                continue
            forecasts = pd.DataFrame({k: ridge(train, test, label, cols) for k, cols in groups.items()},
                                     index=test.index)
            days.append(metrics(test, forecasts, label, suffix))
            if (delay, horizon) == PRIMARY:
                predictions.append(pd.concat([test[STAMP], forecasts], axis=1))
    daily = pd.concat(days, ignore_index=True)
    summary = compare(daily)
    report.mkdir(parents=True, exist_ok=True)
    selected = (daily.ticker == TICKER) & daily.task.eq("future_3_60")
    for name, data in (("scores", summary), ("days", daily[selected]), ("coverage", pd.concat(coverage))):
        data.to_csv(report / ("flow_" + name + ".csv"), index=False, float_format="%.8f")
    pd.concat(predictions, ignore_index=True).to_parquet(folder / "linear.parquet", index=False)
    core = summary[(summary.ticker == TICKER) & summary.task.eq("future_3_60")]
    print(core[["method", "days", "observations", "corr", "hit", "improvement", "won",
                "equal_bp", "vwap_bp"]].round(5).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=RESULT)
    p.add_argument("--report", type=Path, default=REPORT)
    args = p.parse_args()
    run(args.folder, args.report)
