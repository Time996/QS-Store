"""Prior-day sorted A-share style returns, plus market participation and tail gauges."""

from pathlib import Path
import argparse

import duckdb
import numpy as np
import pandas as pd

from . import DAILY, END, PRIMARY, ROOT

DRIVERS = ["market", "small", "hot", "leader", "volatile"]


def lag(x, n=1):
    z = np.empty_like(x, dtype=float)
    z[:n] = np.nan
    z[n:] = x[:-n]
    return z


def load_window(rows, dates):
    if rows.duplicated(["date", "stock_code"]).any():
        raise ValueError("Duplicate stock day")
    col, names = pd.factorize(rows.stock_code, sort=True)
    day = dates.get_indexer(rows.date)
    if day.min() < 0:
        raise ValueError("Unknown trading day")

    def wide(name):
        a = np.full((len(dates), len(names)), np.nan)
        a[day, col] = rows[name].to_numpy(dtype=float, na_value=np.nan)
        return a
    return wide


def spreads(feature, eligible, r):
    """Rank before observing r; a suspended constituent gets a zero mark for the day."""
    ranks = pd.DataFrame(np.where(eligible, feature, np.nan)).rank(axis=1, pct=True).to_numpy()
    def side(mask):
        n = mask.sum(axis=1)
        return np.where(mask, np.nan_to_num(r, nan=0.0), 0).sum(axis=1)/np.where(n > 0, n, np.nan)
    return side(ranks >= .8) - side(ranks <= .2)


def styles(rows, dates):
    w = load_window(rows, dates)
    price = w("close")*w("factor")
    px = pd.DataFrame(price).ffill(limit=5).to_numpy()
    amount = w("amount")
    cap = w("circ_mv")
    st = w("is_st")
    r = (px / lag(px)-1).clip(-.25,.25)
    risk = pd.DataFrame(r).rolling(20, min_periods=16).std().to_numpy()
    trend = px / lag(px, 60) - 1
    liq = pd.DataFrame(amount).rolling(20, min_periods=16).mean().to_numpy()
    valid = ((st == 0) & (amount > 0) & (liq >= 20_000_000) & (cap > 0)
             & np.isfinite(risk) & np.isfinite(trend))
    pool = lag(valid) == 1
    count = pool.sum(axis=1)
    mark = np.where(pool, np.nan_to_num(r, nan=0.0), 0)
    denom = np.where(count > 0, count, np.nan)
    market = mark.sum(axis=1)/denom
    prior_amount = lag(liq)
    out = pd.DataFrame({
        "market": market, "pool": count, "breadth": np.sign(mark).sum(axis=1)/denom,
        "tail": ((mark >= .07).sum(axis=1)-(mark <= -.07).sum(axis=1))/denom,
        "panic": (mark <= -.07).sum(axis=1)/denom,
        "dispersion": np.sqrt(np.maximum(0, (mark**2).sum(axis=1)/denom-market**2)),
        "cash_surge": np.where(pool & (amount > 0), (amount/np.where(prior_amount>0,prior_amount,np.nan)).clip(0, 10), 0).sum(axis=1)/denom,
        "small": -spreads(lag(cap),pool,r),
        "hot": spreads(lag(liq/cap),pool,r),
        "leader": spreads(lag(trend),pool,r),
        "volatile": spreads(lag(risk),pool,r),
    }, index=dates)
    return out.where(out.pool >= 200)


def fill_cap(rows, replacement):
    """Reconstruct free float from reported volume and turnover (%), for missing caps only."""
    subset = rows.merge(replacement, on=["date","stock_code"], how="left",validate="one_to_one")
    valid = (subset.turn>0) & (subset.volume>0) & (subset.close>0)
    use = valid & ~subset.circ_mv.gt(0)
    estimate = subset.volume * subset.close * 100 / subset.turn.where(valid)
    subset["circ_mv"] = subset.circ_mv.astype(float).where(~use,estimate)
    subset["inferred"] = use
    return subset


def make(panel: Path, output: Path, infer=True):
    with duckdb.connect(config={"threads": 2, "memory_limit":"850MB"}) as db:
        db.read_parquet(str(panel)).create_view("src")
        if infer:
            db.read_parquet(str(panel.with_name("daily.parquet"))).create_view("raw")
            db.read_parquet(str(panel.with_name("valuation.parquet"))).create_view("valuation")
            replacement = db.execute("""select date,stock_code,d.volume,v.turn from raw d
                join valuation v using(date,stock_code) where date>'2026-09-30' and date<=?""",[END]).df()
        dates = pd.DatetimeIndex(db.execute("select distinct date from src where date<=? order by date", [END]).df().date)
        blocks = []
        for year in dates.year.unique():
            ix = np.flatnonzero(dates.year == year)
            window = dates[max(0, ix[0]-70):ix[-1]+1]
            rows = db.execute("""select date,stock_code,close,factor,amount,is_st,circ_mv from src
                         where date between ? and ? and stock_code<>? and left(stock_code,2) in ('00','30','60','68')""",
                              [window[0], window[-1], PRIMARY]).df()
            if infer and year == 2026:
                rows = fill_cap(rows,replacement)
            group = styles(rows, window).loc[dates[ix]]
            group["inferred_caps"] = (rows.groupby("date").inferred.sum().reindex(group.index,fill_value=0)
                                      if "inferred" in rows else 0)
            blocks.append(group)
            print("style",year,len(group),group.pool.median(),flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(blocks).rename_axis("date").to_parquet(output)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", type=Path, default=DAILY/"panel.parquet")
    p.add_argument("--output", type=Path, default=ROOT/"style.parquet")
    p.add_argument("--no-cap-estimate", action="store_true")
    args = p.parse_args()
    make(args.panel, args.output,not args.no_cap_estimate)
