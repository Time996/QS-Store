"""Reconcile chronological fills, minute budgets, costs, holdings and equity independently."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import DAILY, ROOT, REPORT
from .attribution import audit
from .book import sessions
from .capacity import standard
from .route import TEN
from .signals import restrictions, limit_band
from .source import Market
from .windows import CAPACITY, CELLS, Windows


def reconcile(children, curves):
    cols = ["model", "date", "sid"]
    if (children.duplicated(cols+["minute"]).any() or (children.filled == 0).any() or
            (children.filled*children.order <= 0).any() or (children.fee < 0).any() or
            not np.isfinite(children[["order","filled","value","fee"]].to_numpy()).all()):
        raise ValueError("Repeated, reversed or malformed fill")
    # Preserve the sequence in the recorded child tape, including order within a minute.
    g = children[["model","date"]].copy()
    g["phase"] = 2*children.minute + (children.filled > 0).astype(int)
    g["paid"] = children.value + children.fee
    block = g.groupby(["model","date"],sort=False)
    if (block.phase.diff() < 0).any():
        raise ValueError("Non-causal sales and purchases")
    # Cash just after each fill = end cash plus value and fees yet to be paid.
    end = curves.set_index(["model","date"]).cash.reindex(pd.MultiIndex.from_frame(g[["model","date"]]))
    cash = end.to_numpy() + block.paid.transform("sum") - block.paid.cumsum()
    if cash.isna().any() or cash.min() < -1.e-5:
        raise ArithmeticError("Part of the day required credit")
    totals = children.groupby(cols).agg(filled=("filled","sum"),value=("value","sum"),
                  fee=("fee","sum"),max_order=("order","max"),min_order=("order","min")).reset_index()
    if (totals.max_order != totals.min_order).any() or (abs(totals.filled) > abs(totals.max_order)).any():
        raise ArithmeticError("Target changed during the window")
    return totals, cash.min()


def check_prices(m, basic, store, children, fraction=.05, multiplier=1., minutes=TEN):
    if not children.minute.isin(minutes).all():
        raise ValueError("Wrong clock in fills")
    ix = children.groupby("date").indices
    ratios = np.full(len(children), np.nan)
    max_fee_diff = 0.
    for t, day in sessions(m,basic):
        if day.date not in ix:
            continue
        loc = ix[day.date]
        part = children.iloc[loc]
        j = part.sid.to_numpy(dtype=int)
        k = pd.Index(CELLS).get_indexer(part.minute)
        px = store.fen[t-store.start,j,k].astype(float)/100
        q = store.amounts[t-store.start,j,k]
        band = limit_band(m.symbols, m.dates[t:t+1], m.st[t:t+1])[0]
        b, s = restrictions(px,day.prior[j],band[j],m.st[t,j])
        filled = part.filled.to_numpy()
        if ((q <= 0).any() or day.terminal[j].any() or not np.where(filled > 0,b,s).all()
                or not np.allclose(filled*px,part.value,rtol=1.e-9)
                or ((filled > 0) & (filled % day.lot[j] != 0)).any()):
            raise ArithmeticError("Untradable child")
        ratios[loc] = abs(filled)/q
        spent = part.value.abs().groupby([part.model,part.sid]).transform("sum").to_numpy()
        if not (spent <= .01 * day.adv[j]+1.e-6).all():
            raise ArithmeticError("Daily participation cap exceeded")
        amount = abs(filled * px)
        fee = np.maximum(5.,amount*.00025) + amount*(5. + day.tax*(filled<0)
                  + 20.*np.sqrt(amount/day.adv[j]))/10000
        diff = abs(multiplier*fee - part.fee.to_numpy())
        if not np.isfinite(diff).all() or diff.max() > 1.e-6:
            raise ArithmeticError("Fee mismatch")
        max_fee_diff = max(max_fee_diff,diff.max())
    if not (np.isfinite(ratios).all() and ratios.max() <= fraction + 1.e-12):
        raise ArithmeticError("Minute capacity exceeded")
    return ratios, max_fee_diff


def run(root, daily, report, capacity, prefix="capacity"):
    m = Market(root)
    store = Windows(m,capacity)
    basic = daily/"stock_basic.parquet"
    def read(name):
        return standard(pd.read_parquet(root/(prefix+"_"+name+".parquet"))).reset_index(drop=True)
    children, curves, trades = read("fills"),read("paths"),read("orders")
    totals, minimum = reconcile(children,curves)
    ratios, error = check_prices(m,basic,store,children)
    outcome, details = audit(m,pd.read_parquet(basic),curves,trades,verified_values=totals)
    summary = children.assign(participation=ratios).groupby("model").agg(
        peak=("participation","max"), avg=("participation","mean"), slices=("filled","size"),
        gross=("value",lambda x: abs(x).sum()), cost=("fee","sum")).reset_index()
    table = summary.merge(outcome,on="model",validate="one_to_one")
    table.to_csv(report/(prefix+"_audit.csv"),index=False,float_format="%.10f")
    details.to_parquet(root/(prefix+"_detail.parquet"),index=False,compression="zstd")
    print("reconciled",len(totals),"orders",len(children),"fills","min cash",round(minimum,5),
          "peak",table.peak.max(),"max equity error",table.max_error.max(),"fee error",error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--daily", type=Path, default=DAILY)
    parser.add_argument("--capacity", type=Path, default=CAPACITY)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--prefix", default="capacity")
    a = parser.parse_args()
    run(a.root,a.daily,a.report,a.capacity,a.prefix)
