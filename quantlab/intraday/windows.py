"""Recover minute participation at real execution clocks from verified source shards."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import ROOT, START, END
from .grid import batches, layout
from .ingest import read_state
from .sources import MINUTES, REVISION, Object, digest, fetch
from .store import available

FIRST = date(2020, 1, 1)
CELLS = (*range(606, 616), 630)
MORNING = ("seen", "early_qty", "last_qty", "imbalance", "locus", "relative_mean",
           "range_bp", "jumps", "risk_bp", "down_bp", "late_push")


def selection_calendar(root, info):
    ds = []
    for key, entry in info["shards"].items():
        path = root / "days" / (key + ".parquet")
        if digest(path) != entry["days"] or entry["overlap_rows"]:
            raise ValueError("Inconsistent or overlapping observations")
        ds.append(pq.read_table(path, columns=["date"])["date"].unique().to_numpy(zero_copy_only=False))
    dates = pd.DatetimeIndex(np.unique(np.concatenate(ds)))
    if dates.min().date() < START or dates.max().date() > END:
        raise ValueError("Unexpected date range")
    week = ~dates.to_period("W-FRI").duplicated()
    month = ~dates.to_period("M").duplicated()
    return dates[(dates.year >= 2012) & (week | month | (dates == dates[-1]))]


def morning(t):
    """Only 09:31 through 09:59. No use of the same second as a 10:00 decision."""
    names, dates, _, index = layout(t)
    n = len(names)
    slot = index % 241
    keep = (slot >= 1) & (slot < 30)
    rows = (index[keep] // 241) * 29 + slot[keep] - 1
    def matrix(key):
        x = np.zeros((n, 29), dtype=float)
        x.ravel()[rows] = t[key].to_numpy()[keep]
        return x
    p, o, high, low, v = (matrix(k) for k in ("close","open","high","low","shares"))
    valid = ((p >= low) & (p <= high) & (o >= low) & (o <= high) & (low > 0) & (v > 0)
             & (matrix("flags").astype(int) % 2 == 0))
    vol = np.where(valid, v, 0.)
    quantity = vol.sum(axis=1)
    z = np.where(quantity > 0, quantity, np.nan)
    hi = np.where(valid, high, 0).max(axis=1)
    lo = np.where(valid, low, np.inf).min(axis=1)
    prior = np.c_[o[:, 0], p[:, :-1]]
    step = valid & np.c_[np.ones(n, dtype=bool), valid[:, :-1]]
    ret = np.log(np.where(step, p, 1.) / np.where(step, prior, 1.))
    total = (ret**2).sum(axis=1)
    last = np.where(valid[:, -1], p[:, -1], np.nan)
    base = np.where(valid[:, 0], o[:, 0], np.nan)
    average = (vol * p).sum(axis=1) / z
    values = dict(
        seen=valid.sum(axis=1), early_qty=quantity, last_qty=vol[:, -5:].sum(axis=1),
        imbalance=(np.sign(p-o) * vol).sum(axis=1) / z,
        locus=(last-lo) / np.where(hi > lo, hi-lo, np.nan),
        relative_mean=1e4*(last/average-1), range_bp=1e4*(hi-lo)/base,
        jumps=(ret**2).max(axis=1) / np.where(total > 0, total, np.nan),
        risk_bp=1e4*np.sqrt(total), down_bp=1e4*np.sqrt((np.minimum(ret, 0.)**2).sum(axis=1)),
        late_push=1e4*(last/np.where(valid[:, -6], p[:, -6], np.nan)-1))
    cols = {"symbol":names,"date":dates}
    for k, value in values.items():
        dtype = "int64" if k.endswith("_qty") else ("uint8" if k=="seen" else "float32")
        cols[k] = np.asarray(value, dtype=dtype)
    return pa.table(cols)


def executions(t):
    """One row per session. Quantity is zero when the quote cannot be validated."""
    names, dates, _, index = layout(t)
    slots = np.asarray(CELLS) - 570
    per = index % 241
    keep = np.isin(per, slots)
    ids = (index[keep] // 241) * len(CELLS) + np.searchsorted(slots, per[keep])
    def matrix(key):
        a = np.zeros((len(names), len(CELLS)), dtype=np.int64)
        a.ravel()[ids] = t[key].to_numpy()[keep]
        return a
    px, o, hi, lo, q, flags = (matrix(k) for k in ("close","open","high","low","shares","flags"))
    ok = (lo > 0) & (hi >= px) & (px >= lo) & (hi >= o) & (o >= lo) & (q > 0) & ((flags & 1) == 0)
    price = np.where(ok, px, 0)
    changes = np.diff(price, prepend=0, axis=1)
    cols = {"symbol":names,"date":dates}
    for i, minute in enumerate(CELLS):
        cols[f"d{minute}"] = changes[:,i].astype(np.int32)
        cols[f"q{minute}"] = np.where(ok[:, i], q[:, i], 0)
        cols[f"f{minute}"] = flags[:,i].astype(np.uint8)
    return pa.table(cols)


def object_for(key, entry):
    item = Object(MINUTES, REVISION, entry["name"], entry["bytes"], entry["sha256"])
    if item.key != key:
        raise ValueError("Input identity mismatch")
    return item


def extract(path, selected):
    source, bars, history = 0, [], []
    decisions = pa.array(selected.date, type=pa.date32())
    for batch in batches(path):
        source += len(batch)
        relevant = batch.filter(pc.greater_equal(batch["date"], FIRST))
        if len(relevant):
            bars.append(executions(relevant))
        early = batch.filter(pc.is_in(batch["date"], value_set=decisions))
        if len(early):
            history.append(morning(early))
    out = {}
    for name, tables in (("bars", bars), ("history", history)):
        if tables:
            out[name] = pa.concat_tables(tables)
    return source, out


def part(key, entry, output, selected, version, cache):
    item = object_for(key, entry)
    receipt = output / (key + ".json")
    if receipt.is_file():
        previous = json.loads(receipt.read_text(encoding="utf8"))
        if previous["version"] != version or previous["input"] != item.sha:
            raise ValueError("Use a separate root for a different release")
        for name, expected in previous["artifacts"].items():
            if digest(output / name / (key + ".parquet")) != expected:
                raise ValueError("Window cache changed")
        return previous
    with TemporaryDirectory(dir=output) as scratch:
        archive = cache / (item.key + ".parquet") if cache else None
        if archive is not None and archive.is_file() and digest(archive) == item.sha:
            path = archive
        else:
            path = fetch(item, Path(scratch) / "input.parquet")
        count, subset = extract(path, selected)
        if count != entry["rows"]:
            raise ValueError("Source coverage changed")
        stats = dict(version=version, input=item.sha, rows=count, artifacts={})
        for name, table in subset.items():
            path = output / name / (key + ".parquet")
            tmp = path.with_suffix(".tmp")
            pq.write_table(table, tmp, compression="zstd", compression_level=5,
                           use_dictionary=["symbol", "date"])
            tmp.replace(path)
            stats[name] = len(table)
            stats["artifacts"][name] = digest(path)
    receipt.with_suffix(".tmp").write_text(json.dumps(stats, sort_keys=True) + "\n", encoding="utf8")
    receipt.with_suffix(".tmp").replace(receipt)
    return stats


def run(root, output, cache, workers=2, limit=None):
    info, _ = read_state(root)
    available(info)
    if info["policy"]["revision"] != REVISION or info["policy"]["source"] != MINUTES or workers not in (1,2):
        raise ValueError("Unexpected data or concurrency")
    decisions = selection_calendar(root, info)
    version = dict(code=digest(Path(__file__)), first=FIRST.isoformat(), last=END.isoformat(),
                   schedule=decisions.strftime("%Y-%m-%d").tolist())
    for folder in ("bars", "history"):
        (output / folder).mkdir(parents=True, exist_ok=True)
    entries = sorted(info["shards"].items(), key=lambda z: ("/recent/" not in z[1]["name"], z[0]))
    totals = dict(rows=0, bars=0, history=0)
    with ThreadPoolExecutor(workers) as pool:
        jobs = {pool.submit(part,k,v,output,decisions,version,cache): k for k,v in entries[:limit]}
        try:
            for number, job in enumerate(as_completed(jobs), 1):
                record = job.result()
                for k in totals:
                    totals[k] += record.get(k, 0)
                print(number, len(jobs), jobs[job], totals["bars"], totals["history"], flush=True)
        except BaseException:
            for job in jobs:
                job.cancel()
            raise
    if len(jobs) == len(entries):
        result = dict(version=version, parts=[k for k,_ in entries], totals=totals, revision=REVISION)
        (output / "windows.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(totals, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--output", type=Path, default=ROOT.parent / "capacity")
    p.add_argument("--cache", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    run(args.root, args.output, args.cache, args.workers, args.limit)
