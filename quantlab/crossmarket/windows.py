"""Check source lineage and build integer execution prices and conservative share caps."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ..intraday import windows
from ..intraday.ingest import read_state
from ..intraday.sources import digest, REVISION, MINUTES as SOURCE
from ..intraday.store import available
from . import END, FIRST, MINUTES, REPORT, ROOT
from .signals import clocks
from .source import Market

CAPACITY = MINUTES.parent / "capacity"
CELLS = windows.CELLS


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def parts(m, folder, intraday):
    meta = read_json(folder/"windows.json")
    state, _ = read_state(intraday)
    available(state)
    calendar = read_json(m.root/"calendar.json")
    policy = state["policy"]
    expected = dict(code=digest(Path(windows.__file__)), first=FIRST, last=END.isoformat(),
                    schedule=clocks(m.dates).date.dt.strftime("%Y-%m-%d").tolist())
    if (policy != calendar["policy"] or policy["source"] != SOURCE or policy["revision"] != REVISION
            or meta["revision"] != REVISION or meta["version"] != expected or
            sorted(meta["parts"]) != sorted(state["shards"])):
        raise ValueError("Inconsistent release or schedule")
    counters = dict(rows=0, bars=0, history=0)
    paths = dict(bars=[], history=[])
    for k in meta["parts"]:
        out, ref = read_json(folder / (k+".json")), state["shards"][k]
        if (out["version"] != expected or out["input"] != ref["sha256"] or
                ref.get("days") != calendar["minute"].get(k) or out["rows"] != ref["rows"] or
                ref["overlap_rows"] != 0 or not set(out["artifacts"]).issubset(paths)):
            raise ValueError("Changed source or overlapping partitions")
        counters["rows"] += out["rows"]
        for name in paths:
            if not out.get(name, 0):
                if name in out["artifacts"]:
                    raise ValueError("Unexpected empty partition")
                continue
            path = folder/name/(k+".parquet")
            if (digest(path) != out["artifacts"][name] or
                    pq.ParquetFile(path).metadata.num_rows != out[name]):
                raise ValueError("Changed execution or morning table")
            paths[name].append(path)
            counters[name] += out[name]
    if counters != meta["totals"]:
        raise ValueError("Incomplete execution store")
    return paths


def conservative(qty, flags):
    """Zero volume or additional uncertainty is not tradable. Rounded lots lose 100."""
    if qty.shape != flags.shape or (qty < 0).any() or (qty > np.iinfo(np.int32).max).any():
        raise ValueError("Invalid quantity")
    clean = qty.astype(np.int64) - 100*((flags & 4) != 0)
    return np.where((flags & 33) != 0, 0, np.maximum(0, clean)).astype(np.int32)


def restore(batch):
    def values(prefix):
        return np.column_stack([batch[f"{prefix}{s}"].to_numpy() for s in CELLS])
    px = np.cumsum(values("d"), axis=1, dtype=np.int64)
    q = values("q")
    if (px < 0).any() or (px > np.iinfo(np.int32).max).any() or ((px > 0) != (q > 0)).any():
        raise ValueError("Inconsistent quote and reported volume")
    return px.astype(np.int32), q, conservative(q, values("f"))


def axis(m, start):
    return (int(len(m.dates)-start), len(m.symbols), len(CELLS))


def contract(m, folder):
    return dict(axes=digest(m.root/"calendar.json"), windows=digest(folder/"windows.json"),
                clocks=list(CELLS), schema=1)


class Windows:
    def __init__(self, m, folder, verify=True):
        self.start = m.dates.searchsorted(FIRST)
        receipt = read_json(folder/"map.json")
        if receipt["input"] != contract(m, folder):
            raise ValueError("Changed execution matrix inputs")
        for key in ("fen", "amounts"):
            path = folder/(key+".npy")
            if verify and receipt[key] != digest(path):
                raise ValueError("Execution array changed")
            x = np.load(path, mmap_mode="r", allow_pickle=False)
            if x.shape != axis(m,self.start) or x.dtype != np.int32:
                raise ValueError("Unexpected execution array")
            setattr(self, key, x)

    def volume(self, t, minute=610):
        if not self.start <= t < self.start+len(self.amounts):
            raise IndexError("Outside capacity coverage")
        return self.amounts[t-self.start,:,CELLS.index(minute)].astype(float)


def base_orders(m, root, raw, clean, start):
    """Freeze the old ledger. This estimates over-demand, never a fill or a return."""
    trades = pd.read_parquet(root/"transactions.parquet")
    day = m.dates.get_indexer(trades.date)-start
    if (day < 0).any() or trades.duplicated(["model","date","sid"]).any():
        raise ValueError("Unexpected original order clock")
    sid = trades.sid.to_numpy()
    fields = {"reported":raw[day,sid], "conservative":clean[day,sid,CELLS.index(610)]}
    if not np.allclose(m.p1010[day+start,sid]*trades.filled,trades.value,rtol=2.e-7):
        raise ValueError("Order price mismatch")
    rows = []
    for basis, values in fields.items():
        for (model,year), f in trades.assign(q=values,year=trades.date.dt.year).groupby(["model","year"]):
            rows.extend(mismatch(model, year, basis, f))
        for model, f in trades.assign(q=values).groupby("model"):
            rows.extend(mismatch(model, "all", basis, f))
    return pd.DataFrame(rows)


def mismatch(model, year, basis, group):
    for frac in (.01, .05, .10, 1.):
        q = group.filled.abs()
        v = group.value.abs()
        keep = np.minimum(1.,group.q * frac/q)
        yield dict(model=model, year=year, quantity=basis, participation=frac,
                   orders=len(q), over=int((q > group.q * frac).sum()),
                   notional=float(v.sum()), unmet=float(1.-v @ keep/v.sum()))


def build(root, folder, intraday, report):
    m = Market(root)
    paths = parts(m, folder, intraday)
    start = m.dates.searchsorted(FIRST)
    shape = axis(m, start)
    raw = np.zeros(shape[:2],dtype=np.int32)
    seen = np.zeros(shape[:2],dtype=bool)
    def create(key):
        out = np.lib.format.open_memmap(folder/(key+".tmp"), mode="w+", shape=shape, dtype=np.int32)
        out.fill(0)
        return out
    price, qty = create("fen"), create("amounts")
    for path in paths["bars"]:
        for b in pq.ParquetFile(path).iter_batches(batch_size=85000,use_threads=False):
            t,j = m.coordinates(b["date"].to_numpy(zero_copy_only=False), b["symbol"].to_numpy(zero_copy_only=False))
            i = t-start
            if (i<0).any() or seen[i,j].any():
                raise ValueError("Unknown or repeated stock-day")
            px, q, safe = restore(b)
            for minute, test in ((610,m.p1010), (630,m.p1030)):
                # Compare integer fen rather than doing a float equality check on a monetary amount.
                expected = np.rint(np.nan_to_num(test[t,j].astype(float))*100)
                if not np.array_equal(px[:,CELLS.index(minute)], expected):
                    raise ValueError("Clock or price mismatch between minute stores")
            raw[i,j] = q[:,CELLS.index(610)]
            price[i,j], qty[i,j] = px, safe
            seen[i,j] = True
    if np.any((m.usable[start:]>0) & ~seen):
        raise ValueError("Lost an observed minute session")
    rows = []
    for y in m.dates[start:].year.unique():
        days = np.flatnonzero(m.dates[start:].year == y)
        k = slice(days[0],days[-1]+1)
        for venue in ("SH","SZ","BJ"):
            ids = m.symbols.str.startswith(venue)
            q = qty[k][:,ids]
            active = seen[k][:,ids]
            rows.append(dict(year=y, exchange=venue, sessions=int(active.sum()),
                             names=int(active.any(axis=0).sum()), reported_1010=int((raw[k][:,ids]>0).sum()),
                             usable_1010=int((q[:,:,CELLS.index(610)]>0).sum()),
                             minutes=int((q[:,:,:10]>0).sum()),
                             six_or_more=int(((q[:,:,:10]>0).sum(axis=2)>=6).sum())))
    report.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows).to_csv(report/"capacity_coverage.csv", index=False)
    diagnostic = base_orders(m,root,raw,qty,start)
    diagnostic.to_csv(report/"capacity_original.csv",index=False,float_format="%.9f")
    price.flush()
    qty.flush()
    del price, qty, q
    signature = dict(input=contract(m,folder), cells=int(seen.sum()))
    for key in ("fen","amounts"):
        path = folder/(key+".npy")
        (folder/(key+".tmp")).replace(path)
        signature[key] = digest(path)
    tmp = folder/"map.tmp"
    tmp.write_text(json.dumps(signature,sort_keys=True)+"\n",encoding="utf8")
    tmp.replace(folder/"map.json")
    print("stock-days",signature["cells"],"shape",shape)
    print(diagnostic.query("model == 'fusion' and year == 'all'").round(6).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--capacity", type=Path, default=CAPACITY)
    p.add_argument("--intraday", type=Path, default=MINUTES)
    p.add_argument("--report", type=Path, default=REPORT)
    a = p.parse_args()
    build(a.root, a.capacity, a.intraday, a.report)
