"""Build morning breadth from a pinned five-minute close grid and lagged peer lists."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ..intraday import START, END
from ..intraday.grid import NDAYS
from ..intraday.ingest import read_state, paths
from ..intraday.sources import digest
from ..intraday.store import available
from . import PRIMARY, MINUTES, ROOT
from .neighbors import K

GROUPS = ("market", "peer", "matched")
FIELDS = ("count", "r25", "r15", "r5", "second", "breadth", "up_tail", "down_tail", "up_run", "down_run")
# A 1 ppm integer grid keeps streaming aggregation invariant to the order of file arrival.
SCALE = 1_000_000
CLOCKS = np.array([1, 3, 5, 6], dtype=np.uint64)  # 09:35, 09:45, 09:55, 10:00
MASK = sum(1 << int(x) for x in CLOCKS)


def roster_keys(roster, anchor, k=K):
    asof = pd.to_datetime(roster["asof"])
    first = pd.to_datetime(roster["first"])
    if (not (asof < first).all() or not (first.dt.strftime("%Y-%m") == roster.month).all()
            or not (asof.dt.to_period("M") < first.dt.to_period("M")).all()
            or roster.code.eq(anchor).any() or not roster.code.str.fullmatch(r"\d{6}").all()
            or roster.duplicated(["month","code"]).any() or set(roster.kind) != set(GROUPS[1:])):
        raise ValueError("Invalid historical membership or cutoff")
    size = roster.groupby(["month","kind"]).size().unstack()
    if not size.eq(k).all().all():
        raise ValueError("Expected equal-size baskets at each rebalance")
    month = roster.month.to_numpy(dtype="datetime64[M]").astype(np.int64)
    keys = month * SCALE + roster.code.astype(np.int64).to_numpy()
    return [np.sort(keys[roster.kind.eq(g).to_numpy()]) for g in GROUPS[1:]]


def empty():
    return np.zeros((len(GROUPS),len(FIELDS),NDAYS),dtype=np.int64)


def add_batch(acc, t, baskets, anchor):
    """Never use day-end volume, quality, closing prices or future trade flags in the sample mask."""
    encoded = t["symbol"].dictionary_encode()
    lookup = np.array([int(s[2:]) if (s[:4] in {"SH60","SH68","SZ00","SZ30"} and s[2:] != anchor)
                       else -1 for s in encoded.dictionary.to_pylist()], dtype=np.int64)
    codes = lookup[encoded.indices.to_numpy()]
    delta = t["delta_fen"].flatten().to_numpy().reshape(len(t), 49)
    px = np.cumsum(delta[:, :7], axis=1)[:, CLOCKS]
    traded = t["traded_mask"].to_numpy()
    ok = (codes >= 0) & ((traded & MASK) == MASK) & (px > 0).all(axis=1)
    if not ok.any():
        return
    dates = t["date"].to_numpy(zero_copy_only=False)[ok]
    days = (dates - np.datetime64(START)).astype(np.int64)
    if np.any((days < 0) | (days >= NDAYS)):
        raise ValueError("Date outside frozen minute window")
    keys = dates.astype("datetime64[M]").astype(np.int64) * SCALE + codes[ok]
    p = px[ok]
    raw = np.clip(p[:, 3:] / p[:, :3] - 1., -.30, .30)
    r25, r15, r5 = np.rint(raw.T * SCALE).astype(np.int64)
    legs = np.diff(p, axis=1)
    stats = (np.ones(len(keys),dtype=np.int64), r25, r15, r5, r25**2, np.sign(r25),
             r25 >= SCALE*.02, r25 <= -SCALE*.02, (legs > 0).all(axis=1), (legs < 0).all(axis=1))
    # The broad basket includes the peer and matched names. All three exclude the anchor.
    for j, subset in enumerate([slice(None), *(np.isin(keys, group, kind="sort") for group in baskets)]):
        d = days[subset]
        for values, column in zip(stats, acc[j], strict=True):
            np.add.at(column, d, values[subset])


def features(acc, dates, k=K):
    frame = {}
    index = pd.date_range(START, END, name="date")
    if not dates.is_unique or not dates.is_monotonic_increasing or not dates.isin(index).all():
        raise ValueError("Unexpected market calendar")
    for name, totals in zip(GROUPS, acc, strict=True):
        n = totals[0]
        if name != "market" and n.max() > k:
            raise ValueError("Repeated constituent")
        frame[name+"_count"] = n
        denominator = np.where(n >= (300 if name=="market" else int(np.ceil(k*.5))), n, np.nan)
        for col, values in zip(FIELDS[1:], totals[1:], strict=True):
            v = values / denominator
            if col == "second":
                col = "dispersion"
                v = np.sqrt(np.maximum(0, v / SCALE**2 - frame[name+"_r25"]**2))
            elif col.startswith("r"):
                v /= SCALE
            frame[name+"_"+col] = v
    return pd.DataFrame(frame, index=index).reindex(dates)


def run(root, minutes, anchor=PRIMARY, partial=False):
    info, _ = read_state(minutes)
    available(info, partial)
    if info["policy"].get("scope") or not {"SH","SZ"}.issubset(info["policy"]["exchanges"]):
        raise ValueError("Both exchanges at full scope required")
    src = root/f"neighbors_{anchor}.parquet"
    roster = pd.read_parquet(src)
    groups = roster_keys(roster, anchor)
    calendar = pd.read_parquet(root/"style.parquet", columns=[]).index
    manifest = dict(roster=digest(src), source=info["policy"], reducer=digest(Path(__file__)), code=anchor)
    cache = root/f"context_{anchor}.npz"
    files = {p.stem:p for p in paths(minutes,info,"days")}
    checksums = {k:info["shards"][k]["days"] for k in files}
    done, acc = {}, empty()
    if cache.is_file():
        with np.load(cache,allow_pickle=False) as z:
            done = json.loads(z["done"].item())
            if (json.loads(z["manifest"].item()) != manifest or
                    any(checksums.get(k) != h for k,h in done.items())):
                raise ValueError("Different inputs. Use a fresh context cache.")
            acc[:] = z["acc"]
    for key, file in files.items():
        if digest(file) != checksums[key]:
            raise ValueError(f"Bad close grid checksum for {key}")
        if key in done:
            continue
        for batch in pq.ParquetFile(file).iter_batches(columns=["date","symbol","delta_fen","traded_mask"],
                                                        batch_size=32_768, use_threads=False):
            add_batch(acc, batch, groups, anchor)
        done[key] = checksums[key]
        if len(done) % 25 == 0 or len(done) == len(files):
            tmp = cache.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez(f, acc=acc, done=json.dumps(done), manifest=json.dumps(manifest,sort_keys=True))
            tmp.replace(cache)
            print(len(done), "of", len(files), "grids", flush=True)
    if partial:
        print("Diagnostic only. No model input published.")
        return
    frame = features(acc, calendar)
    out = root/f"context_{anchor}.parquet"
    frame.to_parquet(out)
    provenance = dict(**manifest, files=checksums, result=digest(out))
    out.with_suffix(".json").write_text(json.dumps(provenance, sort_keys=True, indent=2)+"\n", encoding="utf8")
    print(frame.filter(regex="count$").loc["2020":].describe())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--minutes",type=Path,default=MINUTES)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--code",default=PRIMARY)
    p.add_argument("--partial",action="store_true",help="Continue aggregation only, without publishing model inputs")
    args = p.parse_args()
    run(args.root,args.minutes,args.code,args.partial)
