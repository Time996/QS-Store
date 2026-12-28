"""One pass over immutable SH/SZ/BJ minute files. Restart at a verified shard boundary."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import json
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import ROOT, START, END, CORE
from .grid import batches, compact, market_arrays, BREADTH, NDAYS
from .sources import MINUTES, REVISION, digest, fetch, inventory, manifest

VERSION = 1
STATE = "checkpoint.npz"


def plan(items, focus, exchanges, only=False):
    def priority(item):
        name = item.name
        if "/repair/" in name:
            return 4
        if "/recent/" in name:
            return 1
        left, right = Path(name).stem.split("-")
        if any(left <= "SZ"+code <= right for code in CORE):
            return 0
        if any(left <= left[:2]+code <= right for code in focus):
            return 2
        return 3
    files = [r for r in items if r.name.split("/")[-2] in exchanges and
             ("/recent/" not in r.name or Path(r.name).stem <= END.strftime("%Y%m"))]
    if only:
        def covers(item):
            if "/history/" not in item.name:
                return True
            left, right = Path(item.name).stem.split("-")
            return any(left <= left[:2]+code <= right for code in focus)
        files = [r for r in files if covers(r)]
    return sorted(files, key=lambda x: (priority(x), x.name))


def read_state(root: Path):
    with np.load(root/STATE, allow_pickle=False) as z:
        info = json.loads(z["manifest"].item())
        market = {k: z[k] for k in BREADTH}
    return info, market


def checkpoint(root, info, market):
    tmp = root/"state.tmp"
    with tmp.open("wb") as out:
        np.savez(out, manifest=json.dumps(info, sort_keys=True), **market)
    tmp.replace(root/STATE)


def paths(root, info, table):
    """Only published partitions. Ignores stale files left by an interrupted writer."""
    return [root/table/(key+".parquet") for key, entry in info["shards"].items() if table in entry]


def verify(root, info):
    for key, entry in info["shards"].items():
        for name in ("days", "minutes"):
            if name in entry and digest(root/name/(key+".parquet")) != entry[name]:
                raise ValueError(f"Corrupt output for {key}/{name}")


def session_filter(t, seen):
    # Older complete archives take precedence. A repair can add missing stock-days;
    # it may never silently double-count, patch or overwrite a session.
    codes = t["symbol"].combine_chunks().dictionary_encode()
    ids = codes.indices.to_numpy()
    groups = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1])+1, len(t)]
    dates = (t["date"].to_numpy()-np.datetime64(START)).astype(int)
    take = np.ones(len(t), dtype=bool)
    for start, stop in zip(groups[:-1], groups[1:], strict=True):
        symbol = codes.dictionary[ids[start]].as_py()
        days = dates[start:stop]
        if symbol in seen:
            take[start:stop] = ~seen[symbol][days]
    return (t if take.all() else t.filter(take)), int((~take).sum())


def register(t, seen):
    names = t["symbol"].combine_chunks().dictionary_encode()
    ids = names.indices.to_numpy()
    ix = (t["date"].to_numpy()-np.datetime64(START)).astype(int)
    for i, symbol in enumerate(names.dictionary.to_pylist()):
        if symbol not in seen:
            seen[symbol] = np.zeros(NDAYS, bool)
        seen[symbol][ix[ids == i]] = True


def save(root, name, item, table):
    path = root/name/(item.key+".parquet")
    tmp = path.with_suffix(".tmp")
    pq.write_table(table, tmp, compression="zstd", compression_level=9, use_dictionary=["symbol", "date"],
                   row_group_size=96_400)
    tmp.replace(path)
    return digest(path)


def process(root, item, path, seen, market, focus, only=False):
    selected = pa.array([e+c for c in focus for e in ("SH", "SZ", "BJ")])
    daily, minutes, duplicates = [], [], 0
    for raw in batches(path):
        if only:
            raw = raw.filter(pc.is_in(raw["symbol"], value_set=selected))
            if not len(raw):
                continue
        t, skipped = session_filter(raw, seen)
        duplicates += skipped
        if len(t) == 0:
            continue
        day = compact(t, market)
        register(day, seen)
        daily.append(day)
        keep = pc.is_in(t["symbol"], value_set=selected)
        if pc.any(keep).as_py():
            minutes.append(t.filter(keep))
    record = {"name": item.name, "sha256": item.sha, "bytes": item.size, "overlap_rows": duplicates,
              "rows": 0, "sessions": 0, "detail_rows": 0}
    if daily:
        days = pa.concat_tables(daily)
        record.update(days=save(root, "days", item, days), rows=pc.sum(days["observations"]).as_py(), sessions=len(days))
    if minutes:
        full = pa.concat_tables(minutes)
        record.update(minutes=save(root, "minutes", item, full), detail_rows=len(full))
    return record


def run(root, meta, exchanges, focus, scratch=None, cache=None, limit=None, reserve=250, only=False):
    items = plan(inventory(meta), focus, exchanges, only)
    if not items:
        raise ValueError("No eligible shards")
    policy = dict(version=VERSION, source=MINUTES, revision=REVISION, exchanges=sorted(exchanges),
                  start=START.isoformat(), end=END.isoformat(), focus=sorted(focus), planned=len(items))
    if only:
        policy["scope"] = "focus"
    seen = {}
    for table in ("days", "minutes"):
        (root/table).mkdir(parents=True, exist_ok=True)
    if (root/STATE).exists():
        info, market = read_state(root)
        if info["policy"] != policy:
            raise ValueError("Policy changed. Use another output directory.")
        verify(root, info)
        for p in paths(root, info, "days"):
            register(pq.read_table(p, columns=["symbol", "date"]), seen)
    else:
        info, market = {"policy": policy, "shards": {}}, market_arrays()
    done = info["shards"]
    if any(row.key in done and done[row.key]["sha256"] != row.sha for row in items):
        raise ValueError("Inconsistent input manifest")
    pending = [i for i in items if i.key not in done][:limit]
    if not pending:
        print("No pending files", flush=True)
        return
    with TemporaryDirectory(dir=scratch) as tmp, ThreadPoolExecutor(1) as pool:
        def stage(item):
            dest = cache/item.name if cache else Path(tmp)/(item.key+".parquet")
            return fetch(item, dest)
        task = pool.submit(stage, pending[0])
        for i, item in enumerate(pending):
            path = task.result()
            if i+1 < len(pending):
                task = pool.submit(stage, pending[i+1])
            if shutil.disk_usage(root).free < reserve * 2**20:
                raise OSError("Free-space guard. Move store or increase available capacity.")
            result = process(root, item, path, seen, market, focus, only)
            done[item.key] = result
            info["last_verified_utc"] = datetime.now(timezone.utc).isoformat()
            checkpoint(root, info, market)
            if not cache:
                path.unlink()
            print(len(done), len(items), item.name, result["rows"], result["detail_rows"],
                  result["overlap_rows"], "overlaps", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--manifest", type=Path, help="Local copy of pinned Hub metadata. Default downloads metadata.")
    p.add_argument("--exchanges", nargs="+", choices=["SH", "SZ", "BJ"], default=["SH", "SZ", "BJ"])
    p.add_argument("--cohort", type=Path, help="JSON produced by quantlab.intraday.cohort. Otherwise only the six core names.")
    p.add_argument("--only", nargs="+", help="Keep just these codes and skip unrelated historical shards")
    p.add_argument("--include", nargs="+", default=[])
    p.add_argument("--scratch", type=Path, help="Temporary storage for at most two input files")
    p.add_argument("--cache", type=Path, help="Optional persistent lossless archive. Allow ~30 GB for all exchanges.")
    p.add_argument("--limit", type=int, help="Maximum new shards to ingest on this invocation")
    p.add_argument("--reserve", type=int, default=250, help="Stop before starting next partition below this many MiB")
    args = p.parse_args()
    focus = set(CORE) | set(args.include)
    if args.cohort:
        focus.update(s for v in json.loads(args.cohort.read_text(encoding="utf8")).values() for s in v)
    if args.only:
        if args.cohort or args.include:
            p.error("--only is exclusive with --cohort and --include")
        focus = set(args.only)
    if any(len(s) != 6 or not s.isdigit() for s in focus):
        p.error("Expected six-digit stock codes")
    meta = json.loads(args.manifest.read_text(encoding="utf8")) if args.manifest else manifest()
    run(args.root, meta, args.exchanges, focus, args.scratch, args.cache, args.limit, args.reserve, bool(args.only))


if __name__ == "__main__":
    main()
