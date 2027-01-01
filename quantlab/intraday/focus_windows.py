"""Build a local, resumable execution tape for a fixed set of SH/SZ names.

The requested list controls storage only. Never use the union of future holdings
to form an investment universe. No network requests unless --collect is given.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import END, ROOT
from .grid import batches
from .ingest import read_state
from .sources import MINUTES, REVISION, digest, fetch
from .store import available
from .windows import CELLS, executions, object_for

FIRST = date(2023, 1, 1)
FOLDER = ROOT.parent / "focus"
DEFAULT = ROOT.parents[2] / "reports" / "composite_enhance_v5_selections.csv"


def universe(plan):
    """Read security identifiers only. No price, return or performance fields."""
    cells = pd.read_csv(plan, usecols=["picks"], keep_default_na=False, dtype=str).picks
    names = set(s for row in cells for s in row.split("|"))
    if not names or any(not re.fullmatch(r"(sh|sz)\.\d{6}", s) for s in names):
        raise ValueError("Expected nonempty SH/SZ codes")
    return tuple(sorted(name.upper().replace(".", "") for name in names))


def subset(table, names):
    keep = pc.and_(pc.is_in(table["symbol"], value_set=pa.array(names)),
                   pc.and_(pc.greater_equal(table["date"], FIRST), pc.less_equal(table["date"], END)))
    return table.filter(keep)


def keys(table):
    return list(zip(table["symbol"].to_pylist(), table["date"].to_pylist(), strict=True))


def selected_parts(root, names):
    info, _ = read_state(root)
    available(info)
    if info["policy"]["source"] != MINUTES or info["policy"]["revision"] != REVISION:
        raise ValueError("Unpinned feed")
    found = set()
    for key, entry in sorted(info["shards"].items()):
        if "days" not in entry:
            if entry["sessions"]:
                raise ValueError("Expected a day archive")
            continue
        f = root / "days" / (key + ".parquet")
        if entry["overlap_rows"] or digest(f) != entry["days"]:
            raise ValueError("Changed or overlapping daily inventory")
        rows = keys(subset(pq.read_table(f, columns=["symbol", "date"], use_threads=False), names))
        if not rows:
            continue
        if len(set(rows)) != len(rows) or found.intersection(rows):
            raise ValueError("Duplicated stock day")
        found.update(rows)
        yield key, entry, rows
    if {s for s, _ in found} != set(names):
        raise ValueError("No execution data for a requested stock")


def fingerprint(names):
    return dict(feed=MINUTES, revision=REVISION, first=FIRST.isoformat(), last=END.isoformat(),
                list_hash=sha256("\n".join(names).encode()).hexdigest(), clocks=list(CELLS),
                code={p: digest(Path(__file__).with_name(p)) for p in ("grid.py", "windows.py")}, version=1)


def require_days(data, expected):
    actual = keys(data)
    if len(actual) != len(expected) or set(actual) != set(expected):
        raise ValueError("Stock-day coverage changed")


def extract(path, names, count):
    source = 0
    selected = []
    for t in batches(path):
        source += len(t)
        group = subset(t, names)
        if len(group):
            selected.append(executions(group))
    if not selected or source != count:
        raise ValueError("Source row mismatch")
    return pa.concat_tables(selected)


def materialize(job, names, output, cache, temp, collect):
    key, entry, expected = job
    item = object_for(key, entry)
    path = output / (key + ".parquet")
    receipt = path.with_suffix(".json")
    meta = dict(input=item.sha, daily=entry["days"], sessions=len(expected), **fingerprint(names))
    if not receipt.is_file():
        if not collect:
            raise FileNotFoundError(f"No verified tape for {key}")
        with TemporaryDirectory(dir=temp) as scratch:
            archive = cache / path.name if cache else None
            if not archive or not archive.is_file() or digest(archive) != item.sha:
                archive = fetch(item, Path(scratch) / "source.parquet")
            subset_rows = extract(archive, names, entry["rows"])
            require_days(subset_rows, expected)
            tmp = path.with_suffix(".tmp")
            pq.write_table(subset_rows, tmp, compression="zstd", use_dictionary=["symbol", "date"])
            tmp.replace(path)
        with receipt.open("x", encoding="utf8") as out:
            json.dump(dict(meta, saved=digest(path)), out, sort_keys=True)
    actual = json.loads(receipt.read_text(encoding="utf8"))
    if actual != dict(meta, saved=digest(path)):
        raise ValueError("Tape or stock universe changed")
    require_days(pq.read_table(path, columns=["symbol", "date"], use_threads=False), expected)
    return path, len(expected)


def build(root, plan, output, *, collect=False, cache=None, temp=None, workers=1):
    if workers not in (1, 2):
        raise ValueError("Expected one or two readers")
    names = universe(plan)
    jobs = list(selected_parts(root, names))
    if collect:
        output.mkdir(exist_ok=True, parents=True)
    files, sessions = [], 0
    def prepare(job):
        return materialize(job, names, output, cache, temp, collect)
    with ThreadPoolExecutor(workers) as pool:
        for path, n in pool.map(prepare, jobs):
            files.append(path)
            sessions += n
            if collect:
                print("verified", len(files), "of", len(jobs), "stock-days", sessions, flush=True)
    print("names", len(names), "files", len(files), "stock-days", sessions, flush=True)
    return files


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--plan", type=Path, default=DEFAULT)
    p.add_argument("--output", type=Path, default=FOLDER)
    p.add_argument("--collect", action="store_true")
    p.add_argument("--cache", type=Path)
    p.add_argument("--temp", type=Path)
    p.add_argument("--workers", type=int, default=1)
    build(**vars(p.parse_args()))
