"""Stream exchange snapshots to time-local book statistics, preserving raw core ladders."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import json
import shutil

import duckdb

from . import CORE, START, END, ROOT
from .sources import digest, inventory, fetch, manifest

DEPTH = "phields/a-share-l2-market-depth"
DEPTH_REV = "a4e9d04144f152f49ce77f75b40d099cb89bb7de"
PREFIXES = ("00", "30", "60", "68")
DEST = ROOT.parent / "depth"


def key(item):
    parts = item.name.split("/")
    return parts[2].split("=")[1], parts[3].split("=")[1]


def files(meta, prefixes):
    items = [i for i in inventory(meta, DEPTH, DEPTH_REV) if i.name.startswith("data/l2_snapshots/")]
    subset = [i for i in items if key(i)[1] in prefixes and START <= date.fromisoformat(key(i)[0]) <= END]
    if not subset or len({key(i) for i in subset}) != len(subset):
        raise ValueError("Check depth partition layout")
    return sorted(subset, key=lambda i: (key(i)[0] != "2026-07-24", key(i)))


def ladder():
    """Generate the same monotonicity and positivity rules for both sides."""
    conditions = []
    fields = []
    for i in range(1, 11):
        for side, cmp in (("ask", ">"), ("bid", "<")):
            p = f"{side}_price_{i}_x10000"
            v = f"{side}_volume_{i}"
            conditions.extend([p+">0", v+">0"])
            if i > 1:
                conditions.append(f"{p}{cmp}{side}_price_{i-1}_x10000")
            if i in (1, 3, 5, 10):
                volume = "+".join(f"cast({side}_volume_{j} as bigint)" for j in range(1, i+1))
                fields.append(f"({volume}) as {side}{i}")
        if i in (1, 3, 5, 10):
            fields.append("coalesce(ask_price_1_x10000>bid_price_1_x10000 and "
                          + " and ".join(conditions) + f",false) as ok{i}")
    return ", ".join(fields)


def book_query():
    expressions = []
    for i in (1, 3, 5, 10):
        expressions.extend([
            f"countif(ok{i})::integer as n{i}",
            f"avg((bid{i}-ask{i}) / nullif(bid{i}+ask{i},0)) filter(where ok{i})::float as obi{i}",
        ])
    return f"""
    with marked as (
        select ticker, time_ms, cumulative_volume, trade_count, last_price_x10000,
            (time_ms >= 34200000 and time_ms < 41400000)
            or (time_ms >= 46800000 and time_ms < 53820000) as regular,
            20000.0*(ask_price_1_x10000-bid_price_1_x10000)
              / nullif(ask_price_1_x10000+bid_price_1_x10000,0) as spread,
            {ladder()}
        from source
    ), assigned as (
        select *,
            case when regular then (time_ms//1800000+1)*30 end as half_hour,
            case when regular and ticker in (select code from focus)
                then time_ms//60000+1 end as minute
        from marked
    )
    select ticker,
        case when grouping(half_hour)=0 then 30 when grouping(minute)=0 then 1 else 0 end::smallint as span,
        coalesce(half_hour,minute,0)::smallint as bar_end,
        count(*)::integer as observed,
        countif(regular)::integer as regular_n,
        {",".join(expressions)},
        avg(spread) filter(where ok1)::float as spread_bps,
        avg((bid1-ask1) / nullif(bid1+ask1,0)*spread/2) filter(where ok1)::float as micro_bps,
        avg((bid10+ask10)) filter(where ok10)::float as depth_shares,
        avg((bid1+ask1) / nullif(bid10+ask10,0)) filter(where ok10)::float as best_share,
        arg_max(cumulative_volume,time_ms) as cumulative_volume,
        arg_max(trade_count,time_ms) as cumulative_trades,
        arg_max(last_price_x10000,time_ms) as last_x10000,
        max(time_ms) as last_ms
    from assigned
    group by grouping sets ((ticker,half_hour),(ticker,minute),(ticker))
    having (grouping(half_hour)=1 or half_hour is not null)
       and (grouping(minute)=1 or minute is not null)
    order by ticker, span, bar_end
    """


def bind_codes(db, name, names):
    db.execute(f"create temp table {name} (code varchar primary key)")
    if names:
        db.executemany(f"insert into {name} values (?)", [(v,) for v in sorted(names)])


def quote_path(p):
    return "'"+str(p).replace("'", "''")+"'"


def summarize(source, out, focus, raw=CORE):
    """Span 0 is ex-post only, covering auctions and continuous trading together."""
    with duckdb.connect(config={"threads": 2, "memory_limit": "1200MB"}) as db:
        db.execute("set enable_progress_bar=false")
        db.read_parquet(str(source), hive_partitioning=False).create_view("source")
        bind_codes(db, "focus", focus)
        bind_codes(db, "detail", raw)
        db.execute(f"copy ({book_query()}) to {quote_path(out/'bins.parquet')} (format parquet, compression zstd)")
        db.execute(f"""copy (
            select * from source where ticker in (select code from detail)
            order by ticker,time_ms
            ) to {quote_path(out/'ladders.parquet')} (format parquet,compression zstd)""")
        db.read_parquet(str(out/"bins.parquet")).create_view("b")
        stats = db.execute("""
            select countif(span=0),sum(observed) filter(where span=0),sum(regular_n) filter(where span=0),
                   sum(n10) filter(where span=30),sum(observed) filter(where span=30),
                   countif(span=1), countif(span=30), countif(ticker is null)
            from b""").fetchall()[0]
        rows = db.execute("select count(*) from source").fetchall()[0][0]
        if not rows or stats[1] != rows or stats[2] != stats[4] or stats[7]:
            raise ValueError("Session or source counts do not reconcile")
        db.read_parquet(str(out/"ladders.parquet")).create_view("l")
        detail, repeats = db.execute("select count(*),count(*)-count(distinct (ticker,time_ms)) from l").fetchall()[0]
        expected = db.execute("select coalesce(sum(observed),0) from b where span=0 and ticker in (select code from detail)").fetchall()[0][0]
        if detail != expected:
            raise ValueError("Incomplete detailed book")
    return dict(sessions=stats[0], observations=rows, regular=stats[2], ten_valid=stats[3],
                minute_bins=stats[5], half_hour_bins=stats[6], detail=detail, repeated_clocks=repeats)


def validate(root, info):
    for part, entry in info["parts"].items():
        for table in ("bins", "ladders"):
            if digest(root/table/(part+".parquet")) != entry[table]:
                raise ValueError(f"Corrupt depth partition: {part}/{table}")


def write_state(root, state):
    temp = root/"depth.tmp"
    temp.write_text(json.dumps(state, indent=2, sort_keys=True)+"\n", encoding="utf8")
    temp.replace(root/"depth.json")


def run(root, meta, focus, prefixes=PREFIXES, limit=None, scratch=None, cache=None):
    items = files(meta, prefixes)
    policy = dict(version=1, revision=DEPTH_REV, cutoff=END.isoformat(), core=sorted(CORE),
                  focus=sorted(focus), prefixes=sorted(prefixes), planned=len(items))
    for table in ("bins", "ladders"):
        (root/table).mkdir(parents=True, exist_ok=True)
    state = {"policy": policy, "parts": {}}
    if (root/"depth.json").exists():
        state = json.loads((root/"depth.json").read_text(encoding="utf8"))
        if state["policy"] != policy:
            raise ValueError("Use a separate depth store when changing the scope.")
        validate(root, state)
    done = state["parts"]
    if any("_".join(key(it)) in done and done["_".join(key(it))]["sha256"] != it.sha for it in items):
        raise ValueError("Unexpected input digest")
    pending = [i for i in items if "_".join(key(i)) not in done][:limit]
    if not pending:
        return
    with TemporaryDirectory(dir=scratch) as tmp, ThreadPoolExecutor(1) as pool:
        def stage(it):
            return fetch(it, cache/it.name if cache else Path(tmp)/(it.key+".parquet"))
        task = pool.submit(stage, pending[0])
        for i, item in enumerate(pending):
            path = task.result()
            if i+1 < len(pending):
                task = pool.submit(stage, pending[i+1])
            if shutil.disk_usage(root).free < 220*2**20:
                raise OSError("Low available space")
            part = "_".join(key(item))
            with TemporaryDirectory(dir=root) as workspace:
                stats = summarize(path, Path(workspace), focus)
                for table in ("bins", "ladders"):
                    p = Path(workspace)/(table+".parquet")
                    stats[table] = digest(p)
                    p.replace(root/table/(part+".parquet"))
            done[part] = dict(name=item.name, bytes=item.size, sha256=item.sha, **stats)
            write_state(root, state)
            if not cache:
                path.unlink()
            print(len(done), len(items), part, stats["observations"], stats["detail"], stats["ten_valid"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEST)
    parser.add_argument("--cohort", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--prefixes", nargs="+", choices=PREFIXES, default=PREFIXES)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--scratch", type=Path)
    args = parser.parse_args()
    focus = set(CORE)
    if args.cohort:
        focus.update(code for g in json.loads(args.cohort.read_text(encoding="utf8")).values() for code in g)
    meta = json.loads(args.manifest.read_text(encoding="utf8")) if args.manifest else manifest(DEPTH, DEPTH_REV)
    run(args.root, meta, focus, args.prefixes, args.limit, args.scratch, args.cache)


if __name__ == "__main__":
    main()
