"""Replay exchange-specific order events and audit against independent L1."""
import duckdb
import pandas as pd
from .book_history import ROOT

CACHE = ROOT/"events"


def partition():
    with duckdb.connect() as db:
        db.execute("set threads=2; set memory_limit='3GB'; set preserve_insertion_order=false")
        db.execute(f"""
        copy (
            select code,cast(time as date) as day,epoch_ms(time) as ts,message_number as seq,
                   (price*100)::int as px,volume::int as qty,
                   case when order_type=1 then 0 when direction=2 then 1 else -1 end as kind,
                   order_number as id,0 as other
            from '{ROOT}/TickData/SHOrder.parquet'
            union all
            select code,cast(time as date),epoch_ms(time),message_number,
                   case when order_type='2' then (price*100)::int
                        when order_type='U' then -1 else 0 end,volume::int,
                   case when direction=1 then 1 else -1 end,message_number,0
            from '{ROOT}/TickData/SZOrder.parquet'
            union all
            select code,cast(time as date),epoch_ms(time),message_number,
                   (price*100)::int,volume::int,
                   case when deal_type='4' then 0 else 2 end,
                   case when deal_type='4' then greatest(buy_number,sell_number) else buy_number end,
                   sell_number
            from '{ROOT}/TickData/Transaction.parquet'
        ) to '{CACHE}' (format parquet,partition_by (code,day),overwrite)
        """)


def replay(events, snapshots):
    """Input prices in cents. Order IDs are scoped to one stock and trading day."""
    from bisect import insort, bisect_left
    from collections import defaultdict
    levels = {1: {}, -1: {}}
    ladder = {1: [], -1: []}
    orders = {}
    last_hit = {}
    submitted, canceled, fast, replenished, hits = [defaultdict(int) for _ in range(5)]
    matched = compared = depth_match = missing_cancel = overdraw = 0
    flow = defaultdict(int)
    runs = defaultdict(int)
    prev = prev_ts = 0
    current = next(snapshots, None)
    for ts, px, qty, kind, oid, other in events:
        while current and current[0] < ts:
            actual = []
            for side in (1,-1):
                for key in ladder[side][:5]:
                    actual.extend((-side*key,levels[side][-side*key]))
                actual.extend([0]*(10-len(actual)%10) if len(actual)%10 else [])
            compared += 1
            if len(actual)==20:
                matched += actual[0]==current[1] and actual[10]==current[11]
                depth_match += tuple(actual)==current[1:]
            current = next(snapshots,None)
        clock = (ts+28800000)%86400000
        active = 34200000<=clock<41400000 or 46800000<=clock<53820000
        if kind in (1,-1):
            side = kind
            if px==-1 and ladder[side]:
                px = -side*ladder[side][0]
            if px<=0:
                continue
            orders[oid] = [side,px,qty,ts]
            book = levels[side]
            if px not in book:
                insort(ladder[side],-side*px)
            book[px] = book.get(px,0)+qty
            if active:
                submitted[side] += qty
                hit = last_hit.get((side,px))
                if hit and 0<=ts-hit[0]<=1000:
                    refill = min(qty,hit[1])
                    replenished[side] += refill
                    hit[1] -= refill
            continue
        if kind==2 and active:
            direction = 1 if oid>other else -1
            flow[direction*max(oid,other)] += qty*px
            if direction==prev and ts-prev_ts<=3000:
                runs[direction] += qty
            prev,prev_ts = direction,ts
        for ref in ((oid,other) if kind==2 else (oid,)):
            order = orders.get(ref)
            if not order:
                missing_cancel += kind==0
                continue
            side,price,left,birth = order
            used = min(left,qty)
            overdraw += qty>left
            if active and kind==0 and (birth+28800000)%86400000>=34200000:
                canceled[side] += used
                if 0<=ts-birth<=1000:
                    fast[side] += used
            if active and kind==2 and ref==min(oid,other):
                hits[side] += used
                last_hit[side,price] = [ts,used]
            levels[side][price] -= used
            if levels[side][price]==0:
                del levels[side][price]
                ladder[side].pop(bisect_left(ladder[side],-side*price))
            order[2] -= used
            if order[2]==0:
                del orders[ref]

    def skew(values,base):
        return values[1]/max(1,base[1])-values[-1]/max(1,base[-1])

    def imbalance(buy,sell):
        return (buy-sell)/max(1,buy+sell)

    def signed_amount(min_cents):
        return imbalance(sum(v for k,v in flow.items() if k>0 and v>=min_cents),
                         sum(v for k,v in flow.items() if k<0 and v>=min_cents))

    return dict(compared=compared,best_match=matched,depth_match=depth_match,
                unmatched_cancel=missing_cancel,overdraw=overdraw,
                cancel_skew=-skew(canceled,submitted),fast_cancel_skew=-skew(fast,submitted),
                large_flow=signed_amount(50000000),active_flow=signed_amount(0),
                persistence=imbalance(runs[1],runs[-1]),refill_skew=skew(replenished,hits))


def run():
    if not CACHE.exists():
        partition()
    results = []
    with duckdb.connect() as db:
        db.execute("set threads=2; set enable_progress_bar=false")
        for path in sorted((ROOT/"L1_snapshot").glob("*/*.parquet")):
            code,day = path.stem,path.parent.name
            cols = ",".join(f"round({s}{i}_price*100)::int,{s}{i}_size::bigint"
                            for s in ["bid","ask"] for i in range(1,6))
            snaps = db.execute(f"""select ts,{cols} from read_parquet(?)
                where ((ts+28800000)%86400000 between 34200000 and 41399999
                or (ts+28800000)%86400000 between 46800000 and 53819999)
                and bid5_price>0 and ask5_price>0 and bid1_price<ask1_price order by ts""",
                [str(path)]).fetchall()
            event_path = CACHE/f"code={code}"/f"day={day}"/"*.parquet"
            events = db.execute("""select ts,px,qty,kind,id,other from read_parquet(?)
                                 order by ts,seq""",[str(event_path)]).fetchall()
            result = replay(events,iter(snaps))
            results.append(dict(code=code,date=day,events=len(events),**result))
            if len(results)%6==0:
                print(day,len(results),result["best_match"],result["depth_match"],flush=True)
    pd.DataFrame(results).to_csv(ROOT/"behavior.csv",index=False)


if __name__=="__main__":
    run()
