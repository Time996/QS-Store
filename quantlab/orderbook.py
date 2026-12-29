"""L1 snapshots. Source-specific size units are never pooled."""
import json
import sqlite3
from contextlib import closing
import time

import numpy as np
import pandas as pd
import requests

from .book_history import ROOT, download

FIELDS = [f"{side}{i}_{key}" for side in ("bid","ask") for i in range(1,6)
          for key in ("price","size")]


def parse(text):
    rows = []
    for line in text.split(";"):
        key, sep, body = line.strip().partition('="')
        if not sep:
            continue
        parts = body.rstrip('"').split("~")
        if len(parts)<31 or key[4:] != parts[2]:
            raise ValueError("腾讯行情字段或股票代码不匹配")
        row = dict(code=parts[2], symbol=key[2:], source_time=pd.to_datetime(
            parts[30],format="%Y%m%d%H%M%S"),last=float(parts[3]))
        row.update(zip(FIELDS,[float(x or 0) for x in parts[9:29]]))
        rows.append(row)
    return rows


def features(df):
    stamp = df.source_time.dt
    minute = stamp.hour*60 + stamp.minute
    session = minute.between(570,689) | minute.between(780,896)
    valid = np.isfinite(df[FIELDS]).all(axis=1) & df[FIELDS].gt(0).all(axis=1)
    for side, direction in [("bid",-1),("ask",1)]:
        prices = df[[f"{side}{i}_price" for i in range(1,6)]]
        valid &= (direction*np.diff(prices.to_numpy(),axis=1)>0).all(axis=1)
    spread = df.ask1_price-df.bid1_price
    valid &= spread>0
    df = df.copy()
    df["continuous"] = session
    df["valid_book"] = valid
    mid = (df.ask1_price+df.bid1_price)/2
    df["spread_bps"] = (10000*spread/mid).where(valid)
    for n in (1,5):
        bid = sum(df[f"bid{i}_size"] for i in range(1,n+1))
        ask = sum(df[f"ask{i}_size"] for i in range(1,n+1))
        df[f"obi{n}"] = ((bid-ask)/(bid+ask)).where(valid)
    df["microprice"] = mid + spread*df.obi1/2
    return df


def history():
    import duckdb
    files = sorted((ROOT/"L1_snapshot").glob("*/*.parquet"))
    if not files:
        raise ValueError("请先运行 book history")
    reports = []
    for path in files:
        frame = duckdb.read_parquet(str(path)).df().sort_values(["ts","source_seq"])
        frame["source_time"] = pd.to_datetime(frame.ts,unit="ms",utc=True).dt.tz_convert("Asia/Shanghai")
        frame = features(frame)
        active = frame[frame.continuous & frame.valid_book]
        times = active.source_time
        gaps = times.groupby(times.dt.hour>=13).diff().dt.total_seconds().dropna()
        reports.append(dict(date=path.parent.name,code=path.stem,rows=len(frame),
                            usable=len(active),duplicate_ts=frame.ts.duplicated().sum(),
                            median_gap_s=gaps.median(),one_second_gaps=gaps.eq(1).sum(),
                            mean_obi1=active.obi1.mean(),mean_obi5=active.obi5.mean(),
                            mean_spread_bps=active.spread_bps.mean()))
    daily = pd.DataFrame(reports)
    daily.to_csv(ROOT/"daily_book.csv",index=False)
    print(daily.groupby("code")[["rows","usable","one_second_gaps"]].sum())


def collect(symbols, count, interval):
    if count<1 or interval<1 or not np.isfinite(interval):
        raise ValueError("次数和采集间隔至少为1")
    ROOT.mkdir(parents=True,exist_ok=True)
    with closing(sqlite3.connect(ROOT/"tencent.db")) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS quotes (
            symbol TEXT, source_time TEXT, received TEXT, payload TEXT,
            PRIMARY KEY(symbol,source_time))""")
        for i in range(count):
            start = time.monotonic()
            r = requests.get("https://qt.gtimg.cn/q="+",".join(symbols),timeout=10)
            r.raise_for_status()
            received = pd.Timestamp.now(tz="Asia/Shanghai").isoformat()
            rows = parse(r.content.decode("gbk"))
            if {x["symbol"] for x in rows} != set(symbols):
                raise ValueError("返回证券与请求清单不符")
            before = db.total_changes
            for row in rows:
                stamp = row.pop("source_time").isoformat()
                db.execute("INSERT OR IGNORE INTO quotes VALUES(?,?,?,?)",
                           (row["symbol"],stamp,received,json.dumps(row,allow_nan=False)))
            db.commit()
            print(f"第{i+1}次，收到{len(rows)}，新增{db.total_changes-before}",flush=True)
            if i+1<count:
                time.sleep(max(0,interval-(time.monotonic()-start)))
        latest = db.execute("""select symbol, max(source_time), received, payload
            from quotes group by symbol""").fetchall()
    frame = pd.DataFrame([dict(json.loads(raw),source_time=pd.Timestamp(ts),received=received)
                          for _,ts,received,raw in latest])
    features(frame).to_csv(ROOT/"latest.csv",index=False)


def run(args):
    if args.action == "history":
        download()
    if args.action != "live":
        history()
        return 0
    if args.symbols == "pool":
        config = ROOT.parents[2]/"config/universe.json"
        codes = [x["symbol"] for x in json.loads(config.read_text(encoding="utf8"))["stocks"]]
    else:
        codes = args.symbols.split(",")
    if not all(len(c)==6 and c.isdigit() and c[0] in "036" for c in codes):
        raise ValueError("请提供沪深股票六位代码")
    collect([("sh" if c.startswith("6") else "sz")+c for c in codes],args.count,args.interval)
    return 0
