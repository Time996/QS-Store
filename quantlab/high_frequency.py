"""Public Sina 5-minute bars and dated CN_Bill records. All times Shanghai."""
from pathlib import Path
import time
import json

import numpy as np
import pandas as pd
import requests

from .intraday_slice import SINA_URL, normalize_symbol
from .utils import write_json

BILL = "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_Bill."
ROOT = Path(__file__).resolve().parents[1] / "data/research/hf"


def fetch(url, **params):
    headers = {"Referer": "https://vip.stock.finance.sina.com.cn/quotes_service/view/cn_bill.php?symbol="+params["symbol"],
               "User-Agent": "Mozilla/5.0"}
    for retry in range(3):
        try:
            response = requests.get(url, params=params, headers=headers, timeout=15)
            response.raise_for_status()
            return response.json()
        except requests.RequestException:
            if retry == 2:
                raise
            time.sleep(2**retry)


def save(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def bills(symbol, day):
    params = dict(symbol=symbol,num=60,page=1,sort="ticktime",asc=0,
                  volume=0,amount=0,type=0,day=day)
    count = int(fetch(BILL+"GetBillListCount", **params))
    if count <= 0:
        raise ValueError(f"{symbol} {day} 无明细")
    rows = []
    for page in range(1, (count+59)//60+1):
        time.sleep(.3)
        records = fetch(BILL+"GetBillList", **dict(params,page=page))
        if len(records) != min(60,count-len(rows)):
            raise ValueError("分页长度不符")
        rows.extend(records)
    df = pd.DataFrame(rows)
    if not df.symbol.eq(symbol).all() or not df.ticktime.is_monotonic_decreasing:
        raise ValueError("明细证券或排序异常")
    df["datetime"] = pd.to_datetime(day+" "+df.ticktime,format="%Y-%m-%d %H:%M:%S")
    df["code"] = symbol[2:]
    for key in ["price","volume","prev_price"]:
        df[key] = pd.to_numeric(df[key])
    if not (np.isfinite(df.price) & (df.price>0) & np.isfinite(df.volume) & (df.volume>=0)).all():
        raise ValueError("成交价量无效")
    return df.iloc[::-1][["datetime","code","price","volume","prev_price","kind"]]


def seconds(df):
    # Do not infer individual trades, zero volume or prices between observations.
    groups = df.groupby(df.datetime.dt.floor("s"))
    out = groups.price.ohlc()
    out["volume"] = groups.volume.sum()
    out["records"] = groups.size()
    day = df.datetime.iloc[0].strftime("%Y-%m-%d ")
    grid = pd.date_range(day+"09:30",day+"11:30",freq="s").union(
        pd.date_range(day+"13:00",day+"15:00",freq="s"))
    out = out.reindex(grid.union(out.index))
    out["observed"] = out.records.notna()
    out["code"] = df.code.iloc[0]
    return out.rename_axis("datetime").reset_index()


def update(symbol):
    rows = fetch(SINA_URL,symbol=symbol,scale=5,ma="no",datalen=1970)
    if not rows:
        raise ValueError("无5分钟行情")
    df = pd.DataFrame(rows).rename(columns={"day":"datetime"})
    df["datetime"] = pd.to_datetime(df.datetime)
    df["code"] = symbol[2:]
    cols = ["open","high","low","close","volume","amount"]
    df[cols] = df[cols].apply(pd.to_numeric)
    if df.datetime.duplicated().any() or not np.isfinite(df[cols]).all().all():
        raise ValueError("5分钟重复或无效")
    if ((df.low<=0) | (df.low>df[["open","close"]].min(axis=1)) |
            (df.high<df[["open","close"]].max(axis=1)) | (df.volume<0) | (df.amount<0)).any():
        raise ValueError("5分钟价量异常")
    path = ROOT/"5m"/(symbol+".csv")
    df = df[["datetime","code",*cols]]
    if path.exists():
        old = pd.read_csv(path,parse_dates=["datetime"],dtype={"code":str})
        df = pd.concat([old,df]).drop_duplicates("datetime",keep="last")
    df = df.sort_values("datetime")
    save(df,path)
    return df


def run(args):
    if args.export:
        return export_panel()
    if args.day:
        day = pd.Timestamp(args.day).strftime("%Y-%m-%d")
    errors = {}
    symbols = args.symbols.split(",")
    if args.symbols == "pool":
        config = ROOT.parents[2]/"config/universe.json"
        symbols = [s["symbol"] for s in json.loads(config.read_text(encoding="utf8"))["stocks"]]
    for raw in symbols:
        symbol = normalize_symbol(raw)
        if not symbol[2:].isdigit():
            raise ValueError("证券代码应为六位数字")
        try:
            if args.day:
                name = f"{symbol}_{day}.csv"
                path = ROOT/"bills"/name
                if path.exists() and not args.refresh:
                    df = pd.read_csv(path,parse_dates=["datetime"],dtype={"code":str})
                else:
                    df = bills(symbol,day)
                    save(df,path)
                grid = seconds(df)
                save(grid,ROOT/"1s"/name)
                print(symbol,day,len(df),"明细",grid.observed.sum(),"有记录秒",df.volume.sum(),"股",flush=True)
            else:
                df = update(symbol)
                print(symbol,len(df),df.datetime.min(),df.datetime.max(),flush=True)
            audit(symbol)
        except (requests.RequestException,ValueError,KeyError,TypeError) as exc:
            errors[symbol] = str(exc)
            print(symbol,exc,flush=True)
        time.sleep(.3)
    if errors:
        return 1
    return 0


def audit(symbol):
    """Align observed sessions with the existing daily sample and report gaps."""
    path = ROOT/"5m"/(symbol+".csv")
    if not path.exists():
        return
    df = pd.read_csv(path,parse_dates=["datetime"],dtype={"code":str})
    sessions = dict(list(df.groupby(df.datetime.dt.strftime("%Y-%m-%d"))))
    daily_path = ROOT.parent/"daily.csv"
    dates = set(sessions)
    if daily_path.exists():
        daily = pd.read_csv(daily_path,dtype={"code":str})
        days = daily.loc[daily.code.eq(symbol[2:]),"date"]
        dates.update(d for d in days if min(sessions)<=d<=max(sessions))
    report = []
    for day in sorted(dates):
        bars = sessions.get(day,df.iloc[:0])
        grid = pd.date_range(day+" 09:35",periods=24,freq="5min").union(
            pd.date_range(day+" 13:05",periods=24,freq="5min"))
        missing = grid.difference(bars.datetime)
        extra = pd.DatetimeIndex(bars.datetime).difference(grid)
        complete = not len(missing) and not len(extra) and len(bars)==48
        item = dict(date=day,code=symbol[2:],bars=len(bars),complete=complete,
                    missing=missing.strftime("%H:%M").tolist(),unexpected=extra.strftime("%H:%M:%S").tolist(),
                    bar_volume=int(bars.volume.sum()))
        source = ROOT/"bills"/f"{symbol}_{day}.csv"
        if source.exists():
            ticks = pd.read_csv(source,parse_dates=["datetime"])
            volume = int(ticks.volume.sum())
            gaps = ticks.datetime.drop_duplicates().diff().dt.total_seconds().dropna()
            item.update(exact_duplicates=int(ticks.duplicated().sum()),
                        mode_gap_seconds=gaps.mode().iloc[0] if len(gaps) else None,
                        one_second_gaps=int((gaps==1).sum()), records=len(ticks), observed_seconds=ticks.datetime.nunique(),
                        min_gap_seconds=gaps.min(),
                        record_volume=volume, volume_ratio=volume/item["bar_volume"]
                        if complete and item["bar_volume"] else None)
        report.append(item)
    write_json(ROOT/"coverage"/(symbol+".json"),report)
    print(symbol,sum(x["complete"] for x in report),"/",len(report),"个完整交易日")


def export_panel():
    from .discovery import five_minute_features

    frames, days, reports = [], [], []
    for path in sorted((ROOT/"5m").glob("*.csv")):
        audit(path.stem)
        report = json.loads((ROOT/"coverage"/(path.stem+".json")).read_text(encoding="utf8"))
        reports.extend(report)
        days.append({row["date"] for row in report if row["complete"]})
        frames.append(pd.read_csv(path,parse_dates=["datetime"],dtype={"code":str}))
    if not frames:
        raise ValueError("请先下载5分钟行情")
    save(pd.DataFrame(reports),ROOT/"coverage.csv")
    dates = pd.to_datetime(sorted(set.intersection(*days)))
    if not len(dates):
        raise ValueError("无共同完整交易日")
    bars = pd.concat(frames)
    bars = bars[bars.datetime.dt.normalize().isin(dates)].sort_values(["code","datetime"])
    signals = five_minute_features(bars,dates,sorted(bars.code.unique()))
    panel = pd.concat({name:s.stack() for name,s in signals.items()},axis=1).reset_index()
    save(bars,ROOT/"panel_5m.csv")
    save(panel,ROOT/"factors_5m.csv")
    print(len(frames),"只股票",len(dates),"个共同完整日",len(bars),"根5分钟线")
    return 0
