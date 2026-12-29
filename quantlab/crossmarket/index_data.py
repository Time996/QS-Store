"""Verifiable CSI price, total return and publicly reported fund references."""
from __future__ import annotations

import argparse
import json
import re
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from ..intraday.sources import digest
from . import END, FIRST, REPORT, ROOT, DAILY
from .source import Market


ANCHOR = pd.Timestamp("2019-12-31")
PRICE = {"H00905":"000905","H00852":"000852"}
FUNDS = {"H00905":("000478","002311","006729","161017"),"H00852":("005313","161039")}
ETFS = {"H00905":"510500","H00852":"512100"}
LIST = tuple(PRICE) + tuple(PRICE.values()) + tuple(ETFS.values()) + sum(FUNDS.values(),())
EVENTS = {"510500":"2022-08-26","512100":"2022-09-02"}
CACHE = DAILY.parent/"references"
CSI = "https://www.csindex.com.cn/csindex-home/perf/index-perf"
FUND = "https://fund.eastmoney.com/pingzhongdata/"


def calendar(market):
    dates = market.dates[market.dates >= FIRST]
    if dates[-1] != pd.Timestamp(END) or market.dates[market.dates.get_loc(dates[0])-1] != ANCHOR:
        raise ValueError("Bad trading calendar anchor")
    return dates


def field(text,key):
    """Do not execute JavaScript in fund downloads."""
    prefix = re.search(r"\bvar\s+"+re.escape(key)+r"\s*=\s*",text)
    if not prefix:
        raise ValueError(f"Missing fund field {key}")
    return json.JSONDecoder().raw_decode(text[prefix.end():])[0]


def index_returns(payload,code,dates):
    rows = payload.get("data")
    if str(payload.get("code")) != "200" or not rows:
        raise ValueError("No index data")
    f = pd.DataFrame(rows)
    if not (f.indexCode == code).all():
        raise ValueError("Index code mismatch")
    series = f.set_index(pd.to_datetime(f.tradeDate,format="%Y%m%d")).close.astype(float)
    if not series.index.is_unique or not series.index.is_monotonic_increasing:
        raise ValueError("Index dates not unique and ordered")
    expected = dates.insert(0,ANCHOR)
    prices = series.loc[ANCHOR:dates[-1]]
    if not prices.index.equals(expected) or not (np.isfinite(prices) & (prices>0)).all():
        raise ValueError("Unexpected, missing or padded index date")
    return prices.pct_change(fill_method=None).iloc[1:].rename(code),prices


def fund_returns(text,code,dates):
    if field(text,"fS_code") != code:
        raise ValueError("Fund code mismatch")
    name = field(text,"fS_name")
    f = pd.DataFrame(field(text,"Data_netWorthTrend"))
    day = pd.to_datetime(f.x,unit="ms",utc=True).dt.tz_convert("Asia/Shanghai")
    f.index = pd.DatetimeIndex(day.dt.normalize().dt.tz_localize(None))
    f = f.loc[(f.index>=ANCHOR) & (f.index<=dates[-1])]
    if not f.index.is_unique or not f.index.is_monotonic_increasing or f.empty or f.index[0] != ANCHOR:
        raise ValueError("Inconsistent fund clock")
    if not (np.isfinite(f.y) & (f.y>0)).all():
        raise ValueError("Invalid NAV")
    changes = f.equityReturn/100.
    err = (changes-f.y.pct_change(fill_method=None)).abs()
    returns = changes.iloc[1:]
    if not (np.isfinite(returns) & (returns>-1.) & (returns.abs()<.30)).all():
        raise ValueError("Invalid reported daily change")
    unexpected = f.index[(err>.0001) & (f.unitMoney.fillna("")=="")]
    allowed = pd.DatetimeIndex([EVENTS[code]]) if code in EVENTS else pd.DatetimeIndex([])
    if not unexpected.equals(allowed):
        raise ValueError(f"Unexplained daily NAV change for {code}")
    # A weekend quarter-end NAV is folded forward once. Never fill a missing trading date.
    extra = returns.index.difference(dates)
    if (len(dates.difference(returns.index)) or not (extra.is_quarter_end & (extra.dayofweek>=5)).all()
            or returns.index[-1] > dates[-1]):
        raise ValueError("Fund calendar gap or unexpected off-calendar NAV")
    adjusted = (1+returns).groupby(dates[dates.searchsorted(returns.index)]).prod()-1.
    if not adjusted.index.equals(dates):
        raise ValueError("Wrong aligned fund grid")
    return adjusted.rename(code),dict(name=name,offcalendar=len(extra),
                         nav_events=int((err>.0001).sum()),exceptions=len(unexpected))


def fetch(code,folder):
    if code not in LIST:
        raise ValueError("Unknown reference")
    index = code in PRICE or code in PRICE.values()
    path = folder / (code+".json" if index else code+"_nav.js")
    if not path.is_file():
        if index:
            uri = CSI+f"?indexCode={code}&startDate=20191220&endDate={END:%Y%m%d}"
        else:
            uri = FUND+code+".js"
        r = requests.get(uri,timeout=40)
        r.raise_for_status()
        if len(r.content)>10_000_000:
            raise ValueError("Oversized reference input")
        path.parent.mkdir(exist_ok=True,parents=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(r.content)
        tmp.replace(path)
    return path.read_text(encoding="utf-8-sig")


def signature(values):
    return sha256(values.to_csv(float_format="%.12f",lineterminator="\n",date_format="%Y-%m-%d")
                  .encode("utf-8")).hexdigest()


def load(root):
    f = pd.read_parquet(root/"references.parquet")
    if tuple(f) != LIST or not f.index.equals(calendar(Market(root))) or not np.isfinite(f.to_numpy()).all():
        raise ValueError("Misaligned references")
    receipt = json.loads((root/"references.json").read_text(encoding="utf8"))
    if receipt["sha"] != signature(f) or receipt["policy"] != digest(Path(__file__)):
        raise ValueError("Changed references")
    return f


def run(root,daily,folder,report):
    m=Market(root)
    dates=calendar(m)
    raw=daily/"index_daily.parquet"
    if digest(raw)!=json.loads((root/"calendar.json").read_text(encoding="utf8"))["daily"]["index_daily"]:
        raise ValueError("Stale index audit base")
    local=pd.read_parquet(raw,filters=[("index_code","==","000905")])
    local.index=pd.DatetimeIndex(local.date)
    local=local.loc[local.index.isin(dates),"close"]
    series,metadata=[],[]
    for code in LIST:
        text=fetch(code,folder)
        if code in PRICE or code in PRICE.values():
            payload=json.loads(text)
            x,px=index_returns(payload,code,dates)
            info=dict(name=payload["data"][0]["indexNameCn"])
            if code=="000905":
                error=abs(px.reindex(local.index)-local)
                if not len(error) or not (error<.00501).all():
                    raise ValueError("CSI 500 misalignment")
                info.update(matched=len(error),max_diff=error.max())
        else:
            x,info=fund_returns(text,code,dates)
        metadata.append(dict(code=code,days=len(x),first=x.index.min(),last=x.index.max(),
                             series_sha=signature(x.to_frame()),**info))
        series.append(x)
    frame=pd.concat(series,axis=1)
    frame.index.name="date"
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Missing observation")
    for index,etf in ETFS.items():
        if frame[index].corr(frame[etf])<.97:
            raise ValueError("ETF reference does not track underlying index")
    proof=dict(sha=signature(frame),policy=digest(Path(__file__)))
    meta=root/"references.json"
    if meta.exists() and json.loads(meta.read_text(encoding="utf8"))["sha"] != proof["sha"]:
        raise ValueError("Reference returns changed. Audit separately before replacing a run.")
    frame.to_parquet(root/"references.parquet",compression="zstd")
    meta.write_text(json.dumps(proof,sort_keys=True)+"\n",encoding="utf8")
    checked=load(root)
    report.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(metadata).to_csv(report/"reference_coverage.csv",index=False,float_format="%.7f")
    print("verified",len(checked),len(metadata),proof["sha"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--daily",type=Path,default=DAILY)
    p.add_argument("--cache",type=Path,default=CACHE)
    p.add_argument("--report",type=Path,default=REPORT)
    args=p.parse_args()
    run(args.root,args.daily,args.cache,args.report)
