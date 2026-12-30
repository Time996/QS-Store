"""Dated CSI proxy snapshots. Never reconstruct old membership from a later constituent list."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from ..intraday.sources import digest
from . import REPORT, ROOT
from .index_data import CACHE, calendar
from .source import Market

DB="https://www.dolthub.com/api/v1alpha1/chenditc/investment_data/master"
SIZE={"000905":500,"000852":1000}
OLD,NEW="SZ300114","SZ302132"
CHANGED=pd.Timestamp("2025-02-17")
RELEASE="weights_manifest.csv"


def schedule(m):
    dates=calendar(m)
    first=dates[~dates.to_period("M").duplicated()]
    axis=m.dates
    ends=axis[~axis.to_period("M").duplicated(keep="last")]
    offsets=ends.searchsorted(first,side="left")
    if (offsets<2).any() or not axis[axis.get_indexer(first)-1].equals(ends[offsets-1]):
        raise ValueError("Incomplete pre-trade month ends")
    return pd.DataFrame(dict(date=first,close=ends[offsets-1],stale=ends[offsets-2]))


def chunks(code,stamp):
    if code not in SIZE:
        raise ValueError("Unknown index")
    # These raw months have 1,001 rows. A single DoltHub response has a 1,000 row limit.
    if code=="000852" and pd.Timestamp("2022-07-01")<=stamp<pd.Timestamp("2023-12-01"):
        return (("_SZ"," AND stock_code < '5'"),("_SH"," AND stock_code >= '5'"))
    return (("",""),)


def fetch(folder,code,stamp,offline=False):
    out=[]
    for suffix,extension in chunks(code,stamp):
        sql=(f"SELECT stock_code, weight FROM ts_index_weight WHERE index_code='{code}.SH' "
             f"AND trade_date='{stamp.date()}'"+extension)
        dest=folder/f"{code}_{stamp:%Y%m%d}{suffix}.json"
        if not dest.is_file():
            if offline:
                raise FileNotFoundError(dest)
            r=requests.get(DB,params={"q":sql},timeout=90)
            r.raise_for_status()
            data=r.json()
        else:
            data=json.loads(dest.read_bytes())
        if (data.get("query_execution_status")!="Success" or data.get("sql_query")!=sql
                or data.get("repository_owner")!="chenditc" or data.get("repository_name")!="investment_data"
                or not data.get("rows") or len(data["rows"])>1000):
            raise ValueError(f"Invalid weight response for {code} on {stamp.date()}")
        if not dest.is_file():
            dest.parent.mkdir(exist_ok=True,parents=True)
            tmp=dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(data,sort_keys=True),encoding="utf8")
            tmp.replace(dest)
        out.extend(data["rows"])
    raw=pd.DataFrame(out)
    raw["weight"]=pd.to_numeric(raw.weight,errors="raise")
    return raw


def identity(frame):
    data=frame.sort_values("stock_code")[["stock_code","weight"]].to_csv(
        index=False,float_format="%.9f",lineterminator="\n")
    return sha256(data.encode()).hexdigest()


def alias(stamp,frame):
    """Keep the contemporaneous identifier. The daily vendor separately uses a continuous key."""
    old,new=frame.symbol==OLD,frame.symbol==NEW
    if stamp<CHANGED and new.any():
        if not old.any() or frame.loc[old,"weight"].item()!=frame.loc[new,"weight"].item():
            raise ValueError("Unresolved historical security identity")
        return frame[~new].copy()
    if stamp>=CHANGED and old.any():
        raise ValueError("Obsolete identifier after relisting")
    return frame.copy()


def clean(code,stamp,raw):
    f=raw.copy()
    if (f.stock_code.isna().any() or not f.stock_code.str.fullmatch(r"[0-9]{6}\.(SH|SZ)").all()
            or f.stock_code.duplicated().any() or not np.isfinite(f.weight).all() or (f.weight<=0).any()):
        raise ValueError("Invalid constituent key, weight or duplicate")
    f["symbol"]=f.stock_code.str[-2:]+f.stock_code.str[:6]
    f=alias(stamp,f)
    if len(f)!=SIZE[code] or abs(f.weight.sum()-100.)>.05:
        raise ValueError("Unexpected membership size or weight sum")
    record=dict(code=code,date=stamp,rows=len(raw),raw_weight=raw.weight.sum(),members=len(f),
                weight=f.weight.sum(),alias_removed=len(raw)-len(f),sha256=identity(raw))
    f["weight"]=f.weight/f.weight.sum()
    f["price_key"]=f.symbol.replace({OLD:NEW})
    f["code"],f["date"]=code,stamp
    return f[["code","date","symbol","price_key","weight"]],record


def weights_by_date(m,table,lag=False):
    """Align the last completed snapshot without interpolating the next one."""
    plan=schedule(m)
    key="stale" if lag else "close"
    result={}
    for code,n in SIZE.items():
        byday={stamp:d for stamp,d in table.loc[table.code==code].groupby("date")}
        for stamp,asof in zip(plan.date,plan[key],strict=True):
            if stamp<=asof or asof not in byday:
                raise ValueError("Missing or premature month")
            f=byday[asof]
            sid=m.symbols.get_indexer(f.price_key)
            weight=f.weight.to_numpy()
            if ((sid<0).any() or len(np.unique(sid))!=n or len(sid)!=n or (weight<=0).any()
                    or not np.isclose(weight.sum(),1.,rtol=0,atol=1.e-9)):
                raise ValueError("Unknown, duplicated or incomplete benchmark")
            result[code,m.dates.get_loc(stamp)]=(sid,weight)
    return result


def load(root,report=REPORT):
    source=root/"constituents.parquet"
    spec=json.loads((root/"constituents.json").read_text())
    if spec!=contract(root,report,source):
        raise ValueError("Changed weights or benchmark contract")
    return pd.read_parquet(source)


def contract(root,report,source):
    return dict(calendar=digest(root/"calendar.json"),weights=digest(source),code=digest(Path(__file__)),
                raw=digest(report/RELEASE))


def run(root,folder,report,offline=False):
    m=Market(root)
    plan=schedule(m)
    dates=pd.DatetimeIndex(sorted(set(plan.close)|set(plan.stale)))
    tables,records=[],[]
    for stamp in dates:
        for code in SIZE:
            frame,record=clean(code,stamp,fetch(folder,code,stamp,offline))
            tables.append(frame)
            records.append(record)
    report.mkdir(parents=True,exist_ok=True)
    manifest=pd.DataFrame(records).sort_values(["code","date"]).reset_index(drop=True)
    text=manifest.to_csv(index=False,float_format="%.8f",lineterminator="\n")
    if (report/RELEASE).is_file() and text!=(report/RELEASE).read_text():
        raise ValueError("Source revision differs from the recorded monthly weights")
    table=pd.concat(tables,ignore_index=True).sort_values(["code","date","price_key"]).reset_index(drop=True)
    if table.duplicated(["date","price_key"]).any():
        raise ValueError("Repeated issuer across benchmarks")
    weights=weights_by_date(m,table)
    weights_by_date(m,table,lag=True)
    diagnostics=[]
    for (code,t),(sid,b) in weights.items():
        before=m.dates[t-1]
        # Availability audit only, never used to filter the decision universe.
        known=np.isfinite(m.close[t-1,sid])
        open_quote=np.isfinite(m.p1000[t,sid])
        diagnostics.append(dict(code=code,asof=before,date=m.dates[t],members=len(sid),
                                names_prior=known.sum(),weight_prior=b[known].sum(),
                                names_signal=open_quote.sum(),weight_signal=b[open_quote].sum(),
                                max_weight=b.max(),effective_count=1./(b@b)))
    diag=pd.DataFrame(diagnostics)
    (report/RELEASE).write_text(text,encoding="utf8")
    diag.to_csv(report/"weights_alignment.csv",index=False,float_format="%.9f")
    path=root/"constituents.parquet"
    table.to_parquet(path,index=False,compression="zstd")
    (root/"constituents.json").write_text(json.dumps(contract(root,report,path),sort_keys=True)+"\n")
    print(manifest.groupby("code").agg({"rows":"sum","members":"sum","alias_removed":"sum"}))
    print(diag.groupby("code")[["weight_prior","weight_signal","effective_count"]].mean().round(6))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--folder",type=Path,default=CACHE/"csi")
    p.add_argument("--report",type=Path,default=REPORT)
    p.add_argument("--offline",action="store_true")
    a=p.parse_args()
    run(a.root,a.folder,a.report,a.offline)
