"""Full-A quarterly PIT financial snapshot ingestion (Eastmoney 业绩报表).

Raw fields are kept as reported; effective_date is min(latest notice date,
statutory disclosure deadline) — conservative, never after the legal deadline.
Note: Eastmoney's "最新公告日期" can reflect later restatements; the value data
may therefore contain revised numbers. Flagged in the manifest and QA.
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import akshare as ak
import pandas as pd

from .config import load_settings
from .utils import now_iso, write_json


QUARTERS = [f"{y}Q{q}" for y in range(2019, 2027) for q in (1, 2, 3, 4)]
QUARTERS = [q for q in QUARTERS if q <= "2026Q3"]


def _date_yyyymmdd(q: str) -> str:
    y, qq = q[:4], int(q[-1])
    return f"{y}{['0331', '0630', '0930', '1231'][qq - 1]}"


def _deadline(report_date: pd.Timestamp) -> pd.Timestamp:
    m = report_date.month
    if m == 3:
        return pd.Timestamp(report_date.year, 4, 30)
    if m == 6:
        return pd.Timestamp(report_date.year, 8, 31)
    if m == 9:
        return pd.Timestamp(report_date.year, 10, 31)
    return pd.Timestamp(report_date.year + 1, 4, 30)


def _normalize(raw: pd.DataFrame, report_date: str) -> pd.DataFrame:
    ren = {
        "股票代码": "code6", "股票简称": "name", "每股收益": "eps", "营业总收入-营业总收入": "revenue",
        "营业总收入-同比增长": "revenue_yoy", "净利润-净利润": "net_profit", "净利润-同比增长": "net_profit_yoy",
        "每股净资产": "bps", "净资产收益率": "roe", "每股经营现金流量": "ocf_ps",
        "销售毛利率": "gross_margin", "所处行业": "industry", "最新公告日期": "notice_date",
    }
    df = raw.rename(columns=ren).copy()
    for c in ("eps", "revenue", "revenue_yoy", "net_profit", "net_profit_yoy", "bps", "roe", "ocf_ps", "gross_margin"):
        df[c] = pd.to_numeric(df.get(c), errors="coerce")
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df["report_date"] = pd.Timestamp(report_date).strftime("%Y-%m-%d")
    df["notice_date"] = pd.to_datetime(df.get("notice_date"), errors="coerce").dt.strftime("%Y-%m-%d")
    rd = pd.Timestamp(report_date)
    dl = _deadline(rd).strftime("%Y-%m-%d")
    n = pd.to_datetime(df["notice_date"], errors="coerce")
    deadline = pd.Timestamp(dl)
    eff = n.where(n.notna() & (n <= deadline), deadline)
    df["effective_date"] = eff.dt.strftime("%Y-%m-%d")
    df["pit_note"] = "effective=min(notice,legal_deadline); notice may include restatement"
    df["quarter"] = f"{rd.year}Q{(rd.month // 3)}"
    cols = ["code6", "name", "report_date", "notice_date", "effective_date", "quarter", "eps", "revenue",
            "revenue_yoy", "net_profit", "net_profit_yoy", "bps", "roe", "ocf_ps", "gross_margin", "industry", "pit_note"]
    return df[cols].sort_values("code6").reset_index(drop=True)


def main() -> int:
    warnings.filterwarnings("ignore")
    s = load_settings()
    repo = Path(s["paths"].root)
    lake = repo / "data_lake"
    basic = pd.concat([pd.read_parquet(p) for p in (lake / "curated" / "stock_basic").glob("*.parquet")], ignore_index=True)
    valid = set(basic["code"].str[-6:])
    raw_dir = lake / "raw" / "eastmoney" / "yjbb"
    raw_dir.mkdir(parents=True, exist_ok=True)
    all_frames = []
    failed = []
    meta = []
    t0 = time.time()
    for i, q in enumerate(QUARTERS, 1):
        try:
            df = ak.stock_yjbb_em(date=_date_yyyymmdd(q))
            rd = _date_yyyymmdd(q)
            raw_path = raw_dir / f"yjbb_{rd}.parquet"
            df.to_parquet(raw_path, index=False, engine="pyarrow")
            norm = _normalize(df, rd)
            norm = norm[norm["code6"].isin(valid)].reset_index(drop=True)
            all_frames.append(norm)
            meta.append({"quarter": q, "report_date": pd.Timestamp(rd).strftime("%Y-%m-%d"), "raw_rows": int(len(df)),
                         "in_universe": int(len(norm)), "codes": int(norm.code6.nunique()),
                         "notice_min": str(norm.notice_date.min()), "notice_max": str(norm.notice_date.max())})
            print(f"[pit] {i}/{len(QUARTERS)} {q} raw={len(df)} in_universe={len(norm)}", flush=True)
        except Exception as exc:  # noqa: BLE001
            failed.append({"quarter": q, "error": str(exc)[:200]})
            print(f"[pit] {i}/{len(QUARTERS)} {q} FAILED {type(exc).__name__}: {str(exc)[:120]}", flush=True)
        time.sleep(0.3)
    if not all_frames:
        print("no data", failed)
        return 1
    full = pd.concat(all_frames, ignore_index=True)
    out = lake / "curated" / "fundamentals_pit.parquet"
    full.to_parquet(out, index=False, engine="pyarrow")
    payload = {"generated_at": now_iso(), "rows": int(len(full)), "codes": int(full.code6.nunique()),
               "quarters": len(all_frames), "min_report_date": str(full.report_date.min()),
               "max_report_date": str(full.report_date.max()), "failed": failed, "by_quarter": meta,
               "columns": list(full.columns),
               "pit_rule": "effective_date=min(notice_date, statutory_deadline); notice_date is Eastmoney latest notice, may reflect restatements; values may be revised; not strict first-release PIT."}
    write_json(lake / "meta" / "pit_finance.json", payload)
    print(f"[pit] saved {out} rows={len(full)} codes={full.code6.nunique()} failed={len(failed)} elapsed={time.time()-t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
