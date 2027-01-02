"""Full-A PIT balance sheet, cash flow and dividend completion (v1).

Data completion only.  RESEARCH ONLY.  This module fetches Eastmoney/akshare
quarterly bulk tables for 2019Q1..2026Q3 and writes local raw/curated caches.
It does not change the frozen 691-factor or 50-strategy scorecards, and it does
not invent PIT industry, free-float shares, delisted history or analyst
expectations.

Usage
-----
python -X utf8 -m quantlab.pit_finance_ext --stage fetch --workers 3
python -X utf8 -m quantlab.pit_finance_ext --stage curate
python -X utf8 -m quantlab.pit_finance_ext --stage all
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from .utils import now_iso, write_json

ROOT = Path(__file__).resolve().parents[1]
LAKE = ROOT / "data_lake"
RAW_DIR = LAKE / "raw" / "eastmoney" / "fin_ext"
CURATED = LAKE / "curated"
META = LAKE / "meta"

QUARTERS = [f"{y}Q{q}" for y in range(2019, 2027) for q in (1, 2, 3, 4)]
QUARTERS = [q for q in QUARTERS if q <= "2026Q3"]
ENDPOINTS = {"zcfz": "stock_zcfz_em", "xjll": "stock_xjll_em", "fhps": "stock_fhps_em"}


def quarter_date(quarter: str) -> str:
    y, q = quarter[:4], int(quarter[-1])
    return f"{y}{['0331', '0630', '0930', '1231'][q - 1]}"


def quarter_label(report_date: str) -> str:
    ts = pd.Timestamp(report_date)
    return f"{ts.year}Q{(ts.month - 1) // 3 + 1}"


def _numeric(df: pd.DataFrame, cols: list[str]) -> None:
    for c in cols:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")


def _effective(notice: pd.Series, report_date: str) -> pd.Series:
    """Availability = notice date + 1 calendar day; invalid/early notices -> NaT."""
    rd = pd.Timestamp(report_date)
    nd = pd.to_datetime(notice, errors="coerce").dt.normalize()
    eff = nd.where(nd >= rd) + pd.Timedelta(days=1)
    return eff.dt.strftime("%Y-%m-%d")


def normalize_balance(raw: pd.DataFrame, report_date: str) -> pd.DataFrame:
    ren = {
        "股票代码": "code6", "股票简称": "name", "资产-总资产": "total_assets",
        "负债-总负债": "total_liabilities", "股东权益合计": "total_equity",
        "资产负债率": "debt_ratio_bs", "资产-货币资金": "cash",
        "资产-应收账款": "receivables", "资产-存货": "inventory", "公告日期": "notice_date",
    }
    df = raw.rename(columns=ren).copy()
    if "code6" not in df:
        raise ValueError("zcfz raw missing 股票代码")
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df["report_date"] = pd.Timestamp(report_date).strftime("%Y-%m-%d")
    _numeric(df, ["total_assets", "total_liabilities", "total_equity", "debt_ratio_bs",
                  "cash", "receivables", "inventory"])
    df["notice_date"] = pd.to_datetime(df.get("notice_date"), errors="coerce").dt.strftime("%Y-%m-%d")
    df["effective_date"] = _effective(df["notice_date"], report_date)
    keep = ["code6", "name", "report_date", "notice_date", "effective_date", "total_assets",
            "total_liabilities", "total_equity", "debt_ratio_bs", "cash", "receivables", "inventory"]
    for c in keep:
        if c not in df:
            df[c] = pd.NA
    df = df[keep]
    df = df[df["notice_date"].notna() & df["effective_date"].notna()]
    df = df.drop_duplicates(["code6", "report_date"], keep="last")
    return df.sort_values(["code6", "report_date"]).reset_index(drop=True)


def normalize_cashflow(raw: pd.DataFrame, report_date: str) -> pd.DataFrame:
    ren = {
        "股票代码": "code6", "股票简称": "name",
        "经营性现金流-现金流量净额": "ocf_cum", "公告日期": "notice_date",
    }
    df = raw.rename(columns=ren).copy()
    if "code6" not in df:
        raise ValueError("xjll raw missing 股票代码")
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df["report_date"] = pd.Timestamp(report_date).strftime("%Y-%m-%d")
    _numeric(df, ["ocf_cum"])
    df["notice_date"] = pd.to_datetime(df.get("notice_date"), errors="coerce").dt.strftime("%Y-%m-%d")
    df["effective_date"] = _effective(df["notice_date"], report_date)
    keep = ["code6", "name", "report_date", "notice_date", "effective_date", "ocf_cum"]
    for c in keep:
        if c not in df:
            df[c] = pd.NA
    df = df[keep]
    df = df[df["notice_date"].notna() & df["effective_date"].notna()]
    df = df.drop_duplicates(["code6", "report_date"], keep="last")
    return df.sort_values(["code6", "report_date"]).reset_index(drop=True)


def normalize_dividends(raw: pd.DataFrame, report_date: str) -> pd.DataFrame:
    ren = {
        "代码": "code6", "名称": "name", "现金分红-现金分红比例": "cash_per_10",
        "现金分红-股息率": "dividend_yield_raw", "每股收益": "eps", "总股本": "total_shares",
        "预案公告日": "plan_date", "最新公告日期": "latest_date",
        "股权登记日": "record_date", "除权除息日": "ex_date", "方案进度": "progress",
    }
    df = raw.rename(columns=ren).copy()
    if "code6" not in df:
        raise ValueError("fhps raw missing 代码")
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df["report_date"] = pd.Timestamp(report_date).strftime("%Y-%m-%d")
    _numeric(df, ["cash_per_10", "dividend_yield_raw", "eps", "total_shares"])
    for c in ("plan_date", "latest_date", "record_date", "ex_date"):
        df[c] = pd.to_datetime(df.get(c), errors="coerce").dt.strftime("%Y-%m-%d")
    df["cash_per_share"] = df["cash_per_10"] / 10.0
    df["progress"] = df.get("progress", "").astype(str)
    # Only implemented cash dividends count; announced-but-cancelled plans are excluded.
    df = df[(df["progress"] == "实施分配") & df["cash_per_share"].notna()
            & (df["cash_per_share"] > 0) & df["ex_date"].notna()]
    keep = ["code6", "name", "report_date", "plan_date", "latest_date", "record_date",
            "ex_date", "cash_per_10", "cash_per_share", "dividend_yield_raw", "eps",
            "total_shares", "progress"]
    for c in keep:
        if c not in df:
            df[c] = pd.NA
    df = df[keep]
    df = df.drop_duplicates(["code6", "report_date", "ex_date"], keep="last")
    return df.sort_values(["code6", "report_date", "ex_date"]).reset_index(drop=True)


def _raw_path(endpoint: str, date: str) -> Path:
    return RAW_DIR / endpoint / f"{endpoint}_{date}.parquet"


def fetch_all(force: bool = False, workers: int = 3, sleep: float = 0.2) -> dict:
    """Fetch quarterly bulk tables; resume by skipping existing raw parquet."""
    import akshare as ak

    warnings.filterwarnings("ignore")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    tasks = []
    for q in QUARTERS:
        date = quarter_date(q)
        for endpoint in ENDPOINTS:
            tasks.append((q, date, endpoint))
    records = []
    failures = []

    def one(task):
        q, date, endpoint = task
        path = _raw_path(endpoint, date)
        if path.exists() and not force:
            df = pd.read_parquet(path)
            return {"quarter": q, "date": date, "endpoint": endpoint, "rows": int(len(df)),
                    "codes": int(df["股票代码"].nunique()) if "股票代码" in df and len(df) else
                    (int(df["代码"].nunique()) if "代码" in df and len(df) else 0),
                    "status": "cached"}
        errors = []
        for attempt in range(1, 4):
            try:
                df = getattr(ak, ENDPOINTS[endpoint])(date=date)
                if df is None:
                    raise ValueError("empty response")
                path.parent.mkdir(parents=True, exist_ok=True)
                df.to_parquet(path, index=False)
                time.sleep(sleep)
                return {"quarter": q, "date": date, "endpoint": endpoint, "rows": int(len(df)),
                        "codes": int(df["股票代码"].nunique()) if "股票代码" in df and len(df) else
                        (int(df["代码"].nunique()) if "代码" in df and len(df) else 0),
                        "status": "fetched", "attempt": attempt}
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{type(exc).__name__}: {str(exc)[:160]}")
                time.sleep(1.0 * attempt)
        return {"quarter": q, "date": date, "endpoint": endpoint, "rows": 0, "codes": 0,
                "status": "failed", "errors": errors}

    # Threads only do network/cache IO; each writes a distinct file.
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(one, t): t for t in tasks}
        for i, fut in enumerate(as_completed(futures), 1):
            rec = fut.result()
            records.append(rec)
            if rec["status"] == "failed":
                failures.append(rec)
            if i % 10 == 0 or rec["status"] == "failed":
                print(f"[pit-ext-fetch] {i}/{len(tasks)} {rec['quarter']} {rec['endpoint']} "
                      f"{rec['status']} rows={rec['rows']} elapsed={rec.get('elapsed', '')}", flush=True)
    records.sort(key=lambda r: (r["date"], r["endpoint"]))
    payload = {
        "schema": "pit_finance_ext_fetch_v1",
        "generated_at": now_iso(),
        "quarters": QUARTERS,
        "endpoints": ENDPOINTS,
        "requests": len(tasks),
        "failures": failures,
        "records": records,
        "note": "Raw Eastmoney/akshare bulk tables; later notices may reflect restatements.",
    }
    write_json(META / "pit_finance_ext_fetch.json", payload)
    print(f"[pit-ext-fetch] done requests={len(tasks)} failures={len(failures)}", flush=True)
    return payload


def _read_endpoint(endpoint: str, normalize) -> pd.DataFrame:
    parts = []
    for q in QUARTERS:
        date = quarter_date(q)
        path = _raw_path(endpoint, date)
        if not path.exists():
            continue
        raw = pd.read_parquet(path)
        if raw.empty:
            continue
        try:
            parts.append(normalize(raw, date))
        except Exception as exc:  # noqa: BLE001
            print(f"[pit-ext-curate] {endpoint} {q} skipped: {type(exc).__name__}: {str(exc)[:120]}", flush=True)
    if not parts:
        raise FileNotFoundError(f"no raw data for {endpoint} under {RAW_DIR}")
    return pd.concat(parts, ignore_index=True)


def build_curated() -> dict:
    """Normalize raw caches into local PIT tables and manifest."""
    CURATED.mkdir(parents=True, exist_ok=True)
    META.mkdir(parents=True, exist_ok=True)
    balance = _read_endpoint("zcfz", normalize_balance)
    cash = _read_endpoint("xjll", normalize_cashflow)
    div = _read_endpoint("fhps", normalize_dividends)
    balance.to_parquet(CURATED / "balance_pit.parquet", index=False)
    cash.to_parquet(CURATED / "cashflow_pit.parquet", index=False)
    div.to_parquet(CURATED / "dividend_events.parquet", index=False)

    fund_path = CURATED / "fundamentals_pit.parquet"
    ext = pd.DataFrame()
    if fund_path.exists():
        yj = pd.read_parquet(fund_path)
        yj["code6"] = yj["code6"].astype(str).str.zfill(6)
        yj["report_date"] = pd.to_datetime(yj["report_date"], errors="coerce").dt.strftime("%Y-%m-%d")
        bs = balance[["code6", "report_date", "notice_date", "effective_date", "total_assets",
                      "total_liabilities", "total_equity", "debt_ratio_bs", "cash",
                      "receivables", "inventory"]].copy()
        bs = bs.rename(columns={"notice_date": "notice_date_bs",
                                "effective_date": "effective_balance"})
        cf = cash[["code6", "report_date", "notice_date", "effective_date", "ocf_cum"]].copy()
        cf = cf.rename(columns={"notice_date": "notice_date_cf",
                                "effective_date": "effective_cashflow"})
        ext = yj.merge(bs, on=["code6", "report_date"], how="left", validate="one_to_one")
        ext = ext.merge(cf, on=["code6", "report_date"], how="left", validate="one_to_one")
        ext.to_parquet(CURATED / "fundamentals_pit_ext.parquet", index=False)

    def summary(df: pd.DataFrame) -> dict:
        return {
            "rows": int(len(df)), "codes": int(df["code6"].nunique()) if len(df) else 0,
            "report_min": str(df["report_date"].min()) if len(df) else None,
            "report_max": str(df["report_date"].max()) if len(df) else None,
            "quarters": int(df["report_date"].nunique()) if len(df) else 0,
        }
    payload = {
        "schema": "pit_finance_ext_v1",
        "generated_at": now_iso(),
        "quarters": QUARTERS,
        "balance": summary(balance),
        "cashflow": summary(cash),
        "dividends": summary(div),
        "fundamentals_ext": summary(ext) if len(ext) else None,
        "files": ["data_lake/curated/balance_pit.parquet", "data_lake/curated/cashflow_pit.parquet",
                  "data_lake/curated/dividend_events.parquet", "data_lake/curated/fundamentals_pit_ext.parquet"],
        "pit_rule": "balance/cashflow effective_date = notice_date + 1 calendar day; "
                    "dividend events only implemented (实施分配), ex_date used for PIT; "
                    "latest notices may include restatements; not a strict first-release PIT source.",
        "not_covered": ["historical PIT industry", "true historical free-float shares/market cap",
                        "delisted universe", "analyst consensus / SUE"],
    }
    write_json(META / "pit_finance_ext.json", payload)
    print(f"[pit-ext-curate] balance={len(balance)} cashflow={len(cash)} dividends={len(div)} "
          f"fund_ext={len(ext)}", flush=True)
    return payload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["fetch", "curate", "all"], default="all")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args(argv)
    if args.stage in ("fetch", "all"):
        fetch_all(force=args.force, workers=args.workers)
    if args.stage in ("curate", "all"):
        build_curated()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
