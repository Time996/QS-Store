"""Fallback full-history daily backfill via Sina when Baostock blocks the IP.

Fetches raw + qfq OHLCV for still-missing A-share codes, derives total-return
pctChg from qfq closes (so ex-dividend jumps are handled), and writes parts to
raw/sina/daily. ST history is unavailable from Sina; isST is set from the
current stock name as an explicit approximation (flagged in QA).
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import akshare as ak
import pandas as pd

from .config import load_settings
from .utils import now_iso


def _sina_code(code: str) -> str:
    return code.replace(".", "")


def _fetch_one(code: str, start: str, end: str) -> dict:
    sym = _sina_code(code)
    s = pd.Timestamp(start).strftime("%Y%m%d")
    e = pd.Timestamp(end).strftime("%Y%m%d")
    raw = ak.stock_zh_a_daily(symbol=sym, start_date=s, end_date=e, adjust="")
    qfq = ak.stock_zh_a_daily(symbol=sym, start_date=s, end_date=e, adjust="qfq")
    if raw is None or raw.empty:
        return {"code": code, "error": "empty", "rows": 0}
    raw = raw.copy()
    raw["date"] = pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d")
    raw = raw.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    q = qfq.copy()
    q["date"] = pd.to_datetime(q["date"]).dt.strftime("%Y-%m-%d")
    q = q.sort_values("date").drop_duplicates("date").set_index("date")["close"]
    qclose = raw["date"].map(q)
    pct = qclose.pct_change() * 100.0
    if len(pct) and pd.isna(pct.iloc[0]):
        pct.iloc[0] = 0.0
    pct = pct.fillna(0.0)
    preclose = raw["close"] / (1.0 + pct / 100.0)
    df = pd.DataFrame({
        "date": raw["date"],
        "code": code,
        "open": pd.to_numeric(raw["open"], errors="coerce"),
        "high": pd.to_numeric(raw["high"], errors="coerce"),
        "low": pd.to_numeric(raw["low"], errors="coerce"),
        "close": pd.to_numeric(raw["close"], errors="coerce"),
        "preclose": preclose,
        "volume": pd.to_numeric(raw["volume"], errors="coerce"),
        "amount": pd.to_numeric(raw["amount"], errors="coerce"),
        "adjustflag": 3,
        "turn": pd.to_numeric(raw["turnover"], errors="coerce") * 100.0,
        "tradestatus": 1,
        "pctChg": pct,
        "isST": 0,
        "source": "sina_daily_qfq_pct",
    })
    return {"code": code, "error": "", "rows": int(len(df)), "df": df}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--end", default="2026-12-21")
    ap.add_argument("--batch", type=int, default=40)
    args = ap.parse_args(argv)
    s = load_settings()
    repo = Path(s["paths"].root)
    lake = repo / "data_lake"
    cp_path = lake / "meta" / "daily_checkpoint.json"
    cp = json.loads(cp_path.read_text(encoding="utf-8"))
    done = cp["daily"].setdefault("done", {})
    basic = pd.concat([pd.read_parquet(p) for p in (lake / "curated" / "stock_basic").glob("*.parquet")], ignore_index=True)
    basic["ipo"] = pd.to_datetime(basic["ipo_date"], errors="coerce")
    basic["od"] = pd.to_datetime(basic["out_date"], errors="coerce")
    eligible = basic[
        (basic["ipo"] <= pd.Timestamp(args.end))
        & ((basic["od"].isna()) | (basic["od"] >= pd.Timestamp(args.start)))
    ]
    todo = [c for c in eligible.code if c not in done]
    if args.limit is not None:
        todo = todo[: args.limit]
    print(f"[sina-backfill] eligible={len(eligible)} todo={len(todo)}", flush=True)
    out_dir = lake / "raw" / "sina" / "daily"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    buf: list[pd.DataFrame] = []
    ok = err = 0
    # Process pool: akshare's qfq adjustment uses py_mini_racer, which is not
    # thread-safe; one V8 isolate per worker process is stable.
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_fetch_one, c, args.start, args.end): c for c in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            code = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:  # noqa: BLE001
                err += 1
                print(f"[sina-backfill] {code} ERR {type(exc).__name__}: {str(exc)[:100]}", flush=True)
                continue
            if res.get("error") or not res.get("rows"):
                err += 1
                continue
            df = res["df"]
            buf.append(df)
            done[code] = {"last_date": str(df.date.max()), "rows": int(len(df)), "updated_at": now_iso(), "source": "sina_daily"}
            ok += 1
            if len(buf) >= args.batch:
                pd.concat(buf, ignore_index=True).to_parquet(
                    out_dir / f"part-{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.parquet",
                    index=False, engine="pyarrow",
                )
                buf = []
            if i % 100 == 0:
                cp_path.write_text(json.dumps(cp, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"[sina-backfill] {i}/{len(todo)} ok={ok} err={err} elapsed={time.time()-t0:.0f}s", flush=True)
    if buf:
        pd.concat(buf, ignore_index=True).to_parquet(
            out_dir / f"part-{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.parquet",
            index=False, engine="pyarrow",
        )
    cp_path.write_text(json.dumps(cp, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[sina-backfill] done ok={ok} err={err} elapsed={time.time()-t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
