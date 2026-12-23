"""Compute the user's Alpha191 + PV31 factor library on full-A daily bars.

Source library copied verbatim from:
  D:\\pycharm\\00沃尔核材\\TCN\\alpha_factors.py  -> quantlab/user_alpha_factors.py

Important adaptation:
- The original per-stock `_rank` ranks the *entire* series (look-ahead for a
  factor panel). In full-A computation it is replaced by a causal expanding
  percentile rank (min_periods=20). Original cross-sectional rank semantics
  are therefore approximated as time-series percentile; outputs are then
  cross-sectionally ranked when computing IC.
- 2026-12-22: benchmark = CSI300 (000300) open/close from data/quant.db.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_settings
from .utils import now_iso, write_json


_AF = None
_BENCH = None


def _causal_rank(v):
    s = v if isinstance(v, pd.Series) else pd.Series(v)
    return s.astype(float).expanding(min_periods=20).rank(pct=True)


def _init_worker(bench: pd.DataFrame):
    global _AF, _BENCH
    from . import user_alpha_factors as af

    af._rank = _causal_rank
    _AF = af
    _BENCH = bench


def _compute_chunk(items: list[tuple[str, pd.DataFrame]]):
    out = []
    for code, df in items:
        x = df.merge(_BENCH, on="date", how="left")
        x["vwap"] = x["amount"] / x["volume"].replace(0, np.nan)
        a = _AF.compute_all_alpha_factors(x, benchmark_df=x[["date", "benchmark_open", "benchmark_close"]])
        a = a.drop(columns=[c for c in ("PV_",) if c in a.columns], errors="ignore")
        fac = pd.DataFrame({"date": x["date"].values, "code": code})
        for c in a.columns:
            fac[c] = a[c].to_numpy(dtype=np.float32)
        out.append(fac)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--chunk", type=int, default=20)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)
    s = load_settings()
    repo = Path(s["paths"].root)
    lake = repo / "data_lake"
    t0 = time.time()
    bars = pd.read_parquet(
        lake / "curated" / "daily_bars.parquet",
        columns=["date", "code", "open", "high", "low", "close", "volume", "amount"],
    )
    bars = bars.sort_values(["code", "date"]).reset_index(drop=True)
    con = sqlite3.connect(str(repo / "data" / "quant.db"))
    bench = pd.read_sql_query("SELECT date, open, close FROM index_daily WHERE index_code='000300' ORDER BY date", con)
    con.close()
    bench["date"] = bench["date"].astype(str)
    bench = bench.rename(columns={"open": "benchmark_open", "close": "benchmark_close"})
    codes = bars["code"].drop_duplicates().tolist()
    if args.limit:
        codes = codes[: args.limit]
    groups = {c: g.reset_index(drop=True) for c, g in bars[bars.code.isin(codes)].groupby("code", sort=False)}
    chunks = []
    for i in range(0, len(codes), args.chunk):
        chunks.append([(c, groups[c]) for c in codes[i:i + args.chunk]])
    print(f"[user-alpha] codes={len(codes)} chunks={len(chunks)} workers={args.workers}", flush=True)
    out_dir = lake / "factors" / "user_alpha_v1" / "parts"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_cols = None
    rows = 0
    errors = 0
    t1 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(bench,)) as ex:
        futs = {ex.submit(_compute_chunk, ch): ch for ch in chunks}
        done_chunks = 0
        for fut in as_completed(futs):
            try:
                df = fut.result()
            except Exception as exc:  # noqa: BLE001
                errors += 1
                print(f"[user-alpha] chunk error: {type(exc).__name__}: {str(exc)[:160]}", flush=True)
                continue
            if df.empty:
                continue
            if all_cols is None:
                all_cols = [c for c in df.columns if c not in ("date", "code")]
                # keep only columns with any variation in this first successful chunk
                keep = ["date", "code"] + [c for c in all_cols if df[c].notna().any() and df[c].nunique(dropna=True) > 1]
                drop = [c for c in all_cols if c not in keep]
                print(f"[user-alpha] first chunk cols={len(all_cols)} keep={len(keep)-2} drop={len(drop)}", flush=True)
                all_cols = keep[2:]
            df = df[["date", "code"] + all_cols]
            rows += len(df)
            df.to_parquet(out_dir / f"part-{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.parquet", index=False, engine="pyarrow")
            done_chunks += 1
            if done_chunks % 10 == 0 or done_chunks == len(chunks):
                print(f"[user-alpha] {done_chunks}/{len(chunks)} chunks rows={rows:,} errors={errors} elapsed={time.time()-t1:.0f}s", flush=True)
    manifest = {
        "generated_at": now_iso(), "source": "user alpha_factors.py (Alpha191 + PV31)", "source_path": "D:\\pycharm\\00沃尔核材\\TCN\\alpha_factors.py",
        "copied_to": "quantlab/user_alpha_factors.py", "rows": rows, "codes": len(codes), "chunks": len(chunks),
        "chunks_failed": errors, "factors": all_cols or [], "n_factors": len(all_cols or []),
        "adaptation": "original _rank (full-series rank) replaced with causal expanding rank min_periods=20; benchmark=CSI300 000300; values float32; PV31 included in compute_all_alpha_factors output.",
        "note": "Not all 222 columns are meaningful: placeholders/zeros excluded on first chunk. Nonzero count may differ slightly by stock; columns kept from first successful chunk.",
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (lake / "factors" / "user_alpha_v1" / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[user-alpha] done rows={rows:,} codes={len(codes)} factors={len(all_cols or [])} errors={errors} elapsed={time.time()-t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
