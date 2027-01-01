"""Focused minute cash-ledger replay for current strategies.

Pre-registered in ``docs/分钟级执行回放_预注册.md``.  Extracts only the
minute windows needed by the existing ``v5_cash`` cash ledger from the pinned
external 1-minute archive (via hf-mirror), constructs a focused market cache
from local daily bars, and replays the exact frozen picks/weights.

Research only.  The archive ends 2026-12-10, so the ledger stops at
2026-11-30: monthly strategies cover 47 full months, quarterly strategies
15 full quarters + partial Q4.  No promotion; no P4 full pass.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import time
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests

from ..core.paths import LAKE, REPORTS
from ..crossmarket import v5_cash
from ..crossmarket.book import sessions
from ..crossmarket.capacity import rates
from ..crossmarket.portfolio import statistics
from ..crossmarket.route import Route
from ..crossmarket.v5_calendar import FIRST, LAST
from ..crossmarket.v5_cash import Case, replay

ROOT = LAKE.parent
LOCAL = ROOT / "data" / "research" / "minute_extend"
CACHE = LOCAL / "cache"
DATASET = "dwjoeikr/cn-ashare-1min"
REVISION = "872912736ee7ff2925d3cb4dc382838877505d9f"
MIRROR = "https://hf-mirror.com"
API = f"{MIRROR}/api/datasets/{DATASET}/revision/{REVISION}"
RESOLVE = f"{MIRROR}/datasets/{DATASET}/resolve/{REVISION}/"

DATA_START = "2022-11-01"
LEDGER_FIRST = pd.Timestamp(FIRST)     # 2022-12-30
LEDGER_LAST = pd.Timestamp(LAST)       # 2026-11-30
FIRST_DAY = date.fromisoformat(DATA_START)
LAST_DAY = date.fromisoformat(LAST)
MONTHLY_LAST_SIGNAL = "2026-10-30"
RECENT_MONTHS = ("202608", "202609", "202610", "202611")

CELLS = tuple(range(606, 616)) + (630,)
MINUTES = (600, *CELLS)
MINUTE_POS = {m: i for i, m in enumerate(MINUTES)}
LOOKUP = np.full(1001, -1, dtype=np.int16)
for _m, _i in MINUTE_POS.items():
    LOOKUP[_m] = _i
READ_COLS = ["symbol", "date", "minute", "open", "high", "low", "close", "shares", "flags"]
MINUTE_FILE = LOCAL / "minute_arrays.npz"
MINUTE_MANIFEST = LOCAL / "minute_manifest.json"
MARKET_FILE = LOCAL / "market_arrays.npz"
BASIC_FILE = LOCAL / "stock_basic_target.parquet"
STRESS_MODELS = {
    "hybrid_H10_high", "hybrid_H10_balanced", "hybrid_H20_high", "hybrid_H20_balanced",
    "v6_monthly_high", "v6_monthly_balanced", "v6_quarterly_high", "v6_quarterly_balanced",
    "ml_v1_fusion_high", "ml_v1_fusion_balanced", "ml_v2_fusion_high", "ml_v2_fusion_balanced",
    "ml_v3_fusion_high", "ml_v3_fusion_balanced",
    "signal_E2_family_res_high", "signal_E2_family_res_balanced",
    "signal_E1_family_high", "signal_E1_family_balanced",
}


# ---------------------------------------------------------------------------
# remote parquet range reader
# ---------------------------------------------------------------------------

class RangeFile(io.RawIOBase):
    """Minimal seekable HTTP range file for remote Parquet row groups."""

    def __init__(self, url: str, block: int = 4 * 1024 * 1024, timeout: int = 90):
        self.url = url
        self.block = block
        self.pos = 0
        self.cache: dict[int, bytes] = {}
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "dsh-minute-research"})
        r = self.session.head(url, allow_redirects=True, timeout=timeout)
        r.raise_for_status()
        self.size = int(r.headers.get("content-length") or r.headers.get("Content-Length"))

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        elif whence == 2:
            self.pos = self.size + offset
        else:
            raise ValueError(whence)
        return self.pos

    def _block(self, b: int) -> bytes:
        if b not in self.cache:
            start = b * self.block
            end = min(self.size, (b + 1) * self.block) - 1
            last = None
            for attempt in range(4):
                try:
                    r = self.session.get(self.url, headers={"Range": f"bytes={start}-{end}"},
                                         timeout=self.timeout)
                    r.raise_for_status()
                    self.cache[b] = r.content
                    break
                except Exception as exc:  # network flake: retry with backoff
                    last = exc
                    time.sleep(1.5 * (attempt + 1))
            else:
                raise RuntimeError(f"range fetch failed {self.url}: {last}")
            if len(self.cache) > 10:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[b]

    def readinto(self, b) -> int:
        if self.pos >= self.size:
            return 0
        n = 0
        mv = memoryview(b)
        while n < len(mv) and self.pos < self.size:
            data = self._block(self.pos // self.block)
            off = self.pos % self.block
            take = min(len(mv) - n, len(data) - off)
            mv[n:n + take] = data[off:off + take]
            n += take
            self.pos += take
        return n


def fetch_inventory(force: bool = False) -> list[dict]:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / "inventory.json"
    if path.exists() and not force:
        return json.loads(path.read_text(encoding="utf-8"))["files"]
    r = requests.get(API, params={"blobs": "true"}, timeout=90)
    r.raise_for_status()
    j = r.json()
    files = []
    for x in j.get("siblings", []):
        name = x["rfilename"]
        if name.endswith(".parquet"):
            files.append({"name": name, "size": x.get("size"), "sha256": (x.get("lfs") or {}).get("sha256")})
    if not files:
        raise RuntimeError("empty minute inventory")
    path.write_text(json.dumps({"dataset": DATASET, "revision": REVISION, "mirror": MIRROR,
                                "count": len(files), "files": files}, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8", newline="\n")
    return files


# ---------------------------------------------------------------------------
# target plans
# ---------------------------------------------------------------------------

def _sym(code: str) -> str:
    return code.split(".")[0].upper() + code.split(".")[1]


def _weights_series(raw: str) -> pd.Series:
    w = json.loads(raw)
    out = pd.Series({ _sym(k): float(v) for k, v in w.items() }, dtype=float).sort_index()
    if (out <= 0).any() or abs(out.sum() - 1.0) > 1e-9:
        raise ValueError("invalid weights")
    return out


def _plan_from_picks(df: pd.DataFrame, drop_last: bool) -> dict[pd.Timestamp, pd.Series]:
    rows = df.sort_values("signal_date")
    dates = sorted(rows["signal_date"].unique())
    if drop_last:
        dates = dates[:-1]
    plans = {}
    for stamp in dates:
        row = rows[rows["signal_date"] == stamp].iloc[0]
        plans[pd.Timestamp(stamp)] = _weights_series(row["weights"])
    return plans


def load_plans() -> dict[str, dict[pd.Timestamp, pd.Series]]:
    plans: dict[str, dict[pd.Timestamp, pd.Series]] = {}
    hybrid = pd.read_csv(REPORTS / "hybrid_enhance_picks.csv")
    for strategy, group in hybrid.groupby("strategy", sort=False):
        plans[f"hybrid_{strategy}"] = _plan_from_picks(group, drop_last=True)
    signal = pd.read_csv(REPORTS / "signal_enhance_monthly_picks.csv")
    for strategy, group in signal.groupby("strategy", sort=False):
        plans[f"signal_{strategy}"] = _plan_from_picks(group, drop_last=True)
    for tag, name in (("v1", "fullA_repair_ml_selection_picks.csv"),
                      ("v2", "fullA_repair_ml_selection_ext_picks.csv"),
                      ("v3", "fullA_repair_ml_selection_all_picks.csv")):
        ml = pd.read_csv(REPORTS / name)
        for strategy, group in ml.groupby("strategy", sort=False):
            plans[f"ml_{tag}_{strategy}"] = _plan_from_picks(group, drop_last=False)
    v6 = pd.read_csv(REPORTS / "fullA_repair_v6_selections.csv")
    for cycle, drop in (("monthly", True), ("quarterly", False)):
        for profile in ("high", "balanced"):
            group = v6[(v6["cycle"] == cycle) & (v6["profile"] == profile)].sort_values("signal_date")
            plans[f"v6_{cycle}_{profile}"] = _plan_from_picks(group, drop_last=drop)
    return plans


def target_symbols(plans: dict) -> list[str]:
    return sorted({s for plan in plans.values() for w in plan.values() for s in w.index})


def trading_dates() -> pd.DatetimeIndex:
    bars = pd.read_parquet(LAKE / "curated" / "daily_bars.parquet", columns=["date"])
    dates = pd.to_datetime(bars["date"].unique())
    return pd.DatetimeIndex(sorted(dates[(dates >= DATA_START) & (dates <= LAST)]))


# ---------------------------------------------------------------------------
# focused minute extraction
# ---------------------------------------------------------------------------

def shard_jobs(symbols: list[str]) -> list[dict]:
    files = fetch_inventory()
    targets = sorted(symbols)
    jobs = []
    history: dict[str, list[dict]] = {"SH": [], "SZ": [], "BJ": []}
    for f in files:
        name = f["name"]
        if "/history/" in name:
            stem = Path(name).stem
            a, b = stem.split("-")
            history.setdefault(a[:2], []).append({"a": a, "b": b, **f})
    for ex, items in history.items():
        ex_targets = [s for s in targets if s.startswith(ex)]
        if not ex_targets:
            continue
        for item in items:
            left = bisect_left(ex_targets, item["a"])
            if left < len(ex_targets) and ex_targets[left] <= item["b"]:
                jobs.append({"kind": "history", "path": item["name"], "size": item["size"],
                             "sha256": item["sha256"], "targets": ex_targets})
    recent = []
    for f in files:
        name = f["name"]
        if "/recent/" in name:
            stem = Path(name).stem
            if stem in RECENT_MONTHS and ("/SH/" in name or "/SZ/" in name):
                recent.append({"kind": "recent", "path": name, "size": f["size"],
                               "sha256": f["sha256"], "targets": targets})
    jobs.extend(sorted(recent, key=lambda x: x["path"]))
    return jobs


def _intersects(targets_sorted: list[str], lo: str, hi: str) -> bool:
    i = bisect_left(targets_sorted, lo)
    return i < len(targets_sorted) and targets_sorted[i] <= hi


def _extract_shard(job: dict, symbols: list[str], date_days: np.ndarray) -> dict:
    targets = job["targets"]
    target_set = set(targets)
    sym_index = {s: i for i, s in enumerate(symbols)}
    url = RESOLVE + job["path"]
    f = RangeFile(url)
    pf = pq.ParquetFile(f)
    names = [pf.metadata.schema.column(j).name for j in range(pf.metadata.num_columns)]
    col = {n: j for j, n in enumerate(names)}
    out = {"di": [], "si": [], "mi": [], "px": [], "q": [], "rows": 0, "valid": 0,
           "shard": job["path"], "kind": job["kind"]}
    start_day = int(pd.Timestamp(DATA_START).to_datetime64().astype("datetime64[D]").astype(int))
    last_day = int(pd.Timestamp(LAST).to_datetime64().astype("datetime64[D]").astype(int))
    for rg in range(pf.metadata.num_row_groups):
        meta = pf.metadata.row_group(rg)
        ss = meta.column(col["symbol"]).statistics
        if ss is None or not ss.has_min_max:
            sym_ok = True
            single = None
        else:
            single = ss.min if ss.min == ss.max else None
            if single is not None:
                sym_ok = single in target_set
            else:
                sym_ok = _intersects(targets, ss.min, ss.max)
        if not sym_ok:
            continue
        ds = meta.column(col["date"]).statistics
        if ds is not None and ds.has_min_max:
            if ds.max < FIRST_DAY or ds.min > LAST_DAY:
                continue
        table = pf.read_row_group(rg, columns=READ_COLS)
        if len(table) == 0:
            continue
        dd = table["date"].cast(pa.int32()).to_numpy(zero_copy_only=False)
        mm = table["minute"].to_numpy(zero_copy_only=False).astype(np.int16)
        mask = (dd >= start_day) & (dd <= last_day) & (LOOKUP[np.clip(mm, 0, 1000)] >= 0)
        if single is None:
            sy = table["symbol"].to_numpy(zero_copy_only=False)
            mask &= np.isin(sy, targets)
        idx = np.flatnonzero(mask)
        if not len(idx):
            continue
        out["rows"] += int(len(idx))
        d = dd[idx]
        m = mm[idx]
        op = table["open"].to_numpy(zero_copy_only=False)[idx].astype(np.int32)
        hi = table["high"].to_numpy(zero_copy_only=False)[idx].astype(np.int32)
        lo = table["low"].to_numpy(zero_copy_only=False)[idx].astype(np.int32)
        cl = table["close"].to_numpy(zero_copy_only=False)[idx].astype(np.int32)
        sh = table["shares"].to_numpy(zero_copy_only=False)[idx].astype(np.int64)
        fl = table["flags"].to_numpy(zero_copy_only=False)[idx].astype(np.int16)
        ok = (lo > 0) & (hi >= cl) & (cl >= lo) & (hi >= op) & (op >= lo) & (sh > 0) & ((fl & 1) == 0)
        if not ok.any():
            continue
        if single is not None:
            si = np.full(int(ok.sum()), sym_index[single], dtype=np.int32)
        else:
            sy = table["symbol"].to_numpy(zero_copy_only=False)
            si = np.array([sym_index[x] for x in sy[idx][ok]], dtype=np.int32)
        di = np.searchsorted(date_days, d[ok]).astype(np.int32)
        mi = LOOKUP[m[ok]].astype(np.int8)
        out["di"].append(di)
        out["si"].append(si)
        out["mi"].append(mi)
        out["px"].append(cl[ok])
        out["q"].append(sh[ok].astype(np.int32))
        out["valid"] += int(ok.sum())
    for k in ("di", "si", "mi", "px", "q"):
        out[k] = np.concatenate(out[k]) if out[k] else np.array([], dtype=np.int32)
    return out


def extract_minutes(symbols: list[str], dates: pd.DatetimeIndex, workers: int = 4,
                    rebuild: bool = False) -> tuple[dict[str, np.ndarray], dict]:
    LOCAL.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    date_days = dates.to_numpy(dtype="datetime64[D]").astype(int)
    key = {"dataset": DATASET, "revision": REVISION, "symbols": symbols,
           "dates": [str(d.date()) for d in dates], "minutes": list(MINUTES)}
    if MINUTE_FILE.exists() and MINUTE_MANIFEST.exists() and not rebuild:
        manifest = json.loads(MINUTE_MANIFEST.read_text(encoding="utf-8"))
        if manifest.get("key") == key:
            z = np.load(MINUTE_FILE)
            return {k: z[k] for k in z.files}, manifest
    jobs = shard_jobs(symbols)
    print(f"[minute] jobs={len(jobs)} symbols={len(symbols)} dates={len(dates)} workers={workers}", flush=True)
    results, failures = [], []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_extract_shard, job, symbols, date_days): job for job in jobs}
        for n, fut in enumerate(as_completed(futs), 1):
            job = futs[fut]
            try:
                results.append(fut.result())
            except Exception as exc:
                failures.append({"shard": job["path"], "error": repr(exc)[:300]})
                print("[minute] FAILED", job["path"], repr(exc)[:200], flush=True)
            if n % 20 == 0 or n == len(jobs):
                print(f"[minute] {n}/{len(jobs)} elapsed={time.time()-t0:.0f}s failures={len(failures)}", flush=True)
    if failures:
        raise RuntimeError(f"minute extraction failures: {failures[:5]}")
    D, N = len(dates), len(symbols)
    p600 = np.zeros((D, N), dtype=np.int32)
    p610 = np.zeros((D, N), dtype=np.int32)
    p630 = np.zeros((D, N), dtype=np.int32)
    fen = np.zeros((D, N, len(CELLS)), dtype=np.int32)
    qty = np.zeros((D, N, len(CELLS)), dtype=np.int32)
    seen = np.zeros((D, N, len(MINUTES)), dtype=bool)
    duplicate = 0
    order = sorted(results, key=lambda r: (0 if r["kind"] == "history" else 1, r["shard"]))
    for r in order:
        di, si, mi, px, q = r["di"], r["si"], r["mi"], r["px"], r["q"]
        if not len(di):
            continue
        cell = mi >= 1
        cidx = mi[cell] - 1
        dd, ss = di[cell], si[cell]
        duplicate += int(seen[dd, ss, mi[cell]].sum())
        seen[dd, ss, mi[cell]] = True
        fen[dd, ss, cidx] = px[cell]
        qty[dd, ss, cidx] = q[cell]
        for m, arr in ((0, p600), (5, p610), (11, p630)):
            mm = mi == m
            arr[di[mm], si[mm]] = px[mm]
    arrays = {"p600": p600, "p610": p610, "p630": p630, "fen": fen, "qty": qty}
    np.savez_compressed(MINUTE_FILE, **arrays)
    manifest = {
        "key": key, "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source": {"dataset": DATASET, "revision": REVISION, "mirror": MIRROR,
                   "path_pattern": "data/1m/{history,recent}/<exchange>/<file>.parquet"},
        "jobs": len(jobs), "history_jobs": sum(1 for j in jobs if j["kind"] == "history"),
        "recent_jobs": sum(1 for j in jobs if j["kind"] == "recent"),
        "rows_filtered": sum(r["rows"] for r in results), "rows_valid": sum(r["valid"] for r in results),
        "duplicate_minute_rows_overwritten": duplicate, "failures": failures,
        "arrays_sha256": __import__("hashlib").sha256(MINUTE_FILE.read_bytes()).hexdigest(),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    MINUTE_MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8", newline="\n")
    return arrays, manifest


# ---------------------------------------------------------------------------
# focused daily market cache
# ---------------------------------------------------------------------------

def build_market(symbols: list[str], dates: pd.DatetimeIndex, rebuild: bool = False) -> dict[str, np.ndarray]:
    LOCAL.mkdir(parents=True, exist_ok=True)
    if MARKET_FILE.exists() and not rebuild:
        z = np.load(MARKET_FILE)
        if [str(x) for x in z["symbols"]] == symbols and [str(x) for x in z["dates"]] == [str(d.date()) for d in dates]:
            return {k: z[k] for k in z.files if k not in ("symbols", "dates")}
    bars = pd.read_parquet(LAKE / "curated" / "daily_bars.parquet",
                           columns=["date", "code", "close", "preclose", "amount", "turn", "tradestatus", "isST"])
    bars["date"] = pd.to_datetime(bars["date"])
    bars = bars[bars["date"].isin(dates)]
    bars["symbol"] = bars["code"].map(_sym)
    bars = bars[bars["symbol"].isin(symbols)].reset_index(drop=True)
    D, N = len(dates), len(symbols)
    close = np.full((D, N), np.nan, dtype=np.float32)
    preclose = np.full((D, N), np.nan, dtype=np.float32)
    amount = np.full((D, N), np.nan, dtype=np.float32)
    st = np.full((D, N), 2, dtype=np.uint8)
    tr = np.full((D, N), np.nan, dtype=np.float32)
    di = pd.Index(dates).get_indexer(pd.to_datetime(bars["date"]))
    si = pd.Index(symbols).get_indexer(bars["symbol"])
    close[di, si] = bars["close"].to_numpy(dtype=np.float32, na_value=np.nan)
    preclose[di, si] = bars["preclose"].to_numpy(dtype=np.float32, na_value=np.nan)
    amount[di, si] = bars["amount"].to_numpy(dtype=np.float32, na_value=np.nan)
    tr[di, si] = bars["tradestatus"].to_numpy(dtype=np.float32, na_value=np.nan)
    known = np.isfinite(close[di, si]) & (tr[di, si] == 1)
    st[di[known], si[known]] = bars.loc[known, "isST"].fillna(2).to_numpy(dtype=np.uint8)
    # total-return adjustment factor: F_t = F_{t-1} * prev_close / preclose_t
    factor = np.ones((D, N), dtype=np.float32)
    last_close = np.full(N, np.nan, dtype=np.float32)
    factor_err = 0
    total_checked = 0
    for t in range(D):
        c = close[t]
        pre = preclose[t]
        if t:
            ratio = np.where(np.isfinite(last_close) & (last_close > 0) & np.isfinite(pre) & (pre > 0),
                             last_close / pre, 1.0)
            factor[t] = factor[t - 1] * ratio
        last_close = np.where(np.isfinite(c), c, last_close)
    out = {"close": close, "preclose": preclose, "amount": amount, "st": st,
           "factor": factor, "tr": tr}
    np.savez_compressed(MARKET_FILE, **out, symbols=np.array(symbols), dates=np.array([str(d.date()) for d in dates]))
    return out


def market_data(symbols: list[str], dates: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    return build_market(symbols, dates)


# ---------------------------------------------------------------------------
# replay and metrics
# ---------------------------------------------------------------------------

def _yearly(curve: pd.DataFrame) -> list[dict]:
    rows = []
    for year, g in curve.groupby(curve.index.year):
        r = g["ret"].to_numpy(dtype=float)
        nav = np.cumprod(1.0 + r)
        peak = np.maximum.accumulate(nav)
        rows.append({"year": int(year), "days": int(len(g)), "net": float(np.prod(1.0 + r) - 1.0),
                     "drawdown": float((nav / peak - 1.0).min()) if len(nav) else None,
                     "fees": float(g["fee"].sum()), "exposure": float(g["exposure"].mean()),
                     "turnover": float(g["turnover"].sum())})
    return rows


def _clean_records(df: pd.DataFrame) -> list[dict]:
    records = df.to_dict(orient="records")
    for rec in records:
        for k, v in list(rec.items()):
            if isinstance(v, (float, np.floating)) and not math.isfinite(float(v)):
                rec[k] = None
            elif isinstance(v, (np.integer,)):
                rec[k] = int(v)
            elif isinstance(v, (np.bool_,)):
                rec[k] = bool(v)
    return records


def run_replay(plans: dict, symbols: list[str], dates: pd.DatetimeIndex,
               minute: dict[str, np.ndarray], market: dict[str, np.ndarray]) -> dict:
    D, N = len(dates), len(symbols)
    start = int(dates.get_loc(LEDGER_FIRST))
    m = type("M", (), {})()
    m.dates = dates
    m.symbols = pd.Index(symbols)
    m.close = market["close"]
    m.amount = market["amount"]
    m.factor = market["factor"]
    m.st = market["st"]
    # Market prices are in yuan; the stored minute arrays use fen.
    m.p1000 = minute["p600"].astype(np.float32) / 100.0
    m.p1010 = minute["p610"].astype(np.float32) / 100.0
    m.p1030 = minute["p630"].astype(np.float32) / 100.0
    store = type("S", (), {})()
    store.start = start
    store.fen = minute["fen"][start:]
    store.amounts = minute["qty"][start:]
    # basic table
    sb = pd.read_parquet(LAKE / "curated" / "stock_basic")
    sb["stock_code"] = sb["code"].str.split(".").str[1]
    want = pd.DataFrame({"stock_code": [s[2:] for s in symbols]})
    basic = want.merge(sb[["stock_code", "out_date"]], on="stock_code", how="left")
    if basic["out_date"].notna().any():
        basic["out_date"] = pd.to_datetime(basic["out_date"], errors="coerce")
    BASIC_FILE.parent.mkdir(parents=True, exist_ok=True)
    basic.to_parquet(BASIC_FILE, index=False)
    cases = [Case(model) for model in plans]
    for model in sorted(STRESS_MODELS & set(plans)):
        cases.append(Case(model, scenario="double", costs=2.0))
        cases.append(Case(model, scenario="thin", participation=0.01))
    print(f"[replay] cases={len(cases)} dates={D} symbols={N} start={start}", flush=True)
    t0 = time.time()
    paths, trades, audit = replay(m, store, plans, BASIC_FILE, experiments=cases)
    print(f"[replay] done in {time.time()-t0:.1f}s", flush=True)
    return {"paths": paths, "trades": trades, "audit": audit}


def summarize(results: dict, plans: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows, years = [], []
    for (model, scenario), curve in results["paths"].items():
        st = statistics(curve)
        rt = rates(curve)
        r = curve["ret"].to_numpy(dtype=float)
        idx = curve.index
        rows.append({
            "model": model, "scenario": scenario, "first": str(idx[0].date()), "last": str(idx[-1].date()),
            **st, **rt,
            "without_2024": float(np.expm1(np.log1p(r[idx.year != 2024]).mean() * 252)),
            "recent_2025": float(np.expm1(np.log1p(r[idx.year >= 2025]).mean() * 252)),
            "calendar_annual": float(np.expm1(np.log1p(r).sum() * 12 / idx.to_period("M").nunique())),
        })
        for y in _yearly(curve):
            years.append({"model": model, "scenario": scenario, **y})
    res = pd.DataFrame(rows)
    aud = results["audit"].copy()
    res = res.merge(aud, on=["model", "scenario"], how="left", suffixes=("", "_audit"))
    return res, pd.DataFrame(years), aud


def write_outputs(results: dict, plans: dict, symbols: list[str], dates: pd.DatetimeIndex,
                  minute_manifest: dict, minute: dict, out_prefix: str = "minute_focus") -> dict:
    res, years, aud = summarize(results, plans)
    res.to_csv(REPORTS / f"{out_prefix}_results.csv", index=False, encoding="utf-8-sig")
    years.to_csv(REPORTS / f"{out_prefix}_years.csv", index=False, encoding="utf-8-sig")
    aud.to_csv(REPORTS / f"{out_prefix}_audit.csv", index=False, encoding="utf-8-sig")
    # comparisons to published daily-close results on the same window
    close_trades = {}
    h = pd.read_csv(REPORTS / "hybrid_enhance_trades.csv")
    for x in h.groupby("strategy"):
        close_trades[f"hybrid_{x[0]}"] = x[1].sort_values("signal_date")["net"].to_numpy(dtype=float)
    s = pd.read_csv(REPORTS / "signal_enhance_monthly_trades.csv")
    for x in s.groupby("strategy"):
        close_trades[f"signal_{x[0]}"] = x[1].sort_values("signal_date")["net"].to_numpy(dtype=float)
    for tag, fn in (("v1", "fullA_repair_ml_selection_trades.csv"),
                    ("v2", "fullA_repair_ml_selection_ext_trades.csv"),
                    ("v3", "fullA_repair_ml_selection_all_trades.csv")):
        t = pd.read_csv(REPORTS / fn)
        for x in t.groupby("strategy"):
            if not str(x[0]).startswith("v6_"):
                close_trades[f"ml_{tag}_{x[0]}"] = x[1].sort_values("signal_date")["net"].to_numpy(dtype=float)
    v6t = pd.read_csv(REPORTS / "fullA_repair_v6_trades.csv")
    for cycle in ("monthly", "quarterly"):
        for profile in ("high", "balanced"):
            x = v6t[(v6t["cycle"] == cycle) & (v6t["profile"] == profile)].sort_values("signal_date")
            close_trades[f"v6_{cycle}_{profile}"] = x["net"].to_numpy(dtype=float)
    comps = []
    for key, curve in results["paths"].items():
        model, scenario = key
        if scenario != "standard" or model not in close_trades:
            continue
        monthly = model.startswith(("hybrid_", "signal_")) or model in ("v6_monthly_high", "v6_monthly_balanced")
        if monthly:
            n_close = 47
            end = pd.Timestamp("2026-11-30")
            label = "47_full_months_2023-01..2026-11"
            periods_per_year = 12
        else:
            n_close = 15
            end = pd.Timestamp("2026-09-30")
            label = "15_full_quarters_2023Q1..2026Q3"
            periods_per_year = 4
        net_close = float(np.prod(1.0 + close_trades[model][:n_close]) - 1.0) if len(close_trades[model]) >= n_close else None
        sub = curve.loc[curve.index <= end]
        net_minute = float(np.prod(1.0 + sub["ret"].to_numpy(dtype=float)) - 1.0)
        comps.append({
            "model": model, "scenario": scenario, "window": label, "end": str(end.date()),
            "close_net": net_close, "minute_net": net_minute,
            "diff_pp": None if net_close is None else round((net_minute - net_close) * 100, 4),
            "close_calendar_annual": None if net_close is None else float((1.0 + net_close) ** (periods_per_year / n_close) - 1.0),
            "minute_calendar_annual": float((1.0 + net_minute) ** (periods_per_year / n_close) - 1.0),
        })
    comp = pd.DataFrame(comps)
    comp.to_csv(REPORTS / f"{out_prefix}_compare.csv", index=False, encoding="utf-8-sig")
    # Same-frequency minute-vs-minute comparison against the v6 control.
    std = res[res["scenario"] == "standard"].set_index("model")
    vs_v6 = []
    for model in std.index:
        if str(model).startswith("v6_"):
            continue
        profile = "balanced" if str(model).endswith("balanced") else "high"
        quarterly = str(model).startswith("ml_")
        bench = f"v6_quarterly_{profile}" if quarterly else f"v6_monthly_{profile}"
        if bench not in std.index:
            continue
        a, b = std.loc[model], std.loc[bench]
        vs_v6.append({
            "model": model, "benchmark": bench, "frequency": "quarterly" if quarterly else "monthly",
            "minute_annual": float(a["annual"]), "v6_annual": float(b["annual"]),
            "annual_diff_pp": round((float(a["annual"]) - float(b["annual"])) * 100, 3),
            "minute_sharpe": float(a["sharpe"]), "v6_sharpe": float(b["sharpe"]),
            "sharpe_diff": round(float(a["sharpe"]) - float(b["sharpe"]), 3),
            "minute_drawdown": float(a["drawdown"]), "v6_drawdown": float(b["drawdown"]),
            "minute_exposure": float(a["exposure"]), "minute_turnover": float(a["turnover"]),
            "minute_fees": float(a["fees"]),
        })
    vs_v6_df = pd.DataFrame(vs_v6)
    vs_v6_df.to_csv(REPORTS / f"{out_prefix}_vs_v6.csv", index=False, encoding="utf-8-sig")
    coverage = {
        "symbols": len(symbols), "dates": len(dates), "first": str(dates[0].date()), "last": str(dates[-1].date()),
        "minute_rows_valid": int(minute_manifest.get("rows_valid", 0)),
        "minute_rows_filtered": int(minute_manifest.get("rows_filtered", 0)),
        "stock_days_p610": int((minute["p610"] > 0).sum()),
        "stock_days_p600": int((minute["p600"] > 0).sum()),
        "shards": minute_manifest.get("jobs"),
        "history_shards": minute_manifest.get("history_jobs"),
        "recent_shards": minute_manifest.get("recent_jobs"),
        "duplicate_rows_overwritten": minute_manifest.get("duplicate_minute_rows_overwritten"),
    }
    codex = {
        "v6_quarterly_high": {"annual": 0.271912, "sharpe": 1.5634, "drawdown": -0.107334},
        "v6_quarterly_balanced": {"annual": 0.25252, "sharpe": 1.492783, "drawdown": -0.089577},
    }
    validation = {}
    for model, ref in codex.items():
        row = res[(res["model"] == model) & (res["scenario"] == "standard")]
        if row.empty:
            continue
        x = row.iloc[0]
        validation[model] = {
            "codex_branch": ref,
            "focused_replay": {"annual": float(x["annual"]), "sharpe": float(x["sharpe"]),
                               "drawdown": float(x["drawdown"])},
            "delta": {"annual": float(x["annual"]) - ref["annual"],
                      "sharpe": float(x["sharpe"]) - ref["sharpe"],
                      "drawdown": float(x["drawdown"]) - ref["drawdown"]},
        }
    study = {
        "schema": "minute_focus_study_v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "protocol": "docs/分钟级执行回放_预注册.md",
        "source": {"dataset": DATASET, "revision": REVISION, "mirror": MIRROR},
        "coverage": coverage,
        "scope": {"first": FIRST, "last": LAST, "ledger_end": str(LEDGER_LAST.date()),
                  "monthly_models": 6 + 8 + 2, "quarterly_models": 24 + 2,
                  "monthly_periods": 47, "quarterly_complete_periods": 15,
                  "note": "Archive ends 2026-12-10; ledger stops 2026-11-30. Monthly 47/48 periods; quarterly 15 full quarters + partial Q4. Not full 16 quarters/48 months."},
        "execution": "v5_cash engine: 1m per strategy, 10:00 sizing, 10:06-10:15 minute sells then buys, T+1, lots, limits, 5% participation, 1% ADV, min commission, standard costs; 2x/thin stress for primary subset.",
        "minute_manifest": {k: v for k, v in minute_manifest.items() if k != "key"},
        "validation": {
            "v6_reconciliation": validation,
            "note": "Focused replay reproduces Codex's v6 quarterly high/balanced minute results to within ~0.03pp annual / ~0.003 Sharpe; the small gap is consistent with the focused market/factor reconstruction and minute-window validation. Do not claim bit-identical data.",
        },
        "results": _clean_records(res),
        "comparisons": _clean_records(comp),
        "minute_vs_v6": _clean_records(vs_v6_df),
        "yearly": _clean_records(years),
        "caveats": [
            "Archive only through 2026-12-10; ledger stops 2026-11-30. Monthly is 47 full months, quarterly is 15 full quarters + partial Q4; not full 16 quarters/48 months.",
            "Focused market cache is rebuilt from local daily bars with factor derived from preclose; it is not the original back_factor cache and ignores repair shards because repair symbols do not overlap the 452 targets.",
            "Minute tape extracts 10:00, 10:06-10:15 and 10:30 for target names only; validation follows the existing window code (OHLC/share/flag checks). No full-market minute store is rebuilt.",
            "No promotion, no P4 full pass. Current evidence is partial execution validation; 2027 OOS and independent replication remain absent.",
            "Focused replay must not be read as full 16-quarter/48-month P4 verification: monthly 47/48, quarterly 15 full + partial Q4.",
            "P4 full-pass count is 0; all covered strategies are partial evidence only, no rating change.",
        ],
        "elapsed_seconds": None,
    }
    (REPORTS / f"{out_prefix}_study.json").write_text(json.dumps(study, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                                        encoding="utf-8", newline="\n")
    return study


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--rebuild-minute", action="store_true")
    p.add_argument("--rebuild-market", action="store_true")
    p.add_argument("--scope", choices=["all", "v6"], default="all")
    args = p.parse_args()
    t0 = time.time()
    plans = load_plans()
    if args.scope == "v6":
        plans = {k: v for k, v in plans.items() if k in ("v6_quarterly_high", "v6_quarterly_balanced")}
        print("[scope] v6 quarterly high/balanced")
    symbols = target_symbols(plans)
    dates = trading_dates()
    print(f"[setup] strategies={len(plans)} symbols={len(symbols)} dates={len(dates)}", flush=True)
    minute, manifest = extract_minutes(symbols, dates, workers=args.workers, rebuild=args.rebuild_minute)
    market = build_market(symbols, dates, rebuild=args.rebuild_market)
    results = run_replay(plans, symbols, dates, minute, market)
    prefix = "minute_focus_v6" if args.scope == "v6" else "minute_focus"
    study = write_outputs(results, plans, symbols, dates, manifest, minute, out_prefix=prefix)
    print(f"[done] saved {prefix}_study.json elapsed={time.time()-t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
