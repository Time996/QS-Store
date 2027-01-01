"""Build the full-A monthly factor extension for all reproducible catalog factors.

This module implements the import scope pre-registered in
``docs/全因子导入与选强_预注册.md``:

- Alpha360: 60 trading-day lags x open/high/low/close/vwap/volume.
- User Alpha/PV: 107 factors already cached at daily frequency, sampled at
  month ends.  Alpha183 (banned) and Alpha17 (untested) are excluded.
- Alpha101: the 22 implemented WorldQuant formulas, recomputed on full-A
  adjusted daily bars with the repository's ``_alpha_panel_one``.
- Derived 6: six formulas recomputed directly from daily bars using the
  repository's existing 20-day and 250-day definitions.

Data-quality note: ``fullA_v2`` compunds a null ``pctChg`` as a -100% return
(DuckDB ``greatest(1 + NULL/100, 1e-6)`` becomes ``1e-6``).  The published
fullA_v2 panel is left untouched for v6 baseline comparability, but every new
factor here (and all derived 6) treats a missing daily return as zero.  The
audit report discloses the contamination of the existing 32 factors.

Outputs are local research panels under ``data_lake/factors/fullA_ext_v2`` and
are intentionally not committed.  Nothing here is a whitelist or production use.

Memory note: a full 5,400-stock daily panel is processed one target year at a
time, with 70 trading days of warm-up for rolling windows.  The global
total-return adjustment base is computed from all prior history, so price level
and return levels remain consistent across yearly chunks.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Iterator

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..alpha101 import ALPHA_DEFS, _alpha_panel_one
from ..core.paths import LAKE, REPORTS
from .factor_ext import _month_ends_from_dates

BARS = LAKE / "curated" / "daily_bars.parquet"
FULLA_PANEL = LAKE / "factors" / "fullA_v2" / "factor_panel.parquet"
EXT1_DIR = LAKE / "factors" / "fullA_ext_v1"
EXT2_DIR = LAKE / "factors" / "fullA_ext_v2"
ALPHA158_PATH = EXT1_DIR / "alpha158_monthly.parquet"
ANN_PATH = EXT1_DIR / "announcement_monthly.parquet"
USER_PARTS = LAKE / "factors" / "user_alpha_v1" / "parts"
AUDIT_PATH = REPORTS / "factor_audit_v1.json"

ALPHA360_FIELDS = ("open", "high", "low", "close", "vwap", "volume")
ALPHA360_NAMES = [f"q360_{field}_{lag:02d}" for field in ALPHA360_FIELDS for lag in range(60)]
ALPHA101_NAMES = [d["code"].lower() for d in ALPHA_DEFS]
DERIVED6_NAMES = ["mom_12_1", "trend_align", "vol_ratio", "max_ret_20", "limit_up_20", "gap_open_20"]
WARMUP_DAYS = 70
TRUNC_SAMPLE = ["sh.600519", "sz.000001", "sh.601398", "sz.300750", "sz.002130"]
TRUNC_CUTOFFS = ["2022-06-30", "2025-06-30"]
USER_EXCLUDE = {"Alpha183", "Alpha17"}


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _connect(memory_limit: str = "1800MB") -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET threads=4")
    con.execute(f"SET memory_limit='{memory_limit}'")
    return con


def _trade_dates() -> list[str]:
    con = _connect("512MB")
    try:
        return [str(x[0]) for x in con.execute(
            f"SELECT DISTINCT date FROM read_parquet('{BARS.as_posix()}') ORDER BY date"
        ).fetchall()]
    finally:
        con.close()


def _chunk_bounds(dates: list[str], year: int) -> tuple[str, str, list[str]]:
    me = _month_ends_from_dates(dates)
    target = [d for d in me if d.startswith(f"{year}-")]
    if not target:
        raise ValueError(f"no month-end dates for {year}")
    first = dates.index(target[0])
    last = dates.index(target[-1])
    start = dates[max(0, first - WARMUP_DAYS)]
    return start, dates[last], target


def user_feature_names() -> list[str]:
    """The 107 audited user Alpha/PV columns, in manifest order."""
    manifest = json.loads((LAKE / "factors" / "user_alpha_v1" / "manifest.json").read_text(encoding="utf-8"))
    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))["user_truncation"]
    passed = set(audit["passed"])
    if audit.get("warned"):
        passed.difference_update(set(audit["warned"]))
    passed.difference_update(USER_EXCLUDE)
    names = [f for f in manifest["factors"] if f in passed]
    missing = sorted(passed - set(names))
    if missing:
        raise ValueError(f"passed user factors missing from manifest: {missing[:5]}")
    if len(names) != 107:
        raise ValueError(f"expected 107 user factors, got {len(names)}")
    return names


def _load_chunk(start: str, end: str, log=print) -> dict[str, pd.DataFrame]:
    """Load raw bars in [start, end] and build globally-consistent adjusted panels."""
    con = _connect()
    try:
        bars = con.execute(f"""
            SELECT date, code, open, high, low, close, volume, amount, pctChg
            FROM read_parquet('{BARS.as_posix()}')
            WHERE date BETWEEN '{start}' AND '{end}'
            ORDER BY code, date
        """).df()
        base = con.execute(f"""
            SELECT code, sum(ln(greatest(1 + coalesce(pctChg, 0)/100.0, 0.000001))) AS base
            FROM read_parquet('{BARS.as_posix()}')
            WHERE date < '{start}'
            GROUP BY code
        """).df()
    finally:
        con.close()
    bars["pctChg"] = pd.to_numeric(bars["pctChg"], errors="coerce")
    for c in ("open", "high", "low", "close", "volume", "amount"):
        bars[c] = pd.to_numeric(bars[c], errors="coerce")
    base_map = dict(zip(base["code"], base["base"]))
    logret = np.log(np.maximum(1.0 + bars["pctChg"].fillna(0.0) / 100.0, 0.000001))
    global_base = bars["code"].map(base_map).fillna(0.0)
    bars["_tr"] = np.exp(global_base + logret.groupby(bars["code"], sort=False).cumsum())
    close = bars["close"]
    factor = bars["_tr"] / close.where(close > 0)
    bars["_open"] = bars["open"] * factor
    bars["_high"] = bars["high"] * factor
    bars["_low"] = bars["low"] * factor
    bars["_close"] = bars["_tr"]
    bars["_volume"] = bars["volume"] / factor
    raw_vwap = bars["amount"] / bars["volume"].where(bars["volume"] > 0)
    bars["_vwap"] = (raw_vwap * factor).where(raw_vwap.notna(), bars["_close"])

    def _pivot(col: str) -> pd.DataFrame:
        return bars.pivot(index="date", columns="code", values=col).sort_index()

    close_panel = _pivot("_close")
    raw_returns = _pivot("pctChg") / 100.0
    # Missing pctChg on a suspended day means zero return, but a date on which
    # the stock has no bar at all must remain NaN so it cannot enter a
    # cross-sectional rank.  Filling every pivot NaN with zero would inject
    # synthetic returns for pre-listing / suspended stocks (discovered by the
    # WQ014 truncation test).
    has_bar = close_panel.notna()
    returns = raw_returns.mask(raw_returns.isna() & has_bar, 0.0)
    panels = {
        "open": _pivot("_open"),
        "high": _pivot("_high"),
        "low": _pivot("_low"),
        "close": close_panel,
        "volume": _pivot("_volume"),
        "vwap": _pivot("_vwap"),
        "returns": returns,
    }
    panels["adv20"] = panels["volume"].rolling(20, min_periods=20).mean()
    log(f"[import] chunk {start}..{end} bars={len(bars)} codes={panels['close'].shape[1]} days={panels['close'].shape[0]}")
    return panels


# ---------------------------------------------------------------------------
# Monthly writers
# ---------------------------------------------------------------------------


class _StreamWriter:
    """Append monthly tables to one parquet file with a stable schema."""

    columns: list[str] = []
    value_type = pa.float64()

    def __init__(self, path: Path):
        self.path = path
        self.tmp = path.with_suffix(".tmp")
        self.schema = pa.schema([
            ("date", pa.string()), ("code", pa.string()),
            *[(c, self.value_type) for c in self.columns],
        ])
        self.writer = pq.ParquetWriter(self.tmp, self.schema, compression="zstd", compression_level=3)
        self.rows = 0
        self.started = False

    def write(self, frame: pd.DataFrame) -> None:
        cols = ["date", "code", *self.columns]
        data = frame[cols].copy()
        if pa.types.is_float32(self.value_type):
            for c in self.columns:
                data[c] = pd.to_numeric(data[c], errors="coerce").astype(np.float32)
        table = pa.Table.from_pandas(data, schema=self.schema, preserve_index=False)
        self.writer.write_table(table)
        self.rows += len(frame)
        self.started = True

    def close(self) -> None:
        self.writer.close()
        if self.started:
            self.tmp.replace(self.path)
        elif self.tmp.exists():
            self.tmp.unlink()


class _Alpha360Writer(_StreamWriter):
    columns = ALPHA360_NAMES
    value_type = pa.float32()


class _Alpha101Writer(_StreamWriter):
    columns = ALPHA101_NAMES


def _alpha101_monthly(panels: dict[str, pd.DataFrame], target: list[str]) -> pd.DataFrame:
    raw = _alpha_panel_one(panels)
    codes = panels["close"].columns.to_numpy()
    frames = []
    for dt in target:
        data = {}
        for name in raw:
            vals = raw[name].loc[dt].to_numpy(dtype=float)
            data[name.lower()] = np.where(np.isfinite(vals), vals, np.nan)
        frame = pd.DataFrame(data, columns=ALPHA101_NAMES)
        frame.insert(0, "code", codes)
        frame.insert(0, "date", dt)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _alpha360_monthly(panels: dict[str, pd.DataFrame], target: list[str]) -> Iterator[pd.DataFrame]:
    """Yield month-end Alpha360 tables one date at a time (memory-light)."""
    codes = panels["close"].columns.to_numpy()
    index = panels["close"].index
    positions = np.array([index.get_loc(dt) for dt in target], dtype=int)
    arrays = {field: panels[field].to_numpy(dtype=float) for field in ALPHA360_FIELDS}
    for i, dt in enumerate(target):
        field_lags = []
        for field in ALPHA360_FIELDS:
            arr = arrays[field]
            lags = np.full((60, len(codes)), np.nan, dtype=float)
            for lag in range(60):
                pos = positions[i] - lag
                if pos >= 0:
                    lags[lag] = arr[pos]
            field_lags.append(lags)
        data = np.concatenate(field_lags, axis=0).T
        frame = pd.DataFrame(data, columns=ALPHA360_NAMES)
        frame.insert(0, "code", codes)
        frame.insert(0, "date", dt)
        yield frame


def build_daily(years: list[int], out_dir: Path, log=print) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    dates = _trade_dates()
    w360 = _Alpha360Writer(out_dir / "alpha360_monthly.parquet")
    w101 = _Alpha101Writer(out_dir / "alpha101_monthly.parquet")
    rows = {"alpha360": 0, "alpha101": 0}
    try:
        for year in years:
            t0 = time.time()
            start, end, target = _chunk_bounds(dates, year)
            panels = _load_chunk(start, end, log=log)
            a101 = _alpha101_monthly(panels, target)
            for i in range(0, len(a101), 300_000):
                w101.write(a101.iloc[i:i + 300_000])
            rows["alpha101"] += len(a101)
            del a101
            for frame in _alpha360_monthly(panels, target):
                w360.write(frame)
                rows["alpha360"] += len(frame)
            log(f"[import] year {year} alpha360={rows['alpha360']} alpha101={rows['alpha101']} "
                f"elapsed={time.time() - t0:.1f}s")
            del panels
            gc.collect()
    finally:
        w360.close(); w101.close()
    return rows


# ---------------------------------------------------------------------------
# User Alpha/PV and derived factors
# ---------------------------------------------------------------------------


def build_user_monthly(out_dir: Path, log=print) -> dict:
    t0 = time.time()
    names = user_feature_names()
    me = _month_ends_from_dates(_trade_dates())
    con = _connect("1800MB")
    try:
        schema = con.execute(
            f"DESCRIBE SELECT * FROM read_parquet('{(USER_PARTS / '*.parquet').as_posix()}') LIMIT 1"
        ).df()
        cols = set(schema["column_name"])
        missing = [n for n in names if n not in cols]
        if missing:
            raise ValueError(f"user Alpha/PV cache missing factors: {missing[:10]}")
        select = ", ".join(f'"{n}"' for n in names)
        date_list = ", ".join(f"'{d}'" for d in me)
        out = out_dir / "user_alpha_monthly.parquet"
        tmp = out.with_suffix(".tmp")
        con.execute(f"""
            COPY (
                SELECT date, code, {select}
                FROM read_parquet('{(USER_PARTS / '*.parquet').as_posix()}')
                WHERE date IN ({date_list})
            ) TO '{tmp.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """)
        tmp.replace(out)
        info = con.execute(
            f"SELECT count(*), count(distinct code), count(distinct date) FROM read_parquet('{out.as_posix()}')"
        ).fetchone()
    finally:
        con.close()
    log(f"[import] user alpha rows={info[0]} codes={info[1]} dates={info[2]} elapsed={time.time() - t0:.1f}s")
    return {"rows": int(info[0]), "codes": int(info[1]), "dates": int(info[2]), "factors": names,
            "excluded": sorted(USER_EXCLUDE)}


def _derived6_query(cutoff: str | None = None, codes: list[str] | None = None,
                    where_extra: str = "", current_only: str | None = None) -> str:
    """SQL for derived6 from raw daily bars, correcting null pctChg to zero return.

    Ret20/ret250 use corrected total-return prices.  ma gaps, volatility ratio
    and the three daily factors follow the existing fullA/rank_indicator SQL
    definitions (row windows, leading partial windows allowed).
    """
    filt = []
    if cutoff:
        filt.append(f"date <= '{cutoff}'")
    if codes:
        filt.append("code IN (" + ", ".join(f"'{c}'" for c in codes) + ")")
    if where_extra:
        filt.append(where_extra)
    where = ("WHERE " + " AND ".join(filt)) if filt else ""
    select_date = f"WHERE date = '{current_only}'" if current_only else ""
    return f"""
        WITH px AS (
            SELECT date, code, open, close, preclose, pctChg,
                   exp(sum(ln(greatest(1 + coalesce(pctChg, 0)/100.0, 0.000001))) OVER (
                       PARTITION BY code ORDER BY date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                   )) AS tr
            FROM read_parquet('{BARS.as_posix()}')
            {where}
        ),
        fac AS (
            SELECT date, code,
                   (tr / lag(tr, 250) OVER w - 1) - (tr / lag(tr, 20) OVER w - 1) AS mom_12_1,
                   (CASE WHEN count(close) OVER w19 >= 20 AND close > avg(close) OVER w19 THEN 1 ELSE 0 END +
                    CASE WHEN count(close) OVER w59 >= 60 AND close > avg(close) OVER w59 THEN 1 ELSE 0 END +
                    CASE WHEN count(close) OVER w199 >= 200 AND close > avg(close) OVER w199 THEN 1 ELSE 0 END)::DOUBLE AS trend_align,
                   CASE WHEN count(pctChg) OVER w19 >= 20 AND count(pctChg) OVER w59 >= 60
                        THEN (stddev_samp(pctChg) OVER w19 * sqrt(252)) /
                             NULLIF(stddev_samp(pctChg) OVER w59 * sqrt(252), 0) END AS vol_ratio,
                   max(pctChg) OVER w19 AS max_ret_20,
                   avg(CASE WHEN pctChg >= 9.5 THEN 1.0 ELSE 0.0 END) OVER w19 AS limit_up_20,
                   avg(open / nullif(preclose, 0) - 1) OVER w19 AS gap_open_20
            FROM px
            WINDOW w AS (PARTITION BY code ORDER BY date),
                   w19 AS (PARTITION BY code ORDER BY date ROWS BETWEEN 19 PRECEDING AND CURRENT ROW),
                   w59 AS (PARTITION BY code ORDER BY date ROWS BETWEEN 59 PRECEDING AND CURRENT ROW),
                   w199 AS (PARTITION BY code ORDER BY date ROWS BETWEEN 199 PRECEDING AND CURRENT ROW)
        )
        SELECT date, code, mom_12_1, trend_align, vol_ratio, max_ret_20, limit_up_20, gap_open_20
        FROM fac
        {select_date}
    """


def build_derived6(out_dir: Path, log=print) -> dict:
    t0 = time.time()
    me = _month_ends_from_dates(_trade_dates())
    date_list = ", ".join(f"'{d}'" for d in me)
    out = out_dir / "derived6_monthly.parquet"
    tmp = out.with_suffix(".tmp")
    con = _connect("1800MB")
    try:
        query = _derived6_query()
        con.execute(f"""
            COPY (
                SELECT * FROM ({query})
                WHERE date IN ({date_list})
                ORDER BY date, code
            ) TO '{tmp.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """)
        tmp.replace(out)
        info = con.execute(
            f"SELECT count(*), count(distinct code), count(distinct date) FROM read_parquet('{out.as_posix()}')"
        ).fetchone()
    finally:
        con.close()
    log(f"[import] derived6 rows={info[0]} codes={info[1]} dates={info[2]} elapsed={time.time() - t0:.1f}s")
    return {"rows": int(info[0]), "codes": int(info[1]), "dates": int(info[2]), "factors": DERIVED6_NAMES,
            "nullable_pctchg_corrected": True}


def _read_stored_sample(path: Path, cutoff: str) -> pd.DataFrame:
    return pd.read_parquet(path, filters=[("date", "==", cutoff), ("code", "in", TRUNC_SAMPLE)])


def _compare_stored(ref: pd.DataFrame, got: pd.DataFrame, names: list[str]) -> dict:
    ref = ref.set_index("code").reindex(TRUNC_SAMPLE)
    got = got.reindex(TRUNC_SAMPLE)
    diffs = []
    mismatch = 0
    failed = []
    for f in names:
        a = ref[f].to_numpy(dtype=float)
        b = got[f].to_numpy(dtype=float)
        ok = np.isfinite(a) & np.isfinite(b)
        mismatch += int((~ok).sum())
        if ok.any():
            ad = np.abs(a[ok] - b[ok])
            denom = np.maximum(np.abs(b[ok]), 1e-12)
            mx = float(ad.max()); mr = float((ad / denom).max())
            diffs.append((mx, mr, f))
            if not np.allclose(a[ok], b[ok], rtol=1e-5, atol=1e-7):
                failed.append(f)
        elif np.isfinite(a).any() or np.isfinite(b).any():
            failed.append(f)
    mx = max((x[0] for x in diffs), default=0.0)
    mr = max((x[1] for x in diffs), default=0.0)
    worst_abs = max(diffs, key=lambda x: x[0])[2] if diffs else None
    worst_rel = max(diffs, key=lambda x: x[1])[2] if diffs else None
    return {"n_factors": len(names), "n_rows": int(len(ref)), "finite_mismatch": int(mismatch),
            "max_abs": mx, "max_rel": mr, "worst_abs_factor": worst_abs, "worst_rel_factor": worst_rel,
            "failed_factors": failed, "pass": bool(mismatch == 0 and not failed)}


# ---------------------------------------------------------------------------
# Truncation / PIT sample audit
# ---------------------------------------------------------------------------


def truncation_audit(out_dir: Path, log=print) -> dict:
    """Recompute 5 stocks x 2 cutoffs using only data <= cutoff."""
    t0 = time.time()
    dates = _trade_dates()
    results = {"sample_codes": TRUNC_SAMPLE, "cutoffs": TRUNC_CUTOFFS,
               "alpha360": {}, "alpha101": {}, "derived6": {},
               "notes": "Alpha360/Alpha101 recomputed on the same yearly chunk start "
                        "with future bars removed; derived6 recomputed from full raw "
                        "history <= cutoff with null pctChg treated as zero return; "
                        "stored panels compared for 5 stocks x 2 cutoffs."}
    for cutoff in TRUNC_CUTOFFS:
        year = int(cutoff[:4])
        start, _end, _target = _chunk_bounds(dates, year)
        panels = _load_chunk(start, cutoff, log=log)
        got360 = next(_alpha360_monthly(panels, [cutoff])).set_index("code")
        ref360 = _read_stored_sample(out_dir / "alpha360_monthly.parquet", cutoff)
        results["alpha360"][cutoff] = _compare_stored(ref360, got360, ALPHA360_NAMES)

        raw101 = _alpha_panel_one(panels)
        got101 = pd.DataFrame({n.lower(): raw101[n].loc[cutoff].reindex(TRUNC_SAMPLE).to_numpy(dtype=float)
                               for n in raw101}, index=TRUNC_SAMPLE)
        ref101 = _read_stored_sample(out_dir / "alpha101_monthly.parquet", cutoff)
        results["alpha101"][cutoff] = _compare_stored(ref101, got101, ALPHA101_NAMES)

        con = _connect("512MB")
        try:
            q = _derived6_query(cutoff=cutoff, codes=TRUNC_SAMPLE, current_only=cutoff)
            got_d6 = con.execute(q).df().set_index("code")
        finally:
            con.close()
        ref_d6 = _read_stored_sample(out_dir / "derived6_monthly.parquet", cutoff)
        results["derived6"][cutoff] = _compare_stored(ref_d6, got_d6, DERIVED6_NAMES)
        log(f"[import] truncation {cutoff} alpha360={results['alpha360'][cutoff]['pass']} "
            f"alpha101={results['alpha101'][cutoff]['pass']} derived6={results['derived6'][cutoff]['pass']}")
        del panels, raw101
        gc.collect()
    results["pass"] = bool(all(v["pass"] for fam in ("alpha360", "alpha101", "derived6")
                               for v in results[fam].values()))
    results["elapsed_seconds"] = round(time.time() - t0, 1)
    return results


# ---------------------------------------------------------------------------
# Manifest and CLI
# ---------------------------------------------------------------------------


def build_manifest(out_dir: Path, daily_rows: dict, user: dict | None, derived: dict | None,
                   truncation: dict | None) -> dict:
    def _info(path: Path, factors: int | None = None) -> dict:
        if not path.exists():
            return {"exists": False}
        meta = pq.ParquetFile(path)
        return {"file": str(path), "rows": int(meta.metadata.num_rows),
                "cols": int(meta.metadata.num_columns), "mb": round(path.stat().st_size / 1e6, 2),
                **({"n_factors": int(factors)} if factors is not None else {})}
    manifest = {
        "schema": "fullA_ext_v2",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "protocol": "docs/全因子导入与选强_预注册.md",
        "source": {"daily_bars": str(BARS), "fullA_v2": str(FULLA_PANEL),
                   "alpha158": str(ALPHA158_PATH), "announcement": str(ANN_PATH),
                   "user_alpha_parts": str(USER_PARTS)},
        "warmup_trading_days": WARMUP_DAYS,
        "alpha360": {**_info(out_dir / "alpha360_monthly.parquet", len(ALPHA360_NAMES)),
                     "fields": list(ALPHA360_FIELDS), "lags": 60, "rows_built": int(daily_rows.get("alpha360", 0))},
        "user_alpha": {**_info(out_dir / "user_alpha_monthly.parquet",
                               len(user["factors"]) if user else None),
                       "factors": user["factors"] if user else [], "excluded": sorted(USER_EXCLUDE),
                       "note": "Extracted from existing user_alpha_v1 daily cache; no formula recomputation; "
                               "sample truncation evidence from reports/factor_audit_v1.json (107 passed, Alpha183 warned/banned, Alpha17 untested)."},
        "alpha101": {**_info(out_dir / "alpha101_monthly.parquet", len(ALPHA101_NAMES)),
                     "factors": ALPHA101_NAMES,
                     "note": "Repository _alpha_panel_one formulas; adv20=20d adjusted volume mean; returns=daily pctChg/100 with missing treated as 0; monthly snapshot."},
        "derived6": {**_info(out_dir / "derived6_monthly.parquet", len(DERIVED6_NAMES)),
                     "factors": DERIVED6_NAMES,
                     "note": "Recomputed directly from raw daily bars: mom_12_1 = ret_250 - ret_20 on corrected total-return prices (null pctChg -> 0); "
                             "trend_align = sum(1[ma20/60/200_gap>0]) (missing gap counts 0); vol_ratio=vol_20/vol_60; "
                             "max_ret_20/limit_up_20/gap_open_20 use 20-row SQL windows like rank_indicator_test.py."},
        "data_quality": {
            "fullA_v2_null_pctchg_issue": "fullA_factors_v2.py compounds null pctChg as -100% via greatest(1+NULL/100, 1e-6). "
                                          "This contaminates ret_1/ret_20/ret_250 and derived ratios in fullA_v2 and therefore the existing 32-factor "
                                          "baseline and v6. The published fullA_v2 panel is not changed here; all new factors recompute with null->0. "
                                          "See reports/all_factor_audit_v1.json data_quality.",
        },
        "truncation_audit": truncation or {"status": "not run"},
        "notes": [
            "Only pre-registered 691 factors are built here: existing 32 + Alpha158 158 + announcement 6 + Alpha360 360 + user 107 + Alpha101 22 + derived6 6.",
            "199 planned/unimplemented factors, 16 core-pool classic factors, 15 legacy platform factors, Alpha17 (untested) and Alpha183 (banned) are not imported; see all_factor_audit_v1.json.",
            "Total-return adjustment uses global cumulative pctChg from each stock's first bar; prior history is folded into the base for later yearly chunks. Missing pctChg is treated as zero return for all new factors.",
            "Alpha360 stores raw lagged adjusted levels (not normalized by current price); lag 00 is the month-end bar and lag k is the k-th prior trading day in the global calendar.",
            "Local research data only; not a whitelist and not production.",
        ],
    }
    out = out_dir / "manifest.json"
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(EXT2_DIR))
    ap.add_argument("--years", type=int, nargs="*", default=None)
    ap.add_argument("--skip-user", action="store_true")
    ap.add_argument("--skip-daily", action="store_true")
    ap.add_argument("--skip-derived", action="store_true")
    ap.add_argument("--skip-truncation", action="store_true")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    user = None if args.skip_user else build_user_monthly(out_dir)
    daily_rows = {}
    if not args.skip_daily:
        all_dates = _trade_dates()
        years = args.years or sorted({d[:4] for d in _month_ends_from_dates(all_dates)})
        daily_rows = build_daily([int(y) for y in years], out_dir)
    derived = None if args.skip_derived else build_derived6(out_dir)
    trunc = None if args.skip_truncation else truncation_audit(out_dir)
    manifest = build_manifest(out_dir, daily_rows, user, derived, trunc)
    print(json.dumps({k: manifest[k] for k in ("schema", "generated_at", "alpha360", "alpha101", "derived6")},
                     ensure_ascii=False, indent=2))
    print(f"[import] done in {time.time() - t0:.1f}s -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
