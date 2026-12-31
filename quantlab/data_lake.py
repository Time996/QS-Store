"""Extensible Baostock data lake for full-market factor research.

Architecture (see data_lake/README.md):
    SourceAdapter -> raw (immutable parts) -> curated (typed/deduped parquet)
      -> factor panels (versioned) -> stage panels (versioned) -> studies

The module ships a working Baostock adapter and daily-bar ingestion; financials,
minute/tick bars and historical industry membership are explicit extension slots.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, date
from pathlib import Path
from typing import Any, Iterable

import duckdb
import pandas as pd

from .config import load_settings
from .utils import now_iso, write_json


DAILY_FIELDS = [
    "date", "code", "open", "high", "low", "close", "preclose",
    "volume", "amount", "adjustflag", "turn", "tradestatus", "pctChg", "isST",
]


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    primary_key: tuple[str, ...]
    raw_dir: str
    curated: str
    schema_version: int
    status: str = "active"
    partition: tuple[str, ...] = ()


class SourceAdapter:
    """Interface for future sources (Wind/Choice/Tushare/交易所/自有tick)."""
    name = "base"

    def stock_basic(self) -> pd.DataFrame:  # pragma: no cover - interface
        raise NotImplementedError

    def trade_calendar(self, start: str, end: str) -> pd.DataFrame:  # pragma: no cover
        raise NotImplementedError

    def industry_snapshot(self) -> pd.DataFrame:  # pragma: no cover
        raise NotImplementedError

    def daily_bars(self, codes: list[str], start: str, end: str) -> pd.DataFrame:  # pragma: no cover
        raise NotImplementedError


def _bs_login():
    import baostock as bs

    lg = bs.login()
    if str(lg.error_code) != "0":
        raise RuntimeError(f"Baostock login failed: {lg.error_msg}")
    return bs


def _fetch_chunk_worker(args: tuple[list[str], str, str]) -> list[dict[str, Any]]:
    """Runs in a spawned worker process: one Baostock login per chunk."""
    codes, start, end = args
    import baostock as bs
    import time

    lg = None
    for attempt in range(3):
        try:
            lg = bs.login()
            if str(lg.error_code) == "0":
                break
        except Exception:
            lg = None
        time.sleep(4 * (attempt + 1))
    if lg is None or str(lg.error_code) != "0":
        return [
            {"code": c, "error": "login_failed", "msg": "Baostock login failed after retries", "rows": []}
            for c in codes
        ]
    out: list[dict[str, Any]] = []
    try:
        for code in codes:
            last_err, last_msg = "fetch_failed", ""
            rows: list[list[str]] = []
            for qtry in range(2):
                try:
                    rs = bs.query_history_k_data_plus(
                        code, ",".join(DAILY_FIELDS), start, end,
                        frequency="d", adjustflag="3",
                    )
                    rows = []
                    while rs.next():
                        rows.append(rs.get_row_data())
                    last_err, last_msg = str(rs.error_code), str(rs.error_msg)
                    if last_err == "0" or rows:
                        break
                except Exception as exc:  # noqa: BLE001
                    last_err, last_msg = "exception", str(exc)
                time.sleep(2)
            out.append({"code": code, "error": last_err, "msg": last_msg, "rows": rows})
            time.sleep(0.05)
    finally:
        try:
            bs.logout()
        except Exception:
            pass
    return out


class BaostockAdapter(SourceAdapter):
    name = "baostock"

    def stock_basic(self) -> pd.DataFrame:
        bs = _bs_login()
        try:
            rs = bs.query_stock_basic()
            rows = []
            while rs.next():
                rows.append(rs.get_row_data())
            df = pd.DataFrame(rows, columns=rs.fields)
        finally:
            bs.logout()
        df = df.rename(columns={"code_name": "name", "ipoDate": "ipo_date", "outDate": "out_date"})
        for c in ("ipo_date", "out_date"):
            df[c] = df[c].replace("", pd.NA)
        df["type"] = pd.to_numeric(df["type"], errors="coerce").astype("Int64")
        df["status"] = pd.to_numeric(df["status"], errors="coerce").astype("Int64")
        return df

    def trade_calendar(self, start: str, end: str) -> pd.DataFrame:
        bs = _bs_login()
        try:
            rs = bs.query_trade_dates(start_date=start, end_date=end)
            rows = []
            while rs.next():
                rows.append(rs.get_row_data())
            df = pd.DataFrame(rows, columns=rs.fields)
        finally:
            bs.logout()
        df = df.rename(columns={"calendar_date": "calendar_date", "is_trading_day": "is_trading_day"})
        df["is_trading_day"] = pd.to_numeric(df["is_trading_day"], errors="coerce")
        return df

    def industry_snapshot(self) -> pd.DataFrame:
        bs = _bs_login()
        try:
            rs = bs.query_stock_industry()
            rows = []
            while rs.next():
                rows.append(rs.get_row_data())
            df = pd.DataFrame(rows, columns=rs.fields)
        finally:
            bs.logout()
        df = df.rename(columns={
            "updateDate": "update_date", "code_name": "name",
            "industryClassification": "classification",
        })
        df["update_date"] = df["update_date"].astype(str).str[:10]
        return df

    # daily bars are fetched via the process-pool worker helper for speed


def _query_simple(adapter: BaostockAdapter, fn_name: str) -> pd.DataFrame:
    return getattr(adapter, fn_name)()


class DataLake:
    def __init__(self, root: str | Path | None = None):
        self.settings = load_settings(root)
        self.repo = Path(self.settings["paths"].root)
        cfg_path = self.repo / "config" / "data_lake.json"
        self.cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.root = self.repo / self.cfg["root"]
        self.meta_dir = self.root / "meta"
        for p in (
            self.root, self.meta_dir,
            self.root / "raw" / "baostock",
            self.root / "curated",
            self.root / "factors", self.root / "stages", self.root / "studies",
        ):
            p.mkdir(parents=True, exist_ok=True)
        try:
            self.duck = duckdb.connect(str(self.root / "lake.duckdb"))
        except duckdb.IOException:
            # A concurrent ingest process may hold the catalog; readers can use an
            # in-memory DuckDB for querying Parquet without touching lake.duckdb.
            self.duck = duckdb.connect(":memory:")
        self.checkpoint_path = self.meta_dir / "daily_checkpoint.json"
        self.manifest_path = self.meta_dir / "datasets.json"

    # ---------- manifests / checkpoint ----------
    def manifests(self) -> dict[str, Any]:
        if self.manifest_path.exists():
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return {"schema_version": 1, "datasets": {}}

    def _update_manifest(self, name: str, **kwargs: Any) -> None:
        m = self.manifests()
        rec = m["datasets"].setdefault(name, {})
        rec.update(kwargs)
        rec["updated_at"] = now_iso()
        m["datasets"][name] = rec
        write_json(self.manifest_path, m)

    def checkpoint(self) -> dict[str, Any]:
        if self.checkpoint_path.exists():
            return json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
        return {"daily": {"done": {}, "updated_at": None}}

    def _save_checkpoint(self, cp: dict[str, Any]) -> None:
        cp["daily"]["updated_at"] = now_iso()
        write_json(self.checkpoint_path, cp)

    # ---------- write raw/curated ----------
    def _write_raw_parquet(self, dataset: str, df: pd.DataFrame) -> Path:
        d = self.root / "raw" / "baostock" / dataset
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"part-{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.parquet"
        df.to_parquet(path, index=False, engine="pyarrow")
        return path

    def _write_curated(self, dataset: str, df: pd.DataFrame, *, dedupe_keys: list[str] | None = None) -> Path:
        d = self.root / "curated" / dataset
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"part-{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.parquet"
        if dedupe_keys and path.exists():
            pass
        df.to_parquet(path, index=False, engine="pyarrow")
        return path

    def _prune_curated_parts(self, dataset: str, keep: Path) -> int:
        """Snapshot datasets (stock_basic/calendar/industry) are replaced, not appended.

        Re-running ``ingest-basic``/``ingest-calendar``/``ingest-industry`` used to
        leave every previous snapshot in ``curated/<dataset>/``; readers concat
        all parts, so the universe doubled on each refresh.  Keep only the newest
        snapshot; raw history is retained under ``raw/``.
        """
        removed = 0
        for p in (self.root / "curated" / dataset).glob("part-*.parquet"):
            if p != keep:
                try:
                    p.unlink()
                    removed += 1
                except OSError:
                    pass
        return removed

    # ---------- ingest basic / calendar / industry ----------
    def ingest_stock_basic(self) -> dict[str, Any]:
        df = BaostockAdapter().stock_basic()
        raw = self._write_raw_parquet("stock_basic", df)
        a = df[df["type"] == 1].copy()
        a["is_delisted"] = a["out_date"].notna()
        a = a.sort_values("code").reset_index(drop=True)
        cur = self._write_curated("stock_basic", a)
        self._prune_curated_parts("stock_basic", cur)
        self._update_manifest("stock_basic", rows=int(len(a)), all_rows=int(len(df)), raw_files=1,
                              curated_files=[str(cur.relative_to(self.root))], min_code=str(a.code.min()),
                              max_code=str(a.code.max()), source="baostock", status="curated")
        return {"rows": int(len(a)), "delisted": int(a.is_delisted.sum()), "path": str(cur)}

    def ingest_calendar(self, end: str | None = None) -> dict[str, Any]:
        h = self.cfg["history"]
        df = BaostockAdapter().trade_calendar(h["start_date"], end or h["end_date"])
        raw = self._write_raw_parquet("trade_calendar", df)
        out = df.copy()
        out["calendar_date"] = out["calendar_date"].astype(str).str[:10]
        cur = self._write_curated("trade_calendar", out)
        self._prune_curated_parts("trade_calendar", cur)
        self._update_manifest("trade_calendar", rows=int(len(out)), raw_files=1,
                              curated_files=[str(cur.relative_to(self.root))], min_date=str(out.calendar_date.min()),
                              max_date=str(out.calendar_date.max()), source="baostock", status="curated")
        return {"rows": int(len(out)), "path": str(cur)}

    def ingest_industry(self) -> dict[str, Any]:
        df = BaostockAdapter().industry_snapshot()
        raw = self._write_raw_parquet("industry_snapshot", df)
        cur = self._write_curated("industry_snapshot", df)
        self._prune_curated_parts("industry_snapshot", cur)
        self._update_manifest("industry_snapshot", rows=int(len(df)), raw_files=1,
                              curated_files=[str(cur.relative_to(self.root))], source="baostock",
                              note="仅当前快照(update_date)——历史行业归属需另接数据源", status="curated")
        return {"rows": int(len(df)), "path": str(cur)}

    # ---------- daily bars ----------
    def _daily_frame(self, rows: list[list[str]]) -> pd.DataFrame:
        df = pd.DataFrame(rows, columns=DAILY_FIELDS)
        for c in ("open", "high", "low", "close", "preclose", "volume", "amount", "turn", "pctChg"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        for c in ("adjustflag", "tradestatus", "isST"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
        df["code"] = df["code"].astype(str)
        return df

    def ingest_daily(
        self,
        symbols: list[str] | None = None,
        *,
        limit: int | None = None,
        workers: int | None = None,
        chunk_size: int | None = None,
        start: str | None = None,
        end: str | None = None,
    ) -> dict[str, Any]:
        import baostock as bs  # noqa: F401  (ensure dependency before workers)

        h = self.cfg["history"]
        start = start or h["start_date"]
        end = end or h["end_date"]
        workers = int(workers or self.cfg["download"].get("workers", 6))
        chunk_size = int(chunk_size or self.cfg["download"].get("chunk_size", 5))
        cp = self.checkpoint()
        done: dict[str, Any] = cp["daily"].setdefault("done", {})
        if symbols is None:
            cur_path = self.root / "curated" / "stock_basic"
            files = sorted(cur_path.glob("*.parquet"))
            if not files:
                self.ingest_stock_basic()
                files = sorted(cur_path.glob("*.parquet"))
            basic = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
            # exclude names already delisted before the requested start date; keep later delistings
            basic["out_date"] = pd.to_datetime(basic["out_date"], errors="coerce")
            basic = basic[(basic["out_date"].isna()) | (basic["out_date"] >= pd.Timestamp(start))]
            codes = list(dict.fromkeys(basic["code"].astype(str).tolist()))
        else:
            codes = list(symbols)
        todo = [c for c in codes if c not in done]
        if limit is not None:
            todo = todo[:limit]
        stats = {"universe": len(codes), "already_done": len(codes) - len([c for c in codes if c not in done]),
                 "todo": len(todo), "written_rows": 0, "errors": 0, "batches": 0}
        if not todo:
            return stats
        chunks = [todo[i:i + chunk_size] for i in range(0, len(todo), chunk_size)]
        t0 = time.time()
        buf: list[pd.DataFrame] = []
        done_this = 0
        with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
            futures = {ex.submit(_fetch_chunk_worker, (ch, start, end)): ch for ch in chunks}
            for fut in as_completed(futures):
                try:
                    results = fut.result()
                except Exception as exc:  # noqa: BLE001
                    stats["errors"] += len(futures[fut])
                    print(f"[data-lake] chunk error: {exc}")
                    continue
                for res in results:
                    code = res["code"]
                    if res["error"] != "0" or not res["rows"]:
                        stats["errors"] += 1
                        continue
                    df = self._daily_frame(res["rows"])
                    buf.append(df)
                    done[code] = {"last_date": str(df["date"].max()), "rows": int(len(df)), "updated_at": now_iso()}
                    done_this += 1
                if len(buf) >= 20:
                    raw = pd.concat(buf, ignore_index=True)
                    self._write_raw_parquet("daily", raw)
                    stats["written_rows"] += int(len(raw))
                    stats["batches"] += 1
                    buf = []
                if done_this and done_this % 100 == 0:
                    print(f"[data-lake] daily done={done_this}/{len(todo)} rows={stats['written_rows']} elapsed={time.time()-t0:.0f}s", flush=True)
                # persist checkpoint periodically (cheap JSON; keep writes modest)
                if done_this % 20 == 0:
                    self._save_checkpoint(cp)
        if buf:
            raw = pd.concat(buf, ignore_index=True)
            self._write_raw_parquet("daily", raw)
            stats["written_rows"] += int(len(raw))
            stats["batches"] += 1
        self._save_checkpoint(cp)
        self._update_manifest("daily_bars", source="baostock", status="raw",
                              raw_parts=len(list((self.root / "raw" / "baostock" / "daily").glob("*.parquet"))),
                              last_ingest_at=now_iso(), universe=len(codes), endpoint=end)
        stats["elapsed_sec"] = round(time.time() - t0, 1)
        print(f"[data-lake] daily ingest finished: {stats}")
        return stats

    def ingest_daily_incremental(
        self,
        end: str,
        symbols: list[str] | None = None,
        *,
        workers: int = 8,
        chunk_size: int = 50,
        start_floor: str | None = None,
    ) -> dict[str, Any]:
        """Fetch only dates after each code's checkpoint last_date through ``end``.

        Unlike ``ingest_daily`` (which skips codes already in the checkpoint), this
        is designed for the daily after-close refresh.  New codes fetch full
        history; existing codes fetch from the next calendar day after their last
        stored date.  Raw parts are appended; curated daily de-duplicates.
        """
        from collections import defaultdict

        import baostock as bs  # noqa: F401

        end = str(pd.Timestamp(end).date())
        h = self.cfg["history"]
        cp = self.checkpoint()
        done: dict[str, Any] = cp["daily"].setdefault("done", {})
        if symbols is None:
            cur_path = self.root / "curated" / "stock_basic"
            files = sorted(cur_path.glob("*.parquet"))
            if not files:
                self.ingest_stock_basic()
                files = sorted(cur_path.glob("*.parquet"))
            basic = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
            basic["out_date"] = pd.to_datetime(basic["out_date"], errors="coerce")
            basic = basic[(basic["out_date"].isna()) | (basic["out_date"] >= pd.Timestamp(h["start_date"]))]
            codes = list(dict.fromkeys(basic["code"].astype(str).tolist()))
        else:
            codes = list(symbols)
        groups: dict[str, list[str]] = defaultdict(list)
        skipped = 0
        for c in codes:
            last = done.get(c, {}).get("last_date")
            if last:
                start = (pd.Timestamp(last) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            else:
                start = h["start_date"]
            if start > end:
                skipped += 1
                continue
            groups[start].append(c)
        stats = {"end": end, "universe": len(codes), "groups": {k: len(v) for k, v in groups.items()},
                 "todo": sum(len(v) for v in groups.values()), "already_current": skipped,
                 "written_rows": 0, "updated_codes": 0, "errors": 0, "no_data": 0, "batches": 0, "elapsed_sec": 0.0}
        if not groups:
            return stats
        t0 = time.time()
        buf: list[pd.DataFrame] = []
        if workers <= 1:
            # Baostock throttles concurrent logins.  One login and a sequential
            # loop is slower than full parallel ingest but reliable for a small
            # daily delta (~8 sessions x 5k codes), with checkpoint resume.
            import baostock as bs
            lg = bs.login()
            if str(lg.error_code) != "0":
                raise RuntimeError(f"Baostock login failed: {lg.error_msg}")
            try:
                for start in sorted(groups, reverse=True):
                    for code in groups[start]:
                        rows: list[list[str]] = []
                        last_err = "0"
                        for attempt in range(3):
                            try:
                                rs = bs.query_history_k_data_plus(
                                    code, ",".join(DAILY_FIELDS), start, end,
                                    frequency="d", adjustflag="3",
                                )
                                rows = []
                                while rs.next():
                                    rows.append(rs.get_row_data())
                                last_err = str(rs.error_code)
                                if rows or last_err == "0":
                                    break
                            except Exception as exc:  # noqa: BLE001
                                last_err = str(exc)
                            time.sleep(1.0 + attempt)
                        if not rows:
                            stats["no_data"] += 1
                            if last_err not in ("0", ""):
                                stats["errors"] += 1
                            continue
                        df = self._daily_frame(rows)
                        buf.append(df)
                        old = done.get(code, {})
                        done[code] = {
                            "last_date": str(df["date"].max()),
                            "rows": int(old.get("rows", 0)) + int(len(df)),
                            "updated_at": now_iso(),
                        }
                        stats["updated_codes"] += 1
                        if len(buf) >= 50:
                            raw = pd.concat(buf, ignore_index=True)
                            self._write_raw_parquet("daily", raw)
                            stats["written_rows"] += int(len(raw))
                            stats["batches"] += 1
                            buf = []
                        if stats["updated_codes"] % 100 == 0:
                            self._save_checkpoint(cp)
                            print(f"[data-lake] incremental seq done={stats['updated_codes']}/{stats['todo']} rows={stats['written_rows']} elapsed={time.time()-t0:.0f}s", flush=True)
                        time.sleep(0.02)
            finally:
                try:
                    bs.logout()
                except Exception:
                    pass
            if buf:
                raw = pd.concat(buf, ignore_index=True)
                self._write_raw_parquet("daily", raw)
                stats["written_rows"] += int(len(raw))
                stats["batches"] += 1
            self._save_checkpoint(cp)
            self._update_manifest("daily_bars", source="baostock", status="raw",
                                  raw_parts=len(list((self.root / "raw" / "baostock" / "daily").glob("*.parquet"))),
                                  last_ingest_at=now_iso(), universe=len(codes), endpoint=end)
            stats["elapsed_sec"] = round(time.time() - t0, 1)
            print(f"[data-lake] incremental finished: {stats}")
            return stats
        for start in sorted(groups, reverse=True):
            todo = groups[start]
            chunks = [todo[i:i + chunk_size] for i in range(0, len(todo), chunk_size)]
            with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
                futures = {ex.submit(_fetch_chunk_worker, (ch, start, end)): ch for ch in chunks}
                for fut in as_completed(futures):
                    try:
                        results = fut.result()
                    except Exception as exc:  # noqa: BLE001
                        stats["errors"] += len(futures[fut])
                        print(f"[data-lake] incremental chunk error: {exc}")
                        continue
                    for res in results:
                        code = res["code"]
                        if res["error"] != "0" or not res["rows"]:
                            if not res["rows"]:
                                continue
                            stats["errors"] += 1
                            continue
                        df = self._daily_frame(res["rows"])
                        buf.append(df)
                        old = done.get(code, {})
                        done[code] = {
                            "last_date": str(df["date"].max()),
                            "rows": int(old.get("rows", 0)) + int(len(df)),
                            "updated_at": now_iso(),
                        }
                        stats["updated_codes"] += 1
                    if len(buf) >= 20:
                        raw = pd.concat(buf, ignore_index=True)
                        self._write_raw_parquet("daily", raw)
                        stats["written_rows"] += int(len(raw))
                        stats["batches"] += 1
                        buf = []
                    if stats["updated_codes"] and stats["updated_codes"] % 100 == 0:
                        print(f"[data-lake] incremental done={stats['updated_codes']}/{stats['todo']} rows={stats['written_rows']} elapsed={time.time()-t0:.0f}s", flush=True)
                    if stats["updated_codes"] % 20 == 0:
                        self._save_checkpoint(cp)
        if buf:
            raw = pd.concat(buf, ignore_index=True)
            self._write_raw_parquet("daily", raw)
            stats["written_rows"] += int(len(raw))
            stats["batches"] += 1
        self._save_checkpoint(cp)
        self._update_manifest("daily_bars", source="baostock", status="raw",
                              raw_parts=len(list((self.root / "raw" / "baostock" / "daily").glob("*.parquet"))),
                              last_ingest_at=now_iso(), universe=len(codes), endpoint=end)
        stats["elapsed_sec"] = round(time.time() - t0, 1)
        print(f"[data-lake] incremental finished: {stats}")
        return stats

    def build_curated_daily(self) -> dict[str, Any]:
        """Deduplicate all raw daily parts into one curated Parquet dataset (DuckDB)."""
        srcs = [
            (self.root / "raw" / "baostock" / "daily" / "*.parquet").as_posix(),
            (self.root / "raw" / "sina" / "daily" / "*.parquet").as_posix(),
        ]
        out = self.root / "curated" / "daily_bars.parquet"
        self.duck.execute(f"""
            COPY (
                SELECT * EXCLUDE (rn, filename) FROM (
                    SELECT *, row_number() OVER (PARTITION BY code, date ORDER BY filename DESC) AS rn
                    FROM read_parquet({json.dumps(srcs, ensure_ascii=False)}, union_by_name=true, filename=true)
                ) WHERE rn = 1 ORDER BY code, date
            ) TO '{out.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """)
        rows = self.duck.execute(f"SELECT count(*), min(date), max(date), count(distinct code) FROM read_parquet('{out.as_posix()}')").fetchone()
        self._update_manifest("daily_bars", rows=int(rows[0]), min_date=str(rows[1]), max_date=str(rows[2]),
                              codes=int(rows[3]), curated_files=[str(out.relative_to(self.root))], status="curated")
        return {"rows": int(rows[0]), "min_date": str(rows[1]), "max_date": str(rows[2]), "codes": int(rows[3]), "path": str(out)}

    def extract_month(self, month: str = "2026-12") -> dict[str, Any]:
        """Build a month-scoped daily panel from raw (works with mixed full-history/Dec-only raw)."""
        import calendar

        y, m = [int(x) for x in month.split("-")]
        last = calendar.monthrange(y, m)[1]
        start, end = f"{y:04d}-{m:02d}-01", f"{y:04d}-{m:02d}-{last:02d}"
        raw_globs = [
            (self.root / "raw" / "baostock" / "daily" / "*.parquet").as_posix(),
            (self.root / "raw" / "sina" / "daily" / "*.parquet").as_posix(),
        ]
        out_dir = self.root / "curated" / "monthly" / month
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / "daily_bars.parquet"
        self.duck.execute(f"""
            COPY (
                SELECT * EXCLUDE (rn) FROM (
                    SELECT *, row_number() OVER (PARTITION BY code, date ORDER BY filename DESC) AS rn
                    FROM read_parquet({json.dumps(raw_globs, ensure_ascii=False)}, union_by_name=true, filename=true)
                    WHERE date BETWEEN '{start}' AND '{end}'
                ) WHERE rn = 1 ORDER BY code, date
            ) TO '{out.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """)
        rows = self.duck.execute(f"SELECT count(*), count(distinct code), min(date), max(date) FROM read_parquet('{out.as_posix()}')").fetchone()
        n_eligible = None
        try:
            basic = pd.concat([pd.read_parquet(p) for p in (self.root / "curated" / "stock_basic").glob("*.parquet")], ignore_index=True)
            basic["ipo"] = pd.to_datetime(basic["ipo_date"], errors="coerce")
            basic["od"] = pd.to_datetime(basic["out_date"], errors="coerce")
            dec_universe = basic[
                (basic["ipo"] <= pd.Timestamp(end))
                & ((basic["od"].isna()) | (basic["od"] >= pd.Timestamp(start)))
            ]
            n_eligible = int(len(dec_universe))
        except Exception:
            pass
        res = {
            "month": month, "start": start, "end": end, "rows": int(rows[0]), "codes": int(rows[1]),
            "min_date": str(rows[2]), "max_date": str(rows[3]), "eligible_codes": n_eligible,
            "coverage_pct": round(int(rows[1]) / n_eligible * 100, 1) if n_eligible else None,
            "path": str(out),
        }
        self._update_manifest(f"daily_bars_{month}", rows=int(rows[0]), codes=int(rows[1]),
                              min_date=str(rows[2]), max_date=str(rows[3]), source="baostock",
                              curated_files=[str(out.relative_to(self.root))], status="monthly_extract",
                              note="raw中既有全历史也有仅12月；该extract只保留指定月份")
        return res

    def status(self) -> dict[str, Any]:
        m = self.manifests()
        cp = self.checkpoint()
        return {
            "root": str(self.root),
            "datasets": {k: {kk: vv for kk, vv in v.items() if kk in ("rows", "codes", "min_date", "max_date", "status", "raw_parts", "note")} for k, v in m.get("datasets", {}).items()},
            "daily_done_codes": len(cp["daily"].get("done", {})),
            "daily_checkpoint_updated": cp["daily"].get("updated_at"),
            "extension": self.cfg.get("extension", {}),
        }


def _cmd(args: argparse.Namespace) -> int:
    lake = DataLake(args.root)
    if args.cmd == "init":
        print(json.dumps({"root": str(lake.root), "datasets": list(lake.cfg.get("datasets", {}))}, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "status":
        print(json.dumps(lake.status(), ensure_ascii=False, indent=2))
        return 0
    if args.cmd in ("ingest-basic", "ingest-industry"):
        fn = {"ingest-basic": lake.ingest_stock_basic, "ingest-industry": lake.ingest_industry}[args.cmd]
        print(json.dumps(fn(), ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "ingest-calendar":
        print(json.dumps(lake.ingest_calendar(args.end), ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "ingest-daily":
        codes = [x.strip() for x in args.codes.split(",")] if args.codes else None
        res = lake.ingest_daily(codes, limit=args.limit, workers=args.workers, chunk_size=args.chunk_size, start=args.start, end=args.end)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "ingest-daily-incremental":
        codes = [x.strip() for x in args.codes.split(",")] if args.codes else None
        if getattr(args, "codes_file", None):
            codes = [x.strip() for x in Path(args.codes_file).read_text(encoding="utf-8").splitlines() if x.strip()]
        res = lake.ingest_daily_incremental(args.end, codes, workers=args.workers, chunk_size=args.chunk_size)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "curate-daily":
        print(json.dumps(lake.build_curated_daily(), ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "extract-month":
        print(json.dumps(lake.extract_month(args.month), ensure_ascii=False, indent=2))
        return 0
    return 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m quantlab.data_lake")
    p.add_argument("--root", default=None, help="project root")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("init", "status", "ingest-basic", "ingest-industry", "curate-daily"):
        sub.add_parser(name)
    cal = sub.add_parser("ingest-calendar")
    cal.add_argument("--end", default=None, help="calendar end date (YYYY-MM-DD); defaults to config")
    em = sub.add_parser("extract-month")
    em.add_argument("--month", default="2026-12")
    d = sub.add_parser("ingest-daily")
    d.add_argument("--limit", type=int, default=None)
    d.add_argument("--workers", type=int, default=None)
    d.add_argument("--chunk-size", dest="chunk_size", type=int, default=None)
    d.add_argument("--codes", default=None, help="comma separated baostock codes e.g. sz.002130,sh.600519")
    d.add_argument("--start", default=None)
    d.add_argument("--end", default=None)
    di = sub.add_parser("ingest-daily-incremental")
    di.add_argument("--end", required=True)
    di.add_argument("--codes", default=None, help="comma separated codes; default all A-shares")
    di.add_argument("--codes-file", default=None, help="one code per line; overrides --codes")
    di.add_argument("--workers", type=int, default=8)
    di.add_argument("--chunk-size", dest="chunk_size", type=int, default=50)
    args = p.parse_args(argv)
    return _cmd(args)


if __name__ == "__main__":
    raise SystemExit(main())
