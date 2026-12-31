"""Daily data freshness checks and automatic after-close refresh.

The system has two data stores:

* legacy ``data/quant.db`` + legacy reports (dashboard/fullmarket);
* the PIT/factor data lake (raw -> curated -> fullA_v2 -> wealth layer).

``python -m quantlab.refresh run`` updates both, rebuilds the derived panels,
embedded dashboard cards (health, bottom triggers, multi-condition) and reports,
and writes ``reports/data_freshness.json``.  It is idempotent and is intended to
run from Windows Task Scheduler after the A-share close, with a morning
catch-up.  No exchange/calendar dates are hard-coded: the target is the latest
date for which Baostock has data, or ``--as-of`` when supplied.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEGACY_DB = ROOT / "data" / "quant.db"
LAKE = ROOT / "data_lake"
FRESHNESS = ROOT / "reports" / "data_freshness.json"
REFRESH_STATUS = ROOT / "reports" / "refresh_status.json"
LOGS = ROOT / "logs"
LOCK = LOGS / "refresh.lock"


def _sqlite_max(table: str, column: str = "date") -> str | None:
    try:
        con = sqlite3.connect(str(LEGACY_DB))
        try:
            row = con.execute(f"SELECT max({column}) FROM {table}").fetchone()
            return str(row[0]) if row and row[0] is not None else None
        finally:
            con.close()
    except Exception:
        return None


def _dashboard_asof(root: Path = ROOT) -> str | None:
    root = Path(root)
    try:
        txt = (root / "reports" / "dashboard.html").read_text(encoding="utf-8", errors="ignore")
        # The legacy dashboard embeds window.__REPORT__ = {... "as_of":"YYYY-MM-DD" ...}.
        m = re.search(r'"as_of"\s*:\s*"(\d{4}-\d{2}-\d{2})"', txt)
        if m:
            return m.group(1)
    except Exception:
        pass
    try:
        data = json.loads((root / "reports" / "data_freshness.json").read_text(encoding="utf-8"))
        return data.get("local", {}).get("dashboard_report")
    except Exception:
        return None


def local_dates(root: Path = ROOT) -> dict:
    """Latest dates stored in the local system (network-free)."""
    root = Path(root)
    db = root / "data" / "quant.db"
    out = {"legacy_prices": None, "legacy_index": None, "legacy_fullmarket": None,
           "data_lake_daily": None, "fullA_v2": None, "wealth_panel": None, "dashboard_report": None}
    try:
        con = sqlite3.connect(str(db))
        try:
            for key, table in (("legacy_prices", "prices_daily"), ("legacy_index", "index_daily"), ("legacy_fullmarket", "fm_history")):
                try:
                    v = con.execute(f"SELECT max(date) FROM {table}").fetchone()[0]
                    out[key] = str(v) if v is not None else None
                except Exception:
                    pass
        finally:
            con.close()
    except Exception:
        pass
    try:
        data = json.loads((root / "data_lake" / "meta" / "datasets.json").read_text(encoding="utf-8"))
        out["data_lake_daily"] = str(data["datasets"]["daily_bars"]["max_date"])
    except Exception:
        pass
    try:
        data = json.loads((root / "data_lake" / "factors" / "fullA_v2" / "manifest.json").read_text(encoding="utf-8"))
        out["fullA_v2"] = str(data.get("max_date")) if data.get("max_date") else None
    except Exception:
        pass
    try:
        p = root / "reports" / "wealth" / "industry_concentration_monthly.csv"
        if p.exists():
            import pandas as pd
            v = pd.read_csv(p, usecols=["date"])["date"].iloc[-1]
            out["wealth_panel"] = str(v)
    except Exception:
        pass
    out["dashboard_report"] = _dashboard_asof(root)
    return out


def latest_available_trading_date(root: Path = ROOT) -> str | None:
    """Latest date with Baostock data (fallback: local latest date)."""
    try:
        import baostock as bs
        lg = bs.login()
        try:
            if str(lg.error_code) == "0":
                start = (date.today() - timedelta(days=35)).isoformat()
                rs = bs.query_history_k_data_plus("sh.600000", "date", start, date.today().isoformat(), frequency="d", adjustflag="3")
                rows = []
                while rs.next():
                    rows.append(rs.get_row_data())
                if rows:
                    return str(max(r[0] for r in rows))
        finally:
            bs.logout()
    except Exception:
        pass
    dates = [v for v in local_dates(root).values() if v]
    return max(dates) if dates else None


def freshness(target: str | None = None, root: Path = ROOT, probe: bool = False) -> dict:
    root = Path(root)
    expected = target
    source = "argument"
    if expected is None:
        expected = latest_available_trading_date(root) if probe else None
        source = "baostock" if probe else "stored"
    if expected is None:
        try:
            expected = json.loads((root / "reports" / "data_freshness.json").read_text(encoding="utf-8")).get("expected_date")
        except Exception:
            expected = None
    local = local_dates(root)
    stale = {k: (v is None or (expected is not None and v < expected)) for k, v in local.items()}
    return {
        "schema": "data_freshness_v1",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "expected_date": expected,
        "expected_source": source,
        "local": local,
        "stale": stale,
        "stale_keys": [k for k, v in stale.items() if v],
    }


def write_freshness(target: str | None = None, root: Path = ROOT, probe: bool = False) -> dict:
    root = Path(root)
    data = freshness(target, root=root, probe=probe)
    out = root / "reports" / "data_freshness.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


def _run(args: list[str], log, timeout: int = 3600, attempts: int = 1, retry_wait: int = 20) -> dict:
    cmd = [sys.executable, "-X", "utf8", "-m", *args]
    for attempt in range(1, max(1, attempts) + 1):
        log.write("\n$ " + " ".join(cmd) + (f"  (attempt {attempt}/{attempts})" if attempts > 1 else "") + "\n")
        log.flush()
        t0 = time.time()
        try:
            p = subprocess.run(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
            out = p.stdout or ""
            log.write(out[-12000:])
            log.flush()
            res = {"cmd": args, "returncode": int(p.returncode), "elapsed_sec": round(time.time() - t0, 1),
                   "tail": out[-2000:]}
        except subprocess.TimeoutExpired as e:
            log.write(f"TIMEOUT after {timeout}s\n")
            log.flush()
            res = {"cmd": args, "returncode": -9, "elapsed_sec": round(time.time() - t0, 1), "tail": f"timeout {e}"}
        except Exception as e:  # noqa: BLE001
            log.write(f"ERROR {e}\n")
            log.flush()
            res = {"cmd": args, "returncode": -1, "elapsed_sec": round(time.time() - t0, 1), "tail": str(e)}
        if res["returncode"] == 0 or attempt >= attempts:
            return res
        log.write(f"retry after transient failure: rc={res['returncode']}, sleeping {retry_wait}s\n")
        log.flush()
        time.sleep(retry_wait)
    return res  # pragma: no cover


def _count_missing(root: Path, target: str) -> int:
    try:
        cp = json.loads((root / "data_lake" / "meta" / "daily_checkpoint.json").read_text(encoding="utf-8"))
        done = cp["daily"].get("done", {})
        return sum(1 for v in done.values() if str(v.get("last_date", "")) < target)
    except Exception:
        return -1


def run_refresh(as_of: str | None = None, *, force: bool = False, skip_legacy: bool = False,
                skip_fullmarket: bool = False, skip_data_lake: bool = False,
                skip_fullA: bool = False, skip_reports: bool = False,
                probe: bool = True) -> dict:
    """Run the full refresh pipeline; return a JSON-serialisable status."""
    LOGS.mkdir(parents=True, exist_ok=True)
    log_path = LOGS / "daily_refresh.log"
    target = as_of or (latest_available_trading_date(ROOT) if probe else None)
    if not target:
        raise RuntimeError("cannot determine target trading date")
    if LOCK.exists() and not force:
        try:
            age = time.time() - LOCK.stat().st_mtime
            if age < 21600:
                return {"schema": "refresh_status_v1", "target": target, "skipped": "another refresh is running", "lock_age_sec": round(age)}
        except Exception:
            pass
    LOCK.write_text(str(os.getpid()), encoding="utf-8")
    steps: list[dict] = []
    try:
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"\n===== refresh start {datetime.now().astimezone().isoformat()} target={target} =====\n")
            before = local_dates(ROOT)
            current_keys = ("legacy_prices", "data_lake_daily", "fullA_v2", "wealth_panel", "dashboard_report")
            if not force and all(before.get(k) == target for k in current_keys):
                log.write("already current; skip\n")
                status = {"schema": "refresh_status_v1", "target": target, "skipped": "already current",
                          "before": before, "steps": [], "errors": []}
                REFRESH_STATUS.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
                write_freshness(target, ROOT, probe=False)
                return status
            # 1) Data updates first.  Legacy build/report assembly happens after the
            # data lake and derived panels, so embedded cards (health, multi_condition)
            # use the same target date instead of yesterday's JSON files.
            legacy_sync_ok = True
            fullmarket_sync_ok = True
            if not skip_legacy:
                r = _run(["quantlab", "sync", "--as-of", target], log, attempts=2, retry_wait=10)
                steps.append(r)
                legacy_sync_ok = r["returncode"] == 0
            if not skip_fullmarket:
                # The BSE/exchange list endpoint occasionally returns 5xx; retry before
                # giving up.  Do not rebuild the full-market report from a stale snapshot.
                r = _run(["quantlab", "fullmarket", "sync", "--as-of", target], log, attempts=3, retry_wait=20)
                steps.append(r)
                fullmarket_sync_ok = r["returncode"] == 0
            if not skip_data_lake:
                steps.append(_run(["quantlab.data_lake", "ingest-basic"], log))
                steps.append(_run(["quantlab.data_lake", "ingest-calendar", "--end", target], log))
                steps.append(_run(["quantlab.data_lake", "ingest-industry"], log))
                steps.append(_run(["quantlab.data_lake", "ingest-daily-incremental", "--end", target, "--workers", "1"], log))
                for attempt in range(2):
                    missing = _count_missing(ROOT, target)
                    if missing <= 0:
                        break
                    steps.append(_run(["quantlab.data_lake", "ingest-daily-incremental", "--end", target, "--workers", "1"], log))
                    if _count_missing(ROOT, target) == missing:
                        break
                steps.append(_run(["quantlab.data_lake", "curate-daily"], log))
                steps.append(_run(["quantlab.data_lake", "extract-month", "--month", target[:7]], log))
                steps.append(_run(["quantlab.full_market_qa"], log))
                if not skip_fullA:
                    steps.append(_run(["quantlab.fullA_factors_v2"], log))
                    steps.append(_run(["quantlab.data.float_mcap"], log))
                # Dashboard embedded research cards: bottom-trigger study + multi-condition.
                steps.append(_run(["quantlab.bottom_triggers"], log))
                steps.append(_run(["quantlab.build_multi_condition"], log))
            # 2) Assemble reports after the data/derived cards are current.
            if not skip_legacy:
                if legacy_sync_ok:
                    steps.append(_run(["quantlab", "build", "--as-of", target], log))
                else:
                    log.write("skip legacy build: sync failed; keeping previous reports\n")
            if not skip_fullmarket:
                if fullmarket_sync_ok:
                    steps.append(_run(["quantlab", "fullmarket", "build", "--as-of", target], log))
                else:
                    log.write("skip fullmarket build: sync failed; keeping previous snapshot\n")
            if not skip_reports:
                # Write freshness before rendering home/standard so the gateway footer
                # shows this run's target date rather than "—".
                write_freshness(target, ROOT, probe=False)
                steps.append(_run(["quantlab.wealth", "build"], log))
                steps.append(_run(["quantlab.standard", "site"], log))
            log.write(f"===== refresh end {datetime.now().astimezone().isoformat()} =====\n")
        errors = [s for s in steps if s.get("returncode") != 0]
        fresh = write_freshness(target, ROOT, probe=False)
        status = {"schema": "refresh_status_v1", "target": target, "skipped": None,
                  "before": before, "after": fresh.get("local"), "stale_keys": fresh.get("stale_keys"),
                  "steps": steps, "errors": errors, "log": str(log_path)}
        REFRESH_STATUS.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
        return status
    finally:
        try:
            LOCK.unlink()
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m quantlab.refresh")
    sub = ap.add_subparsers(dest="cmd")
    st = sub.add_parser("status", help="print local data freshness")
    st.add_argument("--probe", action="store_true", help="probe Baostock for latest trading date")
    rn = sub.add_parser("run", help="refresh legacy DB, data lake, factor panels and reports")
    rn.add_argument("--as-of", default=None)
    rn.add_argument("--force", action="store_true")
    rn.add_argument("--skip-legacy", action="store_true")
    rn.add_argument("--skip-fullmarket", action="store_true")
    rn.add_argument("--skip-data-lake", action="store_true")
    rn.add_argument("--skip-fullA", action="store_true")
    rn.add_argument("--skip-reports", action="store_true")
    a = ap.parse_args(argv)
    cmd = a.cmd or "status"
    if cmd == "status":
        d = write_freshness(probe=a.probe, root=ROOT)
        print(json.dumps(d, ensure_ascii=False, indent=2))
        return 0
    if cmd == "run":
        d = run_refresh(a.as_of, force=a.force, skip_legacy=a.skip_legacy, skip_fullmarket=a.skip_fullmarket,
                        skip_data_lake=a.skip_data_lake, skip_fullA=a.skip_fullA, skip_reports=a.skip_reports)
        print(json.dumps({k: v for k, v in d.items() if k not in ("steps", "before", "after")}, ensure_ascii=False, indent=2))
        if d.get("steps"):
            print("steps:", len(d["steps"]), "errors:", len(d.get("errors", [])))
        return 0 if not d.get("errors") else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
