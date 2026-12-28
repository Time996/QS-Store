"""Fetch ETF 5-min K-lines via Baostock (requires a non-blacklisted IP).

2026-12-23: after Cloudflare WARP IP change, Baostock login succeeds, but the public
Baostock server now returns 5-min data only for 2026 (2026-01-05..2026-12-23);
older years return 0 rows. This script fetches whatever is available for 79 ETFs.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import baostock as bs
import pandas as pd

from .fetch_etf_5min_broad import GROUPS, sina_symbol


def bs_code(code: str) -> str:
    return ("sh." if code.startswith(("5", "6")) else "sz.") + code


def main() -> int:
    root = Path(__file__).resolve().parents[1]; out = root / "data_lake" / "intraday" / "etf_5min_baostock"; out.mkdir(parents=True, exist_ok=True)
    lg = bs.login(); print("login", lg.error_code, lg.error_msg[:80], flush=True)
    if lg.error_code != "0": return 1
    names = {}; import sqlite3
    c = sqlite3.connect(str(root / "data" / "quant.db")); names = dict(c.execute("SELECT symbol,name FROM fm_market").fetchall()); c.close()
    frames = []; cov = []; t0 = time.time()
    allcodes = [(g, code) for g, cs in GROUPS.items() for code in cs]
    for k, (grp, code) in enumerate(allcodes, 1):
        t = time.time()
        try:
            rs = bs.query_history_k_data_plus(bs_code(code), "date,time,code,open,high,low,close,volume,amount,adjustflag",
                                               start_date="2019-01-01", end_date="2026-12-23", frequency="5", adjustflag="2")
            rows = []
            while rs.error_code == "0" and rs.next(): rows.append(rs.get_row_data())
            if not rows:
                cov.append({"code": code, "name": names.get(code, ""), "group": grp, "bars": 0, "start": "", "end": "", "status": "empty"}); print(f"[{k}/{len(allcodes)}] {code} empty", flush=True); continue
            d = pd.DataFrame(rows, columns=rs.fields)
            for col in ("open", "high", "low", "close", "volume", "amount"): d[col] = pd.to_numeric(d[col], errors="coerce")
            d["datetime"] = pd.to_datetime(d["time"].astype(str).str[:12], format="%Y%m%d%H%M")
            d["symbol"] = sina_symbol(code); d["name"] = names.get(code, ""); d["group"] = grp
            d["date"] = d["datetime"].dt.strftime("%Y-%m-%d"); d["time_hms"] = d["datetime"].dt.strftime("%H:%M")
            d = d[["datetime", "date", "time_hms", "code", "name", "group", "open", "high", "low", "close", "volume", "amount", "adjustflag"]].sort_values("datetime").reset_index(drop=True)
            frames.append(d)
            cov.append({"code": code, "name": names.get(code, ""), "group": grp, "bars": len(d), "start": str(d.datetime.iloc[0]), "end": str(d.datetime.iloc[-1]), "status": "ok"})
            print(f"[{k}/{len(allcodes)}] {code} {names.get(code,'')}: {len(d)} bars {d.date.iloc[0]}..{d.date.iloc[-1]} ({time.time()-t:.1f}s)", flush=True)
        except Exception as e:
            cov.append({"code": code, "name": names.get(code, ""), "group": grp, "bars": 0, "status": "error", "err": str(e)[:100]}); print(f"[{k}/{len(allcodes)}] {code} ERR {type(e).__name__}: {str(e)[:100]}", flush=True)
    bs.logout()
    if frames:
        all_df = pd.concat(frames, ignore_index=True).sort_values(["group", "code", "datetime"])
        all_df.to_parquet(out / "etf_5min_baostock.parquet", index=False)
        pd.DataFrame(cov).to_csv(out / "coverage.csv", index=False, encoding="utf-8-sig")
        manifest = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "source": "Baostock query_history_k_data_plus frequency=5 adjustflag=2",
                    "ip_note": "Fetched after switching public IP with Cloudflare WARP; Baostock login success (previously 10001011 blacklisted).",
                    "coverage_note": "Baostock public 5-min currently only returns 2026-01-05..2026-12-23; 2019-2025 queries returned 0 rows (tested separately). Not full 2020-2026.",
                    "rows": int(len(all_df)), "codes_ok": int(sum(1 for x in cov if x['status']=='ok')), "total_codes": len(allcodes),
                    "date_start": str(all_df.date.min()), "date_end": str(all_df.date.max()), "coverage": cov}
        (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print("saved", out / "etf_5min_baostock.parquet", all_df.shape, "elapsed", round(time.time()-t0, 0), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
