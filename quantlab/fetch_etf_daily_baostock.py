"""Fetch full daily history for 79 industry ETFs via Baostock (for TCN v3 industry-ETF background)."""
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
    import sqlite3
    c = sqlite3.connect(str(root / "data" / "quant.db")); names = dict(c.execute("SELECT symbol,name FROM fm_market").fetchall()); c.close()
    frames = []; cov = []; t0 = time.time(); allcodes = [(g, code) for g, cs in GROUPS.items() for code in cs]
    for k, (grp, code) in enumerate(allcodes, 1):
        try:
            rs = bs.query_history_k_data_plus(bs_code(code), "date,open,high,low,close,volume,amount,adjustflag", start_date="2019-01-01", end_date="2026-12-23", frequency="d", adjustflag="2")
            rows = []
            while rs.error_code == "0" and rs.next(): rows.append(rs.get_row_data())
            if not rows: cov.append({"code": code, "name": names.get(code, ""), "group": grp, "bars": 0, "status": "empty"}); continue
            d = pd.DataFrame(rows, columns=rs.fields); d["code"] = code; d["name"] = names.get(code, ""); d["group"] = grp; d["symbol"] = sina_symbol(code)
            for c_ in ("open", "high", "low", "close", "volume", "amount"): d[c_] = pd.to_numeric(d[c_], errors="coerce")
            d = d.sort_values("date").reset_index(drop=True); frames.append(d)
            cov.append({"code": code, "name": d.name.iloc[0], "group": grp, "bars": len(d), "start": d.date.iloc[0], "end": d.date.iloc[-1], "status": "ok"})
            if k % 10 == 0 or k == len(allcodes): print(f"[{k}/{len(allcodes)}] {code} {d.name.iloc[0]}: {len(d)} bars {d.date.iloc[0]}..{d.date.iloc[-1]}", flush=True)
        except Exception as e:
            cov.append({"code": code, "name": names.get(code, ""), "group": grp, "bars": 0, "status": "error", "err": str(e)[:100]}); print("ERR", code, e, flush=True)
    bs.logout()
    all_df = pd.concat(frames, ignore_index=True).sort_values(["group", "code", "date"])
    all_df.to_parquet(out / "etf_daily_baostock.parquet", index=False)
    pd.DataFrame(cov).to_csv(out / "daily_coverage.csv", index=False, encoding="utf-8-sig")
    (out / "daily_manifest.json").write_text(json.dumps({"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "source": "Baostock daily, adjustflag=2; login after WARP IP change",
        "rows": int(len(all_df)), "codes": int(all_df.code.nunique()), "start": str(all_df.date.min()), "end": str(all_df.date.max()), "coverage": cov}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", out / "etf_daily_baostock.parquet", all_df.shape, "elapsed", round(time.time()-t0, 0), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
