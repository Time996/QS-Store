"""Fetch a multi-asset ETF daily panel via Baostock (WARP may be required)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import baostock as bs
import pandas as pd

from ..core.paths import LAKE

UNIVERSE = {
    "sh.510300": "沪深300ETF", "sh.510500": "中证500ETF", "sh.512100": "中证1000ETF",
    "sh.510880": "红利ETF", "sz.159915": "创业板ETF", "sh.588000": "科创50ETF",
    "sh.511010": "国债ETF", "sh.511260": "十年国债ETF",
    "sh.518880": "黄金ETF", "sz.159985": "豆粕ETF",
    "sh.513100": "纳指ETF", "sh.513500": "标普500ETF", "sz.159920": "恒生ETF", "sh.510900": "H股ETF", "sh.513050": "中概互联ETF",
    "sh.511090": "30年国债ETF", "sh.511220": "城投债ETF", "sh.511360": "短融ETF",
    "sh.512890": "红利低波ETF", "sh.563300": "中证2000ETF", "sz.159980": "有色ETF",
    "sz.159941": "纳指ETF-广发", "sh.513180": "恒生科技ETF",
}


def main() -> int:
    lg = bs.login()
    if lg.error_code != "0": print("login failed", lg.error_msg); return 1
    rows = []
    for code, name in UNIVERSE.items():
        rs = bs.query_history_k_data_plus(code, "date,code,open,high,low,close,volume,amount", start_date="2019-01-01", end_date="2026-12-22", frequency="d", adjustflag="2")
        if rs.error_code != "0": print("fail", code, rs.error_msg); continue
        data = []; n = 0
        while rs.next(): data.append(rs.get_row_data()); n += 1
        print(code, name, n)
        for r in data:
            rows.append({"date": r[0], "code": code, "name": name, "open": float(r[2]) if r[2] else None, "high": float(r[3]) if r[3] else None,
                         "low": float(r[4]) if r[4] else None, "close": float(r[5]) if r[5] else None,
                         "volume": float(r[6]) if r[6] else None, "amount": float(r[7]) if r[7] else None})
    bs.logout()
    d = pd.DataFrame(rows); out = LAKE / "multi_asset"; out.mkdir(parents=True, exist_ok=True)
    d.to_parquet(out / "etf_daily.parquet", index=False)
    d.groupby(["code", "name"]).agg(rows=("date", "count"), start=("date", "min"), end=("date", "max")).reset_index().to_csv(out / "etf_coverage.csv", index=False, encoding="utf-8-sig")
    (out / "manifest.json").write_text(json.dumps({"schema": "multi_asset_etf_v1", "source": "Baostock", "adjust": "adjustflag=2 (front-adjusted)", "rows": len(d), "codes": list(UNIVERSE), "generated_at": "2026-12-24"}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", out / "etf_daily.parquet", len(d)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
