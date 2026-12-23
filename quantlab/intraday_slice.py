"""On-demand A-share 1-minute slice loader (Sina), kept separate from the full daily lake.

Why separate: Baostock has 5/15/30/60-minute bars but NO 1-minute bars. Sina's
1-minute endpoint serves at most ~1,500 recent bars (~6 trading days), so it is
an on-demand slice layer — one week for selected symbols — not a full-market
historical dataset. Full-market 5-minute remains a planned Baostock slot.

Output: data_lake/intraday/1min/<symbol>/<tag>.parquet + manifest in meta/intraday.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from .config import load_settings
from .utils import now_iso, write_json


SINA_URL = "https://quotes.sina.cn/cn/api/json_v2.php/CN_MarketDataService.getKLineData"


def normalize_symbol(symbol: str) -> str:
    s = symbol.strip().lower()
    if s.startswith(("sh.", "sz.", "bj.")):
        s = s.replace(".", "")
    if s.startswith(("sh", "sz", "bj")) and len(s) == 8:
        return s
    if len(s) == 6:
        return ("sh" if s.startswith(("6", "5")) else "sz") + s
    raise ValueError(f"unrecognized A-share symbol: {symbol}")


def fetch_sina_1m(symbol: str, bars: int = 1500, timeout: float = 20.0) -> pd.DataFrame:
    symbol = normalize_symbol(symbol)
    r = requests.get(
        SINA_URL,
        params={"symbol": symbol, "scale": "1", "ma": "no", "datalen": str(int(bars))},
        timeout=timeout,
        headers={"User-Agent": "Mozilla/5.0", "Referer": "https://finance.sina.com.cn/"},
    )
    r.raise_for_status()
    data = r.json()
    if not isinstance(data, list) or not data:
        raise RuntimeError(f"Sina 1min returned no data for {symbol} (bars={bars}); max is usually ~1500")
    df = pd.DataFrame(data)
    df["datetime"] = pd.to_datetime(df["day"], errors="coerce")
    df["symbol"] = symbol
    for c in ("open", "high", "low", "close", "volume", "amount"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    cols = ["datetime", "symbol", "open", "high", "low", "close", "volume", "amount"]
    df = df[[c for c in cols if c in df.columns]].dropna(subset=["datetime"]).sort_values("datetime").reset_index(drop=True)
    return df


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m quantlab.intraday_slice")
    p.add_argument("--symbols", default="sz002130", help="comma separated, e.g. sz002130,sh515880")
    p.add_argument("--bars", type=int, default=1500, help="Sina max ~1500 recent 1-min bars (~6 trading days)")
    p.add_argument("--tag", default="week", help="file tag, e.g. week / dec")
    args = p.parse_args(argv)
    s = load_settings()
    root = Path(s["paths"].root) / "data_lake"
    out_root = root / "intraday" / "1min"
    meta_path = root / "meta" / "intraday.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {"datasets": {}}
    for raw_sym in [x.strip() for x in args.symbols.split(",") if x.strip()]:
        sym = normalize_symbol(raw_sym)
        t0 = time.time()
        df = fetch_sina_1m(sym, bars=args.bars)
        out_dir = out_root / sym
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"{args.tag}.parquet"
        df.to_parquet(out, index=False, engine="pyarrow")
        rec = {
            "symbol": sym, "bars": int(len(df)), "first": str(df.datetime.min()), "last": str(df.datetime.max()),
            "trading_days": int(df.datetime.dt.date.nunique()), "source": "sina_1min_api",
            "adjust": "unadjusted", "max_available_bars": 1500, "tag": args.tag,
            "path": str(out.relative_to(root)), "updated_at": now_iso(), "elapsed_sec": round(time.time() - t0, 1),
            "note": "on-demand slice only; Sina 1min serves ~1500 recent bars (~6 trading days); not full history; check ex-dividend dates.",
        }
        meta["datasets"][f"{sym}_1min_{args.tag}"] = rec
        print(json.dumps(rec, ensure_ascii=False))
    write_json(meta_path, meta)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
