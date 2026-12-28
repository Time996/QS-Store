"""Fetch recent 5-min K-lines for communication/technology industry ETFs.

Source: Sina CN_MarketDataService.getKLineData (scale=5, max datalen=1970).
Limitation: public endpoint returns only ~41 recent trading days (not 2020-2026).
Writes data_lake/intraday/etf_5min/.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import requests


ETFS = [
    ("515880", "通信ETF国泰"), ("515050", "通信ETF华夏"), ("159994", "通信ETF银华"),
    ("515000", "科技ETF华宝"), ("159939", "信息技术ETF广发"),
    ("159995", "芯片ETF华夏"), ("512480", "半导体ETF国联安"), ("512720", "计算机ETF国泰"),
    ("159819", "人工智能ETF易方达"), ("159997", "电子ETF天弘"), ("515230", "软件ETF国泰"),
    ("516510", "云计算ETF易方达"), ("515400", "大数据ETF富国"), ("588200", "科创芯片ETF嘉实"),
    ("512980", "传媒ETF广发"), ("159869", "游戏ETF华夏"), ("159732", "消费电子ETF华夏"),
    ("159770", "机器人ETF天弘"), ("512930", "AI人工智能ETF平安"), ("515070", "人工智能ETF华夏"),
]


def sina_symbol(code: str) -> str:
    return ("sh" if code.startswith(("5", "6")) else "sz") + code


def main() -> int:
    root = Path(__file__).resolve().parents[1]; out = root / "data_lake" / "intraday" / "etf_5min"; out.mkdir(parents=True, exist_ok=True)
    csvdir = out / "csv"; csvdir.mkdir(exist_ok=True)
    base = "https://quotes.sina.cn/cn/api/json_v2.php/CN_MarketDataService.getKLineData"
    sess = requests.Session(); h = {"User-Agent": "Mozilla/5.0", "Referer": "https://finance.sina.com.cn"}
    frames = []; rows = []; fails = []
    for i, (code, name) in enumerate(ETFS, 1):
        sym = sina_symbol(code); ok = False
        for attempt in range(3):
            try:
                r = sess.get(base, params={"symbol": sym, "scale": "5", "ma": "no", "datalen": "1970"}, headers=h, timeout=25)
                a = r.json()
                if isinstance(a, list) and len(a) > 100:
                    d = pd.DataFrame(a)
                    d = d.rename(columns={"day": "datetime"}); d["code"] = code; d["name"] = name; d["symbol"] = sym
                    d["datetime"] = pd.to_datetime(d["datetime"]); d = d.sort_values("datetime").drop_duplicates("datetime").reset_index(drop=True)
                    for c in ["open", "high", "low", "close", "volume", "amount"]: d[c] = pd.to_numeric(d[c], errors="coerce")
                    d = d.dropna(subset=["open", "high", "low", "close"]); d["date"] = d["datetime"].dt.strftime("%Y-%m-%d"); d["time"] = d["datetime"].dt.strftime("%H:%M")
                    d = d[["datetime", "date", "time", "code", "name", "symbol", "open", "high", "low", "close", "volume", "amount"]]
                    d.to_csv(csvdir / f"{code}.csv", index=False, encoding="utf-8-sig"); frames.append(d)
                    rows.append({"code": code, "name": name, "symbol": sym, "bars": len(d), "days": int(d.date.nunique()), "start": str(d.datetime.iloc[0]), "end": str(d.datetime.iloc[-1]), "status": "ok"})
                    print(f"[{i}/{len(ETFS)}] {code} {name}: {len(d)} bars {d.date.iloc[0]}..{d.date.iloc[-1]}", flush=True); ok = True; break
                else:
                    print(f"[{i}/{len(ETFS)}] {code} empty/invalid (attempt {attempt+1})", flush=True)
            except Exception as e:
                print(f"[{i}/{len(ETFS)}] {code} ERR {type(e).__name__}: {str(e)[:120]} (attempt {attempt+1})", flush=True)
            time.sleep(1.0)
        if not ok: fails.append({"code": code, "name": name, "status": "failed"})
        time.sleep(0.35)
    if not frames: print("no data"); return 1
    all_df = pd.concat(frames, ignore_index=True).sort_values(["code", "datetime"])
    all_df.to_parquet(out / "etf_5min_all.parquet", index=False)
    pd.DataFrame(rows).to_csv(out / "coverage.csv", index=False, encoding="utf-8-sig")
    manifest = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "source": "Sina CN_MarketDataService.getKLineData scale=5 datalen=1970", "source_note": "Public endpoint only returns the latest ~1970 5-min bars (~41 trading days); NOT full 2020-2026 history. Daily ETF files exist separately (to 2026-11-03 for some).",
                "count": len(frames), "failed": fails, "coverage": rows, "files": ["etf_5min_all.parquet", "coverage.csv", "csv/<code>.csv"], "symbols": [c for c, _ in ETFS]}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", out / "etf_5min_all.parquet", all_df.shape)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
