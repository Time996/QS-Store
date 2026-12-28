"""Fetch all-industry / broad-market / style ETF 5-min K-lines (Sina, recent ~42 days).

Extends the initial 20 comm/tech ETFs to 79 ETFs covering broad market, finance/realestate,
consumer, healthcare, cyclical, manufacturing/energy, style and TMT.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import requests

GROUPS = {
    "broad": ["510300", "510500", "512100", "159915", "588000", "510050", "159901", "159338"],
    "financial_realestate": ["512800", "512880", "512000", "512070", "512200", "159768"],
    "consumer": ["159928", "512690", "515170", "159996", "516110", "159766", "159865", "159825", "159936", "512600"],
    "healthcare": ["512010", "512170", "159992", "512290", "159883", "560080", "159643"],
    "cyclical": ["512400", "516780", "159713", "515210", "515220", "159870", "159745", "516950", "159930", "159017", "512580", "516910", "561320"],
    "manufacturing_energy": ["515790", "516160", "515030", "159755", "159566", "512660", "512710", "159611", "562550", "159886", "159667"],
    "style": ["510880", "512890", "159949", "159967"],
    "comm_tech": ["515880", "515050", "159994", "515000", "159939", "159995", "512480", "512720", "159819", "159997", "515230", "516510", "515400", "588200", "512980", "159869", "159732", "159770", "512930", "515070"],
}


def sina_symbol(code: str) -> str:
    return ("sh" if code.startswith(("5", "6")) else "sz") + code


def fetch_one(sess: requests.Session, code: str, name: str, h: dict):
    sym = sina_symbol(code)
    r = sess.get("https://quotes.sina.cn/cn/api/json_v2.php/CN_MarketDataService.getKLineData",
                 params={"symbol": sym, "scale": "5", "ma": "no", "datalen": "1970"}, headers=h, timeout=25)
    a = r.json()
    if not isinstance(a, list) or len(a) < 100: raise ValueError(f"bad payload len={len(a) if isinstance(a, list) else type(a)}")
    d = pd.DataFrame(a).rename(columns={"day": "datetime"}); d["code"] = code; d["name"] = name; d["symbol"] = sym
    d["datetime"] = pd.to_datetime(d["datetime"]); d = d.sort_values("datetime").drop_duplicates("datetime").reset_index(drop=True)
    for c in ["open", "high", "low", "close", "volume", "amount"]: d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["open", "high", "low", "close"]); d["date"] = d["datetime"].dt.strftime("%Y-%m-%d"); d["time"] = d["datetime"].dt.strftime("%H:%M")
    return d[["datetime", "date", "time", "code", "name", "symbol", "open", "high", "low", "close", "volume", "amount"]]


def main() -> int:
    root = Path(__file__).resolve().parents[1]; out = root / "data_lake" / "intraday" / "etf_5min_all"; out.mkdir(parents=True, exist_ok=True)
    old = root / "data_lake" / "intraday" / "etf_5min" / "etf_5min_all.parquet"
    have = {}
    if old.exists():
        od = pd.read_parquet(old)
        for code, g in od.groupby("code"): have[code] = g.copy()
    import sqlite3
    c = sqlite3.connect(str(root / "data" / "quant.db")); names = dict(c.execute("SELECT symbol, name FROM fm_market").fetchall()); c.close()
    frames = []; rows = []; fails = []; todo = []
    for grp, codes in GROUPS.items():
        for code in codes:
            nm = names.get(code, ""); rows.append({"code": code, "name": nm, "group": grp, "status": "have" if code in have else "todo"})
            if code not in have: todo.append((code, nm))
    sess = requests.Session(); h = {"User-Agent": "Mozilla/5.0", "Referer": "https://finance.sina.com.cn"}
    for i, (code, nm) in enumerate(todo, 1):
        ok = False
        for attempt in range(3):
            try:
                d = fetch_one(sess, code, nm, h); have[code] = d; print(f"[{i}/{len(todo)}] {code} {nm}: {len(d)} bars {d.date.iloc[0]}..{d.date.iloc[-1]}", flush=True); ok = True; break
            except Exception as e:
                print(f"[{i}/{len(todo)}] {code} ERR {type(e).__name__}: {str(e)[:100]}", flush=True); time.sleep(1)
        if not ok: fails.append({"code": code, "name": nm})
        time.sleep(0.3)
    # add group labels and combine
    gmap = {c: g for g, cs in GROUPS.items() for c in cs}
    out_frames = []
    for code, g in have.items():
        g = g.copy(); g["group"] = gmap.get(code, "unknown"); out_frames.append(g)
    all_df = pd.concat(out_frames, ignore_index=True).sort_values(["group", "code", "datetime"])
    all_df.to_parquet(out / "etf_5min_all_industries.parquet", index=False)
    cov = pd.DataFrame(rows)
    counts = all_df.groupby("code").agg(bars=("close", "size"), days=("date", "nunique"), start=("date", "min"), end=("date", "max")).reset_index()
    cov = cov.merge(counts, on="code", how="left"); cov.to_csv(out / "coverage.csv", index=False, encoding="utf-8-sig")
    manifest = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "source": "Sina CN_MarketDataService.getKLineData scale=5 datalen=1970",
                "source_note": "Public endpoint only returns latest ~1970 5-min bars (~42 trading days: 2026-10-27..2026-12-23); NOT full 2020-2026 history.",
                "n_requested": len(cov), "n_ok": int(counts.shape[0]), "failed": fails, "groups": GROUPS,
                "total_rows": int(len(all_df)), "date_start": str(all_df.date.min()), "date_end": str(all_df.date.max()),
                "files": ["etf_5min_all_industries.parquet", "coverage.csv", "manifest.json"]}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", out / "etf_5min_all_industries.parquet", all_df.shape, "ok", counts.shape[0], "failed", fails)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
