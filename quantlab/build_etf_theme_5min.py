"""Aggregate the 20 ETF 5-min bars into theme context series."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


THEMES = {
    "comm": ["515880", "515050", "159994"],
    "tech_broad": ["515000", "159939", "159995", "512480", "512720", "159997", "588200"],
    "ai_software": ["159819", "512930", "515070", "515230", "516510", "515400"],
    "media_game": ["512980", "159869"],
    "consumer_robot": ["159732", "159770"],
}


def main() -> int:
    root = Path(__file__).resolve().parents[1]; out = root / "data_lake" / "intraday" / "etf_5min"
    d = pd.read_parquet(out / "etf_5min_all.parquet")
    px = d.pivot_table(index="datetime", columns="code", values="close", aggfunc="last").sort_index()
    ret = px.pct_change()
    vol = d.pivot_table(index="datetime", columns="code", values="volume", aggfunc="sum").reindex(px.index)
    frames = []
    tmap = dict(THEMES); tmap["all_comm_tech"] = [c for cs in THEMES.values() for c in cs]
    for theme, codes in tmap.items():
        codes = [c for c in codes if c in px.columns]
        r = ret[codes].mean(axis=1, skipna=True); v = vol[codes].sum(axis=1, skipna=True)
        nav = (1 + r.fillna(0)).cumprod()
        z = pd.DataFrame({"theme": theme, "ret_1": r, "nav": nav, "breadth": (ret[codes] > 0).mean(axis=1), "volume": v})
        z["ret_6"] = (1 + r.fillna(0)).rolling(6).apply(np.prod, raw=True) - 1
        z["ret_12"] = (1 + r.fillna(0)).rolling(12).apply(np.prod, raw=True) - 1
        z["date"] = z.index.strftime("%Y-%m-%d"); z["time"] = z.index.strftime("%H:%M")
        frames.append(z.reset_index().rename(columns={"index": "datetime"}))
    outdf = pd.concat(frames, ignore_index=True)
    outdf.to_parquet(out / "etf_theme_5min.parquet", index=False)
    (out / "theme_map.json").write_text(json.dumps(tmap, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", out / "etf_theme_5min.parquet", outdf.shape, "themes", len(tmap))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
