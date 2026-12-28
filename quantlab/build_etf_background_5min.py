"""Build full industry / market / style ETF 5-min background features."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .fetch_etf_5min_broad import GROUPS

SECTORS = ["financial_realestate", "consumer", "healthcare", "cyclical", "manufacturing_energy", "comm_tech"]
SUBTHEMES = {
    "comm": ["515880", "515050", "159994"],
    "tech_broad": ["515000", "159939", "159995", "512480", "512720", "159997", "588200"],
    "ai_software": ["159819", "512930", "515070", "515230", "516510", "515400"],
    "media_game": ["512980", "159869"],
    "consumer_robot": ["159732", "159770"],
}


def main() -> int:
    root = Path(__file__).resolve().parents[1]; out = root / "data_lake" / "intraday" / "etf_5min_all"
    d = pd.read_parquet(out / "etf_5min_all_industries.parquet")
    px = d.pivot_table(index="datetime", columns="code", values="close", aggfunc="last").sort_index()
    ret = px.pct_change(); vol = d.pivot_table(index="datetime", columns="code", values="volume", aggfunc="mean").reindex(px.index)
    def f(codes, prefix):
        codes = [c for c in codes if c in px.columns]
        r = ret[codes].mean(axis=1, skipna=True); v = vol[codes].sum(axis=1, skipna=True)
        z = pd.DataFrame({f"{prefix}_ret1": r, f"{prefix}_breadth": (ret[codes] > 0).mean(axis=1), f"{prefix}_vol": v})
        for k in (6, 12):
            z[f"{prefix}_ret{k}"] = (1 + r.fillna(0)).rolling(k).apply(np.prod, raw=True) - 1
        return z
    parts = []
    for g, codes in GROUPS.items(): parts.append(f(codes, g))
    for g, codes in SUBTHEMES.items(): parts.append(f(codes, g))
    sec_codes = [c for g in SECTORS for c in GROUPS[g]]
    all_codes = [c for g in GROUPS.values() for c in g]
    parts.append(f(sec_codes, "all_sector")); parts.append(f(all_codes, "all_etf"))
    feat = pd.concat(parts, axis=1)
    # dispersion / best-worst / ranks
    sec_ret1 = pd.DataFrame({g: ret[[c for c in GROUPS[g] if c in px.columns]].mean(axis=1) for g in SECTORS})
    sec_ret6 = pd.DataFrame({g: (1 + ret[[c for c in GROUPS[g] if c in px.columns]].mean(axis=1).fillna(0)).rolling(6).apply(np.prod, raw=True) - 1 for g in SECTORS})
    feat["sector_dispersion_1"] = sec_ret1.std(axis=1)
    feat["sector_best_1"] = sec_ret1.max(axis=1); feat["sector_worst_1"] = sec_ret1.min(axis=1)
    for g in SECTORS:
        feat[f"{g}_rank6"] = sec_ret6.rank(axis=1, ascending=False)[g]
    feat["comm_rel_all_6"] = sec_ret6["comm_tech"] - sec_ret6.mean(axis=1)
    # style spreads: growth vs value, small vs large, cyclical vs defensive, risk-on
    growth = ret[[c for c in ["159949", "159967", "588000", "159915"] if c in px.columns]].mean(axis=1)
    value = ret[[c for c in ["510880", "512890", "512800"] if c in px.columns]].mean(axis=1)
    small = ret[[c for c in ["512100", "159915"] if c in px.columns]].mean(axis=1)
    large = ret[[c for c in ["510300", "510050"] if c in px.columns]].mean(axis=1)
    cyc = ret[[c for c in ["512400", "515220", "159870", "515210"] if c in px.columns]].mean(axis=1)
    defensive = ret[[c for c in ["512800", "159611", "562550", "512010"] if c in px.columns]].mean(axis=1)
    risk = ret[[c for c in ["512880", "512000", "512070"] if c in px.columns]].mean(axis=1)
    feat["style_growth_minus_value"] = growth - value
    feat["style_small_minus_large"] = small - large
    feat["style_cyclical_minus_defensive"] = cyc - defensive
    feat["style_risk_minus_div"] = risk - value
    for k in (6, 12):
        feat[f"style_growth_minus_value_{k}"] = (1 + feat["style_growth_minus_value"].fillna(0)).rolling(k).apply(np.prod, raw=True) - 1
    feat = feat.dropna(how="all")
    feat.to_parquet(out / "etf_background_5min.parquet", index=False)
    # long group table
    longframes = []
    for g, codes in {**GROUPS, **SUBTHEMES}.items():
        z = f(codes, g)[[f"{g}_ret1", f"{g}_ret6", f"{g}_ret12", f"{g}_breadth", f"{g}_vol"]].copy()
        z.columns = ["ret_1", "ret_6", "ret_12", "breadth", "volume"]; z["group"] = g; longframes.append(z.reset_index())
    pd.concat(longframes, ignore_index=True).to_parquet(out / "etf_group_5min.parquet", index=False)
    meta = {"generated_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"), "rows": len(feat), "features": list(feat.columns),
            "groups": GROUPS, "subthemes": SUBTHEMES, "sectors": SECTORS,
            "notes": "All features are same-bar 5-min ETF context (known at t close); no future data. Source ETFs have only ~42 days (2026-10-27~12-23)."}
    (out / "background_manifest.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", out / "etf_background_5min.parquet", feat.shape, "features", len(feat.columns))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
