"""Factor-library extension: full-A monthly Alpha158 and announcement-timing factors.

This module does not replace fullA_v2. It writes a local research extension
under ``data_lake/factors/fullA_ext_v1/`` and is intentionally separate from the
v6 factor-selection engine.

- Alpha158: 158 daily price-volume features computed from total-return-adjusted
  OHLC/volume/VWAP, sampled at month ends. Formulas come from quantlab.alpha158;
  this module only constructs the adjusted panels and causal snapshots.
- Announcement timing: 6 features built from fundamentals_pit.effective_date,
  using only announcements effective on or before each month-end.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from ..alpha158 import ALPHA158_DEFS, _alpha158_panel_one
from ..core.paths import LAKE

DAILY_BARS = LAKE / "curated" / "daily_bars.parquet"
FUNDAMENTALS = LAKE / "curated" / "fundamentals_pit.parquet"
FULLA_PANEL = LAKE / "factors" / "fullA_v2" / "factor_panel.parquet"
EXT_DIR = LAKE / "factors" / "fullA_ext_v1"
ALPHA_PATH = EXT_DIR / "alpha158_monthly.parquet"
ANN_PATH = EXT_DIR / "announcement_monthly.parquet"
MANIFEST_PATH = EXT_DIR / "manifest.json"

ALPHA158_NAMES = [d["name"] for d in ALPHA158_DEFS]
ALPHA158_SUBFAMILY = {d["name"]: d["subfamily"] for d in ALPHA158_DEFS}
ANN_FEATURES = [
    "ann_age_td", "ann_recent5", "ann_recent20",
    "ann_count_60", "ann_count_120", "ann_report_lag",
]
ANN_DEFS = [
    {"name": "ann_age_td", "label": "最近一次已生效报告距今天数（交易日）", "formula": "t − 最近 effective_date 对应交易日"},
    {"name": "ann_recent5", "label": "最近 5 个交易日内是否有已生效报告", "formula": "1[ann_age_td <= 5]"},
    {"name": "ann_recent20", "label": "最近 20 个交易日内是否有已生效报告", "formula": "1[ann_age_td <= 20]"},
    {"name": "ann_count_60", "label": "过去 60 个交易日生效公告条数", "formula": "count(effective_date in trailing 60 trading days)"},
    {"name": "ann_count_120", "label": "过去 120 个交易日生效公告条数", "formula": "count(effective_date in trailing 120 trading days)"},
    {"name": "ann_report_lag", "label": "最近一次报告披露滞后（日历日）", "formula": "effective_date − report_date"},
]
NEW_FEATURES = ALPHA158_NAMES + ANN_FEATURES


def _month_ends_from_dates(dates: list[str]) -> list[str]:
    s = pd.Series(pd.to_datetime(dates))
    return s.groupby(s.dt.to_period("M")).max().dt.strftime("%Y-%m-%d").tolist()


def load_adjusted_bars(as_of: str | None = None) -> pd.DataFrame:
    """Raw daily bars plus total-return adjustment consistent with crossmarket."""
    con = duckdb.connect()
    try:
        where = f"WHERE date <= '{as_of}'" if as_of else ""
        bars = con.execute(f"""
            SELECT date, code, open, high, low, close, volume, amount, pctChg
            FROM read_parquet('{DAILY_BARS.as_posix()}')
            {where}
            ORDER BY code, date
        """).df()
    finally:
        con.close()
    bars["date"] = bars["date"].astype(str)
    pct = pd.to_numeric(bars["pctChg"], errors="coerce").fillna(0.0)
    lret = np.log(np.maximum(1.0 + pct / 100.0, 1e-6))
    bars["tr"] = np.exp(lret.groupby(bars["code"], sort=False).cumsum())
    close = pd.to_numeric(bars["close"], errors="coerce")
    factor = bars["tr"] / close.where(close > 0)
    bars["adj_factor"] = factor
    for col in ("open", "high", "low"):
        bars[col] = pd.to_numeric(bars[col], errors="coerce") * factor
    bars["close"] = bars["tr"]
    volume = pd.to_numeric(bars["volume"], errors="coerce")
    amount = pd.to_numeric(bars["amount"], errors="coerce")
    bars["volume"] = volume / factor
    raw_vwap = amount / volume.where(volume > 0)
    bars["vwap"] = raw_vwap * factor
    bars["vwap"] = bars["vwap"].where(bars["vwap"].notna(), bars["close"])
    return bars[["date", "code", "open", "high", "low", "close", "volume", "vwap"]]


def _alpha158_batch(bars: pd.DataFrame, codes: list[str], month_ends: list[str]) -> pd.DataFrame:
    sub = bars[bars["code"].isin(codes)]
    panels = {
        k: sub.pivot(index="date", columns="code", values=k)
        for k in ("open", "high", "low", "close", "volume", "vwap")
    }
    feats = _alpha158_panel_one(panels)
    dates = [d for d in month_ends if d in panels["close"].index]
    index_codes = panels["close"].columns.to_numpy()
    parts = []
    for d in dates:
        data = {name: feats[name].loc[d].to_numpy(dtype=np.float32, copy=False) for name in ALPHA158_NAMES}
        frame = pd.DataFrame(data, columns=ALPHA158_NAMES)
        frame.insert(0, "code", index_codes)
        frame.insert(0, "date", d)
        parts.append(frame)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["date", "code"] + ALPHA158_NAMES)


def build_alpha158_monthly(batch_size: int = 250, log=print) -> pd.DataFrame:
    """Build month-end Alpha158 features for every code with daily bars."""
    t0 = time.time()
    bars = load_adjusted_bars()
    dates = sorted(bars["date"].unique().tolist())
    month_ends = _month_ends_from_dates(dates)
    codes = sorted(bars["code"].unique().tolist())
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    parts = []
    for i in range(0, len(codes), batch_size):
        batch = codes[i:i + batch_size]
        parts.append(_alpha158_batch(bars, batch, month_ends))
        log(f"[factor-ext] alpha158 {min(i + batch_size, len(codes))}/{len(codes)} codes elapsed={time.time() - t0:.1f}s")
    out = pd.concat(parts, ignore_index=True)
    out = out.sort_values(["date", "code"]).reset_index(drop=True)
    tmp = ALPHA_PATH.with_suffix(".tmp")
    out.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(ALPHA_PATH)
    log(f"[factor-ext] alpha158 saved rows={len(out)} codes={out['code'].nunique()} dates={out['date'].nunique()} elapsed={time.time() - t0:.1f}s")
    return out


def _code_from_code6(code6: str) -> str:
    c = str(code6).zfill(6)
    return ("sh." if c[0] == "6" else "sz.") + c


def build_announcement_monthly(month_ends: list[str] | None = None,
                               codes: list[str] | None = None, log=print) -> pd.DataFrame:
    """Build announcement-timing features using only effective announcements <= t."""
    t0 = time.time()
    con = duckdb.connect()
    try:
        ev = con.execute(f"""
            SELECT code6, report_date, effective_date
            FROM read_parquet('{FUNDAMENTALS.as_posix()}')
            WHERE effective_date IS NOT NULL
            ORDER BY code6, effective_date
        """).df()
        trade = [str(x[0]) for x in con.execute(
            f"SELECT DISTINCT date FROM read_parquet('{FULLA_PANEL.as_posix()}') ORDER BY date"
        ).fetchall()]
    finally:
        con.close()
    if month_ends is None:
        month_ends = _month_ends_from_dates(trade)
    if codes is None:
        con = duckdb.connect()
        try:
            codes = [str(x[0]) for x in con.execute(
                f"SELECT DISTINCT code FROM read_parquet('{FULLA_PANEL.as_posix()}') ORDER BY code"
            ).fetchall()]
        finally:
            con.close()
    trade_idx = pd.Series(np.arange(len(trade)), index=pd.to_datetime(trade))
    me_dates = pd.to_datetime(month_ends)
    me_idx = trade_idx.reindex(me_dates).to_numpy()
    if np.isnan(me_idx).any():
        missing = [month_ends[i] for i in np.where(np.isnan(me_idx))[0]]
        raise ValueError(f"month end not in trading calendar: {missing[:3]}")
    me_idx = me_idx.astype(int)
    ev["code"] = ev["code6"].astype(str).str.zfill(6).map(_code_from_code6)
    ev["eff"] = pd.to_datetime(ev["effective_date"])
    ev["rep"] = pd.to_datetime(ev["report_date"])
    # Map an effective date to the first trading day on or after it.  At a
    # month-end t only events with effective_idx <= t_idx are visible.
    eff_idx = np.searchsorted(pd.to_datetime(trade).to_numpy(), ev["eff"].to_numpy(), side="left")
    ev["eff_idx"] = eff_idx
    ev = ev[ev["eff_idx"] < len(trade)].copy()
    groups = {code: g.sort_values(["eff_idx", "rep"]) for code, g in ev.groupby("code", sort=False)}

    rows = []
    for code in codes:
        g = groups.get(code)
        if g is None or len(g) == 0:
            for t, ti in zip(month_ends, me_idx):
                rows.append({"date": t, "code": code, "ann_age_td": np.nan, "ann_recent5": np.nan,
                             "ann_recent20": np.nan, "ann_count_60": 0.0, "ann_count_120": 0.0,
                             "ann_report_lag": np.nan})
            continue
        idx = g["eff_idx"].to_numpy(dtype=int)
        rep = g["rep"].to_numpy()
        for t, ti in zip(month_ends, me_idx):
            pos = int(np.searchsorted(idx, ti, side="right")) - 1
            if pos < 0:
                age = np.nan; recent5 = np.nan; recent20 = np.nan; lag = np.nan
            else:
                age = float(ti - idx[pos])
                recent5 = 1.0 if age <= 5 else 0.0
                recent20 = 1.0 if age <= 20 else 0.0
                lag = float((g["eff"].iloc[pos] - g["rep"].iloc[pos]).days)
            c60 = float(((idx >= ti - 59) & (idx <= ti)).sum())
            c120 = float(((idx >= ti - 119) & (idx <= ti)).sum())
            rows.append({"date": t, "code": code, "ann_age_td": age, "ann_recent5": recent5,
                         "ann_recent20": recent20, "ann_count_60": c60, "ann_count_120": c120,
                         "ann_report_lag": lag})
    out = pd.DataFrame(rows, columns=["date", "code"] + ANN_FEATURES).sort_values(["date", "code"]).reset_index(drop=True)
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = ANN_PATH.with_suffix(".tmp")
    out.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(ANN_PATH)
    log(f"[factor-ext] announcement saved rows={len(out)} codes={out['code'].nunique()} dates={out['date'].nunique()} elapsed={time.time() - t0:.1f}s")
    return out


def build_all(batch_size: int = 250, log=print) -> dict:
    t0 = time.time()
    bars = load_adjusted_bars()
    dates = sorted(bars["date"].unique().tolist())
    month_ends = _month_ends_from_dates(dates)
    codes = sorted(bars["code"].unique().tolist())
    alpha = build_alpha158_monthly(batch_size=batch_size, log=log)
    ann = build_announcement_monthly(month_ends=month_ends, codes=codes, log=log)
    manifest = {
        "schema": "fullA_ext_v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source": {"daily_bars": str(DAILY_BARS), "fundamentals": str(FUNDAMENTALS),
                   "fullA_panel": str(FULLA_PANEL)},
        "alpha158": {"rows": int(len(alpha)), "codes": int(alpha["code"].nunique()),
                     "dates": int(alpha["date"].nunique()), "n_factors": len(ALPHA158_NAMES),
                     "start": str(alpha["date"].min()), "end": str(alpha["date"].max())},
        "announcement": {"rows": int(len(ann)), "codes": int(ann["code"].nunique()),
                         "dates": int(ann["date"].nunique()), "n_factors": len(ANN_FEATURES),
                         "start": str(ann["date"].min()), "end": str(ann["date"].max())},
        "features": NEW_FEATURES,
        "notes": [
            "Alpha158 formulas are unchanged from quantlab.alpha158._alpha158_panel_one.",
            "Prices are total-return adjusted from pctChg; volume is divided by the adjustment factor; vwap uses adjusted amount/volume.",
            "Announcement features use effective_date only; no announcement content or surprise is inferred.",
            "Full-A monthly extension; not a replacement for fullA_v2 and not a whitelist.",
        ],
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def load_alpha158(path: Path = ALPHA_PATH) -> pd.DataFrame:
    return pd.read_parquet(path)


def load_announcement(path: Path = ANN_PATH) -> pd.DataFrame:
    return pd.read_parquet(path)


if __name__ == "__main__":
    print(json.dumps(build_all(), ensure_ascii=False, indent=2))
