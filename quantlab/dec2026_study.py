"""December 2026 full-A-share short-window factor snapshot study.

Scope is deliberately narrow: only 2026-12-01..2026-12-21 daily bars (15 trading
days). It computes factors that need no pre-December history, evaluates daily
cross-sectional IC vs next-day return, and splits by an ex-ante within-month
trend stage. This is a descriptive snapshot, not an out-of-sample factor study.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_settings
from .utils import now_iso, write_json


def _safe_ratio(a: pd.Series, b: pd.Series) -> pd.Series:
    return a / b.replace(0, np.nan)


def _one_code(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("date").reset_index(drop=True)
    c, o, h, l, p = g["close"], g["open"], g["high"], g["low"], g["preclose"]
    r = g["pctChg"].astype(float) / 100.0
    tr = (1 + r.fillna(0)).cumprod()
    out = g[["date", "code", "tradestatus", "isST", "turn", "amount"]].copy()
    out["ret_1"] = r
    for k in (2, 3, 5, 10):
        out[f"ret_{k}"] = tr / tr.shift(k) - 1
    out["gap"] = _safe_ratio(o, p) - 1
    out["intraday"] = _safe_ratio(c, o) - 1
    out["range"] = _safe_ratio(h, l) - 1
    denom = (h - l).replace(0, np.nan)
    out["close_pos"] = (c - l) / denom
    out["upper_shadow"] = (h - np.maximum(o, c)) / p
    out["lower_shadow"] = (np.minimum(o, c) - l) / p
    out["body"] = (c - o) / p
    out["vol_5"] = r.rolling(5, min_periods=3).std(ddof=0)
    out["vol_10"] = r.rolling(10, min_periods=5).std(ddof=0)
    neg = r.where(r < 0, 0.0)
    out["downside_vol_5"] = neg.rolling(5, min_periods=3).std(ddof=0)
    out["maxdd_5"] = tr.rolling(5, min_periods=3).apply(lambda x: float((x / np.maximum.accumulate(x) - 1).min()), raw=True)
    out["maxdd_10"] = tr.rolling(10, min_periods=5).apply(lambda x: float((x / np.maximum.accumulate(x) - 1).min()), raw=True)
    out["ma5_gap"] = _safe_ratio(c, c.rolling(5, min_periods=3).mean()) - 1
    out["ma10_gap"] = _safe_ratio(c, c.rolling(10, min_periods=5).mean()) - 1
    lo5, hi5 = l.rolling(5, min_periods=3).min(), h.rolling(5, min_periods=3).max()
    lo10, hi10 = l.rolling(10, min_periods=5).min(), h.rolling(10, min_periods=5).max()
    out["rsv_5"] = _safe_ratio(c - lo5, hi5 - lo5)
    out["rsv_10"] = _safe_ratio(c - lo10, hi10 - lo10)
    out["dist_high_10"] = _safe_ratio(c, hi10) - 1
    out["dist_low_10"] = _safe_ratio(c, lo10) - 1
    # Wilder RSI(6)
    d = r.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 6, adjust=False, min_periods=6).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 6, adjust=False, min_periods=6).mean()
    out["rsi_6"] = 100 - 100 / (1 + _safe_ratio(up, dn))
    # turnover / amount ratios use prior 5 days only, to avoid same-day lookahead
    tmean = g["turn"].shift(1).rolling(5, min_periods=2).mean()
    amean = g["amount"].shift(1).rolling(5, min_periods=2).mean()
    out["turn_ratio_5"] = _safe_ratio(g["turn"], tmean)
    out["amount_ratio_5"] = _safe_ratio(g["amount"], amean)
    out["amount_log"] = np.log1p(g["amount"].clip(lower=0))
    out["amihud_5"] = (r.abs() / g["amount"].clip(lower=1) * 1e8).shift(1).rolling(5, min_periods=2).mean()
    out["big_up_5"] = (g["pctChg"] >= 9.5).astype(float).shift(1).rolling(5, min_periods=2).sum()
    out["positive_days_5"] = (r > 0).astype(float).shift(1).rolling(5, min_periods=2).mean()
    out["range_mean_5"] = out["range"].shift(1).rolling(5, min_periods=2).mean()
    out["vol_ratio_5_10"] = _safe_ratio(out["vol_5"], out["vol_10"])
    out["fwd_1d"] = tr.shift(-1) / tr - 1
    out["fwd_t1"] = tr.shift(-2) / tr.shift(-1) - 1
    # Ex-ante within-month trend stage: uses only data up to t.
    stage = np.select(
        [(out["ma5_gap"] > 0) & (out["ret_5"] > 0), (out["ma5_gap"] < 0) & (out["ret_5"] < 0)],
        ["强势", "弱势"], default="震荡",
    )
    out["stage_trend5"] = np.where(out["ma5_gap"].notna() & out["ret_5"].notna(), stage, "未定")
    return out


FACTORS = [
    "ret_1", "ret_2", "ret_3", "ret_5", "ret_10", "gap", "intraday", "range", "close_pos",
    "upper_shadow", "lower_shadow", "body", "vol_5", "vol_10", "downside_vol_5", "maxdd_5",
    "maxdd_10", "ma5_gap", "ma10_gap", "rsv_5", "rsv_10", "dist_high_10", "dist_low_10",
    "rsi_6", "turn_ratio_5", "amount_ratio_5", "amount_log", "amihud_5", "big_up_5",
    "positive_days_5", "range_mean_5", "vol_ratio_5_10",
]


def _ic_table(df: pd.DataFrame, factor_cols: list[str], label: str, min_n: int = 200) -> pd.DataFrame:
    rows = []
    # daily cross-sectional Spearman; only tradable (not suspended) rows
    for f in factor_cols:
        ics = []
        for _, day in df.groupby("date"):
            x = day[[f, "fwd_1d"]].dropna()
            if len(x) >= min_n:
                ic = x[f].corr(x["fwd_1d"], method="spearman")
                if pd.notna(ic):
                    ics.append((str(day["date"].iloc[0])[:10], float(ic), int(len(x))))
        if not ics:
            continue
        s = pd.Series([x[1] for x in ics])
        mean, std = float(s.mean()), float(s.std(ddof=1)) if len(s) > 1 else np.nan
        rows.append({
            "factor": f, "label": label, "n_days": len(s), "mean_n": int(np.mean([x[2] for x in ics])),
            "mean_ic": round(mean, 4), "std_ic": round(std, 4),
            "t_stat": round(mean / std * np.sqrt(len(s)), 2) if std and np.isfinite(std) else np.nan,
            "positive_rate": round(float((s > 0).mean()), 2),
            "icir": round(mean / std, 2) if std and np.isfinite(std) else np.nan,
        })
    return pd.DataFrame(rows)


def main() -> int:
    s = load_settings()
    repo = Path(s["paths"].root)
    lake = repo / "data_lake"
    src = lake / "curated" / "monthly" / "2026-12" / "daily_bars.parquet"
    df = pd.read_parquet(src)
    basic = pd.concat([pd.read_parquet(p) for p in (lake / "curated" / "stock_basic").glob("*.parquet")], ignore_index=True)
    basic["ipo"] = pd.to_datetime(basic["ipo_date"], errors="coerce")
    ipo_map = basic.set_index("code")["ipo"].to_dict()
    parts = []
    for code, g in df.groupby("code", sort=True):
        x = _one_code(g)
        if code in ipo_map and pd.notna(ipo_map[code]):
            x["listing_days"] = (pd.to_datetime(x["date"]) - ipo_map[code]).dt.days
        else:
            x["listing_days"] = np.nan
        parts.append(x)
    panel = pd.concat(parts, ignore_index=True)
    # factor output
    fac_dir = lake / "factors" / "dec2026_short" / "v1"
    fac_dir.mkdir(parents=True, exist_ok=True)
    factor_cols = FACTORS + ["listing_days"]
    out_cols = ["date", "code", "tradestatus", "isST", "turn", "amount", "stage_trend5", "fwd_1d", "fwd_t1"] + factor_cols
    panel[out_cols].to_parquet(fac_dir / "factor_panel.parquet", index=False, engine="pyarrow")
    stage_dir = lake / "stages" / "dec2026_trend5" / "v1"
    stage_dir.mkdir(parents=True, exist_ok=True)
    panel[["date", "code", "stage_trend5"]].to_parquet(stage_dir / "stage_panel.parquet", index=False, engine="pyarrow")
    # IC universe: exclude suspended, require non-null next-day return
    valid = panel[(panel["tradestatus"] == 1) & (panel["volume"] > 0) if "volume" in panel.columns else (panel["tradestatus"] == 1)]
    # volume not retained above; recover from raw if needed (use amount/turn>0 as tradable proxy)
    valid = panel[(panel["tradestatus"] == 1) & (panel["amount"] > 0)].copy()
    all_ic = _ic_table(valid, factor_cols, "all")
    all_ic = all_ic.sort_values("mean_ic", key=lambda x: x.abs(), ascending=False)
    stage_tables = []
    for st in ["强势", "弱势", "震荡"]:
        t = _ic_table(valid[valid["stage_trend5"] == st], factor_cols, st)
        if len(t):
            stage_tables.append(t)
    stage_ic = pd.concat(stage_tables, ignore_index=True) if stage_tables else pd.DataFrame()
    # market context: daily cap-weighted? simple equal-weight mean return
    ctx = valid.groupby("date").agg(n=("code", "size"), mean_ret=("ret_1", "mean"), median_ret=("ret_1", "median"),
                                    adv=("amount", "mean"), up_ratio=("ret_1", lambda x: (x > 0).mean())).reset_index()
    ctx["date"] = ctx["date"].astype(str).str[:10]
    study = lake / "studies" / "dec2026_snapshot"
    study.mkdir(parents=True, exist_ok=True)
    all_ic.to_csv(study / "ic_by_factor.csv", index=False, encoding="utf-8-sig")
    stage_ic.to_csv(study / "stage_factor_ic.csv", index=False, encoding="utf-8-sig")
    ctx.to_csv(study / "market_context.csv", index=False, encoding="utf-8-sig")
    payload = {
        "generated_at": now_iso(), "month": "2026-12", "days": 15, "codes": int(panel.code.nunique()),
        "rows": int(len(panel)), "factor_count": len(factor_cols),
        "factors": factor_cols,
        "method": "每日截面Spearman IC（factor_t vs fwd_1d=close[t+1]/close[t]-1；仅tradestatus=1且amount>0）；ICIR=mean/std，t=mean/std*sqrt(n_days)；fwd_t1供T+1执行口径参考；未做行业/市值中性、未做多重检验；仅15个交易日，属描述性快照。",
        "stage_rule": "月内趋势阶段（ex ante，仅用t及之前）：强势=MA5_gap>0且ret_5>0；弱势=MA5_gap<0且ret_5<0；其余震荡；前5日不足标未定。",
        "top_factors": all_ic.head(12).to_dict(orient="records"),
        "top_by_stage": {st: stage_ic[stage_ic["label"] == st].sort_values("mean_ic", key=lambda x: x.abs(), ascending=False).head(8).to_dict(orient="records") for st in ["强势", "弱势", "震荡"]},
        "market_context": ctx.to_dict(orient="records"),
        "caveats": [
            "只有2026-12-01~12-21共15个交易日；IC/排名噪声极大，不能判定为长期'阶段强因子'。",
            "仅用12月内数据可算的短窗价量/流动性因子；未含长回看因子（60/120/200日均线、60日动量、Alpha158/101大部分、RSI14等）——这些需要补2026-12之前的历史窗口。",
            "未接PIT财务/估值，故无质量/价值/成长因子；仅当前行业快照未用于中性化。",
            "月内trend5阶段不是机构阶段模型；它只是ex-ante的月内强弱/震荡划分，且样本短。",
            "无T+1交易成本/容量/涨跌停模拟；fwd_1d为研究口径，fwd_t1为T+1执行口径参考。",
            "ST、停牌、涨跌停未剔除（仅tradestatus=1且amount>0）；未做多重检验/去重。"
        ],
    }
    write_json(study / "report.json", payload)
    print(json.dumps({"rows": len(panel), "codes": int(panel.code.nunique()), "factors": len(factor_cols), "ic_rows": len(all_ic), "stage_ic_rows": len(stage_ic)}, ensure_ascii=False))
    print(all_ic.head(10).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
