"""Absolute-bottom market triggers: do still-absolute conditions (not ranks) work?

Exploratory: HS300 2019-2026; drawdown from high, RSI, below MA200, near 250d low,
full-A breadth, valuation percentile, volume/panic, limit-down count.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import duckdb

from .config import load_settings
from .utils import now_iso, write_json


def main() -> int:
    s = load_settings(); repo = Path(s["paths"].root); lake = repo / "data_lake"
    out = lake / "studies" / "bottom_triggers_v1"; out.mkdir(parents=True, exist_ok=True)
    # fullA_v2 is the PIT/TTM-fixed panel; fullA_v1 is archived as TTM-invalid.
    panel = lake / "factors" / "fullA_v2" / "factor_panel.parquet"
    con = duckdb.connect(); con.execute("SET threads=8")
    agg = con.execute(f"""
        SELECT date,
          avg(CASE WHEN eligible_ic=1 THEN CASE WHEN ma20_gap>0 THEN 1.0 ELSE 0 END END) / nullif(avg(CASE WHEN eligible_ic=1 THEN 1.0 END),0) AS breadth20,
          avg(CASE WHEN eligible_ic=1 THEN CASE WHEN ma60_gap>0 THEN 1.0 ELSE 0 END END) / nullif(avg(CASE WHEN eligible_ic=1 THEN 1.0 END),0) AS breadth60,
          avg(CASE WHEN eligible_ic=1 THEN bp END) AS med_bp,
          avg(CASE WHEN eligible_ic=1 THEN ep_ttm END) AS med_ep,
          sum(CASE WHEN eligible_ic=1 THEN amount ELSE 0 END) AS total_amount,
          sum(CASE WHEN eligible_ic=1 AND pctChg>=9.5 THEN 1 ELSE 0 END) AS n_limitup,
          sum(CASE WHEN eligible_ic=1 AND pctChg<=-9.5 THEN 1 ELSE 0 END) AS n_limitdown,
          avg(CASE WHEN eligible_ic=1 THEN pctChg END) AS mean_ret
        FROM read_parquet('{panel.as_posix()}') GROUP BY date ORDER BY date
    """).df()
    c = sqlite3.connect(str(repo / "data" / "quant.db"))
    idx = pd.read_sql_query("SELECT date, high, low, close FROM index_daily WHERE index_code='000300' ORDER BY date", c); c.close()
    idx["date"] = idx["date"].astype(str)
    d = idx.merge(agg, on="date", how="left").set_index("date")
    for col in ["high", "low", "close"]: d[col] = pd.to_numeric(d[col], errors="coerce")
    d["ret1"] = d.close.pct_change()
    d["dd252"] = d.close / d.high.rolling(252).max() - 1
    d["dd750"] = d.close / d.high.rolling(750).max() - 1
    d["ma60"] = d.close.rolling(60).mean(); d["ma200"] = d.close.rolling(200).mean()
    d["below200"] = d.close / d.ma200 - 1
    d["low250_gap"] = d.close / d.low.rolling(250).min() - 1
    delta = d.close.diff(); up = delta.clip(lower=0).rolling(14).mean(); dn = (-delta.clip(upper=0)).rolling(14).mean()
    d["rsi14"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    d["ep_pct"] = d.med_ep.rolling(750, min_periods=120).rank(pct=True)
    d["bp_pct"] = d.med_bp.rolling(750, min_periods=120).rank(pct=True)
    d["amt_pct"] = d.total_amount.rolling(750, min_periods=120).rank(pct=True)
    d["amt_z"] = (d.total_amount - d.total_amount.rolling(120).mean()) / d.total_amount.rolling(120).std()
    d["down3"] = (d.ret1 < 0) & (d.ret1.shift(1) < 0) & (d.ret1.shift(2) < 0)
    d["fwd20"] = d.close.shift(-21) / d.close.shift(-1) - 1
    d["fwd60"] = d.close.shift(-61) / d.close.shift(-1) - 1
    # conditions
    C = {
        "dd252<=-15%": d.dd252 <= -0.15,
        "dd252<=-20%": d.dd252 <= -0.20,
        "dd750<=-30%": d.dd750 <= -0.30,
        "RSI14<=30": d.rsi14 <= 30,
        "RSI14<=25": d.rsi14 <= 25,
        "breadth20<=20%": d.breadth20 <= 0.20,
        "breadth20<=15%": d.breadth20 <= 0.15,
        "below200<=-10%": d.below200 <= -0.10,
        "near250low(<=2%)": d.low250_gap <= 0.02,
        "EP_pct>=80%": d.ep_pct >= 0.80,
        "BP_pct>=80%": d.bp_pct >= 0.80,
        "amount_z>=1": d.amt_z >= 1.0,
        "limitdown>=50": d.n_limitdown >= 50,
        "down3": d.down3.fillna(False),
        "dd20 & RSI<=30": (d.dd252 <= -0.20) & (d.rsi14 <= 30),
        "dd20 & breadth<=20%": (d.dd252 <= -0.20) & (d.breadth20 <= 0.20),
        "dd20 & EP>=80%": (d.dd252 <= -0.20) & (d.ep_pct >= 0.80),
        "dd20 & (RSI<=30|breadth<=20%)": (d.dd252 <= -0.20) & ((d.rsi14 <= 30) | (d.breadth20 <= 0.20)),
        "near250low & breadth<=20%": (d.low250_gap <= 0.02) & (d.breadth20 <= 0.20),
        "dd20 & breadth20 & vol": (d.dd252 <= -0.20) & (d.breadth20 <= 0.20) & (d.amt_z >= 0.5),
    }
    rows = []
    for name, cond in C.items():
        cond = cond.fillna(False).astype(bool)
        f20 = d.loc[cond, "fwd20"].dropna(); f60 = d.loc[cond, "fwd60"].dropna()
        # episodes: first trigger date after >=10 non-trigger days
        dates_tr = [d.index[i] for i in np.where(cond.values)[0]]
        eps = []
        for x in dates_tr:
            if not eps or (pd.Timestamp(x) - pd.Timestamp(eps[-1][-1])).days > 10:
                eps.append([x])
            else:
                eps[-1].append(x)
        rows.append({"condition": name, "n_days": int(cond.sum()), "n_episodes": len(eps), "episode_dates": "|".join(e[0] for e in eps),
                     "mean_fwd20": round(float(f20.mean()), 4) if len(f20) else None, "median_fwd20": round(float(f20.median()), 4) if len(f20) else None,
                     "win20": round(float((f20 > 0).mean()), 2) if len(f20) else None,
                     "mean_fwd60": round(float(f60.mean()), 4) if len(f60) else None, "win60": round(float((f60 > 0).mean()), 2) if len(f60) else None})
    res = pd.DataFrame(rows); res.to_csv(out / "bottom_trigger_stats.csv", index=False, encoding="utf-8-sig")
    base20 = d.fwd20.dropna(); base60 = d.fwd60.dropna()
    print(f"baseline fwd20 mean={base20.mean():.4f} median={base20.median():.4f} win={(base20>0).mean():.2f}; fwd60 mean={base60.mean():.4f} win={(base60>0).mean():.2f}")
    print(res.sort_values("mean_fwd20", ascending=False).to_string(index=False))
    # save daily table for inspection
    d[["close", "dd252", "dd750", "rsi14", "below200", "low250_gap", "breadth20", "breadth60", "ep_pct", "bp_pct", "amt_pct", "amt_z", "n_limitdown", "n_limitup", "fwd20", "fwd60"]].to_csv(out / "daily_conditions.csv", encoding="utf-8-sig")
    write_json(out / "report.json", {"generated_at": now_iso(), "market": "000300", "note": "Absolute-bottom triggers, HS300 2019-2026, exploratory; overlapping daily triggers; small number of independent episodes; no costs; forward returns t+1 close -> t+21/t+61 close.", "baseline": {"fwd20_mean": float(base20.mean()), "fwd20_win": float((base20 > 0).mean()), "fwd60_mean": float(base60.mean()), "fwd60_win": float((base60 > 0).mean())}, "rows": res.to_dict("records")})
    print("saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
