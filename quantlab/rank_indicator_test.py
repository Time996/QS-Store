"""Evaluate expanded rank indicators: monthly cross-sectional RankIC vs T+1 20d label.

All-A eligible, plus a non-microcap subset (amount_20 above 30th percentile).
This is a research IC screen, not a portfolio backtest.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .config import load_settings
from .utils import now_iso, write_json


BASE = ["ret_1", "ret_5", "ret_20", "ret_60", "ret_120", "ret_250", "vol_20", "vol_60", "range_20",
        "ma20_gap", "ma60_gap", "ma200_gap", "high_250_gap", "rsi_14", "amihud_20", "turn_20",
        "amount_20", "bp", "ep_ttm", "roe_ttm", "gross_margin", "revenue_yoy", "net_profit_yoy", "ocf_to_eps"]
NEW = ["mom_12_1", "mom_6_1", "trend_align", "breakout_20", "sign_mom_60", "max_ret_20", "dd60",
       "gap_open_20", "intraday_strength_20", "amplitude_20", "limit_up_20", "turn_trend",
       "rev_accel", "profit_accel", "roe_change", "net_margin", "vol_ratio", "ind_mom_60", "ind_breadth"]


def main() -> int:
    s = load_settings(); repo = Path(s["paths"].root); lake = repo / "data_lake"
    panel = lake / "factors" / "fullA_v1" / "factor_panel.parquet"
    bars = lake / "curated" / "daily_bars.parquet"
    t0 = time.time()
    con = duckdb.connect(); con.execute("SET threads=8"); con.execute("SET memory_limit='10GB'")
    dates = [str(x[0]) for x in con.execute(f"SELECT DISTINCT date FROM read_parquet('{panel}') ORDER BY date").fetchall()]
    me = pd.Series(dates, index=pd.to_datetime(dates)).groupby(pd.to_datetime(dates).to_period("M")).max().tolist()
    sig = [d for d in me if "2019-12-01" <= d <= "2026-10-31"]
    con.register("sigdf", pd.DataFrame({"date": sig}))
    con.execute(f"CREATE OR REPLACE VIEW d AS SELECT date, code, open, high, low, close, preclose, volume, amount, turn, pctChg FROM read_parquet('{bars.as_posix()}')")
    # IMPORTANT: rolling windows must see ALL trading days, then filter to month-end dates.
    con.execute("""
        CREATE OR REPLACE TEMP TABLE dm AS
        SELECT * FROM (
          SELECT date, code,
            avg(CASE WHEN pctChg>0 THEN 1.0 ELSE 0 END) OVER w60 AS sign_mom_60,
            max(pctChg) OVER w20 AS max_ret_20,
            close / nullif(max(high) OVER w20, 0) - 1 AS breakout_20,
            avg(open/nullif(preclose,0)-1) OVER w20 AS gap_open_20,
            avg((close-open)/nullif(high-low,0)) OVER w20 AS intraday_strength_20,
            avg((high-low)/nullif(preclose,0)) OVER w20 AS amplitude_20,
            avg(CASE WHEN pctChg>=9.5 THEN 1.0 ELSE 0 END) OVER w20 AS limit_up_20,
            close / nullif(max(close) OVER w60,0) - 1 AS dd60,
            (avg(turn) OVER w20 - avg(turn) OVER w60) / nullif(stddev_samp(turn) OVER w60,0) AS turn_trend
          FROM d
          WINDOW w20 AS (PARTITION BY code ORDER BY date ROWS BETWEEN 19 PRECEDING AND CURRENT ROW),
                 w60 AS (PARTITION BY code ORDER BY date ROWS BETWEEN 59 PRECEDING AND CURRENT ROW)
        ) WHERE date IN (SELECT date FROM sigdf)
    """)
    # T+1 20d label: from t+1 close to t+21 close = rows 2..21 following
    con.execute("""
        CREATE OR REPLACE TEMP TABLE lab AS
        SELECT * FROM (
          SELECT date, code,
            exp(sum(ln(greatest(1+pctChg/100.0,0.000001))) OVER (PARTITION BY code ORDER BY date ROWS BETWEEN 2 FOLLOWING AND 21 FOLLOWING)) - 1 AS label20,
            count(*) OVER (PARTITION BY code ORDER BY date ROWS BETWEEN 2 FOLLOWING AND 21 FOLLOWING) AS nfwd
          FROM d
        ) WHERE date IN (SELECT date FROM sigdf)
    """)
    # panel month-end snapshot
    cols = ["date", "code", "eligible_ic", "industry", "close", "amount_20", "turn_20",
            "ret_1", "ret_5", "ret_20", "ret_60", "ret_120", "ret_250", "vol_20", "vol_60", "range_20",
            "ma20_gap", "ma60_gap", "ma200_gap", "high_250_gap", "rsi_14", "amihud_20",
            "bp", "ep_ttm", "roe_ttm", "gross_margin", "revenue_yoy", "net_profit_yoy", "ocf_to_eps"]
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE snap AS
        SELECT s.*, m.sign_mom_60, m.max_ret_20, m.breakout_20, m.gap_open_20, m.intraday_strength_20,
               m.amplitude_20, m.limit_up_20, m.dd60, m.turn_trend,
               l.label20, l.nfwd
        FROM (SELECT {', '.join('p.'+c for c in cols)} FROM read_parquet('{panel.as_posix()}') p JOIN sigdf USING(date) WHERE p.eligible_ic=1) s
        JOIN dm m ON m.date=s.date AND m.code=s.code
        JOIN lab l ON l.date=s.date AND l.code=s.code
        WHERE l.nfwd=20
    """)
    df = con.execute("SELECT * FROM snap").df()
    print(f"[rank] snapshot rows={len(df):,} dates={df.date.nunique()} elapsed={time.time()-t0:.0f}s", flush=True)
    # derived candidates
    df["mom_12_1"] = df["ret_250"] - df["ret_20"]
    df["mom_6_1"] = df["ret_120"] - df["ret_20"]
    df["trend_align"] = (df["ma20_gap"] > 0).astype(float) + (df["ma60_gap"] > 0).astype(float) + (df["ma200_gap"] > 0).astype(float)
    df["vol_ratio"] = df["vol_20"] / df["vol_60"]
    # PIT acceleration / margin
    f = pd.read_parquet(lake / "curated" / "fundamentals_pit.parquet")
    f["report_date"] = pd.to_datetime(f["report_date"]); f["effective_date"] = pd.to_datetime(f["effective_date"])
    f = f.sort_values(["code6", "report_date"]).reset_index(drop=True)
    g = f.groupby("code6", sort=False)
    f["rev_accel"] = f["revenue_yoy"] - g["revenue_yoy"].shift(1)
    f["profit_accel"] = f["net_profit_yoy"] - g["net_profit_yoy"].shift(1)
    f["roe_change"] = f["roe"] - g["roe"].shift(4)
    f["net_margin"] = f["net_profit"] / f["revenue"].replace(0, np.nan)
    f["effective_date"] = f["effective_date"].dt.strftime("%Y-%m-%d"); f["report_date"] = f["report_date"].dt.strftime("%Y-%m-%d")
    con.register("ff", f[["code6", "effective_date", "report_date", "rev_accel", "profit_accel", "roe_change", "net_margin"]])
    con.execute("""
        CREATE OR REPLACE TEMP TABLE pitm AS
        SELECT date, code6, rev_accel, profit_accel, roe_change, net_margin FROM (
          SELECT s.date, f.code6, f.rev_accel, f.profit_accel, f.roe_change, f.net_margin,
                 row_number() OVER (PARTITION BY s.date, f.code6 ORDER BY f.effective_date DESC, f.report_date DESC) rn
          FROM sigdf s JOIN ff f ON f.effective_date <= s.date
        ) WHERE rn=1
    """)
    pit = con.execute("SELECT * FROM pitm").df(); pit["code6"] = pit["code6"].astype(str).str.zfill(6)
    df["code6"] = df["code"].str[-6:]
    df = df.merge(pit, on=["date", "code6"], how="left")
    # industry aggregates
    ind = df.groupby(["date", "industry"], as_index=False).agg(ind_mom_60=("ret_60", "mean"), ind_breadth=("ma20_gap", lambda x: float((x > 0).mean())))
    df = df.merge(ind, on=["date", "industry"], how="left")
    # size bucket / industry neutralization helper
    def ic_table(sub: pd.DataFrame, label: str) -> pd.DataFrame:
        rows = []
        for c in BASE + NEW:
            if c not in sub.columns: continue
            ics = []; ics_n = []
            for d, g_ in sub.groupby("date"):
                x = g_[c].astype(float); y = g_["label20"].astype(float)
                m = x.notna() & y.notna()
                if m.sum() < 100: continue
                xr = x[m].rank(pct=True); yr = y[m].rank(pct=True)
                ics.append(float(xr.corr(yr)))
                # industry + amount_20 quintile neutralized
                ind_ = g_.loc[m, "industry"].fillna("未分类").astype(str)
                size_q = pd.qcut(g_.loc[m, "amount_20"], 5, labels=False, duplicates="drop")
                xn = xr - xr.groupby(ind_).transform("mean"); xn = xn - xn.groupby(size_q).transform("mean")
                ics_n.append(float(xn.corr(yr)))
            if not ics: continue
            a = pd.Series(ics); an = pd.Series(ics_n)
            rows.append({"indicator": c, "n_days": len(a), "mean_ic": a.mean(), "icir": a.mean() / a.std(),
                         "t_stat": a.mean() / a.std() * np.sqrt(len(a)), "pos_rate": (a > 0).mean(),
                         "mean_ic_neutral": an.mean(), "t_neutral": an.mean() / an.std() * np.sqrt(len(an)),
                         "ic_2024_2026": a[-35:].mean() if len(a) >= 35 else np.nan})
        out = pd.DataFrame(rows); out["abs_ic"] = out.mean_ic.abs(); return out.sort_values("abs_ic", ascending=False)
    # All-A
    allres = ic_table(df, "all")
    # non-microcap: exclude bottom 30% amount_20 within date
    df["amt_rank"] = df.groupby("date")["amount_20"].rank(pct=True)
    nm = df[df.amt_rank > 0.30].copy()
    nmres = ic_table(nm, "nonmicro")
    outdir = lake / "studies" / "rank_indicator_screen_v1"; outdir.mkdir(parents=True, exist_ok=True)
    allres.to_csv(outdir / "ic_allA.csv", index=False, encoding="utf-8-sig")
    nmres.to_csv(outdir / "ic_nonmicro.csv", index=False, encoding="utf-8-sig")
    df.to_parquet(outdir / "snapshot_monthly.parquet", index=False)
    print("\n[ALL-A top 15]"); print(allres.head(15)[["indicator", "mean_ic", "t_stat", "icir", "mean_ic_neutral", "t_neutral", "ic_2024_2026"]].round(4).to_string(index=False))
    print("\n[NON-MICRO top 15]"); print(nmres.head(15)[["indicator", "mean_ic", "t_stat", "icir", "mean_ic_neutral", "t_neutral", "ic_2024_2026"]].round(4).to_string(index=False))
    write_json(outdir / "report.json", {"generated_at": now_iso(), "label": "T+1 20d return: close[t+1]->close[t+21], rows 2..21 following; all-A eligible; monthly month-end signals 2019-12~2026-10", "n_days": int(df.date.nunique()), "rows": int(len(df)), "all_ranked": allres.to_dict("records"), "nonmicro_ranked": nmres.to_dict("records")})
    print("saved", outdir, "elapsed", round(time.time() - t0, 0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
