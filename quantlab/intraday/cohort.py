"""Point-in-time control names for detailed retention. Selection never uses minute coverage."""

from pathlib import Path
import argparse
import json

import duckdb
import numpy as np
import pandas as pd

from . import CORE, END, ROOT

VINTAGES = (2013, 2016, 2019, 2022, 2024, 2025, 2026)


def select(panel, year, k=6):
    start, end = pd.Timestamp(year - 1, 1, 1), pd.Timestamp(year, 1, 1)
    frame = panel[(panel.date >= start) & (panel.date < end)].copy()
    frame = frame.sort_values(["stock_code", "date"])
    if frame.duplicated(["stock_code", "date"]).any():
        raise ValueError("Duplicate daily key")
    frame["vol"] = np.log(frame.close * frame.factor).groupby(frame.stock_code).diff()
    stats = frame.groupby("stock_code").agg(days=("date", "size"), last=("date", "max"),
        st=("is_st", "last"), liquidity=("amount", "median"), size=("circ_mv", "median"), risk=("vol", "std"))
    good = (stats.days >= 160) & (stats["last"] >= end - pd.Timedelta(days=14)) & stats.st.eq(0)
    sample = stats.loc[good, ["liquidity", "size", "risk"]]
    pct = sample.loc[(sample > 0).all(axis=1)].rank(pct=True)
    if CORE[0] not in pct.index:
        raise ValueError(f"No reference history for {year}")
    distance = (pct - pct.loc[CORE[0]]).pow(2).sum(axis=1)
    picked = distance.drop(list(CORE), errors="ignore").sort_index().sort_values(kind="stable").head(k)
    if len(picked) != k:
        raise ValueError("Too few eligible peers")
    return picked.index.tolist()


def cohorts(path: Path):
    with duckdb.connect(config={"threads": 2}) as db:
        db.read_parquet(str(path)).create_view("panel")
        return {str(year): select(db.execute("""
            select stock_code,date,close,factor,is_st,amount,circ_mv from panel
            where year(date)=? and date<=? and left(stock_code,1) in ('0','3','6')
            """, [year-1, END]).df(), year) for year in VINTAGES}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=ROOT.parent/"expanded/panel.parquet")
    parser.add_argument("--output", type=Path, default=ROOT/"cohort.json")
    args = parser.parse_args()
    groups = cohorts(args.panel)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(groups, indent=2)+"\n", encoding="utf8")
    print(groups)
