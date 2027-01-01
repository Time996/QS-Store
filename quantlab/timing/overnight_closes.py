"""Bounded Nasdaq daily price input. Use each completed US session at most once."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import END, REPORT, ROOT

ETFS = ("SPY", "QQQ", "SMH", "FXI", "KWEB", "XLI", "XME")
NAMES = (*ETFS, "GLW", "LITE", "TEL", "APH", "NVDA", "AVGO", "TSLA", "FCX")
FROM, THROUGH = "2017-01-03", "2026-12-09"
HASH = "9db82e8a94792a7b55defd9b7bfc0a5abdb2b8b0d744faf6c44325186a494786"
FOLDER = ROOT / "nasdaq"


def parse(data, symbol):
    item = json.loads(data)["data"]
    if item["symbol"] != symbol:
        raise ValueError("Wrong underlying")
    table = pd.DataFrame(item["tradesTable"]["rows"])
    if not len(table) or int(item["totalRecords"]) != len(table):
        raise ValueError("Incomplete US response")
    index = pd.DatetimeIndex(pd.to_datetime(table.date, format="%m/%d/%Y"))
    close = table.close.astype(str).str.replace(r"[$,]", "", regex=True).astype(float).to_numpy()
    if (not index.is_unique or index.hasnans or (index.dayofweek >= 5).any()
            or not np.isfinite(close).all() or (close <= 0).any()
            or index.min() < pd.Timestamp(FROM) or index.max() > pd.Timestamp(THROUGH)):
        raise ValueError("Invalid US calendar or price")
    return pd.Series(close, index=index, name=symbol).sort_index()


def fingerprint(prices):
    text = prices.sort_index(axis=1).rename_axis("date").to_csv(float_format="%.8f", lineterminator="\n")
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def load(folder=FOLDER, *, download=False):
    """Read a local snapshot. Optional fetch never replaces files or relaxes the pinned digest."""
    if download:
        import requests
        folder.mkdir(parents=True, exist_ok=True)
    parts = []
    for symbol in NAMES:
        path = folder / (symbol + "_nasdaq.json")
        if download and not path.exists():
            group = "etf" if symbol in ETFS else "stocks"
            reply = requests.get(f"https://api.nasdaq.com/api/quote/{symbol}/historical",
                                 params=dict(assetclass=group, fromdate=FROM, todate=THROUGH, limit=5000),
                                 timeout=40)
            reply.raise_for_status()
            parse(reply.content, symbol)
            with path.open("xb") as f:
                f.write(reply.content)
        parts.append(parse(path.read_bytes(), symbol))
    x = pd.concat(parts, axis=1)
    if (x.shape != (2498, len(NAMES)) or x.isna().any().any() or fingerprint(x) != HASH):
        raise ValueError("Changed US prices or incomplete common sessions. Review the new vintage independently.")
    return x


def observed_at(dates):
    """Conservative 16:00 ET on half-days too. UTC instants take account of DST."""
    return (dates + pd.Timedelta(hours=16)).tz_localize("America/New_York").tz_convert("UTC")


def align(prices, dates):
    """Log price changes strictly between two successive Shanghai 10:00 decisions.

    No US close -> NaN, not a repeat of Friday's move. A mainland holiday can
    contribute multiple US closes. A partial first interval never becomes a signal.
    """
    for d in (dates, prices.index):
        if (not len(d) or not d.is_unique or not d.is_monotonic_increasing or d.hasnans or
                d.tz is not None or not d.normalize().equals(d)):
            raise ValueError("Expected sorted, unique local session dates")
    if (not prices.columns.is_unique or not np.isfinite(prices.to_numpy()).all() or
            (prices <= 0).any().any() or prices.index[-1].date() >= END or dates[-1].date() > END):
        raise ValueError("Invalid close or research cutoff")
    clocks = (dates + pd.Timedelta(hours=10)).tz_localize("Asia/Shanghai").tz_convert("UTC")
    closes = observed_at(prices.index)
    at = closes.searchsorted(clocks, side="left") - 1
    # Do not clip negative indices to the end of the matrix.
    px = pd.DataFrame(prices.to_numpy()[at.clip(min=0)], index=dates, columns=prices.columns)
    px.loc[at < 0] = np.nan
    n = pd.Series(at, index=dates).diff()
    n.loc[np.r_[True, at[:-1] < 0]] = np.nan
    move = np.log(px).diff().where(n.gt(0), axis=0)
    if len(move) and ((n > 0).to_numpy() != move.notna().all(axis=1).to_numpy()).any():
        raise ArithmeticError("Unexplained gap in overnight observations")
    return move, n.rename("us_count")


def audit(prices, dates):
    move, count = align(prices, dates)
    if not count.notna().any():
        raise ValueError("No common interval")
    used = count.dropna()
    rows = []
    for year, part in used.groupby(used.index.year):
        rows.append(dict(year=year, first=part.index[0], last=part.index[-1], cn_sessions=len(part),
                         us_sessions=int(part.sum()), no_close=int(part.eq(0).sum()),
                         one_close=int(part.eq(1).sum()), multiple=int(part.gt(1).sum()),
                         max_count=int(part.max()), complete=int(move.loc[part.index].notna().all(axis=1).sum())))
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--folder", type=Path, default=FOLDER)
    p.add_argument("--report", type=Path, default=REPORT)
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    prices = load(args.folder, download=args.download)
    dates = pd.read_parquet(args.root / "style.parquet", columns=["market"]).index
    coverage = audit(prices, dates)
    args.report.mkdir(parents=True, exist_ok=True)
    coverage.to_csv(args.report / "overnight_coverage.csv", index=False)
    print(coverage.to_string(index=False))


if __name__ == "__main__":
    main()
