from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from ..utils import now_iso


def read_local_etf_shares(local_db: str | Path, codes: list[str]) -> list[dict[str, Any]]:
    path = Path(local_db)
    if not path.exists() or not codes:
        return []
    stamp = now_iso()
    placeholders = ",".join("?" for _ in codes)
    with closing(sqlite3.connect(path)) as conn:
        rows = conn.execute(
            f"SELECT code, date, shares FROM etf_shares WHERE code IN ({placeholders})",
            tuple(codes),
        ).fetchall()
    return [
        {
            "symbol": str(code).zfill(6),
            "date": str(day),
            "shares": float(shares),
            "source": "local_etf_research",
            "updated_at": stamp,
        }
        for code, day, shares in rows
        if shares is not None
    ]


def read_local_etf_prices(local_db: str | Path, codes: list[str]) -> list[dict[str, Any]]:
    """Offline fallback for ETF prices. Uses close-only bars with adj_type=unadjusted."""
    path = Path(local_db)
    if not path.exists() or not codes:
        return []
    stamp = now_iso()
    placeholders = ",".join("?" for _ in codes)
    with closing(sqlite3.connect(path)) as conn:
        rows = conn.execute(
            "SELECT code, date, close, volume_lots, turnover_cny_100m, change_pct "
            f"FROM etf_daily WHERE code IN ({placeholders}) ORDER BY date",
            tuple(codes),
        ).fetchall()
    out: list[dict[str, Any]] = []
    for code, day, close, volume_lots, turnover_cny_100m, _change in rows:
        if close is None:
            continue
        out.append(
            {
                "symbol": str(code).zfill(6),
                "date": str(day),
                "open": float(close),
                "high": float(close),
                "low": float(close),
                "close": float(close),
                "volume": float(volume_lots) if volume_lots is not None else None,
                "amount": (
                    float(turnover_cny_100m) * 1e8
                    if turnover_cny_100m is not None
                    else None
                ),
                "turnover_rate": None,
                "adj_type": "unadjusted",
                "source": "local_etf_research",
                "updated_at": stamp,
            }
        )
    return out
