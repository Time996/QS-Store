from __future__ import annotations

import math
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Iterable

from .utils import now_iso


SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS instruments (
    symbol TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    asset_type TEXT NOT NULL,
    exchange TEXT,
    sector TEXT,
    source TEXT,
    updated_at TEXT
);

CREATE TABLE IF NOT EXISTS prices_daily (
    symbol TEXT NOT NULL,
    date TEXT NOT NULL,
    open REAL, high REAL, low REAL, close REAL,
    volume REAL, amount REAL, turnover_rate REAL, pct_chg REAL,
    adj_type TEXT NOT NULL DEFAULT 'qfq',
    source TEXT,
    updated_at TEXT,
    PRIMARY KEY (symbol, date)
);

CREATE TABLE IF NOT EXISTS index_daily (
    index_code TEXT NOT NULL,
    date TEXT NOT NULL,
    open REAL, high REAL, low REAL, close REAL,
    volume REAL, amount REAL,
    source TEXT,
    updated_at TEXT,
    PRIMARY KEY (index_code, date)
);

CREATE TABLE IF NOT EXISTS fundamentals (
    symbol TEXT NOT NULL,
    report_date TEXT NOT NULL,
    notice_date TEXT NOT NULL,
    revenue_cum REAL,
    net_profit_cum REAL,
    roe_weighted REAL,
    rev_yoy REAL,
    profit_yoy REAL,
    gross_margin REAL,
    eps REAL,
    bps REAL,
    ocf_cum REAL,
    debt_ratio REAL,
    dividend_yield REAL,
    industry TEXT,
    source TEXT,
    updated_at TEXT,
    PRIMARY KEY (symbol, report_date)
);

CREATE TABLE IF NOT EXISTS valuations (
    symbol TEXT NOT NULL,
    date TEXT NOT NULL,
    pe_ttm REAL,
    pb REAL,
    ps_ttm REAL,
    total_market_cap REAL,
    source TEXT,
    updated_at TEXT,
    PRIMARY KEY (symbol, date)
);

CREATE TABLE IF NOT EXISTS etf_shares (
    symbol TEXT NOT NULL,
    date TEXT NOT NULL,
    shares REAL NOT NULL,
    source TEXT,
    updated_at TEXT,
    PRIMARY KEY (symbol, date)
);

CREATE TABLE IF NOT EXISTS sync_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_at TEXT NOT NULL,
    dataset TEXT NOT NULL,
    symbol TEXT,
    status TEXT NOT NULL,
    rows INTEGER NOT NULL DEFAULT 0,
    message TEXT
);

CREATE TABLE IF NOT EXISTS sync_meta (
    key TEXT PRIMARY KEY,
    value TEXT
);

CREATE INDEX IF NOT EXISTS idx_prices_date ON prices_daily(date);
CREATE INDEX IF NOT EXISTS idx_index_date ON index_daily(date);
CREATE INDEX IF NOT EXISTS idx_valuations_date ON valuations(date);
CREATE INDEX IF NOT EXISTS idx_shares_date ON etf_shares(date);
CREATE INDEX IF NOT EXISTS idx_sync_run_at ON sync_log(run_at);
"""


TABLE_COLUMNS: dict[str, list[str]] = {
    "instruments": [
        "symbol", "name", "asset_type", "exchange", "sector", "source", "updated_at",
    ],
    "prices_daily": [
        "symbol", "date", "open", "high", "low", "close", "volume", "amount",
        "turnover_rate", "pct_chg", "adj_type", "source", "updated_at",
    ],
    "index_daily": [
        "index_code", "date", "open", "high", "low", "close", "volume", "amount",
        "source", "updated_at",
    ],
    "fundamentals": [
        "symbol", "report_date", "notice_date", "revenue_cum", "net_profit_cum",
        "roe_weighted", "rev_yoy", "profit_yoy", "gross_margin", "eps", "bps",
        "ocf_cum", "debt_ratio", "dividend_yield", "industry", "source", "updated_at",
    ],
    "valuations": [
        "symbol", "date", "pe_ttm", "pb", "ps_ttm", "total_market_cap",
        "source", "updated_at",
    ],
    "etf_shares": ["symbol", "date", "shares", "source", "updated_at"],
    "sync_log": ["run_at", "dataset", "symbol", "status", "rows", "message"],
    "sync_meta": ["key", "value"],
}


def connect(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(db_path: str | Path) -> None:
    with closing(connect(db_path)) as conn:
        conn.executescript(SCHEMA)
        columns = {
            row[1] for row in conn.execute("PRAGMA table_info(prices_daily)").fetchall()
        }
        if "pct_chg" not in columns:
            conn.execute("ALTER TABLE prices_daily ADD COLUMN pct_chg REAL")
        conn.commit()


def _clean_value(value: Any) -> Any:
    if value is None:
        return None
    try:
        if isinstance(value, float) and math.isnan(value):
            return None
    except TypeError:
        pass
    # numpy scalars / NaT
    try:
        import pandas as pd
        import numpy as np
        if isinstance(value, np.generic):
            value = value.item()
        if value is pd.NaT or (not isinstance(value, (list, tuple, dict)) and pd.isna(value)):
            return None
    except (TypeError, ValueError, ImportError):
        pass
    return value


def upsert_rows(conn: sqlite3.Connection, table: str, rows: Iterable[dict[str, Any]]) -> int:
    cols = TABLE_COLUMNS[table]
    sql = (
        f"INSERT OR REPLACE INTO {table} ({', '.join(cols)}) "
        f"VALUES ({', '.join(['?'] * len(cols))})"
    )
    payload = [tuple(_clean_value(row.get(c)) for c in cols) for row in rows]
    if payload:
        conn.executemany(sql, payload)
    return len(payload)


def log_sync(
    conn: sqlite3.Connection,
    *,
    run_at: str,
    dataset: str,
    symbol: str | None,
    status: str,
    rows: int = 0,
    message: str = "",
) -> None:
    conn.execute(
        "INSERT INTO sync_log(run_at, dataset, symbol, status, rows, message) VALUES (?,?,?,?,?,?)",
        (run_at, dataset, symbol, status, int(rows), message[:1000]),
    )


def set_meta(conn: sqlite3.Connection, key: str, value: Any) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO sync_meta(key, value) VALUES (?, ?)",
        (key, str(value)),
    )


def get_meta(conn: sqlite3.Connection, key: str, default: Any = None) -> Any:
    row = conn.execute("SELECT value FROM sync_meta WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else default


def table_counts(conn: sqlite3.Connection) -> dict[str, int]:
    tables = [
        "instruments", "prices_daily", "index_daily", "fundamentals",
        "valuations", "etf_shares", "sync_log",
    ]
    return {
        table: int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        for table in tables
    }
