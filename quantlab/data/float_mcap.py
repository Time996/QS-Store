"""Derive historical free-float market cap from volume / turnover.

turn is daily turnover rate in percent; float_shares ≈ volume / (turn/100);
float_mcap = close * float_shares. This is a data-derived proxy (Baostock/Sina
turn may be approximate); use with a data-quality gate.
"""
from __future__ import annotations

import json
from pathlib import Path

import duckdb

from ..core.paths import LAKE


def main() -> int:
    panel = (LAKE / "factors" / "fullA_v2" / "factor_panel.parquet").as_posix()
    bars = (LAKE / "curated" / "daily_bars.parquet").as_posix()
    out = LAKE / "factors" / "fullA_v2" / "float_mcap.parquet"
    c = duckdb.connect(); c.execute("SET threads=8")
    c.execute(f"""
        COPY (
          SELECT f.date, f.code,
                 CASE WHEN b.turn > 0 AND b.volume > 0 AND f.close > 0
                      THEN b.volume / (b.turn / 100.0) END AS float_shares,
                 CASE WHEN b.turn > 0 AND b.volume > 0 AND f.close > 0
                      THEN f.close * b.volume / (b.turn / 100.0) END AS float_mcap,
                 CASE WHEN b.turn > 0 AND b.volume > 0 AND f.close > 0
                      THEN ln(f.close * b.volume / (b.turn / 100.0)) END AS log_float_mcap,
                 b.turn AS daily_turn, b.volume, f.close
          FROM read_parquet('{panel}') f JOIN read_parquet('{bars}') b ON f.date=b.date AND f.code=b.code
          WHERE f.eligible_ic=1
        ) TO '{out.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)
    n = c.execute(f"SELECT count(*), avg(turn), avg(volume), avg(close) FROM read_parquet('{bars}')").fetchone()
    cov = c.execute(f"SELECT count(*), count(float_mcap), approx_quantile(float_mcap, 0.5) FROM read_parquet('{out.as_posix()}')").fetchone()
    c.close()
    out.with_suffix(".manifest.json").write_text(json.dumps({"schema": "float_mcap_v1", "rows": cov[0], "nonnull": cov[1], "median_mcap": cov[2],
                                                               "formula": "volume/(turn/100)*close; turn in percent", "source": "daily_bars + fullA_v2", "notes": ["proxy; verify turn definition/coverage", "eligible_ic=1"]}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", out, "rows", cov[0], "nonnull", cov[1], "median_mcap", cov[2], "bars_avg", n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
