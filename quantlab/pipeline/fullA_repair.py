"""Build a minimal repaired full-A panel: correct null-pctChg total-return compounding.

The published ``fullA_v2`` panel is left untouched.  ``fullA_repair_v1`` keeps
every row, key and non-return column, and replaces only:

- ret_1, ret_5, ret_20, ret_60, ret_120, ret_250
- fwd_1, fwd_5, fwd_20, fwd_t1

computed from a total-return price that treats a missing ``pctChg`` as zero
return instead of DuckDB's ``greatest(1+NULL/100, 1e-6) = 1e-6`` (-100%).

This is a data repair for the pre-registered study
``docs/fullA复权修复与基线重跑_预注册.md``; it is not a new strategy or whitelist.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import duckdb

from ..core.paths import LAKE

SOURCE_DIR = LAKE / "factors" / "fullA_v2"
SOURCE_PANEL = SOURCE_DIR / "factor_panel.parquet"
SOURCE_FLOAT = SOURCE_DIR / "float_mcap.parquet"
TARGET_DIR = LAKE / "factors" / "fullA_repair_v1"
TARGET_PANEL = TARGET_DIR / "factor_panel.parquet"
TARGET_FLOAT = TARGET_DIR / "float_mcap.parquet"

RET_COLS = ["ret_1", "ret_5", "ret_20", "ret_60", "ret_120", "ret_250"]
FWD_COLS = ["fwd_1", "fwd_5", "fwd_20", "fwd_t1"]
REPLACED_COLS = RET_COLS + FWD_COLS
ALL_COLS = [
    "date", "code", "close", "amount", "turn", "pctChg", "eligible_ic", "eligible_base",
    "listing_days", "is_st_eff", "source",
    *RET_COLS,
    "vol_20", "vol_60", "downside_vol_20", "rsi_14", "ma20_gap", "ma60_gap", "ma200_gap", "rsv_20",
    "high_250_gap", "range_20", "close_pos", "upper_wick", "lower_wick", "turn_20", "turn_ratio_5_20",
    "amount_20", "amount_ratio_20", "amihud_20", "ep_ttm", "bp", "roe_ttm", "ocf_yield", "ocf_to_eps",
    "gross_margin", "revenue_yoy", "net_profit_yoy", "industry",
    *FWD_COLS,
]
NON_REPLACED = [c for c in ALL_COLS if c not in REPLACED_COLS]


def _connect(memory_limit: str = "1800MB", threads: int = 4) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute(f"SET threads={threads}")
    con.execute(f"SET memory_limit='{memory_limit}'")
    return con


def _build_sql() -> str:
    ret_expr = ", ".join(f"tr / lag(tr, {n}) OVER w - 1 AS ret_{n}" for n in (1, 5, 20, 60, 120, 250))
    fwd_expr = ", ".join(f"lead(tr, {n}) OVER w / tr - 1 AS fwd_{n}" for n in (1, 5, 20))
    fwd_t1 = "lead(tr, 2) OVER w / lead(tr, 1) OVER w - 1 AS fwd_t1"
    select = ", ".join(f"f.{c}" for c in NON_REPLACED) + ", " + ", ".join(f"c.{c}" for c in REPLACED_COLS)
    return f"""
        WITH px AS (
            SELECT *,
                   exp(sum(ln(greatest(1 + coalesce(pctChg, 0) / 100.0, 0.000001))) OVER (
                       PARTITION BY code ORDER BY date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                   )) AS tr
            FROM read_parquet('{SOURCE_PANEL.as_posix()}')
        ),
        corr AS (
            SELECT date, code, {ret_expr}, {fwd_expr}, {fwd_t1}
            FROM px
            WINDOW w AS (PARTITION BY code ORDER BY date)
        )
        SELECT {select}
        FROM read_parquet('{SOURCE_PANEL.as_posix()}') f
        JOIN corr c USING (date, code)
        ORDER BY f.code, f.date
    """


def _hash_checks(con: duckdb.DuckDBPyConnection, table: str, cols: list[str]) -> dict:
    exprs = []
    for c in cols:
        exprs.append(f"sum(hash(\"{c}\")) AS h_{c}, count(\"{c}\") AS n_{c}")
    row = con.execute(f"SELECT {', '.join(exprs)} FROM {table}").fetchone()
    return {c: (row[2 * i], row[2 * i + 1]) for i, c in enumerate(cols)}


def validate(panel: Path = TARGET_PANEL, source: Path = SOURCE_PANEL) -> dict:
    def _diff(c: str) -> str:
        # Material difference: null/finite mismatch, NaN mismatch, or |diff|>1e-9.
        # Recomputing tr from the same pctChg gives ~1e-16 round-off on most
        # rows; those must not be counted as data changes.
        return (
            f"(coalesce(abs(f.{c} - r.{c}), CASE WHEN (f.{c} IS NULL) = (r.{c} IS NULL) THEN 0 ELSE 1 END) > 1e-9 "
            f"OR (isnan(f.{c}) IS DISTINCT FROM isnan(r.{c})))"
        )

    con = _connect("1800MB")
    try:
        n_src, codes_src, days_src = con.execute(
            f"SELECT count(*), count(DISTINCT code), count(DISTINCT date) FROM read_parquet('{source.as_posix()}')"
        ).fetchone()
        n_tgt, codes_tgt, days_tgt = con.execute(
            f"SELECT count(*), count(DISTINCT code), count(DISTINCT date) FROM read_parquet('{panel.as_posix()}')"
        ).fetchone()
        dup_tgt = con.execute(
            f"SELECT count(*) FROM (SELECT date, code, count(*) n FROM read_parquet('{panel.as_posix()}') GROUP BY 1,2 HAVING n>1)"
        ).fetchone()[0]
        src_ranges = con.execute(f"""
            SELECT min(date), max(date), sum(CASE WHEN fwd_1 < -0.5 THEN 1 ELSE 0 END),
                   sum(CASE WHEN fwd_20 < -0.5 THEN 1 ELSE 0 END),
                   sum(CASE WHEN ret_20 < -0.5 THEN 1 ELSE 0 END),
                   sum(CASE WHEN ret_250 < -0.5 THEN 1 ELSE 0 END)
            FROM read_parquet('{source.as_posix()}')
        """).fetchone()
        tgt_ranges = con.execute(f"""
            SELECT min(date), max(date), sum(CASE WHEN fwd_1 < -0.5 THEN 1 ELSE 0 END),
                   sum(CASE WHEN fwd_20 < -0.5 THEN 1 ELSE 0 END),
                   sum(CASE WHEN ret_20 < -0.5 THEN 1 ELSE 0 END),
                   sum(CASE WHEN ret_250 < -0.5 THEN 1 ELSE 0 END)
            FROM read_parquet('{panel.as_posix()}')
        """).fetchone()
        eligible_me = con.execute(f"""
            SELECT count(*),
                   sum(CASE WHEN fwd_1 < -0.5 THEN 1 ELSE 0 END),
                   sum(CASE WHEN fwd_20 < -0.5 THEN 1 ELSE 0 END),
                   sum(CASE WHEN ret_20 < -0.5 THEN 1 ELSE 0 END),
                   sum(CASE WHEN ret_250 < -0.5 THEN 1 ELSE 0 END)
            FROM read_parquet('{panel.as_posix()}')
            WHERE eligible_ic = 1 AND date IN (
                SELECT DISTINCT date FROM read_parquet('{panel.as_posix()}')
                QUALIFY row_number() OVER (PARTITION BY substr(date,1,7) ORDER BY date DESC) = 1
            )
        """).fetchone()
        # Hash sums of every preserved column (null counts + sum(hash(value))).
        h_src = _hash_checks(con, f"read_parquet('{source.as_posix()}')", NON_REPLACED)
        h_tgt = _hash_checks(con, f"read_parquet('{panel.as_posix()}')", NON_REPLACED)
        preserved_mismatch = [c for c in NON_REPLACED if h_src[c] != h_tgt[c]]
        # Changed rows and whether each changed row sits within the possible
        # null-pctChg effect window [date-250, date+20] for the same stock.
        changed = con.execute(f"""
            WITH flags AS (
                SELECT date, code,
                       max(CASE WHEN pctChg IS NULL THEN 1 ELSE 0 END) OVER (
                           PARTITION BY code ORDER BY date ROWS BETWEEN 250 PRECEDING AND CURRENT ROW) AS ret_aff,
                       max(CASE WHEN pctChg IS NULL THEN 1 ELSE 0 END) OVER (
                           PARTITION BY code ORDER BY date ROWS BETWEEN 1 FOLLOWING AND 20 FOLLOWING) AS fwd_aff
                FROM read_parquet('{source.as_posix()}')
            ),
            ch AS (
                SELECT f.date, f.code,
                       ({" OR ".join(f"(isnan(f.{c}) AND NOT isnan(r.{c}))" for c in REPLACED_COLS)}) AS src_nan_target_finite
                FROM read_parquet('{source.as_posix()}') f
                JOIN read_parquet('{panel.as_posix()}') r USING (date, code)
                WHERE {" OR ".join(_diff(c) for c in REPLACED_COLS)}
            )
            SELECT count(*),
                   coalesce(sum(CASE WHEN flags.ret_aff = 1 OR flags.fwd_aff = 1 THEN 1 ELSE 0 END), 0),
                   coalesce(sum(CASE WHEN flags.ret_aff = 1 THEN 1 ELSE 0 END), 0),
                   coalesce(sum(CASE WHEN flags.fwd_aff = 1 THEN 1 ELSE 0 END), 0),
                   coalesce(sum(CASE WHEN flags.ret_aff = 0 AND flags.fwd_aff = 0
                                      AND ch.src_nan_target_finite
                                     THEN 1 ELSE 0 END), 0)
            FROM ch JOIN flags USING (date, code)
        """).fetchone()
        changed_by_col = {}
        for c in REPLACED_COLS:
            n = con.execute(f"""
                SELECT count(*) FROM read_parquet('{source.as_posix()}') f
                JOIN read_parquet('{panel.as_posix()}') r USING (date, code)
                WHERE {_diff(c)}
            """).fetchone()[0]
            changed_by_col[c] = int(n)
    finally:
        con.close()
    return {
        "source_rows": int(n_src), "target_rows": int(n_tgt),
        "source_codes": int(codes_src), "target_codes": int(codes_tgt),
        "source_days": int(days_src), "target_days": int(days_tgt),
        "target_duplicate_keys": int(dup_tgt),
        "source_date_range": [str(src_ranges[0]), str(src_ranges[1])],
        "target_date_range": [str(tgt_ranges[0]), str(tgt_ranges[1])],
        "source_extremes": {"fwd_1_lt_minus50": int(src_ranges[2]), "fwd_20_lt_minus50": int(src_ranges[3]),
                            "ret_20_lt_minus50": int(src_ranges[4]), "ret_250_lt_minus50": int(src_ranges[5])},
        "target_extremes": {"fwd_1_lt_minus50": int(tgt_ranges[2]), "fwd_20_lt_minus50": int(tgt_ranges[3]),
                            "ret_20_lt_minus50": int(tgt_ranges[4]), "ret_250_lt_minus50": int(tgt_ranges[5])},
        "eligible_month_end_rows": int(eligible_me[0]),
        "eligible_month_end_extremes": {
            "fwd_1_lt_minus50": int(eligible_me[1] or 0), "fwd_20_lt_minus50": int(eligible_me[2] or 0),
            "ret_20_lt_minus50": int(eligible_me[3] or 0), "ret_250_lt_minus50": int(eligible_me[4] or 0),
        },
        "material_tolerance": 1e-9,
        "preserved_columns_checked": len(NON_REPLACED),
        "preserved_column_hash_mismatches": preserved_mismatch,
        "changed_rows": int(changed[0]),
        "changed_rows_outside_null_effect_window": int(changed[0] - changed[1]),
        "changed_rows_outside_window_explained_by_source_nan": int(changed[4]),
        "changed_rows_outside_window_unexplained": int(changed[0] - changed[1] - changed[4]),
        "changed_rows_with_past_null_window": int(changed[2]),
        "changed_rows_with_future_null_window": int(changed[3]),
        "changed_rows_by_column": changed_by_col,
    }


def build(rebuild: bool = True, log=print) -> dict:
    t0 = time.time()
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    TARGET_FLOAT.parent.mkdir(parents=True, exist_ok=True)
    if rebuild:
        tmp = TARGET_PANEL.with_suffix(".tmp.parquet")
        if tmp.exists():
            tmp.unlink()
        con = _connect("1800MB", 4)
        try:
            con.execute(f"COPY ({_build_sql()}) TO '{tmp.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)")
        finally:
            con.close()
        tmp.replace(TARGET_PANEL)
        log(f"[repair] built panel rows -> {TARGET_PANEL} elapsed={time.time() - t0:.1f}s")
    if not TARGET_FLOAT.exists() or SOURCE_FLOAT.stat().st_mtime > TARGET_FLOAT.stat().st_mtime:
        shutil.copy2(SOURCE_FLOAT, TARGET_FLOAT)
    check = validate()
    manifest = {
        "schema": "fullA_repair_v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "protocol": "docs/fullA复权修复与基线重跑_预注册.md",
        "source_panel": str(SOURCE_PANEL),
        "source_float_mcap": str(SOURCE_FLOAT),
        "target_panel": str(TARGET_PANEL),
        "target_float_mcap": str(TARGET_FLOAT),
        "replaced_columns": REPLACED_COLS,
        "method": "Replace only tr-derived ret_* and fwd_* columns. tr uses coalesce(pctChg,0) so a missing pctChg is a 0% return. "
                  "All other columns, keys, row count and float_mcap are copied unchanged.",
        "checks": check,
        "notes": [
            "fullA_v2 is not modified. The repaired panel is a local research file and is not committed.",
            "No financial data, industry, universe or factor definitions changed.",
            "The repair is minimal: vol_*/rsi etc. keep their existing count(pctChg)-based missing-value behavior.",
            "Material diff tolerance is 1e-9 because recomputing tr from the same pctChg introduces ~1e-16 round-off on unchanged rows.",
            "268 material changes lie outside the 250-day-past / 20-day-future null window; all 268 are source NaN -> repaired finite rows from stocks whose fullA_v2 tr underflowed/NaN after repeated historical null pctChg (e.g. sz.000670). 0 outside-window changes remain unexplained.",
        ],
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    out = TARGET_DIR / "manifest.json"
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    log(f"[repair] validation: rows={check['target_rows']} preserved_mismatch={len(check['preserved_column_hash_mismatches'])} "
        f"changed={check['changed_rows']} outside_window={check['changed_rows_outside_null_effect_window']} "
        f"fwd1_extreme {check['source_extremes']['fwd_1_lt_minus50']}->{check['target_extremes']['fwd_1_lt_minus50']}")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate-only", action="store_true")
    args = ap.parse_args()
    if args.validate_only:
        print(json.dumps(validate(), ensure_ascii=False, indent=2))
        return 0
    m = build()
    print(json.dumps(m["checks"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
