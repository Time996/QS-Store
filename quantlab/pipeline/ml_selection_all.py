"""All-factor training-only selection and v6-constrained ML study (ML v3).

Implements the pre-registered protocol in
``docs/全因子导入与选强_预注册.md``: screen all 691 full-A monthly candidate
factors inside each annual fold, select up to 30 by training-only rank IC with
greedy correlation dedup, add the fixed log-float-mcap rank, then fit the exact
v1/v2 models, portfolio construction, costs and v6 engine.

Feature selection never sees test dates: it uses only matured rows from the
trailing 24 training months, with exact per-stock label maturity checked before
the selection date.  The universe is the top-250 float-mcap cross-section; only
those keys are joined to the local extension panels to keep memory small.

RESEARCH ONLY — not a whitelist, not production, no clean future OOS.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from ..core.paths import REPORTS
from ..evaluation.metrics import deflated_sharpe_ratio
from .all_factor_import import (
    ALPHA101_NAMES,
    ALPHA360_NAMES,
    DERIVED6_NAMES,
    EXT2_DIR,
    user_feature_names,
)
from .composite_enhance_v4 import FACTORS, PANEL, _block_bootstrap_p, _load_monthly
from .factor_ext import (
    ALPHA158_NAMES,
    ANN_FEATURES,
    ALPHA_PATH as EXT1_ALPHA158_PATH,
    ANN_PATH as EXT1_ANN_PATH,
    EXT_DIR as EXT1_DIR,
)
from .ml_selection import (
    FOLDS,
    GBDT_PARAMS,
    MLP_PARAMS,
    MODELS,
    PROFILES,
    RIDGE_ALPHA,
    SEEDS,
    TRAIN_START,
    _concentration,
    _summary_ic,
    _v6_check,
    backtest_selections,
    fold_design,
    label_end_dates,
    mature_targets,
    monthly_ic,
    rank01,
    select_top_universe,
    selections_from_predictions,
    selections_from_v6_csv,
    stock_label_end_dates,
)
from .ml_selection_ext import fit_models, predict_models

SCHEMA = "ml_selection_all_study_v1"
PROTOCOL = "docs/全因子导入与选强_预注册.md"
OUT_JSON = REPORTS / "ml_selection_all_study.json"
OUT_PREDICTIONS = REPORTS / "ml_selection_all_predictions.csv"
OUT_PICKS = REPORTS / "ml_selection_all_picks.csv"
OUT_TRADES = REPORTS / "ml_selection_all_trades.csv"
OUT_IC = REPORTS / "ml_selection_all_monthly_ic.csv"

CANDIDATE_POOL_SIZE = 691
SOURCE_COUNTS = {
    "fullA_v2": 32,
    "alpha158": 158,
    "announcement": 6,
    "alpha360": 360,
    "user_alpha": 107,
    "alpha101": 22,
    "derived6": 6,
}
TRAIN_WINDOW = 24
MAX_SELECTED = 30
FALLBACK_MIN = 10
CORR_THRESHOLD = 0.85
COVERAGE_MIN = 0.80
MIN_VALID_PAIRS = 100
FIXED_FEATURE = "log_float_mcap"
STUDY_END = "2026-11-30"

TRIALS_NEW = len(MODELS) * len(PROFILES)  # 8
PRIOR_DSR_TRIALS = 86  # v6 70 + v1 8 + v2 8
DSR_CONSERVATIVE = PRIOR_DSR_TRIALS + TRIALS_NEW  # 94
ML_STRATEGY_KEYS = tuple(f"{m}_{p}" for m in MODELS for p in PROFILES)
META_COLUMNS = ["date", "code", "fwd_20", "industry", "float_mcap", "eligible_ic"]

EXT2_ALPHA360_PATH = EXT2_DIR / "alpha360_monthly.parquet"
EXT2_USER_ALPHA_PATH = EXT2_DIR / "user_alpha_monthly.parquet"
EXT2_ALPHA101_PATH = EXT2_DIR / "alpha101_monthly.parquet"
EXT2_DERIVED6_PATH = EXT2_DIR / "derived6_monthly.parquet"


# ---------------------------------------------------------------------------
# Candidate pool
# ---------------------------------------------------------------------------


def _assemble_candidate_pool(
    *,
    existing: list[str],
    alpha158: list[str],
    announcement: list[str],
    alpha360: list[str],
    user_alpha: list[str],
    alpha101: list[str],
    derived6: list[str],
) -> list[str]:
    """Assemble and validate the exact 691-factor pre-registered candidate pool."""
    sources = {
        "fullA_v2": list(existing),
        "alpha158": list(alpha158),
        "announcement": list(announcement),
        "alpha360": list(alpha360),
        "user_alpha": list(user_alpha),
        "alpha101": list(alpha101),
        "derived6": list(derived6),
    }
    for name, names in sources.items():
        if len(names) != SOURCE_COUNTS[name]:
            raise ValueError(f"expected {SOURCE_COUNTS[name]} {name} factors, got {len(names)}")
    names = [name for values in sources.values() for name in values]
    if len(names) != CANDIDATE_POOL_SIZE:
        raise ValueError(f"expected {CANDIDATE_POOL_SIZE} candidate factors, got {len(names)}")
    duplicates = sorted(name for name, count in Counter(names).items() if count > 1)
    if duplicates:
        raise ValueError(f"duplicate candidate factor names: {duplicates[:10]}")
    if FIXED_FEATURE in names:
        raise ValueError(f"{FIXED_FEATURE} is fixed and must not be in the candidate pool")
    clashes = sorted(set(names) & set(META_COLUMNS))
    if clashes:
        raise ValueError(f"candidate factor names clash with metadata columns: {clashes[:10]}")
    return names


@lru_cache(maxsize=1)
def _candidate_pool_cached() -> tuple[str, ...]:
    return tuple(
        _assemble_candidate_pool(
            existing=list(FACTORS),
            alpha158=list(ALPHA158_NAMES),
            announcement=list(ANN_FEATURES),
            alpha360=list(ALPHA360_NAMES),
            user_alpha=list(user_feature_names()),
            alpha101=list(ALPHA101_NAMES),
            derived6=list(DERIVED6_NAMES),
        )
    )


def candidate_pool() -> list[str]:
    """The 691 unique pre-registered factors, in source order."""
    return list(_candidate_pool_cached())


def model_features(selected: list[str]) -> list[str]:
    """Selected factors plus the fixed log-float-mcap rank (at most 31)."""
    selected = list(selected)
    if len(selected) > MAX_SELECTED:
        raise ValueError(f"at most {MAX_SELECTED} selected factors, got {len(selected)}")
    if len(set(selected)) != len(selected):
        raise ValueError("duplicate selected factors")
    if FIXED_FEATURE in selected:
        raise ValueError(f"{FIXED_FEATURE} is fixed and must not be selected as a factor")
    return selected + [FIXED_FEATURE]


# ---------------------------------------------------------------------------
# Memory-light top-250 factor loading
# ---------------------------------------------------------------------------


def _require_numeric(frame: pd.DataFrame, columns: list[str], label: str) -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"{label}: missing columns: {missing[:10]}")
    bad = [c for c in columns if not pd.api.types.is_numeric_dtype(frame[c])]
    if bad:
        raise ValueError(f"{label}: non-numeric columns: {bad[:10]}")


def _connect_duck() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET threads=4")
    con.execute("SET memory_limit='2GB'")
    con.execute("SET preserve_insertion_order=false")
    return con


def _factor_source_specs() -> list[tuple[str, Path, list[str]]]:
    # Merge the 360-column Alpha360 block last to limit copy churn.
    return [
        ("alpha158", EXT1_ALPHA158_PATH, list(ALPHA158_NAMES)),
        ("announcement", EXT1_ANN_PATH, list(ANN_FEATURES)),
        ("user_alpha", EXT2_USER_ALPHA_PATH, list(user_feature_names())),
        ("alpha101", EXT2_ALPHA101_PATH, list(ALPHA101_NAMES)),
        ("derived6", EXT2_DERIVED6_PATH, list(DERIVED6_NAMES)),
        ("alpha360", EXT2_ALPHA360_PATH, list(ALPHA360_NAMES)),
    ]


def _top250_base(d: pd.DataFrame) -> pd.DataFrame:
    """Top-250 eligible rows for the pre-registered study window."""
    required = META_COLUMNS + list(FACTORS)
    missing = [c for c in required if c not in d.columns]
    if missing:
        raise ValueError(f"fullA_v2 panel missing columns: {missing[:10]}")
    x = d[(d["date"] >= TRAIN_START) & (d["date"] <= STUDY_END)].copy()
    base = select_top_universe(x)[required].copy()
    if base.empty:
        raise ValueError("top-250 base is empty for the study window")
    base["date"] = base["date"].astype(str)
    base["code"] = base["code"].astype(str)
    if base.duplicated(["date", "code"]).any():
        raise ValueError("top-250 base has duplicate (date, code) keys")
    if int(base.groupby("date").size().max()) > 250:
        raise ValueError("top-250 base has more than 250 rows on a date")
    _require_numeric(base, list(FACTORS) + ["fwd_20", "float_mcap"], "fullA_v2 base")
    return base


def _read_factor_part(
    con: duckdb.DuckDBPyConnection,
    keys: pd.DataFrame,
    path: Path,
    columns: list[str],
    label: str,
) -> pd.DataFrame:
    """Join one local factor panel to the top-250 keys and validate the result."""
    if not path.exists():
        raise FileNotFoundError(f"{label} factor panel not found: {path}")
    select = ", ".join(f'f."{c}"' for c in columns)
    part = con.execute(
        f"""
        SELECT k.date AS date, k.code AS code, {select}
        FROM keys k
        LEFT JOIN read_parquet('{path.as_posix()}') f
          ON f.date = k.date AND f.code = k.code
        """
    ).df()
    if len(part) != len(keys):
        raise ValueError(
            f"{label}: expected {len(keys)} top250 rows, got {len(part)}; "
            "source likely has duplicate (date, code) keys"
        )
    if part.duplicated(["date", "code"]).any():
        raise ValueError(f"{label}: duplicate (date, code) keys after join")
    part["date"] = part["date"].astype(str)
    part["code"] = part["code"].astype(str)
    populated = int(part[columns].notna().any(axis=1).sum())
    print(f"[ml-all] loaded {label}: rows={len(part)} populated={populated} cols={len(columns)}", flush=True)
    if populated == 0:
        raise ValueError(f"{label}: no populated factor values on top-250 keys; source panel may be empty or incomplete")
    if populated < len(part) // 2:
        print(f"[ml-all] WARNING {label}: only {populated}/{len(part)} top250 rows populated", flush=True)
    return part


def prepare_universe(d: pd.DataFrame) -> pd.DataFrame:
    """Top-250 raw rows with all 691 factors, loaded for those keys only.

    The base comes from fullA_v2; each extension parquet is joined with DuckDB
    against the registered (date, code) key table.  Row counts, duplicate keys
    and numeric dtypes are validated before any model or selection work.
    """
    base = _top250_base(d)
    keys = base[["date", "code"]].copy()
    con = _connect_duck()
    try:
        con.register("keys", keys)
        for label, path, columns in _factor_source_specs():
            part = _read_factor_part(con, keys, path, columns, label)
            _require_numeric(part, columns, f"{label} factors")
            before = len(base)
            base = base.merge(part, on=["date", "code"], how="left", validate="one_to_one")
            if len(base) != before:
                raise ValueError(f"{label}: merge changed top-250 row count from {before} to {len(base)}")
    finally:
        con.close()
    pool = candidate_pool()
    _require_numeric(base, pool, "candidate pool")
    if base.duplicated(["date", "code"]).any():
        raise ValueError("prepared universe has duplicate (date, code) keys")
    lm = np.log(pd.to_numeric(base["float_mcap"], errors="coerce"))
    if not np.isfinite(lm).all():
        raise ValueError("top-250 float_mcap must be finite and positive")
    base["log_float_mcap"] = lm
    return base


def factor_source_populated_rows(raw: pd.DataFrame) -> dict[str, int]:
    """Top-250 rows with at least one populated value per factor source."""
    out = {"fullA_v2": int(raw[list(FACTORS)].notna().any(axis=1).sum())}
    for label, _path, columns in _factor_source_specs():
        out[label] = int(raw[columns].notna().any(axis=1).sum())
    return out


# ---------------------------------------------------------------------------
# Training-only factor selection
# ---------------------------------------------------------------------------


def monthly_rank_ic(
    w: pd.DataFrame,
    factors: list[str],
    min_pairs: int = MIN_VALID_PAIRS,
) -> dict[str, dict]:
    """Monthly rank IC and coverage on the supplied matured top-250 rows.

    Coverage is the fraction of finite factor values across all supplied rows.
    A month enters the mean IC only if it has at least ``min_pairs`` rows where
    both factor and fwd_20 are finite (and both ranks vary).
    """
    if "fwd_20" not in w.columns:
        raise ValueError("selection frame must contain fwd_20")
    w = w.reset_index(drop=True)
    y_all = pd.to_numeric(w["fwd_20"], errors="coerce").to_numpy(dtype=float)
    dates = w["date"].astype(str).to_numpy()
    month_dates = sorted(pd.unique(dates).tolist())
    month_positions = [np.flatnonzero(dates == dt) for dt in month_dates]
    stats: dict[str, dict] = {}
    for f in factors:
        x_all = pd.to_numeric(w[f], errors="coerce").to_numpy(dtype=float)
        finite = np.isfinite(x_all)
        coverage = float(finite.mean()) if len(x_all) else 0.0
        ics: list[float] = []
        for idx in month_positions:
            xm, ym = x_all[idx], y_all[idx]
            ok = np.isfinite(xm) & np.isfinite(ym)
            if int(ok.sum()) < min_pairs:
                continue
            xv, yv = pd.Series(xm[ok]), pd.Series(ym[ok])
            if xv.nunique() < 2 or yv.nunique() < 2:
                continue
            ic = float(xv.rank(pct=True).corr(yv.rank(pct=True)))
            if np.isfinite(ic):
                ics.append(ic)
        stats[f] = {
            "mean_ic": float(np.mean(ics)) if ics else None,
            "coverage": coverage,
            "n_months": len(ics),
            "n_finite": int(finite.sum()),
            "n_rows": int(len(x_all)),
        }
    return stats


def _sort_by_ic(factors: list[str], stats: dict[str, dict]) -> list[str]:
    return sorted(
        factors,
        key=lambda f: (-abs(float(stats[f]["mean_ic"])), -float(stats[f]["coverage"]), f),
    )


def rank_eligible(stats: dict[str, dict], coverage_min: float = COVERAGE_MIN) -> list[str]:
    """Eligible factors sorted by (-|mean IC|, -coverage, name)."""
    eligible = [
        f
        for f, s in stats.items()
        if s.get("mean_ic") is not None and float(s.get("coverage", 0.0)) >= coverage_min
    ]
    return _sort_by_ic(eligible, stats)


def average_abs_rank_corr(w: pd.DataFrame, factors: list[str]) -> pd.DataFrame:
    """Average absolute cross-sectional rank correlation over months.

    Each month's factor ranks are pct ranks of the raw top-250 cross-section
    with missing values filled by 0.5 (the model feature fill value).  Pearson
    correlation is computed between rank vectors, made absolute, and averaged
    across months.  Months where either rank vector is constant are undefined
    for that pair and skipped; a pair with no defined month gets 0.
    """
    n = len(factors)
    if n == 0:
        return pd.DataFrame()
    acc = np.zeros((n, n), dtype=float)
    cnt = np.zeros((n, n), dtype=float)
    for _dt, g in w.groupby("date", sort=True):
        if len(g) < 2:
            continue
        vals = g[factors].apply(pd.to_numeric, errors="coerce")
        r = vals.rank(axis=0, pct=True, method="average").fillna(0.5).to_numpy(dtype=float)
        mean = r.mean(axis=0)
        sd = r.std(axis=0, ddof=1)
        ok = sd > 0
        z = np.zeros_like(r)
        z[:, ok] = (r[:, ok] - mean[ok]) / sd[ok]
        corr = np.abs(z.T @ z / (len(r) - 1))
        valid = ok[:, None] & ok[None, :]
        acc += np.where(valid, corr, 0.0)
        cnt += valid
    avg = np.divide(acc, cnt, out=np.zeros_like(acc), where=cnt > 0)
    return pd.DataFrame(avg, index=factors, columns=factors)


def greedy_dedup(
    eligible: list[str],
    corr: pd.DataFrame,
    max_selected: int = MAX_SELECTED,
    corr_threshold: float = CORR_THRESHOLD,
) -> tuple[list[str], dict[str, float]]:
    """Greedy |IC| order selection; skip if mean |corr| with selected > threshold."""
    selected: list[str] = []
    skipped: dict[str, float] = {}
    for f in eligible:
        if len(selected) >= max_selected:
            break
        if selected:
            score = float(np.mean([float(corr.loc[f, s]) for s in selected]))
            if score > corr_threshold:
                skipped[f] = score
                continue
        selected.append(f)
    return selected, skipped


def _apply_fallback(
    selected: list[str],
    eligible: list[str],
    stats: dict[str, dict],
    factors: list[str],
    fallback_min: int,
) -> tuple[list[str], list[str], int]:
    """Top up to ``fallback_min`` ignoring correlation, then relax coverage."""
    if len(selected) >= fallback_min:
        return list(selected), [], 0
    out = list(selected)
    chosen = set(out)
    added: list[str] = []
    for f in eligible:
        if len(out) >= fallback_min:
            break
        if f in chosen:
            continue
        out.append(f)
        chosen.add(f)
        added.append(f)
    relaxed_added = 0
    if len(out) < fallback_min:
        rest = _sort_by_ic([f for f in factors if stats[f]["mean_ic"] is not None and f not in chosen], stats)
        for f in rest:
            if len(out) >= fallback_min:
                break
            out.append(f)
            chosen.add(f)
            added.append(f)
            relaxed_added += 1
    return out, added, relaxed_added


def select_features(
    train_labeled: pd.DataFrame,
    window: list[str],
    factors: list[str] | None = None,
    max_selected: int = MAX_SELECTED,
    fallback_min: int = FALLBACK_MIN,
    corr_threshold: float = CORR_THRESHOLD,
    coverage_min: float = COVERAGE_MIN,
    min_pairs: int = MIN_VALID_PAIRS,
) -> tuple[list[str], dict]:
    """Select factors on matured rows of the supplied training window only.

    ``window`` must be the trailing 24 matured training months for study folds;
    ``training_slice`` enforces that.  The fixed log_float_mcap feature is
    appended later by ``model_features`` and is never part of the screen.
    """
    factors = candidate_pool() if factors is None else list(factors)
    if not factors:
        raise ValueError("empty candidate factor list")
    if len(set(factors)) != len(factors):
        raise ValueError("duplicate candidate factor names")
    if fallback_min > max_selected:
        raise ValueError("fallback_min must not exceed max_selected")
    window = [str(x) for x in window]
    if not window:
        raise ValueError("empty selection window")
    w = train_labeled[train_labeled["date"].astype(str).isin(set(window))].copy()
    if w.empty:
        raise ValueError("no matured training rows in the selection window")
    _require_numeric(w, factors + ["fwd_20"], "selection window")

    stats = monthly_rank_ic(w, factors, min_pairs=min_pairs)
    eligible = rank_eligible(stats, coverage_min=coverage_min)
    corr = average_abs_rank_corr(w, factors)
    primary, skipped = greedy_dedup(
        eligible, corr, max_selected=max_selected, corr_threshold=corr_threshold
    )
    selected, fallback_factors, relaxed_added = _apply_fallback(
        primary, eligible, stats, factors, fallback_min
    )
    triggered = len(primary) < fallback_min
    selected_stats = {
        f: {
            "mean_ic": None if stats[f]["mean_ic"] is None else round(float(stats[f]["mean_ic"]), 6),
            "coverage": round(float(stats[f]["coverage"]), 4),
            "n_months": int(stats[f]["n_months"]),
        }
        for f in selected
    }
    screen = {
        "window": [window[0], window[-1]],
        "window_months": len(window),
        "n_rows": int(len(w)),
        "n_candidates": len(factors),
        "n_eligible": len(eligible),
        "n_selected": len(selected),
        "selected": selected,
        "fallback": triggered,
        "fallback_added": len(fallback_factors),
        "coverage_relaxed_added": relaxed_added,
        "fallback_factors": fallback_factors,
        "n_dedup_skipped": len(skipped),
        "skipped_dedup": {f: round(float(v), 4) for f, v in skipped.items()},
        "eligible_order": eligible,
        "factor_stats": stats,
        "selected_factor_stats": selected_stats,
        "max_selected": max_selected,
        "fallback_min": fallback_min,
        "corr_threshold": corr_threshold,
        "coverage_min": coverage_min,
        "min_valid_pairs": min_pairs,
        "missing_rank_fill": 0.5,
        "dedup_rule": "skip if mean |Pearson corr of monthly pct-rank vectors| with selected > threshold; "
                      "missing ranks filled with 0.5; constant-rank months skipped per pair",
    }
    return selected, screen


def training_slice(
    raw: pd.DataFrame,
    fold: dict,
    exact_end: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Matured training rows and trailing 24-month window for one annual fold.

    Exact per-stock label end dates and ``mature_targets`` follow v1/v2: a
    stock enters only after its 20th next trading-day row is complete and
    strictly before the fold's selection date.
    """
    train_base = raw[raw["date"].isin(fold["train_dates"])].copy()
    if exact_end is None:
        exact_end = stock_label_end_dates(train_base[["date", "code"]])
    train_labeled = mature_targets(train_base, exact_end, fold["selection_date"])
    if train_labeled.empty:
        raise ValueError(f"no matured training rows for {fold.get('fold_year')}")
    window = [str(d) for d in fold["train_dates"][-TRAIN_WINDOW:]]
    if len(window) < TRAIN_WINDOW:
        raise ValueError(f"not enough training months for {fold.get('fold_year')}")
    return train_labeled, window


def select_for_fold(
    raw: pd.DataFrame,
    fold: dict,
    exact_end: pd.DataFrame | None = None,
    factors: list[str] | None = None,
) -> tuple[list[str], dict]:
    """Build the fold's training slice and run selection (test data never read)."""
    train_labeled, window = training_slice(raw, fold, exact_end=exact_end)
    return select_features(train_labeled, window, factors=factors)


# ---------------------------------------------------------------------------
# Model preprocessing and fold run
# ---------------------------------------------------------------------------


def _rank_model_features(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """v2-style per-date feature ranking.

    Selected factors are winsorized at the 1-99% cross-sectional quantiles and
    pct-ranked with missing -> 0.5.  The fixed log-float-mcap rank is pct-ranked
    without winsorization, exactly as in v2's ``prepare_universe``.
    """
    _require_numeric(frame, features, "model features")
    parts = []
    for _dt, g in frame.groupby("date", sort=True):
        out = g[["date", "code"]].copy()
        for f in features:
            v = pd.to_numeric(g[f], errors="coerce")
            if f != FIXED_FEATURE:
                finite = v[np.isfinite(v)]
                if len(finite):
                    lo, hi = finite.quantile(0.01), finite.quantile(0.99)
                    v = v.clip(lo, hi)
            out[f] = rank01(v).fillna(0.5)
        parts.append(out)
    if not parts:
        return pd.DataFrame(columns=["date", "code", *features])
    return pd.concat(parts, ignore_index=True)


def _model_frames(
    raw: pd.DataFrame,
    fold: dict,
    train_labeled: pd.DataFrame,
    selected: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Build train/test model frames using per-date ranks of the top-250 pool."""
    features = model_features(selected)
    needed = list(dict.fromkeys([*fold["train_dates"], *fold["test_dates"]]))
    base = raw[raw["date"].isin(needed)].copy()
    _require_numeric(base, features, "model features")
    ranked = _rank_model_features(base, features)
    feat_cols = ["date", "code", *features]
    train = train_labeled[["date", "code", "_target", "fwd_20", "industry", "float_mcap"]].merge(
        ranked[feat_cols], on=["date", "code"], how="left", validate="one_to_one"
    )
    train = train.dropna(subset=["_target"])
    if train.empty:
        raise ValueError(f"no training rows for {fold.get('fold_year')}")
    _require_numeric(train, features, "train model features")
    if train[features].isna().any().any():
        raise ValueError("missing ranked model features in training frame")
    test = base[base["date"].isin(fold["test_dates"])][
        ["date", "code", "fwd_20", "industry", "float_mcap"]
    ].merge(ranked[feat_cols], on=["date", "code"], how="left", validate="one_to_one")
    _require_numeric(test, features, "test model features")
    if test[features].isna().any().any():
        raise ValueError("missing ranked model features in test frame")
    return train, test, features


def run_fold(
    raw: pd.DataFrame,
    fold: dict,
    exact_end: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Select on training data only, fit the v1/v2 models, predict 12 months."""
    t0 = time.time()
    train_labeled, window = training_slice(raw, fold, exact_end=exact_end)
    selected, screen = select_features(train_labeled, window)
    train, test, features = _model_frames(raw, fold, train_labeled, selected)
    del train_labeled
    models = fit_models(train, features)
    preds = []
    for dt in fold["test_dates"]:
        g = test[test["date"] == dt].copy()
        if g.empty:
            raise ValueError(f"no test rows for {dt}")
        scores = predict_models(models, g, features)
        out = g[["date", "code", "fwd_20", "industry", "float_mcap"]].copy()
        out["fold_year"] = fold["fold_year"]
        for name, vals in scores.items():
            out[name] = vals
        preds.append(out)
    pred = pd.concat(preds, ignore_index=True)
    screen = {
        **screen,
        "n_train": int(len(train)),
        "train_first": str(train["date"].min()),
        "train_last": str(train["date"].max()),
        "n_features": len(features),
        "model_features": features,
    }
    print(
        f"[ml-all] fold {fold['fold_year']} train={len(train)} features={len(features)} "
        f"selected={screen['n_selected']} eligible={screen['n_eligible']} "
        f"fallback={screen['fallback']} elapsed={time.time() - t0:.1f}s",
        flush=True,
    )
    return pred, screen


# ---------------------------------------------------------------------------
# Reporting and output
# ---------------------------------------------------------------------------


def _dsr_versions(net: np.ndarray) -> dict:
    out = {}
    for label, n in (("n_trials_8", TRIALS_NEW), ("n_trials_94", DSR_CONSERVATIVE)):
        try:
            r = deflated_sharpe_ratio(net, n_trials=n)
            value = r.get("dsr", np.nan)
            out[label] = round(float(value), 3) if np.isfinite(value) else None
        except Exception:
            out[label] = None
    return out


def _strategy_summary(
    selections: pd.DataFrame,
    d: pd.DataFrame,
    me: list[str],
) -> tuple[pd.DataFrame, dict]:
    """Same trade/cost/return summary as v1/v2, with v3 DSR trial keys."""
    frame, base = backtest_selections(d, me, selections)
    out = dict(base)
    out["dsr"] = _dsr_versions(frame["net"].to_numpy())
    out["concentration"] = _concentration(selections, d)
    last = selections.sort_values("signal_date").iloc[-1]
    last_sig = str(last.signal_date)
    ind_map = d[d["date"] == last_sig].set_index("code")["industry"].to_dict()
    out["top_holdings_last"] = [
        {"code": c, "industry": ind_map.get(c), "weight": round(float(w), 4)}
        for c, w in sorted(dict(last.weights).items(), key=lambda kv: -kv[1])[:10]
    ]
    out["last_signal_date"] = last_sig
    return frame, out


def write_picks(sel_map: dict[str, pd.DataFrame], path: Path = OUT_PICKS) -> None:
    rows = []
    for key, s in sel_map.items():
        for r in s.itertuples():
            rows.append(
                {
                    "strategy": key,
                    "signal_date": str(r.signal_date),
                    "picks": "|".join(r.picks),
                    "weights": json.dumps(r.weights, ensure_ascii=False),
                    "n_picks": len(r.picks),
                }
            )
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def selection_frequency(fold_details: list[dict]) -> dict:
    """How often each factor was selected across annual folds."""
    counts: dict[str, int] = {}
    folds: dict[str, list[str]] = {}
    for fd in fold_details:
        year = str(fd.get("fold_year"))
        for f in fd.get("selected_factors", []):
            counts[f] = counts.get(f, 0) + 1
            folds.setdefault(f, []).append(year)
    ordered = sorted(counts, key=lambda f: (-counts[f], f))
    return {
        "n_folds": len(fold_details),
        "n_unique_selected": len(ordered),
        "counts": {f: counts[f] for f in ordered},
        "folds_selected": {f: folds[f] for f in ordered},
    }


def _prior_headline(path: Path) -> dict:
    """Compact v1/v2 headline results for the v3 report comparison."""
    path = path.resolve()
    try:
        source = path.relative_to(REPORTS.parent.resolve()).as_posix()
    except ValueError:
        source = path.as_posix()
    if not path.exists():
        return {"source": source, "available": False}
    d = json.loads(path.read_text(encoding="utf-8"))
    inst = d.get("instrument", {}) or {}
    strategies = d.get("strategies", {}) or {}
    keep = [f"v6_{p}" for p in PROFILES] + list(ML_STRATEGY_KEYS)
    picked = {}
    for key in keep:
        if key not in strategies:
            continue
        s = strategies[key]
        picked[key] = {
            "all": s.get("all"),
            "yearly": s.get("yearly"),
            "mdd_monthly_path": s.get("mdd_monthly_path"),
            "dsr": s.get("dsr"),
        }
    return {
        "source": source,
        "available": True,
        "schema": d.get("schema"),
        "protocol": d.get("protocol"),
        "primary": inst.get("primary"),
        "trial_count": inst.get("trial_count"),
        "prior_dsr_trials": inst.get("prior_dsr_trials"),
        "v6_trials_previously_disclosed": inst.get("v6_trials_previously_disclosed"),
        "strategies": picked,
        "comparisons": d.get("comparisons", {}),
    }


def _instrument_summary() -> dict:
    return {
        "status": "research only; historical annual extrapolation; not clean OOS; not production",
        "trial_count": TRIALS_NEW,
        "prior_dsr_trials": PRIOR_DSR_TRIALS,
        "dsr_trials": {
            "new_ml": TRIALS_NEW,
            "conservative_prior_plus_new": DSR_CONSERVATIVE,
        },
        "primary": "fusion_high",
        "candidate_pool_size": CANDIDATE_POOL_SIZE,
        "feature_rule": (
            "all 691 pre-registered factors screened per annual fold on trailing 24 matured "
            "top250 training months: coverage>=80%, mean rank IC, sort by |IC|, greedy dedup "
            "with mean |cross-sectional rank correlation|>0.85 (missing rank=0.5), max 30, "
            "fallback to 10; selected factors + log_float_mcap (max 31); same models as v1/v2"
        ),
        "max_selected": MAX_SELECTED,
        "fallback_min": FALLBACK_MIN,
        "corr_threshold": CORR_THRESHOLD,
        "coverage_min": COVERAGE_MIN,
        "window_months": TRAIN_WINDOW,
        "min_valid_pairs": MIN_VALID_PAIRS,
        "fixed_feature": FIXED_FEATURE,
        "max_features": MAX_SELECTED + 1,
        "models": list(MODELS),
        "profiles": {k: dict(v) for k, v in PROFILES.items()},
        "folds": list(FOLDS),
        "seeds": list(SEEDS),
        "factor_sources": dict(SOURCE_COUNTS),
        "hyperparameters": {
            "ridge_alpha": RIDGE_ALPHA,
            "gbdt": dict(GBDT_PARAMS),
            "mlp": {**MLP_PARAMS, "hidden_layer_sizes": list(MLP_PARAMS["hidden_layer_sizes"])},
        },
    }


def main() -> int:
    t0 = time.time()
    d, me, _ind, _breadth, _fwd_panel = _load_monthly()
    label_end = label_end_dates()
    raw = prepare_universe(d)
    source_populated = factor_source_populated_rows(raw)
    print(
        f"[ml-all] universe rows={len(raw)} dates={raw['date'].nunique()} "
        f"range={raw['date'].min()}..{raw['date'].max()} source_populated={source_populated} "
        f"elapsed={time.time() - t0:.1f}s",
        flush=True,
    )

    v6_sel = selections_from_v6_csv(REPORTS / "composite_enhance_v6_selections.csv")
    v6_frames, v6_baselines = {}, {}
    for profile in ("high", "balanced"):
        frame, summary = _strategy_summary(v6_sel[profile], d, me)
        v6_frames[profile] = frame
        v6_baselines[f"v6_{profile}"] = summary
    check = _v6_check(REPORTS / "composite_enhance_v6.json", v6_baselines)

    pred_parts, ic_parts, sel_parts, fold_details = [], [], {}, []
    for year in FOLDS:
        fold = fold_design(me, year, label_end)
        pred, screen = run_fold(raw, fold)
        pred_parts.append(pred)
        ic_parts.append(monthly_ic(pred))
        for model in MODELS:
            q = pred[pred["date"].isin(fold["portfolio_signals"])]
            for profile in PROFILES:
                key = f"{model}_{profile}"
                sel_parts.setdefault(key, []).append(selections_from_predictions(q, d, model, profile))
        fold_details.append(
            {
                "fold_year": year,
                "selection_date": fold["selection_date"],
                "train_months": len(fold["train_dates"]),
                "train_first": fold["train_dates"][0],
                "train_last": fold["train_dates"][-1],
                "test_first": fold["test_dates"][0],
                "test_last": fold["test_dates"][-1],
                "selected_factors": list(screen["selected"]),
                "n_eligible": int(screen["n_eligible"]),
                "n_selected": int(screen["n_selected"]),
                "fallback": bool(screen["fallback"]),
                "fallback_added": int(screen["fallback_added"]),
                "coverage_relaxed_added": int(screen["coverage_relaxed_added"]),
                "n_features": int(screen["n_features"]),
                "window": screen["window"],
                "window_months": int(screen["window_months"]),
                "n_train": int(screen["n_train"]),
                "n_dedup_skipped": int(screen["n_dedup_skipped"]),
                "selected_factor_stats": screen["selected_factor_stats"],
            }
        )

    predictions = pd.concat(pred_parts, ignore_index=True)
    ic = pd.concat(ic_parts, ignore_index=True)
    sel_map = {
        k: pd.concat(v, ignore_index=True).sort_values("signal_date").reset_index(drop=True)
        for k, v in sel_parts.items()
    }
    predictions.to_csv(OUT_PREDICTIONS, index=False, encoding="utf-8-sig")
    ic.to_csv(OUT_IC, index=False, encoding="utf-8-sig")
    write_picks(sel_map)

    strategies, frames, comparisons = {}, {}, {}
    for key, s in sel_map.items():
        frame, summary = _strategy_summary(s, d, me)
        frames[key] = frame
        strategies[key] = summary
    for key in sel_map:
        _, profile = key.split("_", 1)
        m_key = f"v6_{profile}"
        a = frames[key][["signal_date", "return_year", "net", "pool", "hs300"]].rename(
            columns={"net": "ml_net"}
        )
        b = v6_frames[profile][["signal_date", "net"]].rename(columns={"net": "v6_net"})
        pair = a.merge(b, on="signal_date", how="inner").sort_values("signal_date")
        diff = (pair["ml_net"] - pair["v6_net"]).to_numpy(dtype=float)
        pair["diff"] = diff
        ml_cagr = strategies[key]["all"].get("cagr")
        v6_cagr = v6_baselines[m_key]["all"].get("cagr")
        comparisons[key] = {
            "benchmark": m_key,
            "periods": int(len(diff)),
            "mean_delta_net": round(float(diff.mean()), 5) if len(diff) else None,
            "win_vs_v6": round(float((diff > 0).mean()), 3) if len(diff) else None,
            "delta_t": round(float(diff.mean() / diff.std(ddof=1) * np.sqrt(len(diff))), 2)
            if len(diff) > 1 and diff.std(ddof=1) > 0
            else None,
            "delta_block_p": _block_bootstrap_p(diff, block=4) if len(diff) >= 8 else None,
            "delta_by_return_year": {
                str(y): round(float(g["diff"].mean()), 5)
                for y, g in pair.groupby("return_year")
            },
            "ml_minus_v6_cagr_pp": round(float(ml_cagr - v6_cagr) * 100, 2)
            if ml_cagr is not None and v6_cagr is not None
            else None,
        }

    trade_rows = []
    for key, frame in frames.items():
        x = frame.copy()
        x.insert(0, "strategy", key)
        trade_rows.append(x)
    for profile in ("high", "balanced"):
        x = v6_frames[profile].copy()
        x.insert(0, "strategy", f"v6_{profile}")
        trade_rows.append(x)
    pd.concat(trade_rows, ignore_index=True).to_csv(OUT_TRADES, index=False, encoding="utf-8-sig")

    out = {
        "schema": SCHEMA,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "protocol": PROTOCOL,
        "data": {
            "panel": str(PANEL),
            "extension": str(EXT2_DIR),
            "extension_v1": str(EXT1_DIR),
            "factor_sources": dict(SOURCE_COUNTS),
            "factor_source_populated_rows": source_populated,
            "candidate_pool_size": CANDIDATE_POOL_SIZE,
            "universe": "top250 float_mcap",
            "universe_rows": int(len(raw)),
            "universe_dates": int(raw["date"].nunique()),
            "universe_first": str(raw["date"].min()),
            "universe_last": str(raw["date"].max()),
            "folds": list(FOLDS),
            "train_start": TRAIN_START,
            "study_end": STUDY_END,
            "label": "fwd_20 (training only)",
            "return_label": "daily fwd_1 compounded",
        },
        "instrument": _instrument_summary(),
        "v6_benchmark_check": check,
        "fold_details": fold_details,
        "monthly_ic": _summary_ic(ic),
        "strategies": {**v6_baselines, **strategies},
        "comparisons": comparisons,
        "selection_frequency": selection_frequency(fold_details),
        "prior_studies": {
            "v1": _prior_headline(REPORTS / "ml_selection_study.json"),
            "v2": _prior_headline(REPORTS / "ml_selection_ext_study.json"),
        },
        "factor_library_audit": "reports/all_factor_audit_v1.json",
        "caveats": [
            "2023-2026 has been repeatedly observed; no clean OOS; 2027 is reserved. Results are historical annual extrapolations.",
            "Only the pre-registered 691 factors are tested; 199 unimplemented, 31 classic/legacy, Alpha17 (untested) and "
            "Alpha183 (banned) are not imported or evaluated. This is not '923 factors imported'.",
            "Feature selection uses only matured rows from the trailing 24 top250 training months; selected factors can "
            "change across annual folds. Missing feature values are rank-filled with 0.5.",
            "Dedup averages absolute Pearson correlations of monthly pct-rank vectors (missing rank=0.5) over matured "
            "top250 rows; constant-rank months are undefined and skipped per pair; pairs with no defined month get 0.",
            "The 691-factor screen and 8 ML strategies multiply search; 20-day labels overlap. DSR uses n_trials=8 and "
            "n_trials=94 and does not count the 691-factor FDR screen; inference is descriptive.",
            "User Alpha/PV relies on sample truncation audit, not a full audit; industry is static latest-known and used only for portfolio caps.",
            "No intraday execution, limit-up/down, suspension, round lots, minimum commission, impact, capacity or taxes; "
            "simple buy7.5/sell12.5bp costs like v6, with 2x cost stress.",
            "Research only: no whitelist promotion or production use; prior v1/v2 results remain historical and unchanged.",
        ],
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ml-all] done in {time.time() - t0:.1f}s; saved {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
