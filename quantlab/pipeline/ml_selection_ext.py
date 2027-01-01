"""Wider-information cross-sectional ML selection under v6 constraints.

Extends the pre-registered 32-factor study with the full-A Alpha158 factor
library and announcement-timing features, using the exact v6 portfolio and cost
engine.  Pre-registered in docs/因子库增强与横截面ML_v2_预注册.md.

RESEARCH ONLY — not a whitelist, not production, no clean future OOS.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from ..alpha158 import ALPHA158_DEFS
from ..core.paths import REPORTS
from ..evaluation.metrics import deflated_sharpe_ratio
from .composite_enhance_v4 import (
    FACTORS,
    _block_bootstrap_p,
    _load_monthly,
)
from .composite_enhance_v5 import _signals
from .factor_ext import (
    ALPHA158_NAMES,
    ALPHA158_SUBFAMILY,
    ANN_FEATURES,
    load_alpha158,
    load_announcement,
)
from .ml_selection import (
    FOLDS,
    GBDT_PARAMS,
    MLP_PARAMS,
    MODELS,
    PROFILES,
    RIDGE_ALPHA,
    SEEDS,
    backtest_selections,
    fold_design,
    label_end_dates,
    mature_targets,
    monthly_ic,
    rank01,
    selections_from_predictions,
    selections_from_v6_csv,
    stock_label_end_dates,
    _v6_check,
)
from .ml_selection import _concentration, _summary_ic

OUT_JSON = REPORTS / "ml_selection_ext_study.json"
OUT_PREDICTIONS = REPORTS / "ml_selection_ext_predictions.csv"
OUT_PICKS = REPORTS / "ml_selection_ext_picks.csv"
OUT_TRADES = REPORTS / "ml_selection_ext_trades.csv"
OUT_IC = REPORTS / "ml_selection_ext_monthly_ic.csv"

TRIALS_NEW = len(MODELS) * len(PROFILES)  # 8
PRIOR_DSR_TRIALS = 78
DSR_CONSERVATIVE = PRIOR_DSR_TRIALS + TRIALS_NEW
PER_SUBFAMILY = 5
MAX_ALPHA_FEATURES = sum(min(PER_SUBFAMILY, n) for n in
                         pd.Series([ALPHA158_SUBFAMILY[n] for n in ALPHA158_NAMES]).value_counts().to_dict().values())
TRAIN_WINDOW = 24
BASE_FEATURES = list(FACTORS)
META_COLS = ["date", "code", "fwd_20", "industry", "float_mcap", "eligible_ic"]


def prepare_universe(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Top-250 rows with raw and per-date-ranked versions of every candidate feature."""
    from .ml_selection import select_top_universe

    u = select_top_universe(d)
    alpha = load_alpha158()
    ann = load_announcement()
    u = u.merge(alpha, on=["date", "code"], how="left", validate="one_to_one")
    u = u.merge(ann, on=["date", "code"], how="left", validate="one_to_one")
    all_features = BASE_FEATURES + ALPHA158_NAMES + ANN_FEATURES
    raw = u[META_COLS + all_features].copy()
    raw["log_float_mcap"] = np.log(pd.to_numeric(raw["float_mcap"], errors="coerce"))
    ranked_parts = []
    for dt, g in raw.groupby("date", sort=True):
        out = g[["date", "code", "fwd_20", "industry", "float_mcap", "eligible_ic"]].copy()
        for f in all_features:
            v = pd.to_numeric(g[f], errors="coerce")
            finite = v[np.isfinite(v)]
            if len(finite):
                lo, hi = finite.quantile(0.01), finite.quantile(0.99)
                v = v.clip(lo, hi)
            out[f] = rank01(v).fillna(0.5)
        out["log_float_mcap"] = rank01(pd.to_numeric(g["log_float_mcap"], errors="coerce")).fillna(0.5)
        ranked_parts.append(out)
    ranked = pd.concat(ranked_parts, ignore_index=True)
    return raw, ranked, all_features


def select_alpha158(train_labeled: pd.DataFrame, window: list[str]) -> tuple[list[str], dict]:
    """Top 5 Alpha158 features per subfamily over trailing matured training months.

    Uses only the trailing window of already-matured training months. Missing
    values are excluded from IC; coverage is the finite fraction of the top250
    rows across those months. Fallback follows the pre-registered rule.
    """
    w = train_labeled[train_labeled["date"].isin(window)].copy()
    stats = {}
    for f in ALPHA158_NAMES:
        ics, cov = [], []
        for _dt, g in w.groupby("date", sort=True):
            x = pd.to_numeric(g[f], errors="coerce")
            y = pd.to_numeric(g["fwd_20"], errors="coerce")
            ok = x.notna() & y.notna()
            cov.append(float(x.notna().mean()))
            if ok.sum() < 100:
                continue
            xv = x[ok]; yv = y[ok]
            if xv.nunique() < 2 or yv.nunique() < 2:
                continue
            ic = float(xv.rank(pct=True).corr(yv.rank(pct=True)))
            if np.isfinite(ic):
                ics.append(ic)
        stats[f] = {"mean_ic": float(np.mean(ics)) if ics else None,
                    "coverage": float(np.mean(cov)) if cov else 0.0,
                    "n_months": len(ics)}
    by_sub = {}
    for f in ALPHA158_NAMES:
        by_sub.setdefault(ALPHA158_SUBFAMILY[f], []).append(f)
    selected = []
    fallback = 0
    details = {}
    for sub, names in sorted(by_sub.items()):
        eligible = [f for f in names if stats[f]["mean_ic"] is not None and stats[f]["coverage"] >= 0.80]
        eligible.sort(key=lambda f: (-abs(stats[f]["mean_ic"]), -stats[f]["coverage"], f))
        keep = eligible[:PER_SUBFAMILY]
        if len(keep) < PER_SUBFAMILY:
            rest = [f for f in names if f not in keep and stats[f]["mean_ic"] is not None and stats[f]["coverage"] >= 0.50]
            rest.sort(key=lambda f: (-abs(stats[f]["mean_ic"]), -stats[f]["coverage"], f))
            add = rest[:PER_SUBFAMILY - len(keep)]
            fallback += len(add)
            keep += add
        if len(keep) < PER_SUBFAMILY:
            rest = [f for f in names if f not in keep and stats[f]["mean_ic"] is not None]
            rest.sort(key=lambda f: (-abs(stats[f]["mean_ic"]), -stats[f]["coverage"], f))
            keep += rest[:PER_SUBFAMILY - len(keep)]
        selected += keep
        details[sub] = {"selected": keep, "eligible_cov80": len(eligible),
                        "scores": {f: {"mean_ic": stats[f]["mean_ic"], "coverage": stats[f]["coverage"]} for f in keep}}
    return selected, {"window": [window[0], window[-1]], "n_months": len(window),
                      "selected": selected, "fallback_added": int(fallback),
                      "n_selected": len(selected), "by_subfamily": details}


def _cross_section_frames(universe_ranked: pd.DataFrame, raw: pd.DataFrame, fold: dict,
                          train_labeled: pd.DataFrame, selected_alpha: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    cols = BASE_FEATURES + selected_alpha + ANN_FEATURES + ["log_float_mcap"]
    r = universe_ranked[universe_ranked["date"].isin(fold["test_dates"])][["date", "code", "fwd_20", "industry", "float_mcap"] + cols].copy()
    t = train_labeled[["date", "code", "_target", "fwd_20", "industry", "float_mcap"]].merge(
        universe_ranked[["date", "code"] + cols], on=["date", "code"], how="left", validate="one_to_one")
    t = t.dropna(subset=["_target"])
    return t, r, cols


def fit_models(train: pd.DataFrame, features: list[str]) -> dict:
    X = train[features].to_numpy(dtype=float); y = train["_target"].to_numpy(dtype=float)
    ok = np.isfinite(y); X, y = X[ok], y[ok]
    scaler = StandardScaler().fit(X); Xs = scaler.transform(X)
    ridge = Ridge(alpha=RIDGE_ALPHA).fit(Xs, y)
    gbdt = HistGradientBoostingRegressor(**GBDT_PARAMS).fit(X, y)
    mlps = [MLPRegressor(random_state=s, **MLP_PARAMS).fit(Xs, y) for s in SEEDS]
    return {"scaler": scaler, "ridge": ridge, "gbdt": gbdt, "mlps": mlps}


def predict_models(models: dict, frame: pd.DataFrame, features: list[str]) -> dict[str, np.ndarray]:
    X = frame[features].to_numpy(dtype=float); Xs = models["scaler"].transform(X)
    ridge = np.asarray(models["ridge"].predict(Xs), dtype=float)
    gbdt = np.asarray(models["gbdt"].predict(X), dtype=float)
    mlp = np.mean([np.asarray(m.predict(Xs), dtype=float) for m in models["mlps"]], axis=0)
    fusion = (rank01(pd.Series(ridge)).to_numpy() + rank01(pd.Series(gbdt)).to_numpy()
              + rank01(pd.Series(mlp)).to_numpy()) / 3.0
    return {"ridge": ridge, "gbdt": gbdt, "mlp": mlp, "fusion": fusion}


def run_fold(universe_ranked: pd.DataFrame, raw: pd.DataFrame, fold: dict) -> tuple[pd.DataFrame, dict]:
    """Select Alpha158 features on training data only, fit, and predict 12 months."""
    t0 = time.time()
    train_base = raw[raw["date"].isin(fold["train_dates"])].copy()
    exact_end = stock_label_end_dates(train_base[["date", "code"]])
    train_labeled = mature_targets(train_base, exact_end, fold["selection_date"])
    window = fold["train_dates"][-TRAIN_WINDOW:]
    if len(window) < TRAIN_WINDOW:
        raise ValueError(f"not enough training months for {fold['fold_year']}")
    selected_alpha, screen = select_alpha158(train_labeled, window)
    train, test, features = _cross_section_frames(universe_ranked, raw, fold, train_labeled, selected_alpha)
    models = fit_models(train, features)
    preds = []
    for dt in fold["test_dates"]:
        g = test[test["date"] == dt].copy()
        scores = predict_models(models, g, features)
        out = g[["date", "code", "fwd_20", "industry", "float_mcap"]].copy()
        out["fold_year"] = fold["fold_year"]
        for name, vals in scores.items():
            out[name] = vals
        preds.append(out)
    pred = pd.concat(preds, ignore_index=True)
    screen = {**screen, "n_features": len(features), "n_train": int(len(train)),
              "train_first": str(train["date"].min()), "train_last": str(train["date"].max()),
              "selected_alpha": selected_alpha}
    print(f"[ml-ext] fold {fold['fold_year']} train={len(train)} features={len(features)} "
          f"alpha={len(selected_alpha)} fallback={screen['fallback_added']} elapsed={time.time() - t0:.1f}s", flush=True)
    return pred, screen


def _dsr_versions(net: np.ndarray) -> dict:
    out = {}
    for label, n in (("n_trials_8", TRIALS_NEW), ("n_trials_86", DSR_CONSERVATIVE)):
        try:
            r = deflated_sharpe_ratio(net, n_trials=n)
            out[label] = round(float(r.get("dsr", np.nan)), 3) if np.isfinite(r.get("dsr", np.nan)) else None
        except Exception:
            out[label] = None
    return out


def _summary(selections: pd.DataFrame, d: pd.DataFrame, me: list[str]) -> tuple[pd.DataFrame, dict]:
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


def write_picks(sel_map: dict[str, pd.DataFrame]) -> None:
    rows = []
    for key, s in sel_map.items():
        for r in s.itertuples():
            rows.append({"strategy": key, "signal_date": str(r.signal_date),
                         "picks": "|".join(r.picks),
                         "weights": json.dumps(r.weights, ensure_ascii=False),
                         "n_picks": len(r.picks)})
    pd.DataFrame(rows).to_csv(OUT_PICKS, index=False, encoding="utf-8-sig")


def main() -> int:
    t0 = time.time()
    d, me, _ind, _breadth, _fwd_panel = _load_monthly()
    label_end = label_end_dates()
    raw, ranked, _all = prepare_universe(d)
    print(f"[ml-ext] universe raw={len(raw)} ranked={len(ranked)} dates={raw['date'].nunique()} elapsed={time.time() - t0:.1f}s", flush=True)

    v6_sel = selections_from_v6_csv(REPORTS / "composite_enhance_v6_selections.csv")
    v6_frames, v6_baselines = {}, {}
    for profile in ("high", "balanced"):
        frame, summary = _summary(v6_sel[profile], d, me)
        v6_frames[profile] = frame
        v6_baselines[f"v6_{profile}"] = summary
    check = _v6_check(REPORTS / "composite_enhance_v6.json", v6_baselines)

    pred_parts, ic_parts, sel_parts, fold_details = [], [], {}, []
    for year in FOLDS:
        fold = fold_design(me, year, label_end)
        pred, screen = run_fold(ranked, raw, fold)
        pred_parts.append(pred); ic_parts.append(monthly_ic(pred))
        for model in MODELS:
            q = pred[pred["date"].isin(fold["portfolio_signals"])]
            for profile in PROFILES:
                key = f"{model}_{profile}"
                sel_parts.setdefault(key, []).append(selections_from_predictions(q, d, model, profile))
        fold_details.append({"fold_year": year, "selection_date": fold["selection_date"],
                             "train_months": len(fold["train_dates"]),
                             "train_first": fold["train_dates"][0], "train_last": fold["train_dates"][-1],
                             "test_first": fold["test_dates"][0], "test_last": fold["test_dates"][-1],
                             **{k: screen[k] for k in ("n_train", "n_features", "n_selected", "fallback_added",
                                                       "selected_alpha", "window")}})
    predictions = pd.concat(pred_parts, ignore_index=True)
    ic = pd.concat(ic_parts, ignore_index=True)
    sel_map = {k: pd.concat(v, ignore_index=True).sort_values("signal_date").reset_index(drop=True)
               for k, v in sel_parts.items()}
    predictions.to_csv(OUT_PREDICTIONS, index=False, encoding="utf-8-sig")
    ic.to_csv(OUT_IC, index=False, encoding="utf-8-sig")
    write_picks(sel_map)

    strategies, frames, comparisons = {}, {}, {}
    for key, s in sel_map.items():
        frame, summary = _summary(s, d, me)
        frames[key] = frame; strategies[key] = summary
    for key in sel_map:
        _, profile = key.split("_", 1)
        m_key = f"v6_{profile}"
        a = frames[key][["signal_date", "return_year", "net", "pool", "hs300"]].rename(columns={"net": "ml_net"})
        b = v6_frames[profile][["signal_date", "net"]].rename(columns={"net": "v6_net"})
        pair = a.merge(b, on="signal_date", how="inner").sort_values("signal_date")
        diff = (pair["ml_net"] - pair["v6_net"]).to_numpy(dtype=float)
        pair["diff"] = diff
        comparisons[key] = {
            "benchmark": m_key, "periods": int(len(diff)),
            "mean_delta_net": round(float(diff.mean()), 5) if len(diff) else None,
            "win_vs_v6": round(float((diff > 0).mean()), 3) if len(diff) else None,
            "delta_t": round(float(diff.mean() / diff.std(ddof=1) * np.sqrt(len(diff))), 2)
            if len(diff) > 1 and diff.std(ddof=1) > 0 else None,
            "delta_block_p": _block_bootstrap_p(diff, block=4) if len(diff) >= 8 else None,
            "delta_by_return_year": {str(y): round(float(g["diff"].mean()), 5) for y, g in pair.groupby("return_year")},
            "ml_minus_v6_cagr_pp": round(float(strategies[key]["all"]["cagr"] - v6_baselines[m_key]["all"]["cagr"]) * 100, 2),
        }
    prior = {}
    pp = REPORTS / "ml_selection_study.json"
    if pp.exists():
        pd0 = json.loads(pp.read_text(encoding="utf-8"))
        prior = {"schema": pd0.get("schema"),
                 "primary": pd0.get("instrument", {}).get("primary"),
                 "comparisons": pd0.get("comparisons", {}),
                 "strategies": {k: {"all": v.get("all"), "yearly": v.get("yearly"), "mdd_monthly_path": v.get("mdd_monthly_path")}
                                for k, v in pd0.get("strategies", {}).items() if k.startswith("v6_") or k in ("ridge_high", "gbdt_high", "mlp_high", "fusion_high", "ridge_balanced", "gbdt_balanced", "mlp_balanced", "fusion_balanced")}}

    trade_rows = []
    for key, frame in frames.items():
        x = frame.copy(); x.insert(0, "strategy", key); trade_rows.append(x)
    for profile in ("high", "balanced"):
        x = v6_frames[profile].copy(); x.insert(0, "strategy", f"v6_{profile}"); trade_rows.append(x)
    pd.concat(trade_rows, ignore_index=True).to_csv(OUT_TRADES, index=False, encoding="utf-8-sig")

    out = {
        "schema": "ml_selection_ext_study_v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "protocol": "docs/因子库增强与横截面ML_v2_预注册.md",
        "data": {"panel": str(REPORTS.parent / "data_lake/factors/fullA_v2/factor_panel.parquet"),
                 "extension": str(REPORTS.parent / "data_lake/factors/fullA_ext_v1"),
                 "universe": "top250 float_mcap", "folds": list(FOLDS),
                 "train_start": "2020-01-01", "label": "fwd_20 (training only)",
                 "return_label": "daily fwd_1 compounded"},
        "instrument": {
            "status": "research only; historical annual extrapolation; not clean OOS; not production",
            "trial_count": TRIALS_NEW, "prior_dsr_trials": PRIOR_DSR_TRIALS,
            "dsr_trials": {"new_ml": TRIALS_NEW, "conservative_prior_plus_new": DSR_CONSERVATIVE},
            "primary": "fusion_high",
            "feature_rule": "32 fullA_v2 factors + top 5 Alpha158 per subfamily (trailing 24m top250 IC, coverage>=80%, fallback) + 6 announcement features + log_float_mcap; same models as v1",
            "max_alpha_features": MAX_ALPHA_FEATURES,
            "models": list(MODELS), "profiles": {k: dict(v) for k, v in PROFILES.items()},
            "alpha158_subfamilies": {k: int(v) for k, v in pd.Series([ALPHA158_SUBFAMILY[n] for n in ALPHA158_NAMES]).value_counts().to_dict().items()},
            "announcement_features": ANN_FEATURES,
        },
        "v6_benchmark_check": check,
        "fold_details": fold_details,
        "monthly_ic": _summary_ic(ic),
        "strategies": {**v6_baselines, **strategies},
        "comparisons": comparisons,
        "prior_study": prior,
        "factor_library_audit": "reports/factor_library_ext_v1.json",
        "caveats": [
            "2024-2026 repeatedly observed; no clean OOS; 2027 is reserved.",
            "No full-A minute/order-book/tape caches exist in this checkout; only daily Alpha158 and announcement timing are tested.",
            "Announcement features carry no content/surprise/analyst revision; they are timing proxies and showed essentially no standalone IC.",
            "Alpha158 factor selection uses training-only trailing 24m top250 IC; features can change across annual folds.",
            "Industry is static latest-known and used only for portfolio caps.",
            "No intraday execution, limit-up/down, suspension, round lots, minimum commission, impact, capacity or taxes; simple buy7.5/sell12.5bp costs like v6.",
            "Factor-library audit (164 new factors) is descriptive and not a whitelist; multiple testing and overlapping labels limit inference.",
        ],
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ml-ext] done in {time.time() - t0:.1f}s; saved {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
