"""Cross-sectional machine-learning stock selection under v6 portfolio constraints.

Pre-registered in ``docs/横截面机器学习选股研究_预注册.md``.

The study asks a narrow, controlled question: with the same 32 PIT factors,
top-250/top-30 construction, float-mcap weights, industry/stock caps,
quarterly rebalance and costs as v6, do annual walk-forward Ridge / GBDT / MLP
scores beat v6's rule-based value+low-risk selection?

RESEARCH ONLY. 2023-2026 has been observed elsewhere in this project, so the
results are historical annual extrapolations, not a clean out-of-sample test.
Nothing here is a whitelist or production strategy.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from ..core.paths import REPORTS
from ..evaluation.metrics import deflated_sharpe_ratio
from .composite_enhance_v4 import (
    FACTORS,
    PANEL,
    _block_bootstrap_p,
    _load_monthly,
    _load_total_return_index,
    _metrics,
    _period_returns,
    _score_and_select,
    _turnover_cost,
)
from .composite_enhance_v5 import _period_monthly_path, _signals
from .composite_enhance_v6 import DSR_TRIALS as V6_DSR_TRIALS
from .composite_enhance_v6 import HOLD_N, PROFILES, UNIVERSE_TOP

OUT_JSON = REPORTS / "ml_selection_study.json"
OUT_PREDICTIONS = REPORTS / "ml_selection_predictions.csv"
OUT_PICKS = REPORTS / "ml_selection_picks.csv"
OUT_TRADES = REPORTS / "ml_selection_trades.csv"
OUT_IC = REPORTS / "ml_selection_monthly_ic.csv"

TRAIN_START = "2020-01-01"
FOLDS = (2023, 2024, 2025, 2026)
MODELS = ("ridge", "gbdt", "mlp", "fusion")
PRIMARY_MODEL = "fusion"
PRIMARY_PROFILE = "high"
SEEDS = (19, 43, 71)
HORIZON_MONTHS = 3
TRAIN_HORIZON = 20  # trading days in the fwd_20 training label
ML_TRIALS = len(MODELS) * len(PROFILES)  # 8 ML strategies; v6 trials tracked separately
ML_FEATURES = list(FACTORS) + ["log_float_mcap"]

RIDGE_ALPHA = 30.0
GBDT_PARAMS = dict(
    max_iter=150, learning_rate=0.05, max_leaf_nodes=15,
    min_samples_leaf=100, l2_regularization=1.0,
    early_stopping=False, random_state=42,
)
MLP_PARAMS = dict(
    hidden_layer_sizes=(64, 32), activation="relu", solver="adam",
    alpha=0.01, batch_size=256, learning_rate_init=0.001,
    max_iter=300, early_stopping=False,
)


def rank01(values: pd.Series) -> pd.Series:
    """Cross-sectional average rank in (0, 1), preserving missing values."""
    return pd.to_numeric(values, errors="coerce").rank(pct=True, method="average")


def label_end_dates(panel: Path = PANEL, horizon: int = TRAIN_HORIZON) -> dict[str, str]:
    """Map each trading date to the date on which its fwd_20 label is complete."""
    con = duckdb.connect()
    try:
        dates = [str(x[0]) for x in con.execute(
            f"SELECT DISTINCT date FROM read_parquet('{panel.as_posix()}') ORDER BY date"
        ).fetchall()]
    finally:
        con.close()
    return {d: dates[i + horizon] for i, d in enumerate(dates) if i + horizon < len(dates)}


def stock_label_end_dates(universe: pd.DataFrame, panel: Path = PANEL) -> pd.DataFrame:
    """Exact per-stock fwd_20 maturity date (the 20th next row for that code)."""
    con = duckdb.connect()
    try:
        con.register("u", universe[["date", "code"]])
        df = con.execute(f"""
            WITH p AS (
                SELECT code, date, lead(date, {TRAIN_HORIZON}) OVER (PARTITION BY code ORDER BY date) AS label_end
                FROM read_parquet('{panel.as_posix()}')
                WHERE date >= '{TRAIN_START}'
            )
            SELECT u.date, u.code, p.label_end
            FROM u JOIN p ON u.code = p.code AND u.date = p.date
        """).df()
    finally:
        con.close()
    return df


def select_top_universe(d: pd.DataFrame, top: int = UNIVERSE_TOP) -> pd.DataFrame:
    """One row per eligible stock; the top ``top`` float-mcap names per date."""
    x = d[d["eligible_ic"] == 1].dropna(subset=["float_mcap"]).copy()
    x = x.sort_values(["date", "float_mcap", "code"], ascending=[True, False, True], kind="mergesort")
    return x.groupby("date", sort=False).head(top).reset_index(drop=True)


def build_cross_sections(universe: pd.DataFrame) -> pd.DataFrame:
    """Rank features and targets strictly within each date's top-250 cross-section."""
    parts = []
    for dt, g in universe.groupby("date", sort=True):
        g = g.copy()
        x = pd.DataFrame(index=g.index)
        for col in FACTORS:
            v = pd.to_numeric(g[col], errors="coerce")
            finite = v[np.isfinite(v)]
            if len(finite):
                lo, hi = finite.quantile(0.01), finite.quantile(0.99)
                v = v.clip(lo, hi)
            x[col] = rank01(v).fillna(0.5)
        lm = np.log(pd.to_numeric(g["float_mcap"], errors="coerce"))
        x["log_float_mcap"] = rank01(lm).fillna(0.5)
        raw_target = pd.to_numeric(g["fwd_20"], errors="coerce")
        x["_target"] = rank01(raw_target) - 0.5
        x["date"] = dt
        x["code"] = g["code"].astype(str).to_numpy()
        x["fwd_20"] = raw_target.to_numpy(dtype=float)
        x["industry"] = g["industry"].astype(str).to_numpy()
        x["float_mcap"] = g["float_mcap"].to_numpy(dtype=float)
        parts.append(x)
    if not parts:
        return pd.DataFrame(columns=ML_FEATURES + ["date", "code", "_target", "fwd_20", "industry", "float_mcap"])
    return pd.concat(parts, ignore_index=True)


def monthly_dates(me: list[str]) -> list[str]:
    return [m for m in me if m >= TRAIN_START]


def fold_design(me: list[str], fold_year: int, label_end: dict[str, str]) -> dict:
    """Annual fold: selection date, matured training dates and 12 monthly test dates.

    The December month-end before ``fold_year`` is the annual refit/selection
    date.  Training labels must be complete strictly before that date: the
    December training snapshot would not be mature and is therefore excluded.
    """
    sigs = _signals(me, "quarterly")
    fold_sigs = [s for s in sigs if f"{fold_year - 1}-12-01" <= s <= f"{fold_year}-09-30"]
    if len(fold_sigs) != 4:
        raise ValueError(f"expected 4 quarterly signals for {fold_year}, got {fold_sigs}")
    selection = fold_sigs[0]
    if selection[5:7] != "12":
        raise ValueError(f"annual selection must be in December, got {selection}")
    train_dates = [
        m for m in monthly_dates(me)
        if m < selection and m in label_end and label_end[m] < selection
    ]
    test_dates = [m for m in me if selection <= m <= f"{fold_year}-11-30"]
    if len(test_dates) != 12:
        raise ValueError(f"expected 12 monthly test dates for {fold_year}, got {test_dates}")
    return {
        "fold_year": fold_year,
        "selection_date": selection,
        "train_dates": train_dates,
        "test_dates": test_dates,
        "portfolio_signals": fold_sigs,
    }


def fit_models(train: pd.DataFrame) -> dict:
    """Fit the pre-registered models on one annual training panel (no test data)."""
    X = train[ML_FEATURES].to_numpy(dtype=float)
    y = train["_target"].to_numpy(dtype=float)
    ok = np.isfinite(y)
    X, y = X[ok], y[ok]
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    ridge = Ridge(alpha=RIDGE_ALPHA).fit(Xs, y)
    gbdt = HistGradientBoostingRegressor(**GBDT_PARAMS).fit(X, y)
    mlps = []
    for seed in SEEDS:
        mlp = MLPRegressor(random_state=seed, **MLP_PARAMS).fit(Xs, y)
        mlps.append(mlp)
    return {"scaler": scaler, "ridge": ridge, "gbdt": gbdt, "mlps": mlps}


def predict_models(models: dict, frame: pd.DataFrame) -> dict[str, np.ndarray]:
    X = frame[ML_FEATURES].to_numpy(dtype=float)
    Xs = models["scaler"].transform(X)
    ridge = np.asarray(models["ridge"].predict(Xs), dtype=float)
    gbdt = np.asarray(models["gbdt"].predict(X), dtype=float)
    mlp = np.mean([np.asarray(m.predict(Xs), dtype=float) for m in models["mlps"]], axis=0)
    fusion = (rank01(pd.Series(ridge)).to_numpy() + rank01(pd.Series(gbdt)).to_numpy()
              + rank01(pd.Series(mlp)).to_numpy()) / 3.0
    return {"ridge": ridge, "gbdt": gbdt, "mlp": mlp, "fusion": fusion}


def mature_targets(rows: pd.DataFrame, exact_end: pd.DataFrame, cutoff: str) -> pd.DataFrame:
    """Build the training rank only after the per-stock label clock is checked.

    A late stock can move the percentile of every other stock in the same
    month. Its outcome must be excluded from both the ranking and the fit.
    Do not rerank features here: the entire universe was observed at the close.
    """
    train = rows.merge(exact_end, on=["date", "code"], how="left", validate="one_to_one")
    end = pd.to_datetime(train["label_end"], errors="raise")
    start = pd.to_datetime(train["date"], errors="raise")
    if (end.notna() & (end <= start)).any() or start.isna().any():
        raise ValueError("Invalid forward observation dates")
    usable = (end < pd.Timestamp(cutoff)) & end.notna()
    train = train.loc[usable].copy()
    y = pd.to_numeric(train["fwd_20"], errors="coerce")
    train = train.loc[np.isfinite(y)].copy()
    train["_target"] = y.loc[train.index].groupby(train["date"]).rank(
        pct=True, method="average") - .5
    return train


def run_fold(universe: pd.DataFrame, d: pd.DataFrame, me: list[str], fold: dict) -> dict:
    """Train on matured training dates and predict all monthly test dates."""
    train = universe[universe["date"].isin(fold["train_dates"])].copy()
    exact_end = stock_label_end_dates(train[["date", "code"]])
    train = mature_targets(train, exact_end, fold["selection_date"])
    if train.empty:
        raise ValueError(f"no training rows for {fold['fold_year']}")
    t0 = time.time()
    models = fit_models(train)
    preds = []
    for dt in fold["test_dates"]:
        g = universe[universe["date"] == dt].copy()
        if g.empty:
            raise ValueError(f"no test rows for {dt}")
        scores = predict_models(models, g)
        out = g[["date", "code", "fwd_20", "industry", "float_mcap"]].copy()
        out["fold_year"] = fold["fold_year"]
        for name, vals in scores.items():
            out[name] = vals
        preds.append(out)
    pred = pd.concat(preds, ignore_index=True)
    print(f"[ml] fold {fold['fold_year']} train={len(train)} months={len(fold['train_dates'])} "
          f"test_months={len(fold['test_dates'])} elapsed={time.time() - t0:.1f}s", flush=True)
    return {"fold": fold, "predictions": pred, "train_rows": len(train), "elapsed": time.time() - t0}


def monthly_ic(pred: pd.DataFrame) -> pd.DataFrame:
    from scipy.stats import spearmanr

    rows = []
    for (fold_year, dt), g in pred.groupby(["fold_year", "date"], sort=True):
        y = g["fwd_20"].to_numpy(dtype=float)
        ok = np.isfinite(y)
        for name in MODELS:
            x = g[name].to_numpy(dtype=float)
            m = ok & np.isfinite(x)
            ic = float(spearmanr(x[m], y[m]).statistic) if m.sum() > 10 else float("nan")
            top = g.loc[ok].sort_values(name, ascending=False).head(30)["fwd_20"]
            spread = float(top.mean() - np.nanmean(y)) if len(top) else float("nan")
            rows.append({"fold_year": fold_year, "date": dt, "model": name, "n": int(m.sum()),
                         "rank_ic": ic, "top30_spread": spread})
    return pd.DataFrame(rows)


def _summary_ic(ic: pd.DataFrame) -> dict:
    out = {}
    for name in MODELS:
        x = ic[ic["model"] == name].set_index("date")["rank_ic"].dropna()
        sp = ic[ic["model"] == name].set_index("date")["top30_spread"].dropna()
        years = {}
        for y, g in ic[ic["model"] == name].groupby("fold_year"):
            years[str(y)] = {
                "months": int(g["date"].nunique()),
                "mean_ic": round(float(g["rank_ic"].mean()), 4),
                "mean_top30_spread": round(float(g["top30_spread"].mean()), 4),
            }
        out[name] = {
            "months": int(len(x)),
            "mean_ic": round(float(x.mean()), 4) if len(x) else None,
            "ic_t": round(float(x.mean() / x.std(ddof=1) * np.sqrt(len(x))), 2) if len(x) > 1 and x.std(ddof=1) > 0 else None,
            "ic_block_p": _block_bootstrap_p(x.to_numpy(), block=4) if len(x) >= 8 else None,
            "mean_top30_spread": round(float(sp.mean()), 4) if len(sp) else None,
            "years": years,
            "note": "monthly 20-day labels overlap; t and block p are descriptive",
        }
    return out


def selections_from_predictions(pred: pd.DataFrame, d: pd.DataFrame, model: str,
                                profile: str) -> pd.DataFrame:
    """Use the exact v6 top-250/top-30/mcap/industry-cap selection helper."""
    pcfg = PROFILES[profile]
    rows = []
    # The caller passes only quarter-end signal dates in ``pred``.
    for dt in sorted(pred["date"].unique()):
        g = pred[pred["date"] == dt][["code", model]].rename(columns={model: "ml_score"})
        day = d[d["date"] == dt].copy()
        day = day.merge(g, on="code", how="left")
        _pool, picks = _score_and_select(
            day, dt, [{"factor": "ml_score", "sign": 1, "weight": 1.0}],
            universe_top=UNIVERSE_TOP, hold_n=HOLD_N, universe_col="float_mcap",
            neutralize_industry=False, apply_caps=True,
            max_stock_weight=pcfg["max_stock"], max_industry_weight=pcfg["max_industry"],
        )
        if picks.empty:
            raise ValueError(f"no picks for {model}/{profile}/{dt}")
        codes = picks["code"].astype(str).tolist()
        weights = dict(zip(codes, picks["weight"].astype(float)))
        rows.append({
            "model": model, "profile": profile, "signal_date": dt, "picks": codes,
            "weights": weights, "n_picks": len(codes),
            "max_weight": float(max(weights.values())),
            "max_industry_weight": float(picks.groupby("industry")["weight"].sum().max()),
            "top_industry": str(picks.groupby("industry")["weight"].sum().idxmax()),
        })
    return pd.DataFrame(rows)


def _industry_weights_for_signal(d: pd.DataFrame, sig: str, weights: dict[str, float]) -> pd.Series:
    mp = d[d["date"] == sig].set_index("code")["industry"].to_dict()
    labels = pd.Series({c: str(mp.get(c, "未知")) for c in weights})
    return pd.Series(weights).groupby(labels).sum().sort_values(ascending=False)


def selections_from_v6_csv(csv_path: Path, cycle: str = "quarterly") -> dict[str, pd.DataFrame]:
    sel = pd.read_csv(csv_path)
    out = {}
    for profile in ("high", "balanced"):
        s = sel[(sel["cycle"] == cycle) & (sel["profile"] == profile)].sort_values("signal_date")
        rows = []
        for r in s.itertuples():
            rows.append({
                "profile": profile, "signal_date": str(r.signal_date),
                "picks": str(r.picks).split("|"),
                "weights": json.loads(r.weights),
            })
        out[profile] = pd.DataFrame(rows)
    return out


def backtest_selections(d: pd.DataFrame, me: list[str], selections: pd.DataFrame,
                        ppy: int = 4, horizon_months: int = HORIZON_MONTHS) -> tuple[pd.DataFrame, dict]:
    """Same returns/cost/path engine as v6 for an arbitrary selection list."""
    rows, monthly_path = [], []
    old: dict[str, float] = {}
    nav_global = 1.0
    tri = _load_total_return_index()
    for r in selections.sort_values("signal_date").itertuples():
        sig = str(r.signal_date)
        codes = list(r.picks)
        weights = dict(r.weights)
        rets, _ = _period_returns(d, sig, codes, weights, me, horizon_months,
                                  universe_top=UNIVERSE_TOP, universe_col="float_mcap",
                                  total_return_index=tri)
        turnover, cost = _turnover_cost(old, weights)
        gross = rets["gross"]
        net = (1 + gross) * (1 - cost) - 1
        net2 = (1 + gross) * (1 - 2 * cost) - 1
        path = _period_monthly_path(pd.DataFrame(), me, sig, codes, weights, horizon_months,
                                    total_return_index=tri)
        base_nav = nav_global * (1.0 - cost)
        path_dates = me[me.index(sig) + 1: me.index(sig) + horizon_months + 1]
        for dt_m, g_nav in zip(path_dates, path):
            monthly_path.append({"date": dt_m, "nav": round(float(base_nav * g_nav), 8)})
        nav_global = float(base_nav * path[-1])
        end_date = rets["end_date"]
        rows.append({
            "signal_date": sig, "end_date": end_date,
            "return_year": str(end_date[:4]),
            "period": (end_date[:7] if horizon_months == 1 else
                       (f"{end_date[:4]}Q{(int(end_date[5:7]) - 1) // 3 + 1}" if horizon_months == 3
                        else end_date[:4])),
            "exposure": 1.0,
            "gross": gross, "turnover": turnover, "cost": cost, "net": net,
            "net_stress2": net2, "pool": rets["pool"], "hs300": rets["hs300"],
            "missing_fwd": int(rets.get("missing_fwd", 0)),
            "n_picks": len(codes),
            "max_weight": float(max(weights.values())) if weights else None,
            "max_industry_weight": (float(_industry_weights_for_signal(d, sig, weights).max())
                                    if weights else None),
            "top_industry": (str(_industry_weights_for_signal(d, sig, weights).index[0])
                             if weights else None),
        })
        old = weights
    frame = pd.DataFrame(rows)
    metrics = _metrics(frame, ppy)
    metrics_stress2 = _metrics(frame, ppy, cost_mult=2.0)
    path_nav = np.array([1.0] + [p["nav"] for p in monthly_path], dtype=float)
    mdd_path = float((path_nav / np.maximum.accumulate(path_nav) - 1.0).min())
    yearly = {str(y): round(float(np.prod(1 + g["net"]) - 1), 4)
              for y, g in frame.groupby("return_year")}
    base = {"all": metrics, "cost_stress2_all": metrics_stress2,
            "mdd_monthly_path": round(mdd_path, 4), "yearly": yearly,
            "monthly_path": monthly_path,
            "avg_turnover_ex_first": round(float(frame["turnover"].iloc[1:].mean()), 3) if len(frame) > 1 else None}
    return frame, base


def _concentration(selections: pd.DataFrame, d: pd.DataFrame) -> dict:
    ind_w = []
    for r in selections.itertuples():
        sig = str(r.signal_date)
        mp = d[d["date"] == sig].set_index("code")["industry"].to_dict()
        w = pd.Series(r.weights)
        ind = pd.Series({c: mp.get(c, "未知") for c in w.index})
        ind_w.append(w.groupby(ind).sum())
    avg = pd.concat(ind_w, axis=1).fillna(0.0).mean(axis=1).sort_values(ascending=False)
    banks = [k for k in avg.index if "银行" in str(k)]
    fin = [k for k in avg.index if any(x in str(k) for x in ("银行", "证券", "保险"))]
    return {"industry_avg_top": {str(k): round(float(v), 4) for k, v in avg.head(8).items()},
            "bank_avg_weight": round(float(avg.reindex(banks).sum()), 4),
            "financial_avg_weight": round(float(avg.reindex(fin).sum()), 4)}


def _dsr_versions(net: np.ndarray) -> dict:
    out = {}
    for label, n in (("n_trials_8", ML_TRIALS), ("n_trials_78", ML_TRIALS + V6_DSR_TRIALS)):
        try:
            r = deflated_sharpe_ratio(net, n_trials=n)
            out[label] = round(float(r.get("dsr", np.nan)), 3) if np.isfinite(r.get("dsr", np.nan)) else None
        except Exception:
            out[label] = None
    return out


def _strategy_summary(selections: pd.DataFrame, d: pd.DataFrame, me: list[str],
                      ppy: int = 4, horizon_months: int = HORIZON_MONTHS) -> tuple[pd.DataFrame, dict]:
    frame, base = backtest_selections(d, me, selections, ppy=ppy, horizon_months=horizon_months)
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


def write_picks(sel_map: dict[str, pd.DataFrame], d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, s in sel_map.items():
        for r in s.itertuples():
            rows.append({
                "strategy": key, "signal_date": str(r.signal_date),
                "picks": "|".join(r.picks),
                "weights": json.dumps(r.weights, ensure_ascii=False),
                "n_picks": len(r.picks),
            })
    out = pd.DataFrame(rows)
    out.to_csv(OUT_PICKS, index=False, encoding="utf-8-sig")
    return out


def build_instrument_summary() -> dict:
    return {
        "schema": "ml_selection_study_v1",
        "status": "research only; historical annual extrapolation; 2024-2026 observed elsewhere; not clean OOS; not production",
        "trial_count": ML_TRIALS,
        "v6_trials_previously_disclosed": V6_DSR_TRIALS,
        "dsr_trials": {"new_ml": ML_TRIALS, "conservative_ml_plus_v6": ML_TRIALS + V6_DSR_TRIALS},
        "primary": f"{PRIMARY_MODEL}_{PRIMARY_PROFILE}",
        "models": list(MODELS),
        "profiles": {k: dict(v) for k, v in PROFILES.items()},
        "features": ML_FEATURES,
        "folds": list(FOLDS),
        "seeds": list(SEEDS),
        "hyperparameters": {"ridge_alpha": RIDGE_ALPHA, "gbdt": GBDT_PARAMS,
                            "mlp": {**MLP_PARAMS, "hidden_layer_sizes": list(MLP_PARAMS["hidden_layer_sizes"])}},
    }


def _v6_check(published_path: Path, v6_baselines: dict[str, dict]) -> dict:
    pub = json.loads(published_path.read_text(encoding="utf-8"))
    check = {}
    for profile in ("high", "balanced"):
        name = f"quarterly_{profile}"
        p = pub["variants"][name]
        ours = v6_baselines[f"v6_{profile}"]
        pairs = {
            "cagr": (ours["all"]["cagr"], p["all"]["cagr"]),
            "total": (ours["all"]["total"], p["all"]["total"]),
            "sharpe": (ours["all"]["sharpe"], p["all"]["sharpe"]),
            "mdd": (ours["all"]["mdd"], p["all"]["mdd"]),
            "mdd_monthly_path": (ours["mdd_monthly_path"], p["mdd_monthly_path"]),
            "avg_turnover": (ours["all"]["avg_turnover"], p["all"]["avg_turnover"]),
            "total_cost": (ours["all"]["total_cost"], p["all"]["total_cost"]),
            "cost_stress2_cagr": (ours["cost_stress2_all"]["cagr"], p["cost_stress2_all"]["cagr"]),
        }
        diffs = {k: round(float(a) - float(b), 8) for k, (a, b) in pairs.items()}
        check[profile] = {
            "published_variant": name,
            "ours": {k: round(float(a), 6) for k, (a, _b) in pairs.items()},
            "published": {k: round(float(b), 6) for k, (_a, b) in pairs.items()},
            "diff": diffs,
            "max_abs_diff": max(abs(v) for v in diffs.values()),
            "yearly_match": ours["yearly"] == p["yearly"],
        }
    return check


def run_study(write: bool = True) -> dict:
    t0 = time.time()
    d, me, _ind, _breadth, _fwd_panel = _load_monthly()
    label_end = label_end_dates()
    universe = build_cross_sections(select_top_universe(d))
    universe = universe[universe["date"] >= TRAIN_START].copy()
    print(f"[ml] panel rows={len(d)} universe rows={len(universe)} dates={universe['date'].nunique()} "
          f"elapsed={time.time() - t0:.1f}s", flush=True)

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
        res = run_fold(universe, d, me, fold)
        pred = res["predictions"]
        pred_parts.append(pred)
        ic_parts.append(monthly_ic(pred))
        for model in MODELS:
            q = pred[pred["date"].isin(fold["portfolio_signals"])]
            for profile in PROFILES:
                key = f"{model}_{profile}"
                sel_parts.setdefault(key, []).append(selections_from_predictions(q, d, model, profile))
        fold_details.append({
            "fold_year": year, "selection_date": fold["selection_date"],
            "train_months": len(fold["train_dates"]),
            "train_first": fold["train_dates"][0], "train_last": fold["train_dates"][-1],
            "test_first": fold["test_dates"][0], "test_last": fold["test_dates"][-1],
            "train_rows": res["train_rows"], "fit_seconds": round(res["elapsed"], 2),
        })
    predictions = pd.concat(pred_parts, ignore_index=True)
    ic = pd.concat(ic_parts, ignore_index=True)
    sel_map = {k: pd.concat(v, ignore_index=True).sort_values("signal_date").reset_index(drop=True)
               for k, v in sel_parts.items()}
    if write:
        predictions.to_csv(OUT_PREDICTIONS, index=False, encoding="utf-8-sig")
        ic.to_csv(OUT_IC, index=False, encoding="utf-8-sig")
        write_picks(sel_map, d)

    strategies, frames, comparisons = {}, {}, {}
    for key, s in sel_map.items():
        frame, summary = _strategy_summary(s, d, me)
        frames[key] = frame
        strategies[key] = summary
    for key, s in sel_map.items():
        model, profile = key.split("_", 1)
        m_key = f"v6_{profile}"
        a = frames[key][["signal_date", "return_year", "net", "pool", "hs300"]].rename(
            columns={"net": "ml_net", "pool": "pool", "hs300": "hs300"})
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
            "delta_by_return_year": {str(y): round(float(g["diff"].mean()), 5)
                                     for y, g in pair.groupby("return_year")},
            "ml_minus_v6_cagr_pp": round(float(strategies[key]["all"]["cagr"] - v6_baselines[m_key]["all"]["cagr"]) * 100, 2)
            if strategies[key]["all"].get("cagr") is not None and v6_baselines[m_key]["all"].get("cagr") is not None else None,
        }

    # Post-hoc, NOT pre-registered: monthly rebalance of the same ML scores.
    # It exists only to diagnose the gap between positive 20-day IC and the
    # pre-registered quarterly portfolio; it is not a confirmatory test.
    monthly = {}
    v6_monthly = selections_from_v6_csv(REPORTS / "composite_enhance_v6_selections.csv", cycle="monthly")
    for profile in ("high", "balanced"):
        _f, s = _strategy_summary(v6_monthly[profile], d, me, ppy=12, horizon_months=1)
        monthly[f"v6_monthly_{profile}"] = s
    for model in MODELS:
        for profile in PROFILES:
            sels = selections_from_predictions(predictions, d, model, profile)
            _f, s = _strategy_summary(sels, d, me, ppy=12, horizon_months=1)
            monthly[f"{model}_monthly_{profile}"] = s

    trade_rows = []
    for key, frame in frames.items():
        x = frame.copy()
        x.insert(0, "strategy", key)
        trade_rows.append(x)
    for profile in ("high", "balanced"):
        x = v6_frames[profile].copy()
        x.insert(0, "strategy", f"v6_{profile}")
        trade_rows.append(x)
    if write:
        pd.concat(trade_rows, ignore_index=True).to_csv(OUT_TRADES, index=False, encoding="utf-8-sig")

    out = {
        "schema": "ml_selection_study_v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "protocol": "docs/横截面机器学习选股研究_预注册.md",
        "data": {"panel": str(PANEL), "train_start": TRAIN_START,
                 "folds": list(FOLDS), "universe": "top250 float_mcap",
                 "label": "fwd_20 (training only)", "return_label": "daily fwd_1 compounded"},
        "instrument": build_instrument_summary(),
        "v6_benchmark_check": check,
        "fold_details": fold_details,
        "monthly_ic": _summary_ic(ic),
        "strategies": {**{k: v for k, v in v6_baselines.items()}, **strategies},
        "comparisons": comparisons,
        "exploratory_posthoc_monthly": {
            "note": "POST-HOC, not pre-registered; only a diagnostic for the 20-day IC vs 3-month holding gap. Not used for promotion or primary inference.",
            "strategies": monthly,
        },
        "caveats": [
            "2024-2026 repeatedly observed in this project; not a clean OOS. 2027 data is reserved.",
            "16 quarterly periods and four annual folds; low power; DSR is only a screening diagnostic.",
            "ML uses all 32 PIT factors while v6 rule selection uses only value+low_risk; the contrast is model+feature-set, not nonlinearity alone.",
            "Static latest-known industry is used only for portfolio caps, not model features; not fully PIT.",
            "No intraday execution, limit-up/down, suspension, round lots, minimum commission, impact, capacity or taxes; simple buy7.5/sell12.5bp costs like v6.",
            "2023-2026 history has been used for design; no promotion to whitelist or production.",
            "Existing crossmarket ML line (different universe/construction, 2020-2026, cost/capacity-tested) is separate and not directly comparable.",
        ],
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    if write:
        OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ml] done in {time.time() - t0:.1f}s; saved {OUT_JSON}", flush=True)
    return out
