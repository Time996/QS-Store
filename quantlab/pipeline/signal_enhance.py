"""Signal enhancement study: overnight gaps, intraday reversal and volume-price.

Exploratory, pre-registered in ``docs/信号增强_隔夜跳空与日内反转量价_预注册.md``.
Builds four causal daily enhancements and compares family-aggregated and
orthogonalised composites against raw-input and orthogonalised-only baselines.

RESEARCH ONLY. 2023-2026 has been observed; 2027 is reserved. Not a whitelist.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import norm

from ..alpha158 import ALPHA158_DEFS
from ..core.paths import LAKE, REPORTS
from ..evaluation.metrics import deflated_sharpe_ratio
from . import composite_enhance_v4 as v4
from .composite_enhance_v5 import _signals
from .factor_ext import _month_ends_from_dates
from .ml_selection import (
    _block_bootstrap_p,
    _concentration,
    _summary_ic,
    backtest_selections,
    selections_from_v6_csv,
)

BARS = LAKE / "curated" / "daily_bars.parquet"
REPAIR_DIR = LAKE / "factors" / "fullA_repair_v1"
REPAIR_PANEL = REPAIR_DIR / "factor_panel.parquet"
REPAIR_FLOAT = REPAIR_DIR / "float_mcap.parquet"
EXT1_DIR = LAKE / "factors" / "fullA_ext_v1"
EXT2_DIR = LAKE / "factors" / "fullA_ext_v2"
NEW_DIR = LAKE / "factors" / "signal_enhance_v1"
NEW_SIGNALS = NEW_DIR / "new_signals_monthly.parquet"
V6_REPAIRED_JSON = REPORTS / "fullA_repair_v6.json"
V6_REPAIRED_SELECTIONS = REPORTS / "fullA_repair_v6_selections.csv"
OUT_JSON = REPORTS / "signal_enhance_study.json"
OUT_IC = REPORTS / "signal_enhance_monthly_ic.csv"
OUT_PICKS = REPORTS / "signal_enhance_picks.csv"
OUT_TRADES = REPORTS / "signal_enhance_trades.csv"
PROTOCOL = "docs/信号增强_隔夜跳空与日内反转量价_预注册.md"

SAMPLE_START, SAMPLE_END = "2020-01-01", "2026-11-30"
NEW_SIGNAL_NAMES = ["gap_vol_adj_20", "gap_persistence_20", "intraday_weak_20", "open_vol_corr_20"]
ORIGINAL_INPUTS = [
    ("gap_open_20", 1, "gap"), ("PV_open_gap_1", 1, "gap"),
    ("OPEN0", 1, "intraday"), ("VWAP0", 1, "intraday"), ("SUMP20", -1, "intraday"),
    ("wq006", 1, "volprice"), ("wq014", 1, "volprice"), ("Alpha136", 1, "volprice"),
    ("Alpha42", 1, "volprice"), ("Alpha54", 1, "volprice"),
]
NEW_INPUTS = [("gap_vol_adj_20", 1, "gap"), ("gap_persistence_20", 1, "gap"),
              ("intraday_weak_20", 1, "intraday"), ("open_vol_corr_20", 1, "volprice")]
ALL_INPUTS = ORIGINAL_INPUTS + NEW_INPUTS
INPUT_SIGN = {f: s for f, s, _ in ALL_INPUTS}
INPUT_FAMILY = {f: fam for f, _, fam in ALL_INPUTS}
COMPOSITES = ["B0_raw", "B0_res", "E1_family", "E2_family_res"]
PRIMARY = "E2_family_res"
TRIALS_NEW = 8
DSR_TRIALS = 102
BEST_SINGLE_INCREMENTAL = 0.0196
TRUNC_SAMPLE = ["sh.600519", "sz.000001", "sh.601398", "sz.300750", "sz.002130"]
TRUNC_CUTOFFS = ["2022-06-30", "2025-06-30"]


def _connect(memory_limit: str = "1800MB", threads: int = 4) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute(f"SET threads={threads}")
    con.execute(f"SET memory_limit='{memory_limit}'")
    return con


def _month_ends_panel() -> list[str]:
    con = _connect("512MB")
    try:
        dates = [str(x[0]) for x in con.execute(
            f"SELECT DISTINCT date FROM read_parquet('{REPAIR_PANEL.as_posix()}') ORDER BY date"
        ).fetchall()]
    finally:
        con.close()
    return _month_ends_from_dates(dates)


def _new_signal_sql(as_of: str | None, codes: list[str] | None, month_ends: list[str]) -> str:
    filters = []
    if as_of:
        filters.append(f"date <= '{as_of}'")
    if codes:
        filters.append("code IN (" + ", ".join(f"'{c}'" for c in codes) + ")")
    where = ("WHERE " + " AND ".join(filters)) if filters else ""
    me = ", ".join(f"'{d}'" for d in month_ends)
    return f"""
        WITH base AS (
            SELECT date, code, open, close, volume, amount, pctChg,
                   exp(sum(ln(greatest(1 + coalesce(pctChg, 0) / 100.0, 0.000001))) OVER (
                       PARTITION BY code ORDER BY date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                   )) AS tr
            FROM read_parquet('{BARS.as_posix()}')
            {where}
        ),
        adj AS (
            SELECT date, code, pctChg,
                   open * tr / nullif(close, 0) AS a_open,
                   (amount / nullif(volume, 0)) * tr / nullif(close, 0) AS a_vwap,
                   volume * close / nullif(tr, 0) AS a_volume,
                   tr, lag(tr) OVER w AS prev_tr
            FROM base
            WINDOW w AS (PARTITION BY code ORDER BY date)
        ),
        sig AS (
            SELECT date, code, pctChg,
                   a_open / nullif(prev_tr, 0) - 1 AS gap1,
                   a_open / nullif(tr, 0) - 1 AS open_ret,
                   a_vwap / nullif(tr, 0) - 1 AS vwap_ret,
                   a_open, a_volume
            FROM adj
        ),
        roll AS (
            SELECT date, code, pctChg,
                   avg(gap1) OVER w20 AS gap_adj_20,
                   avg(CASE WHEN gap1 > 0 THEN 1.0 WHEN gap1 < 0 THEN -1.0 ELSE 0.0 END) OVER w20 AS gap_persistence_20,
                   avg(0.5 * (open_ret + vwap_ret)) OVER w20 AS intraday_weak_20,
                   -corr(a_open, a_volume) OVER w20 AS open_vol_corr_20,
                   CASE WHEN count(pctChg) OVER w20 >= 20
                        THEN stddev_samp(pctChg) OVER w20 * sqrt(252) END AS vol_20,
                   count(gap1) OVER w20 AS n_gap,
                   count(open_ret) OVER w20 AS n_open,
                   count(a_open) OVER w20 AS n_ov
            FROM sig
            WINDOW w20 AS (PARTITION BY code ORDER BY date ROWS BETWEEN 19 PRECEDING AND CURRENT ROW)
        )
        SELECT date, code,
               CASE WHEN n_gap >= 15 AND vol_20 > 0 THEN gap_adj_20 / (vol_20 / 100.0) END AS gap_vol_adj_20,
               CASE WHEN n_gap >= 15 THEN gap_persistence_20 END AS gap_persistence_20,
               CASE WHEN n_open >= 15 THEN intraday_weak_20 END AS intraday_weak_20,
               CASE WHEN n_ov >= 15 THEN open_vol_corr_20 END AS open_vol_corr_20
        FROM roll
        WHERE date IN ({me})
        ORDER BY date, code
    """


def build_new_signals(as_of: str | None = None, codes: list[str] | None = None,
                      month_ends: list[str] | None = None, log=print) -> pd.DataFrame:
    t0 = time.time()
    me = month_ends or _month_ends_panel()
    con = _connect()
    try:
        df = con.execute(_new_signal_sql(as_of, codes, me)).df()
    finally:
        con.close()
    if as_of is None and codes is None:
        NEW_DIR.mkdir(parents=True, exist_ok=True)
        tmp = NEW_SIGNALS.with_suffix(".tmp.parquet")
        df.to_parquet(tmp, index=False, compression="zstd")
        tmp.replace(NEW_SIGNALS)
        log(f"[enhance] new signals rows={len(df)} codes={df['code'].nunique()} dates={df['date'].nunique()} elapsed={time.time() - t0:.1f}s")
    return df


def load_monthly_panel() -> tuple[pd.DataFrame, list[str]]:
    """Eligible month-end panel with existing32 + the 14 input signals."""
    v4.FLOAT_MCAP = REPAIR_FLOAT
    d, me, _ind, _breadth, _fwd = v4._load_monthly(panel=REPAIR_PANEL)
    d = d[(d["date"] >= SAMPLE_START) & (d["date"] <= SAMPLE_END)].copy()
    d = d.sort_values(["date", "code"]).reset_index(drop=True)
    input_cols = [f for f, _, _ in ALL_INPUTS if f not in NEW_SIGNAL_NAMES]
    specs = [
        (EXT2_DIR / "derived6_monthly.parquet", ["gap_open_20"]),
        (EXT1_DIR / "alpha158_monthly.parquet", ["OPEN0", "VWAP0", "SUMP20"]),
        (EXT2_DIR / "user_alpha_monthly.parquet", ["PV_open_gap_1", "Alpha136", "Alpha42", "Alpha54"]),
        (EXT2_DIR / "alpha101_monthly.parquet", ["wq006", "wq014"]),
    ]
    for path, cols in specs:
        if not path.exists():
            raise FileNotFoundError(path)
        part = pd.read_parquet(path, columns=["date", "code", *cols])
        part = part[(part["date"] >= SAMPLE_START) & (part["date"] <= SAMPLE_END)]
        if part.duplicated(["date", "code"]).any():
            raise ValueError(f"duplicate keys in {path}")
        d = d.merge(part, on=["date", "code"], how="left", validate="one_to_one")
    if not NEW_SIGNALS.exists():
        raise FileNotFoundError(f"new signals missing: {NEW_SIGNALS}; run build_new_signals first")
    new = pd.read_parquet(NEW_SIGNALS, columns=["date", "code", *NEW_SIGNAL_NAMES])
    new = new[(new["date"] >= SAMPLE_START) & (new["date"] <= SAMPLE_END)]
    if new.duplicated(["date", "code"]).any():
        raise ValueError("duplicate keys in new signals")
    d = d.merge(new, on=["date", "code"], how="left", validate="one_to_one")
    missing = [f for f, _, _ in ALL_INPUTS if f not in d.columns]
    if missing:
        raise ValueError(f"missing input signals: {missing}")
    return d, me


def _rank01(x) -> pd.Series:
    return pd.to_numeric(x, errors="coerce").rank(pct=True, method="average")


def _oriented_rank(g: pd.DataFrame, f: str) -> pd.Series:
    r = _rank01(g[f]).fillna(0.5)
    return r if INPUT_SIGN[f] > 0 else 1.0 - r


def _residualize(Y: np.ndarray, X: np.ndarray) -> np.ndarray:
    A = np.column_stack([np.ones(len(X)), X])
    Q, _ = np.linalg.qr(A, mode="reduced")
    return Y - Q @ (Q.T @ Y)


def _corr(a: np.ndarray, b: np.ndarray) -> float | None:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 50:
        return None
    if np.std(a[ok]) <= 0 or np.std(b[ok]) <= 0:
        return None
    v = float(np.corrcoef(a[ok], b[ok])[0, 1])
    return v if np.isfinite(v) else None


def build_scores(d: pd.DataFrame, log=print) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Compute composites and per-month IC / incremental IC for all candidates."""
    t0 = time.time()
    controls = list(v4.FACTORS) + ["log_float_mcap"]
    ic_rows = []
    score_parts = []
    coverage = {f: [] for f, _, _ in ALL_INPUTS}
    ic_names = COMPOSITES + [f for f, _, _ in ALL_INPUTS]
    for dt, g in d.groupby("date", sort=True):
        g = g.reset_index(drop=True)
        n = len(g)
        y = pd.to_numeric(g["fwd_20"], errors="coerce")
        yr = _rank01(y).to_numpy(dtype=float)
        valid = np.isfinite(y.to_numpy(dtype=float))
        # Controls: existing 32 + log float mcap, all ranked cross-sectionally.
        X = np.column_stack([_rank01(g[f]).fillna(0.5).to_numpy(dtype=float) for f in v4.FACTORS])
        lm = np.log(pd.to_numeric(g["float_mcap"], errors="coerce"))
        X = np.column_stack([X, _rank01(lm).fillna(0.5).to_numpy(dtype=float)])
        orient = {}
        for f, _, _ in ALL_INPUTS:
            orient[f] = _oriented_rank(g, f).to_numpy(dtype=float)
            coverage[f].append(float(pd.to_numeric(g[f], errors="coerce").notna().mean()))
        gap_orig = (orient["gap_open_20"] + orient["PV_open_gap_1"]) / 2.0
        intraday_orig = (orient["OPEN0"] + orient["VWAP0"] + orient["SUMP20"]) / 3.0
        volprice_orig = (orient["wq006"] + orient["wq014"] + orient["Alpha136"]
                         + orient["Alpha42"] + orient["Alpha54"]) / 5.0
        wqpair = (orient["wq014"] + orient["Alpha136"]) / 2.0
        gap_E = (orient["gap_open_20"] + orient["PV_open_gap_1"]
                 + orient["gap_vol_adj_20"] + orient["gap_persistence_20"]) / 4.0
        intraday_E = (orient["OPEN0"] + orient["VWAP0"] + orient["intraday_weak_20"]
                      + orient["SUMP20"]) / 4.0
        volprice_E = (orient["wq006"] + wqpair + orient["Alpha42"] + orient["Alpha54"]
                      + orient["open_vol_corr_20"]) / 5.0
        b0_raw = (orient["gap_open_20"] + orient["PV_open_gap_1"] + orient["OPEN0"] + orient["VWAP0"]
                  + orient["SUMP20"] + orient["wq006"] + orient["wq014"] + orient["Alpha136"]
                  + orient["Alpha42"] + orient["Alpha54"]) / 10.0
        e1 = (gap_E + intraday_E + volprice_E) / 3.0
        b0_res = _residualize(b0_raw, X)
        e2 = (_residualize(gap_E, X) + _residualize(intraday_E, X) + _residualize(volprice_E, X)) / 3.0
        comp = {"B0_raw": b0_raw, "B0_res": b0_res, "E1_family": e1, "E2_family_res": e2}
        for name in COMPOSITES:
            s = comp[name]
            if not np.isfinite(s).all():
                s = np.where(np.isfinite(s), s, 0.0)
            sr = pd.Series(s).rank(pct=True, method="average").to_numpy(dtype=float)
            ic = _corr(sr[valid], yr[valid])
            sres = _residualize(sr[valid], X[valid])
            yres = _residualize(yr[valid], X[valid])
            inc = _corr(sres, yres)
            ic_rows.append({"date": dt, "signal": name, "n": int(valid.sum()),
                            "rank_ic": ic, "incremental_ic": inc})
        for f, _, _ in ALL_INPUTS:
            s = orient[f]
            ic = _corr(s[valid], yr[valid])
            sres = _residualize(s[valid], X[valid])
            yres = _residualize(yr[valid], X[valid])
            inc = _corr(sres, yres)
            ic_rows.append({"date": dt, "signal": f, "n": int(valid.sum()),
                            "rank_ic": ic, "incremental_ic": inc})
        score_parts.append(pd.DataFrame({
            "date": dt, "code": g["code"].astype(str).to_numpy(),
            **{k: comp[k] for k in COMPOSITES},
        }))
    scores = pd.concat(score_parts, ignore_index=True)
    ic = pd.DataFrame(ic_rows)
    cov = {f: round(float(np.mean(v)), 4) if v else 0.0 for f, v in coverage.items()}
    log(f"[enhance] scores rows={len(scores)} ic_records={len(ic)} elapsed={time.time() - t0:.1f}s")
    return scores, ic, {"coverage": cov, "ic_names": ic_names}


def _stats(ic: pd.DataFrame) -> dict:
    out = {}
    for name, g in ic.groupby("signal", sort=False):
        r = g["rank_ic"].dropna().to_numpy()
        inc = g["incremental_ic"].dropna().to_numpy()
        def _mean_t(a):
            if len(a) == 0:
                return {"mean": None, "t": None, "block_p": None, "positive_rate": None, "n": 0}
            sd = float(np.std(a, ddof=1)) if len(a) > 1 else np.nan
            t = float(np.mean(a) / sd * np.sqrt(len(a))) if np.isfinite(sd) and sd > 0 else None
            return {"mean": round(float(np.mean(a)), 5), "t": round(t, 2) if t is not None else None,
                    "block_p": _block_bootstrap_p(a, block=4) if len(a) >= 8 else None,
                    "positive_rate": round(float(np.mean(a > 0)), 3), "n": int(len(a))}
        rr = _mean_t(r); ii = _mean_t(inc)
        early = g[g["date"] <= "2022-12-31"]["incremental_ic"].dropna()
        late = g[g["date"] >= "2023-01-01"]["incremental_ic"].dropna()
        out[name] = {
            "mean_ic": rr["mean"], "ic_t": rr["t"], "ic_block_p": rr["block_p"],
            "ic_positive_rate": rr["positive_rate"], "n_ic": rr["n"],
            "incremental_ic": ii["mean"], "incremental_t": ii["t"], "incremental_block_p": ii["block_p"],
            "incremental_positive_rate": ii["positive_rate"], "n_incremental": ii["n"],
            "incremental_early": round(float(early.mean()), 5) if len(early) else None,
            "incremental_late": round(float(late.mean()), 5) if len(late) else None,
        }
    return out


def _dsr_versions(net: np.ndarray) -> dict:
    out = {}
    for label, n in (("n_trials_8", TRIALS_NEW), ("n_trials_102", DSR_TRIALS)):
        try:
            r = deflated_sharpe_ratio(net, n_trials=n)
            v = r.get("dsr", np.nan)
            out[label] = round(float(v), 3) if np.isfinite(v) else None
        except Exception:
            out[label] = None
    return out


def run_portfolio(d: pd.DataFrame, me: list[str], scores: pd.DataFrame, log=print) -> tuple[dict, dict, pd.DataFrame, pd.DataFrame]:
    t0 = time.time()
    if not V6_REPAIRED_SELECTIONS.exists():
        raise FileNotFoundError(V6_REPAIRED_SELECTIONS)
    old_defaults = v4._load_total_return_index.__defaults__
    v4._load_total_return_index.__defaults__ = (REPAIR_PANEL, "2022-12-01")
    v4._TOTAL_RETURN_INDEX_CACHE.clear()
    try:
        v6_sel = selections_from_v6_csv(V6_REPAIRED_SELECTIONS, cycle="quarterly")
        v6_frames, v6_base = {}, {}
        for profile in ("high", "balanced"):
            frame, base = backtest_selections(d, me, v6_sel[profile])
            base = dict(base)
            base["dsr"] = _dsr_versions(frame["net"].to_numpy())
            base["concentration"] = _concentration(v6_sel[profile], d)
            v6_frames[profile] = frame
            v6_base[f"v6_{profile}"] = base
        # v6 benchmark check against repaired v6 report.
        published = json.loads(V6_REPAIRED_JSON.read_text(encoding="utf-8"))
        check = {}
        for profile in ("high", "balanced"):
            name = f"quarterly_{profile}"
            ours = v6_base[f"v6_{profile}"]["all"]["cagr"]
            ref = published["variants"][name]["all"]["cagr"]
            check[profile] = {"ours_cagr": round(float(ours), 6), "repaired_v6_cagr": round(float(ref), 6),
                              "abs_diff": round(abs(float(ours) - float(ref)), 8)}

        profiles = {"high": {"max_stock": 0.20, "max_industry": 0.80},
                    "balanced": {"max_stock": 0.10, "max_industry": 0.35}}
        signal_dates = _signals(me, "quarterly")
        strategies, frames, comparisons = {}, {}, {}
        picks_rows = []
        for variant in COMPOSITES:
            for profile, pcfg in profiles.items():
                key = f"{variant}_{profile}"
                rows = []
                for sig in signal_dates:
                    day = d[d["date"] == sig].copy()
                    sc = scores[scores["date"] == sig][["code", variant]].rename(columns={variant: "sig_score"})
                    day = day.merge(sc, on="code", how="left", validate="one_to_one")
                    _pool, picks = v4._score_and_select(
                        day, sig, [{"factor": "sig_score", "sign": 1, "weight": 1.0}],
                        universe_top=250, hold_n=30, universe_col="float_mcap",
                        neutralize_industry=False, apply_caps=True,
                        max_stock_weight=pcfg["max_stock"], max_industry_weight=pcfg["max_industry"],
                    )
                    if picks.empty:
                        raise ValueError(f"no picks for {key} {sig}")
                    codes = picks["code"].astype(str).tolist()
                    weights = dict(zip(codes, picks["weight"].astype(float)))
                    rows.append({"profile": profile, "variant": variant, "signal_date": sig,
                                 "picks": codes, "weights": weights})
                    picks_rows.append({"strategy": key, "signal_date": sig, "picks": "|".join(codes),
                                       "weights": json.dumps(weights, ensure_ascii=False),
                                       "n_picks": len(codes)})
                selections = pd.DataFrame(rows).sort_values("signal_date").reset_index(drop=True)
                frame, base = backtest_selections(d, me, selections)
                base = dict(base)
                base["dsr"] = _dsr_versions(frame["net"].to_numpy())
                base["concentration"] = _concentration(selections, d)
                strategies[key] = base
                frames[key] = frame
        for key, frame in frames.items():
            _, profile = key.rsplit("_", 1)
            m_key = f"v6_{profile}"
            a = frame[["signal_date", "return_year", "net", "pool", "hs300"]].rename(columns={"net": "enh_net"})
            b = v6_frames[profile][["signal_date", "net"]].rename(columns={"net": "v6_net"})
            pair = a.merge(b, on="signal_date", how="inner").sort_values("signal_date")
            diff = (pair["enh_net"] - pair["v6_net"]).to_numpy(dtype=float)
            pair["diff"] = diff
            comparisons[key] = {
                "benchmark": m_key, "periods": int(len(diff)),
                "mean_delta_net": round(float(diff.mean()), 5) if len(diff) else None,
                "win_vs_v6": round(float((diff > 0).mean()), 3) if len(diff) else None,
                "delta_t": round(float(diff.mean() / diff.std(ddof=1) * np.sqrt(len(diff))), 2)
                if len(diff) > 1 and diff.std(ddof=1) > 0 else None,
                "delta_block_p": _block_bootstrap_p(diff, block=4) if len(diff) >= 8 else None,
                "delta_by_return_year": {str(y): round(float(g["diff"].mean()), 5) for y, g in pair.groupby("return_year")},
                "enh_minus_v6_cagr_pp": round(float(strategies[key]["all"]["cagr"] - v6_base[m_key]["all"]["cagr"]) * 100, 2),
            }
        trade_rows = []
        for key, frame in frames.items():
            x = frame.copy(); x.insert(0, "strategy", key); trade_rows.append(x)
        for profile in ("high", "balanced"):
            x = v6_frames[profile].copy(); x.insert(0, "strategy", f"v6_{profile}"); trade_rows.append(x)
        trades = pd.concat(trade_rows, ignore_index=True)
        picks = pd.DataFrame(picks_rows)
        log(f"[enhance] portfolios done elapsed={time.time() - t0:.1f}s")
        return {"v6_benchmark_check": check, "strategies": {**v6_base, **strategies}, "comparisons": comparisons}, v6_frames, picks, trades
    finally:
        v4._load_total_return_index.__defaults__ = old_defaults
        v4._TOTAL_RETURN_INDEX_CACHE.clear()


def causality_audit(log=print) -> dict:
    """Recompute the 4 new signals for sample stocks at two cutoffs with bars <= cutoff."""
    stored = pd.read_parquet(NEW_SIGNALS)
    out = {}
    for cutoff in TRUNC_CUTOFFS:
        got = build_new_signals(as_of=cutoff, codes=TRUNC_SAMPLE, month_ends=[cutoff])
        got = got.set_index("code").reindex(TRUNC_SAMPLE)
        ref = stored[(stored["date"] == cutoff) & stored["code"].isin(TRUNC_SAMPLE)].set_index("code").reindex(TRUNC_SAMPLE)
        diffs = {}
        mismatch = 0
        for f in NEW_SIGNAL_NAMES:
            a = ref[f].to_numpy(dtype=float); b = got[f].to_numpy(dtype=float)
            ok = np.isfinite(a) & np.isfinite(b)
            mismatch += int((~ok).sum())
            d = np.abs(a[ok] - b[ok]) if ok.any() else np.array([0.0])
            diffs[f] = {"max_abs": float(d.max()), "n": int(ok.sum())}
        mx = max(v["max_abs"] for v in diffs.values())
        out[cutoff] = {"codes": TRUNC_SAMPLE, "finite_mismatch": int(mismatch), "max_abs": mx,
                       "details": diffs, "pass": bool(mismatch == 0 and mx < 1e-6)}
        log(f"[enhance] causality {cutoff} pass={out[cutoff]['pass']} max_abs={mx:.3g}")
    return {"new_signals": out, "pass": all(v["pass"] for v in out.values())}


def main() -> int:
    t0 = time.time()
    if not NEW_SIGNALS.exists():
        build_new_signals()
    d, me = load_monthly_panel()
    print(f"[enhance] panel rows={len(d)} dates={d['date'].nunique()} elapsed={time.time() - t0:.1f}s", flush=True)
    scores, ic, meta = build_scores(d)
    stats = _stats(ic)
    ic.to_csv(OUT_IC, index=False, encoding="utf-8-sig")
    causality = causality_audit()
    port, v6_frames, picks, trades = run_portfolio(d, me, scores)
    picks.to_csv(OUT_PICKS, index=False, encoding="utf-8-sig")
    trades.to_csv(OUT_TRADES, index=False, encoding="utf-8-sig")

    e2 = stats[PRIMARY]
    base_names = ["B0_raw", "B0_res", "E1_family"]
    primary_success = bool(
        e2["incremental_ic"] is not None and
        all(e2["incremental_ic"] > (stats[n]["incremental_ic"] if stats[n]["incremental_ic"] is not None else -9)
            for n in base_names) and
        e2["incremental_ic"] > BEST_SINGLE_INCREMENTAL
    )
    payload = {
        "schema": "signal_enhance_study_v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "protocol": PROTOCOL,
        "data": {"panel": str(REPAIR_PANEL), "new_signals": str(NEW_SIGNALS),
                 "sample": [SAMPLE_START, SAMPLE_END], "n_rows": int(len(d)),
                 "n_dates": int(d["date"].nunique()), "label": "fwd_20", "return_label": "daily fwd_1 compounded"},
        "signals": {
            "original_inputs": [{"factor": f, "sign": s, "family": fam} for f, s, fam in ORIGINAL_INPUTS],
            "new_inputs": [{"factor": f, "sign": s, "family": fam} for f, s, fam in NEW_INPUTS],
            "composites": {
                "B0_raw": "equal-weight oriented rank mean of 10 original inputs (includes near-duplicates)",
                "B0_res": "B0_raw residualised on existing32 + log_float_mcap",
                "E1_family": "3 family means (gap/intraday/volprice; includes 4 new signals and dedup) equal-weighted",
                "E2_family_res": "each family score residualised on existing32 + log_float_mcap, then equal-weighted (primary)",
            },
            "weights": "fixed equal weights; signs fixed from prior exploratory audit; no fitted weights",
            "residual_controls": "existing 32 fullA factors + log_float_mcap, cross-sectional pct ranks",
        },
        "signal_stats": stats,
        "coverage": meta["coverage"],
        "primary_signal": PRIMARY,
        "best_single_incremental_reference": BEST_SINGLE_INCREMENTAL,
        "primary_signal_success": primary_success,
        "causality_audit": causality,
        "portfolio": port,
        "caveats": [
            "Exploratory/post-hoc: signs and family definitions were motivated by the prior fullA_repair audit of 2020-2026; not a clean OOS.",
            "2023-2026 has been repeatedly observed; 2027 reserved. No promotion, no v6 change, whitelist empty.",
            "Equal weights fixed ex ante; no parameter scan. New signals are 20-day causal daily aggregates sampled at month end.",
            "No intraday/order-book/tape data; labels overlap (20 trading days); static industry for caps only.",
            "Portfolio is pure signal composite under v6 construction; no v6 + signal overlay, leverage or timing.",
            "20-day window missing min count 15 for new signals; missing/new signal ranks filled 0.5.",
            "trial counts: 4 composites x 2 profiles = 8 new strategies; DSR also reports conservative n=102.",
        ],
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print(f"[enhance] saved {OUT_JSON}; primary_success={primary_success}; E2 inc={e2['incremental_ic']} elapsed={time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
