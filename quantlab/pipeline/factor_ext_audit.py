"""Audit the full-A Alpha158 + announcement factor extension.

Descriptive full-A monthly research audit (2020-01..2026-11): coverage, rank IC,
BH-FDR, correlation with the existing 32 fullA_v2 factors, and incremental IC
after projecting on those 32 factors.  Nothing here is a whitelist or a clean OOS.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from ..alpha158 import ALPHA158_DEFS
from ..core.paths import REPORTS
from .composite_enhance_v4 import FACTORS, _block_bootstrap_p, _bh, _load_monthly
from .factor_ext import (
    ALPHA158_NAMES,
    ALPHA158_SUBFAMILY,
    ANN_DEFS,
    ANN_FEATURES,
    NEW_FEATURES,
    load_alpha158,
    load_announcement,
)

OUT_JSON = REPORTS / "factor_library_ext_v1.json"
OUT_CSV = REPORTS / "factor_library_ext_ic.csv"
OUT_SERIES = REPORTS / "factor_library_ext_ic_series.csv"
PERIODS = {"full": ("2020-01-01", "2026-11-30"),
           "early_2020_2022": ("2020-01-01", "2022-12-31"),
           "late_2023_2026": ("2023-01-01", "2026-11-30")}
MIN_N = 200


def _subfamily(name: str) -> str:
    return ALPHA158_SUBFAMILY.get(name, "announcement")


def _source(name: str) -> str:
    return "qlib_alpha158_fullA_v1" if name in ALPHA158_NAMES else "announcement_pit_v1"


def load_panel() -> tuple[pd.DataFrame, list[str]]:
    d, me, _ind, _breadth, _fwd = _load_monthly()
    d = d[(d["date"] >= "2020-01-01") & (d["date"] <= "2026-11-30")].copy()
    alpha = load_alpha158()
    ann = load_announcement()
    alpha = alpha[alpha["date"] >= "2020-01-01"]
    ann = ann[ann["date"] >= "2020-01-01"]
    d = d.merge(alpha, on=["date", "code"], how="left", validate="one_to_one")
    d = d.merge(ann, on=["date", "code"], how="left", validate="one_to_one")
    missing = [f for f in NEW_FEATURES if f not in d.columns]
    if missing:
        raise ValueError(f"missing new factor columns: {missing[:5]}")
    return d, me


def _monthly_ic_series(d: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    records = []
    for dt, g in d.groupby("date", sort=True):
        if len(g) < MIN_N:
            continue
        y = pd.to_numeric(g["fwd_20"], errors="coerce")
        ok_y = y.notna()
        if ok_y.sum() < MIN_N:
            continue
        y_ok = y[ok_y]
        for f in features:
            x = pd.to_numeric(g.loc[ok_y, f], errors="coerce")
            ok = x.notna()
            if ok.sum() < max(MIN_N, int(0.5 * ok_y.sum())):
                continue
            xv = x[ok]
            yv = y_ok[ok]
            if xv.nunique() < 2 or yv.nunique() < 2:
                continue
            ic = float(xv.rank(pct=True).corr(yv.rank(pct=True)))
            if np.isfinite(ic):
                records.append({"date": dt, "factor": f, "ic": ic, "n": int(ok.sum())})
    return pd.DataFrame(records)


def _coverage(d: pd.DataFrame, features: list[str]) -> dict:
    out = {}
    for label, (start, end) in PERIODS.items():
        x = d[(d["date"] >= start) & (d["date"] <= end)]
        out[label] = {f: round(float(pd.to_numeric(x[f], errors="coerce").notna().mean()), 4) for f in features}
    return out


def _feature_stats(ic: pd.DataFrame, features: list[str]) -> dict:
    out = {}
    for label in PERIODS:
        rows = []
        for f in features:
            x = ic[(ic["factor"] == f)]
            if label != "full":
                start, end = PERIODS[label]
                x = x[(x["date"] >= start) & (x["date"] <= end)]
            vals = x["ic"].to_numpy(dtype=float)
            if len(vals) == 0:
                rows.append({"factor": f, "n": 0, "mean_ic": None, "t": None, "p": None, "block_p": None, "positive_rate": None})
                continue
            mean = float(np.mean(vals)); sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan
            t = float(mean / sd * np.sqrt(len(vals))) if np.isfinite(sd) and sd > 0 else np.nan
            p = float(2 * norm.sf(abs(t))) if np.isfinite(t) else np.nan
            rows.append({"factor": f, "n": int(len(vals)), "mean_ic": mean, "t": t, "p": p,
                         "block_p": _block_bootstrap_p(vals, block=4) if len(vals) >= 8 else None,
                         "positive_rate": float(np.mean(vals > 0))})
        frame = pd.DataFrame(rows)
        if frame["p"].notna().any():
            idx = frame.index[frame["p"].notna()]
            frame.loc[idx, "q"] = _bh(frame.loc[idx, "p"].to_numpy())
        else:
            frame["q"] = np.nan
        out[label] = frame.set_index("factor").to_dict("index")
    return out


def _corr_and_incremental(d: pd.DataFrame, features: list[str]) -> tuple[dict, dict]:
    """Average |corr| with existing 32 factors; residual IC after projecting on them."""
    corr_abs = {f: [] for f in features}
    inc = {f: [] for f in features}
    for _dt, g in d.groupby("date", sort=True):
        if len(g) < MIN_N:
            continue
        y = pd.to_numeric(g["fwd_20"], errors="coerce")
        g = g[y.notna()].copy()
        if len(g) < MIN_N:
            continue
        yr = pd.to_numeric(g["fwd_20"], errors="coerce").rank(pct=True).to_numpy(dtype=float)
        X = g[FACTORS].apply(pd.to_numeric, errors="coerce").rank(pct=True).fillna(0.5).to_numpy(dtype=float)
        Y = g[features].apply(pd.to_numeric, errors="coerce").rank(pct=True).fillna(0.5).to_numpy(dtype=float)
        xs = (X - X.mean(axis=0)) / np.where(X.std(axis=0, ddof=1) > 0, X.std(axis=0, ddof=1), 1.0)
        ys = (Y - Y.mean(axis=0)) / np.where(Y.std(axis=0, ddof=1) > 0, Y.std(axis=0, ddof=1), 1.0)
        C = (ys.T @ xs) / max(1, len(g) - 1)
        for j, f in enumerate(features):
            corr_abs[f].append(float(np.mean(np.abs(C[j]))))
        A = np.column_stack([np.ones(len(g)), X])
        Q, _ = np.linalg.qr(A, mode="reduced")
        Yres = Y - Q @ (Q.T @ Y)
        yres = yr - Q @ (Q.T @ yr)
        sd_y = float(np.std(yres, ddof=1))
        if sd_y <= 0:
            continue
        sd = np.std(Yres, axis=0, ddof=1)
        ok = sd > 0
        ic = np.full(len(features), np.nan)
        if ok.any():
            ic[ok] = ((Yres[:, ok] - Yres[:, ok].mean(axis=0)) * (yres - yres.mean())[:, None]).sum(axis=0) / (
                (len(g) - 1) * sd[ok] * sd_y)
        for j, f in enumerate(features):
            if np.isfinite(ic[j]):
                inc[f].append(float(ic[j]))
    corr = {f: round(float(np.mean(v)), 4) if v else None for f, v in corr_abs.items()}
    incremental = {}
    for f, vals in inc.items():
        a = np.asarray(vals, dtype=float)
        if len(a) == 0:
            incremental[f] = {"mean_ic": None, "t": None, "n": 0}
        else:
            sd = float(np.std(a, ddof=1)) if len(a) > 1 else np.nan
            incremental[f] = {"mean_ic": round(float(a.mean()), 5), "n": int(len(a)),
                              "t": round(float(a.mean() / sd * np.sqrt(len(a))), 2) if np.isfinite(sd) and sd > 0 else None}
    return corr, incremental


def truncation_audit(d: pd.DataFrame) -> dict:
    """Recompute Alpha158 for sample stocks with bars truncated at cutoff.

    The same audit checks announcement features by recomputing events <= cutoff;
    here we verify the stored values against a small independent recomputation
    for the same sample stocks and cutoff.
    """
    from .factor_ext import _alpha158_batch, _month_ends_from_dates, load_adjusted_bars

    sample = ["sh.600519", "sz.000001", "sh.601398", "sz.300750", "sz.002130"]
    cutoffs = ["2022-12-30", "2025-06-30"]
    stored = load_alpha158()
    out = {"alpha158": {}, "announcement": {}}
    for cutoff in cutoffs:
        bars = load_adjusted_bars(as_of=cutoff)
        sub = bars[bars["code"].isin(sample)]
        # The cutoff must itself be a month end in the sample panel; use only
        # dates in the sample month-end set so the comparison is like-for-like.
        month_ends = [cutoff]
        rec = _alpha158_batch(sub, sample, month_ends)
        ref = stored[(stored["date"] == cutoff) & (stored["code"].isin(sample))].set_index("code")
        got = rec.set_index("code").reindex(ref.index)
        diffs = {}
        for f in ALPHA158_NAMES:
            a = ref[f].to_numpy(dtype=float); b = got[f].to_numpy(dtype=float)
            ok = np.isfinite(a) & np.isfinite(b)
            if not ok.all():
                diffs[f] = {"n_finite_mismatch": int((~ok).sum())}
            else:
                diffs[f] = {"max_abs": float(np.max(np.abs(a - b))) if len(a) else 0.0}
        mx = max((v.get("max_abs", 0.0) for v in diffs.values()), default=0.0)
        mismatch = sum(v.get("n_finite_mismatch", 0) for v in diffs.values())
        out["alpha158"][cutoff] = {"codes": sample, "max_abs": mx, "finite_mismatch": int(mismatch),
                                    "pass": bool(mismatch == 0 and mx < 1e-5)}
        # Announcement: recompute with events effective <= cutoff from the source
        # file and compare the cutoff row with the stored monthly panel.
        import duckdb
        from .factor_ext import FULLA_PANEL, FUNDAMENTALS, _code_from_code6
        con = duckdb.connect()
        try:
            ev = con.execute(f"""
                SELECT code6, report_date, effective_date FROM read_parquet('{FUNDAMENTALS.as_posix()}')
                WHERE effective_date IS NOT NULL AND effective_date <= '{cutoff}'
            """).df()
            trade = [str(x[0]) for x in con.execute(
                f"SELECT DISTINCT date FROM read_parquet('{FULLA_PANEL.as_posix()}') "
                f"WHERE date <= '{cutoff}' ORDER BY date"
            ).fetchall()]
        finally:
            con.close()
        ev["code"] = ev["code6"].astype(str).str.zfill(6).map(_code_from_code6)
        ev = ev[ev["code"].isin(sample)].copy()
        ev["eff"] = pd.to_datetime(ev["effective_date"]); ev["rep"] = pd.to_datetime(ev["report_date"])
        trade_idx = pd.Series(np.arange(len(trade)), index=pd.to_datetime(trade))
        ti = int(trade_idx[pd.Timestamp(cutoff)])
        ann_ref = load_announcement()
        ann_ref = ann_ref[(ann_ref["date"] == cutoff) & (ann_ref["code"].isin(sample))].set_index("code")
        ann_diffs = []
        for code, g in ev.groupby("code"):
            if code not in ann_ref.index or not len(g):
                continue
            g = g.sort_values(["effective_date", "report_date"])
            eff_idx = np.searchsorted(pd.to_datetime(trade).to_numpy(), g["eff"].to_numpy(), side="left")
            vis = eff_idx <= ti
            if not vis.any():
                continue
            g = g[vis]; eff_idx = eff_idx[vis]
            pos = len(g) - 1
            age = float(ti - eff_idx[pos])
            ref = ann_ref.loc[code]
            ann_diffs.append({"code": code, "age": age, "stored_age": float(ref["ann_age_td"]) if pd.notna(ref["ann_age_td"]) else None,
                              "count60": float(((eff_idx >= ti - 59) & (eff_idx <= ti)).sum()),
                              "stored_count60": float(ref["ann_count_60"]) if pd.notna(ref["ann_count_60"]) else None})
        out["announcement"][cutoff] = {"sample_checked": len(ann_diffs), "details": ann_diffs,
                                        "pass": bool(all(abs(x["age"] - (x["stored_age"] if x["stored_age"] is not None else np.nan)) < 1e-9 and
                                                         abs(x["count60"] - x["stored_count60"]) < 1e-9 for x in ann_diffs))}
    return out


def main() -> int:
    t0 = time.time()
    d, _me = load_panel()
    print(f"[factor-audit] panel rows={len(d)} dates={d['date'].nunique()} elapsed={time.time() - t0:.1f}s", flush=True)
    ic = _monthly_ic_series(d, NEW_FEATURES)
    print(f"[factor-audit] IC records={len(ic)} elapsed={time.time() - t0:.1f}s", flush=True)
    stats = _feature_stats(ic, NEW_FEATURES)
    cov = _coverage(d, NEW_FEATURES)
    corr, inc = _corr_and_incremental(d, NEW_FEATURES)
    print(f"[factor-audit] corr/incremental done elapsed={time.time() - t0:.1f}s", flush=True)
    trunc = truncation_audit(d)
    print(f"[factor-audit] truncation done elapsed={time.time() - t0:.1f}s", flush=True)

    rows = []
    for f in NEW_FEATURES:
        full = stats["full"][f]; early = stats["early_2020_2022"][f]; late = stats["late_2023_2026"][f]
        candidate = bool(
            (cov["full"][f] or 0) >= 0.80 and full["mean_ic"] is not None and abs(full["mean_ic"]) >= 0.01
            and full.get("q") is not None and np.isfinite(full["q"]) and full["q"] <= 0.10
            and early["mean_ic"] is not None and late["mean_ic"] is not None
            and np.sign(early["mean_ic"]) == np.sign(late["mean_ic"]) and np.sign(full["mean_ic"]) != 0
        )
        definition = next((x for x in ALPHA158_DEFS + ANN_DEFS if x["name"] == f), None)
        rows.append({
            "factor": f, "source": _source(f), "subfamily": _subfamily(f),
            "label": definition["label"] if definition else f,
            "formula": definition["formula"] if definition else "",
            "coverage_full": cov["full"][f], "coverage_early": cov["early_2020_2022"][f], "coverage_late": cov["late_2023_2026"][f],
            "mean_ic_full": full["mean_ic"], "t_full": full["t"], "p_full": full["p"], "q_full": full.get("q"),
            "block_p_full": full["block_p"], "positive_rate_full": full["positive_rate"], "n_full": full["n"],
            "mean_ic_early": early["mean_ic"], "mean_ic_late": late["mean_ic"],
            "t_early": early["t"], "t_late": late["t"],
            "q_early": early.get("q"), "q_late": late.get("q"),
            "mean_abs_corr_existing32": corr[f],
            "incremental_ic_full": inc[f]["mean_ic"], "incremental_t": inc[f]["t"], "incremental_n": inc[f]["n"],
            "candidate": candidate,
        })
    frame = pd.DataFrame(rows)
    candidates = frame[frame["candidate"]].sort_values("mean_ic_full", key=lambda s: s.abs(), ascending=False)
    sub_summary = {}
    for sf, g in frame.groupby("subfamily"):
        sub_summary[sf] = {"factors": int(len(g)), "coverage_mean": round(float(g["coverage_full"].mean()), 3),
                           "candidates": int(g["candidate"].sum()),
                           "abs_ic_mean": round(float(g["mean_ic_full"].abs().mean()), 4)}
    payload = {
        "schema": "factor_library_ext_v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "periods": PERIODS,
        "n_features": len(NEW_FEATURES),
        "n_alpha158": len(ALPHA158_NAMES), "n_announcement": len(ANN_FEATURES),
        "note": "Descriptive full-A monthly audit; 20-day labels overlap; BH q uses normal t p-values; not OOS and not a whitelist.",
        "candidate_rule": "coverage_full>=0.80, |mean_ic_full|>=0.01, q_full<=0.10, early/late IC same sign (and full IC != 0)",
        "candidate_count": int(len(candidates)),
        "candidates": candidates.to_dict("records"),
        "subfamily_summary": sub_summary,
        "top_abs_ic": frame.sort_values("mean_ic_full", key=lambda s: s.abs(), ascending=False).head(20).to_dict("records"),
        "truncation_audit": trunc,
        "coverage": cov,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    frame.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    ic.to_csv(OUT_SERIES, index=False, encoding="utf-8-sig")
    print(f"[factor-audit] saved {OUT_JSON}; candidates={len(candidates)} elapsed={time.time() - t0:.1f}s", flush=True)
    print(frame.sort_values("mean_ic_full", key=lambda s: s.abs(), ascending=False)[
        ["factor", "subfamily", "coverage_full", "mean_ic_full", "t_full", "q_full", "mean_abs_corr_existing32", "incremental_ic_full", "candidate"]
    ].head(15).to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
