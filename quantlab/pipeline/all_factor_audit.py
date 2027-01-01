"""Audit all 691 full-A monthly factors imported for the all-factor study.

Descriptive full-A monthly research audit (2020-01..2026-11): coverage, rank
IC, BH-FDR, correlation with the existing 32 fullA_v2 factors, and incremental
IC after projecting on those 32 factors.  Also records the 232 catalog entries
that could not be imported and the fullA_v2 null-pctChg adjustment defect.

Nothing here is a whitelist, OOS evidence, or production approval.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import norm

from ..alpha101 import ALPHA_DEFS
from ..core.paths import LAKE, REPORTS
from .all_factor_import import (
    ALPHA101_NAMES,
    ALPHA360_FIELDS,
    ALPHA360_NAMES,
    BARS,
    DERIVED6_NAMES,
    EXT2_DIR,
    user_feature_names,
)
from .composite_enhance_v4 import FACTORS, FACTOR_FAMILY, _bh, _block_bootstrap_p, _load_monthly
from .factor_ext import ALPHA158_DEFS, ALPHA158_NAMES, ALPHA158_SUBFAMILY, ANN_DEFS, ANN_FEATURES

OUT_JSON = REPORTS / "all_factor_audit_v1.json"
OUT_CSV = REPORTS / "all_factor_audit_ic.csv"
OUT_SERIES = REPORTS / "all_factor_audit_ic_series.csv"
EXT1_DIR = LAKE / "factors" / "fullA_ext_v1"
PERIODS = {"full": ("2020-01-01", "2026-11-30"),
           "early_2020_2022": ("2020-01-01", "2022-12-31"),
           "late_2023_2026": ("2023-01-01", "2026-11-30")}
MIN_N = 200
NULL_RETURN_AFFECTED = ["ret_1", "ret_5", "ret_20", "ret_60", "ret_120", "ret_250"]
DERIVED6_LABELS = {
    "mom_12_1": ("12-1月动量（修正复权）", "ret_250 - ret_20，总收益复权，缺失pctChg记0"),
    "trend_align": ("均线趋势一致度", "sum(1[ma20_gap>0], 1[ma60_gap>0], 1[ma200_gap>0])"),
    "vol_ratio": ("短期/长期波动比", "vol_20 / vol_60"),
    "max_ret_20": ("20日最大单日收益", "max(pctChg, 20行窗口)"),
    "limit_up_20": ("20日涨停占比", "avg(pctChg >= 9.5, 20行窗口)"),
    "gap_open_20": ("20日平均跳空", "avg(open/preclose - 1, 20行窗口)"),
}


def _metadata() -> dict[str, dict]:
    reg = json.loads((LAKE / "factors" / "FACTOR_REGISTRY.json").read_text(encoding="utf-8"))
    by_id = {e["id"]: e for e in reg["factors"]}
    meta = {}
    for f in FACTORS:
        e = by_id.get(f, {})
        meta[f] = {"label": e.get("label", f), "formula": e.get("formula", ""),
                   "subfamily": FACTOR_FAMILY.get(f, "existing")}
    for d in ALPHA158_DEFS:
        meta[d["name"]] = {"label": d["label"], "formula": d["formula"], "subfamily": ALPHA158_SUBFAMILY[d["name"]]}
    for d in ANN_DEFS:
        meta[d["name"]] = {"label": d["label"], "formula": d["formula"], "subfamily": "announcement"}
    for field in ALPHA360_FIELDS:
        for lag in range(60):
            name = f"q360_{field}_{lag:02d}"
            meta[name] = {"label": f"Alpha360 {field} lag {lag:02d}",
                          "formula": f"total-return adjusted {field}[t-{lag}] (month-end snapshot)",
                          "subfamily": f"alpha360_{field}"}
    for n in user_feature_names():
        meta[n] = {"label": n, "formula": "user_alpha_v1 daily cache, month-end value",
                   "subfamily": "user_alpha191" if n.startswith("Alpha") else "user_pv"}
    wq = {d["code"].lower(): d for d in ALPHA_DEFS}
    for n in ALPHA101_NAMES:
        d = wq[n]
        meta[n] = {"label": d["label"], "formula": d["formula"], "subfamily": "worldquant_alpha101"}
    for n in DERIVED6_NAMES:
        label, formula = DERIVED6_LABELS[n]
        meta[n] = {"label": label, "formula": formula, "subfamily": "derived6"}
    return meta


def _batches() -> list[dict]:
    batches = []
    batches.append({"name": "existing32", "source": "existing_fullA_v2", "cols": list(FACTORS), "path": None})
    batches.append({"name": "derived6", "source": "derived6_fullA_v2", "cols": DERIVED6_NAMES,
                    "path": EXT2_DIR / "derived6_monthly.parquet"})
    batches.append({"name": "alpha101", "source": "worldquant_alpha101_impl", "cols": ALPHA101_NAMES,
                    "path": EXT2_DIR / "alpha101_monthly.parquet"})
    batches.append({"name": "announcement", "source": "announcement_pit_v1", "cols": ANN_FEATURES,
                    "path": EXT1_DIR / "announcement_monthly.parquet"})
    for i in range(0, len(ALPHA158_NAMES), 40):
        batches.append({"name": f"alpha158_{i // 40 + 1}", "source": "qlib_alpha158_impl",
                        "cols": ALPHA158_NAMES[i:i + 40], "path": EXT1_DIR / "alpha158_monthly.parquet"})
    for field in ALPHA360_FIELDS:
        cols = [f"q360_{field}_{lag:02d}" for lag in range(60)]
        batches.append({"name": f"alpha360_{field}", "source": "qlib_alpha360_impl", "cols": cols,
                        "path": EXT2_DIR / "alpha360_monthly.parquet"})
    user = user_feature_names()
    for i in range(0, len(user), 36):
        batches.append({"name": f"user_{i // 36 + 1}", "source": "user_alpha_v1",
                        "cols": user[i:i + 36], "path": EXT2_DIR / "user_alpha_monthly.parquet"})
    return batches


def _fetch_batch(d: pd.DataFrame, batch: dict, keys: pd.MultiIndex) -> tuple[np.ndarray, list[str]]:
    cols = list(batch["cols"])
    if batch["path"] is None:
        return d[cols].to_numpy(dtype=np.float64), cols
    path = Path(batch["path"])
    if not path.exists():
        raise FileNotFoundError(f"missing factor file {path}")
    select = ", ".join(f'"{c}"' for c in cols)
    con = duckdb.connect()
    try:
        con.execute("SET threads=4")
        con.execute("SET memory_limit='1500MB'")
        frame = con.execute(f"""
            SELECT date, code, {select}
            FROM read_parquet('{path.as_posix()}')
            WHERE date BETWEEN '2020-01-01' AND '2026-11-30'
        """).df()
    finally:
        con.close()
    if frame.duplicated(["date", "code"]).any():
        raise ValueError(f"duplicate date/code in {path.name} batch {batch['name']}")
    frame = frame.set_index(["date", "code"]).reindex(keys)
    arr = frame[cols].to_numpy(dtype=np.float64).copy()
    arr[~np.isfinite(arr)] = np.nan
    return arr, cols


def _months(d: pd.DataFrame) -> list[dict]:
    dates = d["date"].to_numpy()
    y = pd.to_numeric(d["fwd_20"], errors="coerce").to_numpy(dtype=float)
    months = []
    for dt in sorted(pd.unique(dates)):
        idx = np.flatnonzero(dates == dt)
        yv = y[idx]
        ok = np.isfinite(yv)
        if ok.sum() < MIN_N:
            continue
        months.append({"date": dt, "idx": idx[ok], "y": yv[ok]})
    return months


def _coverage(arr: np.ndarray, dates: np.ndarray, cols: list[str]) -> dict:
    out = {}
    finite = np.isfinite(arr)
    for label, (start, end) in PERIODS.items():
        mask = (dates >= start) & (dates <= end)
        out[label] = {c: round(float(finite[mask, j].mean()), 4) if mask.any() else None
                      for j, c in enumerate(cols)}
    return out


def _monthly_ic_batch(arr: np.ndarray, months: list[dict], cols: list[str]) -> list[dict]:
    records = []
    for m in months:
        idx = m["idx"]
        yv = m["y"]
        X = arr[idx]
        n_y = len(yv)
        for j, f in enumerate(cols):
            x = X[:, j]
            ok = np.isfinite(x)
            if ok.sum() < max(MIN_N, int(0.5 * n_y)):
                continue
            xr = pd.Series(x[ok]).rank(pct=True, method="average").to_numpy()
            yr = pd.Series(yv[ok]).rank(pct=True, method="average").to_numpy()
            if xr.std() == 0 or yr.std() == 0:
                continue
            ic = float(np.corrcoef(xr, yr)[0, 1])
            if np.isfinite(ic):
                records.append({"date": m["date"], "factor": f, "ic": ic, "n": int(ok.sum())})
    return records


def _projection_months(d: pd.DataFrame, months: list[dict]) -> list[dict]:
    X_existing = d[FACTORS].to_numpy(dtype=float).copy()
    X_existing[~np.isfinite(X_existing)] = np.nan
    out = []
    for m in months:
        rows = m["idx"]
        X = X_existing[rows]
        Xr = pd.DataFrame(X).rank(pct=True, method="average").fillna(0.5).to_numpy()
        sd = Xr.std(axis=0, ddof=1)
        Xs = (Xr - Xr.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
        yr = pd.Series(m["y"]).rank(pct=True, method="average").to_numpy()
        Q, _ = np.linalg.qr(np.column_stack([np.ones(len(rows)), Xr]), mode="reduced")
        out.append({"date": m["date"], "rows": rows, "Xs": Xs, "yr": yr, "Q": Q})
    return out


def _corr_incremental_batch(arr: np.ndarray, proj: list[dict], cols: list[str]) -> tuple[dict, dict]:
    corr_abs = {f: [] for f in cols}
    inc = {f: [] for f in cols}
    for pm in proj:
        Y = arr[pm["rows"]]
        Yr = pd.DataFrame(Y).rank(pct=True, method="average").fillna(0.5).to_numpy()
        sd = Yr.std(axis=0, ddof=1)
        Ys = (Yr - Yr.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
        C = (Ys.T @ pm["Xs"]) / max(1, len(Y) - 1)
        for j, f in enumerate(cols):
            corr_abs[f].append(float(np.mean(np.abs(C[j]))))
        A = pm["Q"]
        Yres = Yr - A @ (A.T @ Yr)
        yres = pm["yr"] - A @ (A.T @ pm["yr"])
        sd_y = float(np.std(yres, ddof=1))
        if sd_y <= 0:
            continue
        sd_r = np.std(Yres, axis=0, ddof=1)
        ok = sd_r > 0
        ic = np.full(len(cols), np.nan)
        if ok.any():
            ic[ok] = ((Yres[:, ok] - Yres[:, ok].mean(axis=0)) * (yres - yres.mean())[:, None]).sum(axis=0) / (
                (len(Y) - 1) * sd_r[ok] * sd_y)
        for j, f in enumerate(cols):
            if np.isfinite(ic[j]):
                inc[f].append(float(ic[j]))
    corr = {f: (round(float(np.mean(v)), 4) if v else None) for f, v in corr_abs.items()}
    incremental = {}
    for f, vals in inc.items():
        a = np.asarray(vals, dtype=float)
        if len(a) == 0:
            incremental[f] = {"mean_ic": None, "t": None, "n": 0}
        else:
            sd = float(np.std(a, ddof=1)) if len(a) > 1 else np.nan
            incremental[f] = {
                "mean_ic": round(float(a.mean()), 5), "n": int(len(a)),
                "t": round(float(a.mean() / sd * np.sqrt(len(a))), 2) if np.isfinite(sd) and sd > 0 else None,
            }
    return corr, incremental


def _period_stats(ic: pd.DataFrame, names: list[str]) -> dict:
    out = {}
    for label, (start, end) in PERIODS.items():
        rows = []
        series: dict[str, np.ndarray] = {}
        for f in names:
            x = ic[ic["factor"] == f]
            if label != "full":
                x = x[(x["date"] >= start) & (x["date"] <= end)]
            x = x.sort_values("date")
            vals = x["ic"].to_numpy(dtype=float)
            if len(vals) == 0:
                rows.append({"factor": f, "n": 0, "mean_ic": None, "t": None, "p": None,
                             "block_p": None, "positive_rate": None})
                continue
            series[f] = vals
            mean = float(np.mean(vals))
            sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan
            t = float(mean / sd * np.sqrt(len(vals))) if np.isfinite(sd) and sd > 0 else np.nan
            p = float(2 * norm.sf(abs(t))) if np.isfinite(t) else np.nan
            rows.append({"factor": f, "n": int(len(vals)), "mean_ic": mean, "t": t, "p": p,
                         "block_p": None,
                         "positive_rate": float(np.mean(vals > 0))})
        frame = pd.DataFrame(rows)
        # Vectorised block bootstrap: the original _block_bootstrap_p re-seeds
        # for every factor, so factors with the same series length share the
        # exact same index draws.  This is identical to the scalar helper but
        # does not spend ~10 minutes in Python loops for 691 x 3 periods.
        block_map = {}
        groups: dict[int, list[tuple[str, np.ndarray]]] = {}
        for f, vals in series.items():
            if len(vals) >= 8 and np.isfinite(vals).all():
                groups.setdefault(len(vals), []).append((f, vals))
        for n, items in groups.items():
            X = np.vstack([v for _f, v in items])
            p_block = _block_p_matrix(X, block=4, reps=1999, seed=20270101)
            for (f, _v), pv in zip(items, p_block):
                block_map[f] = pv
        frame["block_p"] = frame["factor"].map(block_map)
        if frame["p"].notna().any():
            idx = frame.index[frame["p"].notna()]
            frame.loc[idx, "q"] = _bh(frame.loc[idx, "p"].to_numpy())
        else:
            frame["q"] = np.nan
        out[label] = frame.set_index("factor").to_dict("index")
    return out


def _block_p_matrix(X: np.ndarray, block: int = 4, reps: int = 1999, seed: int = 20270101) -> np.ndarray:
    """Vectorised equivalent of composite_enhance_v4._block_bootstrap_p for rows of X."""
    X = np.asarray(X, dtype=float)
    n = X.shape[1]
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    idx = np.empty((reps, n), dtype=np.int32)
    offsets = np.arange(block)
    for r in range(reps):
        starts = rng.integers(0, n, size=nb)
        idx[r] = np.concatenate([(int(s) + offsets) % n for s in starts])[:n]
    out = np.empty(X.shape[0], dtype=float)
    for start in range(0, X.shape[0], 64):
        Xc = X[start:start + 64]
        means = Xc[:, idx].mean(axis=2)
        out[start:start + 64] = 2.0 * np.minimum((means >= 0).mean(axis=1), (means <= 0).mean(axis=1))
    return out


def _excluded_factors() -> tuple[list[dict], dict]:
    reg = json.loads((LAKE / "factors" / "FACTOR_REGISTRY.json").read_text(encoding="utf-8"))
    rows = []
    for e in reg["factors"]:
        fid = e["id"]
        if e["source"] == "qlib_alpha360_planned":
            continue
        reason = None
        if e["source"] == "gtja_alpha191_planned":
            reason = "缺公式：仓库仅实现78个Alpha191，未实现113个"
        elif e["source"] == "worldquant_alpha101_planned":
            reason = "缺公式：仅实现22个Alpha101，未实现79个"
        elif e["source"] == "planned_paper_factor":
            reason = "缺全A数据/PIT定义：资产增长/应计/SUE/股息率/支付率/PIT行业等本地数据不足"
        elif e["source"] == "literature_classic_impl":
            reason = "既有实现仅核心56池；本轮未改造成全A月度（其中debt_ratio/dividend_yield缺全A数据）"
        elif e["source"] == "legacy_platform_library":
            reason = "旧平台核心56/ETF规则或与现有因子重复；未纳入全A月度ML池"
        elif fid == "Alpha183":
            reason = "禁用：全样本cum_sum.max()-min()前视"
        elif fid == "Alpha17":
            reason = "未审计：factor_audit_v1中无截断样例结果"
        if reason is not None:
            rows.append({"factor": fid, "source": e["source"], "status": e["status"], "reason": reason})
    counts = {}
    for r in rows:
        key = r["reason"].split("：")[0]
        counts[key] = counts.get(key, 0) + 1
    return rows, counts


def _data_quality(d: pd.DataFrame) -> dict:
    con = duckdb.connect()
    try:
        null_rows, null_codes, null_start, null_end = con.execute(f"""
            SELECT count(*), count(DISTINCT code), min(date), max(date)
            FROM read_parquet('{BARS.as_posix()}') WHERE pctChg IS NULL
        """).fetchone()
        raw_null_market = con.execute(f"""
            SELECT count(*), count(DISTINCT code) FROM read_parquet('{BARS.as_posix()}')
            WHERE pctChg IS NULL AND volume = 0
        """).fetchone()
    finally:
        con.close()
    d = d.copy()
    ret = {f: pd.to_numeric(d[f], errors="coerce") for f in NULL_RETURN_AFFECTED if f in d}
    affected = {
        "ret_20_below_minus_50pct_rows": int((ret["ret_20"] < -0.5).sum()) if "ret_20" in ret else None,
        "ret_250_below_minus_50pct_rows": int((ret["ret_250"] < -0.5).sum()) if "ret_250" in ret else None,
        "ret_1_below_minus_50pct_rows": int((ret["ret_1"] < -0.5).sum()) if "ret_1" in ret else None,
        "affected_codes_ret_250": int(d.loc[pd.to_numeric(d["ret_250"], errors="coerce") < -0.5, "code"].nunique())
        if "ret_250" in d else None,
    }
    return {
        "issue": "fullA_v2 null-pctChg total-return defect",
        "description": "fullA_factors_v2.py computes tr=exp(sum(ln(greatest(1+pctChg/100, 1e-6)))) without coalescing pctChg. "
                       "A null pctChg (suspension/no-trade day) becomes a -100% return and permanently lowers tr; ret_20/ret_250 then "
                       "span the artificial crash for up to 20/250 trading days. The published panel is left unchanged here so the v6 "
                       "baseline is not silently changed.",
        "null_pctchg_daily_rows": int(null_rows), "null_pctchg_codes": int(null_codes),
        "null_pctchg_date_range": [str(null_start), str(null_end)],
        "null_pctchg_zero_volume_rows": int(raw_null_market[0]),
        "audit_sample_eligible_rows": int(len(d)),
        "audit_sample_affected": affected,
        "affected_existing_factors": NULL_RETURN_AFFECTED,
        "handling": "Existing 32 fullA_v2 factors (including the 6 flagged return factors) are audited as published for baseline comparability. "
                    "All newly built factors and derived6 treat null pctChg as 0 return and keep missing bars as NaN. "
                    "v6 and ML v3 features that use the existing 32 factors inherit this defect; any v3 selection of flagged factors is disclosed.",
        "recommendation": "Rebuild fullA_v2 with coalesce(pctChg,0) and re-run v6/v1/v2/v3 as a separately pre-registered study before any promotion.",
    }


def _correlation_clusters(frame: pd.DataFrame, ic: pd.DataFrame, candidates: list[str],
                          threshold: float = 0.70) -> dict:
    """Cluster strong candidates by correlation of their monthly IC series (descriptive)."""
    if len(candidates) < 2:
        return {"method": "correlation of monthly IC series; average linkage; |corr|>=0.70",
                "clusters": {}, "note": "fewer than 2 candidates"}
    series = ic[ic["factor"].isin(candidates)].pivot_table(index="date", columns="factor", values="ic", aggfunc="mean")
    series = series.reindex(columns=candidates)
    corr = series.corr().abs().fillna(0.0)
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    dist = 1.0 - corr.to_numpy()
    np.fill_diagonal(dist, 0.0)
    dist = np.clip((dist + dist.T) / 2.0, 0.0, 1.0)
    Z = linkage(squareform(dist, checks=False), method="average")
    labels = fcluster(Z, t=1.0 - threshold, criterion="distance")
    clusters = {}
    for f, lab in zip(candidates, labels):
        clusters.setdefault(f"c{int(lab)}", []).append(f)
    return {"method": "correlation of monthly IC series (83 months); average linkage on 1-|corr|; cut at |corr|>=0.70",
            "clusters": clusters, "n_clusters": len(clusters)}


def _clean_json(obj):
    """Recursively replace non-finite floats so the JSON is strictly valid."""
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def main() -> int:
    t0 = time.time()
    meta = _metadata()
    all_names = list(FACTORS) + ALPHA158_NAMES + ANN_FEATURES + ALPHA360_NAMES + user_feature_names() + ALPHA101_NAMES + DERIVED6_NAMES
    if len(all_names) != len(set(all_names)):
        raise ValueError("duplicate factor names in 691 pool")
    if len(all_names) != 691:
        raise ValueError(f"expected 691 factors, got {len(all_names)}")
    d, _me, _ind, _breadth, _fwd = _load_monthly()
    d = d[(d["date"] >= "2020-01-01") & (d["date"] <= "2026-11-30")].copy()
    d = d.sort_values(["date", "code"]).reset_index(drop=True)
    dates = d["date"].to_numpy()
    keys = pd.MultiIndex.from_frame(d[["date", "code"]])
    months = _months(d)
    proj = _projection_months(d, months)
    print(f"[all-audit] eligible rows={len(d)} months_with_y={len(months)} elapsed={time.time() - t0:.1f}s", flush=True)

    batches = _batches()
    ic_parts, cov_all, corr_all, inc_all = [], {}, {}, {}
    for i, batch in enumerate(batches, start=1):
        arr, cols = _fetch_batch(d, batch, keys)
        cov_batch = _coverage(arr, dates, cols)
        for label, values in cov_batch.items():
            cov_all.setdefault(label, {}).update(values)
        ic_parts.extend(_monthly_ic_batch(arr, months, cols))
        c, inc = _corr_incremental_batch(arr, proj, cols)
        corr_all.update(c); inc_all.update(inc)
        print(f"[all-audit] batch {i}/{len(batches)} {batch['name']} n={len(cols)} elapsed={time.time() - t0:.1f}s", flush=True)
        del arr
    ic = pd.DataFrame(ic_parts)
    print(f"[all-audit] IC records={len(ic)} factors={ic['factor'].nunique()} elapsed={time.time() - t0:.1f}s", flush=True)
    stats = _period_stats(ic, all_names)

    rows = []
    for f in all_names:
        full = stats["full"][f]; early = stats["early_2020_2022"][f]; late = stats["late_2023_2026"][f]
        candidate = bool(
            (cov_all["full"][f] or 0) >= 0.80 and full["mean_ic"] is not None and abs(full["mean_ic"]) >= 0.01
            and full.get("q") is not None and np.isfinite(full["q"]) and full["q"] <= 0.10
            and early["mean_ic"] is not None and late["mean_ic"] is not None
            and np.sign(early["mean_ic"]) == np.sign(late["mean_ic"]) and np.sign(full["mean_ic"]) != 0
        )
        src = next(b["source"] for b in batches if f in b["cols"])
        m = meta[f]
        rows.append({
            "factor": f, "source": src, "subfamily": m["subfamily"], "label": m["label"], "formula": m["formula"],
            "coverage_full": cov_all["full"][f], "coverage_early": cov_all["early_2020_2022"][f],
            "coverage_late": cov_all["late_2023_2026"][f],
            "mean_ic_full": full["mean_ic"], "t_full": full["t"], "p_full": full["p"], "q_full": full.get("q"),
            "block_p_full": full["block_p"], "positive_rate_full": full["positive_rate"], "n_full": full["n"],
            "mean_ic_early": early["mean_ic"], "mean_ic_late": late["mean_ic"],
            "t_early": early["t"], "t_late": late["t"], "q_early": early.get("q"), "q_late": late.get("q"),
            "mean_abs_corr_existing32": corr_all[f],
            "incremental_ic_full": inc_all[f]["mean_ic"], "incremental_t": inc_all[f]["t"], "incremental_n": inc_all[f]["n"],
            "candidate": candidate, "is_existing32": f in FACTORS,
            "data_quality_flag": "inherits_fullA_null_pctchg_bug" if f in NULL_RETURN_AFFECTED else "none",
            "truncation_status": ("existing fullA_v2, not re-audited here" if f in FACTORS else
                                  ("sample pass (factor_audit_v1)" if f.startswith("Alpha") or f.startswith("PV_") else
                                   ("prior fullA_ext_v1 sample pass" if f in ALPHA158_NAMES + ANN_FEATURES else "fullA_ext_v2 truncation pass"))),
        })
    frame = pd.DataFrame(rows)
    cand = frame[frame["candidate"]].sort_values("mean_ic_full", key=lambda s: s.abs(), ascending=False).copy()
    cand_ids = cand["factor"].tolist()

    source_summary = {}
    for src, g in frame.groupby("source"):
        source_summary[src] = {
            "factors": int(len(g)), "candidates": int(g["candidate"].sum()),
            "coverage_mean": round(float(pd.to_numeric(g["coverage_full"], errors="coerce").mean()), 3),
            "abs_ic_mean": round(float(pd.to_numeric(g["mean_ic_full"], errors="coerce").abs().mean()), 4),
        }
    excluded, excluded_counts = _excluded_factors()
    if len(excluded) != 232:
        raise ValueError(f"expected 232 excluded catalog entries, got {len(excluded)}")
    if len(all_names) + len(excluded) != 923:
        raise ValueError("imported + excluded must equal 923")
    trunc = json.loads((EXT2_DIR / "manifest.json").read_text(encoding="utf-8")).get("truncation_audit", {}) \
        if (EXT2_DIR / "manifest.json").exists() else {}
    dq = _data_quality(d)
    dq["existing_flag_counts_in_audit"] = {f: int((pd.to_numeric(d[f], errors="coerce") < -0.5).sum()) for f in NULL_RETURN_AFFECTED}

    payload = {
        "schema": "all_factor_audit_v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "protocol": "docs/全因子导入与选强_预注册.md",
        "periods": PERIODS,
        "n_factors": len(all_names),
        "n_imported": 691, "n_excluded": len(excluded),
        "catalog_total": 923,
        "note": "Descriptive full-A monthly audit; 20-day labels overlap; BH q uses normal t p-values; not OOS and not a whitelist.",
        "candidate_rule": "coverage_full>=0.80, |mean_ic_full|>=0.01, q_full<=0.10, early/late mean IC same sign (and full IC != 0)",
        "candidate_count": int(len(cand)),
        "candidate_count_new": int((~cand["is_existing32"]).sum()),
        "candidate_ids": cand_ids,
        "candidates": cand.to_dict("records"),
        "top_abs_ic": frame.sort_values("mean_ic_full", key=lambda s: s.abs(), ascending=False).head(30).to_dict("records"),
        "top_incremental_ic": frame.dropna(subset=["incremental_ic_full"]).sort_values("incremental_ic_full", ascending=False).head(30).to_dict("records"),
        "top_abs_incremental_ic": frame.dropna(subset=["incremental_ic_full"]).sort_values(
            "incremental_ic_full", key=lambda s: s.abs(), ascending=False).head(30).to_dict("records"),
        "source_summary": source_summary,
        "subfamily_summary": {
            sf: {"factors": int(len(g)), "candidates": int(g["candidate"].sum()),
                 "coverage_mean": round(float(pd.to_numeric(g["coverage_full"], errors="coerce").mean()), 3),
                 "abs_ic_mean": round(float(pd.to_numeric(g["mean_ic_full"], errors="coerce").abs().mean()), 4)}
            for sf, g in frame.groupby("subfamily")
        },
        "coverage_summary": {
            "mean": round(float(pd.to_numeric(frame["coverage_full"], errors="coerce").mean()), 4),
            "min": round(float(pd.to_numeric(frame["coverage_full"], errors="coerce").min()), 4),
            "n_ge_80pct": int((pd.to_numeric(frame["coverage_full"], errors="coerce") >= 0.80).sum()),
        },
        "correlation_clusters": _correlation_clusters(frame, ic, cand_ids),
        "truncation_audit": trunc,
        "data_quality": dq,
        "excluded_factors": excluded,
        "excluded_counts": excluded_counts,
        "factor_names": all_names,
        "source_order": [b["source"] for b in batches],
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(_clean_json(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                        encoding="utf-8", newline="\n")
    frame.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    ic.to_csv(OUT_SERIES, index=False, encoding="utf-8-sig")
    print(f"[all-audit] saved {OUT_JSON}; candidates={len(cand)} new={int((~cand['is_existing32']).sum())} elapsed={time.time() - t0:.1f}s", flush=True)
    print(frame.sort_values("mean_ic_full", key=lambda s: s.abs(), ascending=False)[
        ["factor", "source", "coverage_full", "mean_ic_full", "t_full", "q_full", "mean_abs_corr_existing32", "incremental_ic_full", "candidate"]
    ].head(15).to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
