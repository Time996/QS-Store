"""Barra-lite cross-sectional risk model.

Style factors: size(amount proxy!), value, quality, volatility, momentum, liquidity.
Industry: latest static industry (legacy data limitation; flagged).
Estimation: per-month cross-sectional regression of fwd_20 on industry dummies + styles,
then factor covariance (with diagonal shrinkage) + specific variance.
Risk forecast at `as_of` uses only historical months strictly before as_of.

NOTE: This is a Barra-lite proxy, NOT a CNE6 production model: no historical
free-float market cap, no PIT industry, no beta estimated from daily returns.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from ..core.paths import LAKE

STYLE_NAMES = ["size", "value", "quality", "vol", "momentum", "liquidity"]
DEFAULT_PANEL = LAKE / "factors" / "fullA_v2" / "factor_panel.parquet"  # TTM-fixed; fullA_v1 TTM invalid


def _z(x: pd.Series) -> pd.Series:
    x = pd.to_numeric(x, errors="coerce").astype(float)
    a, b = x.quantile(0.01), x.quantile(0.99)
    if np.isfinite(a) and np.isfinite(b): x = x.clip(a, b)
    s = x.std()
    return (x - x.mean()) / s if np.isfinite(s) and s > 1e-12 else pd.Series(0.0, index=x.index)


def _style_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    if "log_float_mcap" in df.columns:
        out["size"] = _z(pd.to_numeric(df["log_float_mcap"], errors="coerce"))  # derived float mcap
    else:
        out["size"] = _z(np.log(pd.to_numeric(df["amount_20"], errors="coerce").clip(lower=1.0)))  # amount proxy, not cap
    out["value"] = (_z(df["ep_ttm"]) + _z(df["bp"])) / 2.0
    out["quality"] = (_z(df["roe_ttm"]) + _z(df["gross_margin"])) / 2.0
    out["vol"] = _z(df["vol_20"])
    out["momentum"] = _z(pd.to_numeric(df["ret_250"], errors="coerce") - pd.to_numeric(df["ret_20"], errors="coerce"))
    out["liquidity"] = _z(np.log1p(pd.to_numeric(df["turn_20"], errors="coerce").clip(lower=0.0)))
    return out.fillna(0.0)


@dataclass
class BarraLiteModel:
    as_of: str
    factor_names: list[str]
    industries: list[str]
    style_names: list[str]
    exposure: pd.DataFrame  # index=code; columns=factor_names (industry dummies + styles)
    industry: pd.Series
    specific_var: pd.Series  # monthly variance
    factor_cov: np.ndarray  # monthly factor covariance
    factor_returns: pd.DataFrame
    diagnostics: dict

    def predict_vol(self, weights: pd.Series | dict, annualize: bool = True) -> float:
        w = pd.Series(weights, dtype=float).reindex(self.exposure.index).fillna(0.0).to_numpy()
        if not np.isfinite(w).all(): raise ValueError("non-finite weights")
        B = self.exposure.to_numpy(dtype=float)
        cov = B @ self.factor_cov @ B.T + np.diag(self.specific_var.reindex(self.exposure.index).fillna(0).to_numpy(dtype=float))
        var = float(w @ cov @ w)
        vol = float(np.sqrt(max(var, 0.0)))
        return vol * np.sqrt(12.0) if annualize else vol

    def factor_risk_contrib(self, weights: pd.Series | dict) -> pd.DataFrame:
        w = pd.Series(weights, dtype=float).reindex(self.exposure.index).fillna(0.0)
        B = self.exposure.to_numpy(dtype=float); x = B.T @ w.to_numpy()
        cov = B @ self.factor_cov @ B.T + np.diag(self.specific_var.reindex(self.exposure.index).fillna(0).to_numpy(dtype=float))
        wv = cov @ w.to_numpy(); m = w.to_numpy() * wv; var = max(float(m.sum()), 1e-18)
        return pd.DataFrame({"factor": self.factor_names, "exposure": x,
                             "risk_contrib_pct": (x * (self.factor_cov @ x)) / var})


def _load_panel(panel: Path, dates: list[str], as_of: str) -> pd.DataFrame:
    """Compute label maturity *on each security's complete observation clock*."""
    ddf = pd.DataFrame({"date": dates})
    with duckdb.connect() as con:
        con.register("date_filter", ddf)
        # Keep an unfinished month out of estimates even for stocks that halted.
        # Filtering dates to month ends before lead() would count months as days.
        q = """
          WITH history AS (
            SELECT code, date,
                   lead(date, 20) OVER (PARTITION BY code ORDER BY date) AS maturity
            FROM read_parquet(?) WHERE date <= ?
          )
          SELECT cast(p.date AS varchar) AS date, p.code, p.eligible_ic, p.industry,
                 p.amount_20, p.vol_20, p.ep_ttm, p.bp, p.roe_ttm,
                 p.gross_margin, p.ret_250, p.ret_20, p.turn_20,
                 cast(h.maturity AS varchar) AS maturity,
                 CASE WHEN h.maturity IS NOT NULL THEN p.fwd_20 END AS fwd_20
          FROM read_parquet(?) p
          JOIN date_filter f ON p.date=f.date
          JOIN history h ON p.code=h.code AND p.date=h.date
          ORDER BY p.date, p.code
        """
        out = con.execute(q, [str(panel), as_of, str(panel)]).df()
        fm_path = panel.parent / "float_mcap.parquet"
        if fm_path.exists():
            fm = con.execute("""
                SELECT cast(f.date AS varchar) AS date, f.code, f.float_mcap, f.log_float_mcap
                FROM read_parquet(?) f JOIN date_filter d ON f.date=d.date
            """, [str(fm_path)]).df()
            out = out.merge(fm, on=["date", "code"], how="left", validate="one_to_one")
    if out.duplicated(["code", "date"]).any():
        raise ValueError("Ambiguous stock observations")
    return out


def fit_risk_model(as_of: str, panel: Path | None = None, lookback_months: int = 36, min_stocks: int = 500, shrink: float = 0.3) -> BarraLiteModel:
    """Estimate at the close. Only outcomes observed by that close enter the fit."""
    panel = Path(panel) if panel else DEFAULT_PANEL
    as_of = pd.Timestamp(as_of).date().isoformat()
    with duckdb.connect() as con:
        all_dates = [str(r[0]) for r in con.execute(
            "SELECT DISTINCT date FROM read_parquet(?) WHERE date <= ? ORDER BY date",
            [str(panel), as_of]).fetchall()]
    if not all_dates or all_dates[-1] != as_of:
        raise ValueError("Risk date missing from panel")
    clock = pd.Series(pd.to_datetime(all_dates))
    ends = clock.groupby(clock.dt.to_period("M")).max().dt.strftime("%Y-%m-%d").tolist()
    hist = [d for d in ends if d < as_of][-lookback_months:]
    d = _load_panel(panel, hist + [as_of], as_of)
    d["code"] = d["code"].astype(str)
    hist_d = d[d.date.isin(hist) & d.maturity.notna() & (d.eligible_ic == 1) & np.isfinite(d.fwd_20)].copy()
    cur = d[(d.date == as_of) & (d.eligible_ic == 1)].copy()
    if cur.empty:
        raise ValueError("No risk exposures at cutoff")
    # industries union (all current + historical)
    industries = sorted(set(hist_d.industry.dropna().astype(str)) | set(cur.industry.dropna().astype(str)))
    if len(industries) > 1: industries = [x for x in industries if x != "未分类"] + (["未分类"] if "未分类" in industries else [])
    factor_names = ["ind:" + x for x in industries] + STYLE_NAMES
    f_rets = []; resid_rows = []
    for dt in hist:
        g = hist_d[hist_d.date == dt].copy(); g = g[(g.eligible_ic == 1) & np.isfinite(g["fwd_20"])].copy()
        if len(g) < min_stocks: continue
        st = _style_frame(g); ind = g["industry"].fillna("未分类").astype(str).where(lambda s: s.isin(industries), "未分类")
        Xind = pd.get_dummies(ind, prefix="ind", dtype=float).reindex(columns=["ind:" + x for x in industries], fill_value=0.0)
        X = np.column_stack([Xind.to_numpy(), st.to_numpy()])
        y = g["fwd_20"].to_numpy(dtype=float); m = np.isfinite(y)
        if m.sum() < min_stocks: continue
        yw = pd.Series(y[m]); lo, hi = yw.quantile(0.01), yw.quantile(0.99); y = np.clip(y, lo, hi)
        beta = np.linalg.lstsq(X[m], y[m], rcond=None)[0]; pred = X @ beta; resid = y - pred
        f_rets.append(pd.DataFrame([beta], columns=factor_names, index=[dt]))
        resid_rows.append(pd.DataFrame({"date": dt, "code": g["code"].to_numpy()[m], "resid": resid[m]}))
    if len(f_rets) < 12: raise ValueError(f"insufficient history months ({len(f_rets)}) for risk model")
    fr = pd.concat(f_rets).sort_index(); F = np.cov(fr.to_numpy().T, ddof=1)
    F = (1 - shrink) * F + shrink * np.diag(np.diag(F)) + np.eye(len(F)) * 1e-10
    rdf = pd.concat(resid_rows); spec = (rdf.groupby("code")["resid"].apply(lambda s: float(np.mean(np.square(s))))).clip(lower=1e-8)
    cur = cur.drop_duplicates("code").set_index("code")
    st = _style_frame(cur); ind = cur["industry"].fillna("未分类").astype(str).where(lambda s: s.isin(industries), "未分类")
    Xind = pd.get_dummies(ind, prefix="ind", dtype=float).reindex(columns=["ind:" + x for x in industries], fill_value=0.0)
    B = pd.concat([Xind, st], axis=1); B = B.reindex(columns=factor_names, fill_value=0.0)
    sv = spec.reindex(cur.index).fillna(spec.median()).fillna(1e-6)
    return BarraLiteModel(as_of=as_of, factor_names=factor_names, industries=industries, style_names=STYLE_NAMES,
                          exposure=B, industry=cur["industry"].fillna("未分类").astype(str), specific_var=sv, factor_cov=F,
                          factor_returns=fr, diagnostics={"latest_observed_label": hist_d[hist_d.date.isin(fr.index)].maturity.max(),
                                                              "history_months": len(fr), "history_dates": [str(x)[:10] for x in fr.index],
                                                              "n_stocks_asof": int(len(B)),
                                                              "size_proxy": "log(float_mcap) derived from volume/(turn/100)*close" if "log_float_mcap" in cur.columns else "log(amount_20) (NOT float market cap)",
                                                              "industry": "latest static (NOT PIT)", "beta": "not included; vol_20 used as volatility style",
                                                              "annualized_vol_multiplier": "sqrt(12)"})
