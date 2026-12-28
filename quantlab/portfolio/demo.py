"""Dry-run: Barra-lite risk model + constrained optimizer on real panel (as_of 2026-10-30).

This is a single-date demonstration, NOT a backtest and NOT an OOS claim.
Alpha is a transparent paper-factor proxy (EP + ROE - high range - high vol - 1M reversal),
used only to exercise risk model / optimizer plumbing.

Run: python -X utf8 -m quantlab.portfolio.demo
"""
from __future__ import annotations

import json

import duckdb
import numpy as np
import pandas as pd

from ..core import RunContext
from ..core.paths import LAKE, REPORTS
from ..risk import fit_risk_model
from .optimizer import optimize

# fullA_v2 (TTM fixed): PIT EP/ROE coverage is full through 2026-12; demo uses 2026-10-30
AS_OF = "2026-10-30"


def _z(x):
    x = pd.to_numeric(x, errors="coerce").astype(float)
    lo, hi = x.quantile(0.01), x.quantile(0.99)
    if np.isfinite(lo) and np.isfinite(hi): x = x.clip(lo, hi)
    s = x.std()
    return (x - x.mean()) / s if s and np.isfinite(s) else x * 0.0


def main() -> int:
    panel = LAKE / "factors" / "fullA_v2" / "factor_panel.parquet"
    con = duckdb.connect()
    d = con.execute(f"""
        SELECT date, code, eligible_ic, industry, amount_20, range_20, ep_ttm, roe_ttm, vol_20, ret_20
        FROM read_parquet('{panel.as_posix()}') WHERE date='{AS_OF}' AND eligible_ic=1
    """).df(); con.close(); d["code"] = d["code"].astype(str)
    d = d.sort_values("amount_20", ascending=False).head(100).reset_index(drop=True)
    z = d[["ep_ttm", "roe_ttm", "range_20", "vol_20", "ret_20"]].apply(_z)
    raw = z["ep_ttm"] + z["roe_ttm"] - z["range_20"] - z["vol_20"] - z["ret_20"]
    raw = raw - raw.groupby(d["industry"].fillna("未分类")).transform("mean")
    raw = _z(raw)
    alpha = pd.Series(raw.to_numpy() * 0.005, index=d["code"]); alpha.index.name = "code"  # demo: 0.5%/1σ expected monthly
    risk = fit_risk_model(AS_OF, panel, lookback_months=36)
    u = d.set_index("code").sort_values("amount_20", ascending=False).index[:60]
    alpha = alpha.reindex(u).dropna()
    cur = alpha.sort_values(ascending=False).head(30); w0 = pd.Series(1.0 / len(cur), index=cur.index)
    res = optimize(alpha, risk, current=w0, max_weight=0.05, industry_cap=0.25, turnover_cap=0.20, risk_aversion=1.0, cost_aversion=0.002)
    init_vol = risk.predict_vol(w0); init_alpha = float((alpha * w0).sum())
    out = {"as_of": AS_OF, "demo_only": True, "note": "alpha is transparent demo proxy; single-date dry-run, no backtest/OOS",
           "universe": {"n": int(len(u)), "selection": "eligible_ic=1, top100 amount_20 -> optimizer on top60"},
           "initial": {"n": 30, "expected_alpha_monthly": round(init_alpha, 6), "expected_vol_annual": round(init_vol, 4), "turnover": 0.0},
           "optimized": res.diagnostics,
           "weights": {str(k): round(float(v), 6) for k, v in res.weights[res.weights > 0].sort_values(ascending=False).items()},
           "risk_model": {"history_months": risk.diagnostics["history_months"], "n_asof": risk.diagnostics["n_stocks_asof"],
                          "industries": len(risk.industries), "style_names": risk.style_names, "diagnostics": risk.diagnostics},
           "limits": ["size=log(amount_20) proxy, not float market cap; industry static; no beta; no PIT industry",
                      "factor covariance monthly sample+diag shrink; specific variance mean residual^2",
                      "optimizer SLSQP: uses estimated covariance, not true future risk; no transaction cost calibration beyond linear+sqrt impact",
                      "required next: backtest with RunContext + walk-forward + cost/capacity + attribution"]}
    ctx = RunContext.create("risk_optimizer_demo", config={"as_of": AS_OF, "max_weight": 0.05, "industry_cap": 0.25, "turnover_cap": 0.20, "risk_aversion": 1.0, "cost_aversion": 0.002}, seeds=[], data_versions={"fullA_v1": "2026-12-21"}, notes="single-date risk/model dry-run")
    RP = REPORTS / "risk_optimizer_demo.json"; RP.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"); ctx.add_artifact(RP, kind="demo", description="risk+optimizer dry-run"); ctx.finalize(metrics={"expected_vol_annual": res.diagnostics["expected_vol_annual"], "expected_alpha_monthly": res.diagnostics["expected_alpha_monthly"], "turnover": res.diagnostics["one_way_turnover"]})
    print(json.dumps({k: out[k] for k in ("as_of", "initial", "optimized")}, ensure_ascii=False, indent=2)); print("saved", RP, "run", ctx.run_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
