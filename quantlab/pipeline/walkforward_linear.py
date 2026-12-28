"""End-to-end canonical walk-forward replay (Qlib-style pipeline).

Data: fullA_v2 (TTM fixed). No user factors, no Alpha183.
Alpha: industry-neutral paper-factor features -> rolling Ridge (one refit per test month).
Risk: Barra-lite (36m before test; cov shrink 0.3); Portfolio: constrained SLSQP (max5%/industry25%/turnover20%).
Execution: T+1-ish via fwd_20 label, linear 7.5/12.5bp cost; capacity hard-cap not simulated.

Important: 2024-2026 has been repeatedly observed -> CONTAMINATED. This is a research replay,
NOT a clean OOS or a production backtest. 2023 is validation; 2024-2026 is post-hoc replay.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ..alpha.linear import FEATURES, fit_ridge, load_monthly_panel, predict_ridge, prepare_features, PANEL
from ..core import RunContext
from ..core.paths import LAKE, REPORTS
from ..evaluation.metrics import max_drawdown, sharpe, deflated_sharpe_ratio
from ..portfolio.optimizer import optimize
from ..risk import fit_risk_model

CONFIG = {"train_start": "2020-04-01", "test_start": "2023-01-01", "test_end": "2026-10-31", "ridge_lambda": 30.0,
          "universe": "top60 amount_20", "max_weight": 0.05, "industry_cap": 0.25, "turnover_cap": 0.20,
          "risk_aversion": 1.0, "cost_aversion": 0.002, "cost": "buy7.5/sell12.5bp; no impact; no capacity",
          "data_version": "fullA_v2", "alpha": "paper-factor Ridge; no user factors", "risk": "Barra-lite proxy (size=log float_mcap derived from volume/turn; static industry; no beta)"}


def period_metrics(df):
    d = df.copy(); d["excess_hs"] = d.net - d.hs300; nav = (1 + d.net).cumprod()
    dsr = deflated_sharpe_ratio(d.net, n_trials=1)
    return {"months": len(d), "total_net": round(float(nav.iloc[-1] - 1), 4), "total_hs": round(float((1 + d.hs300).prod() - 1), 4),
            "mean_net": round(float(d.net.mean()), 4), "mean_excess_hs": round(float(d.excess_hs.mean()), 4),
            "ir_hs": round(float(d.excess_hs.mean() / d.excess_hs.std() * np.sqrt(12)), 2) if d.excess_hs.std() > 0 else None,
            "t_hs": round(float(d.excess_hs.mean() / d.excess_hs.std() * np.sqrt(len(d))), 2) if d.excess_hs.std() > 0 else None,
            "sharpe": round(sharpe(d.net, 12), 2), "mdd": round(max_drawdown(nav.to_numpy()), 4),
            "avg_turnover": round(float(d.turnover.mean()), 3), "total_cost": round(float(d.cost.sum()), 4),
            "dsr": round(float(dsr.get("dsr", float("nan"))), 3), "dsr_note": "DSR with n_trials=1; not a clean OOS"}


def main() -> int:
    t0 = time.time(); panel = PANEL
    d = load_monthly_panel(panel, "2020-01-01", "2026-10-31")
    d = d[d.eligible_ic == 1].copy()
    month_ends = pd.Series(pd.to_datetime(d.date.unique())).groupby(pd.Series(pd.to_datetime(d.date.unique())).dt.to_period("M")).max().dt.strftime("%Y-%m-%d").tolist()
    month_ends = [m for m in month_ends if "2020-04-01" <= m <= "2026-10-31"]
    d = d[d.date.isin(month_ends)].copy()
    d = prepare_features(d); print("[wf] features ready", round(time.time() - t0, 1), flush=True)
    test_dates = [m for m in month_ends if "2023-01-01" <= m <= "2026-10-31"]
    train_pool = [m for m in month_ends if "2020-04-01" <= m < "2023-01-01"]
    dc = pd.read_csv(LAKE / "studies" / "bottom_triggers_v1" / "daily_conditions.csv", index_col=0)
    _dcd = pd.Series(pd.to_datetime(dc.index)); dc_me = _dcd.groupby(_dcd.dt.to_period("M")).max().dt.strftime("%Y-%m-%d").tolist()
    all_me = sorted(set(month_ends) | set(dc_me)); hs = dc.reindex(all_me).close.astype(float)
    current = None; rows = []
    for k, dt in enumerate(test_dates):
        train_dates = [m for m in month_ends if "2020-04-01" <= m < dt]
        tr = d[(d.date.isin(train_dates)) & np.isfinite(d["_y"])]
        Xtr = tr[FEATURES].to_numpy(dtype=float); ytr = tr["_y"].to_numpy(dtype=float); beta = fit_ridge(Xtr, ytr, CONFIG["ridge_lambda"])
        te = d[d.date == dt].copy(); te["alpha"] = predict_ridge(beta, te[FEATURES].to_numpy(dtype=float))
        te = te.sort_values("amount_20", ascending=False); u = te.head(60).copy(); u["alpha_z"] = (u.alpha - u.alpha.mean()) / (u.alpha.std() if u.alpha.std() > 0 else 1.0)
        codes = u.code.tolist(); a_series = pd.Series(u.alpha_z.to_numpy() * 0.005, index=codes)
        risk = fit_risk_model(dt, panel, lookback_months=36)
        try:
            res = optimize(a_series, risk, current=current, max_weight=CONFIG["max_weight"], industry_cap=CONFIG["industry_cap"], turnover_cap=CONFIG["turnover_cap"], risk_aversion=CONFIG["risk_aversion"], cost_aversion=CONFIG["cost_aversion"])
            w = res.weights; success = res.success; diag = res.diagnostics; n_hold = diag["n_holdings"]; maxw = diag["max_holding_weight"]; maxind = diag["max_industry_weight"]
        except Exception as e:
            success = False; diag = {"error": str(e)}; w = a_series.sort_values(ascending=False).head(30); w = w / w.sum(); n_hold = 30; maxw = float(w.max()); maxind = float(0.0)
        if current is None:
            old = pd.Series(1 / 30, index=a_series.sort_values(ascending=False).head(30).index); old = old.reindex(codes).fillna(0.0)
        else:
            old = current.reindex(codes).fillna(0.0)
        buy = float(np.maximum(w.reindex(codes).fillna(0).to_numpy() - old.to_numpy(), 0).sum()); sell = float(np.maximum(old.to_numpy() - w.reindex(codes).fillna(0).to_numpy(), 0).sum()); cost = buy * 0.00075 + sell * 0.00125
        fwd = u.set_index("code")["fwd_20"]; gross = float((w * fwd.reindex(w.index)).sum()); net = (1 + gross) * (1 - cost) - 1
        nxt = next((m for m in all_me if m > dt), None); hs_ret = float(hs.get(nxt, np.nan) / hs.get(dt, np.nan) - 1) if nxt and pd.notna(hs.get(nxt, np.nan)) else float("nan")
        ew = u.sort_values("alpha", ascending=False).head(30); ew_ret = float(ew["fwd_20"].mean())
        _icmask = np.isfinite(te.alpha) & np.isfinite(te.fwd_20)
        ic = float(spearmanr(te.loc[_icmask, "alpha"], te.loc[_icmask, "fwd_20"]).statistic) if _icmask.sum() > 10 else float("nan")
        rows.append({"date": dt, "n_train": int(len(tr)), "n_universe": len(codes), "n_hold": int(n_hold), "alpha_ic": round(ic, 4), "gross": gross, "cost": cost, "net": net,
                     "ew_top30_gross": ew_ret, "hs300": hs_ret, "turnover": buy + sell, "max_weight": round(float(maxw), 4), "max_industry": round(float(maxind), 4),
                     "solver_success": bool(success), "top_alpha": round(float(u.alpha.max()), 4)}); current = w
        if k % 6 == 0: print(f"[wf] {dt} n_train={len(tr)} ic={ic:.3f} gross={gross:+.3%} net={net:+.3%} done={k+1}/{len(test_dates)}", flush=True)
    per = pd.DataFrame(rows); per["hs300"] = per["hs300"].fillna(0.0)
    per.to_csv(REPORTS / "walkforward_linear_riskopt_trades.csv", index=False, encoding="utf-8-sig")
    m_all = period_metrics(per); m_val = period_metrics(per[per.date < "2024-01-01"]); m_oos = period_metrics(per[per.date >= "2024-01-01"]); m_ew = {"total_net_gross": round(float((1 + per.ew_top30_gross).prod() - 1), 4), "mean_net_gross": round(float(per.ew_top30_gross.mean()), 4)}
    out = {"schema": "walkforward_linear_riskopt_v1", "status": "research replay only; 2024-2026 contaminated; not clean OOS",
           "config": CONFIG, "val_2023": m_val, "posthoc_2024_2026": m_oos, "all_2023_2026": m_all, "ew_top30_gross": m_ew,
           "solver_success_rate": round(float(per.solver_success.mean()), 3), "n_months": len(per), "caveats": [
               "2024-2026 repeatedly observed -> contaminated; not OOS; no new confirmatory claim",
               "fullA_v2 TTM-fixed; static industry; size=amount proxy; no beta; Barra-lite",
               "fwd_20 label used as T+1-ish execution; no limit-up/suspension; no impact/capacity; linear costs only",
               "Ridge lambda=30 fixed pre-test; no walk-forward feature selection; 2023 validation only; no multiple-testing deflation except n_trials=1 DSR",
               "No user factors/Alpha183; old v2/v3 results invalid; this is a pipeline demo, not a production strategy"]}
    ctx = RunContext.create("walkforward_linear_riskopt_v1", config=CONFIG, seeds=[], data_versions={"fullA_v2": "TTM fixed"}, notes="research replay, post-hoc; not OOS")
    RP = REPORTS / "walkforward_linear_riskopt_v1.json"; RP.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"); ctx.add_artifact(RP, "result", "walk-forward linear alpha + risk + optimizer replay"); ctx.add_artifact(REPORTS / "walkforward_linear_riskopt_trades.csv", "trades", "monthly replay"); ctx.finalize(metrics={"val_total": m_val["total_net"], "posthoc_total": m_oos["total_net"], "posthoc_ir": m_oos["ir_hs"]})
    print(json.dumps({"val_2023": m_val, "posthoc_2024_2026": m_oos, "all": m_all, "solver_success_rate": out["solver_success_rate"]}, ensure_ascii=False, indent=2)); print("saved", RP, ctx.run_id, "elapsed", round(time.time() - t0, 0)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
