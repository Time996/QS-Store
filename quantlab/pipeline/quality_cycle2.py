"""Cycle-2 exploratory v6 tilts: accruals and increment-selected quality core.

Pre-registered in ``docs/质量因子强化_v2_预注册.md``.  Same-sample exploratory;
NOT confirmatory, NOT OOS, NOT promotion.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..core.paths import LAKE, REPORTS
from . import frontier_factors as ff
from . import quality_v2 as q2
from . import signal_enhance as se
from .signal_enhance_monthly import win_stats

PROTOCOL = "docs/质量因子强化_v2_预注册.md"
OUT_JSON = REPORTS / "quality_cycle2_portfolio_study.json"
OUT_RESULTS = REPORTS / "quality_cycle2_portfolio_results.csv"
OUT_PICKS = REPORTS / "quality_cycle2_portfolio_picks.csv"
OUT_TRADES = REPORTS / "quality_cycle2_portfolio_trades.csv"


def _dsr(net: np.ndarray) -> dict:
    out = {}
    for label, n in (("n_trials_4", 4), ("n_trials_130", 130)):
        try:
            r = se.deflated_sharpe_ratio(net, n_trials=n)
            v = r.get("dsr", np.nan)
            out[label] = round(float(v), 3) if np.isfinite(v) else None
        except Exception:
            out[label] = None
    return out


def main() -> int:
    t0 = time.time()
    d, me = se.load_monthly_panel()
    dates = sorted(d["date"].unique())
    codes = sorted(d["code"].unique())
    mapping = {c: c.split(".")[-1].zfill(6) for c in codes}
    panel = q2.build_quality_panel(q2.load_quality_tables(), dates, codes, mapping)
    d = d.merge(panel, on=["date", "code"], how="left", validate="one_to_one")
    acc = pd.read_parquet(LAKE / "factors" / "pit_fill_v1" / "monthly.parquet",
                          columns=["date", "code", "accruals"])
    d = d.merge(acc, on=["date", "code"], how="left", validate="one_to_one")
    d["F_accruals"] = ff.build_composite(d, ["accruals"], {"accruals": -1}, 1)
    d["F_core_quality"] = ff.build_composite(
        d, ["gross_profitability", "gross_margin_change"],
        {"gross_profitability": 1, "gross_margin_change": 1}, 2)
    signal_dates = se._signals(me, "monthly")
    old = ff.v4._load_total_return_index.__defaults__
    ff.v4._load_total_return_index.__defaults__ = (se.REPAIR_PANEL, "2022-12-01")
    ff.v4._TOTAL_RETURN_INDEX_CACHE.clear()
    try:
        v6_sel = se.selections_from_v6_csv(se.V6_REPAIRED_SELECTIONS, cycle="monthly")
        published = json.loads(se.V6_REPAIRED_JSON.read_text(encoding="utf-8"))
        v6_frames, v6_bench = {}, {}
        for p in ("high", "balanced"):
            fr, base = se.backtest_selections(d, me, v6_sel[p], ppy=12, horizon_months=1)
            v6_frames[p] = fr
            v6_bench[p] = {"annual": float(base["all"]["cagr"]), "sharpe": float(base["all"]["sharpe"]),
                           "mdd": float(base["all"]["mdd"]), "stress2": float(base["cost_stress2_all"]["cagr"]),
                           "win": win_stats(fr, ppy=12),
                           "concentration": se._concentration(v6_sel[p], d)}
        maps = {p: ff._v6_selected_profile(se, p) for p in ("high", "balanced")}
        w0 = {}
        for p in ("high", "balanced"):
            sel0 = ff._build_frontier_selections(d, signal_dates, maps[p], 0.0, p,
                                                 factor_col="F_accruals")
            fr0, base0 = se.backtest_selections(d, me, sel0, ppy=12, horizon_months=1)
            same = all(set(a) == set(b) for a, b in zip(sel0["picks"], v6_sel[p]["picks"]))
            mw = max((max(abs(float(a.get(c, 0)) - float(b.get(c, 0))) for c in set(a) | set(b))
                      for a, b in zip(sel0["weights"], v6_sel[p]["weights"])), default=0.0)
            ref = float(published["variants"][f"monthly_{p}"]["all"]["cagr"])
            w0[p] = {"picks_same_all_48": bool(same), "max_weight_diff": round(float(mw), 10),
                     "zero_cagr": round(float(base0["all"]["cagr"]), 6), "published": round(ref, 6),
                     "abs_diff": round(abs(float(base0["all"]["cagr"]) - ref), 8)}
            if not (same and mw < 1e-6 and abs(float(base0["all"]["cagr"]) - ref) < 1e-6):
                raise RuntimeError(f"w=0 mismatch {p}: {w0[p]}")
        specs = [("A10_high", "F_accruals", "high"), ("A10_balanced", "F_accruals", "balanced"),
                 ("C10_high", "F_core_quality", "high"), ("C10_balanced", "F_core_quality", "balanced")]
        rows, comps, picks_rows, trade_rows = [], {}, [], []
        for key, col, p in specs:
            sel = ff._build_frontier_selections(d, signal_dates, maps[p], 0.10, p,
                                                factor_col=col)
            fr, base = se.backtest_selections(d, me, sel, ppy=12, horizon_months=1)
            ws = win_stats(fr, ppy=12)
            conc = se._concentration(sel, d)
            dsr = _dsr(fr["net"].to_numpy(dtype=float))
            pair = fr[["signal_date", "net"]].merge(v6_frames[p][["signal_date", "net"]],
                                                    on="signal_date", suffixes=("_new", "_v6"))
            diff = (pair["net_new"] - pair["net_v6"]).to_numpy(dtype=float)
            sd = float(np.std(diff, ddof=1)) if len(diff) > 1 else np.nan
            tstat = float(diff.mean() / sd * np.sqrt(len(diff))) if np.isfinite(sd) and sd > 0 else None
            comps[key] = {"benchmark": f"v6_monthly_{p}", "periods": int(len(diff)),
                          "annual_new": round(float(base["all"]["cagr"]), 6),
                          "annual_benchmark": round(v6_bench[p]["annual"], 6),
                          "annual_diff_pp": round((float(base["all"]["cagr"]) - v6_bench[p]["annual"]) * 100, 3),
                          "sharpe_new": round(float(base["all"]["sharpe"]), 4),
                          "sharpe_benchmark": round(v6_bench[p]["sharpe"], 4),
                          "sharpe_diff": round(float(base["all"]["sharpe"]) - v6_bench[p]["sharpe"], 4),
                          "monthly_diff_t": round(tstat, 3) if tstat is not None else None,
                          "win_rate_vs_v6": round(float((diff > 0).mean()), 4),
                          "primary": key == "A10_high", "secondary": key == "C10_high"}
            rows.append({"strategy": key, "kind": "cycle2_quality_tilt", "weight": 0.10, "profile": p,
                         "annual": round(float(base["all"]["cagr"]), 6),
                         "sharpe": round(float(base["all"]["sharpe"]), 4),
                         "mdd": round(float(base["all"]["mdd"]), 6),
                         "stress2_annual": round(float(base["cost_stress2_all"]["cagr"]), 6),
                         "win_rate": ws.get("win_rate"), "profit_factor": ws.get("profit_factor"),
                         "avg_turnover": base["all"].get("avg_turnover"),
                         "total_cost": base["all"].get("total_cost"),
                         "bank_avg_weight": conc.get("bank_avg_weight"),
                         "financial_avg_weight": conc.get("financial_avg_weight"),
                         "dsr_4": dsr.get("n_trials_4"), "dsr_130": dsr.get("n_trials_130"),
                         "vs_v6_annual_pp": comps[key]["annual_diff_pp"]})
            for r in sel.itertuples():
                picks_rows.append({"strategy": key, "signal_date": str(r.signal_date),
                                   "picks": "|".join(r.picks),
                                   "weights": json.dumps(r.weights, ensure_ascii=False),
                                   "n_picks": len(r.picks)})
            x = fr.copy(); x.insert(0, "strategy", key); trade_rows.append(x)
        for p in ("high", "balanced"):
            x = v6_frames[p].copy(); x.insert(0, "strategy", f"v6_monthly_{p}"); trade_rows.append(x)
            rows.append({"strategy": f"v6_monthly_{p}", "kind": "v6_baseline", "weight": 0.0, "profile": p,
                         "annual": round(v6_bench[p]["annual"], 6), "sharpe": round(v6_bench[p]["sharpe"], 4),
                         "mdd": round(v6_bench[p]["mdd"], 6),
                         "stress2_annual": round(v6_bench[p]["stress2"], 6),
                         "win_rate": v6_bench[p]["win"].get("win_rate"),
                         "profit_factor": v6_bench[p]["win"].get("profit_factor"),
                         "avg_turnover": None, "total_cost": None,
                         "bank_avg_weight": v6_bench[p]["concentration"].get("bank_avg_weight"),
                         "financial_avg_weight": v6_bench[p]["concentration"].get("financial_avg_weight"),
                         "dsr_4": None, "dsr_130": None, "vs_v6_annual_pp": 0.0})
        prim, sec = comps["A10_high"], comps["C10_high"]
        study = {"schema": "quality_cycle2_portfolio_study_v1",
                 "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"), "protocol": PROTOCOL,
                 "scope": "same-sample exploratory cycle 2; NOT confirmatory, NOT OOS, NOT promotion",
                 "design": {"weights": [0.10], "primary": "A10_high vs v6_monthly_high",
                            "secondary": "C10_high vs v6_monthly_high",
                            "accounts": [s[0] for s in specs],
                            "trial_accounting": {"new_accounts": 4, "new_trials": 4, "conservative_trials": 130}},
                 "v6_reconstruction_check_w0": w0,
                 "v6_benchmarks": {f"v6_monthly_{p}": v6_bench[p] for p in ("high", "balanced")},
                 "comparisons": comps,
                 "summary": {"primary": "A10_high", "primary_annual": prim["annual_new"],
                             "primary_benchmark": prim["annual_benchmark"],
                             "primary_annual_diff_pp": prim["annual_diff_pp"],
                             "primary_pass": bool(prim["annual_diff_pp"] > 0 and prim["sharpe_diff"] > 0),
                             "secondary": "C10_high", "secondary_annual_diff_pp": sec["annual_diff_pp"],
                             "secondary_pass": bool(sec["annual_diff_pp"] > 0 and sec["sharpe_diff"] > 0),
                             "exploratory_same_sample": True, "no_promotion": True, "p4_full": 0,
                             "in_50_scorecard": False, "whitelist_active": []},
                 "caveats": ["same-sample exploratory; hypothesis generated from cycle 1",
                             "accruals is A but YTD total-asset accrual; core quality is GP/A+ΔGM",
                             "daily-close only; no P4, no OOS, no promotion",
                             "if positive, must be treated as a new hypothesis for 2027 OOS, not evidence"],
                 "elapsed_seconds": round(time.time() - t0, 2)}
        OUT_RESULTS.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(OUT_RESULTS, index=False, encoding="utf-8-sig", lineterminator="\n")
        pd.DataFrame(picks_rows).to_csv(OUT_PICKS, index=False, encoding="utf-8-sig", lineterminator="\n")
        pd.concat(trade_rows, ignore_index=True).to_csv(OUT_TRADES, index=False, encoding="utf-8-sig", lineterminator="\n")
        ff._write_json(OUT_JSON, study)
        print(f"[quality-cycle2] A10_high={prim['annual_new']*100:.2f}% vs v6={prim['annual_benchmark']*100:.2f}% "
              f"diff={prim['annual_diff_pp']:+.2f}pp pass={study['summary']['primary_pass']}; "
              f"C10_high={sec['annual_new']*100:.2f}% diff={sec['annual_diff_pp']:+.2f}pp pass={study['summary']['secondary_pass']} "
              f"elapsed={time.time() - t0:.1f}s", flush=True)
        return 0
    finally:
        ff.v4._load_total_return_index.__defaults__ = old
        ff.v4._TOTAL_RETURN_INDEX_CACHE.clear()


if __name__ == "__main__":
    raise SystemExit(main())
