"""Composite enhancement v6: concentration-enhanced value/low-risk core.

Research question: can the v5 value+low_risk core earn more without leverage by
using a smaller large-cap universe and explicitly higher concentration caps?

The factor-selection engine is unchanged from v5 (raw monthly rank IC,
value+low_risk, up to 3 FDR-passing factors per family, annual re-selection).
Only portfolio construction changes:

* universe: top 250 float_mcap (v5: top 300), large-cap proxy;
* holdings: top 30, float-mcap weighted (same as v5);
* high     : single-name <= 20%, industry <= 80% (v5 high: 10% / 50%);
* balanced : single-name <= 10%, industry <= 35% (v5 balanced: 5% / 20%).

This is a *return-seeking concentration study*, not new alpha: the improvement
comes from giving more weight to the large value/bank complex.  It reports the
construction grid explicitly (60 combinations) and uses 70 trials in the
deflated Sharpe ratio (10 reported variants + 60 grid cells).

Holding-period returns are exact total returns: daily unfiltered fwd_1 is
compounded from signal-date close to period-end close, and the monthly NAV path
uses exact month-end total returns.  The earlier report chained month-end
fwd_20 labels, which dropped month-end days and could reach into the next
month; those numbers (e.g. 31.10% quarterly high) are superseded.

RESEARCH ONLY — not a whitelist, not production, no clean future OOS.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..core import RunContext
from ..core.paths import REPORTS
from ..evaluation.metrics import deflated_sharpe_ratio
from .composite_enhance_v4 import (
    _block_bootstrap_p,
    _load_monthly,
    _metrics,
    _period_returns,
    _prepare_monthly_ic,
    _score_and_select,
    _select_factors,
    _state_labels,
    _turnover_cost,
)
from .composite_enhance_v5 import (
    CORE_FAMILIES,
    PER_FAMILY,
    _breakdown,
    _nearest_dec,
    _period_monthly_path,
    _signals,
)

CYCLES = {"monthly": 1, "quarterly": 3, "semi_annual": 6, "annual": 12, "two_year": 24}
PROFILES = {
    "high": {"max_stock": 0.20, "max_industry": 0.80,
             "label": "集中增强（单票≤20%/行业≤80%）"},
    "balanced": {"max_stock": 0.10, "max_industry": 0.35,
                 "label": "均衡增强（单票≤10%/行业≤35%）"},
}
UNIVERSE_TOP = 250
HOLD_N = 30
TRIALS = len(CYCLES) * len(PROFILES)          # 10 reported v6 variants
GRID_TRIALS = 60                              # construction grid explored in the research lab
DSR_TRIALS = TRIALS + GRID_TRIALS             # conservative trial count for DSR
OUT_JSON = REPORTS / "composite_enhance_v6.json"
OUT_TRADES = REPORTS / "composite_enhance_v6_trades.csv"
OUT_SELECTIONS = REPORTS / "composite_enhance_v6_selections.csv"


def main() -> int:
    d, me, ind, breadth, fwd_panel = _load_monthly()
    ic, _ = _prepare_monthly_ic(d, fwd_col="fwd_20", industry_neutral=False)
    states = _state_labels(d, me, breadth)
    state_map = states.set_index("date")["state"].to_dict()
    hhi_path = REPORTS / "wealth" / "industry_concentration_monthly.csv"
    hhi_map = {}
    if hhi_path.exists():
        h = pd.read_csv(hhi_path, dtype={"ym": str})
        hhi_map = dict(zip(h["ym"], h["hhi_mcap_state"].astype(str)))
    sel_cache: dict[str, tuple[list[dict], dict, str]] = {}

    all_rows, all_sels, out_store = [], [], {}
    for profile, pcfg in PROFILES.items():
        for cycle, hold in CYCLES.items():
            name = f"{cycle}_{profile}"
            sigs = _signals(me, cycle)
            rows, sels = [], []
            old: dict[str, float] = {}
            nav_global = 1.0
            monthly_path: list[dict] = []
            ind_weight_rows: list[pd.Series] = []
            for sig in sigs:
                i = me.index(sig)
                if i + hold >= len(me):
                    continue
                sel_date = _nearest_dec(me, sig, cycle)
                state_sel = state_map.get(sel_date, "neutral")
                if sel_date not in sel_cache:
                    j = me.index(sel_date)
                    train = [m for m in me[:j] if m < sel_date][-24:]
                    sel, meta = _select_factors(ic, train, state_sel, states, pd.DataFrame(),
                                                families=CORE_FAMILIES, per_family=PER_FAMILY)
                    sel_cache[sel_date] = (sel, meta, state_sel)
                selected, sel_meta, state_sel = sel_cache[sel_date]
                if not selected:
                    continue
                pool, picks = _score_and_select(
                    d, sig, selected, universe_top=UNIVERSE_TOP, hold_n=HOLD_N,
                    universe_col="float_mcap", neutralize_industry=False,
                    apply_caps=True, max_stock_weight=pcfg["max_stock"],
                    max_industry_weight=pcfg["max_industry"],
                )
                if picks.empty:
                    continue
                codes = picks["code"].astype(str).tolist()
                weights = dict(zip(codes, picks["weight"].astype(float)))
                picks_ind = dict(zip(codes, picks["industry"].astype(str)))
                ind_w = picks.groupby("industry")["weight"].sum().sort_values(ascending=False)
                ind_weight_rows.append(ind_w)
                rets, _ = _period_returns(d, sig, codes, weights, me, hold,
                                          universe_top=UNIVERSE_TOP, universe_col="float_mcap",
                                          fwd_panel=fwd_panel)
                turnover, cost = _turnover_cost(old, weights)
                gross = rets["gross"]
                net = (1 + gross) * (1 - cost) - 1
                net2 = (1 + gross) * (1 - 2 * cost) - 1
                gross_path = _period_monthly_path(fwd_panel, me, sig, codes, weights, hold)
                base_nav = nav_global * (1.0 - cost)
                path_dates = me[me.index(sig) + 1:me.index(sig) + hold + 1]
                for dt_m, g_nav in zip(path_dates, gross_path):
                    monthly_path.append({"date": dt_m, "nav": round(float(base_nav * g_nav), 8)})
                nav_global = float(base_nav * gross_path[-1])
                end_date = rets["end_date"]
                period_start_year = int(end_date[:4]) - max(1, hold // 12) + 1
                period_label = (f"{period_start_year}-{str(end_date[2:4])}" if hold == 24
                                else str(end_date[:4]))
                state = state_map.get(sig, state_map.get(sel_date, "neutral"))
                ym = sig[:7]
                rows.append({
                    "profile": profile, "cycle": cycle, "signal_date": sig,
                    "selection_date": sel_date, "end_date": end_date,
                    "return_year": str(end_date[:4]), "period_label": period_label,
                    "period_start_year": str(period_start_year),
                    "period": (period_label if hold == 24 else
                               (end_date[:7] if hold == 1 else
                                (str(end_date[:4]) if hold >= 12 else
                                 f"{end_date[:4]}Q{(int(end_date[5:7]) - 1) // 3 + 1}"))),
                    "state": state, "selection_state": state_sel,
                    "hhi_state": hhi_map.get(ym, "unknown"),
                    "exposure": 1.0, "n_picks": len(codes), "n_factors": len(selected),
                    "gross": gross, "turnover": turnover, "cost": cost, "net": net,
                    "net_stress2": net2, "pool": rets["pool"], "hs300": rets["hs300"],
                    "missing_fwd": int(rets.get("missing_fwd", 0)),
                    "max_weight": float(max(weights.values())) if weights else None,
                    "max_industry_weight": float(ind_w.max()) if len(ind_w) else None,
                    "top_industry": str(ind_w.index[0]) if len(ind_w) else None,
                    "factors": "|".join(f"{x['factor']}:{x['sign']}" for x in selected),
                })
                sels.append({
                    "profile": profile, "cycle": cycle, "signal_date": sig,
                    "selection_date": sel_date, "selection_state": state_sel,
                    "selection_method": sel_meta.get("method"),
                    "selection_fdr_fallback": bool(sel_meta.get("fdr_fallback", False)),
                    "selection_n_fdr_pass": int(sel_meta.get("n_fdr_pass", len(selected))),
                    "selected": selected, "n_factors": len(selected), "picks": codes,
                    "weights": weights, "hold_n": len(codes), "turnover": turnover, "cost": cost,
                })
                old = weights
            if not rows:
                continue
            r = pd.DataFrame(rows)
            path_nav = np.array([1.0] + [p["nav"] for p in monthly_path], dtype=float)
            mdd_monthly_path = float((path_nav / np.maximum.accumulate(path_nav) - 1.0).min())
            ind_avg = (pd.concat(ind_weight_rows, axis=1).fillna(0.0).mean(axis=1).sort_values(ascending=False)
                       if ind_weight_rows else pd.Series(dtype=float))
            bank_names = [k for k in ind_avg.index if "银行" in str(k)]
            financial_names = [k for k in ind_avg.index if any(x in str(k) for x in ("银行", "证券", "保险"))]
            all_rows.append(r)
            all_sels.append(pd.DataFrame(sels))
            ppy = 12 / hold
            out = {
                "profile": profile, "cycle": cycle, "hold_months": hold,
                "profile_label": pcfg["label"], "universe_top": UNIVERSE_TOP, "hold_n": HOLD_N,
                "max_stock_weight": pcfg["max_stock"], "max_industry_weight": pcfg["max_industry"],
                "val_2023": _metrics(r[(r["return_year"] == "2023") & (r["period_start_year"] == "2023")], ppy),
                "posthoc_2024_2026": _metrics(r[r["period_start_year"].astype(int) >= 2024], ppy),
                "all": _metrics(r, ppy),
                "cost_stress2_all": _metrics(r, ppy, cost_mult=2.0),
                "mdd_monthly_path": round(mdd_monthly_path, 4),
                "monthly_path": monthly_path,
                "yearly": {str(y): round(float(np.prod(1 + g["net"]) - 1), 4)
                           for y, g in r.groupby("period_label")},
                "cycles_by_year": _breakdown(r, "period_label"),
                "cycles_by_state": _breakdown(r, "state"),
                "cycles_by_hhi": _breakdown(r, "hhi_state"),
                "concentration": {
                    "max_stock_weight_observed": round(float(r["max_weight"].max()), 4),
                    "avg_max_stock_weight": round(float(r["max_weight"].mean()), 4),
                    "max_industry_weight_observed": round(float(r["max_industry_weight"].max()), 4),
                    "avg_max_industry_weight": round(float(r["max_industry_weight"].mean()), 4),
                    "top_industries": {str(k): int(v) for k, v in r["top_industry"].value_counts().head(6).items()},
                    "industry_avg_top": {str(k): round(float(v), 4) for k, v in ind_avg.head(8).items()},
                    "bank_avg_weight": round(float(ind_avg.reindex(bank_names).sum()), 4),
                    "financial_avg_weight": round(float(ind_avg.reindex(financial_names).sum()), 4),
                },
                "top_holdings_last": [
                    {"code": c, "industry": picks_ind.get(c), "weight": round(float(w), 4)}
                    for c, w in sorted(weights.items(), key=lambda kv: -kv[1])[:10]
                ],
                "last_signal_date": str(r["signal_date"].iloc[-1]),
                "missing_fwd_total": int(r["missing_fwd"].sum()),
                "mdd_type": "mdd = period-end NAV drawdown; mdd_monthly_path = monthly NAV path drawdown (buy-and-hold weights, cost at period start; not daily)",
                "boot_p_excess_hs": (_block_bootstrap_p((r["net"] - r["hs300"]).to_numpy(),
                                                        block=12 if hold == 1 else (4 if hold == 3 else (2 if hold == 6 else 4)))
                                     if len(r) >= 8 else None),
                "boot_p_excess_pool": (_block_bootstrap_p((r["net"] - r["pool"]).to_numpy(),
                                                          block=12 if hold == 1 else (4 if hold == 3 else (2 if hold == 6 else 4)))
                                       if len(r) >= 8 else None),
                "dsr": None,
            }
            try:
                dsr70 = deflated_sharpe_ratio(r["net"].to_numpy(), n_trials=DSR_TRIALS)
                dsr10 = deflated_sharpe_ratio(r["net"].to_numpy(), n_trials=TRIALS)
                out["dsr"] = round(float(dsr70.get("dsr", np.nan)), 3) if np.isfinite(dsr70.get("dsr", np.nan)) else None
                out["dsr_variants_only"] = round(float(dsr10.get("dsr", np.nan)), 3) if np.isfinite(dsr10.get("dsr", np.nan)) else None
            except Exception:
                out["dsr_variants_only"] = None
            out["dsr_note"] = (f"dsr uses n_trials={DSR_TRIALS} (10 reported variants + 60 construction-grid cells); "
                               f"dsr_variants_only uses {TRIALS}; factor-selection trials and extra sensitivity runs are not included; not clean OOS")
            out_store[name] = out
            print(f"[v6] {name}: n={len(r)} ann={out['all'].get('cagr')} mdd_path={out['mdd_monthly_path']} "
                  f"excess_hs={out['all'].get('excess_hs_mean')} t={out['all'].get('excess_hs_t')} "
                  f"bank={out['concentration']['bank_avg_weight']} dsr={out['dsr']}", flush=True)

    if not all_rows:
        raise RuntimeError("composite_enhance_v6: no variant produced rows")
    pd.concat(all_rows, ignore_index=True).to_csv(OUT_TRADES, index=False, encoding="utf-8-sig")
    sels_all = pd.concat(all_sels, ignore_index=True)
    sels_all["selected"] = sels_all["selected"].apply(lambda x: json.dumps(x, ensure_ascii=False))
    sels_all["picks"] = sels_all["picks"].apply(lambda x: "|".join(x))
    sels_all["weights"] = sels_all["weights"].apply(lambda x: json.dumps(x, ensure_ascii=False))
    sels_all.to_csv(OUT_SELECTIONS, index=False, encoding="utf-8-sig")

    # optional like-for-like comparison with the committed v5 baseline
    comparison = {}
    v5_path = REPORTS / "composite_enhance_v5.json"
    if v5_path.exists():
        v5 = json.loads(v5_path.read_text(encoding="utf-8"))
        for name, v in out_store.items():
            ref = v5.get("variants", {}).get(name)
            if ref:
                comparison[name] = {
                    "v5_cagr": ref["all"].get("cagr"), "v6_cagr": v["all"].get("cagr"),
                    "delta_cagr": round(v["all"]["cagr"] - ref["all"]["cagr"], 4),
                    "v5_mdd_monthly_path": ref.get("mdd_monthly_path"),
                    "v6_mdd_monthly_path": v.get("mdd_monthly_path"),
                    "v5_bank_avg_weight": ref.get("concentration", {}).get("bank_avg_weight"),
                    "v6_bank_avg_weight": v["concentration"].get("bank_avg_weight"),
                }

    payload = {
        "schema": "composite_enhance_v6",
        "generated_at": pd.Timestamp.now(tz="Asia/Shanghai").isoformat(timespec="seconds"),
        "data_version": "fullA_v2 strict PIT rebuild 2027-01-01",
        "primary": "quarterly_high (集中增强) / quarterly_balanced (均衡增强)",
        "design": {
            "core_families": list(CORE_FAMILIES),
            "per_family": PER_FAMILY,
            "factor_selection": "same as v5: raw monthly rank IC; up to 3 FDR-passing factors per family; state-conditioned 70/30 where >=8 same-state months; annual re-selection; fallback only when none pass",
            "fdr_rule": "BH-FDR q<=0.10, |IC|>=0.01, |t|>=1.0; same factor engine as v5 (not re-tuned)",
            "universe": f"top {UNIVERSE_TOP} float_mcap (large-cap proxy; v5 used top 300; not official HS300 constituents)",
            "portfolio": f"top {HOLD_N} by composite; float-mcap weighted; high single<=20%/industry<=80%; balanced single<=10%/industry<=35%; industry stock-count cap floor(30*industry_cap)=24/10; static latest industry",
            "cycles": CYCLES,
            "cost": "same as v5: buy 7.5bp / sell 12.5bp; 2x stress; target-weight turnover; signal-day-close execution (not strict T+1); holding-period and monthly-path returns compound daily unfiltered fwd_1 over the exact interval (total return; the old month-end fwd_20 chain was wrong for multi-month holds); no limit-up/suspension/impact/capacity; missing stock-period returns filled 0",
            "train": "trailing 24 months strictly before selection date; 2023 validation segment (design-contaminated); 2024-2026 post-hoc; no clean OOS",
            "validation_rule": "val_2023 = holding periods wholly inside calendar 2023; posthoc_2024_2026 = periods starting in 2024 or later; the two-year 2023-24 period is excluded from both",
            "trial_count": TRIALS,
            "construction_grid_trials": GRID_TRIALS,
            "dsr_trials": DSR_TRIALS,
            "mdd_definition": "mdd is period-end NAV drawdown; mdd_monthly_path is the monthly NAV path drawdown; neither is a daily MDD",
            "short_cycle_note": "cycles shorter than 1 month were examined separately in A2 Fourier/spectral analysis: no robust tradeable short cycle; v6 does not claim a <1M cycle",
        },
        "why_higher": "The gain is concentration, not a new alpha: narrowing the universe from top300 to top250 and raising single/industry caps puts more weight on the large value/bank complex. Factor selection, FDR, costs and signal dates are unchanged from v5. The 2026 highs are from a multi-year value/bank cycle; if that cycle reverses, the concentrated book can draw down materially more. The 60-cell construction grid is disclosed; top250/20-80 and top250/10-35 are mid-plateau choices, not the single best grid cell.",
        "variants": out_store,
        "factor_history": {
            d0: [{"factor": x["factor"], "family": x.get("family"), "sign": x["sign"],
                  "ic": round(float(x.get("ic", 0.0)), 4), "q_bh": round(float(x.get("q_bh", 1.0)), 3)}
                 for x in sel]
            for d0, (sel, _meta, _st) in sorted(sel_cache.items())
        },
        "factor_selection_meta": {
            d0: {"method": meta.get("method"), "n_fdr_pass": int(meta.get("n_fdr_pass", 0)),
                 "fdr_fallback": bool(meta.get("fdr_fallback", False)), "n_selected": len(sel)}
            for d0, (sel, meta, _st) in sorted(sel_cache.items())
        },
        "comparison_to_v5": comparison,
        "caveats": [
            "RESEARCH ONLY; not whitelist/production; no clean future OOS.",
            "Return improvement comes mainly from higher concentration: high profile averages ~55% banks / ~65% financials, up to 20% single name and up to 80% industry; balanced averages ~31% banks / ~48% financials, up to 10% single / 35% industry.",
            "The 60-cell construction grid was explored on 2023-2026; u250/20-80 and u250/10-35 are mid-plateau choices, not the single best cell (u220/25-90 reached higher headline CAGR). Multiple-testing/DSR=0 means this is not statistically validated alpha.",
            "2024 is the largest contribution; 2023 is only 4 quarters and its design is contaminated by full-sample exploration; 2024-2026 are post-hoc; no clean OOS.",
            "Factor evidence is weak in recent years: 2022/2023 select 4 factors all q<=0.10; 2024/2025 have zero factors passing q<=0.10 and use the 6-factor family fallback (q 0.265-0.880); 2025 ocf_to_eps sign flips.",
            "Static latest industry (full-sample classification, a future-information approximation); top250 float_mcap proxy; mcap weights; stock returns use the fwd_1 total-return series (dividend/split adjusted), while HS300 is a price index.",
            "Execution is at signal-day close (not strict T+1); holding-period and monthly-path returns compound daily fwd_1 over the exact interval; the earlier month-end fwd_20 chaining inflated multi-month results and is superseded; HS300 month-end comparisons; no limit-up/suspension/impact/capacity; genuinely missing stock-period returns are filled with 0.",
            "2027-01-01 correction: all v4/v5/v6 holding-period returns were recomputed from exact daily total returns. v6 quarterly-high headline CAGR drops from the superseded 31.10% to 24.82% (balanced 27.07% to 22.97%); the old numbers must not be quoted.",
            "monthly_path points are labeled by the month-end they value; mdd_monthly_path is a monthly approximation, not daily MDD; annual/two-year period-end MDD=0 is an artifact.",
            "DSR uses 70 trials as a conservative floor (10 reported variants + 60 construction-grid cells); actual exploratory runs and factor-selection trials are higher; DSR=0 is expected and must not be read as evidence of no effect.",
            "G/H/C/D data remain missing; not fabricated into signals. The higher headline is not broad alpha and should not be sold as a validated strategy.",
        ],
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    ctx = RunContext.create("composite_enhance_v6",
                            config={"design": payload["design"], "variants": list(out_store)},
                            seeds=[], data_versions={"fullA_v2": "strict PIT rebuild 2027-01-01"},
                            notes="concentration-enhanced multi-cycle value/low-risk research; 60-cell construction grid disclosed")
    ctx.add_artifact(OUT_JSON, "result")
    ctx.add_artifact(OUT_TRADES, "trades")
    ctx.add_artifact(OUT_SELECTIONS, "selections")
    ctx.finalize(metrics={k: (v.get("all", {}) or {}).get("cagr") for k, v in out_store.items()})
    print("saved", OUT_JSON)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
