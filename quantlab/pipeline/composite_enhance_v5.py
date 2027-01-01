"""Composite enhancement v5: multi-cycle defensive value/low-risk core.

This is the high-annualized rebuild requested after v4.  v4 was deliberately
industry-neutral and family-balanced, which removed the value/low-risk bank
cycle and produced a modest ~7% annualized result.  v5:

* selects from the **value + low_risk** families (up to the top 3 FDR-passing
  factors per family, equal weight) using RAW (not industry-neutral) rank IC in
  the training window; if no factor passes FDR, falls back to the top 3 per family;
* re-estimates factors/signs annually, with quarterly/monthly/half-yearly/annual
  and 2-year holding-cycle sensitivity;
* uses top-300 float_mcap large-cap proxy, top-30 holdings, mcap weights,
  with two explicit concentration profiles:
    high      : single 10%, industry 50%  (high-annualized, bank/value cycle)
    balanced  : single  5%, industry 20%  (risk-controlled)
* reports by calendar year, market state and HHI state, block-bootstrap p-values,
  cost stress, multiple-testing/trial count, concentration warnings, and both
  period-end and monthly-path drawdowns.

RESEARCH ONLY — not a whitelist, not production.  The high annualized return is
largely a multi-year value/low-risk (bank/financial) style cycle, not broad
alpha; see the report before using any number.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..core import RunContext
from ..core.paths import REPORTS
from ..evaluation.metrics import deflated_sharpe_ratio
from .composite_enhance_v4 import (
    FACTORS,
    FAMILIES,
    _block_bootstrap_p,
    _load_monthly,
    _load_total_return_index,
    _metrics,
    _period_returns,
    _prepare_monthly_ic,
    _score_and_select,
    _select_factors,
    _state_labels,
    _turnover_cost,
)

CORE_FAMILIES = {"value": FAMILIES["value"], "low_risk": FAMILIES["low_risk"]}
PROFILES = {
    "high": {"max_stock": 0.10, "max_industry": 0.50, "label": "高年化（单票≤10%/行业≤50%）"},
    "balanced": {"max_stock": 0.05, "max_industry": 0.20, "label": "均衡（单票≤5%/行业≤20%）"},
}
CYCLES = {"monthly": 1, "quarterly": 3, "semi_annual": 6, "annual": 12, "two_year": 24}
PER_FAMILY = 3
UNIVERSE_TOP = 300
HOLD_N = 30
TRIALS = len(CYCLES) * len(PROFILES)
OUT_JSON = REPORTS / "composite_enhance_v5.json"
OUT_TRADES = REPORTS / "composite_enhance_v5_trades.csv"
OUT_SELECTIONS = REPORTS / "composite_enhance_v5_selections.csv"


def _signals(me: list[str], cycle: str) -> list[str]:
    if cycle == "monthly":
        return [m for m in me if "2022-12-01" <= m <= "2026-11-30"]
    if cycle == "quarterly":
        return [m for m in me if m[5:7] in ("03", "06", "09", "12") and "2022-12-01" <= m <= "2026-09-30"]
    if cycle == "semi_annual":
        return [m for m in me if m[5:7] in ("06", "12") and "2022-12-01" <= m <= "2026-06-30"]
    if cycle == "annual":
        return [m for m in me if m[5:7] == "12" and "2022-01-01" <= m <= "2025-12-31"]
    if cycle == "two_year":
        decs = [m for m in me if m[5:7] == "12" and "2022-01-01" <= m <= "2025-12-31"]
        return decs[::2]
    raise ValueError(cycle)


def _nearest_dec(me: list[str], sig: str, cycle: str) -> str:
    if cycle in ("annual", "two_year") or sig[5:7] == "12":
        return sig
    decs = [m for m in me if m[5:7] == "12" and m < sig]
    return decs[-1] if decs else sig


def _breakdown(rows: pd.DataFrame, col: str) -> dict:
    out = {}
    if col not in rows or rows.empty:
        return out
    for val, g in rows.groupby(col, dropna=False):
        if not len(g):
            continue
        nav = (1 + g["net"]).cumprod()
        ex = g["net"] - g["hs300"].fillna(0)
        out[str(val)] = {
            "periods": int(len(g)),
            "total": round(float(nav.iloc[-1] - 1), 4),
            "excess_hs_mean": round(float(ex.mean()), 4),
            "win_vs_hs": round(float((ex > 0).mean()), 3) if len(ex) else None,
        }
    return out


def _period_monthly_path(fwd_panel: pd.DataFrame, month_ends: list[str], signal_date: str,
                         codes: list[str], weights: dict[str, float], hold: int,
                         total_return_index: pd.DataFrame | None = None) -> list[float]:
    """Monthly gross NAV path within one holding period (buy-and-hold weights).

    Uses exact month-end total returns from daily fwd_1 (the same series as the
    headline holding-period return), with weights drifting each month.  The last
    point equals 1 + gross by construction.  ``fwd_panel`` is retained for
    backward compatibility and unused.
    """
    i = month_ends.index(signal_date)
    dates = month_ends[i:i + hold + 1]
    base = total_return_index if total_return_index is not None else _load_total_return_index()
    px = base.reindex(columns=list(codes)).loc[dates].ffill().fillna(1.0)
    r = np.column_stack([
        (px.iloc[j + 1] / px.iloc[j] - 1.0).fillna(0.0).to_numpy(dtype=float)
        for j in range(hold)
    ]) if hold > 0 else np.zeros((len(codes), 0))
    w = np.array([float(weights.get(c, 0.0)) for c in codes], dtype=float)
    if len(w) == 0 or w.sum() <= 0:
        w = np.full(len(codes), 1.0 / max(1, len(codes)))
    w = w / w.sum()
    nav, pts = 1.0, []
    for j in range(hold):
        rm = r[:, j]
        nav *= float(1.0 + (w * rm).sum())
        w = w * (1.0 + rm)
        if w.sum() > 0:
            w = w / w.sum()
        pts.append(nav)
    return pts


def main() -> int:
    out_store.clear()
    d, me, ind, breadth, fwd_panel = _load_monthly()
    # raw (not industry-neutral) IC: the value/low-risk bank cycle must be allowed
    ic, _ = _prepare_monthly_ic(d, fwd_col="fwd_20", industry_neutral=False)
    states = _state_labels(d, me, breadth)
    state_map = states.set_index("date")["state"].to_dict()
    hhi_path = REPORTS / "wealth" / "industry_concentration_monthly.csv"
    hhi_map = {}
    if hhi_path.exists():
        h = pd.read_csv(hhi_path, dtype={"ym": str})
        hhi_map = dict(zip(h["ym"], h["hhi_mcap_state"].astype(str)))
    sel_cache: dict[str, tuple[list[dict], dict, str]] = {}

    all_rows, all_sels = [], []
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
                    before = [m for m in me[:j] if m < sel_date]
                    train = before[-24:]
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
                codes = picks["code"].tolist()
                weights = dict(zip(picks["code"].astype(str), picks["weight"].astype(float)))
                picks_ind = dict(zip(picks["code"].astype(str), picks["industry"].astype(str)))
                ind_w = picks.groupby("industry")["weight"].sum().sort_values(ascending=False)
                ind_weight_rows.append(ind_w)
                rets, _ = _period_returns(d, sig, codes, weights, me, hold,
                                          universe_top=UNIVERSE_TOP, universe_col="float_mcap",
                                          fwd_panel=fwd_panel)
                turnover, cost = _turnover_cost(old, weights)
                gross = rets["gross"]
                net = (1 + gross) * (1 - cost) - 1
                net2 = (1 + gross) * (1 - 2 * cost) - 1
                # Monthly NAV path for a better drawdown estimate than the
                # period-end points only.  Cost is charged at period start.
                gross_path = _period_monthly_path(fwd_panel, me, sig, codes, weights, hold)
                base_nav = nav_global * (1.0 - cost)
                # Label the monthly path point by the month-end it is valued at.
                path_dates = me[me.index(sig) + 1:me.index(sig) + hold + 1]
                for dt_m, g_nav in zip(path_dates, gross_path):
                    monthly_path.append({"date": dt_m, "nav": round(float(base_nav * g_nav), 8)})
                nav_global = float(base_nav * gross_path[-1])
                end_date = rets["end_date"]
                # Calendar year in which this holding period starts (the
                # signal itself is the last trading day of the prior month).
                period_start_year = int(end_date[:4]) - max(1, hold // 12) + 1
                period_label = (f"{period_start_year}-{str(end_date[2:4])}" if hold == 24
                                else str(end_date[:4]))
                state = state_map.get(sig, state_map.get(sel_date, "neutral"))
                ym = sig[:7]
                rows.append({
                    "profile": profile, "cycle": cycle, "signal_date": sig,
                    "selection_date": sel_date, "end_date": end_date,
                    "return_year": str(end_date[:4]),
                    "period_label": period_label,
                    "period_start_year": str(period_start_year),
                    "period": (period_label if hold == 24 else
                               (end_date[:7] if hold == 1 else
                                (str(end_date[:4]) if hold >= 12 else
                                 f"{end_date[:4]}Q{(int(end_date[5:7])-1)//3+1}"))),
                    "state": state, "selection_state": state_sel,
                    "hhi_state": hhi_map.get(ym, "unknown"),
                    "exposure": 1.0, "n_picks": len(codes), "n_factors": len(selected),
                    "gross": gross, "turnover": turnover, "cost": cost,
                    "net": net, "net_stress2": net2, "pool": rets["pool"], "hs300": rets["hs300"],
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
                    "selected": selected, "n_factors": len(selected),
                    "picks": codes, "weights": weights,
                    "hold_n": len(codes), "turnover": turnover, "cost": cost,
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
                "profile_label": pcfg["label"],
                # A period belongs to 2023 validation only if it lies wholly in
                # 2023; the 2-year 2023-24 period is neither a 2023 validation
                # nor a 2024-2026 post-hoc period (it starts in 2023).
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
                "mdd_type": "mdd = period-end NAV drawdown; mdd_monthly_path = monthly NAV path drawdown (buy-and-hold weights, cost at period start; also an approximation, not daily)",
                "boot_p_excess_hs": (_block_bootstrap_p((r["net"] - r["hs300"]).to_numpy(),
                                                        block=12 if hold == 1 else (4 if hold == 3 else (2 if hold == 6 else 4)))
                                     if len(r) >= 8 else None),
                "boot_p_excess_pool": (_block_bootstrap_p((r["net"] - r["pool"]).to_numpy(),
                                                          block=12 if hold == 1 else (4 if hold == 3 else (2 if hold == 6 else 4)))
                                       if len(r) >= 8 else None),
                "dsr": None,
                "dsr_note": f"n_trials={TRIALS} (5 cycles x 2 profiles); factor-selection trials not included; not clean OOS",
            }
            try:
                dsr = deflated_sharpe_ratio(r["net"].to_numpy(), n_trials=TRIALS)
                out["dsr"] = round(float(dsr.get("dsr", np.nan)), 3) if np.isfinite(dsr.get("dsr", np.nan)) else None
            except Exception:
                pass
            # write into a store for final payload
            out_store[name] = out
            print(f"[v5] {name}: n={len(r)} ann={out['all'].get('cagr')} mdd={out['all'].get('mdd')} "
                  f"excess_hs={out['all'].get('excess_hs_mean')} t={out['all'].get('excess_hs_t')}", flush=True)
    if not all_rows:
        raise RuntimeError("composite_enhance_v5: no variant produced rows")
    trades = pd.concat(all_rows, ignore_index=True)
    sels_all = pd.concat(all_sels, ignore_index=True)
    trades.to_csv(OUT_TRADES, index=False, encoding="utf-8-sig")
    sc = sels_all.copy()
    sc["selected"] = sc["selected"].apply(lambda x: json.dumps(x, ensure_ascii=False))
    sc["picks"] = sc["picks"].apply(lambda x: "|".join(x))
    sc["weights"] = sc["weights"].apply(lambda x: json.dumps(x, ensure_ascii=False))
    sc.to_csv(OUT_SELECTIONS, index=False, encoding="utf-8-sig")
    qh = out_store.get("quarterly_high", {})
    qb = out_store.get("quarterly_balanced", {})
    qh_all = qh.get("all", {})
    qb_all = qb.get("all", {})
    payload = {
        "schema": "composite_enhance_v5",
        "generated_at": pd.Timestamp.now(tz="Asia/Shanghai").isoformat(timespec="seconds"),
        "data_version": "fullA_v2 strict PIT rebuild 2027-01-01",
        "primary": "quarterly_high (高年化) / quarterly_balanced (均衡)",
        "design": {
            "core_families": list(CORE_FAMILIES),
            "per_family": PER_FAMILY,
            "factor_selection": "raw (not industry-neutral) monthly rank IC; up to top 3 factors per family from those passing FDR; signs estimated; state-conditioned 70/30 where >=8 same-state months; BH-FDR q<=0.10; fallback to top 3 per family only when none pass; annual re-selection",
            "fdr_rule": "only factors passing BH-FDR q<=0.10, |IC|>=0.01 and |t|>=1.0 are selected (up to 3 per family); if none pass, fall back to top 3 per family; the number of selected factors can therefore be below 6",
            "universe": f"top {UNIVERSE_TOP} float_mcap (large-cap proxy, not official HS300 constituents)",
            "portfolio": f"top {HOLD_N} by composite; float-mcap weighted; profiles: high single10%/industry50%, balanced single5%/industry20%; additionally at most floor(30*industry_cap) stocks per industry (15 for high, 6 for balanced); static 128-industry classification",
            "cycles": CYCLES,
            "cost": "buy 7.5bp / sell 12.5bp; 2x stress; turnover/cost computed from adjacent target weights (no intra-period drift, no final liquidation); execution at signal-day close (not strict T+1); holding-period and monthly-path returns compound daily unfiltered fwd_1 over the exact interval (total return; no post-period leakage); HS300 compared at month-end closes; no limit-up/suspension/impact/capacity; genuinely missing stock-period returns filled with 0 and recorded",
            "train": "trailing 24 months strictly before selection date; 2023 validation segment (design-contaminated); 2024-2026 post-hoc; no clean OOS",
            "validation_rule": "val_2023 = holding periods wholly inside calendar 2023; posthoc_2024_2026 = periods starting in 2024 or later; the two-year 2023-24 period is excluded from both",
            "trial_count": TRIALS,
            "mdd_definition": "mdd is the max drawdown of period-end NAV points (quarterly mode: 16 quarter-end points, understates intra-period drawdown); mdd_monthly_path is the drawdown of the monthly NAV path (buy-and-hold weights, cost at period start), a better but still non-daily approximation; neither is a daily MDD",
            "short_cycle_note": "cycles shorter than 1 month were examined separately in A2 Fourier/spectral analysis: only weak weekly/biweekly calendar-adjacent peaks, no robust tradeable short cycle; v5 therefore does not claim a <1M tradeable cycle.",
        },
        "why_high_annualized": f"The high return is concentrated in the value + low-risk (bank/financial/defensive) multi-year style cycle; it is not broad-market alpha. The high profile allows 50% industry weight (vs 20% balanced). After correcting multi-period return accounting, high CAGR ({qh_all.get('cagr', 0.0)*100:.2f}%) is only about {(qh_all.get('cagr', 0.0)-qb_all.get('cagr', 0.0))*100:.2f}pp above balanced ({qb_all.get('cagr', 0.0)*100:.2f}%), so the concentration premium is negligible in this sample. Compare both and read the concentration/cycle caveats.",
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
        "caveats": [
            "RESEARCH ONLY; not whitelist/production; no clean future OOS.",
            f"High-annualized profile is bank/value/low-vol concentrated (up to 50% industry and 10% single stock); if the multi-year value/bank cycle reverses, returns can reverse. The high-vs-balanced gap is negligible ({qh_all.get('cagr', 0.0)*100:.2f}% vs {qb_all.get('cagr', 0.0)*100:.2f}% CAGR), and the high profile's monthly-path drawdown is worse ({qh.get('mdd_monthly_path', 0.0)*100:.2f}% vs {qb.get('mdd_monthly_path', 0.0)*100:.2f}%); the extra concentration is not compensated in this sample.",
            f"2024 is the largest contribution (quarterly high {qh.get('yearly', {}).get('2024', 0.0)*100:.2f}%); 2023 validation is only 4 quarters and is design-contaminated; 2026 positive but decelerating.",
            "2027-01-01 correction: holding-period returns now compound daily unfiltered fwd_1 over the exact interval (total return), replacing the old month-end fwd_20 chain; old v5 numbers (e.g. 24.75% quarterly high CAGR) are superseded and must not be quoted.",
            "RAW IC allows industry/value tilt; it is not industry-neutral. This is intentional for the value cycle, but means industry beta is part of the return.",
            "2-year cycle has only 2 non-overlapping periods; annual has 4; not statistically reliable. Period-end MDD=0 for these is an artifact; monthly-path MDD is shown instead.",
            "Static latest industry (full-sample classification, a future-information approximation); top300 float_mcap proxy; mcap weights; stock returns use the fwd_1 total-return series (dividend/split adjusted), while HS300 is a price index; turnover/cost ignores intra-period drift and final liquidation.",
            "Execution is at signal-day close (not strict T+1); holding-period returns compound daily fwd_1 over the exact interval (the old month-end fwd_20 chain was wrong for multi-month holds); HS300 is compared at month-end closes; no limit-up/suspension/impact/capacity; genuinely missing stock-period returns are filled with 0.",
            "FDR is enforced: 2022/2023 selected factors all have q<=0.10 (4 selected each, from 6 passing); 2024/2025 had zero factors passing q<=0.10 and used the family fallback (6 selected, q 0.265-0.880); 2025 ocf_to_eps sign flipped negative.",
            "mdd is period-end NAV drawdown; mdd_monthly_path is monthly-path drawdown; neither is a daily MDD. G/H/C/D data remain missing; not fabricated into signals.",
        ],
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    ctx = RunContext.create("composite_enhance_v5",
                            config={"design": payload["design"], "variants": list(out_store)},
                            seeds=[], data_versions={"fullA_v2": "strict PIT rebuild 2027-01-01"},
                            notes="multi-cycle defensive value/low-risk high-annualized research rebuild")
    ctx.add_artifact(OUT_JSON, "result"); ctx.add_artifact(OUT_TRADES, "trades"); ctx.add_artifact(OUT_SELECTIONS, "selections")
    ctx.finalize(metrics={k: (v.get("all", {}) or {}).get("cagr") for k, v in out_store.items()})
    print("saved", OUT_JSON)
    return 0


out_store: dict[str, dict] = {}


if __name__ == "__main__":
    raise SystemExit(main())
