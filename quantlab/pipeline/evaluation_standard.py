"""Unified evaluation standard v1 and retrospective scorecards.

Pre-registered in ``docs/混合增强与统一评估标准_预注册.md``.  Reads existing
outputs only: it does not refit models, change thresholds after results, or
alter published studies.  Adds a transparent minute-execution addendum (P4)
requested by the user on 2027-01-02; P4 can only lower the promotion ceiling
and does not change any published number or the P1-P3 gates.

RESEARCH ONLY. 2023-2026 has been observed; 2027 is reserved; no whitelist.
"""

from __future__ import annotations

import csv
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..core.paths import REPORTS

OUT_JSON = REPORTS / "evaluation_standard_v1.json"
OUT_CSV = REPORTS / "evaluation_standard_v1_strategies.csv"
PROTOCOL = "docs/混合增强与统一评估标准_预注册.md"
VERSION = "evaluation_standard_v1"
DATE = "2027-01-02"

AUDIT_JSON = REPORTS / "all_factor_audit_repair_v1.json"
AUDIT_CSV = REPORTS / "all_factor_audit_repair_ic.csv"
V6_JSON = REPORTS / "fullA_repair_v6.json"
V6_TRADES = REPORTS / "fullA_repair_v6_trades.csv"
ML_FILES = [
    ("v1", "fullA_repair_ml_selection_study.json", "fullA_repair_ml_selection_trades.csv"),
    ("v2", "fullA_repair_ml_selection_ext_study.json", "fullA_repair_ml_selection_ext_trades.csv"),
    ("v3", "fullA_repair_ml_selection_all_study.json", "fullA_repair_ml_selection_all_trades.csv"),
]
SIGNAL_Q_JSON = REPORTS / "signal_enhance_study.json"
SIGNAL_Q_TRADES = REPORTS / "signal_enhance_trades.csv"
SIGNAL_M_JSON = REPORTS / "signal_enhance_monthly_study.json"
SIGNAL_M_TRADES = REPORTS / "signal_enhance_monthly_trades.csv"
HYBRID_JSON = REPORTS / "hybrid_enhance_study.json"
HYBRID_TRADES = REPORTS / "hybrid_enhance_trades.csv"
MINUTE_EVIDENCE = REPORTS / "minute_evidence_v1.json"
MINUTE_FOCUS = REPORTS / "minute_focus_study.json"
FRONTIER_STUDY = REPORTS / "frontier_factor_study.json"
FRONTIER_PORTFOLIO = REPORTS / "frontier_portfolio_study.json"
PIT_FILL_STUDY = REPORTS / "pit_fill_study.json"
QUALITY_V2_STUDY = REPORTS / "quality_v2_study.json"
QUALITY_V2_PORTFOLIO = REPORTS / "quality_v2_portfolio_study.json"
QUALITY_CYCLE2_PORTFOLIO = REPORTS / "quality_cycle2_portfolio_study.json"
ACCRUAL_ENHANCE_STUDY = REPORTS / "accrual_enhance_study.json"
ACCRUAL_ENHANCE_PORTFOLIO = REPORTS / "accrual_enhance_portfolio_study.json"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _f(x):
    """Finite float or None (JSON-safe)."""
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _r(x, nd: int = 6):
    v = _f(x)
    return None if v is None else round(v, nd)


def _win_stats(frame: pd.DataFrame, ppy: int) -> dict:
    from .signal_enhance_monthly import win_stats

    return win_stats(frame, ppy=ppy)


def _trial_info(dsr) -> tuple[dict, float | None, int | None]:
    """Return reported DSR dict, conservative DSR, conservative trial count."""
    if not isinstance(dsr, dict):
        if dsr is None:
            return {}, None, None
        v = _f(dsr)
        return {"n_trials_70": v}, v, 70
    rep = {str(k): _f(v) for k, v in dsr.items()}
    trials = []
    for k in rep:
        m = re.fullmatch(r"n_trials_(\d+)", k)
        if m:
            trials.append((int(m.group(1)), rep[k]))
    if not trials:
        return rep, None, None
    n, v = max(trials, key=lambda x: x[0])
    return rep, v, n


def _trial_note(family: str, n: int | None, dsr: dict) -> str:
    if family == "v6":
        return ("n_trials=70 (10 reported variants + 60 construction-grid cells); "
                "variants-only n=10; factor-selection trials and extra sensitivity runs excluded")
    if family == "hybrid":
        return (f"n_trials={n} conservative (v6 70 + ML 24 + quarterly signal 8 + "
                "monthly signal 8 + hybrid 6); new-strategy count n=6")
    if family == "ml":
        return f"n_trials={n} conservative (v6 70 + prior ML/signal trials + new 8); new-strategy count n=8"
    return f"n_trials={n} conservative (v6 70 + ML 24 + signal trials); new-strategy count n=8"


# ---------------------------------------------------------------------------
# rubric
# ---------------------------------------------------------------------------

def build_rubric() -> dict:
    return {
        "version": VERSION,
        "date": DATE,
        "protocol": PROTOCOL,
        "scope": "Retrospective scoring of existing 2020-01..2026-11 research outputs + standard-setting. Does not turn any result into promotion evidence.",
        "principles": [
            "Evidence levels are distinct: factor IC / independent incremental IC / portfolio success / promotion evidence. Passing one never implies the next.",
            "Candidate != strong; IC significance != independent alpha; signal-layer success != portfolio success; backtest success != OOS validation.",
            "No threshold is changed after seeing results. Monthly is the current rebalance frequency for the signal/hybrid studies; quarterly results are historical context only.",
            "All current evidence is daily-close approximated execution on a repaired daily panel. Minute-level execution/capacity is an independent promotion gate (P4 addendum).",
        ],
        "evidence_levels": {
            "L1_factor_ic": "Full-A monthly rank IC with coverage/t/q/block-p/positive-month/early-late checks.",
            "L2_independent_incremental": "Incremental IC after controlling existing 32 factors, with incremental t and average |corr|.",
            "L3_portfolio": "Net portfolio return after turnover/costs under v6 construction; win rate, profit factor, payoff, drawdown, yearly consistency.",
            "L4_promotion": "Clean 2027 OOS, independent replication, conservative DSR>=0.95, and minute-level execution/capacity verification.",
        },
        "factor": {
            "G0_data_pit": {
                "requirement": "PIT/truncation audited, no look-ahead, keys/rows consistent, version and defects disclosed. G0 is evaluated at study level here: fullA_repair_v1 (null pctChg treated as 0% return) + truncation audits for Alpha360/Alpha101/derived6; existing-32 truncation is inherited from prior audit, not independently re-audited this round. PR #102's stricter explicit-halt/contiguous-return policy is NOT applied to fullA_repair_v1; its results are not transferable to these numbers.",
                "study_level": True,
            },
            "G1_statistics": {
                "coverage_full_min": 0.80,
                "abs_mean_ic_min": 0.01,
                "abs_t_min": 2.0,
                "bh_q_max": 0.10,
                "block_p_max": 0.10,
                "sign_consistent_positive_month_rate_min": 0.55,
                "early_late_same_sign": True,
                "note": "'Positive month' means IC in the factor's stated direction: raw positive-month rate for positive-IC factors, 100% - raw positive-month rate for negative-IC factors. This sign-orientation rule prevents penalising low-risk factors whose raw IC is negative.",
            },
            "G2_independence": {
                "incremental_ic_gt": 0.0,
                "incremental_t_min": 2.0,
                "mean_abs_corr_existing32_max": 0.85,
                "note": "Controls existing 32 factors; does not yet enforce pairwise max-correlation among all 691 factors.",
            },
            "G3_robustness": {
                "months_full_min": 60,
                "early_late_same_sign": True,
                "frequency_cost_robustness": "not_assessed_per_factor_in_v1",
                "oos_2027": "pending",
                "note": "G3_full is not granted in this round; frequency/cost robustness and 2027 OOS are unverified.",
            },
            "ratings": {
                "S": "Promotion-ready: G0+G1+G2+G3 + 2027 OOS + independent replication + DSR>=0.95. None in this round.",
                "A": "Independent research candidate: G0+G1+G2; NOT promotion-ready. May still be duplicated by another A candidate and has no 2027 OOS.",
                "B": "Single-signal candidate: G0+G1, G2 not passed (not independently additive vs existing 32).",
                "C": "Observation only: coverage and |IC| pass but not G1 (weak/inconsistent), G2 not passed.",
                "D": "Fails basic evidence: coverage or |IC| below floor, or no supporting t/q/block/positive-month evidence.",
            },
        },
        "strategy": {
            "P0_data_accounting": "Repaired fullA panel, disclosed PIT/execution assumptions, same cost/universe/caps engine; no hidden parameter change.",
            "P1_performance": {
                "net_cagr_vs_benchmark": "strictly greater than same-frequency v6 benchmark; for v6 baseline itself, positive net CAGR",
                "cost_stress2_cagr_gt": 0.0,
                "avg_turnover_max": 1.5,
            },
            "P2_success_and_risk": {
                "win_rate_min": 0.55,
                "profit_factor_min": 1.5,
                "payoff_ratio_min": 1.5,
                "path_mdd_max_abs": 0.20,
                "yearly_consistency": ">=3 of 4 years positive OR worst year >= -5%",
            },
            "P3_promotion_evidence": {
                "dsr_conservative_min": 0.95,
                "clean_2027_oos": True,
                "independent_replication": True,
                "note": "Conservative DSR means the largest disclosed trial count; all current DSR values are 0.",
            },
            "P4_minute_execution_addendum": {
                "added": DATE,
                "reason": "User constraint: evaluation/execution should not rely on quarterly/monthly close approximation; minute-level execution must be verified.",
                "requirement": "Independent minute-level cash/position replay of the exact strategy: signal availability time, execution window (e.g. 10:06-10:15), limit-up/limit-down, suspension, T+1, lot size, minimum commission, participation and capacity.",
                "applies_to": "all strategies equally; promotion-ready (A) requires P4. P4 does not change P1-P3 or any published number.",
                "current_status": "No strategy has a full, merged, exact 16-quarter/48-month minute replay. Codex branch research/ml89-minute-review @60bd4ad1 provides 946-day minute ledgers for #89 frozen picks (v6 high 27.19%/Sharpe 1.563/MDD -10.73%; v6 balanced 25.25%/1.493/-8.96%; all 8 old ML below v6). This round's focused replay extends exact minute cash ledgers to 42 strategies: v6 quarterly high 27.16% (reconciles to Codex 27.19%), v6 monthly high 28.95%, H10 high 28.35%, H20 high 24.55%, H20 balanced 22.41%, all ML and signal strategies below same-frequency v6. Monthly covers 47 full months, quarterly 15 full quarters + partial Q4 (to 2026-11-30). All 42 are partial evidence only; P4 full-pass count remains 0.",
                "data_context": {
                    "external_minute_archive": "dwjoeikr/cn-ashare-1min pinned revision; ingest/store tooling in quantlab.intraday; ~29 GB input; not present in this local clone.",
                    "known_minute_evidence": "v5 fixed historical picks: 183 stocks, 174,492 stock-days, 10:06-10:15 execution windows, 21,529 child fills; not v6/hybrid.",
                    "codex_minute_branch": "research/ml89-minute-review @60bd4ad1 (no PR open when reviewed); report reports/crossmarket/ML_CASH.md; 946 days 2023-01-03..2026-11-30, 30 accounts, 33,247 child fills; snapshot reports/minute_evidence_v1.json. v6 high 27.19% / balanced 25.25%; all 8 ML below same-profile v6.",
                    "focused_replay": "42 strategies (6 hybrid + 8 signal monthly + 24 repaired ML + 4 v6), 451 symbols, 990 dates, 174 remote archive shards, 5.34m valid minute rows; reports/minute_focus_study.json; v6 quarterly reconciliation annual high 27.164% vs 27.191%, balanced 25.232% vs 25.252%; 2x-cost and 1% participation stress for 18 primary/control strategies.",
                    "pr101_overnight_reference": "15 US stocks/ETFs aligned to A-share 10:00 clock; usable as overnight reference data, not A-share minute execution.",
                    "pr102_strict_returns": "explicit_halts_and_contiguous_returns_v1 rebuilds fullA returns; not applied to fullA_repair_v1 and not a minute dataset.",
                },
            },
            "ratings": {
                "A": "Promotion candidate: P0+P1+P2+P3+P4 all pass. None in this round.",
                "B": "Research strategy candidate: P0+P1+P2 pass, P3/P4 fail.",
                "B0": "v6 benchmark role, even if P0-P2 pass; DSR=0/concentration/no clean OOS keeps it out of A.",
                "C": "Signal may be researchable but portfolio fails P1 or P2 (or lacks execution validation).",
                "D": "Fails P0 (data/accounting) or has no positive net evidence.",
            },
        },
        "trial_accounting": {
            "v6": "70 trials (10 variants + 60 grid cells); variants-only 10.",
            "ml": "v1: 8 new / 78 conservative; v2: 8 new / 86; v3: 8 new / 94.",
            "signal_quarterly": "8 new / 102 conservative.",
            "signal_monthly": "8 new / 110 conservative (corrects the pre-registered 102 that omitted the 8 prior quarterly signal trials).",
            "hybrid": "6 new / 116 conservative (v6 70 + ML 24 + signal 8+8 + hybrid 6).",
            "frontier": "6 new / 122 conservative (v6 70 + ML 24 + signal 8+8 + hybrid 6 + frontier tilt/pure 6); factor family: 17 separate frontier tests, BH within the 17 only.",
            "data_completion": "5 new fundamental/PIT factor tests / 0 new strategies; BH within the 5 only; independent data-completion layer.",
            "quality_v2": "6 new quality/profitability/investment factor tests + 4 v6 tilt accounts (Cycle 1) + 4 Cycle-2 exploratory accounts; conservative DSR 130; same-sample exploratory.",
            "accrual_enhance": "4 new accrual-construction factor tests + 4 v6 tilt accounts; conservative DSR 134; same-sample exploratory; factor BH within the 4 only.",
        },
        "frontier_layer": {
            "scope": "separate 17-factor research layer; does NOT change the frozen 691-factor scorecard, 50-strategy scorecard, v6, whitelist or promotion counts",
            "g1": "coverage>=0.80, |IC|>=0.01, |t|>=2, BH q<=0.10, block p<=0.10, sign-consistent rate>=0.55, early/late same sign (BH across 17)",
            "g2a": "oriented incremental IC vs existing32+size >0, t>=2, mean |corr existing32|<=0.85",
            "g2b": "oriented incremental IC vs existing32+size+top30 prior incremental factors >0, t>=2",
            "novelty": "max over 691 existing factors of mean |monthly rank corr|<=0.85 and max single-month |corr|<=0.98",
            "ratings": {
                "A": "G1 + sign_confirmed + G2a + G2b + novelty; independent research candidate only",
                "B": "G1 + sign_confirmed + G2a but not A",
                "C": "G1 but not A/B (including zero expected sign or failed independence)",
                "D": "fails G1",
                "S": 0,
            },
            "portfolio": "F_all = equal-weight oriented rank of 13 pre-registered non-zero-sign factors, min 8 finite; F10_high (w=10%, high caps) primary vs v6 monthly high daily-close; F20/balanced sensitivity; pure F_all exploratory; 48 monthly signals, same top250/top30/caps/costs.",
            "promotion": "No A-grade factor and no promotion; F_passed not constructed (<3 A factors); full P4 remains 0; 2027 OOS reserved; whitelist active=[].",
        },
        "data_completion_layer": {
            "scope": "5 fundamental/PIT factors from newly completed full-A balance sheet, cash flow and dividend data; separate layer; does NOT change frozen 691/50 counts, v6, whitelist or promotion",
            "data": "balance_pit (151,399 rows / 5,258 codes / 31 quarters), cashflow_pit (154,763 / 5,258 / 31), dividend events (28,041 / 4,949 / 31), fundamentals_pit_ext (154,217 / 5,223 / 31); 93/93 quarterly bulk requests, 0 failures",
            "pit_rules": "balance/cashflow effective_date=notice_date+1 calendar day; dividends only implemented (实施分配) and ex_date; no negative shift; no future reports; truncation check at 2023-06-30 max_abs_diff=0",
            "gates": "same G1/G2a/G2b/novelty as frontier layer; A=G1+sign_confirmed+G2a+G2b+novelty",
            "novelty_coverage": "correlations are computed only in months where the new factor covers >=50% of y-valid rows and >=200 stocks, consistent with the IC coverage rule; this prevents one-observation months from producing spurious |corr|=1",
            "ratings": {"A": 1, "B": 0, "C": 2, "D": 2, "S": 0},
            "A_candidates": ["accruals"],
            "not_built": ["SUE (no analyst consensus)", "true float_mktcap (only float_mcap proxy)", "historical PIT industry (only current snapshot)", "delisted universe", "strict first-release PIT"],
            "promotion": "accruals is an independent research candidate only; no strategy test, no P4, no 2027 OOS, no promotion; whitelist empty.",
        },
        "quality_enhancement_layer": {
            "scope": "top-journal quality/profitability/investment factors intended to strengthen the current strongest v6 value+low_risk cluster; separate; no change to 691/50 counts, v6 or whitelist",
            "factors": "gross_profitability, roa, cfo_to_assets, gross_margin_change, inventory_growth, receivables_growth; F_quality = accruals(-) + six factors equal-weight oriented rank; minimum 5/7 finite",
            "ratings": {"A": 0, "B": 0, "C": 0, "D": 6, "S": 0, "F_quality": "D"},
            "portfolio": "Q10_high (F_quality 10%) 22.43% vs v6 25.14% (-2.71pp); Q10_balanced 17.79% vs 19.04%; all four Cycle-1 tilts fail; Cycle-2 A10_high 24.35% (-0.79pp), C10_high 22.91% (-2.23pp); C10_balanced +0.34pp is noise (t=0.21)",
            "verdict": "top-journal quality factors did NOT systematically enhance v6; current strongest cluster remains value+low_risk; no promotion; Cycle 2 is same-sample exploratory, not confirmatory.",
        },
        "accrual_enhancement_layer": {
            "scope": "four accrual constructions around the only A-grade new factor accruals, intended to improve signal quality and v6 conversion; separate; no change to 691/50 counts, v6 or whitelist",
            "factors": "accruals_ttm (4-quarter sum of single-quarter net_profit minus ocf / total assets), accruals_annual (annual net_profit minus ocf / average total assets), accruals_ps ((eps - ocf_ps)/bps), accruals_sales ((net_profit - ocf_cum)/revenue); all expected sign negative",
            "ratings": {"A": 2, "B": 0, "C": 0, "D": 2, "S": 0, "A_factors": ["accruals_ps", "accruals_sales"]},
            "portfolio": "all four 10% v6 monthly-high tilts fail: TTM10 22.99% (-2.15pp; Sharpe 1.30 vs 1.37; MDD -6.40% vs -8.48%), Annual10 20.13% (-5.01pp), PS10 18.37% (-6.77pp), Sales10 16.75% (-8.39pp); DSR (4/134) all 0; w=0 reconciliation exact",
            "verdict": "accrual construction enhancements did NOT enhance v6; primary (TTM) and secondary (annual) pre-registered comparisons fail; A-grade PS/Sales are sensitivity accounts and also fail; original YTD accruals A10_high 24.35% (-0.79pp) remains the least-bad accrual tilt and also fails; v6 remains strongest; no promotion.",
        },
        "known_limitations": [
            "G1 is a weak discriminator here: overlapping 20-day labels over 83 months make 577/691 factors pass; independence G2 is the binding factor gate (37 pass, 27 also pass G1).",
            "Factor ratings do not include pairwise max-correlation dedup; exact duplicates remain in A.",
            "B is a broad 'statistical single-signal candidate' bucket, not a recommendation.",
            "No clean 2027 OOS, no independent replication, no minute execution/capacity for the scored strategies.",
            "Static industry, top250 proxy universe, no limit-up/suspension/T+1/lot/minimum-commission/tax/impact modelling in the scored backtests.",
            "Frontier layer is separate: daily BNS is a coarse proxy; residual momentum is unavailable before 2020-07; top30 controls come from the same 2020-2026 sample; 17-family BH does not correct the full factor-mining history; F_all is not independent of existing 32+size and pure F_all fails; F10_high has no minute replay.",
            "Data-completion layer: Eastmoney notice dates may be restatements (not strict first-release PIT); accruals is YTD total-asset accrual, not annualized; payout is annual-report-only; dividend_yield is realized ex-date trailing 12m; SUE, true float_mktcap, historical PIT industry and delisted universe remain missing; 5-family BH only.",
            "Quality enhancement layer: all 6 top-journal factors fail G1 (D); F_quality D (IC +0.0081, t 0.77); quality tilts hurt v6 (Q10_high -2.71pp); Cycle 2 same-sample exploratory accruals/core-quality tilts fail primary (A10_high -0.79pp; C10_high -2.23pp); only balanced core +0.34pp is noise. No promotion.",
            "Accrual-enhancement layer is separate and negative in portfolio: 4 accrual constructions, A=2 (accruals_ps, accruals_sales), D=2 (accruals_ttm, accruals_annual); TTM/annual suffer from cashflow notice-date lag and low early coverage (58.98%/26.90%); all four 10% v6 tilts fail (TTM10 -2.15pp, Annual10 -5.01pp, PS10 -6.77pp, Sales10 -8.39pp); DSR 4/134 all 0; original YTD accruals A10_high -0.79pp also fails. A-grade factor status is not portfolio increment; no promotion.",
        ],
    }


# ---------------------------------------------------------------------------
# factor scorecard
# ---------------------------------------------------------------------------

def build_factor_scorecard() -> dict:
    if not AUDIT_CSV.exists():
        raise FileNotFoundError(AUDIT_CSV)
    a = pd.read_csv(AUDIT_CSV)
    audit = _read_json(AUDIT_JSON)
    a["same_sign"] = (a["mean_ic_early"] * a["mean_ic_late"]) > 0
    a["sign_consistent_rate"] = np.where(
        a["mean_ic_full"] >= 0, a["positive_rate_full"], 1.0 - a["positive_rate_full"]
    )
    a["G1"] = (
        (a["coverage_full"] >= 0.80)
        & (a["mean_ic_full"].abs() >= 0.01)
        & (a["t_full"].abs() >= 2.0)
        & (a["q_full"] <= 0.10)
        & (a["block_p_full"] <= 0.10)
        & (a["sign_consistent_rate"] >= 0.55)
        & a["same_sign"]
    )
    a["G2"] = (
        (a["incremental_ic_full"] > 0.0)
        & (a["incremental_t"] >= 2.0)
        & (a["mean_abs_corr_existing32"] <= 0.85)
    )
    a["G3_partial"] = (a["n_full"] >= 60) & a["same_sign"]
    some = (
        (a["coverage_full"] >= 0.80)
        & (a["mean_ic_full"].abs() >= 0.01)
        & (
            (a["t_full"].abs() >= 2.0)
            | (a["q_full"] <= 0.10)
            | (a["block_p_full"] <= 0.10)
            | (a["sign_consistent_rate"] >= 0.55)
        )
    )
    a["rating"] = np.select(
        [a["G1"] & a["G2"], a["G1"], some],
        ["A", "B", "C"],
        default="D",
    )
    # G3 full is explicitly not granted this round; S requires 2027 OOS + replication + DSR.
    a["G3_full"] = False
    a["promotion_ready"] = False

    def _rec(r) -> dict:
        return {
            "factor": str(r.factor),
            "source": str(r.source),
            "subfamily": str(r.subfamily) if pd.notna(r.subfamily) else None,
            "is_existing32": bool(r.is_existing32),
            "rating": str(r.rating),
            "evidence_level": "L2_independent_incremental" if r.rating == "A" else (
                "L1_factor_ic" if r.rating == "B" else ("L0_weak" if r.rating == "C" else "none")
            ),
            "promotion_ready": False,
            "gates": {
                "G0_study_level": True,
                "G1": bool(r.G1),
                "G2": bool(r.G2),
                "G3_partial": bool(r.G3_partial),
                "G3_full": False,
            },
            "metrics": {
                "coverage_full": _r(r.coverage_full, 4),
                "mean_ic_full": _r(r.mean_ic_full, 6),
                "t_full": _r(r.t_full, 3),
                "p_full": _r(r.p_full, 6),
                "q_full": _r(r.q_full, 6),
                "block_p_full": _r(r.block_p_full, 6),
                "positive_rate_full_raw": _r(r.positive_rate_full, 4),
                "sign_consistent_rate": _r(r.sign_consistent_rate, 4),
                "n_full": int(r.n_full) if pd.notna(r.n_full) else None,
                "mean_ic_early": _r(r.mean_ic_early, 6),
                "mean_ic_late": _r(r.mean_ic_late, 6),
                "early_late_same_sign": bool(r.same_sign),
                "mean_abs_corr_existing32": _r(r.mean_abs_corr_existing32, 4),
                "incremental_ic_full": _r(r.incremental_ic_full, 6),
                "incremental_t": _r(r.incremental_t, 3),
                "incremental_n": int(r.incremental_n) if pd.notna(r.incremental_n) else None,
            },
            "data_quality_flag": str(r.data_quality_flag),
            "truncation_status": str(r.truncation_status),
            "audit_candidate_old_rule": bool(r.candidate),
        }

    factors = [_rec(r) for r in a.itertuples()]
    by_rating = a["rating"].value_counts().to_dict()
    rcount = {k: int(by_rating.get(k, 0)) for k in ("S", "A", "B", "C", "D")}
    rcount["S"] = 0
    a_rows = a[a["rating"] == "A"].sort_values("incremental_ic_full", ascending=False)

    def _brief(x) -> dict:
        return {
            "factor": str(x.factor),
            "source": str(x.source),
            "mean_ic_full": _r(x.mean_ic_full, 4),
            "t_full": _r(x.t_full, 2),
            "q_full": _r(x.q_full, 6),
            "block_p_full": _r(x.block_p_full, 6),
            "sign_consistent_rate": _r(x.sign_consistent_rate, 3),
            "incremental_ic_full": _r(x.incremental_ic_full, 4),
            "incremental_t": _r(x.incremental_t, 2),
            "mean_abs_corr_existing32": _r(x.mean_abs_corr_existing32, 3),
            "n_full": int(x.n_full) if pd.notna(x.n_full) else None,
        }

    # Exact metric duplicates inside A (same IC family / near-identical signal).
    groups: dict[tuple, list[str]] = {}
    for r in a_rows.itertuples():
        key = (round(float(r.mean_ic_full), 6), round(float(r.incremental_ic_full), 6),
               round(float(r.incremental_t), 3), round(float(r.q_full), 8))
        groups.setdefault(key, []).append(str(r.factor))
    dup_groups = [g for g in groups.values() if len(g) > 1]

    # High |IC| but not independent: the main lesson from the audit.
    ic_only = a[(a["G1"]) & (~a["G2"])].sort_values("mean_ic_full", key=lambda s: s.abs(), ascending=False)
    g1_fail_reasons = {
        "coverage": int((a["coverage_full"] < 0.80).sum()),
        "abs_t_lt_2": int((a["t_full"].abs() < 2.0).sum()),
        "q_gt_0.10": int((a["q_full"] > 0.10).sum()),
        "block_p_gt_0.10": int((a["block_p_full"] > 0.10).sum()),
        "sign_consistent_rate_lt_0.55": int((a["sign_consistent_rate"] < 0.55).sum()),
        "early_late_sign_mismatch": int((~a["same_sign"]).sum()),
    }
    tq = audit.get("truncation_audit", {}) or {}
    dq = audit.get("data_quality", {}) or {}
    return {
        "as_of": DATE,
        "source": "reports/all_factor_audit_repair_ic.csv + reports/all_factor_audit_repair_v1.json",
        "universe": {
            "n_factors_audited": int(len(a)),
            "catalog_total": audit.get("catalog_total"),
            "not_imported": audit.get("n_excluded"),
            "old_candidate_rule_count": int(a["candidate"].sum()) if "candidate" in a else None,
            "old_candidate_rule": audit.get("candidate_rule"),
            "periods": audit.get("periods"),
        },
        "g0_study_level": {
            "pass": bool(tq.get("pass", False)),
            "panel": audit.get("repair", {}).get("panel"),
            "repair_protocol": audit.get("repair", {}).get("protocol"),
            "truncation_audit_pass": tq.get("pass"),
            "truncation_sample_codes": tq.get("sample_codes"),
            "truncation_cutoffs": tq.get("cutoffs"),
            "data_quality_issue": dq.get("issue"),
            "data_quality_handling": dq.get("handling"),
            "data_quality_flag_counts": a["data_quality_flag"].value_counts().to_dict(),
            "note": "Per-factor G0 is study-level only; existing-32 truncation/PIT is inherited from the prior audit and flagged in truncation_status.",
            "strict_return_policy": {
                "policy": "explicit_halts_and_contiguous_returns_v1",
                "source": "PR #102 / docs/FULLA_RETURNS.md",
                "applied_to_these_results": False,
                "note": "Stricter rebuild distinguishes explicit trading halts from unknown pctChg and missing days; fullA_repair_v1 (PR #98) treats missing pctChg as 0% return. Do not transfer PR #98 numbers to the strict policy; strict panel needs separate rebuild/audit.",
            },
        },
        "summary": {
            "n_factors": int(len(a)),
            "g1_pass": int(a["G1"].sum()),
            "g2_pass": int(a["G2"].sum()),
            "g1_and_g2_pass": int((a["G1"] & a["G2"]).sum()),
            "g3_partial_pass": int(a["G3_partial"].sum()),
            "g3_full_pass": 0,
            "ratings": rcount,
            "a_candidates": int(rcount["A"]),
            "a_metric_distinct_groups": int(len(groups)),
            "a_exact_duplicate_groups": dup_groups,
            "promotion_ready": 0,
            "s_rating": 0,
        },
        "g1_fail_reason_counts": g1_fail_reasons,
        "binding_gate": "Independence (G2) is the binding factor gate: 577 pass G1, 37 pass G2, 27 pass both. G1 alone is a weak discriminator under overlapping 20-day labels; B is a wide candidate bucket, not a recommendation.",
        "a_candidates": [_brief(x) for x in a_rows.itertuples()],
        "top_ic_but_not_independent": [_brief(x) for x in ic_only.head(12).itertuples()],
        "factors": factors,
        "caveats": [
            "No 2027 OOS, no independent replication, no per-factor frequency/cost robustness, no DSR at factor level.",
            "A means independent research candidate vs existing 32, not pairwise-independent among the 691 and not promotion-ready.",
            "G1 sign-consistent rate uses the factor's stated direction; raw positive rate is also stored.",
            "Factor G0 is study-level; 32 existing factors' truncation status is inherited and disclosed.",
        ],
    }


# ---------------------------------------------------------------------------
# strategy scorecard
# ---------------------------------------------------------------------------

def _comparison_fields(comp: dict, benchmark_key: str, family: str) -> dict:
    if not comp:
        return {"relative_cagr_pp": None, "win_vs_v6": None, "delta_t": None, "delta_block_p": None}
    field = {"ml": "ml_minus_v6_cagr_pp", "signal": "enh_minus_v6_cagr_pp",
             "hybrid": "hybrid_minus_v6_cagr_pp"}.get(family)
    return {
        "relative_cagr_pp": _r(comp.get(field), 2) if field else None,
        "win_vs_v6": _r(comp.get("win_vs_v6"), 3),
        "delta_t": _r(comp.get("delta_t"), 2),
        "delta_block_p": _r(comp.get("delta_block_p"), 4),
        "comparison_periods": comp.get("periods"),
        "comparison_benchmark": comp.get("benchmark"),
    }


def _make_record(key: str, family: str, frequency: str, profile: str, s: dict, win: dict,
                 benchmark_key: str | None, comparison: dict, is_benchmark: bool,
                 protocol: str, extra_note: str = "") -> dict:
    allm = s.get("all", {}) or {}
    stress = s.get("cost_stress2_all", {}) or {}
    dsr_rep, dsr_gate, trials = _trial_info(s.get("dsr"))
    if "dsr_variants_only" in s and s["dsr_variants_only"] is not None:
        dsr_rep["variants_only_n10"] = _f(s["dsr_variants_only"])
    yearly = {str(k): _f(v) for k, v in (s.get("yearly", {}) or {}).items()}
    yearly = {k: v for k, v in yearly.items() if v is not None}
    pos_years = sum(1 for v in yearly.values() if v > 0)
    worst_year = min(yearly.values()) if yearly else None
    mdd = _f(s.get("mdd_monthly_path"))
    cagr = _f(allm.get("cagr"))
    turnover = _f(allm.get("avg_turnover"))
    stress2 = _f(stress.get("cagr"))
    w = win or {}
    rec = {
        "key": key,
        "family": family,
        "frequency": frequency,
        "profile": profile,
        "periods": int(allm.get("periods")) if allm.get("periods") is not None else w.get("n"),
        "protocol": protocol,
        "is_benchmark": bool(is_benchmark),
        "benchmark_key": benchmark_key,
        "net_cagr": _r(cagr, 5),
        "sharpe": _r(allm.get("sharpe"), 3),
        "path_mdd": _r(mdd, 5),
        "avg_turnover": _r(turnover, 4),
        "total_cost": _r(allm.get("total_cost"), 5),
        "cost_stress2_cagr": _r(stress2, 5),
        "yearly_returns": yearly,
        "positive_years": int(pos_years),
        "worst_year": _r(worst_year, 5),
        "win_stats": w,
        "win_rate": _r(w.get("win_rate"), 4),
        "profit_factor": _r(w.get("profit_factor"), 3),
        "payoff_ratio": _r(w.get("payoff_ratio"), 3),
        "worst_period": _r(w.get("min_net"), 5),
        "median_period": _r(w.get("median_net"), 5),
        "period_std": _r(w.get("std_net"), 5),
        "dsr_reported": dsr_rep,
        "dsr_conservative": _r(dsr_gate, 3),
        "trial_count_conservative": trials,
        "trial_note": _trial_note(family, trials, dsr_rep),
        "oos_2027": "not_available_pending",
        "independent_replication": False,
        "minute_execution_verified": False,
        "execution": "signal-day close (daily) approximation; no minute execution/capacity replay",
        "data_panel": "fullA_repair_v1",
        "extra_note": extra_note,
    }
    rec.update({k: v for k, v in _comparison_fields(comparison, benchmark_key or "", family).items()})
    return rec


def _apply_gates_and_rating(rec: dict, records: dict) -> None:
    bench = records.get(rec["benchmark_key"]) if rec["benchmark_key"] else None
    bench_cagr = _f(bench["net_cagr"]) if bench else None
    rec["benchmark_cagr"] = _r(bench_cagr, 5)
    if rec["relative_cagr_pp"] is None and bench_cagr is not None and rec["net_cagr"] is not None:
        rec["relative_cagr_pp"] = round((rec["net_cagr"] - bench_cagr) * 100, 2)

    cagr = _f(rec["net_cagr"])
    stress2 = _f(rec["cost_stress2_cagr"])
    turnover = _f(rec["avg_turnover"])
    p1_perf = (cagr > bench_cagr) if bench_cagr is not None and cagr is not None else (cagr is not None and cagr > 0)
    p1_cost = stress2 is not None and stress2 > 0
    p1_turn = turnover is not None and turnover <= 1.5
    p1 = bool(p1_perf and p1_cost and p1_turn)

    win = _f(rec["win_rate"])
    pf = _f(rec["profit_factor"])
    payoff = _f(rec["payoff_ratio"])
    mdd = _f(rec["path_mdd"])
    p2_win = win is not None and win >= 0.55
    p2_pf = pf is not None and pf >= 1.5
    p2_payoff = payoff is not None and payoff >= 1.5
    p2_mdd = mdd is not None and mdd >= -0.20
    p2_years = rec["positive_years"] >= 3 or (
        rec["worst_year"] is not None and rec["worst_year"] >= -0.05
    )
    p2 = bool(p2_win and p2_pf and p2_payoff and p2_mdd and p2_years)

    dsr_gate = _f(rec["dsr_conservative"])
    # P3 also requires clean 2027 OOS and independent replication; both are
    # unavailable for every strategy in this round, so P3 is always False.
    p3 = False
    p4 = bool(rec["minute_execution_verified"])
    p0 = True

    if p0 and p1 and p2 and p3 and p4:
        rating = "A"
    elif p0 and p1 and p2:
        rating = "B0" if rec["is_benchmark"] else "B"
    elif p0:
        rating = "C"
    else:
        rating = "D"

    rec["gates"] = {
        "P0_data_accounting": p0,
        "P1": p1,
        "P1_detail": {"beats_benchmark_or_positive": bool(p1_perf), "cost_stress2_positive": bool(p1_cost),
                      "turnover_le_1.5": bool(p1_turn)},
        "P2": p2,
        "P2_detail": {"win_rate_ge_0.55": bool(p2_win), "profit_factor_ge_1.5": bool(p2_pf),
                      "payoff_ge_1.5": bool(p2_payoff), "path_mdd_le_20pct": bool(p2_mdd),
                      "yearly_consistency": bool(p2_years)},
        "P3": p3,
        "P4_minute_execution": p4,
    }
    rec["rating"] = rating
    rec["rating_label"] = {
        "A": "晋升候选", "B": "研究策略候选", "B0": "v6基准", "C": "信号可研究但组合不成立/未过门槛",
        "D": "不通过",
    }[rating]
    rec["promotion_ready"] = rating == "A"
    rec["missing_for_promotion"] = [
        x for x, ok in (
            ("P3: conservative DSR>=0.95", p3),
            ("P3: clean 2027 OOS", False),
            ("P3: independent replication", False),
            ("P4: minute execution/capacity verification", p4),
        ) if not ok
    ]


def build_strategy_scorecard() -> dict:
    records: dict[str, dict] = {}
    win_map: dict[str, dict] = {}

    def _add(key, family, frequency, profile, s, benchmark_key, comparison, is_benchmark, protocol, extra=""):
        ppy = 12 if frequency == "monthly" else 4
        w = win_map.get(key)
        if w is None:
            raise KeyError(f"win_stats missing for {key}; trades files incomplete")
        records[key] = _make_record(key, family, frequency, profile, s, w, benchmark_key,
                                    comparison, is_benchmark, protocol, extra)

    # --- v6 baseline (repaired) ---
    if not V6_JSON.exists() or not V6_TRADES.exists():
        raise FileNotFoundError("repaired v6 outputs missing")
    v6 = _read_json(V6_JSON)
    v6t = pd.read_csv(V6_TRADES)
    for cycle in ("quarterly", "monthly"):
        for profile in ("high", "balanced"):
            key = f"v6_{cycle}_{profile}"
            g = v6t[v6t["cycle"].eq(cycle) & v6t["profile"].eq(profile)]
            win_map[key] = _win_stats(g, 12 if cycle == "monthly" else 4)
            s = v6["variants"][f"{cycle}_{profile}"]
            records[key] = _make_record(
                key, "v6", cycle, profile, s, win_map[key], None, {}, True,
                "docs/fullA复权修复与基线重跑.md",
                "v6 repaired baseline; B0 reference, not a promotion candidate.",
            )

    # --- ML v1/v2/v3 (repaired) ---
    for tag, jname, tname in ML_FILES:
        jp, tp = REPORTS / jname, REPORTS / tname
        if not jp.exists() or not tp.exists():
            raise FileNotFoundError(f"repaired ML outputs missing: {jname} / {tname}")
        j = _read_json(jp)
        t = pd.read_csv(tp)
        for skey, s in j.get("strategies", {}).items():
            if skey.startswith("v6_"):
                continue
            profile = "balanced" if skey.endswith("_balanced") else "high"
            key = f"ml_{tag}_{skey}"
            wdf = t[t["strategy"].eq(skey)]
            if wdf.empty:
                raise KeyError(f"trades missing {skey} in {tname}")
            win_map[key] = _win_stats(wdf, 4)
            _add(key, "ml", "quarterly", profile, s, f"v6_quarterly_{profile}",
                 j.get("comparisons", {}).get(skey, {}), False,
                 "docs/全因子导入与选强.md" if tag == "v3" else (
                     "docs/横截面机器学习选股研究_v2_宽信息集.md" if tag == "v2" else
                     "docs/横截面机器学习选股研究.md"),
                 f"ML {tag}; data repaired; feature set differs by version.")
    # --- signal quarterly ---
    if not SIGNAL_Q_JSON.exists() or not SIGNAL_Q_TRADES.exists():
        raise FileNotFoundError("quarterly signal outputs missing")
    sq = _read_json(SIGNAL_Q_JSON)
    sqt = pd.read_csv(SIGNAL_Q_TRADES)
    sqstrat = sq.get("portfolio", {}).get("strategies", {})
    sqcomp = sq.get("portfolio", {}).get("comparisons", {})
    for skey, s in sqstrat.items():
        if skey.startswith("v6_"):
            continue
        profile = "balanced" if skey.endswith("_balanced") else "high"
        key = f"signal_quarterly_{skey}"
        wdf = sqt[sqt["strategy"].eq(skey)]
        if wdf.empty:
            raise KeyError(f"trades missing {skey} in signal_enhance_trades.csv")
        win_map[key] = _win_stats(wdf, 4)
        _add(key, "signal", "quarterly", profile, s, f"v6_quarterly_{profile}",
             sqcomp.get(skey, {}), False, "docs/信号增强_隔夜跳空与日内反转量价.md",
             "Quarterly signal portfolio is historical context only under the no-quarterly constraint.")
    # --- signal monthly ---
    if not SIGNAL_M_JSON.exists() or not SIGNAL_M_TRADES.exists():
        raise FileNotFoundError("monthly signal outputs missing")
    sm = _read_json(SIGNAL_M_JSON)
    smt = pd.read_csv(SIGNAL_M_TRADES)
    for skey, s in sm.get("strategies", {}).items():
        if skey.startswith("v6_"):
            continue
        profile = "balanced" if skey.endswith("_balanced") else "high"
        key = f"signal_monthly_{skey}"
        wdf = smt[smt["strategy"].eq(skey)]
        if wdf.empty:
            raise KeyError(f"trades missing {skey} in signal_enhance_monthly_trades.csv")
        win_map[key] = _win_stats(wdf, 12)
        _add(key, "signal", "monthly", profile, s, f"v6_monthly_{profile}",
             sm.get("comparisons", {}).get(skey, {}), False,
             "docs/信号增强_月度调仓_预注册.md", "Monthly signal rebalance; only frequency changed.")
    # --- hybrid ---
    if not HYBRID_JSON.exists() or not HYBRID_TRADES.exists():
        raise FileNotFoundError("hybrid outputs missing")
    hy = _read_json(HYBRID_JSON)
    hyt = pd.read_csv(HYBRID_TRADES)
    for skey, s in hy.get("strategies", {}).items():
        if skey.startswith("v6_"):
            continue
        profile = "balanced" if skey.endswith("_balanced") else "high"
        key = f"hybrid_{skey}"
        wdf = hyt[hyt["strategy"].eq(skey)]
        if wdf.empty:
            raise KeyError(f"trades missing {skey} in hybrid_enhance_trades.csv")
        win_map[key] = _win_stats(wdf, 12)
        _add(key, "hybrid", "monthly", profile, s, f"v6_monthly_{profile}",
             hy.get("comparisons", {}).get(skey, {}), False,
             "docs/混合增强与统一评估标准_预注册.md",
             f"Hybrid w={s.get('weight_e2')}; primary w=0.20; sensitivity w=0.10/0.30.")

    for rec in records.values():
        _apply_gates_and_rating(rec, records)
    # Minute evidence: Codex's v6 snapshot + this round's focused replay for
    # 42 strategies.  None of it is a full 16Q/48M P4 pass.
    minute = _read_json(MINUTE_EVIDENCE)
    focus = _read_json(MINUTE_FOCUS)
    for rec in records.values():
        rec["minute_evidence_status"] = "none"
        rec["minute_evidence"] = None
    minute_models = {"v6_quarterly_high": "v6_high", "v6_quarterly_balanced": "v6_balanced"}
    focus_std = {x["model"]: x for x in focus.get("results", []) if x.get("scenario") == "standard"}
    focus_stress = {}
    for x in focus.get("results", []):
        if x.get("scenario") != "standard":
            focus_stress.setdefault(x["model"], {})[x["scenario"]] = {
                "annual": x.get("annual"), "sharpe": x.get("sharpe"), "drawdown": x.get("drawdown")}
    if focus_std:
        for key, m in focus_std.items():
            rec = records.get(key)
            if rec is None and key.startswith("signal_"):
                rec = records.get("signal_monthly_" + key[len("signal_"):])
            if rec is None:
                continue
            rec["minute_evidence_status"] = "partial"
            rec["minute_evidence"] = {
                "source": "focused_replay",
                "protocol": focus.get("protocol"),
                "window": "47 full months" if rec["frequency"] == "monthly" else "15 full quarters + partial Q4",
                "ledger_end": focus.get("scope", {}).get("ledger_end"),
                "annual": m.get("annual"), "sharpe": m.get("sharpe"), "drawdown": m.get("drawdown"),
                "exposure": m.get("exposure"), "turnover": m.get("turnover"), "fees": m.get("fees"),
                "parents": m.get("parents"), "fills": m.get("fills"), "complete": m.get("complete"),
                "buy_ratio": m.get("buy_ratio"), "sell_ratio": m.get("sell_ratio"),
                "blocked_buy": m.get("blocked_buy"), "blocked_sell": m.get("blocked_sell"),
                "partial": m.get("partial"), "pending_days": m.get("pending_days"),
                "min_cash": m.get("min_cash"), "without_2024": m.get("without_2024"),
                "recent_2025": m.get("recent_2025"),
                "stress": focus_stress.get(key, {}),
                "v6_reconciliation": focus.get("validation", {}).get("v6_reconciliation", {}).get(key),
                "note": "Focused minute cash ledger through 2026-11-30: monthly 47/48 or quarterly 15 full quarters + partial Q4. Not full 16Q/48M; not a P4 pass.",
            }
            rec["execution"] = ("full-period result uses signal-day close approximation; focused minute cash ledger "
                                "through 2026-11-30 is partial evidence (not full P4)")
    if minute.get("standard_results"):
        std = {x["model"]: x for x in minute["standard_results"]}
        for key, model in minute_models.items():
            rec = records.get(key)
            if rec is not None and model in std and rec["minute_evidence_status"] == "none":
                m = std[model]
                rec["minute_evidence_status"] = "partial_external_branch"
                rec["minute_evidence"] = {
                    "source_branch": minute.get("source", {}).get("branch"),
                    "source_commit": minute.get("source", {}).get("commit"),
                    "pending_pr": minute.get("source", {}).get("pending_pr"),
                    "model": model,
                    "period": minute.get("scope", {}).get("period"),
                    "days": int(m["days"]) if m.get("days") is not None else None,
                    "annual": m.get("annual"),
                    "sharpe": m.get("sharpe"),
                    "drawdown": m.get("drawdown"),
                    "fills": m.get("fills"),
                    "total_child_fills": minute.get("scope", {}).get("fills"),
                    "without_2024": m.get("without_2024"),
                    "calendar_annual": m.get("calendar_annual"),
                    "note": "Minute cash ledger through 2026-11-30 for the same v6 quarterly picks; not the full 16-quarter period; not a P4 pass.",
                }
                rec["execution"] = ("full-period result uses signal-day close approximation; "
                                    "partial minute cash ledger exists through 2026-11-30 (Codex branch, pending PR)")

    rows = list(records.values())
    # sort: family order, benchmark first, frequency quarterly then monthly, profile high then balanced
    fam_order = {"v6": 0, "ml": 1, "signal": 2, "hybrid": 3}
    rows.sort(key=lambda r: (fam_order.get(r["family"], 9), 0 if r["is_benchmark"] else 1,
                             r["frequency"], r["profile"], r["key"]))

    def _count(pred) -> int:
        return sum(1 for r in rows if pred(r))

    rating_counts = {k: _count(lambda r, k=k: r["rating"] == k) for k in ("A", "B", "B0", "C", "D")}
    family_counts = {}
    for fam in ("v6", "ml", "signal", "hybrid"):
        fr = [r for r in rows if r["family"] == fam]
        family_counts[fam] = {
            "n": len(fr),
            "ratings": {k: sum(1 for r in fr if r["rating"] == k) for k in ("A", "B", "B0", "C", "D")},
        }

    # Unified flat CSV for reading / tests.
    flat_cols = [
        "key", "family", "frequency", "profile", "net_cagr", "sharpe", "path_mdd", "win_rate",
        "profit_factor", "payoff_ratio", "worst_period", "median_period", "avg_turnover",
        "total_cost", "cost_stress2_cagr", "positive_years", "worst_year", "dsr_conservative",
        "trial_count_conservative", "benchmark_key", "benchmark_cagr", "relative_cagr_pp",
        "win_vs_v6", "delta_t", "delta_block_p", "P1", "P2", "P3", "P4_minute_execution",
        "rating", "rating_label", "is_benchmark", "minute_execution_verified", "oos_2027",
    ]
    flat_rows = []
    for r in rows:
        row = {c: r.get(c) for c in flat_cols}
        row["P1"] = r["gates"]["P1"]
        row["P2"] = r["gates"]["P2"]
        row["P3"] = r["gates"]["P3"]
        row["P4_minute_execution"] = r["gates"]["P4_minute_execution"]
        flat_rows.append(row)

    return {
        "as_of": DATE,
        "source": "repaired v6 + ML v1/v2/v3 + signal quarterly/monthly + hybrid monthly studies",
        "benchmark": "same-frequency repaired v6; v6 itself is the B0 reference",
        "summary": {
            "n_strategies": len(rows),
            "rating_counts": rating_counts,
            "family_counts": family_counts,
            "promotion_ready": _count(lambda r: r["promotion_ready"]),
            "minute_execution_verified": _count(lambda r: r["minute_execution_verified"]),
            "minute_partial_evidence": _count(lambda r: r["minute_evidence_status"] in ("partial", "partial_external_branch")),
            "minute_evidence_status_counts": {
                k: sum(1 for r in rows if r["minute_evidence_status"] == k)
                for k in ("none", "partial", "partial_external_branch", "verified")
            },
            "a_rating": rating_counts["A"],
            "b_research_candidates": rating_counts["B"],
            "b0_benchmarks": rating_counts["B0"],
            "c_rating": rating_counts["C"],
            "d_rating": rating_counts["D"],
            "p1_pass": _count(lambda r: r["gates"]["P1"]),
            "p2_pass": _count(lambda r: r["gates"]["P2"]),
            "p3_pass": _count(lambda r: r["gates"]["P3"]),
            "p4_pass": _count(lambda r: r["gates"]["P4_minute_execution"]),
        },
        "unified_table": rows,
        "minute_evidence_source": {
            "codex_branch": minute.get("source") if minute else {},
            "focused_replay": focus.get("source") if focus else {},
            "focused_validation": focus.get("validation") if focus else {},
        },
        "flat_csv": str(OUT_CSV.name),
        "flat_columns": flat_cols,
        "caveats": [
            "All daily-close metrics are retrospective. 42 strategies now also have focused minute cash ledgers through 2026-11-30, but none has a full 16Q/48M P4 pass; signal-quarterly strategies remain without minute evidence.",
            "No 2027 OOS and no independent replication; conservative DSR is 0 for every strategy.",
            "P4 minute-execution addendum was requested on 2027-01-02 after the pre-registration; it only raises the promotion bar and changes no published number.",
            "Codex branch research/ml89-minute-review @60bd4ad1 gives partial v6-quarterly evidence (946 days through 2026-11-30); this round's focused replay extends exact ledgers to 42 strategies (monthly 47/48, quarterly 15 full + partial Q4). Because the archive ends 2026-12-10, none covers the complete 16 quarters/48 months; all are partial, not P4 pass.",
            "v6 is B0 reference; it is not a promotion candidate. Signal-layer success (E2 incremental IC) does not make the signal portfolio a strong strategy.",
            "Quarterly signal results are historical context; the current constraint is no quarterly rebalancing.",
        ],
    }, flat_rows


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))


def main() -> int:
    t0 = time.time()
    rubric = build_rubric()
    factor_sc = build_factor_scorecard()
    strategy_sc, flat_rows = build_strategy_scorecard()

    whitelist = _read_json(REPORTS.parent / "data_lake" / "factors" / "factor_whitelist.json")
    registry = _read_json(REPORTS.parent / "data_lake" / "factors" / "FACTOR_REGISTRY.json")
    minute_evidence = _read_json(MINUTE_EVIDENCE)
    minute_focus = _read_json(MINUTE_FOCUS)
    frontier_study = _read_json(FRONTIER_STUDY)
    frontier_portfolio = _read_json(FRONTIER_PORTFOLIO)
    pit_fill = _read_json(PIT_FILL_STUDY)
    quality_study = _read_json(QUALITY_V2_STUDY)
    quality_portfolio = _read_json(QUALITY_V2_PORTFOLIO)
    quality_cycle2 = _read_json(QUALITY_CYCLE2_PORTFOLIO)
    accrual_study = _read_json(ACCRUAL_ENHANCE_STUDY)
    accrual_portfolio = _read_json(ACCRUAL_ENHANCE_PORTFOLIO)
    active = whitelist.get("active", []) if whitelist else []
    allowed = sum(1 for e in registry.get("factors", []) if e.get("allowed_in_new_research")) if registry else None

    payload = {
        "schema": "evaluation_standard_v1",
        "version": VERSION,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "protocol": PROTOCOL,
        "scope": "Standard-setting + retrospective scoring; does not change historical conclusions. Separate layers included: 17-factor frontier, 6-account frontier portfolio, 5-factor data completion, 6-factor quality enhancement and 4-construction accrual enhancement; frozen 691-factor and 50-strategy counts are unchanged.",
        "rubric": rubric,
        "factor_scorecard": factor_sc,
        "strategy_scorecard": strategy_sc,
        "minute_evidence": minute_evidence,
        "minute_focus": {k: minute_focus.get(k) for k in (
            "schema", "generated_at", "protocol", "source", "coverage", "scope", "validation", "caveats")},
        "frontier_factors": {
            "report": "docs/前沿因子库升级_v1.md",
            "protocol": frontier_study.get("protocol"),
            "scope": frontier_study.get("scope"),
            "summary": frontier_study.get("summary"),
            "data_quality": frontier_study.get("data_quality"),
            "controls": frontier_study.get("controls"),
            "factor_scorecard": frontier_study.get("factor_scorecard"),
            "f_all": frontier_study.get("f_all"),
            "f_passed": frontier_study.get("f_passed"),
            "novelty": frontier_study.get("novelty"),
            "caveats": frontier_study.get("caveats"),
        },
        "frontier_portfolio": {
            "report": "docs/前沿因子库升级_v1.md",
            "protocol": frontier_portfolio.get("protocol"),
            "scope": frontier_portfolio.get("scope"),
            "data": frontier_portfolio.get("data"),
            "design": frontier_portfolio.get("design"),
            "v6_benchmark_check": frontier_portfolio.get("v6_benchmark_check"),
            "v6_reconstruction_check_w0": frontier_portfolio.get("v6_reconstruction_check_w0"),
            "accounts": frontier_portfolio.get("accounts"),
            "comparisons": frontier_portfolio.get("comparisons"),
            "diagnostics": frontier_portfolio.get("diagnostics"),
            "summary": frontier_portfolio.get("summary"),
            "caveats": frontier_portfolio.get("caveats"),
        },
        "pit_fill": {
            "report": "docs/基本面数据补全_v1.md",
            "protocol": pit_fill.get("protocol"),
            "scope": pit_fill.get("scope"),
            "summary": pit_fill.get("summary"),
            "data_sources": pit_fill.get("data_sources"),
            "data_quality": pit_fill.get("data_quality"),
            "controls": pit_fill.get("controls"),
            "factor_scorecard": pit_fill.get("factor_scorecard"),
            "novelty": pit_fill.get("novelty"),
            "caveats": pit_fill.get("caveats"),
        },
        "quality_v2": {
            "report": "docs/质量因子强化_v1.md",
            "protocol": quality_study.get("protocol"),
            "cycle2_protocol": quality_cycle2.get("protocol"),
            "summary": quality_study.get("summary"),
            "factor_scorecard": quality_study.get("factor_scorecard"),
            "F_quality": quality_study.get("F_quality"),
            "portfolio": quality_portfolio.get("summary"),
            "cycle2": quality_cycle2.get("summary"),
            "caveats": quality_study.get("caveats"),
        },
        "accrual_enhance": {
            "report": "docs/accrual信号增强_v1.md",
            "protocol": accrual_study.get("protocol"),
            "scope": accrual_study.get("scope"),
            "summary": accrual_study.get("summary"),
            "data_quality": accrual_study.get("data_quality"),
            "factor_scorecard": accrual_study.get("factor_scorecard"),
            "novelty": accrual_study.get("novelty"),
            "portfolio": {"summary": accrual_portfolio.get("summary"),
                          "design": accrual_portfolio.get("design"),
                          "comparisons": accrual_portfolio.get("comparisons"),
                          "v6_reconstruction_check_w0": accrual_portfolio.get("v6_reconstruction_check_w0")},
            "caveats": accrual_study.get("caveats"),
        },
        "summary": {
            "factor_ratings": factor_sc["summary"]["ratings"],
            "factor_a_candidates": factor_sc["summary"]["a_candidates"],
            "strategy_ratings": strategy_sc["summary"]["rating_counts"],
            "promotion_ready_factors": 0,
            "promotion_ready_strategies": strategy_sc["summary"]["promotion_ready"],
            "whitelist_active": active,
            "registry_allowed_in_new_research": allowed,
            "minute_execution_verified_strategies": strategy_sc["summary"]["minute_execution_verified"],
            "minute_partial_evidence_strategies": strategy_sc["summary"]["minute_partial_evidence"],
            "minute_focus_covered_strategies": strategy_sc["summary"]["minute_partial_evidence"],
            "frontier_factor_ratings": frontier_study.get("summary", {}).get("rating_counts"),
            "frontier_factor_A_candidates": frontier_study.get("summary", {}).get("A_factors", []),
            "frontier_factor_f_all_rating": frontier_study.get("summary", {}).get("f_all", {}).get("rating"),
            "frontier_factor_f_passed_constructed": frontier_study.get("summary", {}).get("f_passed", {}).get("constructed"),
            "frontier_portfolio_primary": frontier_portfolio.get("summary", {}).get("primary"),
            "frontier_portfolio_primary_pass": frontier_portfolio.get("summary", {}).get("primary_pass"),
            "frontier_portfolio_primary_annual": frontier_portfolio.get("summary", {}).get("primary_annual"),
            "frontier_portfolio_primary_benchmark_annual": frontier_portfolio.get("summary", {}).get("primary_benchmark_annual"),
            "frontier_portfolio_primary_annual_diff_pp": frontier_portfolio.get("summary", {}).get("primary_annual_diff_pp"),
            "pit_fill_ratings": pit_fill.get("summary", {}).get("rating_counts"),
            "pit_fill_A_factors": pit_fill.get("summary", {}).get("A_factors", []),
            "pit_fill_B_factors": pit_fill.get("summary", {}).get("B_factors", []),
            "quality_v2_ratings": quality_study.get("summary", {}).get("rating_counts"),
            "quality_v2_F_quality_rating": quality_study.get("summary", {}).get("F_quality_rating"),
            "quality_v2_Q10_high_diff_pp": quality_portfolio.get("summary", {}).get("primary_annual_diff_pp"),
            "quality_v2_A10_high_diff_pp": quality_cycle2.get("summary", {}).get("primary_annual_diff_pp"),
            "quality_v2_primary_pass": quality_cycle2.get("summary", {}).get("primary_pass"),
            "accrual_enhance_ratings": accrual_study.get("summary", {}).get("rating_counts"),
            "accrual_enhance_A_factors": accrual_study.get("summary", {}).get("A_factors"),
            "accrual_enhance_D_factors": accrual_study.get("summary", {}).get("D_factors"),
            "accrual_enhance_primary": accrual_portfolio.get("summary", {}).get("primary"),
            "accrual_enhance_primary_diff_pp": accrual_portfolio.get("summary", {}).get("primary_annual_diff_pp"),
            "accrual_enhance_primary_pass": accrual_portfolio.get("summary", {}).get("primary_pass"),
            "accrual_enhance_secondary_diff_pp": accrual_portfolio.get("summary", {}).get("secondary_annual_diff_pp"),
            "accrual_enhance_secondary_pass": accrual_portfolio.get("summary", {}).get("secondary_pass"),
            "oos_2027": "none (reserved)",
        },
        "caveats": [
            "Retrospective scoring only. 2023-2026 has been observed repeatedly; 2027 is reserved.",
            "The standard cannot manufacture OOS evidence; the correct current answer is no A-grade strategy and no promotion.",
            "Factor G0 is study-level; existing-32 truncation/PIT is inherited. Factor A candidates are not pairwise deduped and are not promotion-ready.",
            "No strategy has a full 16-quarter/48-month P4 pass. 42 strategies have focused minute ledgers through 2026-11-30 (partial); signal-quarterly strategies remain without minute evidence.",
            "Data caveat: all numbers use fullA_repair_v1 (PR #98 minimal repair). PR #102 stricter explicit-halt/contiguous-return policy is not applied; PR #101 US overnight reference alignment is not used. Do not transfer these numbers to the stricter return policy.",
            "Do not interpret signal-layer IC or a B/B0 label as an investment recommendation.",
            "Frontier layer is separate: 17 factors, A=0/B=2/C=4/D=11; F_all=C; no A-grade factor and no promotion. Frozen 691-factor counts (A=27, S=0) and 50-strategy counts (A=0/B=2/B0=4/C=44) are unchanged; whitelist remains empty.",
            "F10_high met only the pre-registered daily-close primary CAGR+Sharpe rule (27.79% vs v6 monthly high 25.14%, +2.65pp; Sharpe 1.53 vs 1.37); monthly difference t=1.63, pure F_all loses heavily, F_all is not independent of existing32+size, DSR=0, 2027 OOS is absent and F10_high has no minute replay. Do not compare 27.79% daily-close with v6 monthly 28.95% minute replay.",
            "Data-completion layer is separate: 5 fundamental/PIT factors, A=1 (accruals), B=0, C=2, D=2; accruals is an independent research candidate only, not a strategy and not promotion-ready. Balance/cashflow/dividend data completed full-A; SUE, true float_mktcap, historical PIT industry and delisted universe remain missing; frozen 691/50 counts and whitelist are unchanged. Novelty correlations require >=50% factor coverage and >=200 stocks per month (consistent with IC); a first-pass low-coverage spurious corr was corrected before the final rating.",
            "Quality enhancement layer is separate and negative: 6 top-journal quality/profitability/investment factors all D; F_quality D; Cycle-1 quality tilts hurt v6 (Q10_high -2.71pp); Cycle-2 accruals/core-quality tilts fail primary (A10_high -0.79pp, C10_high -2.23pp); only C10_balanced +0.34pp is noise. No promotion; the strongest v6 value+low_risk cluster was not enhanced.",
            "Accrual-enhancement layer is separate: 4 accrual constructions, A=2 (accruals_ps, accruals_sales), D=2 (accruals_ttm, accruals_annual); TTM/annual fail due to cashflow notice-date lag and low early coverage (58.98%/26.90%); all four 10% v6 tilts fail (TTM10 22.99% vs 25.14%, -2.15pp; Annual10 -5.01pp; PS10 -6.77pp; Sales10 -8.39pp); DSR 4/134 all 0; original YTD accruals A10_high -0.79pp also fails. A-grade factor status is not portfolio increment; no promotion; v6 remains strongest.",
        ],
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                        encoding="utf-8", newline="\n")
    with OUT_CSV.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=strategy_sc["flat_columns"])
        w.writeheader()
        w.writerows(flat_rows)

    fs = factor_sc["summary"]
    ss = strategy_sc["summary"]
    print(f"[standard-v1] factors={fs['n_factors']} G1={fs['g1_pass']} G2={fs['g2_pass']} "
          f"A={fs['a_candidates']} S={fs['s_rating']} ratings={fs['ratings']}", flush=True)
    print(f"[standard-v1] strategies={ss['n_strategies']} ratings={ss['rating_counts']} "
          f"P1={ss['p1_pass']} P2={ss['p2_pass']} P3={ss['p3_pass']} P4={ss['p4_pass']} "
          f"promotion_ready={ss['promotion_ready']}", flush=True)
    print(f"[standard-v1] saved {OUT_JSON} and {OUT_CSV} elapsed={time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
