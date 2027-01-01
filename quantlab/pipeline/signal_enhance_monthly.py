"""Monthly-rebalanced rereun of the signal-enhancement composites.

Pre-registered in ``docs/信号增强_月度调仓_预注册.md``. Only the rebalance
frequency changes (quarterly -> monthly); signals, weights, orthogonalisation,
universe, caps and costs are unchanged. Published quarterly files are not
overwritten.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..core.paths import REPORTS
from . import composite_enhance_v4 as v4
from . import signal_enhance as se

OUT_JSON = REPORTS / "signal_enhance_monthly_study.json"
OUT_PICKS = REPORTS / "signal_enhance_monthly_picks.csv"
OUT_TRADES = REPORTS / "signal_enhance_monthly_trades.csv"
QUARTERLY_JSON = REPORTS / "signal_enhance_study.json"
QUARTERLY_TRADES = REPORTS / "signal_enhance_trades.csv"
PROTOCOL = "docs/信号增强_月度调仓_预注册.md"
PROFILES = {"high": {"max_stock": 0.20, "max_industry": 0.80},
            "balanced": {"max_stock": 0.10, "max_industry": 0.35}}
MONTHLY_DSR_TRIALS = 110  # v6 70 + ML 24 + quarterly signal 8 + monthly signal 8


def _dsr_versions(net: np.ndarray) -> dict:
    out = {}
    for label, n in (("n_trials_8", 8), ("n_trials_110", MONTHLY_DSR_TRIALS)):
        try:
            r = se.deflated_sharpe_ratio(net, n_trials=n)
            v = r.get("dsr", np.nan)
            out[label] = round(float(v), 3) if np.isfinite(v) else None
        except Exception:
            out[label] = None
    return out


def win_stats(frame: pd.DataFrame, ppy: int) -> dict:
    """Success-rate / payoff statistics for a period net-return series."""
    x = pd.to_numeric(frame["net"], errors="coerce").dropna().to_numpy(dtype=float)
    n = len(x)
    if n == 0:
        return {"n": 0}
    wins = x[x > 0]
    losses = x[x < 0]
    geo = float(np.prod(1.0 + x) ** (1.0 / n) - 1.0)
    return {
        "n": int(n), "win_count": int(len(wins)), "win_rate": round(float(len(wins) / n), 4),
        "loss_count": int(len(losses)),
        "mean_net": round(float(x.mean()), 5), "median_net": round(float(np.median(x)), 5),
        "std_net": round(float(x.std(ddof=1)), 5) if n > 1 else None,
        "min_net": round(float(x.min()), 5), "max_net": round(float(x.max()), 5),
        "avg_win": round(float(wins.mean()), 5) if len(wins) else None,
        "avg_loss": round(float(losses.mean()), 5) if len(losses) else None,
        "payoff_ratio": round(float(wins.mean() / abs(losses.mean())), 3) if len(wins) and len(losses) else None,
        "profit_factor": round(float(wins.sum() / abs(losses.sum())), 3) if len(losses) and losses.sum() != 0 else None,
        "geometric_period_return": round(geo, 5),
        "annualized_geometric": round(float((1.0 + geo) ** ppy - 1.0), 5),
        "yearly_win_rate": {str(y): round(float((g["net"] > 0).mean()), 3) for y, g in frame.groupby("return_year")},
    }


def _quarterly_context() -> dict:
    if not QUARTERLY_TRADES.exists():
        return {}
    tr = pd.read_csv(QUARTERLY_TRADES)
    out = {}
    for key, g in tr.groupby("strategy", sort=False):
        out[str(key)] = win_stats(g, ppy=4)
    return out


def run_monthly(d: pd.DataFrame, me: list[str], scores: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    t0 = time.time()
    if not se.V6_REPAIRED_SELECTIONS.exists():
        raise FileNotFoundError(se.V6_REPAIRED_SELECTIONS)
    old_defaults = v4._load_total_return_index.__defaults__
    v4._load_total_return_index.__defaults__ = (se.REPAIR_PANEL, "2022-12-01")
    v4._TOTAL_RETURN_INDEX_CACHE.clear()
    try:
        v6_sel = se.selections_from_v6_csv(se.V6_REPAIRED_SELECTIONS, cycle="monthly")
        v6_frames, v6_base = {}, {}
        for profile in ("high", "balanced"):
            frame, base = se.backtest_selections(d, me, v6_sel[profile], ppy=12, horizon_months=1)
            base = dict(base)
            base["dsr"] = _dsr_versions(frame["net"].to_numpy())
            base["win_stats"] = win_stats(frame, ppy=12)
            base["concentration"] = se._concentration(v6_sel[profile], d)
            v6_frames[profile] = frame
            v6_base[f"v6_{profile}"] = base
        published = json.loads(se.V6_REPAIRED_JSON.read_text(encoding="utf-8"))
        check = {}
        for profile in ("high", "balanced"):
            name = f"monthly_{profile}"
            ours = v6_base[f"v6_{profile}"]["all"]["cagr"]
            ref = published["variants"][name]["all"]["cagr"]
            check[profile] = {"ours_cagr": round(float(ours), 6), "repaired_v6_monthly_cagr": round(float(ref), 6),
                              "abs_diff": round(abs(float(ours) - float(ref)), 8)}

        signal_dates = se._signals(me, "monthly")
        strategies, frames, comparisons, picks_rows = {}, {}, {}, []
        for variant in se.COMPOSITES:
            for profile, pcfg in PROFILES.items():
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
                                       "weights": json.dumps(weights, ensure_ascii=False), "n_picks": len(codes)})
                selections = pd.DataFrame(rows).sort_values("signal_date").reset_index(drop=True)
                frame, base = se.backtest_selections(d, me, selections, ppy=12, horizon_months=1)
                base = dict(base)
                base["dsr"] = _dsr_versions(frame["net"].to_numpy())
                base["win_stats"] = win_stats(frame, ppy=12)
                base["concentration"] = se._concentration(selections, d)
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
                "delta_block_p": se._block_bootstrap_p(diff, block=4) if len(diff) >= 8 else None,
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
        print(f"[enhance-monthly] portfolios done elapsed={time.time() - t0:.1f}s", flush=True)
        return {"v6_benchmark_check": check, "strategies": {**v6_base, **strategies}, "comparisons": comparisons}, picks, trades
    finally:
        v4._load_total_return_index.__defaults__ = old_defaults
        v4._TOTAL_RETURN_INDEX_CACHE.clear()


def main() -> int:
    t0 = time.time()
    d, me = se.load_monthly_panel()
    print(f"[enhance-monthly] panel rows={len(d)} dates={d['date'].nunique()} elapsed={time.time() - t0:.1f}s", flush=True)
    scores, _ic, _meta = se.build_scores(d, log=lambda *a, **k: None)
    port, picks, trades = run_monthly(d, me, scores)
    picks.to_csv(OUT_PICKS, index=False, encoding="utf-8-sig")
    trades.to_csv(OUT_TRADES, index=False, encoding="utf-8-sig")
    qctx = _quarterly_context()

    e2_high = port["strategies"]["E2_family_res_high"]
    e1_high = port["strategies"]["E1_family_high"]
    v6_high = port["strategies"]["v6_high"]
    q_e2 = qctx.get("E2_family_res_high", {})
    q_e1 = qctx.get("E1_family_high", {})
    q_v6 = qctx.get("v6_high", {})
    beat_high = bool(e2_high["all"]["cagr"] > v6_high["all"]["cagr"])
    beat_balanced = bool(port["strategies"]["E2_family_res_balanced"]["all"]["cagr"] > port["strategies"]["v6_balanced"]["all"]["cagr"])
    win_improved = bool(q_e2 and e2_high["win_stats"]["win_rate"] > q_e2["win_rate"])
    cagr_improved = bool(q_e2 and e2_high["all"]["cagr"] > q_e2["annualized_geometric"])
    payload = {
        "schema": "signal_enhance_monthly_study_v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "protocol": PROTOCOL,
        "data": {"panel": str(se.REPAIR_PANEL), "new_signals": str(se.NEW_SIGNALS),
                 "sample": [se.SAMPLE_START, se.SAMPLE_END], "signal_dates": 48,
                 "signal_period": ["2022-12-30", "2026-11-30"], "label": "fwd_20", "rebalance": "monthly", "hold_months": 1},
        "design": {"change": "only rebalance frequency; signals, weights, orthogonalisation, universe, caps and costs unchanged",
                   "profiles": PROFILES, "universe_top": 250, "hold_n": 30, "cost": "buy 7.5bp / sell 12.5bp; 2x stress",
                   "v6_benchmark": "repaired v6 monthly_high / monthly_balanced selections"},
        "v6_benchmark_check": port["v6_benchmark_check"],
        "strategies": port["strategies"],
        "comparisons": port["comparisons"],
        "quarterly_context": qctx,
        "monthly_vs_quarterly": {
            "E2_high_monthly_cagr": e2_high["all"]["cagr"], "E2_high_quarterly_cagr": q_e2.get("annualized_geometric"),
            "E2_high_monthly_win_rate": e2_high["win_stats"]["win_rate"], "E2_high_quarterly_win_rate": q_e2.get("win_rate"),
            "E2_high_cagr_improved": cagr_improved, "E2_high_win_rate_improved": win_improved,
            "E1_high_monthly_cagr": e1_high["all"]["cagr"], "E1_high_quarterly_cagr": q_e1.get("annualized_geometric"),
            "E1_high_monthly_win_rate": e1_high["win_stats"]["win_rate"], "E1_high_quarterly_win_rate": q_e1.get("win_rate"),
            "v6_high_monthly_cagr": v6_high["all"]["cagr"], "v6_high_quarterly_cagr": q_v6.get("annualized_geometric"),
        },
        "monthly_success": {
            "E2_beats_v6_monthly_high": beat_high, "E2_beats_v6_monthly_balanced": beat_balanced,
            "E2_monthly_improves_cagr_vs_quarterly": cagr_improved,
            "E2_monthly_improves_win_rate_vs_quarterly": win_improved,
            "E2_monthly_beats_quarterly_on_both": bool(cagr_improved and win_improved),
            "note": "H1 requires monthly rebalancing to materially improve success rate/payoff/annualised and at least approach/beat v6 monthly; report all endpoints without promotion.",
        },
        "caveats": [
            "Hard constraint from user: cannot rebalance quarterly; monthly is the relevant holding period for these 20-day signals. Quarterly results are only historical context and must not be quoted as executable.",
            "Exploratory/post-hoc: signs/families were motivated by the prior fullA_repair audit and quarterly study; 2023-2026 observed, 2027 reserved. No promotion, no v6 change, whitelist empty.",
            "Only rebalance frequency changed; no weight/parameter fitting. Monthly costs/turnover are higher and included (7.5/12.5bp, 2x stress).",
            "48 monthly periods; DSR n_trials=8 (new strategies) and 110 (v6 70 + v1/v2/v3 24 + quarterly signal 8 + monthly signal 8); this corrects the pre-registered 102 that omitted the prior signal study's 8 trials.",
            "No intraday/limit-up/suspension/round-lot/minimum-commission/impact/capacity/tax modelling; static industry; labels overlap.",
        ],
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print(f"[enhance-monthly] saved {OUT_JSON}; E2 high {e2_high['all']['cagr']:.4f} vs v6 {v6_high['all']['cagr']:.4f}; "
          f"win {e2_high['win_stats']['win_rate']:.3f} vs qtr {q_e2.get('win_rate')} elapsed={time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
