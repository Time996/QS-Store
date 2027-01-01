"""Hybrid enhancement: v6 monthly core + E2 enhanced-signal tilt.

Pre-registered in ``docs/混合增强与统一评估标准_预注册.md``. Signals, v6
factor selection, universe, caps and costs are unchanged; only a fixed rank
tilt (10/20/30%, primary 20%) is applied at monthly rebalance. RESEARCH ONLY.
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
from .signal_enhance_monthly import win_stats

OUT_JSON = REPORTS / "hybrid_enhance_study.json"
OUT_PICKS = REPORTS / "hybrid_enhance_picks.csv"
OUT_TRADES = REPORTS / "hybrid_enhance_trades.csv"
PROTOCOL = "docs/混合增强与统一评估标准_预注册.md"
WEIGHTS = [0.10, 0.20, 0.30]
PRIMARY_WEIGHT = 0.20
TRIALS_NEW = 6
DSR_TRIALS = 116
PROFILES = {"high": {"max_stock": 0.20, "max_industry": 0.80},
            "balanced": {"max_stock": 0.10, "max_industry": 0.35}}


def _dsr_versions(net: np.ndarray) -> dict:
    """DSR for the six new hybrid strategies: n=6 and conservative n=116."""
    out = {}
    for label, n in (("n_trials_6", TRIALS_NEW), ("n_trials_116", DSR_TRIALS)):
        try:
            r = se.deflated_sharpe_ratio(net, n_trials=n)
            v = r.get("dsr", np.nan)
            out[label] = round(float(v), 3) if np.isfinite(v) else None
        except Exception:
            out[label] = None
    return out


def _v6_selected() -> dict[str, list[dict]]:
    sel = pd.read_csv(se.V6_REPAIRED_SELECTIONS)
    m = sel[(sel["cycle"] == "monthly") & (sel["profile"] == "high")].sort_values("signal_date")
    out = {}
    for r in m.itertuples():
        out[str(r.signal_date)] = json.loads(r.selected)
    return out


def _v6_score(g: pd.DataFrame, selected: list[dict]) -> pd.Series:
    z = []
    for s in selected:
        r = pd.to_numeric(g[s["factor"]], errors="coerce").rank(pct=True)
        z.append(r * float(s["sign"]) * float(s.get("weight", 1.0)))
    if not z:
        return pd.Series(np.nan, index=g.index)
    zdf = pd.concat(z, axis=1)
    return zdf.sum(axis=1, min_count=max(1, len(selected) // 2))


def _rank01(x) -> pd.Series:
    return pd.to_numeric(x, errors="coerce").rank(pct=True, method="average")


def _build_selections(d: pd.DataFrame, scores: pd.DataFrame, signal_dates: list[str],
                      weight: float, profile: str, selected_map: dict[str, list[dict]],
                      v6_scores: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    pcfg = PROFILES[profile]
    rows = []
    for sig in signal_dates:
        day = d[d["date"] == sig].copy().reset_index(drop=True)
        selected = selected_map[sig]
        if v6_scores is not None and sig in v6_scores:
            v6s = v6_scores[sig]
        else:
            v6s = _v6_score(day, selected)
        e2 = scores[scores["date"] == sig][["code", "E2_family_res"]]
        day = day.merge(e2, on="code", how="left", validate="one_to_one")
        v6r = _rank01(v6s).to_numpy(dtype=float)
        e2r = _rank01(day["E2_family_res"]).fillna(0.5).to_numpy(dtype=float)
        hybrid = (1.0 - weight) * v6r + weight * e2r
        hybrid = np.where(np.isfinite(v6r), hybrid, np.nan)
        day["hybrid_score"] = hybrid
        _pool, picks = v4._score_and_select(
            day, sig, [{"factor": "hybrid_score", "sign": 1, "weight": 1.0}],
            universe_top=250, hold_n=30, universe_col="float_mcap",
            neutralize_industry=False, apply_caps=True,
            max_stock_weight=pcfg["max_stock"], max_industry_weight=pcfg["max_industry"],
        )
        if picks.empty:
            raise ValueError(f"no picks for weight={weight} profile={profile} {sig}")
        codes = picks["code"].astype(str).tolist()
        weights = dict(zip(codes, picks["weight"].astype(float)))
        rows.append({"profile": profile, "weight": weight, "signal_date": sig,
                     "picks": codes, "weights": weights})
    return pd.DataFrame(rows).sort_values("signal_date").reset_index(drop=True)


def main() -> int:
    t0 = time.time()
    d, me = se.load_monthly_panel()
    scores, _ic, _meta = se.build_scores(d, log=lambda *a, **k: None)
    signal_dates = se._signals(me, "monthly")
    selected_map = _v6_selected()
    if set(signal_dates) - set(selected_map):
        raise ValueError("v6 monthly selections missing signal dates")
    print(f"[hybrid] panel rows={len(d)} dates={d['date'].nunique()} signals={len(signal_dates)} elapsed={time.time() - t0:.1f}s", flush=True)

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
        benchmarks = {}
        for profile in ("high", "balanced"):
            name = f"monthly_{profile}"
            ref = published["variants"][name]["all"]["cagr"]
            benchmarks[profile] = {"ours_cagr": round(float(v6_base[f"v6_{profile}"]["all"]["cagr"]), 6),
                                   "repaired_v6_monthly_cagr": round(float(ref), 6),
                                   "abs_diff": round(abs(float(v6_base[f"v6_{profile}"]["all"]["cagr"]) - float(ref)), 8)}

        # Validation: primary reconstruction w=0 should reproduce v6 picks and CAGR.
        zero_check = {}
        for profile in ("high", "balanced"):
            ref = benchmarks[profile]["repaired_v6_monthly_cagr"]
            zero_sel = _build_selections(d, scores, signal_dates, 0.0, profile, selected_map)
            frame0, base0 = se.backtest_selections(d, me, zero_sel, ppy=12, horizon_months=1)
            picks_same = all(
                set(a) == set(b) for a, b in zip(zero_sel["picks"], v6_sel[profile]["picks"])
            )
            max_wdiff = max(
                (max(abs(float(a.get(c, 0)) - float(b.get(c, 0))) for c in set(a) | set(b)) for a, b in
                 zip(zero_sel["weights"], v6_sel[profile]["weights"])), default=0.0
            )
            zero_check[profile] = {
                "picks_same_all_48_months": bool(picks_same),
                "max_weight_diff": round(float(max_wdiff), 8),
                "zero_weight_cagr": round(float(base0["all"]["cagr"]), 6),
                "published_repaired_v6_cagr": round(float(ref), 6),
            }
        if not all(v["picks_same_all_48_months"] and v["max_weight_diff"] < 1e-6 for v in zero_check.values()):
            raise RuntimeError(f"v6 w=0 reconstruction mismatch: {zero_check}")

        strategies, frames, comparisons, picks_rows, trade_rows = {}, {}, {}, [], []
        for w in WEIGHTS:
            for profile, pcfg in PROFILES.items():
                key = f"H{int(round(w * 100)):02d}_{profile}"
                sel = _build_selections(d, scores, signal_dates, w, profile, selected_map)
                frame, base = se.backtest_selections(d, me, sel, ppy=12, horizon_months=1)
                base = dict(base)
                base["dsr"] = _dsr_versions(frame["net"].to_numpy())
                base["win_stats"] = win_stats(frame, ppy=12)
                base["concentration"] = se._concentration(sel, d)
                base["weight_e2"] = w
                strategies[key] = base
                frames[key] = frame
                for r in sel.itertuples():
                    picks_rows.append({"strategy": key, "signal_date": str(r.signal_date),
                                       "picks": "|".join(r.picks),
                                       "weights": json.dumps(r.weights, ensure_ascii=False),
                                       "n_picks": len(r.picks)})
                x = frame.copy(); x.insert(0, "strategy", key); trade_rows.append(x)
        for profile in ("high", "balanced"):
            x = v6_frames[profile].copy(); x.insert(0, "strategy", f"v6_{profile}"); trade_rows.append(x)
        for key, frame in frames.items():
            _, profile = key.rsplit("_", 1)
            m_key = f"v6_{profile}"
            a = frame[["signal_date", "return_year", "net", "pool", "hs300"]].rename(columns={"net": "hyb_net"})
            b = v6_frames[profile][["signal_date", "net"]].rename(columns={"net": "v6_net"})
            pair = a.merge(b, on="signal_date", how="inner").sort_values("signal_date")
            diff = (pair["hyb_net"] - pair["v6_net"]).to_numpy(dtype=float)
            pair["diff"] = diff
            comparisons[key] = {
                "benchmark": m_key, "periods": int(len(diff)),
                "mean_delta_net": round(float(diff.mean()), 5) if len(diff) else None,
                "win_vs_v6": round(float((diff > 0).mean()), 3) if len(diff) else None,
                "delta_t": round(float(diff.mean() / diff.std(ddof=1) * np.sqrt(len(diff))), 2)
                if len(diff) > 1 and diff.std(ddof=1) > 0 else None,
                "delta_block_p": se._block_bootstrap_p(diff, block=4) if len(diff) >= 8 else None,
                "delta_by_return_year": {str(y): round(float(g["diff"].mean()), 5) for y, g in pair.groupby("return_year")},
                "hybrid_minus_v6_cagr_pp": round(float(strategies[key]["all"]["cagr"] - v6_base[m_key]["all"]["cagr"]) * 100, 2),
            }
        monthly_ctx = {}
        mp = REPORTS / "signal_enhance_monthly_study.json"
        if mp.exists():
            md = json.loads(mp.read_text(encoding="utf-8"))
            for k in ("v6_high", "v6_balanced", "B0_raw_high", "B0_res_high", "E1_family_high", "E2_family_res_high",
                      "E1_family_balanced", "E2_family_res_balanced"):
                s = md.get("strategies", {}).get(k)
                if s:
                    monthly_ctx[k] = {"cagr": s.get("all", {}).get("cagr"),
                                      "win_stats": s.get("win_stats"), "mdd_monthly_path": s.get("mdd_monthly_path")}
        h20h = strategies["H20_high"]; h20b = strategies["H20_balanced"]
        payload = {
            "schema": "hybrid_enhance_study_v1",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "protocol": PROTOCOL,
            "data": {"panel": str(se.REPAIR_PANEL), "rebalance": "monthly", "hold_months": 1,
                     "signal_period": ["2022-12-30", "2026-11-30"], "periods": 48, "universe_top": 250, "hold_n": 30,
                     "cost": "buy 7.5bp / sell 12.5bp; 2x stress"},
            "design": {"hybrid": "Hybrid_w = (1-w)*rank(v6_score) + w*rank(E2_family_res); w in {0.10,0.20,0.30}; primary w=0.20",
                       "v6_core": "repaired v6 monthly selected factors/weights; factor selection unchanged",
                       "e2": "signal_enhance_v1 E2_family_res (residualised vs existing32 + log_float_mcap)",
                       "profiles": PROFILES, "weights": WEIGHTS, "primary_weight": PRIMARY_WEIGHT,
                       "trial_counts": {"new_hybrid": TRIALS_NEW, "conservative": DSR_TRIALS}},
            "v6_benchmark_check": benchmarks,
            "v6_reconstruction_check_w0": zero_check,
            "monthly_signal_context": monthly_ctx,
            "strategies": {**v6_base, **strategies},
            "comparisons": comparisons,
            "primary_comparison": {
                "H20_high_vs_v6_high": comparisons["H20_high"],
                "H20_balanced_vs_v6_balanced": comparisons["H20_balanced"],
                "H20_high_cagr": h20h["all"]["cagr"], "H20_balanced_cagr": h20b["all"]["cagr"],
                "H20_high_win_rate": h20h["win_stats"]["win_rate"], "H20_balanced_win_rate": h20b["win_stats"]["win_rate"],
                "H20_high_profit_factor": h20h["win_stats"]["profit_factor"],
                "H20_balanced_profit_factor": h20b["win_stats"]["profit_factor"],
                "H20_beats_v6_high": bool(h20h["all"]["cagr"] > v6_base["v6_high"]["all"]["cagr"]),
                "H20_beats_v6_balanced": bool(h20b["all"]["cagr"] > v6_base["v6_balanced"]["all"]["cagr"]),
            },
            "caveats": [
                "Hard constraint: no quarterly rebalancing; all hybrid strategies rebalance monthly (48 months, 2022-12..2026-11).",
                "Exploratory/post-hoc: signs/E2 were motivated by prior fullA_repair audit and quarterly/monthly signal studies; 2023-2026 observed, 2027 reserved. No promotion, no v6 change, whitelist empty.",
                "Fixed w grid 10/20/30%, primary 20% pre-registered; no weight/factor/cap fitting. H10/H30 are sensitivity, not alternatives to primary.",
                "No intraday/limit-up/suspension/round-lot/minimum-commission/impact/capacity/tax modelling; static industry; labels overlap; DSR trial counts disclosed (6/116).",
            ],
            "elapsed_seconds": round(time.time() - t0, 1),
        }
        OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
        pd.DataFrame(picks_rows).to_csv(OUT_PICKS, index=False, encoding="utf-8-sig")
        pd.concat(trade_rows, ignore_index=True).to_csv(OUT_TRADES, index=False, encoding="utf-8-sig")
        print(f"[hybrid] saved {OUT_JSON}; H20 high={h20h['all']['cagr']:.4f} v6={v6_base['v6_high']['all']['cagr']:.4f} "
              f"win={h20h['win_stats']['win_rate']:.3f} elapsed={time.time() - t0:.1f}s", flush=True)
        return 0
    finally:
        v4._load_total_return_index.__defaults__ = old_defaults
        v4._TOTAL_RETURN_INDEX_CACHE.clear()


if __name__ == "__main__":
    raise SystemExit(main())
