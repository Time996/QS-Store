"""Build the single source-of-truth factor registry.

Usage: python -X utf8 -m quantlab.standard.registry
Writes data_lake/factors/FACTOR_REGISTRY.json and factor_registry.csv.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LAKE = ROOT / "data_lake"
FACTORS = LAKE / "factors"

V2_FEATURES = ["range_20", "vol_20", "turn_20", "ret_20", "ret_60", "ma60_gap", "ma200_gap", "bp", "ep_ttm", "roe_ttm",
               "gross_margin", "ocf_to_eps", "revenue_yoy", "net_profit_yoy", "high_250_gap", "rsi_14", "amihud_20", "mom_12_1",
               "trend_align", "vol_ratio", "max_ret_20", "limit_up_20", "gap_open_20"]
V2_SIGNS = {"range_20": -1, "vol_20": -1, "turn_20": -1, "ret_20": -1, "ret_60": -1, "ma60_gap": -1, "ma200_gap": -1,
            "bp": 1, "ep_ttm": 1, "roe_ttm": 1, "gross_margin": 1, "ocf_to_eps": 1, "revenue_yoy": 1, "net_profit_yoy": 1,
            "high_250_gap": 1, "rsi_14": -1, "amihud_20": 1, "mom_12_1": 1, "trend_align": 1, "vol_ratio": -1,
            "max_ret_20": -1, "limit_up_20": -1, "gap_open_20": 1}
USER_SEL_V3 = ["Alpha42", "Alpha41", "Alpha48", "Alpha26", "Alpha52", "Alpha20", "Alpha14", "Alpha54", "Alpha183", "Alpha29",
               "Alpha27", "Alpha21", "PV_volume_change_5", "PV_high_close_pressure_6", "PV_price_position_9",
               "PV_abnormal_volume_20", "PV_ma_bias_24", "PV_true_range_mean_6", "PV_obv_6", "Alpha24"]
TTM_BUG_AFFECTED = {"ep_ttm", "roe_ttm", "ocf_yield", "ocf_to_eps"}
PLANNED = [
    ("asset_growth", "投资/资产增速", "需补总资产历史"),
    ("accruals", "应计/盈利质量", "需补应计项目"),
    ("sue", "盈利惊喜SUE", "需补一致预期/业绩"),
    ("dividend_yield", "股息率", "需补PIT分红"),
    ("payout_ratio", "分红支付率", "需补PIT分红"),
    ("float_mktcap", "自由流通市值", "需补历史股本/市值"),
    ("pit_industry", "PIT行业分类", "需补历史行业"),
]


def _family(name: str) -> str:
    if name.startswith("Alpha"):
        return "user_alpha191"
    if name.startswith("PV_"):
        return "user_pv31"
    if name in {"ep_ttm", "bp", "roe_ttm", "ocf_yield", "ocf_to_eps", "gross_margin", "revenue_yoy", "net_profit_yoy"}:
        return "fundamental"
    if name in {"high_250_gap", "mom_12_1", "trend_align"}:
        return "price_trend"
    return "price_volume"


def sources():
    """Use the archived identifiers when a checkout lacks the optional local lake."""
    paths = [FACTORS / sub / "manifest.json" for sub in ("fullA_v1", "user_alpha_v1")]
    if any(path.exists() for path in paths):
        if not all(path.is_file() for path in paths):
            raise FileNotFoundError("Incomplete pair of local factor manifests")
        s, u = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
        def ic(sub):
            path = LAKE / "studies" / sub / "ic_by_factor.csv"
            if not path.exists():
                return {}
            return pd.read_csv(path).set_index("factor").to_dict("index")
        return s, u, ic("fullA_v1_ic"), ic("user_alpha_v1_ic"), "local_manifests"
    archive = ROOT / "reports" / "factor_ic_audit_v1.json"
    summary = json.loads(archive.read_text(encoding="utf-8"))
    rows = summary["all"]
    def identifiers(origin):
        return sorted(row["factor"] for row in rows if row["source"] == origin)
    s, u = identifiers("self"), identifiers("user_alpha_v1")
    if (len(s) != summary["self_factors"] or len(u) != summary["user_factors"]
            or len(set(s + u)) != len(rows) or len(rows) != summary["n_factors"]):
        raise ValueError("Incomplete archived factor inventory")
    # The archive contains monthly IC. Do not use it as a substitute for daily IC.
    return {"factors": s}, {"factors": u}, {}, {}, archive.name


def annotations(entries):
    summary = ROOT / "reports" / "factor_final_selection_v1.json"
    if not summary.is_file():
        return []
    audit = json.loads(summary.read_text(encoding="utf-8"))
    selected = audit["representatives"]
    by_id = {e["id"]: e for e in entries}
    if (len(by_id) != len(entries) or len(set(selected)) != len(selected) or
            set(selected) != {r["factor"] for r in audit["candidate_table"] if r["rep"]}):
        raise ValueError("Conflicting research roster")
    for r in audit["candidate_table"]:
        e = by_id[r["factor"]]
        if e["status"] == "banned":
            raise ValueError("Banned research candidate")
        e.update(train_ic=r["train_ic"], train_t=r["train_t"], val_ic=r["val_ic"],
                 post_ic=r["post_ic"], train_fdr_q=r["q"], cluster=int(r["cluster"]),
                 research_stage2=r["rep"])
    return selected


def _apply_fullA_extension(entries: list[dict]) -> None:
    """Merge full-A monthly audit evidence for Alpha158 and announcement factors.

    The evidence is descriptive and never changes allowed_in_new_research or
    the whitelist. Q158 entries already exist; announcement-timing factors are
    appended as new candidates.
    """
    csv_path = ROOT / "reports" / "factor_library_ext_ic.csv"
    json_path = ROOT / "reports" / "factor_library_ext_v1.json"
    if not csv_path.exists():
        return
    ext = pd.read_csv(csv_path)
    trim_pass = False
    if json_path.exists():
        try:
            audit = json.loads(json_path.read_text(encoding="utf-8"))
            checks = audit.get("truncation_audit", {}).get("alpha158", {})
            trim_pass = bool(checks) and all(v.get("pass") for v in checks.values())
        except (KeyError, TypeError, ValueError):
            trim_pass = False
    by_name = {str(r["factor"]).lower(): r for r in ext.to_dict("records")}
    for e in entries:
        if e.get("source") != "qlib_alpha158_impl":
            continue
        row = by_name.get(str(e.get("id", "")).removeprefix("q158_"))
        if row is None:
            continue
        e["fullA_coverage"] = round(float(row["coverage_full"]), 4)
        e["fullA_ic_mean"] = round(float(row["mean_ic_full"]), 5)
        e["fullA_ic_t"] = round(float(row["t_full"]), 2)
        e["fullA_q"] = None if pd.isna(row["q_full"]) else round(float(row["q_full"]), 4)
        e["fullA_incremental_ic"] = None if pd.isna(row["incremental_ic_full"]) else round(float(row["incremental_ic_full"]), 5)
        e["fullA_candidate"] = bool(row["candidate"])
        e["fullA_audit"] = "fullA monthly 2020-2026-11; reports/factor_library_ext_v1.json"
        e["audit_status"] = "fullA_monthly_ic_and_truncation_pass" if trim_pass else "fullA_monthly_ic_pending_truncation"
    existing = {e["id"] for e in entries}
    ann = ext[ext["source"] == "announcement_pit_v1"]
    for _, row in ann.iterrows():
        fid = str(row["factor"])
        if fid in existing:
            continue
        entries.append({
            "id": fid, "source": "announcement_pit_v1", "family": "announcement",
            "status": "pending_audit", "audit_status": "fullA_monthly_ic_and_sample_pit_pass",
            "allowed_in_new_research": False, "baseline_use": False, "direction_hypothesis": 0,
            "full_sample_ic": round(float(row["mean_ic_full"]), 5),
            "full_sample_ic_t": round(float(row["t_full"]), 2), "ttm_bug_affected": False,
            "label": str(row.get("label", fid)), "formula": str(row.get("formula", "")),
            "fullA_coverage": round(float(row["coverage_full"]), 4),
            "fullA_ic_mean": round(float(row["mean_ic_full"]), 5),
            "fullA_ic_t": round(float(row["t_full"]), 2),
            "fullA_q": None if pd.isna(row["q_full"]) else round(float(row["q_full"]), 4),
            "fullA_incremental_ic": None if pd.isna(row["incremental_ic_full"]) else round(float(row["incremental_ic_full"]), 5),
            "fullA_candidate": bool(row["candidate"]),
            "fullA_audit": "fullA monthly 2020-2026-11; reports/factor_library_ext_v1.json",
            "notes": "公告时点特征；仅披露时点/次数/滞后，不含公告内容或意外；研究候选，非白名单",
        })


def _apply_all_factor_extension(entries: list[dict]) -> None:
    """Merge fullA_ext_v2 audit evidence for the 691-factor import study.

    Evidence only: never changes allowed_in_new_research or the whitelist.
    Alpha360 moves from planned_import to pending_audit; user Alpha/PV,
    Alpha101 and derived6 receive fullA monthly evidence. Existing 32 factors
    and the prior Alpha158/announcement extension are also annotated.
    """
    csv_path = ROOT / "reports" / "all_factor_audit_ic.csv"
    json_path = ROOT / "reports" / "all_factor_audit_v1.json"
    if not csv_path.exists():
        return
    audit = json.loads(json_path.read_text(encoding="utf-8")) if json_path.exists() else {}
    ext = pd.read_csv(csv_path)
    by_name = {str(r["factor"]): r for r in ext.to_dict("records")}
    for e in entries:
        row = by_name.get(str(e.get("id", "")))
        if row is None:
            continue
        e["fullA_source"] = str(row["source"])
        e["fullA_coverage"] = round(float(row["coverage_full"]), 4)
        e["fullA_ic_mean"] = round(float(row["mean_ic_full"]), 5)
        e["fullA_ic_t"] = round(float(row["t_full"]), 2)
        e["fullA_q"] = None if pd.isna(row["q_full"]) else round(float(row["q_full"]), 4)
        e["fullA_incremental_ic"] = None if pd.isna(row["incremental_ic_full"]) else round(float(row["incremental_ic_full"]), 5)
        e["fullA_candidate"] = bool(row["candidate"])
        e["fullA_audit"] = "fullA monthly 2020-2026-11; reports/all_factor_audit_v1.json"
        e["fullA_data_quality_flag"] = str(row.get("data_quality_flag", "none"))
        src = e.get("source")
        if e.get("family") == "qlib_alpha360":
            e["source"] = "qlib_alpha360_impl"
            e["status"] = "pending_audit"
            e["audit_status"] = "fullA_monthly_ic_and_truncation_pass"
            e["notes"] = f"Qlib Alpha360 · {e['id'].split('_')[1]} lag {e['id'].rsplit('_', 1)[-1]}; 已全A月度构建与审计；研究候选，非白名单"
        elif src in ("user_alpha_v1", "worldquant_alpha101_impl"):
            if src == "user_alpha_v1":
                # Preserve the existing sample-truncation audit status for
                # compatibility; the fullA monthly result is recorded separately.
                e["fullA_audit_status"] = "fullA_monthly_ic_and_sample_pit_pass"
            else:
                e["audit_status"] = "fullA_monthly_ic_and_truncation_pass"
            e["notes"] = ("用户Alpha/PV：全A日频缓存抽月末；既有5股×4cutoff样例截断通过；fullA月度审计；研究候选，非白名单"
                          if src == "user_alpha_v1" else
                          "WorldQuant Alpha101已实现子集：全A日线重算月末快照；截断通过；研究候选，非白名单")
        elif src == "derived_daily_bars_v2":
            e["status"] = "pending_audit"
            e["audit_status"] = "fullA_monthly_ic_and_truncation_pass"
            e["notes"] = "全A日线派生的6项因子；缺失pctChg按0收益修正；fullA月度审计；研究候选，非白名单"
        elif e.get("family") == "qlib_alpha158":
            e["fullA_audit"] = "fullA monthly 2020-2026-11; reports/factor_library_ext_v1.json + all_factor_audit_v1.json"
        elif e.get("source") == "announcement_pit_v1":
            e["fullA_audit"] = "fullA monthly 2020-2026-11; reports/factor_library_ext_v1.json + all_factor_audit_v1.json"
        elif e.get("source") == "self_fullA_v1":
            e["notes"] = str(e.get("notes", "")) + "；fullA月度审计见 all_factor_audit_v1（既有复权缺陷另见data_quality）"
    return


def main() -> int:
    self_manifest, user_manifest, self_ic, user_ic, origin = sources()
    FACTORS.mkdir(parents=True, exist_ok=True)
    entries = []
    self_factors = [f for f in self_manifest["factors"] if f not in ("date", "code")]
    for f in self_factors:
        ic = self_ic.get(f, {})
        entries.append({"id": f, "source": "self_fullA_v1", "family": _family(f), "status": "legacy_unverified",
                        "audit_status": "pattern_scan_pending", "allowed_in_new_research": False,
                        "baseline_use": f in V2_FEATURES, "direction_hypothesis": V2_SIGNS.get(f),
                        "full_sample_ic": round(float(ic.get("mean_ic", "nan")), 4) if f in self_ic else None,
                        "full_sample_ic_t": round(float(ic.get("t_stat", "nan")), 2) if f in self_ic else None,
                        "ttm_bug_affected": f in TTM_BUG_AFFECTED,
                        "notes": "v2 legacy feature" if f in V2_FEATURES else "fullA_v1 legacy factor; not audited for new research"})
    for f in V2_FEATURES:
        if f in self_factors:
            continue
        ic = self_ic.get(f, {})
        # v2 computes these three from daily bars in the strategy script (not in fullA_v1 manifest).
        entries.append({"id": f, "source": "derived_daily_bars_v2", "family": _family(f), "status": "legacy_unverified",
                        "audit_status": "pattern_scan_pending", "allowed_in_new_research": False,
                        "baseline_use": True, "direction_hypothesis": V2_SIGNS.get(f),
                        "full_sample_ic": round(float(ic.get("mean_ic", "nan")), 4) if f in self_ic else None,
                        "full_sample_ic_t": round(float(ic.get("t_stat", "nan")), 2) if f in self_ic else None,
                        "ttm_bug_affected": f in TTM_BUG_AFFECTED,
                        "notes": "v2 legacy daily-bar derived feature (not in fullA_v1 manifest); not audited"})
    for f in user_manifest["factors"]:
        ic = user_ic.get(f, {})
        is183 = f == "Alpha183"
        status = "banned" if is183 else "pending_audit"
        notes = ("全样本cum_sum.max()−min()前视；禁用；见 docs/TCN_v3_audit_v1.md" if is183 else
                 ("v3曾选用但v3整体作废；需逐个截断重算" if f in USER_SEL_V3 else "需做截断重算/因果审计"))
        entries.append({"id": f, "source": "user_alpha_v1", "family": _family(f), "status": status,
                        "audit_status": "failed_full_sample_lookahead" if is183 else "not_recomputed",
                        "allowed_in_new_research": False, "baseline_use": False,
                        "direction_hypothesis": None,
                        "full_sample_ic": round(float(ic.get("mean_ic", "nan")), 4) if f in user_ic else None,
                        "full_sample_ic_t": round(float(ic.get("t_stat", "nan")), 2) if f in user_ic else None,
                        "selected_v3": f in USER_SEL_V3, "notes": notes})
    for f, fam, note in PLANNED:
        entries.append({"id": f, "source": "planned_paper_factor", "family": fam, "status": "planned",
                        "audit_status": "not_built", "allowed_in_new_research": False, "baseline_use": False,
                        "direction_hypothesis": None, "full_sample_ic": None, "full_sample_ic_t": None, "notes": note})
    # --- open-source expansion: Qlib Alpha158/Alpha360, WorldQuant Alpha101, GTJA Alpha191, classic 16 ---
    existing_ids = {e["id"] for e in entries}
    old = json.loads((ROOT / "reports" / "library.json").read_text(encoding="utf-8")).get("factors", []) if (ROOT / "reports" / "library.json").exists() else []
    for o in old:
        oid = str(o.get("id", "")).strip()
        if not oid: continue
        fam0 = o.get("family", "legacy")
        if oid in existing_ids:
            for e in entries:
                if e["id"] == oid:
                    e["also_legacy_library"] = True; e["legacy_code"] = o.get("code"); break
            continue
        if fam0 == "alpha158":
            fam, src, status, audit = "qlib_alpha158", "qlib_alpha158_impl", "pending_audit", "legacy_ic_only_needs_causal_audit"
        elif fam0 == "formulaic":
            fam, src, status, audit = "alpha101", "worldquant_alpha101_impl", "pending_audit", "legacy_ic_only_needs_causal_audit"
        elif fam0 == "classic":
            fam, src, status, audit = "literature_classic", "literature_classic_impl", "pending_audit", "legacy_ic_only_needs_causal_audit"
        else:
            fam, src, status, audit = "legacy_builtin", "legacy_platform_library", "legacy_unverified", "old_platform_rule_ic_core56"
        entries.append({"id": oid, "source": src, "family": fam, "status": status, "audit_status": audit,
                        "allowed_in_new_research": False, "baseline_use": False, "direction_hypothesis": o.get("direction"),
                        "full_sample_ic": None, "full_sample_ic_t": None, "ttm_bug_affected": False,
                        "legacy_code": o.get("code"), "label": o.get("label"), "formula": o.get("formula"),
                        "notes": f"旧库导入 {o.get('code','')} · {o.get('label','')}; {o.get('status','legacy')}"})
    # Alpha101 full set (Kakushadze 2016): existing impl subset + planned missing
    wq_have = {e["id"] for e in entries if e["family"] == "alpha101"}
    for n in range(1, 102):
        oid = f"wq{n:03d}"
        if oid in wq_have: continue
        entries.append({"id": oid, "source": "worldquant_alpha101_planned", "family": "alpha101", "status": "planned_import",
                        "audit_status": "not_implemented", "allowed_in_new_research": False, "baseline_use": False,
                        "direction_hypothesis": None, "full_sample_ic": None, "full_sample_ic_t": None,
                        "notes": "Kakushadze (2016) Alpha101; 待从开源实现移植；未计算/未审计"})
    # GTJA Alpha191 full set: existing user impl (109) + planned missing
    a191_have = {e["id"] for e in entries if e["family"] in ("user_alpha191", "gtja_alpha191")}
    for n in range(1, 192):
        oid = f"Alpha{n}"
        if oid in a191_have: continue
        entries.append({"id": oid, "source": "gtja_alpha191_planned", "family": "gtja_alpha191", "status": "planned_import",
                        "audit_status": "not_implemented", "allowed_in_new_research": False, "baseline_use": False,
                        "direction_hypothesis": None, "full_sample_ic": None, "full_sample_ic_t": None,
                        "notes": "国泰君安 Alpha191；待移植/实现；未计算/未审计"})
    # Qlib Alpha360: 60 lags × 6 fields (planned; not built)
    for field in ("open", "high", "low", "close", "vwap", "volume"):
        for lag in range(60):
            entries.append({"id": f"q360_{field}_{lag:02d}", "source": "qlib_alpha360_planned", "family": "qlib_alpha360",
                            "status": "planned_import", "audit_status": "not_implemented", "allowed_in_new_research": False,
                            "baseline_use": False, "direction_hypothesis": None, "full_sample_ic": None, "full_sample_ic_t": None,
                            "notes": f"Qlib Alpha360 · {field} lag {lag}; 60d×6字段=360；待实现/未审计"})
    # market/state features used by v2/v3 (not stock factors; separate block)
    market = [
        {"id": "hs300_ret60", "status": "legacy_unverified", "allowed_in_new_research": False, "notes": "v2/v3 market channel"},
        {"id": "below200", "status": "legacy_unverified", "allowed_in_new_research": False, "notes": "v2/v3 market channel"},
        {"id": "dd252", "status": "legacy_unverified", "allowed_in_new_research": False, "notes": "v2/v3 market channel"},
        {"id": "rsi14", "status": "legacy_unverified", "allowed_in_new_research": False, "notes": "v2/v3 market channel"},
        {"id": "breadth20", "status": "legacy_unverified", "allowed_in_new_research": False, "notes": "v2/v3 market channel"},
        {"id": "amt_z", "status": "legacy_unverified", "allowed_in_new_research": False, "notes": "v2/v3 market channel"},
        {"id": "style_spread60", "status": "legacy_unverified", "allowed_in_new_research": False, "notes": "v2/v3 market channel"},
        {"id": "near_high", "status": "legacy_unverified", "allowed_in_new_research": False, "notes": "v3 channel only; v3 invalid; not v2"},
        {"id": "bottom_trigger", "status": "legacy_unverified", "allowed_in_new_research": False, "notes": "v3 channel only; v3 invalid; not v2"},
        {"id": "high_vol", "status": "legacy_unverified", "allowed_in_new_research": False, "notes": "v3 channel only; v3 invalid; not v2"},
    ]
    # apply last audit evidence if available (never changes allowed/whitelist)
    _ap = ROOT / "reports" / "factor_audit_v1.json"
    if _ap.exists():
        try:
            _aud = json.loads(_ap.read_text(encoding="utf-8")); _us = _aud.get("user_truncation", {})
            _pass = set(_us.get("passed", [])); _warn = set(_us.get("warned", []))
            for e in entries:
                if e.get("source") == "user_alpha_v1":
                    if e["id"] == "Alpha183": e["audit_status"] = "failed_full_sample_lookahead"
                    elif e["id"] in _pass: e["audit_status"] = "causal_truncation_sample_pass"; e["audit_evidence"] = "5 stocks × 2 cutoffs; needs full audit"
                    elif e["id"] in _warn: e["audit_status"] = "causal_sample_warn"
                elif e.get("source") == "self_fullA_v1": e["audit_status"] = "static_scan_only_pending_truncation"
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Invalid truncation audit") from exc
    _apply_fullA_extension(entries)
    _apply_all_factor_extension(entries)
    representatives = annotations(entries)
    src_counts = pd.Series([e["source"] for e in entries]).value_counts().to_dict()
    all_audit = {}
    _all_json = ROOT / "reports" / "all_factor_audit_v1.json"
    if _all_json.exists():
        _aj = json.loads(_all_json.read_text(encoding="utf-8"))
        all_audit = {
            "report": "reports/all_factor_audit_v1.json",
            "imported": _aj.get("n_imported"), "excluded": _aj.get("n_excluded"),
            "catalog_total": _aj.get("catalog_total"),
            "candidate_count": _aj.get("candidate_count"),
            "candidate_rule": _aj.get("candidate_rule"),
            "data_quality": "Known fullA_v2 defect: null pctChg is compounded as -100% in ret_*; existing 32 factors are audited as published, new factors use null->0.",
        }
    data_repair = {}
    _rep_v6 = ROOT / "reports" / "fullA_repair_v6.json"
    _rep_audit = ROOT / "reports" / "all_factor_audit_repair_v1.json"
    if _rep_v6.exists():
        try:
            _rv6 = json.loads(_rep_v6.read_text(encoding="utf-8"))
            _ra = json.loads(_rep_audit.read_text(encoding="utf-8")) if _rep_audit.exists() else {}
            data_repair = {
                "report": "docs/fullA复权修复与基线重跑.md",
                "panel": "data_lake/factors/fullA_repair_v1/factor_panel.parquet",
                "published_fullA_v2_unchanged": True,
                "repair_audit": "reports/all_factor_audit_repair_v1.json",
                "candidate_count": _ra.get("candidate_count"),
                "v6_quarterly_high": _rv6.get("variants", {}).get("quarterly_high", {}).get("all", {}).get("cagr"),
                "v6_quarterly_balanced": _rv6.get("variants", {}).get("quarterly_balanced", {}).get("all", {}).get("cagr"),
                "conclusion": "Repair sensitivity: v6 quarterly high 24.82%->25.07%, balanced 22.97%->23.30%; repaired ML v1/v2/v3 all still below repaired v6. No promotion; whitelist empty.",
            }
        except (KeyError, TypeError, ValueError):
            data_repair = {}
    signal_enhance = {}
    _sig_path = ROOT / "reports" / "signal_enhance_study.json"
    if _sig_path.exists():
        try:
            _sig = json.loads(_sig_path.read_text(encoding="utf-8"))
            signal_enhance = {
                "report": "docs/信号增强_隔夜跳空与日内反转量价.md",
                "protocol": _sig.get("protocol"),
                "primary_signal": _sig.get("primary_signal"),
                "primary_signal_success": _sig.get("primary_signal_success"),
                "e2_incremental_ic": _sig.get("signal_stats", {}).get("E2_family_res", {}).get("incremental_ic"),
                "b0_incremental_ic": _sig.get("signal_stats", {}).get("B0_raw", {}).get("incremental_ic"),
                "e2_high_cagr": _sig.get("portfolio", {}).get("strategies", {}).get("E2_family_res_high", {}).get("all", {}).get("cagr"),
                "followup": "docs/混合增强与统一评估标准.md",
                "conclusion": "Signal-level enhancement succeeded (E2 incremental IC 0.0323 vs B0 0.0230); pure signal portfolio failed (E2 high 4.60% vs v6 high 25.07%). No promotion; whitelist empty.",
            }
        except (KeyError, TypeError, ValueError):
            signal_enhance = {}
    signal_enhance_monthly = {}
    _sm_path = ROOT / "reports" / "signal_enhance_monthly_study.json"
    if _sm_path.exists():
        try:
            _sm = json.loads(_sm_path.read_text(encoding="utf-8"))
            _sm_s = _sm.get("strategies", {})
            signal_enhance_monthly = {
                "report": "docs/混合增强与统一评估标准.md",
                "protocol": _sm.get("protocol"),
                "rebalance": "monthly",
                "periods": _sm.get("data", {}).get("signal_dates"),
                "v6_benchmark_check": _sm.get("v6_benchmark_check"),
                "e2_high_cagr": _sm_s.get("E2_family_res_high", {}).get("all", {}).get("cagr"),
                "e2_balanced_cagr": _sm_s.get("E2_family_res_balanced", {}).get("all", {}).get("cagr"),
                "e2_high_win_rate": _sm_s.get("E2_family_res_high", {}).get("win_stats", {}).get("win_rate"),
                "e1_high_cagr": _sm_s.get("E1_family_high", {}).get("all", {}).get("cagr"),
                "b0_raw_high_cagr": _sm_s.get("B0_raw_high", {}).get("all", {}).get("cagr"),
                "v6_high_cagr": _sm_s.get("v6_high", {}).get("all", {}).get("cagr"),
                "v6_balanced_cagr": _sm_s.get("v6_balanced", {}).get("all", {}).get("cagr"),
                "dsr_note": "n_trials_8 and n_trials_110 (corrects pre-registered 102 by adding prior quarterly signal 8 trials); all 0.",
                "conclusion": "Monthly frequency raised E2 high CAGR 4.60%->5.67% and win rate 37.5%->50.0%, but PF 1.34/payoff 1.34/MDD -25.53% and it remains 19.47pp below v6 monthly high 25.14%. No promotion; quarterly results are historical only.",
            }
        except (KeyError, TypeError, ValueError):
            signal_enhance_monthly = {}
    hybrid_enhance = {}
    _hy_path = ROOT / "reports" / "hybrid_enhance_study.json"
    if _hy_path.exists():
        try:
            _hy = json.loads(_hy_path.read_text(encoding="utf-8"))
            _hy_s = _hy.get("strategies", {})
            hybrid_enhance = {
                "report": "docs/混合增强与统一评估标准.md",
                "protocol": _hy.get("protocol"),
                "rebalance": "monthly",
                "primary_weight": _hy.get("design", {}).get("primary_weight"),
                "weights": _hy.get("design", {}).get("weights"),
                "v6_benchmark_check": _hy.get("v6_benchmark_check"),
                "w0_reconstruction_check": _hy.get("v6_reconstruction_check_w0"),
                "h20_high_cagr": _hy_s.get("H20_high", {}).get("all", {}).get("cagr"),
                "h20_balanced_cagr": _hy_s.get("H20_balanced", {}).get("all", {}).get("cagr"),
                "h10_high_cagr": _hy_s.get("H10_high", {}).get("all", {}).get("cagr"),
                "h10_balanced_cagr": _hy_s.get("H10_balanced", {}).get("all", {}).get("cagr"),
                "h30_high_cagr": _hy_s.get("H30_high", {}).get("all", {}).get("cagr"),
                "h30_balanced_cagr": _hy_s.get("H30_balanced", {}).get("all", {}).get("cagr"),
                "v6_high_cagr": _hy_s.get("v6_high", {}).get("all", {}).get("cagr"),
                "v6_balanced_cagr": _hy_s.get("v6_balanced", {}).get("all", {}).get("cagr"),
                "primary_conclusion": "H1 not confirmed (H0): H20 high 22.30% vs v6 25.14% (-2.84pp); H20 balanced 20.12% vs 19.04% (+1.08pp); H10 high 25.12% (-0.02pp). No post-hoc weight change; DSR 6/116 all 0.",
                "conclusion": "Hybrid did not beat v6 on the pre-registered primary high profile; only balanced / 10% tilt slightly improved. No promotion; whitelist empty.",
            }
        except (KeyError, TypeError, ValueError):
            hybrid_enhance = {}
    evaluation_standard = {}
    _es_path = ROOT / "reports" / "evaluation_standard_v1.json"
    if _es_path.exists():
        try:
            _es = json.loads(_es_path.read_text(encoding="utf-8"))
            _es_sum = _es.get("summary", {})
            _me_path = ROOT / "reports" / "minute_evidence_v1.json"
            _me = json.loads(_me_path.read_text(encoding="utf-8")) if _me_path.exists() else {}
            _me_std = {x["model"]: x for x in _me.get("standard_results", [])}
            _mf_path = ROOT / "reports" / "minute_focus_study.json"
            _mf = json.loads(_mf_path.read_text(encoding="utf-8")) if _mf_path.exists() else {}
            _mf_std = {x["model"]: x for x in _mf.get("results", []) if x.get("scenario") == "standard"}
            evaluation_standard = {
                "report": "docs/混合增强与统一评估标准.md",
                "protocol": _es.get("protocol"),
                "version": _es.get("version"),
                "factor_ratings": _es_sum.get("factor_ratings"),
                "factor_a_candidates": _es_sum.get("factor_a_candidates"),
                "strategy_ratings": _es_sum.get("strategy_ratings"),
                "promotion_ready_strategies": _es_sum.get("promotion_ready_strategies"),
                "minute_execution_verified_strategies": _es_sum.get("minute_execution_verified_strategies"),
                "minute_partial_evidence_strategies": _es_sum.get("minute_partial_evidence_strategies"),
                "whitelist_active": _es_sum.get("whitelist_active"),
                "minute_execution_addendum": "P4 added 2027-01-02 at user request; full 16Q/48M exact minute replay/capacity required for promotion; current 0 full pass. 42 strategies now have focused minute ledgers through 2026-11-30 as partial evidence.",
                "minute_evidence": {
                    "status": _me.get("status"),
                    "source_branch": _me.get("source", {}).get("branch"),
                    "source_commit": _me.get("source", {}).get("commit"),
                    "pending_pr": _me.get("source", {}).get("pending_pr"),
                    "v6_high_annual": _me_std.get("v6_high", {}).get("annual"),
                    "v6_balanced_annual": _me_std.get("v6_balanced", {}).get("annual"),
                    "scope": "946 days 2023-01-03..2026-11-30, #89 frozen picks; partial v6-quarterly evidence only; not a P4 pass.",
                },
                "minute_focus": {
                    "report": "docs/分钟级执行回放_扩展.md",
                    "protocol": _mf.get("protocol"),
                    "coverage": _mf.get("coverage"),
                    "scope": _mf.get("scope"),
                    "v6_validation": _mf.get("validation", {}).get("v6_reconciliation"),
                    "h20_high_annual": _mf_std.get("hybrid_H20_high", {}).get("annual"),
                    "h20_balanced_annual": _mf_std.get("hybrid_H20_balanced", {}).get("annual"),
                    "h10_high_annual": _mf_std.get("hybrid_H10_high", {}).get("annual"),
                    "v6_quarterly_high_annual": _mf_std.get("v6_quarterly_high", {}).get("annual"),
                    "v6_monthly_high_annual": _mf_std.get("v6_monthly_high", {}).get("annual"),
                    "best_ml_annual": max((v.get("annual", -9) for k, v in _mf_std.items() if k.startswith("ml_")), default=None),
                    "conclusion": "Focused minute ledger: H20 high 24.55% vs v6 monthly high 28.95%; H20 balanced 22.41% vs 21.33%; H10 high 28.35% vs 28.95%; all ML/signal below same-frequency v6. Monthly 47/48, quarterly 15 full + partial Q4; partial evidence only; no P4 pass, no promotion.",
                },
                "frontier_factor_ratings": _es_sum.get("frontier_factor_ratings"),
                "frontier_factor_A_candidates": _es_sum.get("frontier_factor_A_candidates"),
                "frontier_factor_f_all_rating": _es_sum.get("frontier_factor_f_all_rating"),
                "frontier_factor_f_passed_constructed": _es_sum.get("frontier_factor_f_passed_constructed"),
                "frontier_portfolio_primary": _es_sum.get("frontier_portfolio_primary"),
                "frontier_portfolio_primary_pass": _es_sum.get("frontier_portfolio_primary_pass"),
                "frontier_portfolio_primary_annual": _es_sum.get("frontier_portfolio_primary_annual"),
                "frontier_portfolio_primary_benchmark_annual": _es_sum.get("frontier_portfolio_primary_benchmark_annual"),
                "frontier_portfolio_primary_annual_diff_pp": _es_sum.get("frontier_portfolio_primary_annual_diff_pp"),
                "pit_fill_ratings": _es_sum.get("pit_fill_ratings"),
                "pit_fill_A_factors": _es_sum.get("pit_fill_A_factors"),
                "pit_fill_B_factors": _es_sum.get("pit_fill_B_factors"),
                "quality_v2_ratings": _es_sum.get("quality_v2_ratings"),
                "quality_v2_F_quality_rating": _es_sum.get("quality_v2_F_quality_rating"),
                "quality_v2_primary_pass": _es_sum.get("quality_v2_primary_pass"),
                "accrual_enhance_ratings": _es_sum.get("accrual_enhance_ratings"),
                "accrual_enhance_A_factors": _es_sum.get("accrual_enhance_A_factors"),
                "accrual_enhance_primary_pass": _es_sum.get("accrual_enhance_primary_pass"),
                "accrual_enhance_primary_diff_pp": _es_sum.get("accrual_enhance_primary_diff_pp"),
                "conclusion": "No A-grade strategy (A=0); B=2 (H10/H20 balanced), B0=4 (v6), C=44; factor A=27 independent research candidates (not promotion-ready); whitelist empty, all allowed=false.",
            }
        except (KeyError, TypeError, ValueError):
            evaluation_standard = {}
    frontier_study = {}
    frontier_portfolio = {}
    pit_fill_study = {}
    quality_study = {}
    quality_cycle2 = {}
    quality_portfolio = {}
    accrual_study = {}
    accrual_portfolio = {}
    _frontier_path = ROOT / "reports" / "frontier_factor_study.json"
    _frontier_portfolio_path = ROOT / "reports" / "frontier_portfolio_study.json"
    _pit_fill_path = ROOT / "reports" / "pit_fill_study.json"
    _quality_path = ROOT / "reports" / "quality_v2_study.json"
    _quality_cycle2_path = ROOT / "reports" / "quality_cycle2_portfolio_study.json"
    _quality_portfolio_path = ROOT / "reports" / "quality_v2_portfolio_study.json"
    _accrual_path = ROOT / "reports" / "accrual_enhance_study.json"
    _accrual_portfolio_path = ROOT / "reports" / "accrual_enhance_portfolio_study.json"
    if _frontier_path.exists():
        frontier_study = json.loads(_frontier_path.read_text(encoding="utf-8"))
    if _frontier_portfolio_path.exists():
        frontier_portfolio = json.loads(_frontier_portfolio_path.read_text(encoding="utf-8"))
    if _pit_fill_path.exists():
        pit_fill_study = json.loads(_pit_fill_path.read_text(encoding="utf-8"))
    if _quality_path.exists():
        quality_study = json.loads(_quality_path.read_text(encoding="utf-8"))
    if _quality_cycle2_path.exists():
        quality_cycle2 = json.loads(_quality_cycle2_path.read_text(encoding="utf-8"))
    if _quality_portfolio_path.exists():
        quality_portfolio = json.loads(_quality_portfolio_path.read_text(encoding="utf-8"))
    if _accrual_path.exists():
        accrual_study = json.loads(_accrual_path.read_text(encoding="utf-8"))
    if _accrual_portfolio_path.exists():
        accrual_portfolio = json.loads(_accrual_portfolio_path.read_text(encoding="utf-8"))
    frontier_factors = {}
    if frontier_study:
        frontier_entries = []
        for r in frontier_study.get("factor_scorecard", []):
            frontier_entries.append({
                "id": r.get("factor"), "source": "frontier_literature_v1",
                "family": r.get("group"), "label": r.get("label"),
                "status": "frontier_research_candidate", "rating": r.get("rating"),
                "expected_sign": r.get("expected_sign"), "formula": r.get("formula"),
                "literature": r.get("literature"), "audit": "frontier_factor_study_v1",
                "coverage_full": r.get("coverage_full"), "mean_ic_full": r.get("mean_ic_full"),
                "t_full": r.get("t_full"), "q_full": r.get("q_full"),
                "incremental_ic_full": r.get("incremental_ic_full"),
                "incremental_ext_ic_full": r.get("incremental_ext_ic_full"),
                "max_factor_mean_abs_corr_691": r.get("max_factor_mean_abs_corr_691"),
                "novelty_pass": r.get("novelty_pass"), "gates": r.get("gates"),
                "allowed_in_new_research": False, "promotion_ready": False,
            })
        frontier_factors = {
            "schema": "frontier_factor_registry_v1",
            "catalog_version": "frontier_v1",
            "separate_from_691_and_923": True,
            "factor_count": len(frontier_entries),
            "summary": frontier_study.get("summary"),
            "controls": frontier_study.get("controls"),
            "f_all": frontier_study.get("f_all"),
            "f_passed": frontier_study.get("f_passed"),
            "factors": frontier_entries,
            "note": "17 literature-based frontier factors; separate research layer, NOT counted in the 923 catalog or frozen 691 audit; all allowed_in_new_research=false, promotion_ready=false; whitelist active=[].",
        }
    pit_fill_layer = {}
    if pit_fill_study:
        pit_entries = []
        for r in pit_fill_study.get("factor_scorecard", []):
            pit_entries.append({
                "id": r.get("factor"), "source": "pit_fill_v1",
                "family": r.get("group"), "label": r.get("label"),
                "status": "pit_fill_research_candidate", "rating": r.get("rating"),
                "expected_sign": r.get("expected_sign"), "formula": r.get("formula"),
                "literature": r.get("literature"), "audit": "pit_fill_study_v1",
                "coverage_full": r.get("coverage_full"), "mean_ic_full": r.get("mean_ic_full"),
                "t_full": r.get("t_full"), "q_full": r.get("q_full"),
                "incremental_ic_full": r.get("incremental_ic_full"),
                "incremental_ext_ic_full": r.get("incremental_ext_ic_full"),
                "max_factor_mean_abs_corr_691": r.get("max_factor_mean_abs_corr_691"),
                "novelty_pass": r.get("novelty_pass"), "gates": r.get("gates"),
                "allowed_in_new_research": False, "promotion_ready": False,
            })
        pit_fill_layer = {
            "schema": "pit_fill_registry_v1",
            "catalog_version": "pit_fill_v1",
            "separate_from_691_and_923": True,
            "factor_count": len(pit_entries),
            "summary": pit_fill_study.get("summary"),
            "data_sources": pit_fill_study.get("data_sources"),
            "data_quality": pit_fill_study.get("data_quality"),
            "controls": pit_fill_study.get("controls"),
            "factors": pit_entries,
            "note": "5 fundamental/PIT factors from completed balance/cashflow/dividend data; separate research layer, NOT counted in the 923 catalog or frozen 691 audit; all allowed=false, promotion_ready=false; whitelist active=[].",
        }
    quality_layer = {}
    if quality_study:
        q_entries = []
        for r in quality_study.get("factor_scorecard", []):
            q_entries.append({
                "id": r.get("factor"), "source": "quality_v2", "family": r.get("group"),
                "label": r.get("label"), "status": "quality_research_candidate", "rating": r.get("rating"),
                "expected_sign": r.get("expected_sign"), "formula": r.get("formula"),
                "literature": r.get("literature"), "audit": "quality_v2_study_v1",
                "coverage_full": r.get("coverage_full"), "mean_ic_full": r.get("mean_ic_full"),
                "t_full": r.get("t_full"), "q_full": r.get("q_full"),
                "incremental_ic_full": r.get("incremental_ic_full"),
                "incremental_ext_ic_full": r.get("incremental_ext_ic_full"),
                "novelty_pass": r.get("novelty_pass"), "gates": r.get("gates"),
                "allowed_in_new_research": False, "promotion_ready": False,
            })
        quality_layer = {
            "schema": "quality_v2_registry_v1", "catalog_version": "quality_v2",
            "separate_from_691_and_923": True, "factor_count": len(q_entries),
            "summary": quality_study.get("summary"), "F_quality": quality_study.get("F_quality"),
            "portfolio": {"summary": quality_portfolio.get("summary"),
                          "comparisons": quality_portfolio.get("comparisons")},
            "cycle2": quality_cycle2.get("summary"),
            "factors": q_entries,
            "note": "6 top-journal quality/profitability/investment factors + F_quality; all D; quality tilts failed to enhance v6; same-sample exploratory; no promotion; not counted in 923/691; all allowed=false.",
        }
    accrual_layer = {}
    if accrual_study:
        a_entries = []
        for r in accrual_study.get("factor_scorecard", []):
            a_entries.append({
                "id": r.get("factor"), "source": "accrual_enhance_v1",
                "family": r.get("group"), "label": r.get("label"),
                "status": "accrual_enhance_research_candidate", "rating": r.get("rating"),
                "expected_sign": r.get("expected_sign"), "formula": r.get("formula"),
                "literature": r.get("literature"), "audit": "accrual_enhance_study_v1",
                "coverage_full": r.get("coverage_full"), "coverage_early": r.get("coverage_early"),
                "coverage_late": r.get("coverage_late"), "mean_ic_full": r.get("mean_ic_full"),
                "t_full": r.get("t_full"), "q_full": r.get("q_full"),
                "block_p_full": r.get("block_p_full"),
                "incremental_ic_full": r.get("incremental_ic_full"),
                "incremental_t": r.get("incremental_t"),
                "incremental_ext_ic_full": r.get("incremental_ext_ic_full"),
                "incremental_ext_t": r.get("incremental_ext_t"),
                "max_factor_mean_abs_corr_691": r.get("max_factor_mean_abs_corr_691"),
                "max_factor_mean_abs_corr_691_name": r.get("max_factor_mean_abs_corr_691_name"),
                "novelty_pass": r.get("novelty_pass"), "gates": r.get("gates"),
                "allowed_in_new_research": False, "promotion_ready": False,
            })
        accrual_layer = {
            "schema": "accrual_enhance_registry_v1", "catalog_version": "accrual_enhance_v1",
            "separate_from_691_and_923": True, "factor_count": len(a_entries),
            "summary": accrual_study.get("summary"),
            "data_quality": accrual_study.get("data_quality"),
            "portfolio": {"summary": accrual_portfolio.get("summary"),
                          "comparisons": accrual_portfolio.get("comparisons")},
            "factors": a_entries,
            "note": "4 accrual constructions (TTM, annual, per-share/book, sales-scaled); A=2 (accruals_ps, accruals_sales), D=2 (TTM, annual); all four 10% v6 tilts fail (TTM -2.15pp, Annual -5.01pp, PS -6.77pp, Sales -8.39pp); same-sample exploratory; no promotion; not counted in 923/691; all allowed=false.",
        }
    registry = {
        "schema": "factor_registry_v1", "catalog_version": "v3-all-factor-import", "source_inventory": origin, "archive_asof": "2027-01-01", "policy": {
            "allowed_in_new_research": "false until factor is audited (causal/truncation) and approved; Alpha183 banned",
            "baseline_use": "v2 legacy baseline only; not a new-research whitelist",
            "audit_required": ["truncated recompute", "no negative shift / full-sample reductions", "PIT check", "OOS IC", "walk-forward"],
            "ic_basis": "full-sample daily rank IC 2019-2026, fwd_1; NOT OOS, no multiple-testing adjustment"},
        "factor_count": len(entries), "market_channel_count": len(market),
        "status_counts": pd.Series([e["status"] for e in entries]).value_counts().to_dict(),
        "source_counts": src_counts,
        "open_source_basis": {"Qlib Alpha158": 158, "Qlib Alpha360": 360, "WorldQuant Alpha101": 101, "GTJA Alpha191": 191,
                              "classic literature": 16, "legacy platform builtin": 23, "canonical self": 38, "planned paper": 7},
        "count_policy": "COUNT = cataloged candidates, NOT validated factors; only active whitelist may be used; whitelist is empty",
        "all_factor_audit": all_audit,
        "data_repair": data_repair,
        "signal_enhance": signal_enhance,
        "signal_enhance_monthly": signal_enhance_monthly,
        "hybrid_enhance": hybrid_enhance,
        "evaluation_standard": evaluation_standard,
        "frontier_factors": frontier_factors,
        "pit_fill": pit_fill_layer,
        "quality_v2": quality_layer,
        "accrual_enhance": accrual_layer,
        "frontier_portfolio": {
            "schema": "frontier_portfolio_registry_v1",
            "report": "docs/前沿因子库升级_v1.md",
            "protocol": frontier_portfolio.get("protocol"),
            "summary": frontier_portfolio.get("summary"),
            "comparisons": frontier_portfolio.get("comparisons"),
            "diagnostics": frontier_portfolio.get("diagnostics"),
            "v6_benchmark_check": frontier_portfolio.get("v6_benchmark_check"),
            "v6_reconstruction_check_w0": frontier_portfolio.get("v6_reconstruction_check_w0"),
            "note": "6 exploratory accounts (4 tilt + 2 pure); daily-close only; separate from the 50-strategy scorecard; no P4, no promotion.",
        } if frontier_portfolio else {},
        "factors": entries, "market_channels": market,
        "data_version_warnings": {"fullA_v1": "INVALID for TTM fields ep_ttm/roe_ttm/ocf_yield/ocf_to_eps: Q1-Q3 used same-year annual (lookahead); coverage cliff from 2026-05. Use fullA_v2.", "fullA_v2": "Historical fullA_v2 still requires rebuilding with the disclosure and maturity policy. Known defect (2027-01-01): fullA_factors_v2.py compounded null pctChg as -100% via greatest(1+NULL/100, 1e-6); this contaminates ret_1..ret_250 and fwd_* for up to 250/20 trading days after a no-trade day. Repaired sensitivity panel fullA_repair_v1 (null->0) built 2027-01-02: v6 quarterly high 25.07% vs 24.82%, balanced 23.30% vs 22.97%; repaired ML v1/v2/v3 still all below repaired v6. PR #102 (merged 2027-01-02) defines a stricter explicit-halt/contiguous-return policy (explicit_halts_and_contiguous_returns_v1); it is NOT applied to fullA_repair_v1 and monthly/hybrid results must not be transferred to that policy without a rebuild. Published fullA_v2 results remain unchanged and should be treated as defective historical baselines; see docs/fullA复权修复与基线重跑.md and docs/FULLA_RETURNS.md."},
        "invalidated_experiments": ["deep_tcn_strategy_v3*", "deep_tcn_strategy_v4", "deep_tcn_strategy_v3_etf", "deep_tcn_daily_train_v1", "deep_tcn_structure_v1", "deep_tcn_multiscale_v1", "deep_tcn_multiscale_v2", "deep_tcn_strategy_v2 (fullA_v1 TTM)", "deep_tcn_strategy (v1 fullA_v1 TTM)"],
    }
    for record in entries:
        for key, value in list(record.items()):
            if isinstance(value, float) and not math.isfinite(value):
                record[key] = None
    out = FACTORS / "FACTOR_REGISTRY.json"
    out.write_text(json.dumps(registry, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf-8", newline="\n")
    pd.DataFrame(entries).to_csv(FACTORS / "factor_registry.csv", index=False, encoding="utf-8-sig")
    (FACTORS / "factor_whitelist.json").write_text(json.dumps({
        "schema": "factor_whitelist_v1", "archive_asof": "2026-12-24", "active": [], "research_stage2": representatives,
        "reason": "no factor has passed the full audit (truncated recompute + PIT + walk-forward); v2 legacy features are baseline-only; Alpha183 banned",
        "baseline_legacy": V2_FEATURES}, ensure_ascii=False, indent=2)+"\n", encoding="utf-8", newline="\n")
    print("saved", out, "factors", len(entries), "banned", sum(1 for e in entries if e["status"] == "banned"), "planned", sum(1 for e in entries if e["status"] == "planned"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
