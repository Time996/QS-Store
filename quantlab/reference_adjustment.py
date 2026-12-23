from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from .config import load_settings
from .reference_strategy import load_pit_fundamentals
from .utils import now_iso, to_native, write_json


BUCKET_LABELS = {
    "gq": "高增长高质量",
    "growth_only": "高增长·质量待验证",
    "quality_only": "高质量·增长待验证",
    "neither": "双项待验证",
    "unknown": "数据不足",
}

PHASES = [
    ("P1", "建仓/高频探索", "2025-01-01", "2025-06-30"),
    ("P2", "加仓/扩散", "2025-07-01", "2025-12-31"),
    ("P3", "高位回撤/再平衡", "2026-01-01", "2026-12-31"),
]


def _snapshot_map(frame: pd.DataFrame, date: str) -> dict[str, dict[str, Any]]:
    sub = frame[frame["NOTICE_DATE"] < date].sort_values(["symbol", "NOTICE_DATE", "REPORTDATE"])
    if sub.empty:
        return {}
    sub = sub.groupby("symbol", as_index=False).tail(1)
    out: dict[str, dict[str, Any]] = {}
    for row in sub.itertuples(index=False):
        out[str(row.symbol)] = {
            "bucket": str(row.bucket),
            "report_date": str(row.REPORTDATE),
            "notice_date": str(row.NOTICE_DATE),
            "revenue_yoy": _r(row.YSTZ),
            "net_profit_yoy": _r(row.SJLTZ),
            "roe_annualized": _r(row.roe_annualized),
            "gross_margin": _r(row.XSMLL),
            "ocf_to_profit": _r(row.ocf_to_profit),
        }
    return out


def _r(value: Any, digits: int = 2) -> float | None:
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return round(f, digits) if np.isfinite(f) else None


def _bucket_short(pit: dict[str, Any] | None) -> str:
    if not pit:
        return "unknown"
    return str(pit.get("bucket") or "unknown")


def _reconstruct(
    events: list[dict[str, Any]],
    pit: pd.DataFrame,
    snapshot_actual: dict[str, Any],
    trades: pd.DataFrame,
    as_of: str = "2026-12-21",
) -> dict[str, Any]:
    """Rebuild target-weight history and bucket evolution from disclosed rebalances."""
    success = sorted(
        [e for e in events if e.get("status") == "success"],
        key=lambda e: float(e.get("updated_at") or e["created_at"]),
    )
    weights: dict[str, float] = {}
    cash = 0.0
    snapshots: list[dict[str, Any]] = []
    spot: dict[str, dict[str, Any]] = {}
    lifecycle: dict[str, dict[str, Any]] = {}
    cache: dict[str, dict[str, dict[str, Any]]] = {}
    for event in success:
        dt = datetime.fromtimestamp(float(event.get("updated_at") or event["created_at"]) / 1000.0)
        date = dt.strftime("%Y-%m-%d")
        if date not in cache:
            cache[date] = _snapshot_map(pit, date)
        snap = cache[date]
        for h in event.get("rebalancing_histories") or []:
            symbol = str(h["stock_symbol"])[2:].zfill(6)
            target = h.get("target_weight")
            if target is None:
                continue
            target = float(target)
            if target <= 1e-9:
                if symbol in weights:
                    lifecycle.setdefault(symbol, {})["exit_date"] = date
                weights.pop(symbol, None)
            else:
                weights[symbol] = target
                info = lifecycle.setdefault(symbol, {"name": h.get("stock_name", symbol)})
                info.setdefault("first_date", date)
                info["last_date"] = date
                info.pop("exit_date", None)
                info["max_weight_pct"] = max(float(info.get("max_weight_pct") or 0.0), target)
                info["entry_bucket"] = info.get("entry_bucket") or _bucket_short(snap.get(symbol))
        if event.get("cash_value") is not None:
            cash = float(event["cash_value"]) * 100.0
        total = sum(weights.values()) + cash
        raw_bucket: dict[str, float] = defaultdict(float)
        for symbol, weight in weights.items():
            raw_bucket[_bucket_short(snap.get(symbol))] += weight
            path = spot.setdefault(symbol, {"path": []})
            b = _bucket_short(snap.get(symbol))
            if not path["path"] or path["path"][-1] != b:
                path["path"].append(b)
        bucket_pct = {k: (raw_bucket.get(k, 0.0) / total * 100.0 if total else 0.0) for k in ("gq", "growth_only", "quality_only", "neither", "unknown")}
        if total:
            bucket_pct["cash"] = cash / total * 100.0
        else:
            bucket_pct["cash"] = 0.0
        ranked = sorted(weights.items(), key=lambda kv: -kv[1])
        snapshots.append(
            {
                "date": date,
                "time": dt.strftime("%Y-%m-%d %H:%M:%S"),
                "n_holdings": len(weights),
                "cash_pct": round(bucket_pct["cash"], 2),
                "bucket_pct": {k: round(v, 2) for k, v in bucket_pct.items()},
                "top1": {"symbol": ranked[0][0], "weight_pct": round(ranked[0][1] / total * 100.0, 2)} if ranked and total else None,
                "top5_weight_pct": round(sum(v for _, v in ranked[:5]) / total * 100.0, 2) if ranked and total else 0.0,
                "weights": {s: round(w, 4) for s, w in weights.items()},
            }
        )
    # month-end target-weight snapshots (approximate before drift)
    monthly: list[dict[str, Any]] = []
    by_month: dict[str, dict[str, Any]] = {}
    for item in snapshots:
        by_month[item["date"][:7]] = item
    for month in sorted(by_month):
        item = by_month[month]
        monthly.append({"month": month, **{k: item[k] for k in ("date", "n_holdings", "cash_pct", "bucket_pct", "top1", "top5_weight_pct")}})
    # lifecycle current state
    actual = snapshot_actual
    actual_holdings = {str(h["symbol"]).zfill(6): h for h in actual.get("holdings", [])}
    for symbol, info in lifecycle.items():
        cur = actual_holdings.get(symbol)
        info["symbol"] = symbol
        info["currently_held"] = cur is not None
        info["actual_weight_pct"] = float(cur["weight"]) if cur else 0.0
        info["entry_bucket_label"] = BUCKET_LABELS.get(str(info.get("entry_bucket") or "unknown"), str(info.get("entry_bucket") or "unknown"))
        info["path"] = spot.get(symbol, {}).get("path", [])
        info["current_bucket"] = _bucket_short(_snapshot_map(pit, as_of).get(symbol))
        info["current_bucket_label"] = BUCKET_LABELS.get(str(info["current_bucket"]), str(info["current_bucket"]))
        if info.get("first_date") and info.get("last_date"):
            info["span_days"] = (datetime.fromisoformat(info["last_date"]) - datetime.fromisoformat(info["first_date"])).days
        tr = trades[(trades["symbol"] == symbol)]
        info["meaningful_trades"] = int(len(tr))
        info["add_weight_pp"] = round(float(tr[tr["delta_pp"] > 0]["delta_pp"].sum()), 2)
        info["trim_weight_pp"] = round(float(tr[tr["delta_pp"] < 0]["delta_pp"].sum()), 2)
        info["trades"] = tr[
            ["date", "delta_pp", "effective_date", "pit_bucket", "excess_20", "excess_60"]
        ].to_dict("records") if len(tr) else []
    return {"events_success": len(success), "snapshots": snapshots, "monthly": monthly, "lifecycle": list(lifecycle.values())}


def build_adjustment_analysis(
    root: str | Path | None = None,
    *,
    as_of: str = "2026-12-21",
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    settings = load_settings(root)
    paths = settings["paths"]
    repo = paths.root
    ref_dir = repo / "data" / "reference"
    reports_dir = paths.reports_dir
    pit = load_pit_fundamentals(root)
    prices = pd.read_csv(ref_dir / "ref_daily_prices.csv", dtype={"symbol": str})
    prices["symbol"] = prices["symbol"].str.zfill(6)
    ref_analysis = json.loads((reports_dir / "reference_analysis.json").read_text(encoding="utf-8"))
    trades_all = pd.read_csv(reports_dir / "reference_trades.csv", dtype={"symbol": str})
    trades_all["symbol"] = trades_all["symbol"].str.zfill(6)
    snaps_by_code = {
        "ZH3443358": json.loads((ref_dir / "xq_zh3443358_portfolio_2026-12-21.json").read_text(encoding="utf-8")),
        "ZH3435885": json.loads((ref_dir / "xq_zh3435885_portfolio_2026-12-21.json").read_text(encoding="utf-8")),
    }
    rebal_by_code = {
        "ZH3443358": json.loads((ref_dir / "xq_zh3443358_rebalances.json").read_text(encoding="utf-8")),
        "ZH3435885": json.loads((ref_dir / "xq_zh3435885_rebalances.json").read_text(encoding="utf-8")),
    }
    trade_pit_rows: list[dict[str, Any]] = []
    case_codes = ["002130", "300308", "300502", "002463", "601869", "600426", "601899", "601919"]
    case_studies: list[dict[str, Any]] = []
    # PIT lookup cache for trade effectiveness dates
    pit_cache: dict[str, dict[str, dict[str, Any]]] = {}
    for trade in trades_all.itertuples(index=False):
        date = str(trade.effective_date) if isinstance(trade.effective_date, str) and trade.effective_date else str(trade.date)
        if date not in pit_cache:
            pit_cache[date] = _snapshot_map(pit, date)
        info = pit_cache[date].get(str(trade.symbol), {})
        row = trade._asdict()
        row["pit_bucket"] = info.get("bucket", "unknown")
        row["pit_bucket_label"] = BUCKET_LABELS.get(row["pit_bucket"], row["pit_bucket"])
        row["pit_report_date"] = info.get("report_date")
        row["pit_notice_date"] = info.get("notice_date")
        row["pit_revenue_yoy"] = info.get("revenue_yoy")
        row["pit_net_profit_yoy"] = info.get("net_profit_yoy")
        row["pit_roe_annualized"] = info.get("roe_annualized")
        row["pit_gross_margin"] = info.get("gross_margin")
        row["pit_ocf_to_profit"] = info.get("ocf_to_profit")
        phase = "P1" if date < "2025-07-01" else "P2" if date < "2026-01-01" else "P3"
        row["phase"] = phase
        trade_pit_rows.append(row)
    trade_pit = pd.DataFrame(trade_pit_rows)
    trade_pit.to_csv(reports_dir / "reference_adjustment_trades.csv", index=False, encoding="utf-8-sig")

    # Lifecycle lookup for cases and output.
    portfolios_out: list[dict[str, Any]] = []
    lifecycle_rows: list[dict[str, Any]] = []
    for p in ref_analysis["portfolios"]:
        code = p["code"]
        name_map: dict[str, str] = {str(h["symbol"]).zfill(6): str(h.get("name") or h["symbol"]) for h in snaps_by_code[code].get("holdings", [])}
        for ev in rebal_by_code[code]["events"]:
            for h in ev.get("rebalancing_histories") or []:
                name_map[str(h["stock_symbol"])[2:].zfill(6)] = str(h.get("stock_name") or "")
        tr = trade_pit[trade_pit["portfolio_code"] == code].copy()
        recon = _reconstruct(rebal_by_code[code]["events"], pit, snaps_by_code[code], tr, as_of=as_of)
        monthly = recon["monthly"]
        # PIT bucket flows for meaningful trades.
        bucket_flow: list[dict[str, Any]] = []
        for bucket in ("gq", "growth_only", "quality_only", "neither"):
            sub = tr[tr["pit_bucket"] == bucket]
            adds = sub[sub["delta_pp"] > 0]
            trims = sub[sub["delta_pp"] < 0]
            bucket_flow.append(
                {
                    "bucket": bucket,
                    "label": BUCKET_LABELS[bucket],
                    "n": int(len(sub)),
                    "adds_n": int(len(adds)),
                    "trims_n": int(len(trims)),
                    "add_weight_pp": round(float(adds["delta_pp"].sum()), 2),
                    "trim_weight_pp": round(float(trims["delta_pp"].sum()), 2),
                    "net_weight_pp": round(float(sub["delta_pp"].sum()), 2),
                    "adds_mean_excess_20_pct": round(float(adds["excess_20"].dropna().mean() * 100.0), 2) if adds["excess_20"].notna().any() else None,
                    "adds_mean_excess_60_pct": round(float(adds["excess_60"].dropna().mean() * 100.0), 2) if adds["excess_60"].notna().any() else None,
                    "trims_mean_excess_20_pct": round(float(trims["excess_20"].dropna().mean() * 100.0), 2) if trims["excess_20"].notna().any() else None,
                    "trims_mean_excess_60_pct": round(float(trims["excess_60"].dropna().mean() * 100.0), 2) if trims["excess_60"].notna().any() else None,
                }
            )
        add_total = float(tr[tr["delta_pp"] > 0]["delta_pp"].sum()) if len(tr) else 0.0
        trim_total = float(tr[tr["delta_pp"] < 0]["delta_pp"].sum()) if len(tr) else 0.0
        add_gq = float(tr[(tr["delta_pp"] > 0) & (tr["pit_bucket"] == "gq")]["delta_pp"].sum()) if len(tr) else 0.0
        trim_gq = float(tr[(tr["delta_pp"] < 0) & (tr["pit_bucket"] == "gq")]["delta_pp"].sum()) if len(tr) else 0.0
        add_growth_positive = float(tr[(tr["delta_pp"] > 0) & tr["pit_bucket"].isin(["gq", "growth_only"])]["delta_pp"].sum()) if len(tr) else 0.0
        trim_neither = float(tr[(tr["delta_pp"] < 0) & (tr["pit_bucket"] == "neither")]["delta_pp"].sum()) if len(tr) else 0.0
        # Phase stats.
        phases: list[dict[str, Any]] = []
        snaps = recon["snapshots"]
        for key, label, start, end in PHASES:
            ps = [s for s in snaps if start <= s["date"] <= end]
            pt = tr[(tr["date"] >= start) & (tr["date"] <= end)]
            if not ps and pt.empty:
                continue
            first = ps[0] if ps else None
            last = ps[-1] if ps else None
            adds = pt[pt["delta_pp"] > 0]
            trims = pt[pt["delta_pp"] < 0]
            phases.append(
                {
                    "key": key,
                    "label": label,
                    "start": start,
                    "end": end,
                    "first_event_date": first["date"] if first else None,
                    "last_event_date": last["date"] if last else None,
                    "events": len(ps),
                    "meaningful_trades": int(len(pt)),
                    "adds_n": int(len(adds)),
                    "trims_n": int(len(trims)),
                    "add_weight_pp": round(float(adds["delta_pp"].sum()), 2),
                    "trim_weight_pp": round(float(trims["delta_pp"].sum()), 2),
                    "adds_to_gq_weight_pp": round(float(adds[adds["pit_bucket"] == "gq"]["delta_pp"].sum()), 2) if len(adds) else 0.0,
                    "one_way_turnover_pp": round(float(pt["delta_pp"].abs().sum() / 2.0), 2) if len(pt) else 0.0,
                    "gq_weight_start_pct": first["bucket_pct"].get("gq") if first else None,
                    "gq_weight_end_pct": last["bucket_pct"].get("gq") if last else None,
                    "neither_weight_end_pct": last["bucket_pct"].get("neither") if last else None,
                    "adds_mean_excess_20_pct": round(float(adds["excess_20"].dropna().mean() * 100.0), 2) if adds["excess_20"].notna().any() else None,
                    "trims_mean_excess_20_pct": round(float(trims["excess_20"].dropna().mean() * 100.0), 2) if trims["excess_20"].notna().any() else None,
                    "top_adds": [
                        {"date": r.date, "name": r.name, "delta_pp": round(float(r.delta_pp), 2), "bucket": BUCKET_LABELS.get(r.pit_bucket, r.pit_bucket)}
                        for r in adds.sort_values("delta_pp", ascending=False).head(4).itertuples()
                    ],
                }
            )
        # Monthly weight history long table and bucket series.
        weight_rows: list[dict[str, Any]] = []
        for s in snaps:
            date = s["date"]
            snap = _snapshot_map(pit, date)
            for sym, wt in s["weights"].items():
                info = snap.get(sym, {})
                weight_rows.append(
                    {
                        "date": date,
                        "month": date[:7],
                        "portfolio": p["name"],
                        "portfolio_code": code,
                        "symbol": sym,
                        "name": name_map.get(sym, sym),
                        "target_weight_pct_raw": round(wt, 3),
                        "pit_bucket": _bucket_short(info),
                        "pit_report_date": info.get("report_date"),
                        **{k: info.get(k) for k in ("revenue_yoy", "net_profit_yoy", "roe_annualized", "gross_margin", "ocf_to_profit")},
                    }
                )
        # normalize weight per snapshot by total stocks + cash (cash from bucket_pct cash%).
        wdf = pd.DataFrame(weight_rows)
        if not wdf.empty:
            def _norm(row: pd.Series) -> float:
                s = next((x for x in snaps if x["date"] == row["date"]), None)
                if not s:
                    return row["target_weight_pct_raw"]
                cash_share = s["cash_pct"] / 100.0
                total_stock = sum(s["weights"].values())
                total = total_stock / max(1.0 - cash_share, 1e-9) if cash_share < 1 else total_stock
                return round(row["target_weight_pct_raw"] / total * 100.0, 2) if total else 0.0
            wdf["target_weight_pct"] = wdf.apply(_norm, axis=1)
        # lifecycle
        life = recon["lifecycle"]
        for row in life:
            lifecycle_rows.append(
                {
                    "portfolio": p["name"],
                    "portfolio_code": code,
                    "symbol": row["symbol"],
                    "name": row.get("name", row["symbol"]),
                    "first_date": row.get("first_date"),
                    "last_date": row.get("last_date"),
                    "exit_date": row.get("exit_date"),
                    "span_days": row.get("span_days"),
                    "currently_held": row.get("currently_held"),
                    "actual_weight_pct": row.get("actual_weight_pct"),
                    "max_weight_pct": round(float(row.get("max_weight_pct") or 0.0), 2),
                    "entry_bucket": row.get("entry_bucket"),
                    "current_bucket": row.get("current_bucket"),
                    "bucket_path": "→".join(BUCKET_LABELS.get(x, x) for x in row.get("path", [])),
                    "meaningful_trades": row.get("meaningful_trades"),
                    "add_weight_pp": row.get("add_weight_pp"),
                    "trim_weight_pp": row.get("trim_weight_pp"),
                }
            )
        # Case studies for this portfolio.
        for cs in case_codes:
            current_hold = next((h for h in snaps_by_code[code].get("holdings", []) if h["symbol"] == cs), None)
            ct = tr[tr["symbol"] == cs]
            if current_hold is None and ct.empty:
                continue
            rows = pit[pit["symbol"] == cs].sort_values("REPORTDATE")
            quarterly = [
                {
                    "report_date": r.REPORTDATE,
                    "notice_date": r.NOTICE_DATE,
                    "revenue_yoy": _r(r.YSTZ),
                    "net_profit_yoy": _r(r.SJLTZ),
                    "roe_annualized": _r(r.roe_annualized),
                    "gross_margin": _r(r.XSMLL),
                    "ocf_to_profit": _r(r.ocf_to_profit),
                    "bucket": str(r.bucket),
                }
                for r in rows.itertuples(index=False)
            ]
            if current_hold is None and ct.empty:
                continue
            case_studies.append(
                {
                    "portfolio": p["name"],
                    "symbol": cs,
                    "name": name_map.get(cs, cs),
                    "currently_held": current_hold is not None,
                    "actual_weight_pct": float(current_hold["weight"]) if current_hold else 0.0,
                    "current_bucket": _bucket_short(_snapshot_map(pit, as_of).get(cs)),
                    "quarterly": quarterly,
                    "trades": [
                        {
                            "date": r.date,
                            "delta_pp": _r(r.delta_pp),
                            "pit_bucket": r.pit_bucket,
                            "effective_date": r.effective_date,
                            "prior20_pct": _r(r.prior20 * 100.0) if pd.notna(r.prior20) else None,
                            "excess_20_pct": _r(r.excess_20 * 100.0) if pd.notna(r.excess_20) else None,
                            "excess_60_pct": _r(r.excess_60 * 100.0) if pd.notna(r.excess_60) else None,
                        }
                        for r in ct.sort_values("date").itertuples()
                    ],
                }
            )
        portfolios_out.append(
            {
                "name": p["name"],
                "code": code,
                "events_success": recon["events_success"],
                "pit_bucket_flow": bucket_flow,
                "alignment": {
                    "meaningful_trades": int(len(tr)),
                    "adds_total_weight_pp": round(add_total, 2),
                    "adds_to_gq_weight_pp": round(add_gq, 2),
                    "adds_to_gq_share_pct": round(add_gq / add_total * 100.0, 1) if add_total > 0 else None,
                    "adds_to_growth_positive_weight_pp": round(add_growth_positive, 2),
                    "adds_to_growth_positive_share_pct": round(add_growth_positive / add_total * 100.0, 1) if add_total > 0 else None,
                    "trims_total_weight_pp": round(trim_total, 2),
                    "trims_from_gq_weight_pp": round(trim_gq, 2),
                    "trims_from_neither_weight_pp": round(trim_neither, 2),
                },
                "phases": phases,
                "monthly_bucket_weights": monthly,
                "weight_history": wdf.to_dict("records") if not wdf.empty else [],
                "lifecycle": life,
                "case_studies": [c for c in case_studies if c["portfolio"] == p["name"]],
                "current_bucket_at_as_of": {
                    k: round(v, 2) for k, v in next((s["bucket_pct"] for s in reversed(snaps) if s["date"] <= as_of), {}).items()
                },
            }
        )
    # Monthly weight long history across both portfolios for CSV.
    all_weight_rows = [row for p in portfolios_out for row in p.pop("weight_history", [])]
    pd.DataFrame(all_weight_rows).to_csv(reports_dir / "reference_weight_history.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(lifecycle_rows).to_csv(reports_dir / "reference_lifecycle.csv", index=False, encoding="utf-8-sig")

    p_by_name = {p["name"]: p for p in portfolios_out}
    gc = p_by_name.get("高成长价值先锋", {})
    xz = p_by_name.get("新质策略先锋", {})
    ga = gc.get("alignment", {})
    xa = xz.get("alignment", {})
    gph = {x["key"]: x for x in gc.get("phases", [])}
    xph = {x["key"]: x for x in xz.get("phases", [])}
    systematic_findings = [
        {
            "topic": "调仓方向总体对齐高增长高质量，但不是纯GQ策略",
            "evidence": (
                f"高成长价值先锋：有意义的加仓权重 {ga.get('adds_total_weight_pp')}pp 中，"
                f"{ga.get('adds_to_gq_share_pct')}% 流向PIT-GQ、{ga.get('adds_to_growth_positive_share_pct')}% 流向增长为正的股票；"
                f"减仓权重 {abs(float(ga.get('trims_total_weight_pp') or 0)):.1f}pp 中，双项待验证(neither)占 "
                f"{abs(float(ga.get('trims_from_neither_weight_pp') or 0)):.1f}pp。"
                f"新质策略先锋：加仓 GQ占比 {xa.get('adds_to_gq_share_pct')}%、增长为正占比 {xa.get('adds_to_growth_positive_share_pct')}%；"
                f"neither减仓 {abs(float(xa.get('trims_from_neither_weight_pp') or 0)):.1f}pp。"
            ),
        },
        {
            "topic": "GQ权重：高成长由建仓期高位回落，新质先升后降、年末回升",
            "evidence": (
                f"高成长：P1 {gph.get('P1',{}).get('gq_weight_start_pct')}%→{gph.get('P1',{}).get('gq_weight_end_pct')}%，"
                f"P2 {gph.get('P2',{}).get('gq_weight_start_pct')}%→{gph.get('P2',{}).get('gq_weight_end_pct')}%，"
                f"P3 {gph.get('P3',{}).get('gq_weight_start_pct')}%→{gph.get('P3',{}).get('gq_weight_end_pct')}%；"
                f"新质：P1 {xph.get('P1',{}).get('gq_weight_start_pct')}%→{xph.get('P1',{}).get('gq_weight_end_pct')}%，"
                f"P2 {xph.get('P2',{}).get('gq_weight_start_pct')}%→{xph.get('P2',{}).get('gq_weight_end_pct')}%，"
                f"P3 {xph.get('P3',{}).get('gq_weight_start_pct')}%→{xph.get('P3',{}).get('gq_weight_end_pct')}%。"
                "权重为按公开目标权重重构的近似值（不是实际逐日漂移后权重）。"
            ),
        },
        {
            "topic": "调仓节奏：高成长大部分有意义动作集中在2026年回撤阶段",
            "evidence": (
                f"高成长：P1/P2/P3 有意义调仓 {gph.get('P1',{}).get('meaningful_trades')}/{gph.get('P2',{}).get('meaningful_trades')}/{gph.get('P3',{}).get('meaningful_trades')} 笔，"
                f"单边换手 {gph.get('P1',{}).get('one_way_turnover_pp')}/{gph.get('P2',{}).get('one_way_turnover_pp')}/{gph.get('P3',{}).get('one_way_turnover_pp')}pp；"
                f"新质：{xph.get('P1',{}).get('meaningful_trades')}/{xph.get('P2',{}).get('meaningful_trades')}/{xph.get('P3',{}).get('meaningful_trades')} 笔，"
                f"换手 {xph.get('P1',{}).get('one_way_turnover_pp')}/{xph.get('P2',{}).get('one_way_turnover_pp')}/{xph.get('P3',{}).get('one_way_turnover_pp')}pp。"
                "高成长P3调仓更密、单边换手58pp；从结果看该阶段组合近3月跑输沪深300约16.7pp。"
            ),
        },
        {
            "topic": "沃尔核材：加仓时点为GQ，但2026Q1财报降级后权重仍高达22.63%",
            "evidence": (
                "PIT：2024Q3–2025年报均为高增长高质量（2025年报：营收+22.0%、净利+35.0%、ROE年化19.05%）；"
                "2026Q1（公告2026-04-24）营收+15.5%、净利−7.6%、ROE年化10.4% → 双项待验证，之后2026Q2/Q3仍为neither。"
                "历史有意义加仓（2025-03、2025-09、2025-11、2026-01、2026-03）当时均为PIT-GQ；"
                "降级后无≥1pp意义加仓，但2026-12-15仍小幅加至23%，当前实际22.63%。=> 需要“财报降级→复核/减仓”的明确触发器。"
            ),
        },
        {
            "topic": "大额加仓并不保证超额：2026年多笔加仓随后60日跑输",
            "evidence": (
                "高成长：2026-04-29 华鲁恒升 +4.0pp（PIT neither）后60日超额约−25.0%；2026-05-11 胜宏科技 +3.0pp（GQ）后60日约−39.6%；"
                "2026-05-11 长飞光纤 +4.0pp（growth_only）后20日约+14.8%但60日约−22.0%。"
                "2026-01-29 沃尔核材 +6.12pp（GQ）后60日约−16.4%。"
            ),
        },
        {
            "topic": "核心理由：长期持有少数GQ龙头，但是买点与降级纪律比选股更难",
            "evidence": (
                "高成长：43只曾持有股票中22只当前仍在；11只建仓期股票仍持有（如中际旭创645天、沪电股份649天、天孚通信648天，路径均为GQ）；"
                "最长持有沃尔核材670天（GQ→neither）。"
                "新质：53只曾持有中18只当前仍在；但建仓期换手极高（P1有意义调仓80笔、单边换手229.3pp）。"
            ),
        },
    ]
    payload = {
        "meta": {
            "title": "历史调仓系统分析 · 点时点（PIT）高增长高质量对照",
            "subtitle": "用公告日之前的最近一期财报，复盘两个参考组合的历史调仓是否沿着高增长高质量方向调整",
            "as_of": as_of,
            "generated_at": now_iso(),
            "method": "点时点（PIT）财报：只用信号日前已公告的最近一期报告；高增长=营收同比≥15%且净利同比≥20%；高质量=ROE年化≥15%且毛利率≥20%；OCF/利润<0.6单列观察。",
            "disclaimer": "描述性复盘；样本短且重叠、buckets 事后定义（但已尽力使用点时点财报），不构成因果或投资建议。",
        },
        "user_logic": ref_analysis["user_logic"],
        "pit_method": {
            "thresholds": ref_analysis["user_logic"]["thresholds"],
            "note": "历史季度 ROE=WEIGHTAVG_ROE×4/季度序号（Q1×4, Q2×2, Q3×4/3, Q4×1）；同比字段为报告期累计同比；公告日严格早于信号日。",
            "buckets": BUCKET_LABELS,
            "phase_definition": [{"key": k, "label": l, "start": s, "end": e} for k, l, s, e in PHASES],
        },
        "portfolios": portfolios_out,
        "case_studies": case_studies,
        "systematic_findings": systematic_findings,
    }
    payload = to_native(payload)
    write_json(reports_dir / "reference_adjustment_analysis.json", payload)
    return payload


def print_adjustment_summary(payload: dict[str, Any]) -> None:
    print("=" * 78)
    print(payload["meta"]["title"])
    print("=" * 78)
    for p in payload["portfolios"]:
        a = p["alignment"]
        print(f"{p['name']}：有意义调仓 {a['meaningful_trades']} 笔；加仓总权重 {a['adds_total_weight_pp']:.1f}pp，其中 GQ {a['adds_to_gq_share_pct']}%、增长正 {a['adds_to_growth_positive_share_pct']}%；减仓中 neither {a['trims_from_neither_weight_pp']:.1f}pp")
        for ph in p["phases"]:
            print(f"  {ph['key']} {ph['label']}: GQ {ph['gq_weight_start_pct']}→{ph['gq_weight_end_pct']}% ; 调仓 {ph['meaningful_trades']} ; 单边换手 {ph['one_way_turnover_pp']}pp")
    print("=" * 78)
