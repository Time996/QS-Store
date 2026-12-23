from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from jinja2 import Environment, FileSystemLoader

from .config import load_settings
from .db import connect, init_db
from .utils import now_iso, to_native, write_json


def load_reference_config(root: str | Path | None = None) -> dict[str, Any]:
    settings = load_settings(root)
    path = settings["paths"].root / "config" / "reference_portfolio.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _pct_rank(series: pd.Series, *, higher_is_better: bool = True) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    valid = numeric.notna()
    out = pd.Series(np.nan, index=series.index, dtype=float)
    if valid.sum() == 0:
        return out
    pct = numeric[valid].rank(method="average", pct=True) * 100.0
    if not higher_is_better:
        pct = 100.0 - pct
    out.loc[valid] = pct
    return out


def _mean_available(columns: list[pd.Series]) -> pd.Series:
    frame = pd.concat(columns, axis=1)
    return frame.mean(axis=1, skipna=True)


def _event_datetime(event: dict[str, Any]) -> datetime:
    stamp = event.get("updated_at") or event.get("created_at")
    return datetime.fromtimestamp(float(stamp) / 1000.0)


def _fmt_dt(event: dict[str, Any]) -> str:
    return _event_datetime(event).strftime("%Y-%m-%d %H:%M:%S")


def _window_return(series: pd.Series, position: int, horizon: int) -> float | None:
    target = position + horizon
    if target >= len(series):
        return None
    start = series.iloc[position]
    end = series.iloc[target]
    if not np.isfinite(start) or not np.isfinite(end) or start <= 0:
        return None
    return float(end / start - 1.0)


def _price_metrics(prices: pd.DataFrame, symbol: str) -> dict[str, Any]:
    frame = prices[prices["symbol"] == symbol].sort_values("date")
    if frame.empty:
        return {}
    close = pd.to_numeric(frame["close_adj"], errors="coerce").astype(float)
    raw = pd.to_numeric(frame["close_raw"], errors="coerce").astype(float)
    n = len(close)
    last = close.iloc[-1]
    ret = close.pct_change(fill_method=None)
    out: dict[str, Any] = {
        "last_date": str(frame["date"].iloc[-1]),
        "last_close": float(raw.iloc[-1]) if np.isfinite(raw.iloc[-1]) else None,
        "ret_20": float(close.iloc[-1] / close.iloc[-21] - 1.0) if n > 20 else None,
        "ret_60": float(close.iloc[-1] / close.iloc[-61] - 1.0) if n > 60 else None,
        "ma20_gap": float(last / close.tail(20).mean() - 1.0) if n >= 20 else None,
        "ma60_gap": float(last / close.tail(60).mean() - 1.0) if n >= 60 else None,
        "vol_60": float(ret.tail(60).std(ddof=1) * math.sqrt(252)) if n >= 61 else None,
    }
    window = close.tail(120)
    if len(window) >= 20:
        peaks = window.cummax()
        out["drawdown_120"] = float((window / peaks - 1.0).min())
    else:
        out["drawdown_120"] = None
    return out


def _aggregate_user_trades(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate intraday add/trim sequences by (execution date, symbol)."""
    user_success = [
        e for e in events
        if e.get("category") == "user_rebalancing" and e.get("status") == "success"
    ]
    initial_dates = {
        _event_datetime(e).strftime("%Y-%m-%d")
        for e in user_success
        if e.get("prev_bebalancing_id") is None
    }
    raw: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for event in user_success:
        dt = _event_datetime(event)
        for h in event.get("rebalancing_histories") or []:
            raw[(dt.strftime("%Y-%m-%d"), str(h["stock_symbol"])[2:].zfill(6), str(h["stock_name"]))].append(
                {"dt": dt, "h": h}
            )
    trades: list[dict[str, Any]] = []
    for (date, symbol, name), items in raw.items():
        items.sort(key=lambda x: x["dt"])
        first = items[0]["h"]
        prev = first.get("prev_weight_adjusted")
        if prev is None:
            prev = first.get("prev_weight")
        prev = float(prev) if prev is not None else 0.0
        target = float(items[-1]["h"].get("target_weight") or 0.0)
        trades.append(
            {
                "date": date,
                "symbol": symbol,
                "name": name,
                "prev_weight": round(prev, 4),
                "target_weight": round(target, 4),
                "delta_pp": round(target - prev, 4),
                "n_records": len(items),
                "is_initial": date in initial_dates,
            }
        )
    return sorted(trades, key=lambda x: (x["date"], x["symbol"]))


def analyze_rebalances(
    code: str,
    events: list[dict[str, Any]],
    prices: pd.DataFrame,
    benchmark: pd.Series,
    *,
    as_of: str,
) -> dict[str, Any]:
    """Descriptive analysis of disclosed rebalances; not causal performance attribution."""
    ordered = sorted(events, key=lambda e: float(e.get("updated_at") or e["created_at"]))
    user_events = [e for e in ordered if e.get("category") == "user_rebalancing"]
    sys_events = [e for e in ordered if e.get("category") == "sys_rebalancing"]
    user_success = [e for e in user_events if e.get("status") == "success"]
    trades = _aggregate_user_trades(ordered)
    meaningful = [t for t in trades if abs(t["delta_pp"]) >= 1.0 and not t["is_initial"]]
    adds = [t for t in meaningful if t["delta_pp"] > 0]
    trims = [t for t in meaningful if t["delta_pp"] < 0]
    one_way = float(sum(abs(t["delta_pp"]) for t in trades) / 2.0)

    # Forward/prior return evaluation for meaningful trades.
    price_wide = prices.pivot_table(index="date", columns="symbol", values="close_adj", aggfunc="last")
    price_wide.index = pd.to_datetime(price_wide.index)
    bench = benchmark.copy()
    bench.index = pd.to_datetime(bench.index)
    trade_rows: list[dict[str, Any]] = []
    for t in meaningful:
        symbol = t["symbol"]
        if symbol not in price_wide.columns:
            continue
        series = price_wide[symbol].dropna()
        if series.empty:
            continue
        dt = pd.Timestamp(t["date"])
        candidates = series.index[series.index >= dt]
        if len(candidates) == 0:
            continue
        first_date = candidates[0]
        if (first_date - dt).days > 7:
            continue
        pos = int(series.index.get_loc(first_date))
        if pos < 20:
            continue
        p0 = float(series.iloc[pos])
        row = dict(t)
        row["effective_date"] = first_date.strftime("%Y-%m-%d")
        row["prior20"] = float(p0 / series.iloc[pos - 20] - 1.0)
        b_dates = bench.index[bench.index >= first_date]
        b_start = b_dates[0] if len(b_dates) else None
        b_pos = int(bench.index.get_loc(b_start)) if b_start is not None else None
        for horizon in (5, 20, 60):
            fwd = _window_return(series, pos, horizon)
            row[f"fwd_{horizon}"] = fwd
            exc = None
            if (
                fwd is not None
                and b_pos is not None
                and b_pos + horizon < len(bench)
            ):
                b_ret = float(bench.iloc[b_pos + horizon] / bench.iloc[b_pos] - 1.0)
                exc = fwd - b_ret
            row[f"excess_{horizon}"] = exc
        trade_rows.append(row)

    trade_frame = pd.DataFrame(trade_rows)

    def _group_stats(group: pd.DataFrame, horizon: int) -> dict[str, Any]:
        fcol, ecol = f"fwd_{horizon}", f"excess_{horizon}"
        fwd = group[fcol].dropna() if fcol in group else pd.Series(dtype=float)
        exc = group[ecol].dropna() if ecol in group else pd.Series(dtype=float)
        return {
            "n": int(len(fwd)),
            "mean_fwd_pct": round(float(fwd.mean() * 100.0), 2) if len(fwd) else None,
            "mean_excess_pct": round(float(exc.mean() * 100.0), 2) if len(exc) else None,
            "median_excess_pct": round(float(exc.median() * 100.0), 2) if len(exc) else None,
            "hit_rate_excess_pct": round(float((exc > 0).mean() * 100.0), 1) if len(exc) else None,
        }

    forward: dict[str, Any] = {}
    for horizon in (5, 20, 60):
        if not trade_frame.empty:
            forward[str(horizon)] = {
                "add": _group_stats(trade_frame[trade_frame["delta_pp"] > 0], horizon),
                "trim": _group_stats(trade_frame[trade_frame["delta_pp"] < 0], horizon),
            }
        else:
            forward[str(horizon)] = {}

    monthly: list[dict[str, Any]] = []
    month_events = Counter(_event_datetime(e).strftime("%Y-%m") for e in ordered)
    month_user = Counter(_event_datetime(e).strftime("%Y-%m") for e in user_success)
    month_trades = Counter(t["date"][:7] for t in meaningful)
    month_turnover: dict[str, float] = defaultdict(float)
    for t in trades:
        month_turnover[t["date"][:7]] += abs(t["delta_pp"]) / 2.0
    for month in sorted(set(month_events) | set(month_user) | set(month_trades)):
        monthly.append(
            {
                "month": month,
                "events": int(month_events.get(month, 0)),
                "user_success_events": int(month_user.get(month, 0)),
                "meaningful_trades": int(month_trades.get(month, 0)),
                "one_way_pp": round(float(month_turnover.get(month, 0.0)), 1),
            }
        )

    top_active = Counter(t["name"] for t in meaningful)
    first_dt = _fmt_dt(ordered[0]) if ordered else None
    last_dt = _fmt_dt(ordered[-1]) if ordered else None
    status_counts = Counter(str(e.get("status")) for e in ordered)
    category_counts = Counter(str(e.get("category")) for e in ordered)

    prior_add = trade_frame[trade_frame["delta_pp"] > 0]["prior20"].dropna() if not trade_frame.empty else pd.Series(dtype=float)
    prior_trim = trade_frame[trade_frame["delta_pp"] < 0]["prior20"].dropna() if not trade_frame.empty else pd.Series(dtype=float)

    return {
        "code": code,
        "events_total": len(ordered),
        "events_category": dict(category_counts),
        "events_status": dict(status_counts),
        "user_events": len(user_events),
        "user_success_events": len(user_success),
        "sys_events": len(sys_events),
        "user_trade_dates": len({t["date"] for t in trades}),
        "first_event": first_dt,
        "last_event": last_dt,
        "distinct_symbols": len({t["symbol"] for t in trades}),
        "aggregate_trades": len(trades),
        "meaningful_trades": len(meaningful),
        "adds": len(adds),
        "trims": len(trims),
        "one_way_turnover_pp": round(one_way, 1),
        "avg_add_delta_pp": round(float(np.mean([t["delta_pp"] for t in adds])), 2) if adds else None,
        "avg_trim_delta_pp": round(float(np.mean([t["delta_pp"] for t in trims])), 2) if trims else None,
        "prior20_add_pct": round(float(prior_add.mean() * 100.0), 2) if len(prior_add) else None,
        "prior20_trim_pct": round(float(prior_trim.mean() * 100.0), 2) if len(prior_trim) else None,
        "top_active": [{"name": name, "count": count} for name, count in top_active.most_common(10)],
        "largest_adds": sorted(adds, key=lambda t: -t["delta_pp"])[:6],
        "largest_trims": sorted(trims, key=lambda t: t["delta_pp"])[:6],
        "forward": forward,
        "monthly": monthly,
        "trade_rows": trade_rows,
    }


def _safe_round(value: Any, digits: int = 2) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return round(number, digits) if math.isfinite(number) else None


def _next_threshold(current: float, levels: list[float]) -> float | None:
    for level in levels:
        if current < level - 1e-9:
            return float(level)
    return None


def _trigger_return(current_weight_pct: float, target_weight_pct: float) -> float | None:
    """Ceteris-paribus rise in one stock/sector needed to lift its weight to target."""
    w = current_weight_pct / 100.0
    target = target_weight_pct / 100.0
    if w <= 0 or target <= w:
        return None
    return (target - w) / (w * (1.0 - target))


def _fit_label(growth_pass: bool | None, quality_pass: bool | None) -> str:
    if growth_pass and quality_pass:
        return "高增长高质量"
    if growth_pass and quality_pass is False:
        return "高增长·质量待验证"
    if quality_pass and growth_pass is False:
        return "高质量·增长待验证"
    if growth_pass is False and quality_pass is False:
        return "双项待验证"
    return "数据待验证"


def build_reference_analysis(
    root: str | Path | None = None,
    *,
    as_of: str = "2026-12-21",
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    settings = load_settings(root)
    paths = settings["paths"]
    repo = paths.root
    cfg = load_reference_config(root)
    ref_dir = repo / "data" / "reference"
    prices = pd.read_csv(ref_dir / "ref_daily_prices.csv", dtype={"symbol": str})
    prices["symbol"] = prices["symbol"].str.zfill(6)
    prices = prices[prices["date"] <= as_of].copy()
    prices["date"] = pd.to_datetime(prices["date"])

    init_db(paths.db_path)
    conn = connect(paths.db_path)
    try:
        market = pd.read_sql_query("SELECT * FROM fm_market WHERE asset_type='stock'", conn)
        benchmark_df = pd.read_sql_query(
            "SELECT date, close FROM index_daily WHERE index_code='000300' AND date <= ? ORDER BY date",
            conn,
            params=(as_of,),
        )
    finally:
        conn.close()
    market["symbol"] = market["symbol"].astype(str).str.zfill(6)
    benchmark = benchmark_df.set_index("date")["close"].astype(float)
    benchmark.index = pd.to_datetime(benchmark.index)
    bench_series = benchmark.sort_index()

    # Cross-sectional scores across all A-shares with valid fundamentals.
    m = market.copy()
    for col in (
        "revenue_yoy", "net_profit_yoy", "roe_annualized", "gross_margin",
        "ocf_to_profit_ytd", "pe_ttm", "pb", "ps_ttm", "amount_cny", "total_market_cap",
    ):
        m[col] = pd.to_numeric(m.get(col), errors="coerce")
    m["growth_score"] = _mean_available(
        [_pct_rank(m["revenue_yoy"]), _pct_rank(m["net_profit_yoy"])]
    )
    m["quality_score"] = _mean_available(
        [_pct_rank(m["roe_annualized"]), _pct_rank(m["gross_margin"]), _pct_rank(m["ocf_to_profit_ytd"])]
    )
    m["value_score"] = _mean_available(
        [
            _pct_rank(m["pe_ttm"].where(m["pe_ttm"] > 0), higher_is_better=False),
            _pct_rank(m["pb"].where(m["pb"] > 0), higher_is_better=False),
            _pct_rank(m["ps_ttm"].where(m["ps_ttm"] > 0), higher_is_better=False),
        ]
    )
    m["growth_quality_score"] = m["growth_score"] * 0.5 + m["quality_score"] * 0.5
    m["gq_value_score"] = m["growth_score"] * 0.4 + m["quality_score"] * 0.4 + m["value_score"] * 0.2
    m["high_growth"] = (m["revenue_yoy"] >= float(cfg["growth"]["revenue_yoy_min"])) & (
        m["net_profit_yoy"] >= float(cfg["growth"]["net_profit_yoy_min"])
    )
    m["high_quality"] = (m["roe_annualized"] >= float(cfg["quality"]["roe_min"])) & (
        m["gross_margin"] >= float(cfg["quality"]["gross_margin_min"])
    )
    m["ocf_watch"] = m["ocf_to_profit_ytd"] < float(cfg["quality"]["ocf_to_profit_watch"])
    market_idx = m.set_index("symbol")
    fundamentals_cols = [
        "name", "industry", "stage", "deep_selected", "prescreen_score", "prescreen_rank",
        "revenue_yoy", "net_profit_yoy", "roe_annualized", "gross_margin", "ocf_to_profit_ytd",
        "pe_ttm", "pb", "ps_ttm", "total_market_cap", "amount_cny", "high_growth", "high_quality",
        "ocf_watch", "growth_score", "quality_score", "value_score", "growth_quality_score",
        "gq_value_score",
    ]
    m["in_reference"] = False

    portfolio_results: list[dict[str, Any]] = []
    all_holdings: list[dict[str, Any]] = []
    all_trade_rows: list[dict[str, Any]] = []
    history_summaries: list[dict[str, Any]] = []
    for pcfg in cfg["portfolios"]:
        snap = json.loads((ref_dir / pcfg["snapshot_file"]).read_text(encoding="utf-8"))
        hist = json.loads((ref_dir / pcfg["rebalances_file"]).read_text(encoding="utf-8"))
        code = pcfg["code"]
        hist_summary = analyze_rebalances(code, hist["events"], prices, bench_series, as_of=as_of)
        hist_summary["name"] = pcfg["name"]
        history_summaries.append(hist_summary)
        for tr in hist_summary["trade_rows"]:
            all_trade_rows.append({"portfolio": pcfg["name"], "portfolio_code": code, **tr})

        allocation = {item["sector"]: float(item["weight"]) for item in snap["allocation"]}
        sector_weights = {k: v for k, v in allocation.items() if k != "现金"}
        cash_weight = float(allocation.get("现金", 0.0))
        holdings = []
        for h in snap["holdings"]:
            symbol = str(h["symbol"]).zfill(6)
            base = market_idx.loc[symbol] if symbol in market_idx.index else pd.Series(dtype=object)
            fund = {k: (base.get(k) if k in base else None) for k in fundamentals_cols}
            pm = _price_metrics(prices, symbol)
            growth_pass = bool(fund.get("high_growth")) if pd.notna(fund.get("high_growth")) else None
            quality_pass = bool(fund.get("high_quality")) if pd.notna(fund.get("high_quality")) else None
            ocf = _safe_round(fund.get("ocf_to_profit_ytd"), 2)
            flags: list[str] = []
            if growth_pass is False:
                flags.append("未达高增长门槛")
            if quality_pass is False:
                flags.append("未达高质量门槛")
            if ocf is not None and ocf < float(cfg["quality"]["ocf_to_profit_watch"]):
                flags.append("经营现金流/利润偏低")
            pe = _safe_round(fund.get("pe_ttm"), 1)
            if pe is not None and pe > 60:
                flags.append("PE_TTM>60")
            dd = pm.get("drawdown_120")
            if dd is not None and dd <= -0.20:
                flags.append("120日回撤>20%")
            ret20 = pm.get("ret_20")
            if ret20 is not None and ret20 <= -0.15:
                flags.append("近20日跌幅>15%")

            weight = float(h["weight"])
            single_next = _next_threshold(weight, [float(x) for x in cfg["decision"]["single_weight_thresholds"]])
            sector_weight = float(sector_weights.get(h["industry"], 0.0))
            sector_next = _next_threshold(sector_weight, [float(x) for x in cfg["decision"]["sector_weight_thresholds"]])
            single_up = _trigger_return(weight, single_next) if single_next is not None else None
            sector_up = _trigger_return(sector_weight, sector_next) if sector_next is not None else None
            rec = {
                "portfolio": pcfg["name"],
                "portfolio_code": code,
                "symbol": symbol,
                "name": h["name"],
                "industry": h.get("industry") or fund.get("industry") or "",
                "weight": weight,
                "price": h.get("price"),
                "change_pct": h.get("change_pct"),
                "avg_amount_20d": _safe_round(
                    pd.to_numeric(prices[prices["symbol"] == symbol]["amount"], errors="coerce").tail(20).mean(), 0
                ),
                **{k: _safe_round(fund.get(k), 2) for k in ["revenue_yoy", "net_profit_yoy", "roe_annualized", "gross_margin", "ocf_to_profit_ytd", "pe_ttm", "pb", "ps_ttm"]},
                "growth_score": _safe_round(fund.get("growth_score"), 1),
                "quality_score": _safe_round(fund.get("quality_score"), 1),
                "value_score": _safe_round(fund.get("value_score"), 1),
                "growth_quality_score": _safe_round(fund.get("growth_quality_score"), 1),
                "gq_value_score": _safe_round(fund.get("gq_value_score"), 1),
                "growth_pass": growth_pass,
                "quality_pass": quality_pass,
                "ocf_watch": bool(fund.get("ocf_watch")) if pd.notna(fund.get("ocf_watch")) else None,
                "fit_label": _fit_label(growth_pass, quality_pass),
                "core_logic_fit": bool(growth_pass and quality_pass),
                "flags": flags,
                "stage": str(fund.get("stage") or ""),
                "deep_selected": bool(fund.get("deep_selected") or 0),
                "fullmarket_prescreen_rank": int(fund["prescreen_rank"]) if pd.notna(fund.get("prescreen_rank")) else None,
                **{k: _safe_round(v, 4) for k, v in pm.items() if k not in {"last_date", "last_close"}},
                "last_price_date": pm.get("last_date"),
                "single_weight_trigger_pct": single_next,
                "single_price_trigger": round(float(h["price"]) * (1.0 + single_up), 2) if single_up is not None and h.get("price") is not None else None,
                "single_trigger_upside_pct": round(single_up * 100.0, 1) if single_up is not None else None,
                "sector_weight_trigger_pct": sector_next,
                "sector_trigger_upside_pct": round(sector_up * 100.0, 1) if sector_up is not None else None,
            }
            holdings.append(rec)
            all_holdings.append(rec)
            m.loc[m["symbol"] == symbol, "in_reference"] = True

        holdings.sort(key=lambda x: -x["weight"])
        stock_weights = [h["weight"] for h in holdings]
        total_stock_w = sum(stock_weights)
        hhi = sum((w / total_stock_w) ** 2 for w in stock_weights) if total_stock_w else None
        top5 = round(sum(h["weight"] for h in holdings[:5]), 2)
        pass_weight = round(sum(h["weight"] for h in holdings if h["core_logic_fit"]), 2)
        fail_weight = round(sum(h["weight"] for h in holdings if not h["core_logic_fit"]), 2)
        top_sectors = sorted(sector_weights.items(), key=lambda x: -x[1])[:3]
        hit_ratio = {"high_growth_quality_count": sum(1 for h in holdings if h["core_logic_fit"]), "n": len(holdings)}
        portfolio_metrics = snap.get("portfolio", {})
        psummary = {
            "name": pcfg["name"],
            "code": code,
            "url": pcfg["url"],
            "snapshot": portfolio_metrics,
            "fetched_at": snap.get("fetched_at"),
            "as_of": snap.get("as_of"),
            "n_holdings": len(holdings),
            "cash_weight": cash_weight,
            "hhi": round(float(hhi), 4) if hhi is not None else None,
            "top5_weight": top5,
            "top3_sectors": [{"sector": s, "weight": w} for s, w in top_sectors],
            "sector_weights": [{"sector": s, "weight": w} for s, w in sorted(sector_weights.items(), key=lambda x: -x[1])],
            "core_logic": hit_ratio,
            "core_logic_weight_pct": pass_weight,
            "fail_logic_weight_pct": fail_weight,
            "weighted_growth_score": round(float(np.average([h["growth_score"] for h in holdings if h["growth_score"] is not None], weights=[h["weight"] for h in holdings if h["growth_score"] is not None])), 1) if holdings else None,
            "weighted_quality_score": round(float(np.average([h["quality_score"] for h in holdings if h["quality_score"] is not None], weights=[h["weight"] for h in holdings if h["quality_score"] is not None])), 1) if holdings else None,
            "weighted_roe": round(float(np.average([h["roe_annualized"] for h in holdings if h["roe_annualized"] is not None], weights=[h["weight"] for h in holdings if h["roe_annualized"] is not None])), 2) if holdings else None,
            "weighted_revenue_yoy": round(float(np.average([h["revenue_yoy"] for h in holdings if h["revenue_yoy"] is not None], weights=[h["weight"] for h in holdings if h["revenue_yoy"] is not None])), 2) if holdings else None,
            "weighted_net_profit_yoy": round(float(np.average([h["net_profit_yoy"] for h in holdings if h["net_profit_yoy"] is not None], weights=[h["weight"] for h in holdings if h["net_profit_yoy"] is not None])), 2) if holdings else None,
            "risk_flags": [],
            "holdings": holdings,
        }
        if pcfg["name"] == "高成长价值先锋":
            psummary["reference_note"] = "更偏向高成长+价值：高集中度、以持有为主、少量日内/见顶调整。"
        else:
            psummary["reference_note"] = "更偏向新质主题轮动：早期换手高，当前电子/有色/通信集中，有色比例较高。"
        # Risk flags are descriptive observables, not instructions.
        rf = psummary["risk_flags"]
        if psummary["top3_sectors"]:
            top3_weight = round(sum(x["weight"] for x in psummary["top3_sectors"]), 2)
            if top3_weight >= 60:
                rf.append(f"前三大行业合计 {top3_weight:.1f}%：行业集中度高")
        if holdings and holdings[0]["weight"] >= 15:
            rf.append(f"第一大持仓 {holdings[0]['name']} {holdings[0]['weight']:.2f}%：单一持仓高度集中")
        if psummary["fail_logic_weight_pct"] >= 20:
            rf.append(f"按当前高增长高质量门槛，未同时达标仓位 {psummary['fail_logic_weight_pct']:.1f}%")
        three_m = _safe_round(portfolio_metrics.get("recent_3m_return_pct"), 2)
        bm3 = _safe_round(portfolio_metrics.get("recent_3m_benchmark_pct"), 2)
        if three_m is not None and bm3 is not None and three_m - bm3 <= -10:
            rf.append(f"近3个月 {three_m:.2f}% vs 沪深300 {bm3:.2f}%：跑输 {abs(three_m - bm3):.2f}pp")
        portfolio_results.append(psummary)

    # High-growth/high-quality candidate pool across all A-shares (fundamental snapshot).
    hcfg = cfg["high_growth_quality"]
    cond = (
        (m["is_st"] == 0)
        & (m["amount_cny"] >= float(hcfg["min_amount_cny"]))
        & (m["pe_ttm"] > 0)
        & (m["high_growth"])
        & (m["high_quality"])
    )
    candidates = m[cond].copy()
    candidates = candidates.sort_values(
        ["growth_quality_score", "gq_value_score", "amount_cny"], ascending=False
    )
    # Avoid too many names from one industry in the compact shortlist.
    shortlist: list[dict[str, Any]] = []
    per_industry: Counter = Counter()
    for _, row in candidates.iterrows():
        if per_industry[str(row["industry"])] >= 3:
            continue
        shortlist.append(
            {
                "symbol": str(row["symbol"]),
                "name": str(row["name"]),
                "industry": str(row["industry"]),
                "revenue_yoy": _safe_round(row["revenue_yoy"], 2),
                "net_profit_yoy": _safe_round(row["net_profit_yoy"], 2),
                "roe_annualized": _safe_round(row["roe_annualized"], 2),
                "gross_margin": _safe_round(row["gross_margin"], 2),
                "ocf_to_profit_ytd": _safe_round(row["ocf_to_profit_ytd"], 2),
                "pe_ttm": _safe_round(row["pe_ttm"], 2),
                "pb": _safe_round(row["pb"], 2),
                "total_market_cap": _safe_round(row["total_market_cap"], 0),
                "amount_cny": _safe_round(row["amount_cny"], 0),
                "growth_score": _safe_round(row["growth_score"], 1),
                "quality_score": _safe_round(row["quality_score"], 1),
                "value_score": _safe_round(row["value_score"], 1),
                "growth_quality_score": _safe_round(row["growth_quality_score"], 1),
                "gq_value_score": _safe_round(row["gq_value_score"], 1),
                "ocf_watch": bool(row["ocf_watch"]),
                "in_reference": bool(row["in_reference"]),
                "deep_selected": bool(row["deep_selected"]),
                "stage": str(row["stage"]),
            }
        )
        per_industry[str(row["industry"])] += 1
        if len(shortlist) >= int(hcfg.get("candidate_limit", 30)):
            break

    # Hist summaries should not ship all trade rows twice; keep separate CSV.
    history_clean: list[dict[str, Any]] = []
    for h in history_summaries:
        clean = {k: v for k, v in h.items() if k != "trade_rows"}
        history_clean.append(clean)

    payload = {
        "meta": {
            "title": "参考组合 · 调仓逻辑与高增长高质量决策台",
            "subtitle": "雪球 一舟轻渡_ 的两个公开组合 × 用户核心逻辑（高增长高质量）",
            "as_of": as_of,
            "generated_at": now_iso(),
            "reference_owner": "一舟轻渡_",
            "source_note": "数据来自雪球公开模拟组合页面（需登录访问）；模拟组合不等同于真实交易业绩。",
            "disclaimer": "仅用于研究与决策辅助，不构成投资建议、收益承诺或交易指令。",
            "fetched_at": cfg.get("fetched_at") or max((p.get("fetched_at") or "" for p in portfolio_results), default=""),
        },
        "user_logic": {
            "label": "高增长高质量",
            "thresholds": {
                "revenue_yoy_min": cfg["growth"]["revenue_yoy_min"],
                "net_profit_yoy_min": cfg["growth"]["net_profit_yoy_min"],
                "roe_min": cfg["quality"]["roe_min"],
                "gross_margin_min": cfg["quality"]["gross_margin_min"],
                "ocf_to_profit_watch": cfg["quality"]["ocf_to_profit_watch"],
                "min_amount_cny": hcfg["min_amount_cny"],
            },
            "explain": "高增长=营收同比≥15% 且 净利润同比≥20%；高质量=ROE(年化)≥15% 且 毛利率≥20%；经营现金流/利润<0.6单列为观察项。",
        },
        "portfolios": portfolio_results,
        "history": history_clean,
        "candidate_pool": {
            "n_strict_all": int(len(candidates)),
            "shortlist": shortlist,
            "criteria": "非ST、成交额≥0.5亿元、PE_TTM>0、营收同比≥15%、净利润同比≥20%、ROE年化≥15%、毛利率≥20%；按成长质量分排序，同一行业最多3只。",
            "note": "基本面来自 2026-09-30 报告期快照（最新法定报告期）；未做历史回测，不构成买入建议。",
        },
        "decision": {
            "single_weight_thresholds": cfg["decision"]["single_weight_thresholds"],
            "sector_weight_thresholds": cfg["decision"]["sector_weight_thresholds"],
            "trigger_formula": "ceteris paribus：w' = w*(1+r)/(1+w*r)；r 为该股/该行业整体上涨幅度，其他资产不变。",
            "how_to_use": [
                "先看「核心逻辑覆盖」：同时满足高增长与高质量的持仓权重占比，以及不达标但权重较高的持仓。",
                "再看「集中度触发器」：参考组合本身集中度高，价格继续上涨会自动推高单一持仓/行业权重；本页给出触达下一档阈值的参考价格。",
                "对照「高增长高质量候选池」：只作为同行业补位/复核线索；候选是基本面静态快照，需结合估值、趋势与风险再判断。",
                "历史调仓统计只描述过去：样本小、区间短、收益受市场 beta 影响；不代表未来或因果关系。",
            ],
            "caveats": [
                "参考组合为雪球模拟组合，组合收益不等同于真实交易业绩；页面显示新质累计37.05%、高成长价值先锋累计45.36%，但近3个月分别约-28.43%、-28.95%。",
                "历史调仓收益分析使用新浪复权日线近似执行日收盘，可能滞后/不精确；同日多次调仓按当日净变化聚合，阈值|Δ权重|≥1pp才纳入。",
                "高增长高质量使用最新法定报告期（2026-09-30）的单期增速/ROE/毛利率，存在周期高点、低基数和修订风险；不预测未来。",
                "价格触发阈值假设其他持仓不变、不考虑现金/申赎/交易成本/涨跌停，不是止损或盈利承诺。",
            ],
        },
    }
    payload = to_native(payload)

    # Persist reports.
    reports_dir = paths.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)
    write_json(reports_dir / "reference_analysis.json", payload)
    pd.DataFrame(all_holdings).to_csv(reports_dir / "reference_holdings.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(shortlist).to_csv(reports_dir / "reference_candidates.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(all_trade_rows).to_csv(reports_dir / "reference_trades.csv", index=False, encoding="utf-8-sig")
    return payload


def print_reference_summary(payload: dict[str, Any]) -> None:
    print("=" * 78)
    print("参考组合 · 调仓逻辑与高增长高质量决策台")
    print("=" * 78)
    for p in payload["portfolios"]:
        s = p["snapshot"]
        print(
            f"{p['name']} ({p['code']})：累计 {s.get('total_return_pct')}%，近3月 {s.get('recent_3m_return_pct')}% "
            f"vs 沪深300 {s.get('recent_3m_benchmark_pct')}%；{p['n_holdings']} 只持仓；"
            f"高增长高质量权重 {p['core_logic_weight_pct']:.1f}%"
        )
        print(f"  集中度：前五 {p['top5_weight']:.1f}%；前三大行业 {', '.join(x['sector']+str(x['weight'])+'%' for x in p['top3_sectors'])}")
        for flag in p["risk_flags"]:
            print(f"  ! {flag}")
    for h in payload["history"]:
        print(
            f"{h['name']} 调仓：{h['events_total']} 条记录（用户成功 {h['user_success_events']} / 系统分红送配 {h['sys_events']}），"
            f"有意义的调仓 {h['meaningful_trades']} 笔；单边累计换手 {h['one_way_turnover_pp']:.1f}pp"
        )
    print(f"高增长高质量候选（严格筛选）：{payload['candidate_pool']['n_strict_all']} 只，短名单 {len(payload['candidate_pool']['shortlist'])} 只")
    print("报告：reports/reference.html、reference_analysis.json、reference_holdings.csv、reference_candidates.csv、reference_trades.csv")
    print("=" * 78)


def render_reference_report(
    payload: dict[str, Any], root: str | Path | None = None
) -> Path:
    settings = load_settings(root)
    paths = settings["paths"]
    template_path = paths.templates_dir / "reference.html.j2"
    if not template_path.exists():
        raise FileNotFoundError(f"缺少参考组合模板：{template_path}")
    env = Environment(loader=FileSystemLoader(str(paths.templates_dir)), autoescape=True)
    template = env.get_template("reference.html.j2")
    report_json = json.dumps(
        payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("</", "<\\/")
    html = template.render(report_json=report_json)
    output = paths.reports_dir / "reference.html"
    output.write_text(html, encoding="utf-8")
    return output
