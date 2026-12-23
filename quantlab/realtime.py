from __future__ import annotations

import functools
import http.server
import json
import math
import threading
import time
import webbrowser
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any, Callable
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import pandas as pd
from jinja2 import Environment, FileSystemLoader

from .config import load_fullmarket_config, load_settings
from .db import connect, init_db
from .fullmarket import init_fm_db
from .fullmarket_report import _regime_payload
from .providers.fullmarket import fetch_tencent_quotes
from .utils import now_iso, to_native, write_json


CN_TZ = ZoneInfo("Asia/Shanghai")

INDEX_DEFS: list[dict[str, str]] = [
    {"symbol": "000300", "exchange": "SH", "name": "沪深300"},
    {"symbol": "000001", "exchange": "SH", "name": "上证指数"},
    {"symbol": "399001", "exchange": "SZ", "name": "深证成指"},
    {"symbol": "399006", "exchange": "SZ", "name": "创业板指"},
    {"symbol": "000905", "exchange": "SH", "name": "中证500"},
    {"symbol": "000852", "exchange": "SH", "name": "中证1000"},
]

REALTIME_TEMPLATE = "realtime.html.j2"


def _quote_time_dt(raw: Any) -> datetime | None:
    text = str(raw or "").strip()
    if len(text) >= 14 and text[:14].isdigit():
        try:
            return datetime.strptime(text[:14], "%Y%m%d%H%M%S").replace(tzinfo=CN_TZ)
        except ValueError:
            pass
    try:
        stamp = pd.to_datetime(text)
        if pd.isna(stamp):
            return None
        if stamp.tzinfo is None:
            return stamp.to_pydatetime().replace(tzinfo=CN_TZ)
        return stamp.tz_convert(CN_TZ).to_pydatetime()
    except Exception:  # noqa: BLE001
        return None


def _quote_time_text(raw: Any) -> str | None:
    stamp = _quote_time_dt(raw)
    return stamp.strftime("%Y-%m-%d %H:%M:%S") if stamp is not None else None


def _market_status(now_cn: datetime, quote_dt: datetime | None) -> dict[str, Any]:
    weekday = now_cn.weekday()
    minute = now_cn.hour * 60 + now_cn.minute
    if weekday >= 5:
        return {"code": "closed", "label": "周末休市", "is_trading": False, "note": "非交易日；展示最近一次行情快照。"}
    if quote_dt is None or quote_dt.date() != now_cn.date():
        return {"code": "closed", "label": "休市 · 最近交易日快照", "is_trading": False, "note": "当前无今日连续竞价行情；如遇节假日以实际行情日期为准。"}
    if 9 * 60 + 15 <= minute < 9 * 60 + 25:
        return {"code": "auction", "label": "集合竞价", "is_trading": False, "note": "开盘集合竞价时段，行情波动较大。"}
    if 9 * 60 + 25 <= minute < 9 * 60 + 30:
        return {"code": "preopen", "label": "待开盘", "is_trading": False, "note": "等待 09:30 连续竞价。"}
    if 9 * 60 + 30 <= minute <= 11 * 60 + 30 or 13 * 60 <= minute <= 15 * 60:
        return {"code": "trading", "label": "交易中", "is_trading": True, "note": "盘中行情按轮询刷新；免费接口可能延迟。"}
    if 11 * 60 + 30 < minute < 13 * 60:
        return {"code": "lunch", "label": "午间休市", "is_trading": False, "note": "午间休市；下次连续竞价 13:00。"}
    if minute < 9 * 60 + 15:
        return {"code": "preopen", "label": "未开盘", "is_trading": False, "note": "尚未开盘；展示最近一次行情快照。"}
    return {"code": "closed", "label": "已收盘", "is_trading": False, "note": "当前为收盘后快照；下一交易日开盘后行情将重新轮询更新。"}


def _to_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _rank_pct(values: dict[str, float | None]) -> dict[str, float | None]:
    valid = {k: v for k, v in values.items() if v is not None}
    if not valid:
        return {k: None for k in values}
    ordered = sorted(valid.items(), key=lambda item: item[1])
    n = len(ordered)
    out: dict[str, float | None] = {k: None for k in values}
    i = 0
    while i < n:
        j = i
        while j + 1 < n and ordered[j + 1][1] == ordered[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0
        score = 50.0 if n == 1 else 100.0 * avg_rank / (n - 1)
        for pos in range(i, j + 1):
            out[ordered[pos][0]] = round(score, 2)
        i = j + 1
    return out


def _add_live_strength(records: list[dict[str, Any]]) -> None:
    for asset_type in ("stock", "etf"):
        subset = [r for r in records if r.get("asset_type") == asset_type]
        if not subset:
            continue
        pct = _rank_pct({r["symbol"]: r.get("pct_chg") for r in subset})
        ratio = _rank_pct({r["symbol"]: r.get("amount_ratio") for r in subset})
        for rec in subset:
            p = pct.get(rec["symbol"])
            a = ratio.get(rec["symbol"])
            if p is None:
                rec["live_strength"] = None
            elif a is None:
                rec["live_strength"] = round(p, 1)
            else:
                rec["live_strength"] = round(0.6 * p + 0.4 * a, 1)


def _quote_live_record(
    static: dict[str, Any],
    quotes: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    symbol = str(static["symbol"])
    quote = quotes.get(symbol) or {}
    price = _to_float(quote.get("price"))
    if price is not None and price <= 0:
        price = None
    pct = _to_float(quote.get("pct_chg")) if price is not None else None
    amount = _to_float(quote.get("amount_cny")) if price is not None else None
    avg_amount = _to_float(static.get("avg_amount_20d"))
    ratio = (amount / avg_amount) if amount is not None and avg_amount and avg_amount > 0 else None
    record = dict(static)
    record.update(
        {
            "price": price,
            "prev_close": _to_float(quote.get("prev_close")),
            "open": _to_float(quote.get("open")),
            "high": _to_float(quote.get("high")),
            "low": _to_float(quote.get("low")),
            "pct_chg": pct,
            "amount_cny": amount,
            "turnover_rate": _to_float(quote.get("turnover_rate")),
            "volume_ratio": _to_float(quote.get("volume_ratio")),
            "amount_ratio": round(ratio, 3) if ratio is not None else None,
            "quote_time": _quote_time_text(quote.get("quote_time")),
            "quote_valid": price is not None,
            "live_strength": None,
        }
    )
    return record


class RealtimeEngine:
    """Near-real-time quote polling overlay over the last EOD scoring snapshot.

    Quotes are polled in batches from Tencent's public endpoint. Static composite
    scores/ratings remain from the most recent completed snapshot; live fields
    (price, pct_chg, amount, amount_ratio, live_strength) update every cycle.
    """

    def __init__(
        self,
        root: str | Path | None = None,
        *,
        interval: int = 15,
        persist_history: bool = True,
    ) -> None:
        self.settings = load_settings(root)
        self.fm_cfg = load_fullmarket_config(root)
        self.root = self.settings["paths"].root
        self.paths = self.settings["paths"]
        self.interval = max(2, int(interval))
        self.persist_history = persist_history
        self._lock = threading.Lock()
        self._payload: dict[str, Any] | None = None
        self._poll_count = 0
        self._prev_quotes: dict[str, dict[str, Any]] | None = None
        self._load_static_references()

    def _load_static_references(self) -> None:
        init_db(self.paths.db_path)
        conn = connect(self.paths.db_path)
        init_fm_db(conn)
        try:
            market = pd.read_sql_query(
                "SELECT symbol,asset_type,name,exchange,board,industry,is_st,asset_class,price,pct_chg,"
                "total_market_cap,pe_ttm,pb,roe_annualized,net_profit_yoy,revenue_yoy,gross_margin,"
                "ocf_to_profit_ytd,deep_selected,prescreen_rank,stage FROM fm_market",
                conn,
            )
            self.trade_date = str(conn.execute("SELECT value FROM fm_meta WHERE key='last_market_as_of'").fetchone()[0]) if conn.execute("SELECT value FROM fm_meta WHERE key='last_market_as_of'").fetchone() else ""
            scores = pd.read_sql_query(
                "SELECT * FROM fm_scores WHERE as_of=? ORDER BY asset_type,rank",
                conn,
                params=(self.trade_date,),
            ) if self.trade_date else pd.DataFrame()
            market = market[market["asset_type"].isin(["stock", "etf"])].copy()
            market["symbol"] = market["symbol"].astype(str).str.zfill(6)
            self.market_rows = market.to_dict("records")
            self.market_by_symbol = {str(row["symbol"]): row for row in self.market_rows}
            self.stock_rows = [row for row in self.market_rows if row["asset_type"] == "stock"]
            self.etf_rows = [row for row in self.market_rows if row["asset_type"] == "etf"]
            self.symbol_list = [(str(row["symbol"]), str(row["exchange"] or "")) for row in self.market_rows]
            # Average daily turnover for live volume-ratio context.
            avg: dict[str, float] = {}
            for row in self.market_rows:
                if not row.get("deep_selected"):
                    continue
                value = conn.execute(
                    "SELECT AVG(amount) FROM (SELECT amount FROM fm_history WHERE symbol=? "
                    "AND date<=? AND amount IS NOT NULL ORDER BY date DESC LIMIT 20)",
                    (row["symbol"], self.trade_date),
                ).fetchone()[0]
                if value is not None and float(value) > 0:
                    avg[str(row["symbol"])] = float(value)
            # Core report snapshot (static, EOD).
            core_payload = None
            core_file = self.paths.reports_dir / "report_data.json"
            if core_file.exists():
                try:
                    core_payload = json.loads(core_file.read_text(encoding="utf-8"))
                except Exception:  # noqa: BLE001
                    core_payload = None
            core_candidates: list[dict[str, Any]] = []
            holdings: dict[str, float] = {}
            core_snapshot_date = ""
            if core_payload:
                core_snapshot_date = str(core_payload.get("meta", {}).get("as_of", ""))
                for key, portfolio in core_payload.get("model_portfolios", {}).items():
                    for h in portfolio.get("holdings", []):
                        holdings[str(h["symbol"])] = max(holdings.get(str(h["symbol"]), 0.0), float(h.get("weight", 0.0)))
                core_candidates = core_payload.get("snapshot", {}).get("candidates", [])
            self.core_snapshot_date = core_snapshot_date
            self.core_meta = {
                "snapshot_date": core_snapshot_date,
                "n_candidates": len(core_candidates),
                "holdings": holdings,
            }
            core_static: list[dict[str, Any]] = []
            for c in core_candidates:
                symbol = str(c["symbol"]).zfill(6)
                # Fallback for symbols missing from fm_market should still be watchable.
                m = self.market_by_symbol.get(symbol, {})
                if symbol not in avg:
                    value = conn.execute(
                        "SELECT AVG(amount) FROM (SELECT amount FROM prices_daily WHERE symbol=? "
                        "AND date<=? AND amount IS NOT NULL ORDER BY date DESC LIMIT 20)",
                        (symbol, self.trade_date),
                    ).fetchone()[0]
                    if value is not None and float(value) > 0:
                        avg[symbol] = float(value)
                static = {
                    "symbol": symbol,
                    "name": str(c["name"]),
                    "asset_type": str(c["asset_type"]),
                    "industry": str(c.get("group") or m.get("industry") or ""),
                    "static_source": "core",
                    "static_snapshot_date": core_snapshot_date,
                    "static_composite": _to_float(c.get("composite")),
                    "static_rank": c.get("rank"),
                    "rating": c.get("rating"),
                    "dimensions": c.get("dimensions", []),
                    "tags": c.get("tags", []),
                    "flags": c.get("flags", []),
                    "is_model_holding": symbol in holdings,
                    "model_weight": holdings.get(symbol),
                    "avg_amount_20d": avg.get(symbol),
                    "pe_ttm": _to_float(m.get("pe_ttm")),
                    "pb": _to_float(m.get("pb")),
                    "total_market_cap": _to_float(m.get("total_market_cap")),
                    "roe_annualized": _to_float(m.get("roe_annualized")),
                }
                core_static.append(static)
            self.core_static = core_static
            # Full-market deep candidate static records.
            weights = self.fm_cfg["scoring"]
            cand_static: list[dict[str, Any]] = []
            if not scores.empty:
                for _, row in scores.iterrows():
                    if pd.isna(row.get("composite")):
                        continue
                    symbol = str(row["symbol"]).zfill(6)
                    m = self.market_by_symbol.get(symbol, {})
                    at = str(row["asset_type"])
                    wmap = weights["stock_weights" if at == "stock" else "etf_weights"]
                    dims = []
                    for dim, weight in wmap.items():
                        value = _to_float(row.get(dim))
                        dims.append(
                            {
                                "key": dim,
                                "label": str(FM_DIM_LABELS.get(dim, dim)),
                                "weight": float(weight),
                                "score": value,
                            }
                        )
                    cand_static.append(
                        {
                            "symbol": symbol,
                            "name": str(m.get("name") or symbol),
                            "asset_type": at,
                            "industry": str(m.get("industry") or ""),
                            "static_source": "fullmarket",
                            "static_snapshot_date": self.trade_date,
                            "static_composite": _to_float(row.get("composite")),
                            "static_rank": int(row["rank"]) if pd.notna(row.get("rank")) else None,
                            "rating": str(row.get("rating") or "NR"),
                            "dimensions": dims,
                            "tags": [x for x in str(row.get("tags") or "").split("、") if x],
                            "flags": [x for x in str(row.get("flags") or "").split("、") if x],
                            "avg_amount_20d": avg.get(symbol),
                            "pe_ttm": _to_float(m.get("pe_ttm")),
                            "pb": _to_float(m.get("pb")),
                            "total_market_cap": _to_float(m.get("total_market_cap")),
                            "roe_annualized": _to_float(m.get("roe_annualized")),
                        }
                    )
            self.cand_static = cand_static
            self.avg_amount = avg
            # Reference portfolios (雪球 一舟轻渡_): live quotes for the reference holdings pages.
            self.reference_static = []
            self.reference_meta: dict[str, Any] = {"n_symbols": 0, "n_portfolios": 0, "as_of": self.trade_date}
            try:
                ref_cfg = json.loads(
                    (self.root / "config" / "reference_portfolio.json").read_text(encoding="utf-8")
                )
                ref_dir = self.root / "data" / "reference"
                ref_avg: dict[str, float] = {}
                ref_price_file = ref_dir / "ref_daily_prices.csv"
                if ref_price_file.exists():
                    rp = pd.read_csv(ref_price_file, dtype={"symbol": str})
                    rp["symbol"] = rp["symbol"].str.zfill(6)
                    rp = rp[rp["date"] <= self.trade_date]
                    for sym, grp in rp.groupby("symbol"):
                        value = pd.to_numeric(grp["amount"], errors="coerce").tail(20).mean()
                        if pd.notna(value) and value > 0:
                            ref_avg[str(sym)] = float(value)
                merged: dict[str, dict[str, Any]] = {}
                n_port = 0
                for pcfg in ref_cfg.get("portfolios", []):
                    snap_file = ref_dir / pcfg["snapshot_file"]
                    if not snap_file.exists():
                        continue
                    snap = json.loads(snap_file.read_text(encoding="utf-8"))
                    n_port += 1
                    for h in snap.get("holdings", []):
                        sym = str(h["symbol"]).zfill(6)
                        rec = merged.setdefault(
                            sym,
                            {
                                "symbol": sym,
                                "name": str(h["name"]),
                                "industry": str(h.get("industry") or ""),
                                "asset_type": "stock",
                                "portfolios": [],
                                "avg_amount_20d": ref_avg.get(sym),
                                "pe_ttm": (self.market_by_symbol.get(sym) or {}).get("pe_ttm"),
                            },
                        )
                        rec["portfolios"].append(
                            {"name": pcfg["name"], "code": pcfg["code"], "weight": h["weight"]}
                        )
                self.reference_static = list(merged.values())
                self.reference_meta = {
                    "n_symbols": len(self.reference_static),
                    "n_portfolios": n_port,
                    "as_of": self.trade_date,
                }
            except Exception:  # noqa: BLE001
                self.reference_static = []
            # Regime score from latest scored rows; fallback neutral.
            self.regime_score: float | None = None
            if not scores.empty:
                vals = pd.to_numeric(scores.get("macro"), errors="coerce").dropna()
                if len(vals):
                    self.regime_score = float(vals.iloc[0])
            self.regime = _regime_payload(self.settings, self.regime_score, self.trade_date or self.core_snapshot_date)
        finally:
            conn.close()

    def last_payload(self) -> dict[str, Any] | None:
        with self._lock:
            return self._payload

    def poll_once(self, *, persist: bool = True) -> dict[str, Any]:
        started = time.time()
        now_text = now_iso()
        quotes, quote_errors = fetch_tencent_quotes(
            self.symbol_list,
            batch_size=400,
            pause=0.08,
            timeout=20,
            retries=2,
        )
        index_quotes, index_errors = fetch_tencent_quotes(
            [(item["symbol"], item["exchange"]) for item in INDEX_DEFS],
            batch_size=20,
            pause=0.03,
            timeout=15,
            retries=2,
        )
        # Build live candidate records.
        core_live = [_quote_live_record(r, quotes) for r in self.core_static]
        core_live = [r for r in core_live if r.get("quote_valid")]
        _add_live_strength(core_live)
        cand_live = [_quote_live_record(r, quotes) for r in self.cand_static]
        cand_live = [r for r in cand_live if r.get("quote_valid")]
        _add_live_strength(cand_live)
        reference_live = [_quote_live_record(r, quotes) for r in self.reference_static]
        reference_live = [r for r in reference_live if r.get("quote_valid")]
        # Market breadth from all non-ST stocks with valid quote.
        changes: list[float] = []
        total_amount = 0.0
        active_quotes = 0
        stock_movers: list[dict[str, Any]] = []
        for row in self.stock_rows:
            q = quotes.get(str(row["symbol"]))
            if not q or q.get("price") is None or float(q.get("price") or 0) <= 0:
                continue
            pct = _to_float(q.get("pct_chg"))
            if pct is None:
                continue
            active_quotes += 1
            changes.append(pct)
            total_amount += _to_float(q.get("amount_cny")) or 0.0
            if not bool(row.get("is_st")):
                stock_movers.append(
                    {
                        "symbol": str(row["symbol"]),
                        "name": str(row.get("name") or ""),
                        "industry": str(row.get("industry") or ""),
                        "price": _to_float(q.get("price")),
                        "pct_chg": pct,
                        "amount_cny": _to_float(q.get("amount_cny")),
                        "turnover_rate": _to_float(q.get("turnover_rate")),
                        "quote_time": _quote_time_text(q.get("quote_time")),
                    }
                )
        adv = sum(1 for c in changes if c > 0)
        dec = sum(1 for c in changes if c < 0)
        flat = sum(1 for c in changes if c == 0)
        gainers = sorted(stock_movers, key=lambda r: r.get("pct_chg") or -999, reverse=True)[:12]
        losers = sorted(stock_movers, key=lambda r: r.get("pct_chg") or 999)[:12]
        active = sorted(stock_movers, key=lambda r: r.get("amount_cny") or 0, reverse=True)[:15]
        # ETF movers (A-share equity, non-ST by construction), top few by pct/amount.
        etf_moves: list[dict[str, Any]] = []
        for row in self.etf_rows:
            q = quotes.get(str(row["symbol"]))
            if not q or not q.get("price") or float(q.get("price") or 0) <= 0:
                continue
            etf_moves.append(
                {
                    "symbol": str(row["symbol"]),
                    "name": str(row.get("name") or ""),
                    "price": _to_float(q.get("price")),
                    "pct_chg": _to_float(q.get("pct_chg")),
                    "amount_cny": _to_float(q.get("amount_cny")),
                    "turnover_rate": _to_float(q.get("turnover_rate")),
                    "quote_time": _quote_time_text(q.get("quote_time")),
                }
            )
        etf_gainers = sorted(etf_moves, key=lambda r: r.get("pct_chg") or -999, reverse=True)[:8]
        etf_active = sorted(etf_moves, key=lambda r: r.get("amount_cny") or 0, reverse=True)[:8]
        indices: list[dict[str, Any]] = []
        quote_dts: list[datetime] = []
        for item in INDEX_DEFS:
            q = index_quotes.get(item["symbol"]) or {}
            dt = _quote_time_dt(q.get("quote_time"))
            if dt is not None:
                quote_dts.append(dt)
            indices.append(
                {
                    "symbol": item["symbol"],
                    "name": item["name"],
                    "price": _to_float(q.get("price")),
                    "pct_chg": _to_float(q.get("pct_chg")),
                    "prev_close": _to_float(q.get("prev_close")),
                    "quote_time": _quote_time_text(q.get("quote_time")),
                }
            )
        for q in quotes.values():
            dt = _quote_time_dt(q.get("quote_time"))
            if dt is not None:
                quote_dts.append(dt)
        quote_dt = max(quote_dts) if quote_dts else None
        now_cn = datetime.now(CN_TZ)
        market_status = _market_status(now_cn, quote_dt)
        alerts = self._build_alerts(cand_live, core_live, market_status["is_trading"])
        runtime = {
            "poll_count": self._poll_count + 1,
            "last_poll_at": now_text,
            "server_time": now_cn.strftime("%Y-%m-%d %H:%M:%S"),
            "poll_duration_sec": round(time.time() - started, 2),
            "requested_interval_sec": self.interval,
            "next_poll_sec": self.interval if market_status["is_trading"] else max(60, self.interval * 2),
            "quote_time": quote_dt.strftime("%Y-%m-%d %H:%M:%S") if quote_dt else None,
            "quote_errors": len(quote_errors) + len(index_errors),
        }
        payload = to_native(
            {
                "meta": {
                    "title": "实时监控台",
                    "subtitle": "近实时行情 · 核心观察池与全市场候选 · 自动刷新",
                    "trade_date": quote_dt.strftime("%Y-%m-%d") if quote_dt else self.trade_date,
                    "core_snapshot_date": self.core_snapshot_date,
                    "fullmarket_snapshot_date": self.trade_date,
                    "poll_interval_sec": self.interval,
                    "quote_source": "腾讯批量行情 qt.gtimg.cn（免费公开接口，非交易所直连）",
                    "disclaimer": "实时页只把最新行情叠加到最近收盘评分上：静态综合分来自收盘快照，盘中强度是临时的价格/量能相对分数，不构成投资建议。",
                },
                "market_status": market_status,
                "regime": self.regime,
                "indices": indices,
                "breadth": {
                    "n_stock_quotes": active_quotes,
                    "advancers": adv,
                    "decliners": dec,
                    "unchanged": flat,
                    "up_ratio": (adv / len(changes)) if changes else None,
                    "median_pct_chg": median(changes) if changes else None,
                    "limit_up_approx": sum(1 for c in changes if c >= 9.5),
                    "limit_down_approx": sum(1 for c in changes if c <= -9.5),
                    "total_amount_cny": total_amount,
                },
                "core": core_live,
                "core_meta": self.core_meta,
                "candidates": cand_live,
                "candidate_counts": {
                    "stock": sum(1 for r in cand_live if r["asset_type"] == "stock"),
                    "etf": sum(1 for r in cand_live if r["asset_type"] == "etf"),
                },
                "reference": reference_live,
                "reference_meta": self.reference_meta,
                "movers": {
                    "gainers": gainers,
                    "losers": losers,
                    "active": active,
                    "etf_gainers": etf_gainers,
                    "etf_active": etf_active,
                },
                "alerts": alerts,
                "runtime": runtime,
                "data_quality": {
                    "quote_errors": runtime["quote_errors"],
                    "notes": [
                        "行情为免费公开接口轮询，通常近实时但可能延迟、限流或缺失；不是交易所直连逐笔行情。",
                        "静态综合分/评级来自最近一次收盘快照，盘中不会重算；实时栏的 price/pct_chg/amount/amount_ratio/live_strength 随轮询更新。",
                        "amount_ratio=当日累计成交额÷近20日日均成交额；早盘天然小于1，不能直接当作异常放量。",
                        "live_strength=0.6×当日涨跌幅横截面分位+0.4×量能比分位（同一资产类型内），仅用于盘中观察。",
                    ],
                },
            }
        )
        new_previous: dict[str, dict[str, Any]] = {}
        for rec in core_live + cand_live:
            new_previous[str(rec["symbol"])] = {
                "price": rec.get("price"),
                "pct_chg": rec.get("pct_chg"),
                "amount_ratio": rec.get("amount_ratio"),
            }
        with self._lock:
            self._payload = payload
            self._poll_count += 1
            self._prev_quotes = new_previous
        if persist:
            self._persist(payload)
        return payload

    def _build_alerts(
        self,
        cand_live: list[dict[str, Any]],
        core_live: list[dict[str, Any]],
        is_trading: bool,
    ) -> list[dict[str, Any]]:
        pool: dict[str, dict[str, Any]] = {}
        for rec in cand_live + core_live:
            symbol = str(rec["symbol"])
            if symbol not in pool:
                pool[symbol] = rec
        previous = self._prev_quotes
        alerts: list[dict[str, Any]] = []
        for symbol, rec in pool.items():
            pct = _to_float(rec.get("pct_chg"))
            ratio = _to_float(rec.get("amount_ratio"))
            prev = previous.get(symbol) if previous else None
            stamp = rec.get("quote_time") or now_iso()
            base = {
                "symbol": symbol,
                "name": rec.get("name", symbol),
                "asset_type": rec.get("asset_type", ""),
                "price": rec.get("price"),
                "pct_chg": pct,
                "amount_ratio": ratio,
                "time": stamp,
            }
            if previous is not None and prev is not None and pct is not None:
                prev_pct = _to_float(prev.get("pct_chg")) or 0.0
                delta = pct - prev_pct
                if delta >= 0.8:
                    alerts.append({**base, "kind": "up", "title": "盘中拉升", "detail": f"涨跌幅较上次刷新 +{delta:.2f} 个百分点", "severity": round(delta, 3)})
                elif delta <= -0.8:
                    alerts.append({**base, "kind": "down", "title": "盘中回落", "detail": f"涨跌幅较上次刷新 {delta:.2f} 个百分点", "severity": round(abs(delta), 3)})
                if ratio is not None and prev is not None:
                    prev_ratio = _to_float(prev.get("amount_ratio"))
                    if prev_ratio is not None:
                        for threshold in (3.0, 2.0, 1.5):
                            if prev_ratio < threshold <= ratio:
                                alerts.append({**base, "kind": "volume", "title": "量能放大", "detail": f"累计成交额达到20日均额的 {ratio:.2f} 倍（上轮 {prev_ratio:.2f} 倍）", "severity": round(ratio, 3) + threshold})
                                break
            elif previous is None and pct is not None:
                # First cycle: provide current-session notable conditions instead of deltas.
                if pct >= 5:
                    alerts.append({**base, "kind": "state_up", "title": "强势上涨", "detail": f"当日涨幅 +{pct:.2f}%", "severity": pct})
                elif pct <= -5:
                    alerts.append({**base, "kind": "state_down", "title": "明显下跌", "detail": f"当日跌幅 {pct:.2f}%", "severity": abs(pct)})
                if ratio is not None and ratio >= 1.5:
                    alerts.append({**base, "kind": "volume", "title": "成交额高于20日均额", "detail": f"累计成交额 / 20日均额 = {ratio:.2f} 倍", "severity": ratio})
        alerts.sort(key=lambda a: a.get("severity", 0), reverse=True)
        return alerts[:24]

    def _persist(self, payload: dict[str, Any]) -> None:
        try:
            reports_dir = self.paths.reports_dir
            reports_dir.mkdir(parents=True, exist_ok=True)
            write_json(reports_dir / "rt_snapshot.json", payload)
            history_dir = self.paths.data_dir / "realtime"
            history_dir.mkdir(parents=True, exist_ok=True)
            entry = {
                "server_time": payload["runtime"]["server_time"],
                "quote_time": payload["runtime"]["quote_time"],
                "breadth": payload["breadth"],
                "alerts": len(payload["alerts"]),
            }
            path = history_dir / "history.jsonl"
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(to_native(entry), ensure_ascii=False) + "\n")
            # Keep the small live aggregate history bounded.
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
                if len(lines) > 5000:
                    path.write_text("\n".join(lines[-3000:]) + "\n", encoding="utf-8")
            except Exception:  # noqa: BLE001
                pass
        except Exception:  # noqa: BLE001
            pass


class _LiveHTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _render_realtime_html(payload: dict[str, Any], settings: dict[str, Any]) -> Path:
    paths = settings["paths"]
    template_path = paths.templates_dir / REALTIME_TEMPLATE
    if not template_path.exists():
        raise FileNotFoundError(f"缺少实时监控模板：{template_path}")
    env = Environment(loader=FileSystemLoader(str(paths.templates_dir)), autoescape=True)
    template = env.get_template(REALTIME_TEMPLATE)
    initial_json = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("</", "<\\/")
    html = template.render(initial_json=initial_json)
    output = paths.reports_dir / "realtime.html"
    output.write_text(html, encoding="utf-8")
    return output


def build_realtime_snapshot(
    root: str | Path | None = None, *, log: Callable[[str], None] = print
) -> dict[str, Any]:
    """Fetch one live cycle, persist snapshot JSON and render realtime.html fallback."""
    engine = RealtimeEngine(root, persist_history=True)
    log("[live] 首次拉取全市场实时行情…")
    payload = engine.poll_once(persist=True)
    html_path = _render_realtime_html(payload, engine.settings)
    breadth = payload["breadth"]
    log(
        f"[live] 快照已生成：{payload['meta']['trade_date']} "
        f"状态={payload['market_status']['label']} 行情源时间={payload['runtime']['quote_time']} "
        f"涨/跌 {breadth['advancers']}/{breadth['decliners']} 候选={len(payload['candidates'])}"
    )
    return {
        "html": str(html_path),
        "snapshot": str(engine.paths.reports_dir / "rt_snapshot.json"),
        "payload": payload,
    }


def run_live(
    root: str | Path | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8767,
    interval: int = 15,
    open_browser: bool = True,
    log: Callable[[str], None] = print,
) -> int:
    engine = RealtimeEngine(root, interval=interval)
    log("[live] 首次拉取全市场实时行情…")
    payload = engine.poll_once(persist=True)
    _render_realtime_html(payload, engine.settings)
    reports_dir = engine.paths.reports_dir
    stop_event = threading.Event()
    light_fields = (
        "symbol", "name", "asset_type", "price", "pct_chg", "amount_cny",
        "turnover_rate", "volume_ratio", "amount_ratio", "live_strength", "quote_time",
    )

    def _light_payload(state: dict[str, Any]) -> dict[str, Any]:
        """Small quote payload for silent, in-place updates on all report pages."""
        quotes: dict[str, dict[str, Any]] = {}
        for scope in ("core", "candidates"):
            for rec in state.get(scope, []):
                sym = str(rec.get("symbol", ""))
                if sym:
                    quotes[sym] = {k: rec.get(k) for k in light_fields}
        return {
            "meta": {k: state.get("meta", {}).get(k) for k in ("trade_date", "poll_interval_sec", "quote_source")},
            "market_status": state.get("market_status", {}),
            "runtime": state.get("runtime", {}),
            "indices": state.get("indices", []),
            "breadth": state.get("breadth", {}),
            "quotes": list(quotes.values()),
            "candidate_counts": state.get("candidate_counts", {}),
        }

    def _poll_loop() -> None:
        while not stop_event.is_set():
            last = engine.last_payload() or {}
            runtime = last.get("runtime", {})
            wait_sec = float(runtime.get("next_poll_sec") or interval)
            if stop_event.wait(wait_sec):
                break
            try:
                new_payload = engine.poll_once(persist=True)
                b = new_payload["breadth"]
                log(
                    f"[live {new_payload['runtime']['server_time']}] "
                    f"{new_payload['market_status']['label']} 涨{ b['advancers']}/跌{b['decliners']} "
                    f"轮询#{new_payload['runtime']['poll_count']} "
                    f"耗时{new_payload['runtime']['poll_duration_sec']}s"
                )
            except Exception as exc:  # noqa: BLE001
                log(f"[live] 轮询失败（保留上次快照）：{exc}")

    class Handler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
            return

        def _cors_headers(self) -> None:
            # file:// pages have Origin "null"; allow them to poll the local API.
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "*")
            self.send_header("Vary", "Origin")

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(204)
            self._cors_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path in ("/api/live", "/api/live/"):
                state = engine.last_payload()
                if state is None:
                    body = b'{"status":"starting"}'
                    self.send_response(503)
                else:
                    body = json.dumps(state, ensure_ascii=False, allow_nan=False).encode("utf-8")
                    self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self._cors_headers()
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path in ("/api/live/light", "/api/live/light/"):
                state = engine.last_payload()
                if state is None:
                    body = b'{"status":"starting"}'
                    self.send_response(503)
                else:
                    body = json.dumps(_light_payload(state), ensure_ascii=False, allow_nan=False).encode("utf-8")
                    self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self._cors_headers()
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path in ("/", "/live", "/realtime", "/realtime/"):
                self.path = "/realtime.html"
            return super().do_GET()

    handler = functools.partial(Handler, directory=str(reports_dir))
    try:
        server = _LiveHTTPServer((host, int(port)), handler)
    except OSError as exc:
        log(f"[live] 无法监听 {host}:{port}：{exc}")
        return 1
    server.engine = engine  # type: ignore[attr-defined]
    polling = threading.Thread(target=_poll_loop, name="quantlab-live-poller", daemon=True)
    polling.start()
    url = f"http://{host}:{server.server_address[1]}/realtime.html"
    log(f"[live] 实时监控台已启动：{url}")
    log("[live] 页面每 2 秒读取 /api/live；后台按行情状态自动轮询；按 Ctrl+C 停止。")
    if open_browser:
        threading.Timer(0.7, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log("\n[live] 已停止。")
    finally:
        stop_event.set()
        server.server_close()
    return 0


# Local label map copied here to avoid importing a report-private constant.
FM_DIM_LABELS: dict[str, str] = {
    "quality": "基本面质量",
    "valuation": "估值性价比",
    "trend": "趋势动量",
    "flow": "资金情绪",
    "risk": "风险质量",
    "macro": "宏观环境",
}
