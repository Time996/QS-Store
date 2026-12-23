from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from .alpha101 import _evaluate_factor
from .config import load_settings
from .scoring import load_market_frames
from .utils import now_iso, to_native, write_json


CLASSIC_DEFS: list[dict[str, Any]] = [
    {
        "name": "mom_12_1", "label": "MOM_12_1｜12-1月动量", "subfamily": "momentum",
        "formula": "Close[t-21] / Close[t-252] − 1（跳过最近1个月）",
        "meaning": "Jegadeesh-Titman (1993) 的12-1月动量：中期赢家延续；跳过最近一个月避免短期反转。",
        "fields": "总收益调整收盘价", "direction": 1, "literature_ids": ["jt1993", "carhart1997", "asness2013"],
    },
    {
        "name": "rev_1m", "label": "REV_1M｜1个月反转", "subfamily": "reversal",
        "formula": "−(Close[t] / Close[t-20] − 1)",
        "meaning": "Jegadeesh (1990) 短期反转：过去20日涨得多的未来短期倾向跑输（负号使高分=更反转）。",
        "fields": "总收益调整收盘价", "direction": 1, "literature_ids": ["jegadeesh1990"],
    },
    {
        "name": "max_ret_20", "label": "MAX_RET_20｜20日最大单日收益", "subfamily": "risk",
        "formula": "max(DailyReturn[t-19..t])",
        "meaning": "Bali et al. (2011) 彩票效应：过去一月最大单日涨幅越高，未来收益倾向越低。",
        "fields": "复权日涨跌幅", "direction": -1, "literature_ids": ["bali2011"],
    },
    {
        "name": "beta_250", "label": "BETA_250｜250日市场Beta", "subfamily": "risk",
        "formula": "Cov(r_i, r_M, 250) / Var(r_M, 250)，r_M=沪深300日收益",
        "meaning": "CAPM/FF市场Beta暴露；Frazzini-Pedersen (2014) 低Beta异象。",
        "fields": "个股/ETF收益、沪深300", "direction": -1, "literature_ids": ["ff1993", "frazzini2014"],
    },
    {
        "name": "ivol_60", "label": "IVOL_60｜60日特质波动率", "subfamily": "risk",
        "formula": "对沪深300做60日滚动回归后的残差年化标准差",
        "meaning": "Ang et al. (2006) 特质风险异象：高特质波动未来收益倾向更低。",
        "fields": "个股/ETF收益、沪深300", "direction": -1, "literature_ids": ["ang2006"],
    },
    {
        "name": "amihud_20", "label": "AMIHUD_20｜20日非流动性", "subfamily": "liquidity",
        "formula": "mean(|DailyReturn| / Amount) × 1e9（20日）",
        "meaning": "Amihud (2002) 非流动性指标：单位成交额引起的价格冲击，越高越不流动。",
        "fields": "复权收益、成交额", "direction": 1, "literature_ids": ["amihud2002"],
    },
    {
        "name": "size_logcap", "label": "SIZE_LOGCAP｜对数总市值", "subfamily": "size",
        "formula": "ln(total_market_cap)（交易日估值）",
        "meaning": "Fama-French规模暴露；A股小盘溢价受壳/流动性/退市影响大，方向需本地检验。",
        "fields": "总市值", "direction": -1, "literature_ids": ["ff1992", "ff1993"],
    },
    {
        "name": "ep", "label": "EP｜盈利收益率", "subfamily": "value",
        "formula": "1 / PE(TTM)，仅PE>0；PE≤0记缺失",
        "meaning": "价值因子：盈利/价格；亏损公司不参与EP排序。",
        "fields": "PE(TTM)", "direction": 1, "literature_ids": ["ff1992", "ff1993", "asness2013"],
    },
    {
        "name": "bp", "label": "BP｜账面市值比", "subfamily": "value",
        "formula": "1 / PB(MRQ)，仅PB>0",
        "meaning": "Fama-French HML核心：账面/市值；A股需注意无形资产与壳价值。",
        "fields": "PB(MRQ)", "direction": 1, "literature_ids": ["ff1992", "ff1993", "ff2015"],
    },
    {
        "name": "sp", "label": "SP｜销售收益率", "subfamily": "value",
        "formula": "1 / PS(TTM)，仅PS>0",
        "meaning": "市销率倒数；对亏损但高收入公司仍有定义。",
        "fields": "PS(TTM)", "direction": 1, "literature_ids": ["ff1992", "asness2013"],
    },
    {
        "name": "accruals", "label": "ACCRUALS｜应计利润/营收", "subfamily": "quality",
        "formula": "(NetProfit_YTD − OCF_YTD) / Revenue_YTD（PIT最近公告期）",
        "meaning": "Sloan (1996) 应计异象的简化代理：利润中非现金部分越高，未来收益倾向越低。",
        "fields": "归母净利、经营现金流、营收（PIT）", "direction": -1, "literature_ids": ["sloan1996"],
    },
    {
        "name": "net_margin", "label": "NET_MARGIN｜销售净利率", "subfamily": "quality",
        "formula": "NetProfit_YTD / Revenue_YTD（PIT最近公告期）",
        "meaning": "盈利能力/成本控制；不同行业水平差异大。",
        "fields": "归母净利、营收（PIT）", "direction": 1, "literature_ids": ["ff2015", "novymarx2013"],
    },
    {
        "name": "ocf_margin", "label": "OCF_MARGIN｜经营现金流/营收", "subfamily": "quality",
        "formula": "OCF_YTD / Revenue_YTD（PIT最近公告期）",
        "meaning": "现金利润率；与净利润率配合看盈余质量。",
        "fields": "经营现金流、营收（PIT）", "direction": 1, "literature_ids": ["sloan1996", "novymarx2013"],
    },
    {
        "name": "debt_ratio", "label": "DEBT_RATIO｜资产负债率", "subfamily": "quality",
        "formula": "总负债 / 总资产（PIT最近公告期）",
        "meaning": "财务杠杆/安全边际；高杠杆在信用收缩期更脆弱。",
        "fields": "资产负债率（PIT）", "direction": -1, "literature_ids": ["ff2015", "novymarx2016"],
    },
    {
        "name": "dividend_yield", "label": "DIVIDEND_YIELD｜股息率", "subfamily": "value",
        "formula": "最近公告期股息率（%），缺失不补零",
        "meaning": "现金回报/防御属性；当前PIT覆盖仅部分报告期，样本较少。",
        "fields": "股息率（PIT）", "direction": 1, "literature_ids": ["ff1993", "asness2013"],
    },
    {
        "name": "turnover_20", "label": "TURNOVER_20｜20日换手率", "subfamily": "liquidity",
        "formula": "20日均成交额 / 当日总市值（仅个股）",
        "meaning": "Datar et al. (1998) 用换手作流动性代理：活跃度/投机度；文献方向偏负，但本地需检验。",
        "fields": "成交额、总市值", "direction": -1, "literature_ids": ["datar1998", "amihud2002"],
    },
]


def _pit_fundamental_panel(
    conn: sqlite3.Connection, dates: pd.DatetimeIndex, stocks: list[str], field: str
) -> pd.DataFrame:
    placeholders = ",".join("?" for _ in stocks)
    df = pd.read_sql_query(
        f"SELECT symbol, notice_date, {field} FROM fundamentals WHERE symbol IN ({placeholders})",
        conn, params=stocks,
    )
    df["notice_date"] = pd.to_datetime(df["notice_date"])
    df[field] = pd.to_numeric(df[field], errors="coerce")
    pivot = df.pivot_table(index="notice_date", columns="symbol", values=field, aggfunc="last").reindex(columns=stocks)
    # Report becomes usable strictly after notice date.
    pivot.index = pivot.index + pd.Timedelta(days=1)
    idx = pivot.index.union(dates)
    out = pivot.reindex(idx).sort_index().ffill().reindex(dates)
    return out


def _valuation_panel(
    conn: sqlite3.Connection, dates: pd.DatetimeIndex, stocks: list[str], field: str
) -> pd.DataFrame:
    placeholders = ",".join("?" for _ in stocks)
    df = pd.read_sql_query(
        f"SELECT date, symbol, {field} FROM valuations WHERE symbol IN ({placeholders})",
        conn, params=stocks,
    )
    df["date"] = pd.to_datetime(df["date"])
    df[field] = pd.to_numeric(df[field], errors="coerce")
    pivot = df.pivot_table(index="date", columns="symbol", values=field, aggfunc="last").reindex(columns=stocks)
    return pivot.reindex(pivot.index.union(dates)).sort_index().ffill().reindex(dates)


def _compute_classic(
    frames: dict[str, Any], conn: sqlite3.Connection
) -> dict[str, pd.DataFrame]:
    dates = frames["close_raw"].index
    symbols = list(frames["close_raw"].columns)
    inst = frames["instruments"]
    stock_cols = [s for s in symbols if str(inst.loc[inst["symbol"] == s, "asset_type"].iloc[0]) == "stock"]
    etf_cols = [s for s in symbols if s not in stock_cols]
    close = frames["close_raw"]
    pct = frames["pct_chg"] / 100.0
    amount = frames["amount"].astype(float)
    index_close = frames["index_close"]["000300"].reindex(dates).astype(float)
    mkt = index_close.pct_change()
    out: dict[str, pd.DataFrame] = {}
    # --- price / risk factors for all 56 ---
    out["mom_12_1"] = close.shift(21) / close.shift(252) - 1.0
    out["rev_1m"] = -(close / close.shift(20) - 1.0)
    out["max_ret_20"] = pct.rolling(20, min_periods=20).max()
    cov250 = pct.rolling(250, min_periods=200).cov(mkt)
    var250 = mkt.rolling(250, min_periods=200).var()
    out["beta_250"] = cov250.div(var250, axis=0)
    beta60 = pct.rolling(60, min_periods=40).cov(mkt).div(mkt.rolling(60, min_periods=40).var(), axis=0)
    resid = pct.sub(beta60.mul(mkt, axis=0))
    out["ivol_60"] = resid.rolling(60, min_periods=40).std() * np.sqrt(252.0)
    out["amihud_20"] = (pct.abs() / amount.where(amount > 0)).rolling(20, min_periods=20).mean() * 1e9
    # --- stock-only fundamental/valuation factors (PIT) ---
    rev = _pit_fundamental_panel(conn, dates, stock_cols, "revenue_cum")
    npf = _pit_fundamental_panel(conn, dates, stock_cols, "net_profit_cum")
    ocf = _pit_fundamental_panel(conn, dates, stock_cols, "ocf_cum")
    debt = _pit_fundamental_panel(conn, dates, stock_cols, "debt_ratio")
    divy = _pit_fundamental_panel(conn, dates, stock_cols, "dividend_yield")
    pe = _valuation_panel(conn, dates, stock_cols, "pe_ttm")
    pb = _valuation_panel(conn, dates, stock_cols, "pb")
    ps = _valuation_panel(conn, dates, stock_cols, "ps_ttm")
    mcap = _valuation_panel(conn, dates, stock_cols, "total_market_cap")
    empty = pd.DataFrame(np.nan, index=dates, columns=symbols, dtype=float)
    def place(panel_stock: pd.DataFrame) -> pd.DataFrame:
        frame = empty.copy()
        frame.loc[:, stock_cols] = panel_stock.reindex(index=dates, columns=stock_cols)
        return frame
    out["size_logcap"] = place(np.log(mcap.where(mcap > 0)))
    out["ep"] = place((1.0 / pe).where(pe > 0))
    out["bp"] = place((1.0 / pb).where(pb > 0))
    out["sp"] = place((1.0 / ps).where(ps > 0))
    out["accruals"] = place((npf - ocf) / rev.where(rev > 0))
    out["net_margin"] = place(npf / rev.where(rev > 0))
    out["ocf_margin"] = place(ocf / rev.where(rev > 0))
    out["debt_ratio"] = place(debt)
    out["dividend_yield"] = place(divy)
    out["turnover_20"] = place(amount[stock_cols].rolling(20, min_periods=20).mean() / mcap.where(mcap > 0))
    return out


def compute_classic_library(
    root: str | Path | None = None,
    *,
    as_of: str = "2026-12-21",
    use_cache: bool = True,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    settings = load_settings(root)
    paths = settings["paths"]
    reports = paths.reports_dir
    cache_path = reports / "classic_factors_library.json"
    if use_cache and cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if str(cached.get("meta", {}).get("as_of")) == str(as_of):
                return cached
        except Exception:
            pass
    log("[classic] 计算文献经典因子（动量/反转/MAX/Beta/IVOL/Amihud/规模/价值/应计/保证金）...")
    frames = load_market_frames(paths.db_path, settings, as_of=as_of)
    conn = sqlite3.connect(paths.db_path)
    try:
        vals = _compute_classic(frames, conn)
    finally:
        conn.close()
    close_tr = frames["close_raw"] * 1.0  # close_raw is total-return index in market frames
    # Build total-return close explicitly from pct_chg to be safe.
    pct = frames["pct_chg"] / 100.0
    close_tr = (1.0 + pct.fillna(0.0)).cumprod()
    fwd = close_tr.shift(-5) / close_tr - 1.0
    dates = frames["close_raw"].index
    inst = frames["instruments"]
    stock_cols = [s for s in frames["close_raw"].columns if str(inst.loc[inst["symbol"] == s, "asset_type"].iloc[0]) == "stock"]
    etf_cols = [s for s in frames["close_raw"].columns if s not in stock_cols]
    week_series = pd.Series(dates, index=dates).groupby(dates.to_period("W-FRI")).max()
    week_ends = pd.DatetimeIndex(week_series.values)
    week_ends = week_ends[(week_ends >= pd.Timestamp("2021-01-04")) & (week_ends <= pd.Timestamp(as_of))]
    ic_rows: list[dict[str, Any]] = []
    factors: list[dict[str, Any]] = []
    for idx, spec in enumerate(CLASSIC_DEFS, 1):
        name = spec["name"]
        val = vals[name]
        has_stock = val[stock_cols].notna().any().any()
        has_etf = val[etf_cols].notna().any().any()
        ic_stock = _evaluate_factor(val[stock_cols], fwd[stock_cols], week_ends) if has_stock else None
        ic_etf = _evaluate_factor(val[etf_cols], fwd[etf_cols], week_ends) if has_etf else None
        if ic_stock:
            ic_rows.append({"name": name, "asset_type": "stock", **ic_stock})
        if ic_etf:
            ic_rows.append({"name": name, "asset_type": "etf", **ic_etf})
        factors.append(
            {
                "id": f"lit_{name}",
                "code": f"LIT-{idx:02d}",
                "label": spec["label"],
                "family": "classic",
                "family_label": "文献经典因子（可解释扩展）",
                "subfamily": spec["subfamily"],
                "subfamily_label": {"momentum": "动量", "reversal": "反转", "risk": "风险", "liquidity": "流动性", "size": "规模", "value": "价值", "quality": "质量"}.get(spec["subfamily"], spec["subfamily"]),
                "formula": spec["formula"],
                "source": "经典资产定价/因子文献的本地简化实现",
                "direction": spec["direction"],
                "direction_label": ("文献假设正向；待本地IC检验" if spec["direction"] > 0 else "文献假设反向（越高越差）；待本地IC检验"),
                "kind": "文献因子（日频计算 → 周频5日Rank IC）",
                "meaning": spec["meaning"],
                "data_fields": spec["fields"],
                "hint": spec["meaning"],
                "fmt": "number",
                "core_stock_pct": 0.0, "core_etf_pct": 0.0,
                "fullmarket_stock_pct": 0.0, "fullmarket_etf_pct": 0.0,
                "in_core_stock": False, "in_core_etf": False,
                "in_fullmarket_stock": False, "in_fullmarket_etf": False,
                "reference_role": "",
                "literature_ids": spec["literature_ids"],
                "status": "候选（文献经典因子本地简化实现；仅IC诊断；未入评分）",
                "ic_stock": ic_stock,
                "ic_etf": ic_etf,
            }
        )
    payload = to_native(
        {
            "meta": {
                "title": "文献经典因子（16个）",
                "as_of": as_of,
                "generated_at": now_iso(),
                "n_factors": len(factors),
                "source": "Fama-French / Jegadeesh-Titman / Carhart / Sloan / Novy-Marx / Amihud / Ang / Bali / Frazzini-Pedersen / Datar 等经典文献的本地简化实现；具体映射见 literature 字段。",
                "method": "价格/风险/流动性因子覆盖核心56（股+ETF）；PIT财务/估值因子覆盖27只个股：只用公告日严格早于信号日的最近一期财报（notice_date+1天生效），估值用当日快照历史；AMIHUD×1e9；ACCRUALS为(归母净利−经营现金流)/营收的简化代理，非Sloan原版总资产应计；BETA/IVOL相对沪深300；股息率覆盖有限。",
                "evaluation": {
                    "frequency": "weekly", "start": "2021-01-04", "end": as_of, "horizon_days": 5,
                    "ic": "Spearman Rank IC（未来5日总收益）；股票(27)/ETF(29)分别计算；仅stock的因子ETF为null。",
                    "caveat": "简化代理、未行业/市值中性、未做多重检验/样本外；27只股票横截面很小；文献方向不一定在A股/本样本成立。",
                },
            },
            "factors": factors,
            "ic_rows": ic_rows,
        }
    )
    write_json(cache_path, payload)
    pd.DataFrame(ic_rows).to_csv(reports / "classic_factors_ic.csv", index=False, encoding="utf-8-sig")
    log(f"[classic] 完成：{len(factors)} 个文献经典因子，IC行 {len(ic_rows)}")
    return payload
