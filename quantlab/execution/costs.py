"""Transaction-cost and capacity model (linear commission + square-root impact).

Linear buy 7.5bp / sell 12.5bp = v2 legacy convention (sell includes stamp duty).
Impact is a square-root participation model: k_bp * sqrt(|trade_value| / ADV).
`max_participation` is a hard capacity cap: trade_value <= ADV * max_participation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CostModel:
    buy_bp: float = 7.5
    sell_bp: float = 12.5
    impact_k_bp: float = 20.0
    max_participation: float = 0.10
    impact_exponent: float = 0.5


def linear_bps(side: str, model: CostModel | None = None) -> float:
    m = model or CostModel()
    if side not in ("buy", "sell"): raise ValueError("side must be buy/sell")
    return m.buy_bp if side == "buy" else m.sell_bp


def impact_bps(trade_value: float, adv: float, model: CostModel | None = None) -> float:
    m = model or CostModel(); adv = max(float(adv), 1e-9); p = abs(float(trade_value)) / adv
    if p <= 0: return 0.0
    return float(m.impact_k_bp * (p ** m.impact_exponent))


def max_trade_value(adv: float, model: CostModel | None = None) -> float:
    m = model or CostModel(); return max(float(adv), 0.0) * m.max_participation


def trade_cost(trade_value: float, adv: float, side: str = "buy", model: CostModel | None = None) -> dict:
    m = model or CostModel(); tv = abs(float(trade_value)); adv = max(float(adv), 1e-9)
    lin = linear_bps(side, m); imp = impact_bps(tv, adv, m); total_bps = lin + imp
    participation = tv / adv; cap = max_trade_value(adv, m)
    return {"side": side, "trade_value": round(tv, 2), "adv": round(adv, 2), "participation": round(participation, 4),
            "linear_bps": round(lin, 2), "impact_bps": round(imp, 2), "total_bps": round(total_bps, 2),
            "total_cost_cny": round(tv * total_bps / 10000.0, 2), "capacity_ok": bool(tv <= cap + 1e-9),
            "max_trade_value": round(cap, 2)}
