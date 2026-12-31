"""L4 feasibility pilot for PIT value candidates.

This is deliberately *not* the final L4 gate.  It uses the monthly screen's
close-to-close next-20-session label, equal-weight top-100, historical brokerage
charges and a 1% 20-day-ADV capacity cap.  It does NOT model next-open/intraday
execution, T+1/limit-up/down, the full minute-capacity engine, the existing
``network`` model's incremental information, or an untouched holdout.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..brokerage import charges
from ..timing.execution import Assumptions
from . import CURATED, OUT
from .pit import add_factors, load_monthly

PRIMARY = ("book_yield", "value")
TOP_N = 100
CAPITAL = 10_000_000.0
ADV_CAP = 0.01


def _metrics(r: pd.DataFrame, col: str = "net") -> dict:
    x = r[col].to_numpy(dtype=float)
    nav = np.cumprod(1.0 + x)
    n = len(x)
    ann = nav[-1] ** (12.0 / n) - 1.0 if n else np.nan
    vol = x.std(ddof=1) * np.sqrt(12.0) if n > 1 else np.nan
    sharpe = ((x.mean() - 0.015 / 12.0) / x.std(ddof=1) * np.sqrt(12.0)
              if n > 1 and x.std(ddof=1) > 0 else np.nan)
    peak = np.maximum.accumulate(nav)
    return dict(months=n, annual=float(ann), vol=float(vol), sharpe=float(sharpe),
                mdd=float((nav / peak - 1.0).min()), total=float(nav[-1] - 1.0))


def simulate(panel: pd.DataFrame, factor: str, top_n: int = TOP_N,
             capital: float = CAPITAL, adv_cap: float = ADV_CAP) -> pd.DataFrame:
    """Monthly equal-weight top-N book with fees and an ADV cap.

    ``panel`` must contain date, code, fwd20, industry, adv20 and ``factor``.
    Returns one row per rebalance month with gross/net return, cost and turnover.
    """
    if panel.empty or factor not in panel:
        raise ValueError("Missing panel/factor")
    cfg = Assumptions(capital=capital)
    prev: dict[str, float] = {}
    rows = []
    for dt, g in panel.groupby("date", sort=True):
        g = g.dropna(subset=[factor, "fwd20"]).copy()
        pick = g.nlargest(top_n, factor)
        if len(pick) < top_n:
            continue
        target = {}
        for r in pick.itertuples(index=False):
            w = 1.0 / top_n
            cap = adv_cap * float(r.adv20) / capital
            target[str(r.code)] = max(0.0, min(w, cap))
        cash = 1.0 - sum(target.values())
        gross = sum(target[c] * float(pick.loc[pick["code"] == c, "fwd20"].iloc[0]) for c in target)
        cost = 0.0
        for c in set(target) | set(prev):
            old = prev.get(c, 0.0)
            new = target.get(c, 0.0)
            delta = (new - old) * capital
            if abs(delta) <= 1e-9:
                continue
            row = g.loc[g["code"] == c]
            adv = float(row["adv20"].iloc[0]) if len(row) else 50_000_000.0
            cost += charges(delta, max(adv, 1.0), dt, cfg).total
        turnover = sum(abs(target.get(c, 0.0) - prev.get(c, 0.0)) for c in set(target) | set(prev))
        net = gross - cost / capital
        rows.append(dict(date=dt, factor=factor, gross=float(gross), net=float(net),
                         cost=float(cost), turnover=float(turnover), cash=float(cash),
                         n=top_n, benchmark=float(g.dropna(subset=["fwd20"])["fwd20"].mean())))
        prev = target
    out = pd.DataFrame(rows)
    if not out.empty:
        out["nav"] = (1.0 + out["net"]).cumprod()
        out["benchmark_nav"] = (1.0 + out["benchmark"]).cumprod()
    return out


def summarize(out: pd.DataFrame) -> dict:
    if out.empty:
        return {}
    result = {"months": len(out), "gross": _metrics(out, "gross"),
              "net": _metrics(out, "net"), "benchmark": _metrics(out, "benchmark"),
              "cost": float(out["cost"].sum()), "turnover_mean": float(out["turnover"].mean()),
              "hit_rate": float((out["net"] > out["benchmark"]).mean())}
    for name, lo, hi in (("y2020_2023", "2020-01-01", "2023-12-31"),
                         ("y2024_2026", "2024-01-01", "2026-12-31")):
        part = out[(out["date"] >= lo) & (out["date"] <= hi)]
        result[name] = _metrics(part, "net") if len(part) else {}
    return result


def markdown(all_results: dict[str, dict], detail: pd.DataFrame) -> str:
    def row(name: str, s: dict) -> str:
        n = s.get("net", {}); g = s.get("gross", {}); b = s.get("benchmark", {})
        return (f"| {name} | {g.get('annual', np.nan):.1%} | {n.get('annual', np.nan):.1%} "
                f"| {b.get('annual', np.nan):.1%} | {n.get('sharpe', np.nan):.2f} "
                f"| {n.get('mdd', np.nan):.1%} | {s.get('cost', 0)/1e4:.1f}万 "
                f"| {s.get('turnover_mean', np.nan):.1%} | {s.get('hit_rate', np.nan):.1%} |")

    lines = [
        "# L4 可行性 pilot：PIT `book_yield` / `value` 前100组合",
        "",
        "**这不是最终 L4 通过结论。** 这是把 L3 的月度筛查信号接上**历史费率、1% 20日平均成交额上限、100只等权月调仓**的可行性回放；"
        "尚未使用完整分钟执行/涨跌停/T+1，也没有做与现有 `network` 模型的增量检验或独立留出。",
        "",
        "## 口径",
        "",
        "- 样本：2020-2026，月末最后一个交易日信号；79个有20日标签的月度截面；",
        "- 选择：按 `book_yield` 或 `value` 当期**原始值**取前100（未做行业内选择）；",
        "- 收益：月末到下月20个交易日收盘到收盘（筛查口径）；",
        "- 成本：`brokerage.charges`（万1.5全佣、最低5元、历史过户/印花税、5bp滑点、20bp√冲击）；",
        "- 容量：单只目标权重不超过1%的20日平均成交额；本次1000万、单只约10万元，上限基本不约束；",
        "- 基准：每月全部合格股票等权；",
        "- 未计：次日开盘/10:10分单、T+1/涨跌停/停牌、行业中性、产品费、真实分钟参与率。**这些必须留给完整L4。**",
        "",
        "## 结果",
        "",
        "| 组合 | 毛年化 | 净年化 | 基准年化 | 净Sharpe | 净MDD | 累计费用 | 月均换手 | 跑赢月占比 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, s in all_results.items():
        lines.append(row(name, s))
    lines += ["", "### 分阶段（净，年度化）", "",
              "| 组合 | 2020-2023 | 2024-2026 |", "|---|---:|---:|"]
    for name, s in all_results.items():
        a = s.get("y2020_2023", {}); b = s.get("y2024_2026", {})
        lines.append(f"| {name} | {a.get('annual', np.nan):.1%} | {b.get('annual', np.nan):.1%} |")
    lines += [
        "",
        "## 怎么读",
        "",
        "- 这是 **pilot / 可行性**：费用后仍为正、value 组名义上跑过等权基准；但并不等于已验证。",
        "- 因子来自13个PIT因子的首轮筛查，`screen_pass=0`；`value` 的 `high_adj_p_bh` 约0.22，BH未通过。"
        "如果因为这张L4结果把 `value` 选中，就是再次用同一段历史做选择；必须做独立留出/前瞻。",
        "- 与现有 `network` 模型不可直接相加或比较：样本、因子源、组合规则、执行口径不同；增量检验尚未做。",
        "- 未做T+1/涨跌停/开盘执行，nominal return 可能偏乐观；下一步必须走完整执行与容量。",
        "",
        "## 下一步（晋升前必须）",
        "",
        "1. 完整分钟/开盘执行、T+1、涨跌停、停牌、整手；",
        "2. 与现有 `network` 模型做同一批股票的增量检验；",
        "3. 锁定留出/前瞻：2026-12-11 之后不参与选择；",
        "4. 年度滚动、区块重抽、多重检验；",
        "5. 做空/行业/风格归因；不通过就淘汰。",
        "",
        "## 复跑",
        "",
        "```bash",
        "python -X utf8 -m quantlab.factorlab.l4",
        "```",
        "",
    ]
    return "\n".join(lines) + "\n"


def run(curated: Path = CURATED, out: Path = OUT, top_n: int = TOP_N,
        capital: float = CAPITAL) -> dict:
    curated = Path(curated); out = Path(out)
    d = load_monthly(curated)["panel"].dropna(subset=["fwd20"]).copy()
    add_factors(d)
    details = []
    results = {}
    for factor in PRIMARY:
        s = simulate(d, factor, top_n=top_n, capital=capital)
        results[factor] = summarize(s)
        details.append(s)
    detail = pd.concat(details, ignore_index=True)
    out.mkdir(parents=True, exist_ok=True)
    detail.to_csv(out / "l4_pilot.csv", index=False, float_format="%.6g")
    (out / "L4_PILOT.md").write_text(markdown(results, detail), encoding="utf8")
    return results


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--curated", type=Path, default=CURATED)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--top-n", type=int, default=TOP_N)
    p.add_argument("--capital", type=float, default=CAPITAL)
    args = p.parse_args(argv)
    print(run(args.curated, args.out, args.top_n, args.capital))


if __name__ == "__main__":
    main()
