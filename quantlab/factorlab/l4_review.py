"""Robustness review for the L4 daily-open value ledger.

Uses only published L4 execution outputs.  Adds calendar-year returns, a
double-fee stress, and a paired block bootstrap against the equal-weight
benchmark.  It does not claim incremental alpha, minute execution or a true
forward holdout; those remain explicit blockers.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import OUT
from .l4 import CAPITAL

PRIMARY = ("value", "book_yield")
BLOCK = 6
REPS = 4999
SEED = 19


def calendar_returns(nav: pd.Series) -> pd.Series:
    x = nav.astype(float).sort_index()
    g = x.groupby(x.index.year)
    out = {}
    for year, part in g:
        prev = x[x.index < part.index[0]]
        base = float(prev.iloc[-1]) if len(prev) else 1.0
        out[year] = float(part.iloc[-1] / base - 1.0) if len(part) else np.nan
    return pd.Series(out, name="return")


def fee_stress(nav: pd.Series, fees: pd.Series, capital: float = CAPITAL) -> dict:
    """Approximate what happens if every realized fee is doubled/tripled."""
    x0 = nav.astype(float).sort_index()
    f0 = fees.astype(float).reindex(x0.index).ffill().fillna(0.0)
    x = pd.concat([pd.Series([1.0]), x0.reset_index(drop=True)], ignore_index=True)
    f = pd.concat([pd.Series([0.0]), f0.reset_index(drop=True)], ignore_index=True)
    daily_fee = f.diff().fillna(0.0) / capital
    r = x.pct_change().fillna(0.0)
    gross = r + daily_fee
    result = {}
    for m in (1, 2, 3):
        net = gross - m * daily_fee
        n = (1.0 + net).cumprod()
        result[str(m)] = dict(annual=float(n.iloc[-1] ** (252.0 / max(1, len(n) - 1)) - 1.0),
                              mdd=float((n / n.cummax() - 1.0).min()),
                              total=float(n.iloc[-1] - 1.0))
    return result


def paired_monthly(daily: pd.DataFrame, benchmark: pd.DataFrame) -> pd.DataFrame:
    """Trade-date-aligned monthly returns: L4 nav vs same-open equal-weight benchmark."""
    rows = []
    for factor, g in daily.groupby("factor"):
        g = g.set_index("date").sort_index()
        b = benchmark.set_index("date").sort_index()
        dates = [d for d in b.index if d in g.index]
        # benchmark[d] is the return from d's open to the next benchmark date's open
        for i, d in enumerate(dates):
            if i + 1 >= len(dates):
                break
            nxt = dates[i + 1]
            r = g.loc[nxt, "nav"] / g.loc[d, "nav"] - 1.0
            rows.append(dict(date=d, factor=factor, ret=float(r), benchmark=float(b.loc[d, "benchmark"])))
    out = pd.DataFrame(rows)
    if not out.empty:
        out["excess"] = out["ret"] - out["benchmark"]
    return out


def block_bootstrap(excess: np.ndarray, block: int = BLOCK, reps: int = REPS,
                    seed: int = SEED) -> dict:
    x = np.asarray(excess, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return {}
    rng = np.random.default_rng(seed)
    blocks = max(1, n // block)
    starts = np.arange(0, max(1, n - block + 1)) if n > 1 else np.arange(1)
    means = np.empty(reps)
    for i in range(reps):
        choose = rng.choice(starts, size=blocks, replace=True)
        sampled = np.concatenate([x[s:s + block] for s in choose])[:n]
        means[i] = sampled.mean()
    lo, hi = np.quantile(means, [0.025, 0.975])
    return dict(n=int(n), mean=float(x.mean()), lo=float(lo), hi=float(hi),
                p_two=float((1 + np.sum(means <= 0)) / (reps + 1)) * 2,
                block=int(block), reps=int(reps))


def run(out: Path = OUT) -> dict:
    out = Path(out)
    daily = pd.read_csv(out / "l4_execution.csv")
    daily["date"] = pd.to_datetime(daily["date"])
    bench = pd.read_csv(out / "l4_execution_benchmark.csv")
    bench["date"] = pd.to_datetime(bench["date"])
    rows = []
    for factor in PRIMARY:
        g = daily[daily["factor"] == factor].set_index("date").sort_index()
        nav = g["nav"]
        aug = pd.concat([pd.Series([1.0]), nav.reset_index(drop=True)], ignore_index=True)
        r = aug.pct_change().dropna()
        ann = float(aug.iloc[-1] ** (252.0 / len(r)) - 1.0)
        vol = float(r.std(ddof=1) * np.sqrt(252.0))
        sharpe = float((r.mean() - 0.015 / 252.0) / r.std(ddof=1) * np.sqrt(252.0))
        peak = np.maximum.accumulate(aug.to_numpy())
        mdd = float((aug.to_numpy() / peak - 1.0).min())
        cy = calendar_returns(nav)
        fr = fee_stress(nav, g["fees"])
        pair = paired_monthly(daily[daily["factor"] == factor], bench)
        ex = pair["excess"].to_numpy(dtype=float)
        boot = block_bootstrap(ex, block=BLOCK, reps=REPS)
        rows.append(dict(factor=factor, annual=ann, vol=vol, sharpe=sharpe, mdd=mdd,
                         total=float(aug.iloc[-1] - 1.0), fees=float(g["fees"].iloc[-1]),
                         turnover=float(g["turnover"].iloc[-1]),
                         fee2=fr["2"]["annual"], fee2_mdd=fr["2"]["mdd"],
                         months=len(pair), mean_monthly_excess=float(ex.mean()) if len(ex) else np.nan,
                         boot_lo=boot.get("lo", np.nan), boot_hi=boot.get("hi", np.nan),
                         boot_p=boot.get("p_two", np.nan),
                         years=", ".join(f"{y}:{v:.1%}" for y, v in cy.items())))
    detail = pd.DataFrame(rows)
    # monthly paired detail for reproducibility
    monthly = []
    for factor in PRIMARY:
        monthly.append(paired_monthly(daily[daily["factor"] == factor], bench).assign(factor=factor))
    if monthly:
        pd.concat(monthly, ignore_index=True).to_csv(out / "l4_review_monthly.csv", index=False, float_format="%.6g")
    detail.to_csv(out / "l4_review_summary.csv", index=False, float_format="%.6g")
    (out / "L4_REVIEW.md").write_text(markdown(detail), encoding="utf8")
    return detail.to_dict(orient="records")


def markdown(d: pd.DataFrame) -> str:
    lines = [
        "# L4 稳健性复核：费用压力、分年与区块重抽",
        "",
        "基于 `l4_execution.csv`（次日开盘现金账本，2020-05至2026-12）的已发布结果；**不引入新调参、不引入新因子**。",
        "",
        "## 1. 分年与费用压力",
        "",
        "| 组合 | 净年化 | Sharpe | MDD | 双倍费用年化 | 双倍费用MDD | 分年（净） |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in d.itertuples(index=False):
        lines.append(f"| {r.factor} | {r.annual:.1%} | {r.sharpe:.2f} | {r.mdd:.1%} | "
                     f"{r.fee2:.1%} | {r.fee2_mdd:.1%} | {r.years} |")
    lines += [
        "",
        "费用压力按已实现费用（`fees`）的每日增量近似加倍/三倍；不改变成交约束。",
        "",
        "## 2. 配对月度超额：6个月区块重抽",
        "",
        "| 组合 | 月数 | 月均超额 | 95%区间（月均） | 单侧/双侧p |",
        "|---|---:|---:|---|---:|",
    ]
    for r in d.itertuples(index=False):
        lines.append(f"| {r.factor} | {r.months} | {r.mean_monthly_excess:.2%} | "
                     f"[{r.boot_lo:.2%}, {r.boot_hi:.2%}] | {r.boot_p:.3f} |")
    lines += [
        "",
        "基准为同一开盘换仓的合格股票等权组合，未计费用；L4组合已扣费。区块重抽使用6个月区块、4,999次、种子19。",
        "这只是对已看过的单一历史路径的配对不确定性描述，**不校正全部因子/参数搜索**。",
        "",
        "## 3. 结论边界",
        "",
        "- `value` 仍是相对最强候选；但样本内13个候选的 BH 校正 p≈0.22；",
        "- 分钟参与率/10:10执行、与 `network` 同批增量、独立未来留出仍未完成；",
        "- 因此 **L4 仍未通过**，不进入 whitelist、不改生产；",
        "- 下一步必须先拿到同批 network 逐股评分、分钟容量缓存和未来留出数据；在此之前不继续开新因子。",
        "",
        "## 复跑",
        "",
        "```bash",
        "python -X utf8 -m quantlab.factorlab.l4_review",
        "```",
        "",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args(argv)
    print(run(args.out))


if __name__ == "__main__":
    main()
