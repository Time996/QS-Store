"""Audit the existing factor evidence and expose redundancy before any new search.

The module deliberately does not regenerate factor values.  It turns the already
published ``factors.csv`` / ``factor_years.csv`` into an explicit decision table:
which factor has a statistically credible economic spread, which is stable out
of sample, and which candidates are near-duplicates of each other.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import CROSSMARKET, OUT, ROOT


def add_flags(factors: pd.DataFrame) -> pd.DataFrame:
    """Add explicit audit flags and a coarse status column."""
    d = factors.copy()
    for col in ("ic_adjusted_p", "high_adjusted_p", "size_adj_adjusted_p"):
        if col not in d:
            raise ValueError(f"Missing audit column: {col}")
    d["ic_significant"] = d["ic_adjusted_p"] < 0.05
    d["high_significant"] = d["high_adjusted_p"] < 0.05
    d["size_significant"] = d["size_adj_adjusted_p"] < 0.05
    d["stable"] = d["years_positive"] >= 5
    d["recent_positive"] = d["recent"] > 0
    d["passes_economic"] = d["high_significant"] & d["size_significant"]
    d["candidate"] = (d["passes_economic"] & d["stable"] & d["recent_positive"]
                      & (d["coverage"] >= 0.8))
    d["watch"] = (~d["candidate"] & d["recent_positive"]
                  & ((d["high_adjusted_p"] < 0.10) | (d["size_adj_adjusted_p"] < 0.10)))
    d["status"] = np.select(
        [d["candidate"], d["watch"]],
        ["candidate", "watch"],
        default="weak",
    )
    return d


def yearly_stability(years: pd.DataFrame) -> pd.DataFrame:
    """Per factor/horizon stability from the published annual panel."""
    required = {"factor", "horizon", "date", "rank_ic", "high", "size_adj"}
    if not required.issubset(years.columns):
        raise ValueError("Year panel is missing required columns")
    g = years.groupby(["factor", "horizon"], sort=True)
    return pd.DataFrame({
        "ic_years": g["rank_ic"].count(),
        "ic_year_mean": g["rank_ic"].mean(),
        "ic_year_std": g["rank_ic"].std(ddof=1),
        "ic_pos_years": g["rank_ic"].apply(lambda s: int((s > 0).sum())),
        "high_pos_years": g["high"].apply(lambda s: int((s > 0).sum())),
        "size_pos_years": g["size_adj"].apply(lambda s: int((s > 0).sum())),
    }).reset_index()


def _peer_correlation(years: pd.DataFrame, horizon: int) -> pd.DataFrame:
    part = years[years["horizon"] == horizon]
    if part.empty:
        return pd.DataFrame()
    panel = part.pivot(index="date", columns="factor", values="rank_ic")
    return panel.corr(min_periods=3)


def _clusters(corr: pd.DataFrame, threshold: float) -> dict[str, int]:
    factors = list(corr.index)
    parent = {f: f for f in factors}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, a in enumerate(factors):
        for b in factors[i + 1:]:
            v = corr.loc[a, b]
            if np.isfinite(v) and abs(v) >= threshold and find(a) != find(b):
                parent[find(b)] = find(a)
    roots = sorted({find(f) for f in factors})
    # Stable cluster number, largest cluster first.
    counts = {r: sum(1 for f in factors if find(f) == r) for r in roots}
    order = sorted(roots, key=lambda r: (-counts[r], r))
    return {f: order.index(find(f)) + 1 for f in factors}


def redundancy(years: pd.DataFrame, threshold: float = 0.7) -> pd.DataFrame:
    """Within-horizon redundancy of factors from their annual IC paths.

    This is a diagnostic on the *evidence* path, not a claim that two raw
    signals have the same correlation every day.  It is deliberately cheap:
    it catches clusters that are obviously repeated before anyone spends more
    data/looks on them.
    """
    records = []
    for horizon in sorted(years["horizon"].dropna().unique()):
        if horizon not in (5, 20):
            continue
        corr = _peer_correlation(years, int(horizon))
        if corr.empty:
            continue
        clusters = _clusters(corr, threshold)
        for f in corr.index:
            peers = corr.loc[f].drop(index=f).dropna()
            peer = peers.abs().idxmax() if len(peers) else ""
            records.append({
                "factor": f,
                "horizon": int(horizon),
                "cluster": clusters[f],
                "cluster_size": sum(1 for x in clusters.values() if x == clusters[f]),
                "max_abs_ic_corr": float(peers.abs().max()) if len(peers) else np.nan,
                "most_correlated_peer": peer,
            })
    return pd.DataFrame(records)


def build(factors: pd.DataFrame, years: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    flags = add_flags(factors)
    stability = yearly_stability(years)
    report = flags.merge(stability, on=["factor", "horizon"], how="left", validate="one_to_one")
    red = redundancy(years)
    report = report.merge(red, on=["factor", "horizon"], how="left", validate="one_to_one")
    # 20d vs 5d decay (positive means the longer horizon keeps the sign).
    for col in ("high", "ic", "size_adj"):
        wide = report.pivot(index="factor", columns="horizon", values=col)
        if {5, 20}.issubset(wide.columns):
            ratio = wide[20] / wide[5].replace(0, np.nan)
            report[f"{col}_20_over_5"] = report["factor"].map(ratio)
    summary = {
        "rows": int(len(report)),
        "factors": int(report["factor"].nunique()),
        "horizons": sorted(int(x) for x in report["horizon"].unique()),
        "candidates": int(report["candidate"].sum()),
        "watch": int(report["watch"].sum()),
        "candidate_names": sorted(report.loc[report["candidate"], "factor"].unique().tolist()),
        "by_horizon": {},
    }
    for h, g in report.groupby("horizon"):
        summary["by_horizon"][str(int(h))] = {
            "rows": int(len(g)),
            "ic_significant": int(g["ic_significant"].sum()),
            "high_significant": int(g["high_significant"].sum()),
            "size_significant": int(g["size_significant"].sum()),
            "candidates": int(g["candidate"].sum()),
            "clusters": int(g["cluster"].dropna().nunique()),
        }
    return report, red, summary


def markdown(report: pd.DataFrame, summary: dict) -> str:
    def table(d: pd.DataFrame, cols: list[str]) -> str:
        cols = [c for c in cols if c in d.columns]
        if d.empty:
            return "（无）\n"
        s = d[cols].copy()
        for c in s.select_dtypes(include=[np.number]).columns:
            s[c] = s[c].round(4)
        head = "| " + " | ".join(cols) + " |\n|" + "|".join(["---"] * len(cols)) + "|\n"
        return head + "\n".join("| " + " | ".join(map(str, row)) + " |" for row in s.itertuples(index=False))

    lines = [
        "# 因子体检：现有证据先过关，再谈新增",
        "",
        "生成方式：`python -X utf8 -m quantlab.factorlab.health`。"
        "输入是已发布的 `factors.csv` 与 `factor_years.csv`，不重新生成因子值。",
        "",
        "## 结论",
        "",
        f"- 检验记录：**{summary['rows']}** 行，**{summary['factors']}** 个因子，期限 {summary['horizons']}。",
        f"- 通过全部经济/稳定性/覆盖门槛的候选：**{summary['candidates']}** 个"
        f"（{', '.join(summary['candidate_names']) or '无'}）；观察名单 {summary['watch']} 行。",
        "- 高 IC 不等于高分组有收益；判断以高分组、同市值调整、稳定性和近期同时通过为准。",
        "",
        "## 分期限汇总",
        "",
        "| 期限 | 记录 | IC校正显著 | 高分组校正显著 | 同市值校正显著 | 候选 | 冗余簇 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for h, s in summary["by_horizon"].items():
        lines.append(f"| {h}日 | {s['rows']} | {s['ic_significant']} | {s['high_significant']} "
                     f"| {s['size_significant']} | {s['candidates']} | {s['clusters']} |")
    lines += ["", "## 高分组最强的因子（按20日/5日）", ""]
    for h in (20, 5):
        lines += [f"### {h}日高分组", "",
                  table(report[report.horizon == h].sort_values("high", ascending=False).head(10),
                        ["factor", "family", "ic", "high", "size_adj", "high_adjusted_p",
                         "size_adj_adjusted_p", "years_positive", "recent", "status", "cluster"]), ""]
    lines += ["## 冗余簇（按年度IC路径的相关性，阈值0.7）", ""]
    red = report.dropna(subset=["cluster"]).sort_values(["horizon", "cluster", "factor"])
    for h in (20, 5):
        part = red[red.horizon == h]
        if part.empty:
            continue
        lines += [f"### {h}日", ""]
        for cid, g in part.groupby("cluster"):
            names = ", ".join(g.factor.tolist())
            lines.append(f"- 簇{cid}（{len(g)}个）：{names}")
        lines.append("")
    lines += [
        "## 使用规则",
        "",
        "1. `status=candidate` 才算通过第一阶段；当前若为0，不得把任何现有因子称为新增 alpha。",
        "2. `watch` 只代表值得复核，不进入组合或白名单。",
        "3. 同一冗余簇只保留一个代表；不得把相关因子重复加到模型里虚增“因子数量”。",
        "4. 新因子必须再做增量检验、成本/容量、独立留出；本页不替代这些步骤。",
        "",
        "## 明细",
        "",
        "- `factor_health.csv`：逐因子标志、年度稳定性、冗余簇。",
        "- `factor_clusters.csv`：冗余簇与年度IC路径相关。",
        "",
    ]
    return "\n".join(lines) + "\n"


def run(reports: Path, out: Path) -> dict:
    reports = Path(reports)
    out = Path(out)
    factors = pd.read_csv(reports / "factors.csv")
    years = pd.read_csv(reports / "factor_years.csv")
    report, red, summary = build(factors, years)
    out.mkdir(parents=True, exist_ok=True)
    report.to_csv(out / "factor_health.csv", index=False, float_format="%.6g")
    red.to_csv(out / "factor_clusters.csv", index=False, float_format="%.6g")
    (out / "FACTOR_HEALTH.md").write_text(markdown(report, summary), encoding="utf8")
    return summary


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports", type=Path, default=CROSSMARKET)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args(argv)
    summary = run(args.reports, args.out)
    print(summary)


if __name__ == "__main__":
    main()
