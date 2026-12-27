from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from .backtest import weekly_signal_dates
from .scoring import FACTOR_META
from .utils import finite_or_none


def _summarize_ic(
    observations: list[tuple[float, int]],
) -> dict[str, float | int | None]:
    if not observations:
        return {
            "mean_ic": None,
            "ic_std": None,
            "ic_ir": None,
            "t_stat": None,
            "positive_ratio": None,
            "n_obs": 0,
            "avg_names": None,
        }
    values = np.asarray([item[0] for item in observations], dtype=float)
    names = np.asarray([item[1] for item in observations], dtype=float)
    mean_ic = float(np.mean(values))
    std_ic = float(np.std(values, ddof=1)) if len(values) > 1 else None
    ic_ir = mean_ic / std_ic if std_ic and std_ic > 1e-12 else None
    t_stat = ic_ir * math.sqrt(len(values)) if ic_ir is not None else None
    return {
        "mean_ic": finite_or_none(mean_ic),
        "ic_std": finite_or_none(std_ic),
        "ic_ir": finite_or_none(ic_ir),
        "t_stat": finite_or_none(t_stat),
        "positive_ratio": finite_or_none(float(np.mean(values > 0))),
        "n_obs": int(len(values)),
        "avg_names": finite_or_none(float(np.mean(names))),
    }


def _spearman(left: pd.Series, right: pd.Series) -> float | None:
    joined = pd.concat([left.rename("x"), right.rename("y")], axis=1).dropna()
    if len(joined) < 3:
        return None
    x_rank = joined["x"].rank(method="average")
    y_rank = joined["y"].rank(method="average")
    if x_rank.std(ddof=0) < 1e-12 or y_rank.std(ddof=0) < 1e-12:
        return None
    value = float(x_rank.corr(y_rank))
    return value if math.isfinite(value) else None


def compute_factor_ic(
    model,
    backtest_cfg: dict[str, Any],
    *,
    start: str | None = None,
    end: str | None = None,
) -> dict[str, Any]:
    """Weekly cross-sectional Rank IC against the next-week holding-period return.

    Signal: last trading day of week t close. Forward return: close of next
    trading day (execution) to close h trading days later. Weekly observations
    may overlap around holidays. IC is Spearman rank correlation inside each
    asset type among eligible names with valid forward returns.
    """
    horizon = int(backtest_cfg.get("ic_horizon_days", 5))
    min_names = int(backtest_cfg.get("min_names_for_ic", 5))
    start_ts = pd.Timestamp(start or backtest_cfg["start_date"])
    end_ts = pd.Timestamp(end or model.latest_date)
    signals = weekly_signal_dates(model.dates, start_ts, end_ts)
    date_positions = {stamp: i for i, stamp in enumerate(model.dates)}

    rows: list[dict[str, Any]] = []
    factor_rows: list[dict[str, Any]] = []
    for asset_type, type_spec in model.scoring["asset_types"].items():
        cols = model.asset_symbols[asset_type]
        close = model.close[cols].where(model.close_raw[cols] > 0)
        forward = close.shift(-(horizon + 1)) / close.shift(-1) - 1.0
        eligible = model.eligibility[cols]

        panels: list[tuple[str, str, pd.DataFrame, str]] = [
            (
                "composite",
                "综合评分",
                model.composite_scores[asset_type],
                "dimension",
            )
        ]
        for dim in type_spec["weights"]:
            if dim == "macro":
                continue
            panels.append(
                (
                    dim,
                    model.scoring["dimensions"][dim]["label"],
                    model.dim_scores[asset_type][dim],
                    "dimension",
                )
            )

        def evaluate(panel_by_date, label_by_date, dimension_key, label, level):
            observations: list[tuple[float, int]] = []
            for signal_date in signals:
                i = date_positions[signal_date]
                if i + 1 + horizon >= len(model.dates) or model.dates[i + 1 + horizon] > end_ts:
                    continue
                score = panel_by_date.loc[signal_date].reindex(cols)
                future = forward.loc[signal_date].reindex(cols)
                mask = (
                    eligible.loc[signal_date].reindex(cols).fillna(False)
                    & score.notna()
                    & future.notna()
                )
                count = int(mask.sum())
                if count < min_names:
                    continue
                ic = _spearman(score[mask], future[mask])
                if ic is not None:
                    observations.append((ic, count))
            stats = _summarize_ic(observations)
            target = rows if level == "dimension" else factor_rows
            target.append(
                {
                    "asset_type": asset_type,
                    "asset_type_label": type_spec["label"],
                    "dimension": dimension_key,
                    "label": label,
                    "level": level,
                    **stats,
                }
            )

        for dim, label, panel, _ in panels:
            evaluate(panel, label, dim, label, "dimension")

        for dim, dim_spec in model.scoring["dimensions"].items():
            if dim not in type_spec["weights"] or dim == "macro":
                continue
            for factor, fspec in dim_spec["factors"].items():
                panel = model._factor_panel(asset_type, factor, fspec)
                label = FACTOR_META.get(factor, {}).get("label", factor)
                evaluate(
                    panel,
                    label,
                    dim,
                    label,
                    "factor",
                )
                factor_rows[-1]["factor"] = factor
                factor_rows[-1]["dimension_label"] = dim_spec["label"]

    return {
        "horizon_days": horizon,
        "frequency": "weekly",
        "start": f"{start_ts:%Y-%m-%d}",
        "end": f"{end_ts:%Y-%m-%d}",
        "min_names": min_names,
        "rows": rows,
        "factor_rows": factor_rows,
        "notes": [
            "Rank IC 为每个信号日、每个资产类型内部的 Spearman 秩相关。",
            "未来收益按下一交易日收盘成交后持有 H 个交易日计算，与回测执行口径一致。",
            "宏观维度同日对所有标的相同，因此不计算宏观维度横截面 IC。",
            "t 值按 ICIR×√有效周数 近似；周频、5日持有期下窗口基本不重叠，但未做多重检验校正。",
            "IC 仅用于因子诊断，不构成收益保证；观察池较小且为事后固定样本，存在选择偏差。",
        ],
    }
