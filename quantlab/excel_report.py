from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.chart.axis import ChartLines
from openpyxl.chart.series import SeriesLabel
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from .scoring import FACTOR_META


NAVY = "0B1F33"
TEAL = "0F766E"
INK = "172B4D"
MUTED = "64748B"
LIGHT = "F3F6FA"
WHITE = "FFFFFF"
LINE = "D8E0EA"

FONT_NAME = "Microsoft YaHei"
TITLE_FONT = Font(name=FONT_NAME, size=16, bold=True, color=NAVY)
SUBTITLE_FONT = Font(name=FONT_NAME, size=9, color=MUTED)
SECTION_FONT = Font(name=FONT_NAME, size=11, bold=True, color=NAVY)
HEADER_FONT = Font(name=FONT_NAME, size=9, bold=True, color=WHITE)
BODY_FONT = Font(name=FONT_NAME, size=9, color=INK)
NOTE_FONT = Font(name=FONT_NAME, size=8, color=MUTED, italic=True)
HEADER_FILL = PatternFill("solid", fgColor=TEAL)
TITLE_FILL = PatternFill("solid", fgColor="E8F1F4")
ALT_FILL = PatternFill("solid", fgColor=LIGHT)
THIN = Side(style="thin", color=LINE)
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
WRAP = Alignment(wrap_text=True, vertical="top")
CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)

PCT_FMT = "0.00%"
DEC2_FMT = "0.00"
DEC1_FMT = "0.0"
SCORE_FMT = "0.0"


def _excel_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _clear(ws, cell_range: str) -> None:
    for row in ws[cell_range]:
        for cell in row:
            cell.value = None


def _title(ws, title: str, subtitle: str, max_col: int) -> None:
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=max_col)
    cell = ws.cell(1, 1, title)
    cell.font = TITLE_FONT
    cell.fill = TITLE_FILL
    cell.alignment = Alignment(vertical="center")
    ws.row_dimensions[1].height = 30
    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=max_col)
    sub = ws.cell(2, 1, subtitle)
    sub.font = SUBTITLE_FONT
    sub.alignment = Alignment(vertical="center")
    ws.row_dimensions[2].height = 19


def _section(ws, row: int, text: str, max_col: int = 8) -> int:
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=max_col)
    cell = ws.cell(row, 1, text)
    cell.font = SECTION_FONT
    cell.fill = PatternFill("solid", fgColor="EEF3F7")
    cell.alignment = Alignment(vertical="center")
    ws.row_dimensions[row].height = 22
    return row + 1


def _write_table(
    ws,
    top: int,
    headers: list[str],
    rows: list[list[Any]],
    *,
    widths: dict[int, float] | None = None,
    formats: dict[int, str] | None = None,
    wrap_cols: set[int] | None = None,
    auto_filter: bool = True,
    freeze: bool = True,
    header_fill: PatternFill | None = None,
) -> int:
    formats = formats or {}
    wrap_cols = wrap_cols or set()
    header_fill = header_fill or HEADER_FILL
    for j, header in enumerate(headers, 1):
        cell = ws.cell(top, j, header)
        cell.font = HEADER_FONT
        cell.fill = header_fill
        cell.alignment = CENTER
        cell.border = BORDER
    ws.row_dimensions[top].height = 25
    for i, row in enumerate(rows):
        excel_row = top + 1 + i
        for j, value in enumerate(row, 1):
            cell = ws.cell(excel_row, j, _excel_safe(value))
            cell.font = BODY_FONT
            cell.border = BORDER
            cell.alignment = (
                Alignment(wrap_text=True, vertical="top")
                if j in wrap_cols
                else Alignment(vertical="top")
            )
            if formats.get(j):
                cell.number_format = formats[j]
            if i % 2 == 1:
                cell.fill = ALT_FILL
    last_row = top + len(rows)
    last_col = len(headers)
    if auto_filter and rows:
        ws.auto_filter.ref = f"A{top}:{get_column_letter(last_col)}{last_row}"
    if freeze:
        ws.freeze_panes = ws.cell(top + 1, 1)
    if widths:
        for col_index, width in widths.items():
            ws.column_dimensions[get_column_letter(col_index)].width = width
    return last_row


def _format_kpi(
    ws, row: int, col: int, label: str, value: Any, fmt: str | None = None
) -> None:
    label_cell = ws.cell(row, col, label)
    label_cell.font = Font(name=FONT_NAME, size=8, color=MUTED)
    label_cell.fill = PatternFill("solid", fgColor="F1F5F9")
    label_cell.alignment = Alignment(vertical="center")
    value_cell = ws.cell(row, col + 1, _excel_safe(value))
    value_cell.font = Font(name=FONT_NAME, size=12, bold=True, color=NAVY)
    value_cell.fill = PatternFill("solid", fgColor="F1F5F9")
    value_cell.alignment = Alignment(vertical="center")
    if fmt:
        value_cell.number_format = fmt


def _overview(wb: Workbook, payload: dict[str, Any]) -> None:
    ws = wb.active
    ws.title = "市场概览"
    ws.sheet_view.showGridLines = False
    meta = payload["meta"]
    regime = payload["regime"]["current"]
    _title(
        ws,
        f"{meta['title']} · 研究总览",
        f"数据截止 {meta['as_of']} ｜ 生成 {meta['generated_at']} ｜ "
        f"观察池 {meta['n_stocks']} 只个股 + {meta['n_etfs']} 只 ETF ｜ {meta['disclaimer']}",
        10,
    )
    for col, width in {1: 18, 2: 16, 3: 17, 4: 16, 5: 13, 6: 14, 7: 30, 8: 13, 9: 12, 10: 12}.items():
        ws.column_dimensions[get_column_letter(col)].width = width

    row = 4
    row = _section(ws, row, "一、市场环境（沪深300趋势 + 动量 + 观察池宽度 + 波动安全度）", 10)
    _format_kpi(ws, row, 1, "环境评分", regime.get("score"), SCORE_FMT)
    _format_kpi(ws, row, 3, "状态判定", regime.get("label_cn"))
    _format_kpi(ws, row, 5, "风险预算仓位", regime.get("exposure"), "0%")
    _format_kpi(ws, row, 7, "环境评分配置", "见“方法与数据”页")
    ws.row_dimensions[row].height = 25
    row += 2
    component_headers = ["分项"] + [
        payload["regime"]["component_labels"][k]
        for k in ("trend200", "mom60", "breadth60", "vol20")
    ]
    component_row = [
        "得分（0–100）",
        regime.get("trend200"),
        regime.get("mom60"),
        regime.get("breadth60"),
        regime.get("vol20"),
    ]
    _write_table(
        ws,
        row,
        component_headers,
        [component_row],
        formats={2: SCORE_FMT, 3: SCORE_FMT, 4: SCORE_FMT, 5: SCORE_FMT},
        auto_filter=False,
        freeze=False,
    )
    row += 4

    row = _section(ws, row, "二、最新研究组合（规则化示例，不构成投资建议）", 10)
    portfolio_headers = ["组合", "资产类型", "代码", "名称", "分组", "综合分", "组合权重", "标签"]
    portfolio_rows: list[list[Any]] = []
    for key, portfolio in payload["model_portfolios"].items():
        if portfolio["holdings"]:
            for holding in portfolio["holdings"]:
                portfolio_rows.append(
                    [
                        portfolio["label"],
                        portfolio["asset_type"].upper(),
                        holding["symbol"],
                        holding["name"],
                        holding["group"],
                        holding["composite"],
                        holding["weight"],
                        "、".join(holding["tags"]),
                    ]
                )
        else:
            portfolio_rows.append(
                [portfolio["label"], portfolio["asset_type"].upper(), "—", "暂无满足条件标的", "—", None, 0.0, "现金"]
            )
    top = row
    _write_table(
        ws,
        top,
        portfolio_headers,
        portfolio_rows,
        widths={1: 20, 2: 10, 3: 10, 4: 14, 5: 15, 6: 10, 7: 12, 8: 30},
        formats={6: SCORE_FMT, 7: PCT_FMT},
        auto_filter=False,
        freeze=False,
    )
    row = top + len(portfolio_rows) + 1
    for key, portfolio in payload["model_portfolios"].items():
        ws.cell(
            row,
            1,
            f"{portfolio['label']}：{portfolio['rule']}；"
            f"目标总仓位 {portfolio['invested_weight'] * 100:.1f}%，"
            f"现金 {portfolio['cash_weight'] * 100:.1f}%。",
        ).font = NOTE_FONT
        ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=10)
        row += 1
    row += 1

    row = _section(ws, row, "三、数据质量摘要", 10)
    checks = payload["data_health"]["checks"]
    check_rows = [
        ["通过" if item["ok"] else "需关注", item["name"], item["detail"]]
        for item in checks
    ]
    check_top = row
    _write_table(
        ws,
        check_top,
        ["状态", "检查项", "说明"],
        check_rows,
        wrap_cols={3},
        auto_filter=False,
        freeze=False,
    )
    # The overview uses a merged wide description column: move descriptions into col C and merge C:J.
    for offset in range(len(check_rows)):
        excel_row = check_top + 1 + offset
        ws.cell(excel_row, 2, check_rows[offset][1])
        ws.cell(excel_row, 3, check_rows[offset][2])
        ws.merge_cells(start_row=excel_row, start_column=3, end_row=excel_row, end_column=10)
        ws.cell(excel_row, 1).alignment = Alignment(horizontal="center", vertical="top")
        if check_rows[offset][0] == "通过":
            ws.cell(excel_row, 1).font = Font(name=FONT_NAME, size=9, color="047857", bold=True)
        else:
            ws.cell(excel_row, 1).font = Font(name=FONT_NAME, size=9, color="B45309", bold=True)
        ws.row_dimensions[excel_row].height = 30
    row = check_top + len(check_rows) + 3
    ws.cell(row, 1, "风险提示：" + "；".join(payload["methodology"]["limitations"][:4])).font = NOTE_FONT
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=10)
    ws.cell(row, 1).alignment = WRAP
    ws.row_dimensions[row].height = 45


def _regime_history_sheet(wb: Workbook, payload: dict[str, Any]) -> None:
    ws = wb.create_sheet("市场状态历史")
    ws.sheet_view.showGridLines = False
    _title(
        ws,
        "市场状态评分历史",
        "每个交易日收盘后的环境评分与风险预算仓位系数；用于总览页折线图。",
        7,
    )
    rows = [
        [
            item["date"],
            item["score"],
            item["label_cn"],
            item["exposure"],
            item["trend200"],
            item["mom60"],
            item["breadth60"],
            item["vol20"],
        ]
        for item in payload["regime"]["history"]
    ]
    _write_table(
        ws,
        4,
        ["日期", "环境评分", "状态", "仓位系数", "趋势", "60日动量", "均线宽度", "波动安全度"],
        rows,
        widths={1: 12, 2: 11, 3: 10, 4: 11, 5: 10, 6: 11, 7: 11, 8: 12},
        formats={2: SCORE_FMT, 4: "0%", 5: SCORE_FMT, 6: SCORE_FMT, 7: SCORE_FMT, 8: SCORE_FMT},
    )
    ws.auto_filter.ref = f"A4:H{4 + len(rows)}"
    chart = LineChart()
    chart.title = "市场环境评分历史（0–100）"
    chart.style = 2
    chart.height = 10.5
    chart.width = 27
    chart.y_axis.title = "环境评分"
    chart.y_axis.scaling.min = 0
    chart.y_axis.scaling.max = 100
    chart.x_axis.title = "日期"
    chart.x_axis.tickLblSkip = max(1, len(rows) // 10)
    chart.x_axis.delete = False
    chart.y_axis.delete = False
    chart.y_axis.majorGridlines = ChartLines()
    if rows:
        data = Reference(ws, min_col=2, min_row=4, max_row=4 + len(rows))
        cats = Reference(ws, min_col=1, min_row=5, max_row=4 + len(rows))
        chart.add_data(data, titles_from_data=True)
        chart.set_categories(cats)
        series = chart.series[0]
        series.graphicalProperties.line.solidFill = TEAL
        series.graphicalProperties.line.width = 22000
        series.smooth = False
    overview = wb["市场概览"]
    overview.add_chart(chart, "J4")


def _scores_sheet(wb: Workbook, payload: dict[str, Any]) -> None:
    ws = wb.create_sheet("综合评分")
    ws.sheet_view.showGridLines = False
    snapshot = payload["snapshot"]
    meta = payload["meta"]
    _title(
        ws,
        f"多维综合评分 · 截至 {snapshot['date']}",
        "综合分是观察池内的相对排名（0–100），不是收益预测。评级：A≥70，B≥60，C≥50，D<50，NR=不评级。",
        17,
    )
    headers = [
        "资产类型", "类型内排名", "代码", "名称", "分组", "评级", "综合分", "数据覆盖",
        "基本面质量", "估值性价比", "趋势动量", "资金情绪", "风险质量", "宏观环境",
        "主要标签", "风险提示", "数据门槛",
    ]
    rows: list[list[Any]] = []
    for c in snapshot["candidates"]:
        dims = {d["key"]: d["score"] for d in c["dimensions"]}
        rows.append(
            [
                "ETF" if c["asset_type"] == "etf" else "个股",
                c["rank"],
                c["symbol"],
                c["name"],
                c["group"],
                c["rating"],
                c["composite"],
                c["coverage"],
                dims.get("quality"),
                dims.get("valuation"),
                dims.get("trend"),
                dims.get("flow_etf", dims.get("flow_stock")),
                dims.get("risk"),
                dims.get("macro"),
                "、".join(c["tags"]),
                "、".join(c["flags"]),
                "纳入" if c["eligible"] else "未纳入",
            ]
        )
    widths = {
        1: 10, 2: 11, 3: 10, 4: 13, 5: 15, 6: 8, 7: 10, 8: 10,
        9: 11, 10: 11, 11: 11, 12: 11, 13: 11, 14: 11, 15: 30, 16: 34, 17: 10,
    }
    formats = {7: SCORE_FMT, 8: "0%"}
    for col in range(9, 15):
        formats[col] = SCORE_FMT
    last = _write_table(
        ws, 4, headers, rows, widths=widths, formats=formats, wrap_cols={15, 16}
    )
    for col in range(7, 15):
        letter = get_column_letter(col)
        ws.conditional_formatting.add(
            f"{letter}5:{letter}{last}",
            ColorScaleRule(
                start_type="num", start_value=20, start_color="F8696B",
                mid_type="num", mid_value=50, mid_color="FFEB84",
                end_type="num", end_value=80, end_color="63BE7B",
            ),
        )
    ws.freeze_panes = "D5"


def _factors_sheet(wb: Workbook, payload: dict[str, Any]) -> None:
    ws = wb.create_sheet("因子明细")
    ws.sheet_view.showGridLines = False
    snapshot = payload["snapshot"]
    _title(
        ws,
        f"最新因子明细 · 截至 {snapshot['date']}",
        "展示值按因子单位换算；因子得分=0–100的相对好坏。估值因子得分为自身历史分位便宜度；缺失显示为空。",
        10,
    )
    headers = ["资产类型", "代码", "名称", "维度", "因子键", "因子标签", "展示值", "单位", "因子得分", "因子权重", "因子说明"]
    rows: list[list[Any]] = []
    factor_formats: list[str | None] = []
    for c in snapshot["candidates"]:
        dim_labels = {d["key"]: d["label"] for d in c["dimensions"]}
        for factor_name, fdata in c["factors"].items():
            meta = FACTOR_META.get(factor_name, {})
            fmt = meta.get("fmt", "number")
            raw = fdata["raw"]
            display_value = raw
            unit = ""
            number_format: str | None = None
            if raw is not None:
                if fmt == "pct":
                    unit = "%"
                    number_format = "0.00%"
                elif fmt == "pct_points":
                    unit = "%"
                    number_format = '0.00"%"'
                elif fmt == "amount":
                    display_value = raw / 1e8
                    unit = "亿元"
                    number_format = "0.00"
                elif fmt == "ratio":
                    unit = "倍"
                    number_format = "0.00"
                elif fmt == "score":
                    unit = "分"
                    number_format = "0.0"
                else:
                    unit = "倍" if factor_name in {"pe_ttm", "pb", "ps_ttm"} else ""
                    number_format = "0.00"
            rows.append(
                [
                    "ETF" if c["asset_type"] == "etf" else "个股",
                    c["symbol"],
                    c["name"],
                    dim_labels.get(fdata["dimension"], fdata["dimension"]),
                    factor_name,
                    meta.get("label", factor_name),
                    display_value,
                    unit,
                    fdata["score"],
                    fdata["weight"],
                    meta.get("hint", ""),
                ]
            )
            factor_formats.append(number_format)
    # _write_table applies one format per column; write factor rows manually for mixed formats.
    top = 4
    widths = {1: 9, 2: 10, 3: 12, 4: 12, 5: 22, 6: 22, 7: 12, 8: 8, 9: 10, 10: 10, 11: 65}
    for j, header in enumerate(headers, 1):
        cell = ws.cell(top, j, header)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = CENTER
        cell.border = BORDER
    ws.row_dimensions[top].height = 25
    for i, row_values in enumerate(rows):
        excel_row = top + 1 + i
        for j, value in enumerate(row_values, 1):
            cell = ws.cell(excel_row, j, _excel_safe(value))
            cell.font = BODY_FONT
            cell.border = BORDER
            cell.alignment = Alignment(wrap_text=j == 11, vertical="top")
            if i % 2 == 1:
                cell.fill = ALT_FILL
        if factor_formats[i]:
            ws.cell(excel_row, 7).number_format = factor_formats[i]
        ws.cell(excel_row, 9).number_format = SCORE_FMT
        ws.cell(excel_row, 10).number_format = "0.00"
    for col, width in widths.items():
        ws.column_dimensions[get_column_letter(col)].width = width
    ws.freeze_panes = "D5"
    ws.auto_filter.ref = f"A4:K{4 + len(rows)}"


def _portfolio_sheet(wb: Workbook, payload: dict[str, Any]) -> None:
    ws = wb.create_sheet("研究组合")
    ws.sheet_view.showGridLines = False
    _title(
        ws,
        f"最新研究组合 · 截至 {payload['snapshot']['date']}",
        "规则化研究示例，不构成个性化投资建议。权重为组合内权重；未投资部分为现金。",
        11,
    )
    headers = [
        "组合", "资产类型", "代码", "名称", "分组", "综合分", "组合权重",
        "标签", "环境系数", "目标总仓位", "现金权重",
    ]
    rows: list[list[Any]] = []
    for key, portfolio in payload["model_portfolios"].items():
        if portfolio["holdings"]:
            for h in portfolio["holdings"]:
                rows.append(
                    [
                        portfolio["label"],
                        portfolio["asset_type"].upper(),
                        h["symbol"],
                        h["name"],
                        h["group"],
                        h["composite"],
                        h["weight"],
                        "、".join(h["tags"]),
                        portfolio["risk_budget_exposure"],
                        portfolio["invested_weight"],
                        portfolio["cash_weight"],
                    ]
                )
        else:
            rows.append(
                [
                    portfolio["label"], portfolio["asset_type"].upper(), "—", "暂无满足条件标的",
                    "—", None, 0.0, "现金", portfolio["risk_budget_exposure"],
                    portfolio["invested_weight"], portfolio["cash_weight"],
                ]
            )
    last = _write_table(
        ws, 4, headers, rows,
        widths={1: 20, 2: 9, 3: 10, 4: 13, 5: 15, 6: 10, 7: 11, 8: 30, 9: 10, 10: 11, 11: 10},
        formats={6: SCORE_FMT, 7: PCT_FMT, 9: "0%", 10: PCT_FMT, 11: PCT_FMT},
    )
    row = last + 2
    for key, portfolio in payload["model_portfolios"].items():
        ws.cell(row, 1, f"{portfolio['label']} 规则").font = Font(name=FONT_NAME, size=9, bold=True, color=NAVY)
        ws.cell(row, 2, portfolio["rule"]).font = BODY_FONT
        ws.merge_cells(start_row=row, start_column=2, end_row=row, end_column=11)
        row += 1


def _metrics_sheet(wb: Workbook, payload: dict[str, Any]) -> None:
    ws = wb.create_sheet("回测指标")
    ws.sheet_view.showGridLines = False
    meta = payload["meta"]
    _title(
        ws,
        "规则化回测指标",
        f"区间 {meta['start_date']} ~ {meta['as_of']}；样本外起点 {meta['oos_start']}。"
        "年化252日、T+1收盘成交、含交易成本；基准为沪深300ETF买入持有。",
        18,
    )
    metric_cols = [
        ("total_return", "累计收益"), ("cagr", "年化收益"), ("ann_vol", "年化波动"),
        ("sharpe", "Sharpe"), ("sortino", "Sortino"), ("max_drawdown", "最大回撤"),
        ("calmar", "Calmar"), ("alpha", "年化Alpha"), ("beta", "Beta"),
        ("tracking_error", "跟踪误差"), ("information_ratio", "信息比率"),
        ("var95", "VaR95(日)"), ("cvar95", "CVaR95(日)"), ("monthly_win_rate", "月度胜率"),
        ("annual_turnover", "年化双边换手"),
    ]
    headers = ["策略", "区间", "序列"] + [label for _, label in metric_cols]
    period_labels = {"full": "全样本", "in_sample": "样本内", "out_of_sample": "样本外"}
    rows: list[list[Any]] = []
    for key, result in payload["strategies"].items():
        for period in ("full", "in_sample", "out_of_sample"):
            for series_code, series_label, block in (
                ("strategy", "策略", result["metrics"].get(period)),
                ("benchmark", "基准", result["benchmark_metrics"].get(period)),
            ):
                if not block:
                    continue
                rows.append(
                    [result["label"], period_labels.get(period, period), series_label]
                    + [block.get(metric) for metric, _ in metric_cols]
                )
    formats = {}
    pct_metrics = {"total_return", "cagr", "ann_vol", "max_drawdown", "alpha", "tracking_error", "var95", "cvar95", "monthly_win_rate", "annual_turnover"}
    for j, (metric, _) in enumerate(metric_cols, 4):
        formats[j] = PCT_FMT if metric in pct_metrics else DEC2_FMT
    last = _write_table(
        ws, 4, headers, rows,
        widths={1: 22, 2: 10, 3: 8},
        formats=formats,
    )
    for j in range(1, len(headers) + 1):
        if j > 3:
            ws.column_dimensions[get_column_letter(j)].width = 11.5
    ws.freeze_panes = "D5"
    return last


def _yearly_sheet(wb: Workbook, payload: dict[str, Any]) -> None:
    ws = wb.create_sheet("年度收益")
    ws.sheet_view.showGridLines = False
    _title(
        ws,
        "分年度收益与回撤",
        "策略与基准的日收益按自然年复利汇总；超额=策略收益-基准收益（算术差）。",
        7,
    )
    rows: list[list[Any]] = []
    for key, result in payload["strategies"].items():
        for r in result["yearly"]:
            rows.append(
                [result["label"], r["year"], r["strategy"], r["benchmark"], r["excess"], r["max_drawdown"]]
            )
    last = _write_table(
        ws, 4, ["策略", "年份", "策略收益", "基准收益", "超额收益", "策略年内最大回撤"],
        rows, widths={1: 22, 2: 10, 3: 14, 4: 14, 5: 14, 6: 18},
        formats={3: PCT_FMT, 4: PCT_FMT, 5: PCT_FMT, 6: PCT_FMT},
    )
    for col in range(3, 7):
        letter = get_column_letter(col)
        ws.conditional_formatting.add(
            f"{letter}5:{letter}{last}",
            ColorScaleRule(
                start_type="num", start_value=-0.2, start_color="F8696B",
                mid_type="num", mid_value=0, mid_color="FFFFFF",
                end_type="num", end_value=0.2, end_color="63BE7B",
            ),
        )


def _equity_sheets(wb: Workbook, payload: dict[str, Any]) -> None:
    ws = wb.create_sheet("净值曲线")
    ws.sheet_view.showGridLines = False
    _title(
        ws,
        "回测净值、回撤与仓位",
        "净值起点=1；策略与基准均以同一回测起始日归一。回撤为负值。",
        8,
    )
    headers = ["策略", "日期", "策略净值", "基准净值", "策略回撤", "实际仓位", "环境状态"]
    ranges: dict[str, tuple[int, int]] = {}
    row_cursor = 5
    for j, header in enumerate(headers, 1):
        cell = ws.cell(4, j, header)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = CENTER
        cell.border = BORDER
    ws.row_dimensions[4].height = 25
    for key, result in payload["strategies"].items():
        start_row = row_cursor
        for item in result["equity"]:
            values = [
                result["label"], item["date"], item["strategy"], item["benchmark"],
                item["drawdown"], item["exposure"], item["regime"],
            ]
            for j, value in enumerate(values, 1):
                cell = ws.cell(row_cursor, j, _excel_safe(value))
                cell.font = BODY_FONT
                cell.border = BORDER
                if j in (3, 4, 5, 6):
                    cell.number_format = "0.0000" if j in (3, 4) else "0.00%"
                if (row_cursor - start_row) % 2 == 1:
                    cell.fill = ALT_FILL
            row_cursor += 1
        ranges[key] = (start_row, row_cursor - 1)
    for col, width in {1: 24, 2: 12, 3: 12, 4: 12, 5: 12, 6: 11, 7: 10}.items():
        ws.column_dimensions[get_column_letter(col)].width = width
    ws.freeze_panes = "C5"
    ws.auto_filter.ref = f"A4:G{row_cursor - 1}"

    charts = wb.create_sheet("回测图表")
    charts.sheet_view.showGridLines = False
    _title(
        charts,
        "回测净值曲线",
        "策略（青绿） vs 沪深300ETF买入持有（灰色）；起点归一为1。",
        14,
    )
    anchor_row = 4
    for key, result in payload["strategies"].items():
        start_row, end_row = ranges[key]
        if end_row <= start_row:
            continue
        chart = LineChart()
        chart.title = f"{result['label']}：策略净值 vs 基准"
        chart.style = 2
        chart.height = 10
        chart.width = 28
        chart.y_axis.title = "净值（起点=1）"
        chart.x_axis.title = "日期"
        chart.x_axis.tickLblSkip = max(1, (end_row - start_row) // 10)
        chart.x_axis.delete = False
        chart.y_axis.delete = False
        chart.y_axis.majorGridlines = ChartLines()
        # Add only this strategy's block; set explicit series names so a later
        # block never inherits the previous strategy's last data row as its title.
        chart.add_data(
            Reference(ws, min_col=3, max_col=4, min_row=start_row, max_row=end_row),
            titles_from_data=False,
        )
        cats = Reference(ws, min_col=2, min_row=start_row, max_row=end_row)
        chart.set_categories(cats)
        if len(chart.series) >= 2:
            chart.series[0].tx = SeriesLabel(v="策略净值")
            chart.series[1].tx = SeriesLabel(v="基准净值")
            chart.series[0].graphicalProperties.line.solidFill = TEAL
            chart.series[0].graphicalProperties.line.width = 22000
            chart.series[0].smooth = False
            chart.series[1].graphicalProperties.line.solidFill = "94A3B8"
            chart.series[1].graphicalProperties.line.width = 16000
            chart.series[1].smooth = False
        charts.add_chart(chart, f"A{anchor_row}")
        anchor_row += 22


def _ic_sheet(wb: Workbook, payload: dict[str, Any]) -> None:
    ws = wb.create_sheet("因子IC")
    ws.sheet_view.showGridLines = False
    ic = payload["factor_ic"]
    _title(
        ws,
        f"因子 IC 诊断（周频，未来 {ic['horizon_days']} 个交易日收益）",
        "Spearman Rank IC；仅统计各资产类型内、信号日 eligible 且未来收益有效的标的。"
        "IC 为诊断指标，不是收益保证；t 值为 ICIR×√有效周数的近似。",
        12,
    )
    rows: list[list[Any]] = []
    for row in ic["rows"]:
        rows.append(
            ["维度/综合", row["asset_type_label"], row["label"], "", row["mean_ic"],
             row["ic_std"], row["ic_ir"], row["t_stat"], row["positive_ratio"],
             row["n_obs"], row["avg_names"]]
        )
    for row in ic.get("factor_rows", []):
        rows.append(
            ["单因子", row["asset_type_label"], row["dimension_label"], row["label"],
             row["mean_ic"], row["ic_std"], row["ic_ir"], row["t_stat"],
             row["positive_ratio"], row["n_obs"], row["avg_names"]]
        )
    last = _write_table(
        ws, 4,
        ["级别", "资产类型", "维度", "因子", "平均IC", "IC标准差", "ICIR", "t值(近似)", "正IC占比", "有效周数", "平均标的数"],
        rows,
        widths={1: 10, 2: 11, 3: 13, 4: 23, 5: 10, 6: 10, 7: 9, 8: 10, 9: 10, 10: 9, 11: 11},
        formats={5: "0.000", 6: "0.000", 7: "0.00", 8: "0.00", 9: "0%", 11: "0.0"},
    )
    for col in range(5, 9):
        letter = get_column_letter(col)
        ws.conditional_formatting.add(
            f"{letter}5:{letter}{last}",
            ColorScaleRule(
                start_type="num", start_value=-0.06, start_color="F8696B",
                mid_type="num", mid_value=0, mid_color="FFFFFF",
                end_type="num", end_value=0.06, end_color="63BE7B",
            ),
        )


def _method_sheet(wb: Workbook, payload: dict[str, Any]) -> None:
    ws = wb.create_sheet("方法与数据")
    ws.sheet_view.showGridLines = False
    method = payload["methodology"]
    _title(
        ws,
        "方法说明、参数与数据来源",
        "所有规则和参数来自 config/strategy.json 与 config/universe.json；本平台仅用于研究。",
        6,
    )
    ws.column_dimensions["A"].width = 24
    ws.column_dimensions["B"].width = 20
    ws.column_dimensions["C"].width = 16
    ws.column_dimensions["D"].width = 40
    ws.column_dimensions["E"].width = 16
    ws.column_dimensions["F"].width = 55
    row = 4
    row = _section(ws, row, "一、概述", 6)
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=6)
    cell = ws.cell(row, 1, method["intro"])
    cell.font = BODY_FONT
    cell.alignment = WRAP
    ws.row_dimensions[row].height = 40
    row += 2

    row = _section(ws, row, "二、维度权重与因子构成", 6)
    for type_block in method["dimensions"]:
        ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=6)
        ws.cell(row, 1, f"{type_block['label']}（{type_block['asset_type'].upper()}）").font = Font(
            name=FONT_NAME, size=10, bold=True, color=TEAL
        )
        row += 1
        for dim in type_block["dimensions"]:
            factor_text = "；".join(
                f"{f['label']} {f['weight']:.0%}（{'正向' if f['direction'] > 0 else '反向'}）"
                for f in dim["factors"]
            )
            values = [dim["label"], f"{dim['weight']:.0%}", "", factor_text, "", ""]
            for j, value in enumerate(values, 1):
                c = ws.cell(row, j, value)
                c.font = BODY_FONT
                c.border = BORDER
                c.alignment = WRAP
            ws.merge_cells(start_row=row, start_column=2, end_row=row, end_column=3)
            ws.merge_cells(start_row=row, start_column=4, end_row=row, end_column=6)
            row += 1
        row += 1
    row += 1

    row = _section(ws, row, "三、规则与计算口径", 6)
    for index, rule in enumerate(method["rules"], 1):
        ws.cell(row, 1, f"{index:02d}").font = NOTE_FONT
        ws.merge_cells(start_row=row, start_column=2, end_row=row, end_column=6)
        c = ws.cell(row, 2, rule)
        c.font = BODY_FONT
        c.alignment = WRAP
        ws.row_dimensions[row].height = max(22, 15 * (len(rule) // 65 + 1))
        row += 1
    row += 1

    row = _section(ws, row, "四、数据来源", 6)
    for source in method["data_sources"]:
        ws.cell(row, 1, source["name"]).font = Font(name=FONT_NAME, size=9, bold=True, color=INK)
        ws.merge_cells(start_row=row, start_column=2, end_row=row, end_column=6)
        ws.cell(row, 2, source["detail"]).font = BODY_FONT
        ws.cell(row, 2).alignment = WRAP
        ws.row_dimensions[row].height = 31
        row += 1
    row += 1

    row = _section(ws, row, "五、数据质量检查", 6)
    for check in payload["data_health"]["checks"]:
        ws.cell(row, 1, "通过" if check["ok"] else "需关注").font = Font(
            name=FONT_NAME, size=9, bold=True, color="047857" if check["ok"] else "B45309"
        )
        ws.cell(row, 2, check["name"]).font = BODY_FONT
        ws.merge_cells(start_row=row, start_column=3, end_row=row, end_column=6)
        ws.cell(row, 3, check["detail"]).font = BODY_FONT
        ws.cell(row, 3).alignment = WRAP
        ws.row_dimensions[row].height = 29
        row += 1
    row += 1

    row = _section(ws, row, "六、局限与免责声明", 6)
    for item in method["limitations"]:
        ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=6)
        c = ws.cell(row, 1, f"• {item}")
        c.font = BODY_FONT
        c.alignment = WRAP
        ws.row_dimensions[row].height = max(20, 15 * (len(item) // 70 + 1))
        row += 1
    row += 1
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=6)
    ws.cell(row, 1, payload["meta"]["disclaimer"]).font = Font(
        name=FONT_NAME, size=10, bold=True, color="B45309"
    )


def build_excel_report(payload: dict[str, Any], path: str | Path) -> None:
    wb = Workbook()
    wb.properties.title = f"{payload['meta']['title']} · 研究日报 {payload['meta']['as_of']}"
    wb.properties.creator = "系统量化研究平台"
    wb.properties.description = payload["meta"]["disclaimer"]
    _overview(wb, payload)
    _scores_sheet(wb, payload)
    _factors_sheet(wb, payload)
    _portfolio_sheet(wb, payload)
    _metrics_sheet(wb, payload)
    _yearly_sheet(wb, payload)
    _equity_sheets(wb, payload)
    _regime_history_sheet(wb, payload)
    _ic_sheet(wb, payload)
    _method_sheet(wb, payload)
    wb.save(path)
