from __future__ import annotations

import argparse
import functools
import http.server
import json
import threading
import webbrowser
from contextlib import closing
from pathlib import Path
from typing import Sequence

from .config import load_settings
from .db import connect, table_counts
from .reporting import build_report, print_report_summary
from .sync import refresh_prices, repair_missing_prices, sync_all


def _log(message: str) -> None:
    print(message, flush=True)


def _nonnegative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("必须是非负整数")
    if number > 5000:
        raise argparse.ArgumentTypeError("数值过大（上限 5000）")
    return number


def _cmd_sync(args: argparse.Namespace) -> int:
    summary = sync_all(
        offline=args.offline,
        as_of=args.as_of,
        refresh_shares=False if args.no_refresh_shares else None,
        log=_log,
    )
    print("")
    print("同步完成摘要")
    print(f"  数据截止: {summary['as_of']}  模式: {summary['mode']}")
    print(f"  行情来源: {summary.get('price_sources', {})}")
    print(f"  失败: {summary['failures_count']}  警告: {summary['warnings_count']}")
    for name, count in summary["counts"].items():
        print(f"  {name}: {count}")
    if summary["failures"]:
        print("  最近失败示例:")
        for item in summary["failures"][:8]:
            print(f"    - {item[:240]}")
    if summary.get("warnings"):
        for item in summary["warnings"][:5]:
            print(f"  警告: {item[:240]}")
    return 0 if summary["failures_count"] == 0 else 2


def _ensure_db_for_build() -> bool:
    from .config import get_paths

    paths = get_paths()
    if not paths.db_path.exists():
        print(
            "未找到 data/quant.db。请先运行：\n"
            "  python -X utf8 -m quantlab sync",
            flush=True,
        )
        return False
    return True


def _cmd_build(args: argparse.Namespace) -> int:
    if not _ensure_db_for_build():
        return 1
    summary = build_report(as_of=args.as_of, log=_log)
    print_report_summary(summary)
    return 0


def _cmd_pipeline(args: argparse.Namespace) -> int:
    if not args.offline:
        sync_summary = sync_all(
            offline=False,
            as_of=args.as_of,
            refresh_shares=False if args.no_refresh_shares else None,
            log=_log,
        )
        print(
            f"[pipeline] 同步完成：失败 {sync_summary['failures_count']}，"
            f"警告 {sync_summary['warnings_count']}",
            flush=True,
        )
        if sync_summary["failures_count"]:
            print(
                "[pipeline] 存在同步失败；将使用数据库中最近一次成功快照继续构建。",
                flush=True,
            )
    else:
        from .config import get_paths

        paths = get_paths()
        if not paths.db_path.exists():
            print("[pipeline] 离线模式且数据库不存在，尝试仅从本地研究库初始化…", flush=True)
            sync_all(offline=True, as_of=args.as_of, log=_log)
    if not _ensure_db_for_build():
        return 1
    summary = build_report(as_of=args.as_of, log=_log)
    print_report_summary(summary)
    if getattr(args, "full_market", False):
        if args.offline:
            print("[pipeline] --full-market 需要联网同步；已跳过（请单独运行 fullmarket run）。")
        else:
            from .fullmarket import sync_fullmarket
            from .fullmarket_report import build_fullmarket_report, print_fullmarket_summary

            sync_fullmarket(as_of=args.as_of, log=_log)
            fm_report = build_fullmarket_report(as_of=args.as_of, log=_log)
            print_fullmarket_summary(fm_report)
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    from .config import get_paths

    paths = get_paths()
    if not paths.db_path.exists():
        print("数据库不存在。请先运行 python -X utf8 -m quantlab sync")
        return 1
    with closing(connect(paths.db_path)) as conn:
        counts = table_counts(conn)
        print("数据库表计数")
        for key, value in counts.items():
            print(f"  {key}: {value}")
        for label, sql in (
            ("行情区间", "SELECT MIN(date)||' ~ '||MAX(date) FROM prices_daily"),
            ("指数区间", "SELECT MIN(date)||' ~ '||MAX(date) FROM index_daily"),
            ("估值区间", "SELECT MIN(date)||' ~ '||MAX(date) FROM valuations"),
            ("ETF份额最新", "SELECT MAX(date) FROM etf_shares"),
        ):
            value = conn.execute(sql).fetchone()[0]
            print(f"  {label}: {value or '—'}")
        meta = {
            row[0]: row[1]
            for row in conn.execute(
                "SELECT key, value FROM sync_meta WHERE key IN "
                "('last_sync_at','last_sync_as_of','last_sync_mode','price_sources')"
            ).fetchall()
        }
        print("同步元数据")
        for key, value in meta.items():
            print(f"  {key}: {value}")
        latest_run = conn.execute("SELECT MAX(run_at) FROM sync_log").fetchone()[0]
        errors = conn.execute(
            "SELECT COUNT(*) FROM sync_log WHERE run_at=? AND status='error'",
            (latest_run,),
        ).fetchone()[0]
        warns = conn.execute(
            "SELECT COUNT(*) FROM sync_log WHERE run_at=? AND status='warn'",
            (latest_run,),
        ).fetchone()[0]
        print(f"  最近同步: {latest_run or '—'}（错误 {errors} / 警告 {warns}）")
    try:
        from .scoring import build_factor_model

        model, _frames = build_factor_model()
        snapshot = model.snapshot(model.latest_date)
        rated = [c for c in snapshot["candidates"] if c["composite"] is not None]
        top = sorted(rated, key=lambda c: -c["composite"])[:3]
        print(
            f"最新评分日: {model.latest_date:%Y-%m-%d}；"
            f"有评级标的 {len(rated)}/{len(snapshot['candidates'])}；"
            f"环境 {snapshot['regime']['label_cn']} {snapshot['regime']['score']:.1f} 分"
        )
        print(
            "综合分前三: "
            + "、".join(f"{c['name']}({c['composite']:.1f})" for c in top)
        )
    except Exception as exc:  # noqa: BLE001
        print(f"评分状态暂不可用：{exc}")
    return 0


def _cmd_repair(args: argparse.Namespace) -> int:
    summary = repair_missing_prices(as_of=args.as_of, log=_log)
    print(
        f"repair 完成：修复 {len(summary['repaired'])} 只，"
        f"仍缺 {len(summary.get('missing_after', summary['failed']))} 只，"
        f"写入 {summary['rows']} 行。"
    )
    return 0 if not summary["failed"] else 2


def _cmd_refresh_prices(args: argparse.Namespace) -> int:
    summary = refresh_prices(
        as_of=args.as_of, source_mode=args.source, log=_log
    )
    print("")
    print("行情刷新完成")
    print(f"  来源计数: {summary['price_sources']}")
    print(f"  写入行数: {summary['rows']}；失败: {len(summary['failures'])}")
    for item in summary["failures"][:8]:
        print(f"  - {item[:240]}")
    return 0 if not summary["failures"] else 2


class _QuietStaticHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A003
        return


class _ReusableServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _cmd_serve(args: argparse.Namespace) -> int:
    from .config import get_paths

    reports_dir = get_paths().reports_dir
    if not (reports_dir / "dashboard.html").exists():
        print("尚未生成 dashboard.html。请先运行：python -X utf8 -m quantlab build")
        return 1
    handler = functools.partial(_QuietStaticHandler, directory=str(reports_dir))
    try:
        server = _ReusableServer((args.host, args.port), handler)
    except OSError as exc:
        print(f"无法监听 {args.host}:{args.port}：{exc}")
        return 1
    url = f"http://{args.host}:{server.server_address[1]}/dashboard.html"
    print(f"研究台已启动：{url}")
    print("按 Ctrl+C 停止服务。")
    if not args.no_browser:
        threading.Timer(0.7, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止。")
    finally:
        server.server_close()
    return 0


def _cmd_fullmarket(args: argparse.Namespace) -> int:
    action = args.fm_command
    if action in {"sync", "run"}:
        from .fullmarket import sync_fullmarket

        summary = sync_fullmarket(
            as_of=args.as_of,
            refresh_history=bool(getattr(args, "refresh_history", False)),
            skip_history=bool(getattr(args, "skip_history", False)),
            stock_deep=getattr(args, "stock_deep", None),
            etf_deep=getattr(args, "etf_deep", None),
            log=_log,
        )
        print(
            f"[fullmarket] 同步摘要：快照 {summary.get('fm_market_rows', 0)} 行，"
            f"候选历史 {summary.get('fm_history_rows', 0)} 行，"
            f"失败 {summary.get('failures_count', 0)}，警告 {summary.get('warnings_count', 0)}"
        )
        if action == "sync":
            if summary.get("failures_count", 0):
                print("[fullmarket] 同步存在失败：--skip-history 仅用于调试，请检查日志后重试。")
                return 2
            return 0
    if action in {"build", "run"}:
        from .fullmarket_report import build_fullmarket_report, print_fullmarket_summary

        report = build_fullmarket_report(
            as_of=getattr(args, "as_of", None), log=_log
        )
        print_fullmarket_summary(report)
        if action == "run" and summary.get("failures_count", 0):
            print("[fullmarket] 报告已基于当前快照生成，但同步存在失败（见上）。")
            return 2
        return 0
    return 1


def _cmd_live(args: argparse.Namespace) -> int:
    from .realtime import build_realtime_snapshot, run_live

    if args.once:
        result = build_realtime_snapshot(log=_log)
        payload = result["payload"]
        breadth = payload["breadth"]
        print(
            f"实时快照：{payload['meta']['trade_date']} {payload['market_status']['label']} | "
            f"涨 {breadth['advancers']} / 跌 {breadth['decliners']} | "
            f"行情源时间 {payload['runtime']['quote_time']}"
        )
        print(f"页面：{result['html']}")
        return 0
    return run_live(
        host=args.host,
        port=args.port,
        interval=args.interval,
        open_browser=not args.no_browser,
        log=_log,
    )


def _cmd_reference(args: argparse.Namespace) -> int:
    from .reference import (
        build_reference_analysis,
        print_reference_summary,
        render_reference_report,
    )
    from .reference_strategy import (
        build_reference_strategy,
        print_strategy_summary,
        render_reference_strategy,
    )
    from .reference_adjustment import (
        build_adjustment_analysis,
        print_adjustment_summary,
    )

    payload = build_reference_analysis(
        as_of=getattr(args, "as_of", None) or "2026-12-21", log=_log
    )
    print_reference_summary(payload)
    try:
        path = render_reference_report(payload)
        print(f"[reference] HTML 已生成：{path}")
    except FileNotFoundError as exc:
        print(f"[reference] {exc}（已生成 JSON/CSV；模板就绪后重跑 reference build）")
    strategy = build_reference_strategy(
        as_of=getattr(args, "as_of", None) or "2026-12-21", log=_log
    )
    print_strategy_summary(strategy)
    try:
        strategy_path = render_reference_strategy(strategy)
        print(f"[reference] 策略 HTML 已生成：{strategy_path}")
    except FileNotFoundError as exc:
        print(f"[reference] {exc}（策略 JSON/CSV 已生成；模板就绪后重跑 reference build）")
    adjustment = build_adjustment_analysis(
        as_of=getattr(args, "as_of", None) or "2026-12-21", log=_log
    )
    print_adjustment_summary(adjustment)
    return 0


def _cmd_library(args: argparse.Namespace) -> int:
    from .library import build_library, print_library_summary

    payload = build_library(as_of=getattr(args, "as_of", None) or "2026-12-21", log=_log)
    print_library_summary(payload)
    try:
        from .library import render_library

        path = render_library(payload)
        print(f"[library] HTML 已生成：{path}")
    except (ImportError, FileNotFoundError) as exc:
        print(f"[library] {exc}（已生成 JSON/CSV；模板就绪后重跑 library build）")
    return 0


def _cmd_cnn(args: argparse.Namespace) -> int:
    from .cnn_stock import build_cnn_stock

    seeds = tuple(int(x.strip()) for x in str(args.seeds).split(",") if x.strip())
    payload = build_cnn_stock(
        symbol=str(args.symbol).zfill(6),
        as_of=getattr(args, "as_of", None) or "2026-12-21",
        window=int(args.window),
        horizon=int(args.horizon),
        epochs=int(args.epochs),
        seeds=seeds,
        device=str(args.device),
        log=_log,
    )
    m = payload["metrics"]["test"]
    b = payload["backtest"]["metrics"]
    print("=" * 78)
    print(payload["meta"]["title"])
    print(f"测试集：Spearman={m.get('spearman')} 方向准确率={m.get('direction_accuracy')} n={m.get('n')}")
    print(f"策略总收益={b.get('strategy', {}).get('total_return')}；买入持有={b.get('buy_hold', {}).get('total_return')}；沪深300={b.get('csi300', {}).get('total_return')}")
    print(f"输出目录：{Path.cwd() / payload['meta']['symbol']}")
    print("=" * 78)
    return 0


def _cmd_cnn_intraday(args: argparse.Namespace) -> int:
    from .cnn_intraday import build_cnn_intraday

    seeds = tuple(int(x.strip()) for x in str(args.seeds).split(",") if x.strip())
    payload = build_cnn_intraday(
        symbol=str(args.symbol).zfill(6),
        as_of=getattr(args, "as_of", None) or "2026-12-21",
        scale=int(args.scale),
        window=int(args.window),
        horizon=int(args.horizon),
        epochs=int(args.epochs),
        seeds=seeds,
        device=str(args.device),
        refresh=bool(args.refresh),
        log=_log,
    )
    m = payload["metrics"]["test"]
    b = payload["backtest"]["metrics"]
    print("=" * 78)
    print(payload["meta"]["title"])
    print(f"测试集：Spearman={m.get('spearman')} 方向准确率={m.get('direction_accuracy')} n={m.get('n')}")
    print(f"策略总收益={b.get('strategy', {}).get('total_return')}；买入持有={b.get('buy_hold', {}).get('total_return')}；沪深300={b.get('csi300', {}).get('total_return')}")
    print(f"输出目录：{Path.cwd() / payload['meta']['symbol'] / 'intraday'}")
    print("=" * 78)
    return 0


def _cmd_cnn_5min(args: argparse.Namespace) -> int:
    from .cnn_5min import build_cnn_5min_long

    seeds = tuple(int(x.strip()) for x in str(args.seeds).split(",") if x.strip())
    payload = build_cnn_5min_long(
        symbol=str(args.symbol).zfill(6),
        window=int(args.window),
        horizon=int(args.horizon),
        epochs=int(args.epochs),
        seeds=seeds,
        device=str(args.device),
        log=_log,
    )
    m = payload["metrics"]["test"]
    b = payload["backtest"]["metrics"]
    print("=" * 78)
    print(payload["meta"]["title"])
    print(f"测试集：Spearman={m.get('spearman')} 方向准确率={m.get('direction_accuracy')} n={m.get('n')}")
    print(f"策略总收益={b.get('strategy', {}).get('total_return')}；买入持有={b.get('buy_hold', {}).get('total_return')}；沪深300={b.get('csi300', {}).get('total_return')}")
    print(f"输出目录：{Path.cwd() / payload['meta']['symbol'] / 'intraday' / '5min'}")
    print("=" * 78)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quantlab",
        description="系统量化研究平台：A股 ETF + 个股的多维评分、回测与研究报告",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    from . import orderbook
    book = sub.add_parser("book", help="五档行情采集和历史盘口因子")
    book.add_argument("action", choices=["live","history","offline"])
    book.add_argument("--symbols", default="002130")
    book.add_argument("--count", type=int, default=1)
    book.add_argument("--interval", type=float, default=3)
    book.set_defaults(func=orderbook.run)

    from . import high_frequency
    hf = sub.add_parser("hf", help="新浪5分钟更新或指定日期成交记录与秒级覆盖")
    hf.add_argument("--symbols", default="002130")
    hf.add_argument("--day", help="指定交易日 YYYY-MM-DD 切换为成交明细")
    hf.add_argument("--export", action="store_true", help="离线检查并生成5分钟因子面板")
    hf.add_argument("--refresh", action="store_true")
    hf.set_defaults(func=high_frequency.run)

    from .phase import run as phase_run
    phase = sub.add_parser("phase", help="行情阶段、序列预测与 T+1 仓位回放")
    phase.add_argument("--fit", action="store_true", help="使用本地研究数据重新训练")
    phase.set_defaults(func=phase_run)

    from .transfer_review import run as transfer_run
    transfer = sub.add_parser("transfer", help="沃尔核材跨股预训练与执行时机检验")
    modes = transfer.add_mutually_exclusive_group()
    modes.add_argument("--fit", action="store_true", help="使用本地研究数据重新训练并提取执行价格")
    modes.add_argument("--report", action="store_true", help="仅重绘报告")
    transfer.set_defaults(func=transfer_run)

    from .papers import run as papers_run
    papers = sub.add_parser("papers", help="论文索引、执行成本和多重检验")
    modes = papers.add_mutually_exclusive_group()
    modes.add_argument("--rebuild", action="store_true", help="从本地评分和盘口重建实验")
    modes.add_argument("--report", action="store_true", help="仅重绘报告")
    papers.set_defaults(func=papers_run)

    from .evidence_lab import run as evidence_run
    evidence = sub.add_parser("evidence", help="多周期判断池与突破、反转预警评价")
    actions = evidence.add_mutually_exclusive_group()
    actions.add_argument("--rebuild", action="store_true", help="重建样本并训练")
    actions.add_argument("--fit", action="store_true", help="从本地缓存训练")
    actions.add_argument("--report", action="store_true", help="离线生成报告")
    evidence.set_defaults(func=evidence_run)

    from .tape_lab import run as tape_run
    tape = sub.add_parser("tape", help="盘口多窗口深度学习与跨股评价")
    tape_modes = tape.add_mutually_exclusive_group()
    tape_modes.add_argument("--rebuild", action="store_true", help="从快照重建并训练")
    tape_modes.add_argument("--fit", action="store_true", help="从缓存训练")
    tape_modes.add_argument("--report", action="store_true", help="离线从评分表重绘报告")
    tape.set_defaults(func=tape_run)

    from .signal_lab import run as signals_run
    signals = sub.add_parser("signals", help="全池长短周期信号、消融对照和持仓回测")
    mode = signals.add_mutually_exclusive_group()
    mode.add_argument("--rebuild", action="store_true", help="重建样本、训练并回测")
    mode.add_argument("--fit", action="store_true", help="从样本缓存训练并回测")
    mode.add_argument("--report", action="store_true", help="从已保存的评估结果重算统计")
    mode.add_argument("--book", action="store_true", help="复核本地盘口与沃尔核材逐笔记录")
    signals.set_defaults(func=signals_run)

    from .breakout_lab import run as breakout_run
    breakout = sub.add_parser("breakout", help="突破后续走势与多任务模型分组检验")
    breakout.add_argument("--rebuild", action="store_true", help="从扩样原表重建路径并训练")
    breakout.add_argument("--fit", action="store_true", help="从路径缓存重新训练模型")
    breakout.set_defaults(func=breakout_run)

    from .discovery import run
    discover = sub.add_parser("discover", help="日线纯多因子筛选与时间留出验证")
    discover.add_argument("--posts", help="一舟轻渡_ 公开发言 JSON")
    discover.add_argument("--daily", help="日线 CSV")
    discover.add_argument("--minutes", help="可选5分钟 CSV")
    discover.add_argument("--split", default="2026-01-01")
    discover.add_argument("--bps", type=float, default=10, help="单边交易成本，基点")
    discover.set_defaults(func=run)

    sync = sub.add_parser("sync", help="更新行情、财务、估值与 ETF 份额数据")
    sync.add_argument("--offline", action="store_true", help="不发起网络请求，仅复用本地研究库")
    sync.add_argument("--as-of", dest="as_of", help="数据截止日 YYYY-MM-DD，默认今天")
    sync.add_argument(
        "--no-refresh-shares",
        action="store_true",
        help="跳过沪深交易所最近交易日 ETF 份额刷新",
    )
    sync.set_defaults(func=_cmd_sync)

    build = sub.add_parser("build", help="从本地数据库计算评分/回测并生成全部报告")
    build.add_argument("--as-of", dest="as_of", help="分析截止日 YYYY-MM-DD，仅使用该日及以前的数据")
    build.set_defaults(func=_cmd_build)

    pipeline = sub.add_parser("pipeline", help="在线同步后自动生成全部报告（一键更新）")
    pipeline.add_argument("--offline", action="store_true", help="跳过网络同步，直接用现有数据库生成报告")
    pipeline.add_argument("--as-of", dest="as_of", help="数据与分析截止日 YYYY-MM-DD")
    pipeline.add_argument("--no-refresh-shares", action="store_true", help="跳过交易所最近 ETF 份额刷新")
    pipeline.add_argument(
        "--full-market",
        action="store_true",
        help="核心报告完成后，同步全市场快照/候选历史并生成全市场扫描报告（需联网）",
    )
    pipeline.set_defaults(func=_cmd_pipeline)

    status = sub.add_parser("status", help="查看数据库计数、同步状态与最新评分概况")
    status.set_defaults(func=_cmd_status)

    repair = sub.add_parser("repair", help="仅补全缺失/不完整的日线行情（东财原始价优先，腾讯未复权回退）")
    repair.add_argument("--as-of", dest="as_of", help="补全至该日期，默认今天")
    repair.set_defaults(func=_cmd_repair)

    refresh = sub.add_parser(
        "refresh-prices",
        help="仅强制刷新指数与个股/ETF 日线（东财未复权原始价+涨跌幅优先，替换原有价格）",
    )
    refresh.add_argument("--as-of", dest="as_of", help="刷新至该日期，默认今天")
    refresh.add_argument(
        "--source",
        choices=["auto", "tencent"],
        default="auto",
        help="auto=东财优先，失败回退腾讯原始价+新浪复权事件；tencent=直接使用备用链路",
    )
    refresh.set_defaults(func=_cmd_refresh_prices)

    serve = sub.add_parser("serve", help="本地静态服务器查看交互式研究台")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    serve.set_defaults(func=_cmd_serve)

    fm = sub.add_parser(
        "fullmarket",
        help="全市场扫描：全 A 股 + 全市场 ETF 快照、动态过滤、候选深度评分与报告",
    )
    fm_sub = fm.add_subparsers(dest="fm_command", required=True)
    for name, help_text, include_sync in (
        ("sync", "同步全市场快照、动态过滤与深度候选历史", True),
        ("build", "按当前全市场快照计算深度评分并生成全市场报告", False),
        ("run", "同步全市场并生成全市场报告（一键运行）", True),
    ):
        p = fm_sub.add_parser(name, help=help_text)
        p.add_argument("--as-of", dest="as_of", help="截止/快照日期 YYYY-MM-DD，默认今天")
        if include_sync:
            history_group = p.add_mutually_exclusive_group()
            history_group.add_argument("--skip-history", action="store_true", help="仅刷新快照与初筛，不抓候选历史（用于调试）")
            history_group.add_argument("--refresh-history", action="store_true", help="强制重抓全部深度候选历史")
            p.add_argument("--stock-deep", type=_nonnegative_int, default=None, help="覆盖配置中的股票深度候选数量（非负整数）")
            p.add_argument("--etf-deep", type=_nonnegative_int, default=None, help="覆盖配置中的 ETF 深度候选数量（非负整数）")
        p.set_defaults(func=_cmd_fullmarket)

    live = sub.add_parser(
        "live",
        help="近实时监控台：轮询全市场行情并自动刷新候选/观察池实时页面",
    )
    live.add_argument("--once", action="store_true", help="仅拉取一次实时快照并生成 realtime.html 后退出")
    live.add_argument("--host", default="127.0.0.1")
    live.add_argument("--port", type=int, default=8767)
    live.add_argument("--interval", type=int, default=15, help="交易时段轮询间隔秒数，默认15；非交易时段自动放慢")
    live.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    live.set_defaults(func=_cmd_live)

    ref = sub.add_parser(
        "reference",
        help="雪球参考组合 · 历史调仓逻辑分析 · 高增长高质量候选与决策辅助",
    )
    ref_sub = ref.add_subparsers(dest="ref_command", required=True)
    ref_build = ref_sub.add_parser("build", help="用本地参考组合数据生成分析、CSV、JSON 与决策台")
    ref_build.add_argument("--as-of", default="2026-12-21", help="行情/基本面截止日，默认 2026-12-21")
    ref_build.set_defaults(func=_cmd_reference)

    lib = sub.add_parser(
        "library",
        help="因子库与策略库：219因子/9族（内置23 + Qlib Alpha158 + 文献经典16 + Alpha101 22）+ 文献22条 + 5策略/筛选器",
    )
    lib_sub = lib.add_subparsers(dest="library_command", required=True)
    lib_build = lib_sub.add_parser("build", help="构建因子库/策略库 JSON + CSV（并生成 library.html，若模板存在）")
    lib_build.add_argument("--as-of", default="2026-12-21", help="IC与快照截止日，默认 2026-12-21")
    lib_build.set_defaults(func=_cmd_library)

    cnn = sub.add_parser(
        "cnn",
        help="单股 CNN 实验：60日量价/估值/PIT基本面窗口预测未来5日收益；独立输出到 <symbol>/ 文件夹",
    )
    cnn.add_argument("--symbol", default="002130", help="核心股票池代码，默认002130 沃尔核材")
    cnn.add_argument("--as-of", default="2026-12-21", help="数据截止日，默认2026-12-21")
    cnn.add_argument("--window", type=int, default=60, help="输入窗口交易日数，默认60")
    cnn.add_argument("--horizon", type=int, default=5, help="预测未来收益天数，默认5")
    cnn.add_argument("--epochs", type=int, default=80, help="最大训练轮数，默认80")
    cnn.add_argument("--seeds", default="42,202,777", help="seed列表，逗号分隔，默认42,202,777")
    cnn.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="cpu/cuda/auto")
    cnn.set_defaults(func=_cmd_cnn)

    intraday = sub.add_parser(
        "cnn-intraday",
        help="单股分钟级 CNN 实验：Sina 5/15/30/60分钟K线（公开接口最多约1023根）；输出到 <symbol>/intraday/",
    )
    intraday.add_argument("--symbol", default="002130", help="股票代码，默认002130 沃尔核材")
    intraday.add_argument("--as-of", default="2026-12-21", help="数据截止日，默认2026-12-21")
    intraday.add_argument("--scale", type=int, default=60, choices=[5, 15, 30, 60], help="分钟周期，默认60")
    intraday.add_argument("--window", type=int, default=24, help="输入窗口K线根数，默认24")
    intraday.add_argument("--horizon", type=int, default=4, help="预测未来K线根数，默认4")
    intraday.add_argument("--epochs", type=int, default=80, help="最大训练轮数，默认80")
    intraday.add_argument("--seeds", default="42,202,777", help="seed列表，默认42,202,777")
    intraday.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="cpu/cuda/auto")
    intraday.add_argument("--refresh", action="store_true", help="重新抓取Sina分钟数据")
    intraday.set_defaults(func=_cmd_cnn_intraday)

    five = sub.add_parser(
        "cnn-5min",
        help="单股5分钟CNN（使用用户提供的2020–2026长历史5分钟数据；输出到 002130/intraday/5min/）",
    )
    five.add_argument("--symbol", default="002130", help="股票代码，默认002130 沃尔核材")
    five.add_argument("--window", type=int, default=36, help="窗口K线数，默认36")
    five.add_argument("--horizon", type=int, default=6, help="预测未来K线数，默认6（30分钟）")
    five.add_argument("--epochs", type=int, default=30, help="最大训练轮数，默认30")
    five.add_argument("--seeds", default="42,202,777", help="seed列表，默认42,202,777")
    five.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="cpu/cuda/auto")
    five.set_defaults(func=_cmd_cnn_5min)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("\n已中断。")
        return 130
    except Exception as exc:  # noqa: BLE001
        print(f"[错误] {type(exc).__name__}: {exc}")
        if "--debug" in (argv or []):
            raise
        return 1
