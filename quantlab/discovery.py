"""Daily A-share research. Long-only, self-financing, next-close execution."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import write_json


def five_minute_features(bars, calendar, codes):
    """Require end-labelled bars in China time. Never fill missing sessions."""
    times = pd.to_datetime(bars.datetime)
    grid = [h * 60 + m + i for h, m in [(9, 30), (13, 0)] for i in range(5, 121, 5)]
    valid = times.dt.minute + 60 * times.dt.hour
    if (not valid.isin(grid).all() or times.dt.second.any()
            or bars.duplicated(["code", "datetime"]).any()):
        raise ValueError("5分钟时间戳不符合收盘时标或存在重复")
    panel = bars.assign(date=times.dt.normalize(), minute=valid).pivot(
        index=["date", "code"], columns="minute", values="close").reindex(columns=grid)
    panel = panel.reindex(pd.MultiIndex.from_product([calendar, codes], names=["date","code"]))
    if not (np.isfinite(panel) & (panel > 0)).all().all():
        raise ValueError(f"5分钟缺失或无效 {int((~(np.isfinite(panel) & (panel > 0))).sum().sum())} 根，无法进行同池比较")
    signals = {"尾盘反转": -(panel[900] / panel[870] - 1).unstack(),
            "低日内波动": -np.log(panel).diff(axis=1).std(axis=1).unstack()}


    if "volume" in bars:
        if not (np.isfinite(bars.volume) & (bars.volume >= 0)).all():
            raise ValueError("5分钟成交量无效")
        keys = [times.dt.normalize().rename("date"), bars.code]
        flow = bars.volume.groupby(keys).sum()
        tail = bars.volume.where(valid > 870, 0).groupby(keys).sum()
        signals["尾盘量占比"] = (tail / flow.replace(0, np.nan)).unstack().reindex(
            index=calendar, columns=codes)
    return signals


def features(bars):
    def wide(col):
        return bars.pivot(index="date", columns="code", values=col).sort_index()
    close, high, low, volume = map(wide, ["close", "high", "low", "volume"])
    ret = close.pct_change(fill_method=None)
    quiet = -ret.rolling(20).std()
    reversal = -close.pct_change(5, fill_method=None)
    signals = {
        "低振幅": -((high-low)/close.shift()).rolling(20).mean(),
        "低波动": quiet, "短期反转": reversal,
        "低极端收益": -ret.rolling(20).max(),
        "量能收缩": -volume.rolling(5).mean()/volume.rolling(20).mean(),
        "中期动量": close.shift(5)/close.shift(60)-1,
        "低波动反转": quiet.rank(axis=1, pct=True) + reversal.rank(axis=1, pct=True),
    }
    return close, volume, signals


def rebalance(weights, target, move, limits, tradable, cost):
    # Sell first. Blocked sales remain invested, blocked purchases stay in cash.
    sell = np.where(tradable & (move > -limits), np.maximum(weights-target, 0), 0)
    buy = np.where(tradable & (move < limits), np.maximum(target-weights, 0), 0)
    cash = max(0., 1-weights.sum()+sell.sum()*(1-cost))
    if buy.sum():
        buy *= min(1., cash/(buy.sum()*(1+cost)))
    traded = buy.sum()+sell.sum()
    return weights-sell+buy, traded


def simulate(close, volume, signal, dates, cost):
    limits = np.array([.198 if c.startswith(("30","68")) else .098 for c in close.columns])
    prices = close.to_numpy()
    weights = np.zeros(len(limits))
    records = []
    for t in dates:
        if signal is None:
            target = np.ones(len(weights))/len(weights)
        else:
            scores = signal.iloc[t].replace([np.inf,-np.inf], np.nan).dropna()
            if len(scores) < 5:
                raise ValueError(f"{close.index[t]} 有效股票少于5只")
            chosen = scores.nlargest(5, keep="all").index
            target = close.columns.isin(chosen).astype(float)/len(chosen)
        entry = prices[t+1]
        weights, traded = rebalance(weights, target, entry/prices[t]-1, limits,
                                    volume.iloc[t+1].to_numpy() > 0, cost)
        cash = max(0., 1-weights.sum()-traded*cost)
        values = prices[t+2:t+7]/entry * weights
        nav = cash+values.sum(axis=1)
        records.append((close.index[t], close.index[t+1], close.index[t+6],
                        nav[-1]-1, traded, nav, weights.copy()))
        weights = values[-1]/nav[-1]
    return records


def metrics(records, benchmark):
    wealth = [1.]
    for row in records:
        wealth.extend(wealth[-1]*row[5])
    equity = np.array(wealth)
    excess = np.array([x[3]-y[3] for x,y in zip(records, benchmark)])
    return dict(net=equity[-1]-1, excess=equity[-1]-np.prod([1+x[3] for x in benchmark]),
                drawdown=(equity/np.maximum.accumulate(equity)-1).min(),
                weekly_excess_ci=block_interval(excess), win_rate=(excess>0).mean(), traded=np.mean([r[4] for r in records]))


def research(bars, split, cost, minutes=None):
    if not 0 <= cost < .1:
        raise ValueError("交易成本超出范围")
    close, volume, signals = features(bars)
    start = max(close[c].first_valid_index() for c in close)
    close = close.loc[start:]
    gaps = {c:list(close.index[close[c].isna()]) for c in close if close[c].isna().any()}
    volume = volume.loc[start:].where(close.notna(),0)
    signals = {k:v.loc[start:].where(volume>0) for k,v in signals.items()}
    close = close.ffill(limit=10)
    if not (np.isfinite(close) & (close>0)).all().all():
        raise ValueError("存在缺失或无效收盘价，请核对交易日、停牌及上市时间")
    if minutes is not None:
        signals.update(five_minute_features(minutes, close.index, close.columns))
    train, test = [], []
    for i in range(60, len(close)-6, 5):
        if close.index[i+6] < split:
            train.append(i)
        elif close.index[i] >= split:
            test.append(i)
    if min(len(train),len(test)) < 12:
        raise ValueError("分割日前后各需至少12个完整持有期")
    results, ledger = {}, []
    for stage, dates in [("train",train), ("test",test)]:
        base = simulate(close, volume, None, dates, cost)
        table = {}
        for name, signal in {"同池等权":None, **signals}.items():
            records = simulate(close, volume, signal, dates, cost)
            table[name] = metrics(records, base)
            for t, entry, end, ret, turnover, _, weights in records:
                ledger.append(dict(stage=stage, factor=name, signal=t, entry=entry, end=end,
                                   net=ret, traded=turnover,
                                   positions={c:w for c,w in zip(close.columns,weights) if w>1e-9}))
        results[stage] = table
        if stage == "train":
            winner = max(signals, key=lambda k: table[k]["excess"])
            results["selected"] = winner if table[winner]["excess"]>0 and table[winner]["net"]>0 else None
    checks = []
    for candidate in signals:
        for offset in range(5):
            days = [d+offset for d in test if d+offset+6 < len(close)]
            for fee in (cost, cost*2):
                base = simulate(close, volume, None, days, fee)
                runs = simulate(close, volume, signals[candidate], days, fee)
                checks.append(dict(factor=candidate, offset=offset, cost=fee, **metrics(runs, base)))
    results["sensitivity"] = checks
    results["robust_candidates"] = [
        name for name in signals
        if results["train"][name]["excess"] > 0
        and results["train"][name]["net"] > 0
        and results["test"][name]["weekly_excess_ci"][0] > 0
        and all(c["net"] > 0 and c["excess"] > 0 for c in checks if c["factor"] == name)
    ]
    results.update(gaps=gaps, start=close.index[0], end=close.index[-1], split=split,
                   names=len(close.columns), periods=[len(train),len(test)], cost=cost,
                   frequency="日线+5分钟" if minutes is not None else "日线")
    return results, ledger


def run(args):
    root = Path(__file__).resolve().parents[1]
    bars = pd.read_csv(args.daily or root/"data/research/daily.csv", dtype={"code":str}, parse_dates=["date"])
    minutes = pd.read_csv(args.minutes, dtype={"code":str}) if args.minutes else None
    results, ledger = research(bars, pd.Timestamp(args.split), args.bps/10000, minutes)
    out = root/"reports"/("discovery_5m" if minutes is not None else "discovery_daily")
    results["evidence"] = evidence(root, args.posts, results["end"])
    write_json(out.with_suffix(".json"), results)
    write_json(out.with_name(out.name+"_ledger.json"), ledger)
    print("训练期入选", results["selected"], "稳健性筛选通过", results["robust_candidates"])
    print(pd.DataFrame(results["test"]).T.drop(columns="weekly_excess_ci").astype(float).round(4))
    return 0


def evidence(root, posts, cutoff):
    """Show source material separately from portfolio construction."""
    snapshot = root/"reports/reference_analysis.json"
    notes = []
    if snapshot.exists():
        ref = json.loads(snapshot.read_text(encoding="utf8"))
        for p in ref["portfolios"]:
            for text in p["snapshot"].get("manager_notes", []):
                notes.append(dict(text=text, url=p["url"], observed=ref["meta"]["fetched_at"],
                                  published=None, author=ref["meta"]["reference_owner"]))
    verified = []
    if posts:
        for item in json.loads(Path(posts).read_text(encoding="utf8")):
            if item["author"] != "一舟轻渡_" or not item["url"].startswith("https://xueqiu.com/"):
                raise ValueError("请核对雪球作者和链接")
            pub, seen = (pd.Timestamp(item[k]) for k in ("published","observed"))
            if pub.tz is None or seen.tz is None or seen < pub or not item["text"].strip():
                raise ValueError("发言需要正文、带时区的发布和采集时间")
            if seen <= cutoff.tz_localize("Asia/Shanghai")+pd.Timedelta(hours=15):
                verified.append(item)
    return {"snapshot_only":notes, "dated_import":verified}


def block_interval(excess):
    # Paired circular bootstrap, blocks of four consecutive rebalance periods.
    n = len(excess)
    rng = np.random.default_rng(42)
    starts = rng.integers(0, n, (4000, (n+3)//4, 1))
    idx = ((starts + np.arange(4)) % n).reshape(4000,-1)[:,:n]
    return np.quantile(excess[idx].mean(axis=1), [.025,.975]).tolist()
