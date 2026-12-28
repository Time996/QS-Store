"""Fixed-direction exploratory long-only screens on a short, fixed panel."""
import pandas as pd
import numpy as np

from .book_history import ROOT
from .discovery import rebalance

FACTORS = ["mean_obi5","cancel_skew","fast_cancel_skew","large_flow","persistence",
           "refill_skew","active_flow","combined"]


def evaluate(panel, prices, horizon, fee):
    close = prices.pivot(index="date",columns="code",values="close").sort_index()
    if close.isna().any().any() or (close<=0).any().any() or (prices.volume<=0).any():
        raise ValueError("日线缺失或不可交易")
    days = sorted(panel.date.unique())
    days = [d for d in days if close.index.get_loc(d)+1+horizon<len(close)]
    limits = np.array([.198 if c.startswith("30") else .098 for c in close.columns])
    rows = []
    for name in ["equal",*FACTORS]:
        weights = np.zeros(len(close.columns))
        for day in days[::horizon]:
            pos = close.index.get_loc(day)
            entry, exit_day = close.index[[pos+1,pos+1+horizon]]
            target = np.ones(len(weights))/len(weights)
            if name != "equal":
                scores = panel.loc[panel.date==day].set_index("code")[name].reindex(close.columns)
                if not np.isfinite(scores).all():
                    raise ValueError(f"{day} {name} 缺因子")
                selected = scores >= scores.nlargest(2).min()
                target = (selected/selected.sum()).to_numpy()
            move = (close.loc[entry]/close.loc[day]-1).to_numpy()
            blocked = ((move>=limits) & (target>weights)) | ((move<=-limits) & (target<weights))
            held, turnover = rebalance(weights,target,move,limits,np.ones(len(target),bool),fee)
            cash = max(0.,1-held.sum()-turnover*fee)
            values = held*(close.loc[exit_day]/close.loc[entry]).to_numpy()
            net = cash+values.sum()
            weights = values/net
            rows.append(dict(factor=name,days=horizon,bps=fee*10000,signal=day,
                             entry=entry,exit=exit_day,net=net-1,turnover=turnover,
                             blocked=int(blocked.sum()), cash=cash,locked_at_end=0.,
                             holdings=" ".join(close.columns[held>1e-8])))
        exit_move = (close.iloc[pos+1+horizon]/close.iloc[pos+horizon]-1).to_numpy()
        liquid = weights[exit_move>-limits].sum()
        rows[-1]["locked_at_end"] = weights[exit_move<=-limits].sum()
        rows[-1]["net"] = (1+rows[-1]["net"])*(1-liquid*fee)-1
        rows[-1]["turnover"] += liquid
    return pd.DataFrame(rows)


def combine(panel):
    inputs = ["fast_cancel_skew","large_flow","refill_skew"]
    return panel.assign(combined=panel.groupby("date")[inputs].rank(pct=True).mean(axis=1))


def robustness(panel,prices):
    """Remove one stock at a time, or shift five-day rebalance dates."""
    checks = []
    for omitted in [None,*sorted(panel.code.unique())]:
        subset = combine(panel[panel.code!=omitted])
        for horizon in [1,5]:
            for offset in range(horizon if omitted is None else 1):
                dates = sorted(subset.date.unique())[offset:]
                raw = evaluate(subset[subset.date.isin(dates)],prices[prices.code!=omitted],horizon,.001)
                wealth = (1+raw.pivot(index="signal",columns="factor",values="net")).prod()
                for name in FACTORS:
                    checks.append(dict(omitted=omitted or "none",factor=name,days=horizon,
                        offset=offset,locked_at_end=raw.loc[raw.factor==name,"locked_at_end"].sum(),net=wealth[name]-1,excess=wealth[name]-wealth["equal"]))
    pd.DataFrame(checks).to_csv(ROOT/"robustness.csv",index=False)


def run():
    panel = pd.read_csv(ROOT/"behavior.csv").merge(pd.read_csv(ROOT/"daily_book.csv"),
        on=["date","code"],validate="one_to_one")
    if len(panel)!=108:
        raise ValueError("样本不全")
    panel = combine(panel)
    prices = pd.read_csv(ROOT/"prices.csv")
    robustness(panel,prices)
    ledger = pd.concat([evaluate(panel,prices,h,b) for h in [1,5] for b in [.001,.002]])
    ledger.to_csv(ROOT/"ledger.csv",index=False)
    out = []
    for (days,bps),group in ledger.groupby(["days","bps"]):
        returns = group.pivot(index="signal",columns="factor",values="net")
        net = (1+returns).prod()-1
        for name in returns:
            curve = np.r_[1,(1+returns[name]).cumprod()]
            out.append(dict(days=days,bps=bps,factor=name,periods=len(returns),net=net[name],
                excess=net[name]-net["equal"],win_rate=(returns[name]>returns.equal).mean(),
                period_drawdown=(curve/np.maximum.accumulate(curve)-1).min()))
    table = pd.DataFrame(out)
    table.to_csv(ROOT/"results.csv",index=False)
    print(table[table.bps==10].round(4).to_string(index=False))


if __name__=="__main__":
    run()
