"""Daily cross-sectional diagnostics for breakout continuation."""
import pandas as pd
import numpy as np
from .expanded import ROOT
from .expanded_audit import hac

OUT = ROOT.parents[2]/'reports'/'breakout'
METRICS = 'success loss10 net5 net20 base20 skip locked'.split()
FACTORS = ['up','alpha','safe','squeeze','dry','volume','prior_hits','range','extension','mom20']


def bucket(x):
    rank = x.groupby(level=0).rank(pct=True)
    return np.ceil(rank*5)


def ic(x,y):
    a,b = [v.groupby(level=0).rank() for v in (x,y)]
    a,b = [v-v.groupby(level=0).transform('mean') for v in (a,b)]
    def total(v):
        return v.groupby(level=0).sum()
    return total(a*b)/np.sqrt(total(a*a)*total(b*b))


def interval(x):
    x = x.dropna().sort_index()
    err = 1.96*hac(x,lag=21)
    return dict(days=len(x),mean=x.mean(),lo=x.mean()-err,hi=x.mean()+err)


def evaluate(d):
    d = d.copy()
    d['safe'] = -d.risk
    d['n'] = d.groupby('date').code.transform('size')
    d = d[d.n>=25].set_index('date').sort_index()
    results, curves, checks = [], [], []
    for period,g in d.groupby('period'):
        daily = g.groupby(level=0)[METRICS].mean()
        curves.append(dict(period=period,factor='all',q=0,days=len(daily),**daily.mean()))
        for factor in FACTORS:
            sub = g.loc[np.isfinite(g[factor])].copy()
            sub['q'] = bucket(sub[factor])
            if factor in ('up','alpha','safe'):
                g = g.copy()
                g[factor+'_q'] = sub.q
            groups = sub.groupby([sub.index,'q'])[METRICS].mean()
            for q,part in groups.groupby(level=1):
                curves.append(dict(period=period,factor=factor,q=q,days=len(part),**part.mean()))
            top = groups.xs(5,level=1)
            for metric,series in [('rank_ic',ic(sub[factor],sub.net20)),
                                  ('vs_universe',top.net20-top.base20),
                                  ('vs_breakouts',top.net20-daily.net20),
                                  ('hit_change',top.success-daily.success),
                                  ('loss_change',top.loss10-daily.loss10)]:
                results.append(dict(period=period,factor=factor,metric=metric,**interval(series)))
        for key,flag in [('strong',g.breadth>=.5),('weak',g.breadth<.5),
                         ('first',g.prior_hits==0),('repeat',g.prior_hits>0),
                         ('dry_squeeze',(g.dry<.8)&(g['squeeze']<.8))]:
            a = g[flag].groupby(level=0)
            table = a[METRICS].mean().loc[a.size()>=5]
            checks.append(dict(period=period,rule=key,**table.mean(),
                               **interval(table.net20-daily.loc[table.index].net20)))
        g[g.code=='002130'].reset_index().to_csv(OUT/f'wooer_{period}.csv',index=False)
        g.groupby([g.index.year,'alpha_q'])[METRICS].mean().to_csv(OUT/f'annual_{period}.csv')
    for name,rows in [('quintiles',curves),('effects',results),('rules',checks)]:
        pd.DataFrame(rows).to_csv(OUT/f'{name}.csv',index=False)


def run(args):
    if args.rebuild:
        from .breakout_paths import run as build
        build()
    if args.fit or args.rebuild:
        from .breakout_model import run as train
        train()
    OUT.mkdir(parents=True,exist_ok=True)
    cache = ROOT/'path_scores.parquet'
    if not cache.exists():
        raise FileNotFoundError('请先运行 python -m quantlab.expand_data 和 python -m quantlab breakout --rebuild')
    scores = pd.read_parquet(cache)
    if scores.duplicated(['date','code']).any() or not scores.period.isin(['valid','test']).all():
        raise ValueError('评分缓存存在重复记录或非评估期数据')
    evaluate(scores)
    robustness(scores)
    report()
    print(OUT)
    return 0


def robustness(d):
    results = []
    for period,frame in d.groupby('period'):
        for universe,group in [('all',frame),('filled',frame[~frame.skip & ~frame.locked])]:
            g = group.dropna(subset=['range']).set_index('date').sort_index()
            g = g[g.groupby(level=0).code.transform('size')>=25]
            q = bucket(g.alpha)
            low = bucket(-g.range)
            ref = g.groupby(level=0)[METRICS].mean()
            naive = g[low==5].groupby(level=0)[METRICS].mean()
            top = g[q==5].groupby(level=0)[METRICS].mean()
            weight = q / q.groupby(level=0).transform('sum')
            tilt = g[METRICS].mul(weight,axis=0).groupby(level=0).sum()
            # Match each top name against non-top names within date, size and volatility.
            size = np.ceil(g.cap.groupby(level=0).rank(pct=True)*3)
            keys = [g.index,size,low]
            other = g.net20.where(q<5).groupby(keys)
            spread = (g.net20-other.transform('mean')).where((q==5)&(other.transform('count')>=3))
            by_day = spread.groupby(level=0)
            matched = by_day.mean().where(by_day.count()>=5)
            sessions = g.groupby(level=0).session.first()
            for name,portfolio,delta in [('low_range',naive,naive.net20-ref.net20),
                                         ('top_vs_low',top,top.net20-naive.net20),
                                         ('tilt',tilt,tilt.net20-ref.net20),
                                         ('matched',None,matched)]:
                offsets = delta.groupby(sessions%20).mean()
                stats = portfolio.mean().to_dict() if portfolio is not None else {}
                results.append(dict(period=period,universe=universe,method=name,
                                    **stats,**interval(delta),positive_offsets=(offsets>0).sum(),
                                    min_offset=offsets.min(),max_offset=offsets.max()))
    pd.DataFrame(results).to_csv(OUT/'robustness.csv',index=False)


def report():
    curves = pd.read_csv(OUT/'quintiles.csv')
    checks = pd.read_csv(OUT/'robustness.csv')
    html = ['''<!DOCTYPE html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>QS-Store · 突破研究</title>
<style>body{font:16px/1.7 system-ui;background:#eef3f4;color:#143449;margin:3% auto;padding:0 4%;max-width:960px}
section{background:#fff;border-radius:14px;padding:18px;margin:20px 0;overflow:auto}
th,td{border-bottom:1px solid #dae4eb;padding:6px;text-align:right;white-space:nowrap}
table{width:100%;font-variant-numeric:tabular-nums}h2{font-size:20px;color:#006c65}
small{color:#37637a}a{color:#006c65}</style>
<small>QS-STORE　 /　沪深日线　 /　20 日持有期</small>
<h1>突破后，哪些股票能走得更远？</h1>
<p>按天比较同批突破股。上涨组追求持续上涨，收益组按预测相对收益排序，防守组优先选低风险。三组各取评分最高的约五分之一，可互相重叠。</p>
<p>持续上涨指期末净收益至少 15% 且途中收盘亏损不超过 8%。深亏指任何一天收盘相对买入亏损达到 10%。基准为同日全部合格股票。</p>''']
    for period,title in [('test','2024 年至 2026 年 9 月'),('valid','2021 至 2023 年')]:
        part = curves[curves.period==period]
        table = part[part.factor.isin(['all','up','alpha','safe']) & part.q.isin([0,5])].copy()
        table.index = ['全部突破','上涨组','收益组','防守组']
        tab = part[part.factor=='alpha'].set_index('q')
        html.append(f'<section><h2>{title} · {int(table.days.iloc[0])} 个信号日</h2>')
        for df in [table,tab]:
            sub = df[['net5','net20','base20','success','loss10','skip']]
            sub.columns = ['5 日净收益','20 日净收益','20 日基准','持续上涨','深亏','未买入']
            html.append(sub.to_html(float_format='{:.2%}'.format,border=0))
            if df is table:
                html.append('<h3>预测相对收益由低到高分为五组</h3>')
        row = checks[(checks.period==period)&(checks.method=='top_vs_low')&(checks.universe=='all')].iloc[0]
        html.append(f'<p>剔除历史振幅缺失后，收益组相对简单低振幅组的 20 日差值为 {100*row["mean"]:+.2f} 个百分点，近似 95% 区间为 [{100*row.lo:+.2f}, {100*row.hi:+.2f}] 个百分点。</p></section>')
    html.append('''<section><h2>统计边界</h2>训练截止 2020 年。次日收盘买，单边成本 10 基点。无法买入按现金计，卖出受限按市值估算。仅统计至少 25 只突破股的日期。各日等权，持有期重叠，不能连乘年化。区间采用 21 阶 Newey-West，未校正多重比较。未模拟资金占用或订单排队。</section></html>''')
    (OUT/'index.html').write_text(''.join(html),encoding='utf8')


if __name__ == '__main__':
    from argparse import Namespace
    run(Namespace(fit=False, rebuild=False))
