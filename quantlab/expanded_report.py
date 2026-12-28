"""Detailed report on expanded daily data and the single-stock overlap."""
import duckdb
import numpy as np
import pandas as pd
from .expanded import REPORT,ROOT
from .expanded_audit import hac


def period(x):
    return np.select([x<'2021',x<'2024'],['2011-20','2021-23'],'2024-26')


def summarize(x):
    return pd.Series(dict(n=len(x),mean=x.mean(),lo=x.mean()-1.96*hac(x),hi=x.mean()+1.96*hac(x)))


def single_breakout():
    panel=duckdb.sql(f"""select date,close*factor as px, high*factor as hi, amount,
        is_st,circ_mv from '{ROOT}/panel.parquet' where stock_code='002130' order by date""").df()
    dates=duckdb.sql(f"select distinct date from '{ROOT}/panel.parquet' order by date").df().date
    d=panel.set_index('date').reindex(dates)
    eligible=(d.amount.rolling(20).mean()>=5e7)&(d.circ_mv>0)&(d.is_st==False)&d.px.shift(60).notna()
    eligible &= (d.amount>0)&d.px.pct_change(fill_method=None).rolling(20).mean().notna()
    d['session']=np.arange(len(d))
    d['event']=d.px>d.hi.rolling(20).max().shift()
    d['skip']=~(d.amount.shift(-1)>0)|(d.px.pct_change(fill_method=None).shift(-1)>=.098)
    d['net']=(d.px.ffill().shift(-6)/d.px.shift(-1)*.999/1.001-1).where(~d.skip,0)
    d['period']=period(d.index.strftime('%Y-%m-%d'))
    d=d[eligible & (d.period==d.period.shift(-6)) & (d.index.year>=2011) & d.net.notna()]
    d.loc[d.event,['period','session','skip','net']].to_csv(REPORT/'single_events.csv')


def separated(frame):
    keep=[]
    last=-5
    for i in frame.session:
        keep.append(i-last>=5)
        if keep[-1]:
            last=i
    return frame.loc[keep]


def diagnostics():
    events=pd.read_csv(REPORT/'single_events.csv').sort_values('session')
    rows=[]
    for label,group in events.groupby('period'):
        for kind,g in [('全部',group),('持有期不重叠',separated(group))]:
            x=g.net
            rows.append(dict(period=label,sample=kind,n=len(g),skip=int(g.skip.sum()),
                             mean=x.mean(),median=x.median(),positive=(x>0).sum(),
                             without_top3=x.sort_values().iloc[:-3].mean()))
    result=pd.DataFrame(rows)
    result.to_csv(REPORT/'single_breakout.csv',index=False)
    print(result)


def build():
    frame=pd.read_csv(REPORT/'breakout.csv')
    frame['period']=period(frame.date)
    frame=frame[frame.period==period(frame.exit_date)]
    detail=frame.groupby(['period','method']).excess.apply(summarize).unstack()
    detail.to_csv(REPORT/'controlled.csv')
    print(detail.round(5))
    events=pd.read_csv(REPORT/'events.csv')
    annual=events[(events.trend=='全体') & (events.signal=='突破二十日高点')].copy()
    annual['excess']=annual.net-annual.matched
    year=annual.groupby(annual.date.str[:4]).excess.mean()
    year.to_csv(REPORT/'annual.csv')
    print(year.round(4))
    summary=pd.read_csv(REPORT/'summary.csv')
    pivot=summary.pivot(index='signal',columns='period',values='excess')
    pivot['最近净收益']=summary[summary.period=='2024-26'].set_index('signal').net
    pivot['最近信号日数']=summary[summary.period=='2024-26'].set_index('signal').sessions
    table=pivot.sort_values('2024-26').to_html(formatters={k:'{:+.3%}'.format for k in pivot.columns[:-1]},border=0)
    chart=''.join(f'<div>{y}<i style="width:{abs(v)*5500:.1f}%"></i>{v:.2%}</div>' for y,v in year.items())
    doc="""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>沪深股票事件检验</title><style>body{font:16px/1.7 system-ui;color:#18324b;background:#f1f5f9;max-width:980px;margin:32px auto;padding:0 4%}section{background:white;padding:20px;margin:18px 0;overflow:auto;border-radius:12px}th,td{padding:8px;border-bottom:1px solid #dce6ec;text-align:right;white-space:nowrap}table{width:100%}i{display:inline-block;height:12px;background:#bd5549;margin:0 12px;max-width:75%}small{color:#466781}h2{font-size:20px}</style>
<small>2010—2026　/　沪深 5,497 只股票　/　14,223,936 条日线</small>
<h1>追买新高之后，五天内发生了什么？</h1>
<section>收盘价突破前 20 个交易日最高价后，次日收盘买入、持有五日。最近一段平均净收益 −0.93%，同日同流通市值组为 +0.05%。再控制前期动量和当日涨幅，差距仍有 −0.70 个百分点。历史平均不代表每次突破都失败。</section>
<section><h2>三个时期的 5 日平均超额收益</h2>"""+table+"""<p>前 3 列为同日同流通市值对照后的差值，最近一段为 2024 年至 2026 年 9 月。净收益含买卖各 10 基点费用。各行入选日期不同，信号日过少时不作稳定性判断。</p></section>
<section><h2>20 日新高组逐年相对表现</h2>"""+chart+"""<small>按信号发生年汇总，2026 年只到 9 月。条越长表示当年平均落后越多。</small></section>
<section><h2>为何不能直接套用到沃尔核材</h2><p>沪深检验比较同日不同股票，个股调仓需要比较不同时点。2024 年起，沃尔核材 50 次突破平均净收益 +2.95%。按时间只保留持有期不重叠的信号，剩下 28 次，平均 +1.40%，中位数 −0.42%，其中 2 次买入受限按现金计。事后去掉收益最高的 3 次，均值为 −1.50%。这项检验衡量结果对少数大涨的依赖，不能用于事前筛选。</p><p>沃尔核材 2026 年 9 月至 12 月 18 日的逐笔样本中，承接确认比例的三日均值处于近期高位后持有五日仅 12 次，平均亏损 1.68%。未看到稳定的多头收益。</p><p>主检验存在重叠持有期，无法卖出的证券按市值计价。表内为各事件日等权平均，不能直接连乘或年化。详见同包方法说明和 CSV。</p></section>"""
    (REPORT/'index.html').write_text(doc,encoding='utf8')


if __name__=='__main__':
    if (ROOT/'panel.parquet').exists():
        single_breakout()
    diagnostics()
    build()
