"""Offline report generated from the saved test statistics."""
import pandas as pd
from .transfer_review import EVENTS, NAMES, OUT


def table(data,labels):
    frame=data[list(labels)].rename(columns=labels)
    return '<div>'+frame.to_html(index=False,border=0,na_rep='—',float_format=lambda v:f'{v:.5f}')+'</div>'


def render():
    metrics=pd.read_csv(OUT/'metrics.csv')
    paired=pd.read_csv(OUT/'paired.csv')
    orders=pd.read_csv(OUT/'execution.csv')
    html=['''<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>沃尔核材 · 跨股预训练</title>
<style>
body{max-width:1120px;margin:auto;padding:24px;background:#f4f7f9;color:#142e44;font:16px/1.6 system-ui}
h2{margin-top:2em}div{overflow:auto}table{width:100%;border-collapse:collapse;background:white}
td,th{padding:8px 12px;white-space:nowrap;text-align:right}td:first-child,th:first-child{text-align:left}
th{background:#145b60;color:white}tr:nth-child(even){background:#e8f2f2}
a,summary{color:#116961;cursor:pointer}summary{padding:12px 0}
</style><main><small>QS-Store　/　002130　/　研究回放</small>
<h1>跨股学习能提前发现突破和转跌吗？</h1>
<p>先比较同样输入下的单股模型与跨股模型，再看买卖时机。两组测试覆盖不同月份，不能用组间差值推断盘口的贡献。</p>
<a href="#trade">成交</a>　<a href="#depth">盘口</a>　<a href="#paired">逐日检验</a>''']
    for pool,title in [('trade','成交'),('depth','成交与盘口订单')]:
        m=metrics[metrics.pool==pool].copy()
        html.append(f'<h2 id="{pool}">{title} · {m.days.max()} 个测试日</h2>')
        pivot=m.pivot(index='model',columns='event',values='brier').loc[list(NAMES),list(EVENTS)]
        pivot=pivot.rename(index=NAMES).rename_axis('模型').reset_index()
        html.append('<p>按时点统计的 Brier 分数越低越好。转跌两项只评价已上涨的候选时点。</p>')
        html.append(table(pivot,{'模型':'模型',**EVENTS}))
        m['model']=m.model.map(NAMES)
        m['event']=m.event.map(EVENTS)
        html.append('<details><summary>查看发生率、平均预测与区分度</summary>'+table(m,dict(
            event='事件',model='模型',n='时点',prevalence='发生率',avg_probability='平均预测',auc='AUC'))+'</details>')
        html.append('<h3>已有订单应立即执行还是等半小时？</h3><p>正数表示价格更有利，单位为基点。按同钟点等待比例匹配后的差值给出逐日重采样 95% 区间。少于 30 天不估区间。未模拟撮合和冲击。</p>')
        for side,label in [('buy','买入'),('sell','卖出现有持仓')]:
            f=orders[(orders.pool==pool)&(orders.side==side)].copy()
            f['model']=f.model.map(NAMES)
            html.append('<details '+('open' if side=='buy' else '')+'><summary>'+label+'</summary>'+table(f,dict(
                model='模型',n='订单数',wait_rate='等待比例',vs_immediate='相对立即执行',vs_clock='同钟点差值',
                clock_lo='区间下限',clock_hi='区间上限',after_1bp='再扣 1 bp',positive_days='差值为正天数'))+'</details>')
    html.append('<h2 id="paired">成交组逐日配对检验</h2><p>差值为对照减候选的日均概率误差，正值有利于候选。区间未校正。20 项单侧检验经 Holm 校正后，'
                f'{(paired.holm<.05).sum()} 项低于 0.05。日期已重复用于研究，结果只供探索。</p>')
    html.append(table(paired.replace({'event':EVENTS,'candidate':NAMES,'baseline':NAMES}),dict(
        event='事件',candidate='候选',baseline='对照',mean='差值',lo='下限',hi='上限',better_days='改善天数',holm='Holm p')))
    html.append('</main></html>')
    (OUT/'index.html').write_text('\n'.join(html),encoding='utf8')
