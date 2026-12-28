"""Offline comparative dashboard. No external JavaScript or network requests."""
import pandas as pd
from .evidence_lab import OUT,EVENTS,NAMES

POOLS = {'wooer_l2':'沃尔核材 · 30 日十档','wooer':'沃尔核材 · 168 日成交','six':'沪深六股 · 18 日五档'}


def render(result):
    daily = pd.read_csv(OUT/'daily.csv')
    def select(key,labels):
        items = ''.join(f'<option value="{k}">{v}</option>' for k,v in labels.items())
        return f'<select id="{key}" aria-label="{key}">{items}</select>'
    doc = ['''<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>QS-Store · 转折预警</title><style>
body{background:#f0f5f6;color:#173244;font:16px/1.65 system-ui;max-width:1140px;margin:3% auto;padding:0 3%}
section{background:white;padding:18px;margin:16px 0;border-radius:12px;overflow:auto}
table{width:100%;font-variant-numeric:tabular-nums;border-collapse:collapse}
td,th{text-align:right;padding:7px;white-space:nowrap;border-bottom:1px solid #dbe6ea}
h2{color:#00655d;font-size:20px}small{color:#456476}select{padding:8px;font:inherit;max-width:100%;margin:5px}tr:hover{background:#e6f7f2}
summary{cursor:pointer;color:#00655d;font-weight:600}</style>
<small>QS-STORE　 /　多周期判断池　 /　历史样本评价</small>
<h1>什么信息能提前识别突破与转跌？</h1>
<p>选择一套样本和一个目标，比较同一批时点的预测表现。两个沃尔核材样本有重叠，不能合并计算。</p>''',
           select('pool',POOLS),select('event',EVENTS)]
    for pool,title in POOLS.items():
        for event,desc in EVENTS.items():
            g=result[(result.pool==pool)&(result.event==event)].set_index('branch')
            base=g.iloc[0]
            doc.append(f'<section id="{pool}-{event}"><h2>{title} · {desc}</h2>'
                       f'<p>测试期 {int(base.days)} 日，共 {int(base.n):,} 个候选时点，'
                       f'其中 {int(base.positives)} 个满足条件，占 {base.base:.2%}。</p>')
            frame=g[['auc','brier','selected','false_alarms','misses','precision','recall']].copy()
            frame.index=frame.index.map(NAMES)
            frame.columns=['AUC','概率误差','预警','误报','漏报','命中率','召回率']
            doc.append(frame.to_html(border=0,float_format='{:.4f}'.format,
                formatters={'命中率':'{:.1%}'.format,'召回率':'{:.1%}'.format}))
            doc.append('<p>区间位置为独立基准。其后逐行添加输入，最后的独立对照仅使用日内信息与可用盘口及订单。AUC 越高、概率误差越低越好。预警阈值取各模型训练得分的第 90 百分位，测试期预警次数可不同。</p>')
            frame=g[['separate','wins','rate','mean30','median30']].copy()
            frame.index=frame.index.map(NAMES)
            frame.columns=['保留预警','命中','命中率','半小时平均涨跌','半小时中位涨跌']
            doc.append('<h2>同股同日每次预警后等待 30 个交易分钟</h2>')
            doc.append(frame.to_html(border=0,float_format='{:.2%}'.format))
            doc.append('<p>涨跌以判断前最后成交价为起点，未扣费。预警命中描述价格路径，不能代替收益评价。</p>')
            part=daily[(daily.pool==pool)&(daily.event==event)]
            table=part.pivot_table(index='date',columns='branch',values='brier').reindex(columns=g.index)
            table.columns=table.columns.map(NAMES)
            doc.append('<details><summary>逐日概率误差 · 同日多股等权</summary>'+
                       table.to_html(border=0,float_format='{:.4f}'.format)+'</details></section>')
    doc.append('''<section><h2>预警口径</h2>
    <p>每分钟判断一次。突破要求未来五分钟价格越过前半小时高点至少一分钱，并达到随波动调整的最低涨幅。高位转跌只在前半小时上涨且价格在区间上部 30% 时判断。持续性要求半小时后仍在相应参考价一侧。相邻时点标签可以重叠。</p>
    <p>沃尔核材十档样本分布在 2026 年 4 月和 7 月，只有十个测试日。六股样本和成交长样本另行训练。历史检验没有模拟交易成本、可卖库存和成交限制。</p></section>
    <script>const pool=document.getElementById('pool'),eventSelect=document.getElementById('event');
    function update(){document.querySelectorAll('section[id]').forEach(s=>s.hidden=s.id!==pool.value+'-'+eventSelect.value)}
    pool.onchange=eventSelect.onchange=update;update();</script></html>''')
    (OUT/'index.html').write_text(''.join(doc),encoding='utf8')
