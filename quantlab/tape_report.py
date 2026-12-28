"""Standalone, filterable metrics across nested information sets."""
import pandas as pd
from .tape_windows import OUT,HORIZONS
from .tape_lab import NAMES


def render(summary):
    doc = ['''<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>盘口多窗口评价</title>
<style>body{font:16px/1.65 system-ui;color:#17344a;max-width:1120px;background:#f3f6f7;margin:3% auto;padding:0 3%}
section{background:white;border-radius:14px;padding:16px;margin:16px 0;overflow:auto}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
td,th{text-align:right;padding:7px;white-space:nowrap;border-bottom:1px solid #e2eaed}
h2{color:#00655d;font-size:20px}small{color:#456476}select{padding:8px;font:inherit}tr:hover{background:#f1faf9}</style>
<small>QS-STORE　/　盘口序列研究</small><h1>多看一段历史，判断会更好吗？</h1>
<p>从当前五档开始，每行增加一层信息。各行使用相同的预测时点。概率误差越低越好，增益为上一行误差减去当前误差。改善天数和股票数分别按日、按股票独立统计。</p>
<label>样本 <select id="sample"><option value="time">后六日</option><option value="unseen">后六日且未见股票</option><option value="wooer">沃尔核材单日</option></select></label>
<label>目标 <select id="horizon"><option value="3s">未来 3 秒</option><option selected value="30s">未来 30 秒</option><option value="delayed">等待 3 秒后的 30 秒</option></select></label>''']
    for split in ['time','unseen','wooer']:
        for h in HORIZONS:
            g = summary[(summary.split==split)&(summary.h==h)].copy()
            g.index = NAMES
            a = g.iloc[0]
            doc.append(f'<section id="{split}{h}"><h2>{int(a.n):,} 个时间点 · {int(a.stock_days)} 个股票日</h2>')
            table = g[['brier','gain','ic','accuracy','flat','ece']].round(5).astype(object)
            table.columns = ['概率误差','增益','排名相关','准确率','全猜不变','校准误差']
            for k,label in [('days','改善天数'),('names','改善股票数')]:
                table[label] = g[k+'_up'].astype(str)+'/'+g[k].astype(str)
                table.loc[NAMES[0],label] = '—'
            table.loc[NAMES[0],'增益'] = '—'
            doc.append(table.to_html(border=0))
            doc.append('<h2>推迟执行的报价改善（基点）</h2>')
            table = g[['saving_bp','vs_random_bp','sell_bp','sell_random_bp','cross_bp']].copy()
            table.columns = ['买入比立即','买入比随机','卖出比立即','卖出比随机','看涨时跨价差']
            doc.append(table.to_html(border=0,float_format='{:+.3f}'.format,na_rep='—'))
            if split=='wooer' and (OUT/'order_check.csv').exists():
                events = pd.read_csv(OUT/'order_check.csv')
                events = events[(events.h==h)&(events.stage=='minutes')].set_index('event')
                events = events[['n','forecast','mid_bp','brier']]
                events.index = events.index.map(dict(sell_hold='卖压下买一守住',sell_break='卖压下买一后退',
                    buy_capped='主动买入但卖一未升',buy_push='主动买入且卖一上移',
                    bid_cancel_pressure='买方撤量较大',ask_cancel_pressure='卖方撤量较大'))
                events.columns = ['窗口数','预测涨跌概率差','实际中间价变化（基点）','概率误差']
                doc.append('<h2>7 月 24 日 · 五分钟模型按订单事件复核</h2>')
                doc.append(events.to_html(border=0,float_format='{:.4f}'.format))
                doc.append('<p>涨跌概率差为预测上涨概率减去预测下跌概率。标签来自此前 9 秒逐笔成交与委托，可重叠。单日结果不用于选定阈值。</p>')
            doc.append('</section>')
    if (OUT/'order_probe.csv').exists():
        probe = pd.read_csv(OUT/'order_probe.csv',dtype={'code':str})
        table = probe.loc[probe.code!='002130'].groupby('branch')[HORIZONS].mean()
        table = table.loc[['ordered','seconds','minute','minutes']]
        table.index = ['按时间排列','打乱 9 秒分支','打乱 1 分钟分支','打乱 5 分钟分支']
        table.columns = ['3 秒','30 秒','延迟后 30 秒']
        doc.append('<section><h2>顺序检验 · 后六日概率误差</h2>'+table.to_html(float_format='{:.5f}'.format,border=0)
                   +'<p>固定前四层模型和当前快照，每次打乱一个分支内的时间块，重复五次。仅检查模型对排列顺序的敏感性。</p></section>')
    doc.append('''<section><h2>读表方法</h2>
<p>前 12 个交易日训练，后 6 日复核。跨股票检验分两折，每次只用另三只股票的早期日期训练。沃尔核材为 7 月 24 日一次迁移观察。各股票日等权，窗口间有关联。</p>
<p>概率误差为涨、平、跌三类 Brier 分数。排名相关比较涨跌概率差与中间价变化。校准误差比较置信度与准确率。表中小数 0.01 对应 1%。</p>
<p>预先决定交易方向，预测跌的概率比涨高 10 个百分点以上才推迟买入，卖出反向。正值表示更有利。随机对照在同一股票日内保持相同等待比例。跨价差列为看涨时按卖一买、后续按买一卖的报价差，仅作成本检查。</p>
<p>报价不保证成交。未计冲击、费用、排队或持仓约束，不能解读为 A 股日内往返收益。真实委托、撤单和成交只用于沃尔核材分组复核。</p></section>
<script>const s=document.querySelector('#sample'),h=document.querySelector('#horizon');
function update(){document.querySelectorAll('section[id]').forEach(x=>x.hidden=x.id!==s.value+h.value)}
s.onchange=h.onchange=update;update()</script></html>''')
    (OUT/'index.html').write_text(''.join(doc),encoding='utf8')
