"""Self-contained report rendered from aggregates and a derived observation tape."""
import pandas as pd
from .multiscale import OUT


def paired():
    b = pd.read_csv(OUT/'book_days.csv')
    rows = []
    for h,g in b.groupby('seconds'):
        frame = g.pivot(index=['date','code'],columns='event',values='mid_bp')
        for side in ['bid','ask']:
            delta = (frame[side+'_fresh']-frame[side+'_old']).dropna()
            for code,part in [('all',delta),*delta.groupby(level=1)]:
                days = part.groupby(level=0).mean()
                rows.append(dict(seconds=h,side=side,code=code,stock_days=len(part),
                                 mean_bp=part.mean(),days=len(days),positive_days=(days>0).sum()))
    result = pd.DataFrame(rows)
    result.to_csv(OUT/'book_paired.csv',index=False)
    return result


def render():
    html = ['''<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>QS-Store ｜ 长短周期与盘口研究</title>
<style>body{font:16px/1.7 system-ui;color:#143448;background:#eef4f6;max-width:980px;margin:3% auto;padding:0 3%}
section{background:white;padding:18px;margin:20px 0;overflow:auto;border-radius:12px}
table{width:100%;font-variant-numeric:tabular-nums}th,td{padding:6px;border-bottom:1px solid #dce6e9;text-align:right;white-space:nowrap}
h2{color:#066458;font-size:20px}small{color:#52687c}input{width:96%}output{display:block;min-height:7em}select{font-size:16px}</style>
<small>QS-STORE　／　沪深股票　／　多周期研究</small><h1>长短周期、仓位与盘口变化</h1>
<p>长周期取 24 个十日窗口，短周期取 20 个逐日窗口。日线与盘口分开检验。历史模拟未计最低佣金、冲击成本和整手限制。</p>''']
    if (OUT/'book_days.csv').exists():
        pairs = paired()
        frame = pairs[pairs.seconds==30].pivot(index='code',columns='side',values='mean_bp')
        frame.columns = ['卖方转强差值','买方转强差值']
        html.append('''<section><h2>盘口刚转强与此前已占优有何差异？</h2>
        <p>同股同日比较，当前买一和五档买量均占优，按此前背景分组。表内为刚转强组减去此前已占优组的后续 30 秒中间价变化，单位为基点。卖方对称计算。负值代表价格更弱。all 按股票日等权。</p>''')
        html.append(frame.to_html(float_format='{:+.2f}'.format,border=0))
        b = pd.read_csv(OUT/'book_summary.csv')
        x = b[(b.period=='late')&(b.seconds==30)&b.event.isin(['bid_fresh','bid_old','ask_fresh','ask_old'])].copy()
        x.event = x.event.map({'bid_fresh':'买方刚转强','bid_old':'买方此前占优','ask_fresh':'卖方刚转强','ask_old':'卖方此前占优'})
        x = x.set_index('event')[['events','mid_bp','cross_bp']]
        x.columns = ['窗口数','中间价变动','卖一买入至买一卖出']
        html.append('<h3>5 月 18 日起的 30 秒结果（基点）</h3>'+x.to_html(float_format='{:+.2f}'.format,border=0))
        html.append('<p>窗口重叠。跨价差列仅衡量买方报价成本，未扣手续费，未模拟 T+1 或订单成交。</p></section>')
    if (OUT/'wooer_tape.csv').exists():
        tape = pd.read_csv(OUT/'wooer_tape.csv')
        keys = {'sell_hold':'卖压下买一守住','sell_break':'卖压下买一后退','buy_capped':'主动买入但卖一未升',
                'buy_push':'主动买入且卖一上移','bid_cancel_pressure':'买方撤量较大','ask_cancel_pressure':'卖方撤量较大',
                'bid_fresh':'买方刚转强','ask_fresh':'卖方刚转强','bid_recover':'买一量恢复','ask_recover':'卖一量恢复'}
        tape['events'] = ['、'.join(v for k,v in keys.items() if row[k]) for row in tape.to_dict('records')]
        data = tape[['source_time','mid','obi5','bid_trade','ask_trade','bid_ADD','ask_ADD',
                     'bid_CANCEL','ask_CANCEL','events']].to_json(orient='values',force_ascii=False)
        html.append('''<section><h2>沃尔核材 · 2026 年 7 月 24 日盘口回放</h2>
        <p>拖动时间轴查看每个有效快照。成交、新增和撤单按此前 9 秒统计，单位为股。早盘和午后开头的窗口可能不完整。</p>
        <input aria-label="盘口时间" type="range" id="time" min="0" value="30"><output id="detail"></output>
        <button id="next">下一个有标签的快照</button><script>const rows='''+data+''';
        const slider=document.getElementById("time");slider.max=rows.length-1;
        function show(){const [t,m,o,b,s,ba,sa,bc,sc,e]=rows[+slider.value];
        document.getElementById("detail").innerText=t+"　中间价 "+m.toFixed(3)+"　五档不平衡 "+o.toFixed(2)
        +"\\n主动买 / 卖 "+b+" / "+s+"　新增买 / 卖 "+ba+" / "+sa+"　撤买 / 撤卖 "+bc+" / "+sc+"\\n"+(e||"未触发所选标签");}
        slider.oninput=show;document.getElementById("next").onclick=()=>{let i=+slider.value;
        do{i=(i+1)%rows.length}while(!rows[i][9]&&i!==+slider.value);slider.value=i;show()};show()</script></section>''')
    if (OUT/'portfolios.csv').exists():
        p = pd.read_csv(OUT/'portfolios.csv')
        for period,label in [('valid','2021—2023 验证期'),('test','2024—2026 测试期')]:
            g = p[p.period==period]
            html.append(f'<section><h2>{label} · 五个交易日调仓一次</h2><p>{g.start.iloc[0]} 至 {g.end.iloc[0]}，单边成本 10 基点，末日按市值计价。</p>')
            frame = g[g.bp==10].set_index('strategy')[['total','annual','drawdown','exposure','turnover']]
            frame.index = frame.index.map(dict(market='全池等权',static='基础信号',short='基础＋短期',long='基础＋长期',
                                               joint='基础＋长短期',tilt='分档配置',timed='动态仓位',constant='固定 75%'))
            frame.columns = ['累计','年化','最大回撤','平均仓位','次均双边换手']
            html.append(frame.to_html(float_format='{:.2%}'.format,border=0))
            stress = g[(g.bp==20)&(g.strategy=='joint')].annual.iloc[0]
            html.append(f'<p>单边成本升至 20 基点时，长短期联合组年化为 {stress:.2%}。动态仓位随市场宽度在 50% 至 100% 之间变化。</p></section>')
    (OUT/'index.html').write_text(''.join(html)+'</html>',encoding='utf8')


if __name__=='__main__':
    render()
