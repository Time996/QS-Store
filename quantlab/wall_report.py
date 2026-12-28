"""Render the single-stock screens without external assets."""
from .wall_study import REPORT, FACTORS
import pandas as pd

NAMES=dict(zip(FACTORS+['combined'],['大额主动净流','连续同向成交','卖压承接','尾盘主动净流','等权组合']))


def render():
    coverage=pd.read_csv(REPORT/'coverage.csv')
    results=pd.read_csv(REPORT/'results.csv')
    held=results[results.stage=='holdout']
    body=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>沃尔核材 · 逐笔行为检验</title><style>
body{background:#f4f6fa;color:#142d43;font:16px/1.65 system-ui;margin:4% auto;padding:0 4%;max-width:980px}
h1{font-size:clamp(24px,4vw,40px);margin:.25em 0}h2{margin-top:1.5em;font-size:21px}
section{overflow:auto}table{width:100%;border-collapse:collapse;background:white;white-space:nowrap}
th,td{text-align:right;padding:10px;border-bottom:1px solid #dce5ee;font-variant-numeric:tabular-nums}
th{background:#153852;color:white;font-weight:500}th:first-child,td:first-child{text-align:left}
.pos{color:#006b57;background:#e4f4ef}.neg{color:#a33523;background:#fcedea}
small{color:#52667a}a{color:#065f88}</style>
<small>QS-STORE　/　002130.SZ　/　2026 年 9 月 1 日至 12 月 25 日</small>
<h1>沃尔核材 · 逐笔行为纯多检验</h1>''']
    body.append(f"<p>覆盖清单共 {len(coverage)} 日，通过检验 {coverage.usable.sum()} 日，读取 {coverage.rows.sum():,.0f} 笔。下表仅用留出期收益。单边成本 10 基点下，同期买入持有收益为 {held.iloc[0].buy_hold:.2%}。</p>")
    body.append('''<p>前 40 个有效观察日作为比较窗口。当日信号达到历史第 75 百分位，下一交易日收盘买入，持有指定天数后卖出，空仓期间现金收益为零。每格是独立策略的累计净收益。</p>''')
    best=held.loc[held[held.bps==10].cumulative.idxmax()]
    body.append(f"<p><b>本次留出期，20 种信号与持有期组合中有 {(held[held.bps==10].cumulative>0).sum()} 种盈利。</b> 最高净收益为 {best.cumulative:.2%}，来自{NAMES[best.factor]}持有 {best.horizon} 日。</p>")
    row=held[(held.factor=="late_flow")&(held.horizon==1)&(held.bps==10)].iloc[0]
    body.append(f"<p>尾盘净流持有一天共 {row.trades} 笔。同期随机选择相同数量的一日交易，模拟 10,000 次，净收益中位数 {row.random_median:.2%}，其中 {row.fraction_at_least:.2%} 达到或超过该规则。此比较未校正多组择优。</p>")
    for cost in (10,20):
        body.append(f'<h2>单边成本 {cost} 基点</h2><section><table><tr><th>信号</th>')
        for h in (1,3,5,10):
            body.append(f'<th>{h} 日</th>')
        body.append('</tr>')
        for key,name in NAMES.items():
            body.append(f'<tr><td>{name}</td>')
            for row in held[(held.factor==key)&(held.bps==cost)].sort_values('horizon').itertuples():
                style='pos' if row.cumulative>0 else 'neg'
                body.append(f'<td class="{style}">{row.cumulative:+.2%} · {row.trades} 笔</td>')
            body.append('</tr>')
        body.append('</table></section>')
    body.append('''<h2>单边 10 基点下的风险</h2><section><table><tr><th>信号</th><th>持有期</th><th>持仓天数</th><th>胜率</th><th>最大回撤</th><th>去掉最佳交易</th></tr>''')
    for r in held[held.bps==10].itertuples():
        body.append(f'<tr><td>{NAMES[r.factor]}</td><td>{r.horizon} 日</td><td>{r.held_days}</td><td>{r.win:.1%}</td><td>{r.daily_drawdown:.2%}</td><td>{r.without_best:.2%}</td></tr>')
    body.append('''</table></section><h2>研究限制</h2><p>数据来自 phields 逐笔成交和腾讯前复权日线。2025 年数据稀疏，只参与核验。2026 年 4 月起构造信号。逐笔缺失日不开新仓，持有期按实际日线计算。卖压承接衡量主动卖出占优分钟内的价格变化，不识别交易者身份。</p>
<p>每个组合测试同一只股票、同一时期。相对买入持有跑赢可能来自减少持仓。交易次数少，未做多重比较校正。最高收益不代表可以复现。</p></html>''')
    (REPORT/'index.html').write_text(''.join(body),encoding='utf8')


if __name__=='__main__':
    render()
