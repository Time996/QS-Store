"""Offline phase and portfolio diagnostics."""
import pandas as pd
from .phase import OUT, EVENTS
from .transfer_report import table

NAMES={'hold':'买入持有','half':'固定半仓','fixed45':'固定 45%','flat':'逐时点','memory':'序列记忆','phase':'序列加阶段'}
NAMES.update({k+'_band':NAMES[k]+'＋调仓门槛' for k in ['flat','memory','phase']})


def render():
    path=pd.read_csv(OUT/'inventory.csv').query('bp==5')
    portfolio=pd.read_csv(OUT/'portfolio.csv')
    nexts=pd.read_csv(OUT/'next.csv')
    stages=pd.read_csv(OUT/'stages.csv')
    metrics=pd.read_csv(OUT/'metrics.csv')
    html=['''<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>沃尔核材 · 行情阶段</title>
<style>body{margin:auto;padding:22px;max-width:1050px;font:16px/1.65 system-ui;color:#142d41;background:#f6f8fa}
h2{margin-top:40px}div{overflow:auto}table{border-collapse:collapse;background:white;width:100%}
th,td{text-align:right;padding:7px 11px;white-space:nowrap}
th{background:#164656;color:white}td:first-child,th:first-child{text-align:left}
tr:nth-child(even){background:#e5f1f2}summary{cursor:pointer;color:#116961;padding:12px 0}
svg{width:100%;background:white}</style>
<small>QS-Store　/　002130　/　2026.09.01 — 12.10</small>
<h1>识别行情阶段，能改善仓位决策吗？</h1>
<p>67 个交易日 · 9,916 个判断时点 · 335 次调仓机会。图中以 1 为起点，单边成本 5 个基点。所有收益与概率以小数表示。</p>''']
    colors={'fixed45':'#606e7f','memory_band':'#008875','phase_band':'#d45523'}
    html.append('　'.join(f'<b style="color:{c}">━ {NAMES[k]}</b>' for k,c in colors.items()))
    html.append('<svg viewBox="0 0 940 255" role="img" aria-label="三种策略的净值路径">')
    low,high=path.nav.min()-.01,path.nav.max()+.01
    def y(v):
        return 224-206*(v-low)/(high-low)
    for i in range(6):
        v=low+(high-low)*i/5
        html.append(f'<text x="5" y="{y(v)+5}">{v:.2f}</text><path d="M52 {y(v)}H920" stroke="#dde5eb"/>')
    for key,color in colors.items():
        series=path[path.model==key].nav
        points=' '.join(f'{52+868*i/(len(series)-1):.1f},{y(v):.1f}' for i,v in enumerate(series))
        html.append(f'<polyline points="{points}" stroke="{color}" stroke-width="2" fill="none"/>')
    html.append('<text x="52" y="248">9 月 1 日</text><text x="825" y="248">12 月 10 日</text></svg>')
    for bp in (5,0,10):
        html.append(f'<details {"open" if bp==5 else ""}><summary>单边 {bp} bp</summary>'+table(
            portfolio[portfolio.bp==bp].replace({'model':NAMES}),dict(model='方案',**{'return':'净收益'},
            drawdown='最大回撤',mean_exposure='平均仓位',trades='交易次数',constrained='未足额次数',fees='费用（元）'))+'</details>')
    html.append('<h2>各阶段之后发生了什么</h2><p>收益为后续半小时价格变化，未扣费。高位转跌只在上涨候选中统计。相邻时点可能重叠。</p>')
    html.append(table(stages,dict(state='阶段',n='时点',days='覆盖天数',breakout='继续突破',held_up='突破站稳',
                                  rising='上涨候选',reversal='高位转跌',ret30='收益',forecast='预测收益',target='目标仓位')))
    html.append('<h2>事件概率误差</h2><p>按时点计算 Brier 分数，越低越好。配对检验按日等权。</p>')
    html.append(table(metrics.pivot(index='model',columns='event',values='brier').rename(index=NAMES).reset_index(),
                      {'model':'模型',**EVENTS}))
    html.append('<h2>五分钟后处于哪一阶段</h2><p>展开查看少数类别的漏报和误报。整体准确率容易受常见阶段影响。</p>')
    for k,label in [('unchanged','沿用当前阶段'),('network','阶段网络'),('blend','融合训练期转移概率'),('balanced','按类别频率调整')]:
        g=nexts[nexts.model==k]
        html.append(f'<details><summary>{label}　准确率 {g.hits.sum()/g.actual.sum():.2%}　各类平均召回 {g.recall.mean():.2%}</summary>')
        html.append(table(g,dict(state='阶段',actual='实际',predicted='预报',hits='命中',recall='召回率',precision='命中率'))+'</details>')
    html.append('<p>研究数据已反复使用。未模拟真实排队、冲击和最低佣金，期末按市值计价。默认交易规则保持不变。</p></html>')
    (OUT/'index.html').write_text('\n'.join(html),encoding='utf8')
