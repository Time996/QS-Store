"""Offline paper catalogue and replication diagnostics."""
import json
from html import escape
from pathlib import Path
import pandas as pd
from .research_cost import OUT, RULES

CATALOGUE = Path(__file__).resolve().parents[1]/'config/research_papers.json'
METHODS = {'full':'原始前 20%','retain':'优先保留老仓','partial':'分步调仓','combined':'保留并分步'}
EXPERIMENTS = {'china':'市值检验','flow':'订单流检验','audit':'统计校正','costs':'交易成本'}


def load():
    papers = json.loads(CATALOGUE.read_text(encoding='utf8'))
    for field in ['id','url']:
        if len({p[field].lower() for p in papers})!=len(papers):
            raise ValueError('duplicate '+field)
    return papers


def render():
    papers = load()
    doc = ['''<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>QS-Store · 论文与实证</title>
<style>body{margin:3% auto;padding:0 3%;max-width:1100px;background:#f3f5f7;color:#143245;font:16px/1.65 system-ui}
h1{line-height:1.25}h2,a{color:#00665e}h2{font-size:21px}section,article{border-radius:12px;background:white;margin:14px 0;padding:18px;overflow:auto}
nav{display:flex;gap:14px;flex-wrap:wrap}article{border-left:4px solid #679891}article h3{margin:6px 0;line-height:1.4;font-size:18px}
small{color:#54697b}table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{padding:6px;border-bottom:1px solid #d8e5ec;text-align:right}input,select{max-width:95%;padding:8px;font:inherit;margin:4px 0}
tr:hover{background:#edf9f4}p{margin:8px 0}output{margin-left:12px}</style>
<small>QS-STORE　/　1952—2026　/　研究方法与实证</small>
<h1>论文里的方法，在沪深股票上表现如何？</h1>
<nav><a href="#costs">交易成本</a><a href="#china">市值效应</a><a href="#flow">订单流</a><a href="#audit">多重检验</a><a href="#papers">检索论文</a></nav>
<section id="costs"><h2>降低换手能留下多少收益？</h2>
<p>使用相同的长短周期联合评分，每五个交易日决策，次日收盘执行。保留规则让仍排在前 35% 的老仓优先占用前 20% 的组合名额。分步规则在合格存量组合与目标组合间取中点。</p>''']
    costs = pd.read_csv(OUT/'costs.csv')
    stats = pd.read_csv(OUT/'paired.csv')
    for period,title in [('valid','2021—2023'),('test','2024—2026，最后信号在 9 月')]:
        f = costs[costs.period==period]
        t = f.pivot(index='rule',columns='bp',values='ann').loc[RULES]
        t.columns = [f'{x} bp 年化' for x in t.columns]
        ten = f[f.bp==10].set_index('rule')
        t['10 bp 回撤'],t['次均双边换手'] = ten.drawdown,ten.turnover
        t.index = t.index.map(METHODS)
        doc.append(f'<h3>{title}</h3>'+t.to_html(float_format='{:.2%}'.format,border=0))
    doc.append('''<p>表中费用为单边假设。保留规则在两期均降低换手。分步调仓会留下大量小额仓位，未模拟最低佣金、整手、容量及最终清仓。</p></section>
<section id="china"><h2>小市值和权重选择会改变结论吗？</h2>
<p>测试期按合格主板的因子分布选最高五分位。表内是同一口径下相对全池的五日净收益差，单位为基点。剔除线为当日合格主板流通市值的第 30 百分位。未重建完整中国三因子模型。</p>''')
    ch = pd.read_csv(OUT/'china.csv')
    t = ch[ch.period=='test'].pivot(index='factor',columns=['cut','style'],values='mean')*10000
    t = t.reindex(columns=[(False,'equal'),(False,'float'),(True,'equal'),(True,'float')])
    t.columns=['等权','流通市值加权','剔除后等权','剔除后市值加权']
    t.index=t.index.map(dict(joint='长短期联合',static='基础模型',stable='低振幅',low_max='低极端涨幅',pullback='均价回落',fade5='五日反转'))
    doc.append(t.to_html(float_format='{:+.2f}'.format,border=0))
    doc.append('''</section><section id="flow"><h2>订单流解释刚发生的变化，能否预测下一步？</h2>
<p>沃尔核材 30 个盘口日，前 20 天拟合、后 10 天评估。3 秒快照只能近似最优档订单流。下表为逐日等权，价格变化和跨价差均以基点表示。每个模型的看涨阈值固定为训练分数的第 80 百分位。</p>''')
    f=pd.read_csv(OUT/'flow.csv')
    g=f.groupby(['horizon','model'])[['impact_ic','flow_ic','ic','mid_bp','cross_bp']].mean().reset_index()
    g.horizon=g.horizon.map({'delay':'延迟 3 秒再看 30 秒','future':'未来 30 秒'})
    g.model=g.model.map({'state':'一档失衡及价差','flow':'基准加多窗口订单流'})
    g.columns=['时距','模型','订单流同期 IC','订单流预测 IC','模型预测 IC','看涨后中间价','跨价差']
    doc.append(g.to_html(index=False,border=0,float_format='{:.4f}'.format))
    doc.append('''<p>跨价差用期初卖一和期末买一估算，未计排队、费用与实际持仓。A 股当日新买股票不能直接按这个路径卖出。</p></section>
<section id="audit"><h2>校正重复尝试后还剩多少证据？</h2>
<p>保留规则相对原始策略。用同期逐日对数收益差乘 242，平稳自助法重复 4,999 次。区间是单项 95% 分位区间。各期每个块长分别对三种变体与四个成本共 12 项单侧检验做 Holm 校正。</p>''')
    tbl=stats[(stats.bp==10)&(stats.rule=='retain')][['period','block','mean','lo','hi','p','holm']].copy()
    tbl.period=tbl.period.map({'valid':'前期','test':'后期'})
    tbl.columns=['时期','平均块长','均值','下界','上界','原始 p','校正 p']
    doc.append(tbl.to_html(index=False,float_format='{:.4f}'.format,border=0))
    s=pd.read_csv(OUT/'screen.csv')
    for period in ('valid','test'):
        v=s[s.period==period]
        doc.append('<p>'+('前期' if period=='valid' else '后期')+f'共有 {len(v)} 项五日信号检验，采用 {int(v.n.iloc[0])} 个共同决策日。原始 p 小于 0.05 的有 {sum(v.p<.05)} 项，Holm 校正后有 {sum(v.holm<.05)} 项。</p>')
    doc.append('''<p>这些均为历史样本上的追加研究，既往未登记的搜索未纳入校正。不同表格的权重、样本和假设不同。</p></section>
<h2 id="papers">论文索引</h2><p>年份按 OpenAlex 题录，可能与正式卷期不同。每条列出核对范围，实验链接指向项目中的方法改编。</p>
<input id="query" type="search" placeholder="作者、题名、关键词" aria-label="检索论文">
<select id="topic" aria-label="主题"><option value="">所有主题</option>''')
    doc.extend(f'<option>{escape(c)}</option>' for c in sorted({x['category'] for x in papers}))
    doc.append('</select> <select id="era" aria-label="年代"><option value="0">所有年代</option><option value="2024">2024 年起</option><option value="2020">2020 年起</option></select><output id="count"></output>')
    for x in sorted(papers,key=lambda p:-p['year']):
        exp = x.get('experiment')
        link = f' · <a href="#{exp}">{EXPERIMENTS[exp]}</a>' if exp else ''
        source = f' · <a href="{escape(x["source"])}">公开正文</a>' if 'source' in x else ''
        doc.append(f'''<article data-topic="{escape(x['category'])}" data-year="{x['year']}">
<small>{x['year']} · {escape(x['category'])} · {x['scope']}{link}{source}</small>
<h3><a href="{escape(x['url'])}">{escape(x['title'])}</a></h3>
<small>{escape('、'.join(x['authors']))} · {escape(x['venue'])} · <a href="https://openalex.org/{x['id']}">题录</a></small>
<p><b>论文要点　</b>{escape(x['finding'])}</p><p><b>项目应用建议　</b>{escape(x['application'])}</p></article>''')
    doc.append('''<script>
const byId=id=>document.getElementById(id);
function filterPapers(){
 let n=0;
 for(const a of document.querySelectorAll('article')){
  a.hidden=!(a.textContent.toLowerCase().includes(byId('query').value.trim().toLowerCase()) &&
   (!byId('topic').value||a.dataset.topic===byId('topic').value) && +a.dataset.year>=+byId('era').value);
  if(!a.hidden)n++;
 }
 byId('count').textContent=n+' 篇';
}
for(const id of ['query','topic','era'])byId(id).oninput=filterPapers;
filterPapers();</script></html>''')
    (OUT/'index.html').write_text(''.join(doc),encoding='utf8')


def run(args):
    if args.rebuild:
        from . import research_cost, research_flow, research_china
        research_cost.build()
        research_china.build()
        research_flow.build()
    if not args.report:
        from .research_review import evaluate
        from .research_china import review
        evaluate()
        review()
    render()
    print(OUT/'index.html')
    return 0
