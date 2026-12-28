"""An offline, filterable case gallery for the pre-September event library."""
import json
import numpy as np
import pandas as pd
from .wall_policy import BASE, SOURCE, CODE, START, patterns


def build():
    d=pd.read_csv(SOURCE,dtype={'code':str})
    daily=pd.read_csv(BASE/'labels.csv',dtype={'code':str}).assign(source='日线')
    intra=pd.read_csv(BASE/'intraday.csv',index_col=0)
    g=d[d.code==CODE].set_index('date').sort_index()
    feat,_,z=patterns(g)
    extras=[]
    for name in intra:
        for day in intra.index[intra[name]==1]:
            i=g.index.get_loc(day)
            if i+4>=len(g) or g.index[i+4]>=START or abs(z[day])<.5:
                continue
            extras.append(dict(code=CODE,signal=day,entry=g.index[i+1],confirmed=g.index[i+4],
                pattern=name,outcome='走强' if z[day]>0 else '走弱',strength=z[day],
                ret=g.close.iloc[i+4]/g.close.iloc[i+1]-1,**feat.loc[day].to_dict()))
    extra=pd.DataFrame(extras)
    extra['source']='日内'
    groups=extra.groupby(['pattern','outcome'])
    cols=list(feat)+['strength']
    extra['distance']=((extra[cols]-groups[cols].transform('median')).abs()/
                       groups[cols].transform('std').fillna(1).clip(lower=.1)).mean(axis=1)
    extra['representative']=groups.distance.rank(method='first')<=3
    all_cases=pd.concat([daily,extra],ignore_index=True).sort_values('distance')
    all_cases.to_csv(BASE/'all_cases.csv',index=False)
    all_cases[all_cases.representative].to_csv(BASE/'selected.csv',index=False)
    names=sorted(daily.pattern.unique())+list(intra)
    stats=pd.crosstab(all_cases.pattern,all_cases.outcome).reindex(names,fill_value=0)
    stats.to_csv(BASE/'categories.csv')
    print(len(all_cases),len(all_cases.drop_duplicates(['signal','code'])),all_cases.representative.sum())
    print(stats.tail(12))
    charts={}
    for code,part in d[d.date<START].groupby('code'):
        if code in all_cases.code.values:
            charts[code]=part.sort_values('date')[['date','open','high','low','close','volume']].values.tolist()
    picks=all_cases[['code','signal','pattern','outcome','ret','representative','source','confirmed']]
    data=json.dumps([charts,picks.values.tolist(),names],ensure_ascii=False,allow_nan=False)
    html='''<!doctype html><html lang="zh"><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>经典行情片段 · 002130</title>
<style>body{max-width:1080px;margin:3% auto;padding:0 3%;font:16px/1.6 system-ui;background:#f2f5f8;color:#122e44}small{color:#54687a}
section{padding:20px;margin:18px 0;background:white;border-radius:14px}select,button{padding:9px;border:1px solid #b6c8d2;border-radius:6px;background:white;color:#123750;font-size:15px;margin:3px}
button{cursor:pointer}button:hover{background:#d9efec}svg{width:100%}h1{margin:.3em 0}#stat{font-weight:bold;color:#07685b}#result{font-size:18px}#list{max-width:100%}</style>
<small>QS-STORE　/　事件研究　/　截至 2026 年 8 月 31 日</small>
<h1>经典行情片段</h1><p>选择形态，比较走强和走弱案例。日线来自 25 只股票，日内触发条件仅覆盖沃尔核材。下图均为日线。</p>
<section><select id="pattern"></select><select id="stock"><option value="">全部股票</option><option value="002130">沃尔核材 002130</option></select>
<select id="direction"><option value="">两种结果</option><option>走强</option><option>走弱</option></select>
<label><input type=checkbox id="typical">仅看代表片段</label> <label><input type=checkbox id="blind">隐藏后续走势</label><p id="stat"></p>
<button id="prev">上一例</button><button id="next">下一例</button><select id="list"></select>
<div id="plot"></div><p id="result"></p></section>
<small>红涨绿跌，下方是成交量。浅黄色为事件日，浅蓝为确认区间。分类依据次日收盘至其后第三个交易日收盘的涨跌幅，绝对值需达到历史三日波动估计的一半。中间样本不计入，数量比例不能当成交易胜率。代表片段接近组内中位特征，少量样本可能没有可比反例。图册用于复核，后续走势不输入当日模型。</small>
<script>
const [bars,rows,names]=DATA;
const el=id=>document.getElementById(id);
let filtered=[];
names.forEach(n=>el('pattern').add(new Option(n,n)));
el('pattern').value='收盘突破前高';
function update(){
 el('direction').disabled=el('blind').checked; if(el('blind').checked)el('direction').value='';
 const match=rows.filter(r=>r[2]===el('pattern').value&&(!el('stock').value||r[0]===el('stock').value));
 filtered=match.filter(r=>(!el('direction').value||el('direction').value===r[3])&&(!el('typical').checked||r[5]));
 const strong=match.filter(r=>r[3]==='走强').length;
 el('stat').textContent='走强 '+strong+' 例　走弱 '+(match.length-strong)+' 例　当前筛选 '+filtered.length+' 例'+(Math.min(strong,match.length-strong)<20?'　⚠ 一侧样本不足 20 例':'');
 el('list').replaceChildren();
 filtered.forEach((r,i)=>el('list').add(new Option((r[5]?'★ ':'')+r[0]+'　'+r[1]+'　'+(el('blind').checked?'':r[3]),i)));
 show();
}
function show(){
 const r=filtered[el('list').selectedIndex];el('plot').innerHTML='';el('result').textContent='';
 if(!r){el('result').textContent='此筛选条件下没有片段。';return}
 const a=bars[r[0]],k=a.findIndex(d=>d[0]===r[1]),s=a.slice(k-20,k+(el("blind").checked?1:5));
 const low=Math.min(...s.map(d=>d[3])),hi=Math.max(...s.map(d=>d[2])),vol=Math.max(...s.map(d=>d[5]));
 const y=p=>275-235*(p-low)/(hi-low||1);
 let svg='<svg viewBox="0 0 940 405"><rect x="763" y="24" width="35" height="340" fill="#fff1cb"/><rect x="798" y="24" width="140" height="340" fill="#e7f2fa"/>';
 for(let i=0;i<5;i++){const p=low+(hi-low)*i/4;svg+='<text x="2" y="'+(y(p)+5)+'">'+p.toFixed(2)+'</text><path stroke="#d7dfe7" d="M65 '+y(p)+'H937"/>'}
 s.forEach(([t,o,h,l,c,v],i)=>{let x=80+i*35,color=c>=o?'#c04042':'#09816b';
 svg+='<g fill="'+color+'"><title>'+t+' 开 '+o+' 高 '+h+' 低 '+l+' 收 '+c+'</title><path stroke="'+color+'" d="M'+x+' '+y(h)+' V'+y(l)+'"/><rect x="'+(x-10)+'" y="'+y(Math.max(o,c))+'" width="20" height="'+Math.max(1,Math.abs(y(o)-y(c)))+'"/><rect opacity=".65" x="'+(x-10)+'" y="'+(360-v/vol*60)+'" width="20" height="'+v/vol*60+'"/></g>';
 if(i%5===0||i===24)svg+='<text x="'+(x-22)+'" y="387">'+t.slice(5)+'</text>';
 });
 el('plot').innerHTML=svg+'</svg>';
 el('result').textContent=el('blind').checked?'取消隐藏即可查看确认区间。':r[6]+'触发　'+r[1]+' → '+r[7]+'　确认期收益 '+(r[4]*100).toFixed(2)+'%';
}
['pattern','stock','direction','typical','blind'].forEach(id=>el(id).onchange=update);
el('list').onchange=show;
for(const [id,d] of [['prev',-1],['next',1]])el(id).onclick=()=>{if(filtered.length){el('list').selectedIndex=(el('list').selectedIndex+d+filtered.length)%filtered.length;show()}};
update();
</script></html>'''
    (BASE/'gallery.html').write_text(html.replace('=DATA;','='+data+';'),encoding='utf8')


if __name__=='__main__':
    build()
