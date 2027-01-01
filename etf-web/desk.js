const pages={overview:'轮动概览',research:'净值研究',scan:'全市场',mix:'组合对比',lab:'因子检验',review:'回测核查'};
const basket=new Set(), market=data.market;
const sum=a=>a.reduce((s,x)=>s+x,0), fixed=n=>x=>x==null?'—':x.toFixed(n);
const changeText=x=>x==null?'—':fixed(2)(x)+'%', amount=x=>x==null?'—':fixed(2)(x/1e8);
function tiles(id,items){
 const el=$(id);el.replaceChildren();
 for(const [key,v] of items){let box=node('div','',el);node('small',key,box);node('b',v,box)}
}
function activate(id){
 for(const key in pages){
  $('#'+key).hidden=key!==id;
  $('#nav-'+key).classList.toggle('active',key===id)
 }
 $('h1').textContent=id==='overview'?'ETF 轮动概览':pages[id];
 if(id==='overview')draw();
 if(id==='mix')portfolio();
 if(id==='scan')scan();
 window.scrollTo(0,0)
}
for(const [id,label] of Object.entries(pages)){
 let b=node('button',label,$('#tabs'));b.id='nav-'+id;b.onclick=()=>activate(id)
}
function download(name,fields,list,stamp=data.date){
 const enc=v=>{let s=String(v??'');if(typeof v==='string'&&/^[=+@-]/.test(s)&&!Number.isFinite(Number(s.replace('%',''))))s="'"+s;
 return '"'+s.replaceAll('"','""')+'"'};
 const values=[fields.map(x=>x[1]),...list.map(r=>fields.map(([k,,fmt])=>fmt?fmt(r[k]):r[k]))];
 let a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob(['\ufeff',values.map(row=>row.map(enc).join(',')).join('\r\n')],{type:'text/csv;charset=utf-8'}));
 a.download=name+'-'+stamp+'.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)
}
function grid(id,fields,key,asc=false,action=null){
 let all=[],page=0,current=[],size=25;
 function paint(){
  const root=$(id);root.replaceChildren();
  const table=node('table','',node('div','',root));table.parentNode.className='scroll';
  const head=node('tr','',node('thead','',table));
  if(action)node('th','组合',head);
  for(const [k,name] of fields){
   node('button',name+(key===k?(asc?' ↑':' ↓'):' ↕'),node('th','',head)).onclick=()=>{
    asc=k===key?!asc:false;key=k;page=0;paint()
   }
  }
  all.sort((a,b)=>{
   let x=a[key],y=b[key];
   if(x==null||y==null)return Number(x==null)-Number(y==null);
   return (asc?1:-1)*(typeof x==='string'?x.localeCompare(y,'zh'):x-y)
  });
  const body=node('tbody','',table);
  current=all.slice(page*size,(page+1)*size);
  for(let r of current){
   let tr=node('tr','',body);
   if(action)action(node('td','',tr),r);
   for(let [k,,fmt] of fields){
    const td=node('td',fmt?fmt(r[k]):r[k]??'—',tr);
    if(['change','ret_20','ret_60','ret_120','ic'].includes(k)&&r[k])td.className=r[k]>0?'up':'down'
   }
  }
  if(!all.length)node('td','无匹配记录',node('tr','',body)).colSpan=fields.length;
  let pager=node('div','',root);pager.className='pager';
  let prev=node('button','上一页',pager);prev.disabled=!page;prev.onclick=()=>{page--;paint()};
  node('small',all.length+' 条 · '+(page+1)+' / '+Math.max(1,Math.ceil(all.length/size)),pager);
  let next=node('button','下一页',pager);next.disabled=(page+1)*size>=all.length;next.onclick=()=>{page++;paint()}
 }
 return {set(list,reset=true){all=list.slice();page=reset?0:Math.min(page,Math.max(0,Math.ceil(all.length/size)-1));paint()},
 visible:()=>current,save:()=>download(id.slice(1),fields,all),saveAt:stamp=>download(id.slice(1),fields,all,stamp)}
}
function options(id,values){
 for(let v of [...new Set(values)].sort())node('option',v,$(id))
}
const topics=[
 ['芯片电子',/芯片|半导体|电子|集成电路/],['人工智能',/人工智能|机器人|算力|AI/],
 ['医药医疗',/医药|医疗|创新药|生物|健康|中药/],['新能源',/光伏|电池|新能源|储能|风电/],
 ['消费',/消费|食品|酒|家电|旅游|养殖/],['金融',/银行|证券|金融|保险|券商/],
 ['科技通信',/通信|科技|软件|计算机|信息|互联网|云|数据|5G/],
 ['资源材料',/矿|金属|材料|煤炭|稀土|钢铁|化工|能源|有色/],['国防军工',/国防|军工|航天|航空/],
 ['红利价值',/红利|价值|低波/],['宽基指数',/沪深300|中证(500|1000|A50|A500)|上证50|科创50|创业板ETF/]
];
for(let r of market)r.topic=r.group==='A股权益'?(topics.find(([,re])=>re.test(r.name))?.[0]||'其他权益'):r.group;
const quoted=market.filter(r=>r.change!=null);
tiles('#breadth',[['ETF 总数',market.length],['具有评分',market.filter(r=>r.score!=null).length],
 ['上涨 / 下跌',quoted.filter(r=>r.change>0).length+' / '+quoted.filter(r=>r.change<0).length],
 ['当日成交额 · 亿',fixed(1)(sum(market.map(r=>r.amount??0))/1e8)]]);
let topic='';
function heat(){
 const k=['change','ret_20','ret_60','ret_120'][$('#heatMode').selectedIndex];
 $('#heat').replaceChildren();
 for(const label of [...topics.map(t=>t[0]),'其他权益']){
  const sample=market.filter(r=>r.topic===label&&r[k]!=null);
  let v=sample.length?sum(sample.map(r=>r[k]))/sample.length*(k==='change'?1:100):null;
  let b=node('button',label,$('#heat'));node('b',changeText(v),b);node('small',sample.length+' 只',b);
  b.style.background=v==null?'#f2f4f5':'rgba('+(v>0?'237,98,75':'14,164,131')+','+(.07+Math.min(.33,Math.abs(v)/(k==='change'?10:55)))+')';
  b.classList.toggle('on',topic===label);
  b.onclick=()=>{topic=topic===label?'':label;$('#category').value='';heat();scan()}
 }
}
const common=[['name','名称'],['code','代码'],['topic','主题']];
const horizons=[['ret_20','20日',pct],['ret_60','60日',pct],['ret_120','120日',pct],['vol_60','60日波动',pct],['max_drawdown_120','120日回撤',pct]];
const marketTable=grid('#marketGrid',[...common,['change','当日',changeText],['amount','成交额 · 亿',amount],
 ['price','价格',fixed(3)],['score','深度分',num],...horizons,['trend','趋势分',num],['risk','风险分',num],['exchange','交易所'],['group','类型']],'amount',false,(td,r)=>{
 node('button',basket.has(r.code)?'移除':'加入',td).onclick=()=>{
 if(basket.has(r.code))basket.delete(r.code);else basket.add(r.code);scan(false)}
});
options('#category',market.map(r=>r.group));
function scan(reset=true){
 const q=$('#query').value.toLowerCase().split(/[\s,，;；、]+/).filter(Boolean),g=$('#category').value;
 const rows=market.filter(r=>(!topic||r.topic===topic)&&(!g||r.group===g)&&
 (!q.length||q.some(word=>(r.code+r.name).toLowerCase().includes(word)))&&
 [true,r.score!=null,r.ret_20>0&&r.ret_60>0&&r.ret_120>0,r.ret_20>0&&r.ret_60<0,r.amount>=1e8,basket.has(r.code)][$('#rule').selectedIndex]);
 marketTable.set(rows,reset);$('#found').textContent=rows.length+' / '+market.length+' 只';
 $('#topic').textContent=topic?'筛选主题 · '+topic+'　再次点击色块取消':'';
 $('#compare').textContent='组合对比 · '+basket.size;
 $('#download').disabled=$('#add').disabled=!rows.length
}
$('#query').oninput=$('#rule').onchange=()=>scan();
$('#category').onchange=()=>{topic='';heat();scan()};
$('#heatMode').onchange=heat;
$('#reset').onclick=()=>{$('#query').value=$('#category').value=topic='';$('#rule').selectedIndex=0;heat();scan()};
$('#add').onclick=()=>{marketTable.visible().forEach(r=>basket.add(r.code));scan(false)};
$('#download').onclick=marketTable.save;
$('#compare').onclick=()=>activate('mix');
$('#back').onclick=()=>activate('scan');
heat();
const mixTable=grid('#mixGrid',[...common,['weight','权重',pct],['change','当日',changeText],...horizons],'weight',false,(td,r)=>{
 node('button','移除',td).onclick=()=>{basket.delete(r.code);portfolio()}
});
function portfolio(){
 const items=market.filter(r=>basket.has(r.code)),cash=$('#reserve').valueAsNumber/100;
 const inverse=$('#weights').selectedIndex===1;
 let msg='';
 if(!items.length)msg='从全市场选择 ETF，可整页加入或逐只勾选。';
 else if(!(cash>=0&&cash<=1))msg='请输入 0 至 100 的现金比例。';
 else if(inverse&&items.some(r=>!(r.vol_60>0)))msg='部分 ETF 没有有效波动率，请移除后再试或切换等权。';
 $('#hint').textContent=msg;$('#save').disabled=!!msg;
 $('#mixStats').replaceChildren();
 if(msg){mixTable.set(items);return}
 const raw=items.map(r=>inverse?1/r.vol_60:1),total=sum(raw);
 const list=items.map((r,i)=>({...r,weight:(1-cash)*raw[i]/total}));
 const weighted=k=>list.every(r=>r[k]!=null)?sum(list.map(r=>r[k]*r.weight)):null;
 tiles('#mixStats',[['ETF 数量',list.length],['现金权重',pct(cash)],['当日加权',changeText(weighted('change'))],['20日加权',pct(weighted('ret_20'))],
 ['60日加权',pct(weighted('ret_60'))],['120日加权',pct(weighted('ret_120'))],['最大单只权重',pct(Math.max(...list.map(r=>r.weight)))],['主题数量',new Set(list.map(r=>r.topic)).size]]);
 mixTable.set(list)
}
$('#weights').onchange=$('#reserve').oninput=portfolio;
$('#clear').onclick=()=>{basket.clear();portfolio()};
$('#save').onclick=mixTable.save;
const icGrid=grid('#factorGrid',[['name','指标'],['family','来源'],['ic','平均 IC',fixed(4)],['ir','ICIR',fixed(3)],['ratio','正 IC 占比',pct],
 ['n','观测数'],['t','t 值',fixed(3)],['p','近似 p',fixed(5)],['holm','Holm p',fixed(4)],
 ['start','起始日'],['end','截止日'],['tests','校正项数']],'p',true);
const icBatch=$('#icBatch');
for(const b of data.factor_batches)node('option',b.start+' 至 '+b.end+' · '+b.rows.length+' 项',icBatch);
let factors=[];
function icFilter(){
 icGrid.set(factors.filter(r=>(!$('#family').value||r.family===$('#family').value)&&r.name.toLowerCase().includes($('#factorQuery').value.trim().toLowerCase())))
}
function icPeriod(){
 const {start,end,rows}=data.factor_batches[icBatch.selectedIndex];
 factors=rows.map(r=>({...r,start,end,tests:rows.length}));
 const sources=[...new Set(factors.map(r=>r.family))];
 $('#icScope').textContent=(end===data.date?'当期':'历史归档')+' · '+sources.join('、');
 $('#family').options.length=1;$('#family').selectedIndex=0;$('#factorQuery').value='';
 options('#family',sources);
 tiles('#ics',[['检验条目',factors.length],['正向 IC',factors.filter(r=>r.ic>0).length],['原始 p < 0.05',factors.filter(r=>r.p<.05).length],
  ['校正后 p < 0.05',factors.filter(r=>r.holm<.05).length]]);
 $('#saveIC').onclick=()=>icGrid.saveAt(start+'_'+end);icFilter()
}
$('#family').onchange=$('#factorQuery').oninput=icFilter;icBatch.onchange=icPeriod;icPeriod();
const audit=data.audit,ledger=audit.ledger.map(([date,code,name,s,v,cost,signal])=>({date,code,name,side:s==='buy'?'买入':'卖出',v,cost,signal}));
const tradeGrid=grid('#ledger',[['date','执行日'],['signal','信号日'],['name','名称'],['code','代码'],['side','方向'],['v','成交额 / 元',fixed(2)],['cost','成本 / 元',fixed(2)]],'date');
tiles('#checks',[['净值交易日',audit.days],['交易笔数',audit.trades],['累计成本 / 元',fixed(2)(audit.cost)],['全程累计收益',pct(data.curve.at(-1)[1]/data.curve[0][1]-1)]]);
let archived=data.curve.find(a=>a[0]==='2026-12-21');
$('#auditNote').textContent=(archived?'2026-12-21 净值对应累计收益 '+pct(archived[1]/data.curve[0][1]-1)+'，旧 README 为 −33.29%，差异仍待核实。':'')+'核对范围为归档净值、汇总收益、交易与费用。尚未从原始行情重新回测。';
options('#year',ledger.map(r=>r.date.slice(0,4)));
function filterTrades(){
 const q=$('#tradeQuery').value.trim().toLowerCase();
 const list=ledger.filter(r=>r.date.startsWith($('#year').value)&&r.side.includes($('#side').value)&&(r.name+r.code).toLowerCase().includes(q));
 $('#subtotal').textContent=list.length+' 笔　成交额 '+fixed(2)(sum(list.map(r=>r.v)))+' 元　成本 '+fixed(2)(sum(list.map(r=>r.cost)))+' 元';
 tradeGrid.set(list)
}
$('#year').onchange=$('#side').onchange=$('#tradeQuery').oninput=filterTrades;$('#saveTrades').onclick=tradeGrid.save;filterTrades();
activate('overview');

const study=data.study,info=study.info,historyRows=study.history;
const results=grid('#results',[['name','方案'],['total','累计净收益',pct],['sharpe','年化夏普',fixed(2)],['dd','期末最大回撤',pct],['win','正收益期占比',pct]],'total');
function costs(){
 results.set(study.stats.filter(r=>r.bp===Number($('#fee').value)))
}
$('#fee').onchange=costs;costs();
$('#scope').textContent=historyRows[0].entry+' 至 '+historyRows.at(-1).exit+' · '+historyRows.length+' 期，每 20 个交易日调整。动量与神经网络各选排名前五等权持有，信号次日按净值模拟。';
const sensitivity=grid('#sensitivity',[['name','方案'],['min','最低',pct],['median','中位数',pct],['max','最高',pct],['wins','跑赢等权次数']],'median');
const scenarios=study.robustness;
sensitivity.set([...new Set(scenarios.map(x=>x.rule))].map(name=>{
 const baseline=name.startsWith('固定池')?'固定池等权':'候选等权';
 const sample=scenarios.filter(x=>x.rule===name),a=sample.map(x=>x.total).sort((x,y)=>x-y);
 return {name,min:a[0],median:(a[9]+a[10])/2,max:a.at(-1),wins:name===baseline?null:sample.filter(x=>x.total>scenarios.find(y=>y.rule===baseline&&y.offset===x.offset).total).length}
}));
const cycleTable=grid('#cycles',[['date','信号日'],['target','动态选择'],['动态切换','动态收益',pct],['60日动量','动量收益',pct],['神经网络','网络收益',pct],['候选等权','等权收益',pct],['基准 510300','基准',pct],['count','候选数'],['entry','入场'],['exit','期末'],['trained','训练截止'],['momentum','动量前五'],['picks','网络前五']],'date');
cycleTable.set(historyRows);$('#saveCycle').onclick=cycleTable.save;
$('#navScope').textContent=info.length+' 只 ETF · '+study.count.toLocaleString()+' 条净值记录。收益统一截至 '+study.end+'。季度申购、赎回及净申购单位为亿份，不能直接当作金额。';
const funds=grid('#funds',[['name','基金'],['code','代码'],['quarter','季度末'],['net','净申购',fixed(2)],['buy','申购',fixed(2)],['sell','赎回',fixed(2)],['units','总份额',fixed(2)],['r20','20日',pct],['r60','60日',pct],['r120','120日',pct],['r240','240日',pct],['start','首条记录'],['days','记录数']],'net');
options('#quarter',info.flatMap(x=>x.quarters.map(q=>q[0])));
$('#quarter').selectedIndex=$('#quarter').options.length-1;
function flows(){
 const q=$('#fundQuery').value.trim().toLowerCase(),quarter=$('#quarter').value;
 funds.set(info.filter(x=>(x.name+x.code).toLowerCase().includes(q)).map(x=>{
  let record=x.quarters.find(r=>r[0]===quarter);
  return {...x,quarter,net:record?record[1]-record[2]:null,buy:record?.[1],sell:record?.[2],units:record?.[3]}
 }))
}
$('#saveFlows').onclick=funds.save;$('#quarter').onchange=$('#fundQuery').oninput=flows;flows();
const stocks=grid('#stocks',[['name','股票'],['code','代码'],['a','基金甲',changeText],['b','基金乙',changeText],['shared','重合权重',changeText]],'shared');
for(let id of ['#leftFund','#rightFund']){
 for(let x of info.filter(r=>r.holdings))node('option',x.code+' '+x.name,$(id)).value=x.code;
 $(id).onchange=overlap
}
$('#leftFund').value='510300';$('#rightFund').value='510050';
function overlap(){
 const [a,b]=['#leftFund','#rightFund'].map(id=>info.find(x=>x.code===$(id).value)?.holdings);
 if(!a||!b||a.date!==b.date){$('#overlap').textContent='请选择同一报告期内的两只基金';stocks.set([]);return}
 const byCode=new Map();
 for(const [key,f] of [['a',a],['b',b]])for(const [code,name,v] of f.stocks){
  const row=byCode.get(code)||{code,name};row[key]=v;row.shared=Math.min(row.a||0,row.b||0);byCode.set(code,row)
 }
 let rows=[...byCode.values()];
 tiles('#overlap',[['持仓截止',a.date],['共同股票',rows.filter(x=>x.a&&x.b).length],['披露部分重合',changeText(sum(rows.map(x=>x.shared)))],['合计不同股票',rows.length]]);
 stocks.set(rows)
}
overlap();
