"""Self-contained offline view of registered tables. No additional trials or network access."""
from . import storage


def render(data,names,periods,groups):
    dims={}
    for k,label in groups.items():
        r=data[k]
        entry={}
        for period,excess in r['excess']['periods'].items():
            scores=r['ranking']['periods'].get(period)
            entry[period]=dict(first=excess['first'],last=excess['last'],rows=excess['rows'],days=excess['dates'],
              methods={n:[v['rmse'],v['mae']] for n,v in excess['methods'].items()},
              rank={n:[v['ic'],v['spread']] for n,v in scores['methods'].items()} if scores else {},
              ranked=scores['dates'] if scores else 0)
        dims[k]=dict(label=label,periods=entry,target=r['ranking']['target'])
    funds=[dict(symbol=x['symbol'],first=x['first'],last=x['last'],rows=x['n'],
          methods={k:[x[k+'_rmse'],x[k+'_mae']] for k in names if k+'_mae' in x})
           for x in data['funds_individual']]
    payload=storage.encode(dict(names=names,periods=periods,groups=dims,funds=funds)).decode().replace('<',r'\u003c')
    return PAGE.replace('@@DATA@@',payload)


PAGE="""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>T2 科技 · 折外对照</title>
<style>
:root{color-scheme:light dark;--text:CanvasText;--dim:color-mix(in srgb,CanvasText 66%,Canvas);
--stroke:color-mix(in srgb,CanvasText 15%,Canvas);--good:light-dark(#047563,#56cbb3);--bad:light-dark(#b35629,#feaa71)}
*{box-sizing:border-box}body{background:Canvas;color:var(--text);margin:0;font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:940px;margin:auto;padding:clamp(14px,4vw,42px)}header{display:flex;gap:1rem;align-items:center;justify-content:space-between;flex-wrap:wrap}
b,h1,h2,th{font-weight:500}h1{margin:0;font-size:1.65rem;letter-spacing:-.04em}h2{margin:1.5rem 0 .4rem;font-size:1.2rem}
small,p,footer,label{color:var(--dim)}p{margin:.3rem 0 .8rem}section{margin:1.5rem 0}
nav{display:flex;flex-wrap:wrap;gap:1rem;margin:1.25rem 0}label{display:grid;flex:1;min-width:min(100%,155px);gap:.3rem}
select{font:inherit;min-height:44px;min-width:0;width:100%;padding:.45rem .6rem;color:var(--text);border:1px solid var(--stroke);border-radius:.4rem;background:Canvas}
table{width:100%;border-collapse:collapse;table-layout:fixed}
th,td{text-align:right;padding:.48rem .15rem;border-bottom:1px solid var(--stroke);overflow-wrap:anywhere}
th{color:var(--dim);font-size:.88rem}th:first-child,td:first-child{width:29%;text-align:left}
th:nth-child(2),td:nth-child(2){width:15%}th:nth-child(3),td:nth-child(3){width:16%}
td:last-child{padding-left:.65rem}td:last-child span{display:flex;align-items:center;gap:.6rem}
i{display:block;flex:1;position:relative;background:linear-gradient(90deg,transparent calc(50% - .5px),var(--stroke) 0 calc(50% + .5px),transparent 0);height:1.5rem}
i em{position:absolute;top:.4rem;height:.7rem;background:var(--good);border-radius:2px;transition:width .25s,left .25s}
i em.loss{background:var(--bad)}output{min-width:5.1rem;text-align:right}
tr.active{background:color-mix(in srgb,var(--good) 8%,transparent)}tr.active td:first-child{font-weight:500}
footer{font-size:.9rem;margin-top:1.6rem}summary{cursor:pointer;margin:.8rem 0}
@media(max-width:600px){body{font-size:14px}td:last-child span{display:block}i{height:6px}i em{top:1px;height:4px}
th:first-child,td:first-child{width:28%}th:nth-child(2),td:nth-child(2){width:21%}th:nth-child(3),td:nth-child(3){width:21%}nav{gap:.6rem}th{font-size:.86rem}output{min-width:0}}
@media(prefers-reduced-motion:reduce){i em{transition:none}}
</style></head>
<body><main><header><div><small>科技行业研究　 /　历史开发</small><h1>T2 V2 与原模型对照</h1></div><small>五日预测　·　相对 XLK</small></header>
<nav aria-label="选择对照范围">
<label>基金或主题<select id="scope"></select></label>
<label>样本时期<select id="period"></select></label>
<label>比较基准<select id="ref"><option value="v1_lag8">V1 滞后 8</option><option value="v1_34">V1 增强 34</option>
<option value="v1_base8">V1 基础 8</option></select></label></nav>
<div id="summary" aria-live="polite"></div>
<section><h2>收益预测误差</h2><p>单位为基点，越低越好。右列为基准减当前方法的均方根误差。</p>
<div id="ret"></div><details><summary>其他特征、窗口及算法对照</summary><div id="more"></div></details></section>
<section id="ranks"><h2>每日行业强弱排序</h2><p id="note"></p><div id="rank"></div></section>
<footer>正值表示相对所选基准改善。头尾差为最高和最低组的实际五日超额收益之差，未计成本。收益和名次使用各自的共同样本。早期可用基金数随上市时间变化。单基金视图仅展示全历史。全部结果均为已暴露的 2026 年前开发数据。</footer>
</main><script type="application/json" id="payload">@@DATA@@</script>
<script>
const byId=id=>document.getElementById(id);
const D=JSON.parse(byId('payload').textContent),scope=byId('scope'),period=byId('period'),ref=byId('ref');
for(const [k,a] of Object.entries(D.groups))scope.add(new Option(a.label,k));
for(const f of D.funds) scope.add(new Option(f.symbol,f.symbol));
const chosen=['zero','v1_lag8','v1_base8','v1_34','local','pool','hier','adaptive','calibrated'];
const number=(v,p)=>Number.isFinite(v)?v.toFixed(p):'—';
function setPeriods(){
 const before=period.value, group=D.groups[scope.value];
 period.replaceChildren();
 period.disabled=!group;
 if(group){
   const keys=Object.keys(group.periods);
   for(const key of [...Object.keys(D.periods),...keys.filter(k=>!D.periods[k]).sort().reverse()]){
     if(group.periods[key]&&group.periods[key].days)period.add(new Option(D.periods[key]||key,key));
   }
 }else period.add(new Option('全历史','all'));
 if([...period.options].some(o=>o.value===before))period.value=before;
}
function draw(id,rows,keys,isRank,highlight){
 const target=byId(id), base=rows[ref.value][0], prec=isRank?5:2;
 const diff=k=>(rows[k][0]-base)*(isRank?1:-1);
 const max=Math.max(1e-10,...keys.map(k=>Math.abs(diff(k))));
 const table=document.createElement('table');
 table.setAttribute('aria-label',isRank?'秩相关与头尾差':'相对收益误差');
 const head=table.createTHead().insertRow();
 for(const text of isRank?['方法','秩相关','头尾差 bp','秩相关变化']:['方法','RMSE','MAE','RMSE 改善']){
   const th=document.createElement('th');th.textContent=text;th.scope='col';head.append(th);
 }
 const body=table.createTBody();
 const states=[];
 for(const k of keys){
   const row=body.insertRow(),v=rows[k],gap=diff(k);
   if(k===highlight)row.className='active';
   for(const item of [D.names[k],number(v[0],prec),number(v[1],2)])row.insertCell().textContent=item;
   const line=document.createElement('span'),bar=document.createElement('i'),color=document.createElement('em');
   bar.setAttribute('aria-hidden','true');color.className=gap<0?'loss':'';
   const width=49*Math.abs(gap)/max;
   const prev=target.querySelector('[data-model="'+k+'"]');
   color.dataset.model=k;color.style.left=prev?prev.style.left:(gap<0?50-width:50)+'%';
   color.style.width=prev?prev.style.width:width+'%';bar.append(color);
   states.push(()=>{color.style.left=(gap<0?50-width:50)+'%';color.style.width=width+'%'});
   const value=document.createElement('output');value.textContent=k===ref.value?'基准':(gap>0?'+':'')+number(gap,prec);
   line.append(bar,value);row.insertCell().append(line);
 }
 target.replaceChildren(table);
 requestAnimationFrame(()=>requestAnimationFrame(()=>states.forEach(fn=>fn())));
}
function update(){
 const g=D.groups[scope.value],v=g?g.periods[period.value]:D.funds.find(f=>f.symbol===scope.value);
 byId('summary').textContent=v.first+' 至 '+v.last+'　·　'+v.rows.toLocaleString('zh-CN')+' 条共同收益样本';
 draw('ret',v.methods,chosen,false,'calibrated');
 draw('more',v.methods,Object.keys(v.methods).filter(k=>!chosen.includes(k)),false,'calibrated');
 byId('ranks').hidden=!g;
 if(!g)return;
 byId('note').textContent=v.ranked? v.ranked+' 个共同排序日。秩相关越高越好，头尾差单位为基点。':'本时段未形成共同排序样本。';
 if(v.ranked)draw('rank',v.rank,Object.keys(v.rank),true,g.target);else byId('rank').replaceChildren();
}
scope.addEventListener('change',()=>{setPeriods();update()});
for(const select of [ref,period])select.addEventListener('change',update);
setPeriods();update();
</script></body></html>"""
