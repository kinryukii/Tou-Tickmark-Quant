"""Shared, dependency-free navigation, data access and sortable tables for the static report."""
START=r"""
'use strict';
const $=id=>document.getElementById(id);
const db=JSON.parse($('source').textContent);
const escapeMap={'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'};
const esc=v=>String(v??'—').replace(/[&<>"']/g,c=>escapeMap[c]);
const finite=x=>typeof x==='number'&&Number.isFinite(x);
const fmt=(x,d=2,sg=false)=>!finite(x)?'—':(Math.abs(x)<0.5*Math.pow(10,-d)?(0).toFixed(d):(sg&&x>0?'+':'')+x.toLocaleString('zh-CN',{minimumFractionDigits:d,maximumFractionDigits:d})).replace(/^-/,'−');
const num=(x,d=2)=>fmt(x,d,true),integer=x=>fmt(x,0),pct=x=>finite(x)?fmt(x*100,1)+'%':'—';
const sign=x=>!finite(x)||Math.abs(x)<1.e-9?'':x>0?'pos':'neg';
const span=(lo,hi,d=2)=>finite(lo)&&finite(hi)?num(lo,d)+' 至 '+num(hi,d):'—';
const status=x=>['净差区间全正','区间全正','误差改善'].includes(x)?'pos':['净差区间全负','区间全负','误差变差'].includes(x)?'neg':'';
const rows=(g,k)=>(db.groups[g][k]||[]).map(line=>Object.fromEntries(db.columns[k].map((key,j)=>[key,line[j]])));
const names=Object.keys(db.groups),pool=Object.fromEntries(names.map(id=>[id,{...rows(id,'groups')[0],id}]));
const ids=Object.values(pool),sectors=db.sectors,unions=Object.keys(db.themes);
const funds=names.filter(a=>a.startsWith('fund_')),isETF=g=>funds.includes(g),isMain=g=>sectors.includes(g);
const title=g=>isMain(g)?g+' · '+pool[g].label:isETF(g)?pool[g].label+' 成分组':pool[g].label+'并集';
const allMenus={home:'评估总览',features:'逐项特征',methods:'算法对照',etf:'科技 ETF',clock:'分钟复核',notes:'评估口径'};
const first=(a,k)=>a.find(x=>Object.keys(k).every(y=>k[y]===x[y]))||{};
const url=(p,g='',arg='')=>'#'+[p,g,arg].filter(Boolean).join('/');
const jump=(title,p,g='',arg='',type='act')=>'<a class="'+type+'" href="'+url(p,g,arg)+'">'+esc(title)+'</a>';
const opt=(v,label,current)=>'<option value="'+esc(v)+'" '+(v===current?'selected':'')+'>'+esc(label)+'</option>';
const select=(list,current,action,desc)=>'<select aria-label="'+esc(desc)+'" data-action="'+action+'">'+list.map(([key,t])=>opt(key,t,current)).join('')+'</select>';
const intro=(top,name,lead)=>'<div class="intro"><div class="kicker">'+esc(top)+'</div><h1>'+esc(name)+'</h1><p class="lead">'+esc(lead)+'</p></div>';
const cards=a=>'<div class="cards">'+a.map(([caption,value,sub,color])=>'<div class="card"><span>'+esc(caption)+'</span><strong class="'+(color||'')+'">'+esc(value)+'</strong><small>'+esc(sub)+'</small></div>').join('')+'</div>';
const sec=(name,lead,body)=>'<section><h2>'+esc(name)+'</h2>'+(lead?'<p>'+esc(lead)+'</p>':'')+body+'</section>';
const note=(name,text)=>'<details class="note"><summary>'+esc(name)+'</summary><p>'+esc(text)+'</p></details>';
const call=(text,warn=false)=>'<div class="call'+(warn?' warn':'')+'">'+esc(text)+'</div>';
const blank=text=>'<div class="empty">'+esc(text||'当前组没有这种输出。')+'</div>';
const links=a=>'<div class="jump">'+a.join('')+'</div>';
const foot='<p class="foot">收益、误差和收益区间以基点计。1 个基点等于 0.01 个百分点。正负为相对差值，空白或 — 表示不可用，不能按零解释。所示为已暴露的历史开发结果。</p>';
let state={},tables=[];
function route(){
 const [p,g,a]=location.hash.slice(1).split('/');
 const page=Object.hasOwn(allMenus,p)?p:'home';
 const group=names.includes(g)&&(page!=='etf'||!isMain(g))?g:page==='etf'?'semiconductors':'XLK';
 return {page,group,param:a||''};
}
function cohortSelect(page,g){
 const parts=[['一级行业',sectors],['科技主题',unions],['基金成分',funds]];
 return '<select id="group" aria-label="选择研究分组" data-action="group">'+parts.filter(([_,a])=>page!=='etf'||a!==sectors).map(([tag,a])=>'<optgroup label="'+tag+'">'+a.map(x=>opt(x,(isETF(x)?pool[x].parent+' · '+pool[x].label:title(x)),g)).join('')+'</optgroup>').join('')+'</select>';
}
function toolbar(map,selected){
 return '<div class="filters">'+Object.entries(map).map(([a,t])=>jump(t,state.page,state.group,a,selected===a?'on':'')).join('')+'</div>';
}
function grid(data,cols,opts={}){
 if(!data.length)return blank(opts.empty);
 const index=tables.length;
 const fields=cols.map(c=>typeof c==='string'?c.split('|'):c);
 const tag='grid'+index;
 const obj={data,fields,opts,index,sortKey:'',down:false,tag,query:''};
 tables.push(obj);
 let top=opts.search||data.length>14?'<input type="search" data-q="'+index+'" aria-label="筛选'+esc(opts.name||'表格')+'" placeholder="输入名称、代码或结论筛选">':'';
 const headings=fields.map(([key,label,kind])=>'<th scope="col" class="'+(['name','str','sub','link','flag','cname'].includes(kind)?'l':'')+'"><button type="button" data-table="'+index+'" data-sort="'+esc(key)+'">'+esc(label||key)+'</button></th>').join('');
 return '<div class="tools">'+top+'<span class="tiny" id="'+tag+'Count"></span><button data-csv="'+index+'">导出当前表</button></div><div class="wrap" role="region" tabindex="0" aria-label="'+esc(opts.name||'右滑可查看其余指标')+'"><table id="'+tag+'"><thead><tr>'+headings+'</tr></thead><tbody></tbody></table></div>';
}
function fieldHTML(r,key,style,m){
 const x=r[key],v=esc(x);
 const code=x=>'<small class="code">'+esc(x)+'</small>';
 const number=(value,d,s)=>'<span class="'+sign(value)+'">'+fmt(value,d,s)+'</span>';
 switch(style){
 case 'cname':return jump(x,isMain(r.id)?'methods':'etf',r.id,'','')+(isMain(r.id)?' '+esc(r.id):'');
 case 'link':return jump(x,r.p||state.page,r.g||state.group,r.arg||'','');
 case 'name':return v+code(r.arm);
 case 'sub':return v+code(r.field);
 case 'flag':return '<span class="pill '+status(x)+'">'+v+'</span>';
 case 'i':return integer(x);
 case 's':return number(x,2,true);
 case 'f':return fmt(x);
 case 's3':return number(x,3,true);
 case 'd':return number(x,5,true);
 case 'p':return pct(x);
 case 'q':return fmt(x,5);
 case 'int':return esc(span(r[key],r[key==='mae_lo'?'mae_hi':key==='ic_lo'?'ic_hi':'hi'],key==='ic_lo'?3:2));
 case 'prob':return esc(span(x,r.hi,5));
 case 'bar':{
   if(!finite(x))return '—';
   let w=m>0?49*Math.abs(x)/m:0;
   let left=x<0?50-w:50;
   return '<span aria-hidden="true" class="axis"><b class="'+(x<0?'minus':'')+'" style="left:'+left+'%;width:'+w+'%"></b></span><span class="metric '+sign(x)+'">'+num(x)+'</span>';
 }
 default:return v;
 }
}
function renderTable(t){
 const el=$(t.tag),{fields,data}=t;
 let a=data.filter(r=>!t.query||fields.some(([k])=>String(r[k]??'').toLowerCase().includes(t.query))||String(r.arm||r.field||'').toLowerCase().includes(t.query));
 if(t.sortKey)a.sort((r,s)=>{
  let x=r[t.sortKey],y=s[t.sortKey];
  if(x==null||y==null)return x==null?(y==null?0:1):-1;
  return (finite(x)&&finite(y)?x-y:String(x).localeCompare(String(y),'zh-CN'))*(t.down?-1:1);
 });
 t.visible=a;
 const max=Object.fromEntries(fields.filter(c=>c[2]==='bar').map(([k])=>[k,a.reduce((v,r)=>Math.max(v,Math.abs(r[k]||0)),0)]));
 const body=a.map(r=>'<tr'+(r.id===state.group?' class="sel"':'')+'>'+fields.map(([k,_,style])=>'<td class="'+(['sub','str','name','cname','flag','link'].includes(style)?'l':'')+'">'+fieldHTML(r,k,style,max[k])+'</td>').join('')+'</tr>').join('');
 el.tBodies[0].innerHTML=body||'<tr><td colspan="'+fields.length+'">没有匹配结果</td></tr>';
 el.querySelectorAll('th').forEach(th=>{let button=th.querySelector('button');if(button.dataset.sort===t.sortKey)th.setAttribute('aria-sort',t.down?'descending':'ascending');else th.removeAttribute('aria-sort')});
 $(t.tag+'Count').textContent=(t.query?a.length+' / ':'')+data.length+' 行 · 点表头排序';
}
function saveTable(t){
 const quote=x=>{
  const v=x==null?'':String(x);
  return '"'+(typeof x==='string'&&/^\s*[=+@-]/.test(v)?"'":'')+v.replace(/"/g,'""')+'"';
 };
 const a=[['分组筛选',...t.fields.map(c=>c[1]||c[0])],...t.visible.map(r=>[r.id||(state.page==='home'?'分层汇总':state.group),...t.fields.map(([key,l,s])=>{
   if(['int','prob'].includes(s))return span(r[key],r[key==='mae_lo'?'mae_hi':key==='ic_lo'?'ic_hi':'hi'],s==='prob'?5:key==='ic_lo'?3:2);
   return r[key];
 })])];
 const content='\uFEFF'+a.map(r=>r.map(quote).join(',')).join('\r\n');
 const blob=URL.createObjectURL(new Blob([content],{type:'text/csv;charset=utf-8'}));
 const link=document.createElement('a');link.href=blob;link.download='T3_'+state.group+'_'+state.page+'_'+String(t.index+1)+'.csv';link.click();setTimeout(()=>URL.revokeObjectURL(blob),1600);
}
function routeLinks(g){
 return links([jump('查该组特征','features',g),jump('查算法及概率','methods',g),jump('开盘后复核','clock',g),isMain(g)?jump('科技成分组','etf','semiconductors'):jump('成分与归因','etf',g)]);
}
function annual(g,kind,arm,field,channel,metrics){
 const years={};
 for(const r of rows(g,'annual')){
  if(r.kind!==kind||r.arm!==arm||r.field!==field||r.channel!==channel)continue;
  const d=years[r.year]??={year:r.year};
  d[r.metric]=r.value;d[r.metric+'日']=r.days;
 }
 return grid(Object.values(years),['year|年份',...metrics.flatMap(([k,l,type])=>[[k,l,type],[k+'日','日数','i']])]);
}
function clockCols(){
 return ['time|纽约时间','days|结果日|i','high|高成本净差|bar','mae|误差改善|s','ic|IC|s3','residual_ic|残差IC|s3','flip|改选比例|p','rows|评分行|i','observed|有结果行|i'];
}
"""

END=r"""
function show(){
 state=route();tables=[];
 const {page,group:g,param}=state;
 const pages={home,features,methods,etf,clock,notes};
 $('tabs').innerHTML=Object.entries(allMenus).map(([k,name])=>'<a href="'+url(k,['home','notes'].includes(k)?'':k==='etf'&&isMain(g)?'semiconductors':g)+'"'+(k===page?' aria-current="page"':'')+'>'+name+'</a>').join('');
 $('ctx').innerHTML=['home','notes'].includes(page)?'':cohortSelect(page,g);
 $('app').innerHTML=pages[page](g,param)+foot;
 tables.forEach(renderTable);
 $('version').textContent='T3 · '+db.id.slice(0,16)+' · '+Object.keys(db.groups).length+' 个分组';
 document.title='T3 · '+allMenus[page]+(['notes','home'].includes(page)?'':' · '+title(g));
 window.scrollTo(0,0);
 const active=$('tabs').querySelector('[aria-current]');
 if(active) $('tabs').scrollLeft=Math.max(0,active.offsetLeft-120);
}
document.addEventListener('change',e=>{
 const t=e.target;
 if(t.dataset.action==='group')location.hash=url(state.page,t.value,state.param);
 if(t.dataset.action==='route')location.hash=url(state.page,state.group,t.value);
 if(t.dataset.action==='factor'){
   const k=t.value; const root=$('factorDeep');
   if(root&&detailsFn){
     tables.splice(detailStart);
     root.innerHTML=detailsFn(k);
     tables.slice(detailStart).forEach(renderTable);
   }
 }
});
document.addEventListener('input',e=>{if(e.target.dataset.q!==undefined){
 let tbl=tables[+e.target.dataset.q];tbl.query=e.target.value.trim().toLowerCase();renderTable(tbl);
}});
document.addEventListener('click',e=>{
 const b=e.target.closest('button');
 if(!b)return;
 if(b.dataset.sort){
   const t=tables[+b.dataset.table];t.down=t.sortKey===b.dataset.sort?!t.down:true;
   t.sortKey=b.dataset.sort;renderTable(t);$(t.tag).parentElement.scrollTop=0;
 }
 if(b.dataset.csv!==undefined)saveTable(tables[+b.dataset.csv]);
});
window.addEventListener('hashchange',show);
show();
"""
