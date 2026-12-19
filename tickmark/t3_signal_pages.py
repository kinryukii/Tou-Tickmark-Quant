"""Report overview, detailed feature cards, selection families and methodology."""
from . import t3_signal_funds_view as funds

MAIN=r"""
let detailsFn=null,detailStart=0;
const ratio=(a,b)=>b?pct(a/b):'—';
const totalPos=(data,k)=>{const x=data.filter(r=>finite(r[k]));return x.length?x.filter(r=>r[k]>0).length+' / '+x.length:'—'};
const minLimit=(r,key='下限')=>{const v=['5','20','40'].map(d=>r[key+d]);return v.every(finite)?Math.min(...v):null};
const periodName=x=>x==='models'?'原分支':'改用34列';
const posYears=r=>r.years?r.good+' / '+r.years:'—';
const scoreHints='日频的首选股持有期从次日开盘到第 5 个交易日收盘。净差为候选相对参照的高成本差，每次换股按 44 个基点，常规按 12 个基点。';
const oneTable=(data,reference='AB8')=>grid(data.filter(x=>x.reference===reference).map(x=>({...x,share:ratio(x.slots,x.possible)})),
 ['label|模型|name','paired|共同结果日|i','different|首选不同日|i','high|高成本净差|bar','floor|校正下限|s','gross|毛差|s','normal|常规净差|s','ic|RankIC|s3','own|首选自身|s','excess|首选超额|s','loss|首选亏损率|p','spread|首末超额差|s','share|共同决策覆盖']);
const rankSum=(items,caption)=>sec(caption,'固定同组九种方法共同打分的股票和结果日期。按名称查看每一组，所有差值单位为基点。同行组可能共享股票和日期。',
 grid(items,[['label','分组','cname'],'paired|结果日|i','gain|34 对 8|bar','floor|校正下限|s','vsrs|34 对强弱|s','h34|直方树 34 对 32|s','minute|分钟修正|s','assets|候选证券|i','slots|共同决策|i','lost|缺失|i'],{name:'共同样本'}));
function deep(list,showFn,which){
 if(!list.length)return '';
 detailsFn=showFn;detailStart=tables.length;
 const v=which&&list.some(x=>x[0]===which)?which:list[0][0];
 return '<div class="tools">'+select(list,v,'factor','选择分年明细')+'</div><div id="factorDeep">'+showFn(v)+'</div>';
}
function across(g,key,r){
 const cols=db.columns[key];
 if(!r||!cols)return '';
 const isField=key==='factors',prob=key==='probabilities',lag=key==='context_lags',audit=key==='robust';
 let requested=isField?['arm','field']:lag?['arm','field','lag']:audit?['arm','ref']:['arm','channel','reference'];
 let match=requested.map(k=>[cols.indexOf(k),r[k]]);
 const x=[];
 for(const id of names){
   if(isMain(g)!==isMain(id))continue;
   const v=(db.groups[id][key]||[]).find(line=>match.every(([i,value])=>line[i]===value));
   if(!v)continue;
   const c=Object.fromEntries(cols.map((k,i)=>[k,v[i]]));
   x.push({...c,id,tag:title(id),kind:pool[id].kind,raw:pool[id].label,which:pool[id].parent||pool[id].anchor,
    earned:prob?c.brier_gain:c.high,candidate:isField||lag?c.mae:c.mae_gain,
    coverage:c.possible?ratio(c.slots,c.possible):'—',results:c.high_days??c.days??c.ic_days});
 }
 if(x.length<2)return '';
 const related=key==='factors'&&r.arm==='context';
 const m=related?'ic':prob?'brier_gain':'high';
 const text=related?'IC 正向':prob?'Brier 改善':'净差正向';
 const msg=(isMain(g)?'同一套试验 · 各行业':'同一套试验 · 主题及基金')+'　'+text+' '+totalPos(x,m);
 const intro=isField&&r.arm==='J'?'各行业的专属算法不同，按各自原模型解释。':'各组使用自己的历史候选和可用日期。选项会同步更新本表和分年结果。';
 const starts=['raw|分组|cname','which|所属主题或行业|str','status|证据|flag'];
 const fields=prob?['brier_gain|Brier 改善|d','lo|区间|prob','days|共同日|i','brier|Brier|q','logloss|对数损失|q','hit|命中率|p','calibration|分箱误差|q']:
   related?['ic|IC|s3','ic_lo|区间|int','ic_days|有效日|i','observed_rows|观测|i']:
   ['high|高成本净差|bar','lo|区间|int','results|配对日|i','changed|改选日|i',...(audit?[]:['candidate|误差改善|s','mae_lo|误差区间|int']),...(!isField&&!lag?['coverage|决策覆盖']:[]),...(isField||key==='selections'?['ic|IC|s3']:[])];
 return '<h3 style="margin-top:20px">'+esc(msg)+'</h3><p class="muted">'+esc(intro)+'</p>'+grid(x,[...starts,...fields],{name:'跨组对比'});
}
function threeWay(all){
 const v=[];
 for(const kind of ['一级行业','主题并集','ETF成分组']){
  const x=all.filter(z=>z.kind===kind).map(z=>rows(z.id,'three'));
  for(let comp of ['H32-H8','H34-H32','H34-H8']){
   const a=x.map(r=>first(r,{'比较':comp})).filter(q=>finite(q['高成本净差']));
   const h=a.map(q=>q['高成本净差']).sort((x,y)=>x-y);
   const n=h.length;
   v.push({kind,comp,med:n?(h[Math.floor((n-1)/2)]+h[Math.floor(n/2)])/2:null,pos:totalPos(a,'高成本净差'),
     high:a.filter(r=>['5','20','40'].every(i=>r['下限'+i]>0)).length,
     low:a.filter(r=>['5','20','40'].every(i=>r['上限'+i]<0)).length});
  }
 }
 return grid(v,['kind|层级|str','comp|输入对照|str','pos|正向组','med|净差中位数|bar','high|区间全正|i','low|区间全负|i']);
}
function home(){
 const a=ids.filter(v=>isMain(v.id)&&v.id!=='XLP'),b=ids.filter(v=>unions.includes(v.id)),f=ids.filter(v=>isETF(v.id));
 const q=db.methods.map(([model,p1,d1,h1,p2,d2,h2,p3,d3,h3])=>({model,p1,d1:parseFloat(d1),h1,p2,d2:parseFloat(d2),h2,p3,d3:parseFloat(d3),h3}));
 const tech=pool.XLK;
 const positives=ids.flatMap(r=>rows(r.id,'selections').filter(s=>s.status==='区间全正').map(s=>({...s,label2:r.label,cover:s.slots/s.possible,p:'methods',g:r.id,arg:isMain(r.id)?'rank':'audit'})));
 return intro('T3 / 总览',a.length+' 个主行业中，34 列在 '+a.filter(z=>z.gain>0).length+' 个行业胜过 8 项','各行业的净差校正下限均未超过零。先看同一天的选股表现，再查单列信息、算法和不同 ETF 成分组。图中绿色表示正差，橙色表示负差。')
 +cards([['科技行业 · 34 对 8',num(tech.gain)+' bp',integer(tech.paired)+' 日，校正下限 '+num(tech.floor),sign(tech.gain)],
          ['主行业中 34 胜 8',totalPos(a,'gain'),'另有日常消费短窗'],
          ['科技主题中 34 胜 8',totalPos(b,'gain'),'9 个主题，按有比较的组计'],
          ['基金成分组中 34 胜 8',totalPos(f,'gain'),'27 个基金组，含 7 个缺共同结果']])
 +links([jump('看 34 列逐项评价','features','XLK','AB34','act solid'),jump('按行业看算法','methods','XLK','nine'),jump('拆开半导体五个成分组','etf','semiconductors'),jump('看分钟修正','clock','XLK')])
 +sec('哪种方法在不同组更常胜过基础 8 项','同一天、同一组股票，九种方法全部有预测。每个层级列出正向组数、组间净差中位数，以及原研究校正下限大于零的组数。这里的跨组比例不代表未来胜率。',
 grid(q,['model|对 8 项等权|str','p1|行业正向','d1|中位数|bar','h1|过线|i','p2|主题正向','d2|中位数|bar','h2|过线|i','p3|基金正向','d3|中位数|bar','h3|过线|i']))
 +rankSum(a,'六个主行业')
 +sec('用同一算法对比 8、32、34','固定直方图提升树和三版共同训练、评分与结果样本。这里与等权模型分开统计。每组同时校正三项配对及正反方向。',threeWay(ids.filter(r=>r.id!=='XLP'))+links([jump('查看科技股 32 项','features','XLK','H32'),jump('查看科技股三版区间','methods','XLK','inputs')]))
 +sec('有局部证据的算法，还要看覆盖有多宽','以下为事后筛出的两两比较。只列本组区间全正、至少 120 个结果日和 30 个不同首选日、至少两年各 40 日的结果。没有跨全体主题和历史试验校正。共同决策覆盖率以可排序日为分母。数字基础设施与 DTCR 共用候选，属于重复证据。',
 grid(positives,['label2|组别|link','label|算法|name','reference|参照','cover|决策覆盖|p','days|配对日|i','changed|首选不同日|i','high|高成本净差|bar','lo|校正区间|int','first|首日','last|末日']))
 +rankSum(b,'九个科技主题')
 +sec('核对改选、集中度和成本','',
 '<div class="split"><div><h3>第一名改变了吗</h3><p>ETF 的同日背景能改变线性模型的收益水平，却可能平移全部候选，完全不改变首选。信号后累计收益在 XLK 降低误差，净差仍跨零。</p></div><div><h3>差异来自候选、评分还是一只股票</h3><p>SOXX 与 XSD 的单基金评分有改善，SMH 去掉主要贡献股后，相对强弱的净差翻负。分组后还要看共同日、剔除检验和分年。</p></div></div>'+call('最后核对成本和缺口。未按实际账户回放，以下数字不能当作可兑现收益。'))
 +links([jump('进入科技 ETF 总表','etf','semiconductors'),jump('查看方法和数据边界','notes')]);
}
function lagPanel(g){
 const z=rows(g,'context_lags');
 if(!z.length)return blank('当前组没有 ETF 时间滞后检验。可查看 XLK、科技主题或基金成分组。');
 return sec('ETF 背景需要多新','相同折、相同个股和同行，将指定 ETF 状态换成早 5 或 20 个交易日的已知输入，联动更新交互项。两端都可用才进入比较。正差表示使用较新的状态较好。相关性变量会和相关交互一起更新。',
 grid(z,['label|模型|name','title|滞后项|str','lag|滞后日|i','high|净差|bar','lo|区间|int','status|净差证据|flag','high_days|配对日|i','changed|改选日|i','mae|误差改善|s','mae_lo|误差区间|int','moved|改分行|i','support|同可用行|i','scored|评分行|i'],{search:true}))
 +sec('时间滞后比较的逐年结果','正向年与负向年都保留，短年份仅供观察。',deep(z.map((v,i)=>[String(i),v.arm+' · '+v.title+' · '+v.lag+'日']),i=>{
   const a=z[+i];return annual(g,'滞后',a.arm,a.field+' / '+a.lag,'',[['高成本净差','高成本净差','bar'],['误差改善','误差改善','s']])+across(g,'context_lags',a);
 }));
}
function features(g,arg){
 const a=rows(g,'factors'),have=Object.keys(db.arms).filter(v=>a.some(r=>r.arm===v));
 const menu=Object.fromEntries(have.map(v=>[v,db.arms[v]]));
 if(rows(g,'context_lags').length)menu.lag='ETF 时效';
 const k=Object.hasOwn(menu,arg)?arg:have.includes('AB34')?'AB34':have[0];
 const introHTML=intro('逐列检验 / '+title(g),'哪些信息改善了预测，哪些改变了首选','交叉比较只在同组同一决策时点进行。正误差改善表示原始输入能减小误差。净差为保留原列相对同日打乱后首选的高成本差。IC 可为负，单列反转关系不等同于模型无效。')+toolbar(menu,k);
 if(k==='lag')return introHTML+lagPanel(g);
 let z=a.filter(r=>r.arm===k).map(r=>({...r,yy:posYears(r)}));
 const context=k==='context',raw=z.filter(r=>r.mode!=='标记与值联动'&&!r.field.endsWith('_present'));
 const e=raw.filter(r=>r.mae_lo>0),better=raw.filter(r=>r.status==='净差区间全正'),worse=raw.filter(r=>r.status==='净差区间全负');
 let header=context?call('行业背景只作直接横截面相关检验。共同的 ETF 值在同日没有股票间差异。切换到 ETF 时效可看专门的日期对照。'):
 cards([['本组物理列数',String(z.length),raw.length+' 个值列，'+(z.length-raw.length)+' 个可得性标记'],
 ['误差下界为正',e.length+' 项','仅计值列，按本组校正'],['净差区间全正',better.length+' 项','含跨期和改选日要求'],['净差区间全负',worse.length+' 项','只计有充分比较的值列']]);
 let t=context?['title|含义|sub','status|证据|flag','ic|直接 IC|s3','ic_lo|IC 区间|int','ic_days|IC 日|i','observed_rows|有观测行|i','unique|不同值数|i']:
 ['title|特征|sub','status|判读|flag','ic|IC|s3','mae|误差改善|s','high|高成本净差|bar','lo|净差区间|int','changed|涉及改选日|i','high_days|净差日|i','yy|正年 / 有效年','mae_lo|误差区间|int','mae_days|误差日|i','flip|改选比例|p','normal|常规净差|s','gross|毛差|s','mode|处理|str','moved|改分行|i','scores|评分行|i','observed_rows|有标签观测|i','raw_ic|全可用IC|s3','ic_days|IC 日|i','ic_lo|IC 区间|int','field|原字段|str'];
 let explanation=k==='AB34'?'21 个值列与 13 个可得性标记。标记的 IC 只看标记，净差和误差则与其值联动置换。同一列的两行不能重复计功。':'各列的正式中文含义与原始字段同时保留。向右滚动可查看更多证据。';
 let frequency=k==='AB34'?sec('历史折内选择频率','只反映过去各折入选情况。频繁入选不代表独立选股有效。',grid(rows(g,'frequency').filter(r=>r['属于增强34']===1),['列名|列名|str','逐折入选次数|入选次数|i','逐折组合入选次数|组合入选|i','期末入选12|期末入选|i','期末行业组合|期末组合|i'])):'';
 let text=(!context&&z.every(r=>!r.high_days))?call('这一组没有可配对的首选结果，先检查同行、输入连续性和结果覆盖。',true):'';
 const lines=context?[['IC','IC','s3']]:[['高成本净差','高成本净差','bar'],['误差改善','误差改善','s'],['IC','IC','s3']];
 const slot=k==='Last8'||k.startsWith('Cum');
 const primary=sec(z[0].label,explanation,grid(z,t,{name:'逐列检验',search:true}));
 const deepHTML=sec('逐年和跨组复核'+(slot?' · 钟点分解':''),'每年按有效日统计，少于 40 日仍展示，未计入正年比例。',deep(z.map(v=>[v.field,v.title+' · '+v.field]),name=>{
 const v=z.find(x=>x.field===name);
 return (slot?grid(rows(g,'minute_factors').filter(r=>r.arm===k&&r.field===name),clockCols()):'')+annual(g,'特征',k,name,'',lines)+across(g,'factors',v);
 },k==='AB34'?'signal_realized_change':null));
 return introHTML+header+text+primary+frequency+
 note('如何读“置换未改分”和“方向未定”','原模型不变，在同日有值的股票之间沿固定顺序正反互换。只有两只股票时两次相同。未改分可能因为常数、缺失、权重为零或树没有使用该列。区间跨零表示方向未确定。相关变量可能相互替代，不能据此直接删列。')+deepHTML;
}
function modelReview(g,k){
 const f=rows(g,'common');
 if(!f.length)return blank('日常消费只做短窗与 20 日强弱的直接比较。');
 const x=pool[g];
 const z=f.filter(r=>r.reference===k);
 return cards([['可排序日',integer(x.ranking_days),'至少两只原始合格股'],['九路共同决策',integer(x.slots),'占可排序日 '+ratio(x.slots,x.ranking_days)],['共同结果日',integer(x.paired),'缺结果 '+integer(x.lost)+' 日'],['平均共同候选',fmt(x.average,1),'每个共同决策日']])+
 sec('九路同日 · 相对 '+(k==='AB8'?'8 项等权':'20 日相对强弱'),'先取九个方法均有打分的股票，再取全部首选均有结果的日期。原比较按 15 项校正。首选自身和首选超额是所选股票的毛收益。',oneTable(z,k))+
 sec('分年和五个持有起点','起点为交易日历位置除以 5 的余数，用于检查一周内不同起点的敏感度。',grid(rows(g,'periods').filter(r=>r['对照']==='AB34-'+k).map(r=>({...r,part:r['分期类别']==='years'?'年 '+r['分层']:'起点 '+r['分层']})),['part|34 列等权','日期数|结果日|i','不同日|不同日|i','高成本净差|净差|bar','毛差|毛差|s','常规净差|常规净差|s']));
}
function paired(data,name,lead,key){
 const values=data.map(x=>({...x,floor:minLimit(x,'净差下限')}));
 return sec(name,lead,grid(values,[key+'|比较|str','结果配对日|配对日|i','首选不同日|不同日|i','高成本净差|净差|bar','floor|校正下限|s','毛差|毛差|s','常规净差|常规|s','误差行数|误差行|i','误差改善|误差改善|s','候选MAE|候选 MAE|f','基准MAE|参照 MAE|f','Brier改善|Brier 改善|d','触发换股|触发换股|i','风险提示|预警|i','共同选股日|共同日|i','结果缺失日|缺失日|i','候选RankIC|IC|s3']));
}
function methods(g,arg){
 const short=g==='XLP';
 const menu=short?{rank:'短窗与强弱',inputs:'原版对照',cover:'输出覆盖'}:{nine:'九路对 8 项',strength:'九路对强弱',rank:'各算法选股',prob:'方向概率',risk:'尾部与分布',inputs:'换特征与算法',pairs:'成对与换股',cover:'输出覆盖',converge:'迭代诊断'};
 if(!isMain(g))menu.audit='五个参照复核';
 const k=Object.hasOwn(menu,arg)?arg:Object.keys(menu)[0];
 let body=intro('方法评估 / '+title(g),'模型与比较基准','九路比较固定方法共同支持。各算法选股按两路共同股票和结果日重算，覆盖不同，不能直接把两个差值相减。方向概率、分位数和误差分别按各自的量纲评价。')+toolbar(menu,k);
 if(['nine','strength'].includes(k))return body+modelReview(g,k==='nine'?'AB8':'rs20');
 if(k==='audit'){
   const x=rows(g,'robust'),s=x[0];
   if(!s)return body+blank('没有十路共同比较。');
   const f=['AB8','AB34','rs20','peer','own_ridge'];
   const t=[...new Set(x.map(r=>r.arm))].map(arm=>{
     let parts=x.filter(r=>r.arm===arm);
     let label=parts[0].label;
     let p={arm,label,flag:parts[0].flag?'原先筛出':'同步检查',n:parts.filter(r=>r.status==='区间全正').length};
     for(let ref of f)p[ref]=first(parts,{ref}).high;
     return p;
   });
   return body+call('这是看过首轮结果后的压力检验。先固定全体科技组、五个局部改善的自身收益算法和五个基准，再在同一批日期和股票上统一比较。原筛选依据使用两路共同日，因此数字会变。',true)+
     cards([['原可排序日',integer(s.possible),'含没有全部预测的日期'],['共同决策日',integer(s.slots),'覆盖 '+ratio(s.slots,s.possible)],['共同结果日',integer(s.days),'十个首选均有结果'],['不同参照',5,'每组 25 个对比']])+
     sec('五个参照下的首选股净差','各列均为同一行候选算法减列名基准的高成本差。自身岭回归提供与候选相同预测量纲的基线。过线要求区间全正并且有足够观测。',grid(t,['label|候选|name','flag|来源|str','AB8|对 8 项|s','AB34|对 34 列|s','rs20|对强弱|s','peer|对同行|s','own_ridge|对自身岭|s','n|过线数|i']))+
     sec('全部参照的区间和改选','范围只覆盖本组已确定的 25 项对比，未校正事后筛选。',grid(x,['label|方法|name','ref|参照|str','high|高成本净差|bar','lo|校正区间|int','changed|改选日|i','status|净差证据|flag','gross|毛差|s','normal|常规净差|s','first|首日','last|末日']))+
     sec('年度结果','按十路相同的可观察日汇总。',deep(x.map((r,i)=>[String(i),r.label+' 对 '+r.ref]),i=>annual(g,'共同参照',x[i].arm,x[i].ref,'',[['高成本净差','高成本净差','bar']])+across(g,'robust',x[i])));
 }
 const z=rows(g,'selections').map(r=>({...r,yy:posYears(r),cover:r.possible?r.slots/r.possible:null,which:periodName(r.channel)}));
 if(k==='rank'){
  const q=z.filter(r=>r.status==='区间全正');
  const prefix=short?'日常消费的排序参照为 20 日强弱。':isMain(g)?'排序参照为行业 34 列等权。':'排序参照为 14 项同行岭回归。原分支按既有方案运行，改用 34 列表示同类算法的扩展输入。';
  body+=sec('谁改善了首选股',prefix+'自身收益和超额收益的误差各对同单位参照。纯排序分数没有金额误差。'+(q.length?'本组有 '+q.length+' 个通过局部样本要求且区间全正的输出。':'本组没有同时满足样本要求和区间全正的输出。'),
   grid(z,['label|算法|name','which|输入|str','status|净差证据|flag','high|高成本净差|bar','lo|组内区间|int','cover|决策覆盖|p','days|配对日|i','changed|不同日|i','yy|正年 / 有效年','mae_gain|误差改善|s','mae_lo|误差区间|int','mae|MAE|f','mae_reference|误差参照|str','mae_rows|误差行|i','ic|RankIC|s3','ic_days|IC 日|i','gross|毛差|s','normal|常规净差|s','first_excess|首选超额|s','first_excess_days|超额日|i','base_excess|参照超额|s','own|首选自身|s','scored|评分行|i','eligible|合格行|i','paired_rows|共同评分行|i','slots|共同日|i','first|首日','last|末日','unit|单位|str','branch|分支|str','reference|排序参照|str','arm|代码|str'],{search:true}));
  return body+sec('各算法的分年净差与跨组表现','与上表相同输入分支、相同参照。',deep(z.map((r,j)=>[String(j),r.which+' · '+r.label+' · '+r.arm]),v=>annual(g,'选股',z[v].arm,'',z[v].channel,[['高成本净差','高成本净差','bar']])+across(g,'selections',z[v]),String(Math.max(0,z.findIndex(r=>r.status==='区间全正')))));
 }
 if(k==='prob'){
  let q=rows(g,'probabilities').map(r=>({...r,which:periodName(r.channel),yy:posYears(r)}));
  body+=sec('三分类概率','Brier 改善为参照损失减候选损失，越高越好。Brier、对数损失和分箱误差越低越好。比较列区分对历史频率、对校准前和对等权融合。',grid(q,['label|算法|name','which|输入|str','reference|参照|str','brier_gain|Brier 改善|d','lo|区间|prob','status|证据|flag','days|配对日|i','rows|共同行|i','brier|Brier|q','hit|命中率|p','logloss|对数损失|q','calibration|分箱误差|q','yy|正年 / 有效年','arm|方法|str'],{search:true}));
  return body+sec('分年和跨组概率改善','只比较相同参照。',deep(q.map((r,j)=>[String(j),r.which+' · '+r.arm+' 对 '+r.reference]),v=>{
   const r=q[v],key=['prior','medical_prior'].includes(r.reference)?r.arm:r.arm+'-'+r.reference;
   return annual(g,'概率',key,'',r.channel,[['Brier改善','Brier 改善','d']])+across(g,'probabilities',r);
  },String(Math.max(0,q.findIndex(r=>r.reference==='logistic')))));
 }
 if(k==='risk'){
  const cases=rows(g,'diagnostics').map(x=>({...x,which:periodName(x.channel)}));
  const group=(key,title,hint,cols)=>sec(title,hint,grid(cases.filter(v=>v.kind===key),['arm|方法|str','which|输入|str','rows|样本|i','days|日期|i',...cols]));
  return body+group('tail','尾部概率','按相同事件比较。频率、低于负 10 基点、模型尾部阈值对应不同事件，不能混排。',['brier|Brier|q','gain|改善|d','ece|分箱误差|q','pred|预测均值|p','obs|实际均值|p','logloss|对数损失|q'])+
   group('quantile','分位数','分位损失越低越好，实际落在分位点以下的比例应接近目标。',['q|目标|p','pinball|分位损失|f','cover|实际覆盖|p'])+
   group('intervals','中央 80% 区间','比较实际覆盖、宽度和上下交叉次数。',['cover|实际覆盖|p','width|宽度|f','cross|交叉数|i'])+
   group('dispersion','预测分布和波动','CRPS 衡量分布与实际结果的差异，越低越好。改善为对照分数减候选分数。',['crps|CRPS|f','crps_gain|改善|s','coverage80|八成覆盖|p'])+
   group('comparisons','误差对照','方法列中前者对后者的配对误差改善。',['err|误差改善|s'])+
   group('fallback','模型回退与触发','这些列记录模型运行状态，不代表收益。',['mean|均值|q','nz|非零数|i','trig|触发数|i']);
 }
 if(k==='inputs'){
  const b=rows(g,'three');const exp=rows(g,'expanded');
  return body+(b.length?sec('旧版 32 项量价特征','H8、H32、H34 是同算法、三路共同股票的直方图提升树。结果日要求三版首选均可观察。原区间按区块长度分别列出。',grid(b,['比较|比较|str','三版结果日|结果日|i','不同首选日|不同日|i','高成本净差|高成本净差|bar','常规净差|常规|s','毛差|毛差|s','下限5|5日下限|s','上限5|5日上限|s','下限20|20日下限|s','上限20|20日上限|s','下限40|40日下限|s','上限40|40日上限|s','误差共同行|共同行|i','候选MAE|候选 MAE|f','基准MAE|基准 MAE|f'])):'')+
  paired(rows(g,'daily'),'原始配对','对照含跨行业、仅换输入、仅换算法、同行模型和原区间。H 为直方图树。只换行业特征看 F 对 L 或 J 对 M，只换算法看 M 对 L 或 J 对 F。','候选减基准')+
  (exp.length?paired(exp,'同一算法换用 34 列','相同算法使用 34 列，与原细分输入直接配对。纯概率和只报误差的行不填首选收益。','方法'):'');
 }
 if(k==='pairs'){
   const x=rows(g,'pairs');
   return body+['models','full'].map(a=>{
     let v=x.filter(z=>z['特征组']===a);return v.length?paired(v,periodName(a)+' · 预设比较与换股','换股仅评估当天指定候选和固定规则，保持没有换股的日子。','方法'):'';
   }).join('');
 }
 if(k==='converge'){
  return body+sec('迭代上限复核','保留原来预测，仅对命中迭代上限的历史拟合复查。MLP 的上限提高至 400 次，逻辑回归提高至 2,000 次。',grid(rows(g,'limits'),['方法|算法|str','原拟合数|拟合数|i','重训数|重试|i','新上限|上限|i','实际最大步数|最大步数|i','再次触顶数|再次触顶|i','更新预测行|变化行|i']))+
   sec('继续优化带来的变化','MLP 的误差与选股，逻辑回归的三分类概率。正向数值为增加迭代后的改善。',grid(rows(g,'retry'),['误差行数|误差行|i','基准MAE|原 MAE|f','候选MAE|新 MAE|f','误差改善|改善|s','结果配对日|配对日|i','高成本净差|净差|s','首选不同日|改选日|i','分类行数|分类行|i','原Brier|原 Brier|q','新Brier|新 Brier|q','Brier改善|改善|d']));
 }
 return body+sec('每种输出及可用性','包含各概率分量、辅助分数和风险触发。没有收益量纲的项不计算收益误差。',grid(rows(g,'outputs'),['arm|原输出|str','unit|量纲|str','channel|分支|str','eligible|合格行|i','scored|评分行|i','shadow|补证另列|i','rows|标签行|i','days|标签日|i','mae|MAE|f','rmse|RMSE|f','bias|偏差|s','first|起始','last|末日'],{search:true}))+
   sec('训练诊断','风险标记和无支持的输出均保留。',grid(rows(g,'audit').map(r=>({...r,warn:Object.values(dataJSON(r['告警'])).reduce((a,b)=>a+(+b||0),0)})),['分支|训练分支|str','估计器数|估计器|i','期末支持|期末支持|i','warn|有记录告警次数|i']));
}
"""
PAGE=MAIN+funds.DETAIL
