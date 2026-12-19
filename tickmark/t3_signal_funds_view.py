"""Technology look-through, review-time comparisons and evidence boundary."""
DETAIL=r"""
function explainETF(g,r){
 if(!r.paired){
  if(!r.ranking_days)return '该组至少两只合格股票的日期为零。缺少同行比较条件，不能将空白当作失败或零收益。';
  return '历史上有多股日，但没有九种方法全部可比较的首选结果。下方仍保留能成立的局部比较。';
 }
 const net=r.gain,rs=r.vsrs;
 const body=title(g)+'中，8 项相对 20 日强弱为 '+num(r.strength)+' 个基点。改用 34 列的增量为 '+num(net)+'，合计相对强弱为 '+num(rs)+' 个基点。';
 let rate=finite(r.after)&&finite(rs)?'去掉首位贡献股 '+r.top+' 后，相对强弱为 '+num(r.after)+'。':'去股后缺少可比首选。';
 if(finite(r.after)&&rs*r.after<0)rate+='方向翻转，对单股依赖较强。';
 if(rs*net<0)rate+='换参照会改变方向。';
 if(r.slots&&r.size/r.slots>=.75)rate+='至少四分之三的共同日只有两只候选。';
 return body+rate;
}
function readLayers(g,r){
 const layers=rows(g,'steps'),base=first(layers,{'对照':'peer-local'});
 if(!base['共同结果日'])return '';
 const mid=first(layers,{'对照':'fund-local'})['高成本净差'];
 const end=first(layers,{'对照':'peer-fund'})['高成本净差'];
 if(!finite(mid)||!finite(end))return '';
 let hint='本组在 '+integer(base['共同结果日'])+' 个结果日上，加入主题变量的净差为 '+num(mid)+'，在此基础上加入其他同行的净差为 '+num(end)+'。';
 if(finite(r.cut)&&base['NVDA可选日'])hint+='14 对 5 项的净差为 '+num(r.peer)+'。去掉 NVDA 后为 '+num(r.cut)+'，重排后有 '+integer(base['剔除后结果日'])+' 个结果日。';
 if(base['共同结果日']<120)hint+='配对日低于 120 日，样本不足。';
 return call(hint);
}
const reasons={available:'可用',missing_bar:'缺 K 线',discontinuous_stock:'个股历史不连续',fund_context_unavailable:'主题背景缺失',insufficient_peers:'同行不足',missing_20_sessions:'缺足 20 日',unavailable:'不可用'};
const dataJSON=x=>{if(!x)return {};try{return JSON.parse(x)}catch{return {}}};
function etf(g,arg){
 const theme=db.groups[g].parent,r=pool[g],z=rows(g,'coverage')[0],q=rows(g,'positions').map(x=>({...x,symbol:x.ticker||x.asset,share:r.paired?x.realized34/r.paired:null})).sort((a,b)=>(b.realized34||0)-(a.realized34||0));
 const peers=ids.filter(x=>db.groups[x.id].parent===theme);
 const focus=Object.fromEntries(peers.map(x=>[x.id,x.id===theme?'主题并集':x.label]));
 const linksTo=Object.entries(focus).map(([k,name])=>jump(name,'etf',k,'',k===g?'on':''));
 const s=rows(g,'steps').map(r=>({...r,what:({'peer-local':'14 对 5','peer-fund':'14 对 10','fund-local':'10 对 5'})[r['对照']],floor:minLimit(r)}));
 const level=rows(g,'anchor')[0],primary=rows(g,'removal').find(x=>x['比较强弱的输入']==='AB34')||{};
 const m=rows(g,'common');
 const stake=peers.filter(a=>a.id!==theme).map(v=>{
    const val=k=>first(rows(v.id,'levels'),{'比较':k})['高成本净差'];
    const e=first(rows(v.id,'effects'),{'拆分项':'scores'});
    return {...v,day:e['结果日'],un:val('union'),c:val('restricted'),n:val('fund'),bottom:minLimit(e)};
 });
 const effects=rows(g,'effects').map(t=>({...t,type:{scores:'更换评分',slate:'限定股票',total:'合计'}[t['拆分项']],cl:minLimit(t)}));
 const reasonList=Object.entries(dataJSON(z['候选原因'])).map(([k,v])=>({label:reasons[k]||k,n:v,ratio:z['评分候选']?v/z['评分候选']:null}));
 const fallback=(!r.paired||finite(r.after)&&r.vsrs*r.after<0);
 const all=[{name:'九个主题与所有基金组',key:'all'},{name:'仅看主题',key:'theme'},{name:'仅看基金',key:'fund'}];
 const showSet=arg==='fund'?funds:arg==='theme'?unions:names.filter(k=>!isMain(k));
 const support=rows(g,'supplement').map(v=>({...v,name:v['代码']||v['证券标识']}));
 const head=intro('科技 ETF / '+db.themes[theme],title(g)+'  ·  选股归因','历史公开持仓与当时 13F 股票池、科技归属和行情资格的交集。基金组使用同一主题锚。以下研究成分内的股票排序，不能用来比较基金收益或推断当前持仓。')+
 '<div class="filters">'+unions.map(v=>jump(db.themes[v],'etf',v,'',theme===v?'on':'')).join('')+'</div><div class="filters">'+linksTo.join('')+'</div>';
 const quick=cards([['主题收益锚',r.anchor,'历史合格股 '+integer(r.assets)+' 只'],['共同结果日',integer(r.paired),integer(r.slots)+' 个决策日，缺 '+integer(r.lost)+' 日'],['34 对 8 项',num(r.gain),'组内校正下限 '+num(r.floor),sign(r.gain)],['34 对 20 日强弱',num(r.vsrs),'去首位贡献股后 '+num(r.after),sign(r.vsrs)]]);
 const timeline=sec('覆盖与缺口','原始候选期 '+(z['起始']||'—')+' 至 '+(z['末日']||'—')+'。候选证券个数是全期至少一次合格的数量。共同决策起止按九种方法都有预测计算。',cards([
 ['候选股票日',integer(r.eligible),'其中有相对标签 '+integer(r.available)+' 行'],
 ['可排序日',integer(r.ranking_days),'单股日 '+integer(r.singles)],
 ['九路可决策比例',ratio(r.slots,r.ranking_days),(r.first||'—')+' 至 '+(r.last||'—')],
 ['日均共同候选',fmt(r.average,1),'其中恰好两股 '+integer(r.size)+' 日']])+
 (reasonList.length?grid(reasonList,['label|特征或行情状态|str','n|股票日|i','ratio|占评分候选|p']):'')+
 (support.length?'<p>补证只隔离评估。下列证券在证据不足期没有加入主训练或上表贡献。</p>'+grid(support,['name|补证股票|str','证券标识|标识|str','识别行|识别行|i','具备评分资格|可评分|i','特征齐全|输入齐全|i','有预测|有预测|i','有预测及标签|有预测与标签|i']):''));
 return head+quick+call(explainETF(g,r),fallback)+links([jump('本组 34 列','features',g,'AB34'),jump('本组同行 14 项','features',g,'peer'),jump('各算法与方向','methods',g,'rank'),jump('五个参照复核','methods',g,'audit'),jump('本组分钟复核','clock',g),jump('ETF 在 XLK 中的作用','features','XLK','lag')])+
 sec('同一主题的股票池','下列数字按各自九路样本计算。每一行可以点击。最后两列对比 14 与 5 项共同样本、累计分钟修正与同钟点 34 列，使用各自配对日。',grid(peers,['label|组别|cname','assets|证券|i','paired|结果日|i','gain|34 对 8|bar','floor|校正下限|s','strength|8 对强弱|s','vsrs|34 对强弱|s','top|主要贡献股','after|去股后|s','h34|直方树 34 对 32|s','peer|14 对 5|s','minute|分钟修正|s']))+
 sec('首选提升来自哪里','在同时具有足够候选的日期，先用并集模型选股，再以相同评分限制到交集，最后改用单基金评分。三层分别计算 34 对 8 的高成本净差。取六个首选均有结果的日期，和上表的样本不同。',grid(stake,['label|基金|cname','day|归因日|i','un|并集模型|s','c|限制股票|s','n|基金模型|s','slate|候选变化|s','score|评分变化|bar','bottom|评分下限|s','total|合计变化|s'])+
 (effects.length?grid(effects,['type|拆分项|str','结果日|结果日|i','净差|净差|bar','cl|跨区块下限|s','并集行|并集行|i','交集行|交集行|i','结果首日|首日','结果末日|末日']):'')+
 (rows(g,'effectyear').length?grid(rows(g,'effectyear').map(t=>({...t,part:{scores:'更换评分',slate:'限定股票',total:'合计'}[t['拆分项']]})),['part|归因项目|str','年|年份','结果日|结果日|i','净差|净差|bar']):''))+
 sec('逐股首选和毛贡献','按九路共同结果日折算，正负贡献相加等于组内毛差。候选与参照选中同一股票时毛贡献为零，成本变化另计。改选可能带来正贡献，也可能因避开下跌而贡献。股票代码取末次合格日，未核对的保留证券标识。',
 grid(q,['symbol|股票|str','shared|共同候选日|i','realized34|34 首选|i','realized8|8 首选|i','realizedRS|强弱首选|i','share|34 集中度|p','gross8|对 8 毛贡献|bar','grossRS|对强弱毛贡献|bar','picks34|34 全部首选|i','eligible|合格日|i','first|首次合格','last|末次合格','asset|证券标识|str'])+
 call('对 8 项的首选毛差 '+num(r.gross)+'，常规净差 '+num(r.normal)+'，高成本净差 '+num(r.gain)+'。去股检查的参照是 20 日强弱，去股后有 '+integer(primary['剔除后结果日'])+' 个结果日。'))+
 sec('稳定性检查','逐年及五个起点都保持原模型。贡献最大股根据历史实现值事后识别，剔除后只重排，不做重训。',grid(rows(g,'removal'),['比较强弱的输入|对强弱|str','结果日|结果日|i','高成本净差|净差|s','贡献最大证券|证券标识|str','剔除后结果日|剔除后日|i','剔除后净差|去股后|s','逐年剔除最小净差|逐年剔除最小|s','逐年剔除最大净差|逐年剔除最大|s'])+
 grid(rows(g,'periods').filter(v=>v['日期数']&&v['对照']!=='AB8-rs20').map(v=>({...v,period:(v['分期类别']==='years'?'年度 ':'起点 ')+v['分层']})),['period|时期|str','对照|比较|str','日期数|结果日|i','不同日|改选日|i','高成本净差|净差|bar','毛差|毛差|s','常规净差|常规净差|s']))+
 sec('个股、基金和其他同行各多提供多少','5 项看个股。10 项加入基金强弱、交互和持有基金数。14 项再加入剔除本股的同行状态。三路均为岭回归。去 NVDA 为单独的候选压力检验，和按贡献去股不同。',grid(s,['what|岭回归输入|str','共同结果日|结果日|i','首选不同日|首选不同日|i','高成本净差|净差|bar','floor|校正下限|s','毛差|毛差|s','常规净差|常规|s','NVDA可选日|NVDA 可选日|i','剔除后结果日|去股后日|i','剔除后高成本净差|去 NVDA 净差|s'])+readLayers(g,r)+
 (level?.['样本']?call('14 项首选的毛超额分解，共 '+integer(level['样本'])+' 日。个股相对主题 '+num(level['个股减主题'])+'，主题相对 XLK '+num(level['主题减XLK'])+'，个股合计相对 XLK '+num(level['个股减XLK'])+'。'):'')+
 links([jump('看更新主题数据的贡献','features',g,'lag'),jump('看算法输入切换','methods',g,'inputs')]))+
 sec('个股算法在本组的同样本比较','相对 8 项等权，九种评分均有值并且所有首选均有结果。',oneTable(m))+timeline+
 sec('横向对照全部科技组','点击分组名称切换。空白代表缺少可比结果，不能按零计算。',toolbar(Object.fromEntries(all.map(v=>[v.key,v.name])),['theme','fund'].includes(arg)?arg:'all')+
 grid(showSet.map(n=>pool[n]),['label|组别|cname','parent|主题|str','anchor|锚','ranking_days|可排序|i','paired|共同结果|i','gain|34 对 8|bar','strength|8 对强弱|s','vsrs|34 对强弱|s','top|主要贡献股','after|剔除后|s','h34|直方树 34 对 32|s','peer|14 对 5|s','cut|去 NVDA 后 14 对 5|s','minute|分钟修正|s','minute_days|分钟日|i'],{search:true,name:'ETF 组'}));
}
function clock(g,arg){
 const reviews=rows(g,'minutes').map(r=>({...r,bot:minLimit(r)})),slot=rows(g,'clock'),coverage=rows(g,'bars');
 const arms=rows(g,'factors').filter(r=>r.kind==='盘中');
 const lead=first(reviews,{'比较及指标':'Cum34-AB34/top'}),mae=first(reviews,{'比较及指标':'Cum34-AB34/mae'});
 const last=first(reviews,{'比较及指标':'Cum8-Last8/top'});
 const body=intro('分钟复核 / '+title(g),'盘中数据改变了哪些选择','纽约时间 10:00 至 15:30，每 30 分钟复核。只读时点前已经结束的分钟，执行价格仅构造结果。先按时点汇总到交易日，不把一日内多次复核当成独立样本。')+
 (g==='XLP'?call('日常消费为短窗版本，只报告同一时点的基础预测对照。没有拟合分钟修正树。'):
 cards([['累计修正对 34 列',num(lead['平均改善']),'原校正下限 '+num(lead.bot),sign(lead['平均改善'])],
 ['共同结果日',integer(lead['共同日']),integer(lead['有效日及时点'])+' 个日及时点'],
 ['累计修正误差改善',num(mae['平均改善']),'正值为误差变小',sign(mae['平均改善'])],
 ['累计对前一分钟',num(last['平均改善']),'固定 8 项基线的净差',sign(last['平均改善'])]]))+
 (pool[g].anchor==='IGV'?call('软件主题基准 IGV 缺少 2025 年 12 月补充分钟档。本页仅基于已存在且合格的分钟记录。',true):'');
 const titleMap={Cum34:'34 列加累计分钟',Cum8:'8 项加累计分钟',Last8:'8 项加上分钟量'};
 const group=Object.hasOwn(titleMap,arg)?arg:'Cum34',sel=arms.filter(r=>r.arm===group);
 const order=['Cum34-AB34','Cum8-Last8','Peer14-AB34','Short-native'];
 const items=slot.filter(a=>order.includes(a['比较']));
 const desc={'Cum34-AB34':'累计修正对 34 列','Cum8-Last8':'累计对上分钟','Peer14-AB34':'同行对 34 列','Short-native':'短窗对原版'};
 const extra=arms.length?sec('逐项检验分钟特征','检验修正树内的单独特征。保留该特征相对在同一时点打乱，净差为正说明原列对当折首选有帮助。首选会随其他输入变化，单列净差不能相加。',toolbar(titleMap,group)+
 grid(sel,['title|分钟输入|sub','status|证据|flag','mae|误差改善|s','high|净差|bar','lo|净差区间|int','changed|涉及改选日|i','flip|改选比例|p','ic|目标 IC|s3','residual_ic|残差 IC|s3','mae_lo|误差区间|int'])+
 links([jump('看每列的 12 个时点和逐年结果','features',g,group)])):'';
 const chart=order.map(k=>{
  const v=items.filter(r=>r['比较']===k);
  return v.length?sec('钟点分解 · '+desc[k],'单时点为描述性结果，未按挑选最佳时点作额外校正。完整分钟列限定覆盖完整的可比样本。',grid(v,['纽约时间|时间|str','结果配对日|配对日|i','高成本净差|高成本净差|bar','毛差|毛差|s','首选不同日|改选日|i','误差行数|误差行|i','误差改善|误差改善|s','完整分钟误差改善|完整分钟误差改善|s','完整分钟样本|完整样本|i'])):'';
 }).join('');
 return body+extra+sec('所有日内对照','top 表示选股净差，mae 为误差改善，dense_mae 要求完整分钟。原比较只对预先指定的部分结果给出下限。',grid(reviews,['比较及指标|对照|str','共同日|共同日|i','平均改善|平均改善|bar','bot|最低下限|s','下限5|5 日|s','下限20|20 日|s','下限40|40 日|s','有效日及时点|有效日及时点|i','同比较组数|比较数|i']))+chart+
 sec('完整度与行情滞后','部分交易日提前收市。汇总日数与时点累积行数不可替代。',grid(coverage,['纽约时间|时间|str','初始候选|初始候选|i','事前排除|事前排除|i','向前候选|向前候选|i','有标签|有标签|i','有分钟|有分钟|i','有分钟及标签|分钟及标签|i','完整分钟及标签|完整分钟及标签|i','最近成交滞后至多一分钟|滞后至多 1 分钟|i']))+routeLinks(g);
}
function notes(){
 const r=db.replay;
 return intro('范围与方法','这些结果能说明什么','T3 是个股比较。它检验某种输入、评分和候选池在原有开发数据中的表现。没有进行订单回放、账户税后比较或实盘验证。')+
 sec('1　时间和信息边界','数据跨度是最长决策日历。各行业、主题、算法和钟点根据合格样本独立起算。', '<p>2013 年 8 月 16 日至 2025 年 12 月 23 日。日频在收盘信息可用后决策，次日开盘至第 5 个交易日收盘。折起点通常间隔 20 个交易日，单独模型服从原训练窗口。只有此前已成熟标签用于拟合、筛选和校准。主题 8、32、34 列取连续前一交易日的行业特征。完整 K 线采用市场信息时间代理。持仓、公司行动和标签保留历史时点核对。未用 2026 年行情或目标，也未接入 MOOMOO。</p><p>2025 年 12 月 IGV 补充分钟档仍有缺口。早期登记 311 曾出现两项 ASML 截止后公告日期，未用作研究可得证据。所有窗口均已暴露，不称作独立留出。</p>')+
 sec('2　共同样本和收益','九路比较要求所有方法都能给证券打分。各算法对照只要求双方有分。先定候选，按原规则破除并列，不能用已知收益改选。各自按原日历核对换股成本之后，才取所需首选结果齐全的日期。','<p>'+scoreHints+' 只在该策略 5 个交易日前也有首选时比较换股。共同候选覆盖率按决策日除以可排序日。首选净差是相对参照的配对平均差，不是每笔绝对收益。样本重叠，不能年化、跨组相加或当作独立重复。</p>')+
 sec('3　特征、算法和概率','横截面 IC 为按日排名的 Spearman 相关，同分取中秩。常数日和不可比较日不计。正反两次同日互换取平均。误差改善为参照减候选，净差为候选减参照。','<p>34 列中有 21 个值与 13 个标记。标记与数值成对置换，原始量仅在能观察到的行中置换。标记和数值不能重复计作独立发现。ETF 时效保持其余输入不变，延后指定信号和相应交互，只在两端都可用时比较。选择同日不变说明该项未改变首选，不能推断完全没有预测价值。</p><p>方向概率按三类 Brier 和校准评价，同一事件下比较尾部风险。原始分类分数不当作概率。分位损失和 CRPS 越低越好。模型误差、方向和首选收益不互相替代。</p>')+
 sec('4　区间与判读','原九路比较沿用一侧校正下限。新增检验在同组、同输入分支和同指标内对算法或逐列进行校正。同步按 5、20、40 个交易日区块重抽样，各 2,000 次，取双侧 95% 区间外包络。','<p>净差描述要求至少 120 个配对日、至少两个有效年各含 40 日，并有至少 30 个改选日。列置换按任一方向改选日计，算法对照按配对日内的首选不同日计。区间跨零表示方向未定。多比较时尾部分位数受有限次重抽样影响，未校正跨行业、分组及历次探索，不能由局部正值直接决定上线。</p>')+
 sec('5　复现和限制','保留全部原始预测，只在未存档逐折权重时复现原设定。科技背景复现 '+integer(r.technology)+' 次，分钟修正树复现 '+integer(r.minute)+' 次，累计核对的最大差为 '+r.gap.toExponential(3)+'。所有数据直接嵌入，本地打开即可筛选。',call('覆盖不足、缺数据、未改选与证据不明确是四种不同情况。没有独立测试与真实账户证据，当前无建议使用金额。',true))+
 links([jump('回到总览','home'),jump('查看半导体','etf','semiconductors')]);
}
"""
