"""Human-facing T4 time and memory review. No market observations, predictions or performance outcomes."""
from contextlib import closing
from datetime import datetime,timezone,timedelta
import json,os,sqlite3,tempfile
from tools import t4_v3_eta as eta,t4_v3_progress as progress
from tickmark import storage,t4_v3 as v,t4_wide as w

MIB=2**20
PHASE=dict(legacy='旧版十股对照',intraday='日内决策',context='上下文',paired='配对成本',denseforest='密集森林',
    forest='间隔森林',densesequence='密集序列',densepairedseq='密集配对序列',sequence='间隔序列',
    pairedseq='间隔配对序列',smooth='平滑模型',window='窗口决策',backward='逐分钟倒推',pilot15='15 分钟试验',
    candidates='候选模型',terminal='终态拟合',individual='按单股拟合',conditional='按股数条件建模',released='分批执行',preapproval='交易前成本')
DETAIL={1:'买卖复用日内输入',2:'多股数共同计算',3:'分批成交证据',4:'训练矩阵构造',5:'投影并行度',
    6:'复用数值分箱',7:'向量化森林分区',8:'小型对称矩阵分解',9:'样条预测',10:'倒推继续等待的标签',
    11:'仅算请求时点的标签',12:'多股数复用前 20 日容量',13:'按日合并加权矩阵',14:'广播日频和分钟分数',17:'复用滚动窗口统计量',18:'直接找首次触发时点',
    19:'分箱复用',20:'条件拟合数据遍历',21:'带权分位数',22:'数值直方图',23:'森林行分组',
    24:'加权树',25:'倒推样条剪枝',26:'森林根节点与分裂特征',27:'二阶矩阵分解',28:'日内直方图共用列',
    30:'根节点行序复用',31:'子单证据',32:'成交路径',33:'缓存子单股数与日期',34:'按证券日复用交叉积',35:'流式查找停止时点',
    36:'分批执行流程',41:'共用固定子单成交路径',42:'按证券日合并 40 组输入',43:'共用同一历史样本的矩阵',44:'分块计算成本曲面',45:'直接选取残差上分位数',
    46:'交易前估计流程',51:'成交指标',52:'配对统计',53:'抽样权重',54:'同步抽样',55:'预测误差汇总',
    56:'逐笔验收输入',57:'最差 5% 成本',58:'多重比较校正',59:'重复时点合并',60:'按交易日汇总',
    61:'时序卷积',62:'连续样本、完整标签',63:'复用同批次的 30 分钟张量',64:'推理时只算六个卷积位置',65:'减少空闲线程等待',66:'复用 AdamW 状态',71:'首个容量时点',72:'无损通用压缩',73:'相同成本值归并',74:'成交时点索引',75:'仅构建容量时点',81:'零目标与纯截距模型',82:'按时点复用逆矩阵',83:'合并二阶残差与旋转',
    91:'复用左子树统计量',92:'按字节解码树分裂位图',101:'复用两项混合预测的输入分数',102:'每折复用计算库列表',103:'八行并行计算直方图树预测',
    84:'单块矩阵分解与求逆',85:'按组计算剪枝比较矩阵',93:'四列共用梯度读取',94:'子节点的四列梯度读取',95:'64 位分区掩码',96:'合并树分区的内部边界检查',97:'复用首轮融合预测',98:'32 棵极端随机树按层整理',99:'按实际有效行生成树分区掩码',
    104:'合并完整推理批次',105:'重叠分钟通道复用',106:'只计算最后时点依赖的卷积位置',107:'共用候选模型的标准化输入',67:'仅回传有效卷积位置的梯度',69:'时序训练线程等待 12 毫秒',70:'密集配对序列等待 4 毫秒',111:'按三次递推式直接生成样条基函数',
    86:'合并倒推子集评分',87:'逐对投影与二阶分解',88:'合并候选对旋转与增益',89:'四列并行计算预测基函数',90:'严格界限内简化剪枝比较',112:'平滑模型复用已校验输入',113:'首阶段复用对照模型与标准化参数',114:'四列并行计算三次样条',115:'相同中心与尺度复用标准化结果',116:'四个目标同尺度时原地标准化',117:'完整特征批次省略重复行拷贝',118:'平滑模型复用三次样条矩阵',119:'按尺度分组并在末组复用投影内存',121:'窗口模型复用对称分解',122:'窗口模型复用连续矩阵块',123:'窗口模型批量剪枝',124:'窗口模型合并候选对投影',125:'窗口模型复用候选增益计算',126:'窗口模型按列计算预测基函数',127:'窗口训练复用矩阵空间',131:'配对模型分组剪枝',
    132:'配对模型一次展开样条矩阵',133:'配对模型直接计算选中列',135:'配对模型共用相同样条预测',141:'直接构建 14 列日内预测输入',142:'两种日内模型共用历史分箱',143:'分块计算日内模型的树预测',144:'按 16 个数值并行映射日内分箱',145:'日内分裂按原序复用子节点直方图内核',146:'普通森林并行映射数值分箱',147:'在首次拟合时绑定子节点加速',151:'分块计算上下文模型树预测'}
SQL=""" from attempts a join designs d on a.design_id=d.id where json_extract(d.spec,'$.protocol.target')='T4'
      and json_extract(d.spec,'$.protocol.cutoff_exclusive')='2026-01-01' """
def fmt(seconds):
    s=int(round(seconds))
    return (str(s//3600)+' 时 ' if s>=3600 else '')+str(s//60%60)+' 分 '+str(s%60)+' 秒' if s>=60 else f'{seconds:.2f} 秒'
def pct(x,y):
    if not x:return '—'
    return f'{100*(y/x-1):+.1f}%'
def mem(x):
    return '—' if not x else f'{x/MIB:,.0f}'

def matched(db,verified=None):
    lookup={}
    prior=eta.reference(db,SQL,lookup)
    marks=[]
    query="""select a.id,d.id,json_extract(a.result,'$.label'),json_extract(a.result,'$.phase'),
       json_extract(a.result,'$.fits'),json_extract(a.result,'$.rows'),json_extract(a.result,'$.origins'),
       round((julianday(a.ended)-julianday(a.started))*86400,2),json_extract(a.result,'$.resources.job_peak_commit_bytes')"""+SQL+"""
       and json_extract(d.spec,'$.protocol.design')=? and a.status='completed'
       and json_extract(d.spec,'$.protocol.stage')='V3 compatibility forward training'
       and json_extract(a.result,'$.complete')=1 and json_extract(a.result,'$.new_fits')=json_extract(a.result,'$.fits')
       and json_extract(a.result,'$.new_fits')>0 order by a.id"""
    for trial,design,label,k,fits,n,origins,duration,memory in db.execute(query,(v.NAME,)):
        if not label or not k or duration<=0:continue
        alias=eta.reference_name(label)
        x=prior[k].get((alias,n))
        if not x or x[2:]!=(fits,origins) or not x[1]:continue
        if db.execute('select count(*) from attempts where design_id=? and id<?',(design,trial)).fetchone()[0]:
            continue
        proof=v.path('training','models',label,k,'complete.json')
        if not proof.is_file():continue
        meta=storage.read(proof)
        if (meta['design'],meta['cutoff'],meta['rows'],meta['fits'],meta['origins'])!=(design,w.END,n,fits,origins):
            raise ValueError('Changed timing source')
        if verified is not None:
            verified[design]=(trial,label,k,origins)
        old,m0=lookup[k,alias,n]
        marks.append((label,k,n,fits,origins,x[1],duration,m0,memory,old,trial))
    return marks

def interrupted(db):
    # A successful restart receipt has only its own wall clock. Count all sealed
    # origins exactly once without counting the downtime or any abandoned work.
    prior=eta.reference(db,SQL)
    query="""select a.id,d.id,json_extract(a.result,'$.label'),json_extract(a.result,'$.phase'),
        json_extract(a.result,'$.rows'),json_extract(a.result,'$.fits'),json_extract(a.result,'$.origins')"""+SQL+"""
        and a.status='completed' and json_extract(d.spec,'$.protocol.design')=?
        and json_extract(d.spec,'$.protocol.stage')='V3 compatibility forward training'
        and json_extract(a.result,'$.complete')=1 and json_extract(a.result,'$.new_fits')>0
        and json_extract(a.result,'$.new_fits')<json_extract(a.result,'$.fits') order by a.id"""
    for trial,key,label,k,n,fits,origins in list(db.execute(query,(v.NAME,))):
        alias=eta.reference_name(label)
        old=prior[k].get((alias,n))
        if not old or old[2:]!=(fits,origins):continue
        root=v.path('training','models',label,k)
        complete=storage.read(root/'complete.json')
        if (complete['cutoff'],complete['design'],complete['label'],complete['group'])!=(w.END,key,label,k):
            raise ValueError('Changed restart release')
        with closing(sqlite3.connect((root/'fits.db').as_uri()+'?mode=ro',uri=True)) as c:
            row=c.execute("""select count(*),min(i),max(i),sum(json_extract(item,'$.fits')),
                sum(json_extract(item,'$.forward')),count(json_extract(item,'$.seconds')),
                sum(json_extract(item,'$.seconds')) from fit where json_extract(item,'$.key')=?
                and json_extract(item,'$.label')=?""",(key,label)).fetchone()
        if row[:6]!=(origins,0,origins-1,fits,n,origins) or not row[6]:
            raise ValueError('Incomplete origin clocks')
        yield trial,label,k,n,fits,origins,old[1],row[6]

def measurements(db):
    base=v.path('training','perf')
    results=[]
    current={}
    retired=dict(db.execute("""select json_extract(a.result,'$.removed_approval'),a.id """+SQL+"""
        and a.status='completed' and json_extract(d.spec,'$.protocol.design')=?
        and json_extract(d.spec,'$.protocol.stage')='Retire incremental optimization after independent wall-time checks'
        order by a.id""",(v.NAME,)))
    for p in base.glob('verdict-*.json'):
        ptr=storage.read(p)
        current[int(p.stem.split('-')[-1])]=ptr['attempt']
    for p in sorted(base.glob('*.json')):
        prefix=p.stem.partition('-')[0]
        if prefix not in ('decision','kernel','extension','projection') and not prefix.isdigit():continue
        obj=storage.read(p)
        r=obj.get('result',obj)
        if not r or 'accepted' not in r or 'attempt' not in r:continue
        if not db.execute('select 1'+SQL+""" and a.id=? and a.status='completed'
                   and json_extract(d.spec,'$.protocol.design')=?""",(r['attempt'],v.NAME)).fetchone():
            continue
        if prefix=='decision':
            a,b=r['before'],r['after']
            i=r['method']
            duration=[a['elapsed'],b['elapsed']]
            memory=[a['peak'],b['peak']]
            cpu=[a['cpu'],b['cpu']]
            name=PHASE[r['phase']]+'整折'
        else:
            i=r.get('number',r.get('round',r.get('k')))
            duration=r.get('seconds',r.get('elapsed'))
            memory=r.get('peak')
            cpu=r.get('cpu')
            name='输入准备' if prefix.isdigit() else '单项'
        if not i or not duration or len(duration)!=2 or not memory:continue
        label='通过' if r['accepted'] else '未采用'
        if prefix=='decision' and r['attempt'] in retired:label+='，复测后撤下（'+str(retired[r['attempt']])+'）'
        if prefix=='decision' and not r['used']:label='未走加速分支'
        if prefix=='kernel' and current.get(i,r['attempt'])!=r['attempt']:label+='，已更替'
        results.append((i,r['attempt'],name,duration,memory,cpu,label))
    return sorted(results)

def speed(old,now):
    return f'{old/now:.2f}×' if old and now and min(old,now)>0 else '—'

def by_phase(rows):
    table={}
    for label,k,n,fits,origins,old,now,prev,memnow,a,b in rows:
        if min(old,now)<=0 or not fits or not n:
            raise ValueError('Expected a complete paired training time')
        z=table.setdefault(k,dict(seen=set(),faster=0,fits=0,old=0.,now=0.,peak=0))
        if label in z['seen']:
            raise ValueError('Repeated measurement for one released group')
        z['seen'].add(label)
        z['faster']+=int(now<old)
        z['fits']+=fits
        z['old']+=old
        z['now']+=now
        z['peak']=max(z['peak'],memnow or 0)
    return table

# A positive deployment counter is not implied by initialization. Use only branch counters.
HITS={8:'reuse',21:'columns',22:'columns',23:'trees',25:'screened',26:'trees',28:'shared sorted',
 30:'trees',61:'reduced',62:'slices full',67:'packed',85:'fused',87:'pairs',88:'pairs',89:'rows',
 90:'unique',93:'roots',94:'children',95:'trees',96:'trees',97:'reused',98:'models',101:'rows',
 102:'reused',103:'rows',104:'joined',111:'blocks',112:'views',113:'fixed scaled',114:'blocks',
 115:'skipped_cells',117:'rows',119:'blocks',121:'single groups',122:'views',124:'pairs',126:'rows',127:'reused',
 131:'candidates',132:'rows',133:'linear knots',135:'rows',142:'shared',144:'cells',145:'children',146:'cells',147:'children',151:'rows'}

def branch_usage(rows):
    stats={}
    for trial,label,status,method,raw in rows:
        z=stats.setdefault(int(trial),[set(),0,0,0,0,0])
        z[0].add(label)
        z[1]+=1
        if status=='started':
            z[5]+=1
            continue
        data=json.loads(raw) if raw else {}
        values=[data.get(a) for a in HITS.get(method,'').split()]
        valid=values and all(type(x) is int and x>=0 for x in values)
        z[(2 if any(values) else 3) if valid else 4]+=1
    return {t:(len(a),*b) for t,(a,*b) in stats.items()}

def version_events(db,verified):
    events=db.execute("""select json_extract(d.spec,'$.protocol.reference'),
         json_extract(d.spec,'$.protocol.cohort'),json_extract(d.spec,'$.protocol.family'),
         json_extract(d.spec,'$.protocol.origin'),json_extract(a.result,'$.method'),
         json_extract(d.spec,'$.protocol.decision.trial') """+SQL+"""
         and a.status='completed' and json_extract(d.spec,'$.protocol.design')=?
         and json_extract(d.spec,'$.protocol.stage')='use proven equivalent computation at boundary'
         and json_extract(a.result,'$.new_fits')=0 order by a.id""",(v.NAME,))
    return align_loads(events,verified)

def align_loads(events,verified):
    out={}
    for design,label,phase,origin,method,approval in events:
        if design not in verified:
            continue
        trial,l,k,total=verified[design]
        if ((l,k)!=(label,phase) or not isinstance(origin,int) or not 0<=origin<total
                or not isinstance(method,int) or not isinstance(approval,int)):
            raise ValueError('Invalid release use')
        group=out.setdefault(trial,{})
        if method in group:
            raise ValueError('Repeated initialization on an uninterrupted fit')
        group[method]=(approval,origin)
    return out

def bundle_groups(rows,uses):
    versions={}
    for row in rows:
        event=uses.get(row[-1])
        # A single change partway through a chain makes the entire duration a mixed one.
        if not event or any(start!=0 for _,start in event.values()):
            continue
        key=tuple(sorted((method,proof) for method,(proof,_) in event.items()))
        versions.setdefault((row[1],key),[]).append(row)
    return {key:by_phase(part)[key[0]] for key,part in versions.items()}

def load_text(event):
    return '、'.join(str(m)+(f'（第 {start+1} 折起）' if start else '')
                    for m,(_,start) in sorted(event.items())) or '—'

def comparison_load(rows,records,present):
    """Average concurrent registered training intervals during each matched group."""
    spans={i:(start,end) for i,_,_,start,end in records if end is not None}
    totals={}
    for row in rows:
        pair=totals.setdefault(row[1],[[0.,0.],[0.,0.]])
        for acc,trial in zip(pair,row[-2:],strict=True):
            left,end=spans[trial]
            # Also handle an unusually long completed work item.
            while left<end:
                finish=min(left+86400,end)
                secs=finish-left
                acc[0]+=secs*eta.occupancy(records,present,finish,secs)['slots']
                acc[1]+=secs
                left=finish
    return {k:tuple(s/t if t else None for s,t in groups) for k,groups in totals.items()}

def training_intervals(db):
    stmt="""select a.id,json_extract(d.spec,'$.protocol.cohort'),json_extract(d.spec,'$.protocol.family'),
             a.started,a.ended """+SQL+""" and (
          (a.id<3600 and a.status='completed' and json_extract(d.spec,'$.protocol.opening.version')='technology-open30-v1'
           and json_extract(d.spec,'$.protocol.stage')='fit and emit precommitted T4 policy forecasts')
          or (a.status in ('started','completed') and json_extract(d.spec,'$.protocol.design')=?
              and json_extract(d.spec,'$.protocol.stage')='V3 compatibility forward training'))"""
    return [(i,('old',i) if i<3600 else label,k,datetime.fromisoformat(a).timestamp(),
             datetime.fromisoformat(b).timestamp() if b else None) for i,label,k,a,b in db.execute(stmt,(v.NAME,))]

def duration_summary(mark):
    old=sum(r[5] for r in mark)
    new=sum(r[6] for r in mark)
    return (f'表内 {len(mark)} 项整组记录的累计用时由 {fmt(old)} 降至 {fmt(new)}，加总变化 {pct(old,new)}。'
       if old>new else f'表内 {len(mark)} 项整组记录的累计用时由 {fmt(old)} 变为 {fmt(new)}，加总变化 {pct(old,new)}。')

def report():
    estimate=eta.project()
    with closing(sqlite3.connect((w.scope()/'research_trials.sqlite3').as_uri()+'?mode=ro',uri=True)) as db:
        verified={}
        rows=matched(db,verified)
        uses=version_events(db,verified)
        concurrency=comparison_load(rows,training_intervals(db),{(l,k) for l,k,*_ in estimate['active']})
        restart=list(interrupted(db))
        perf=measurements(db)
        bundles=[json.loads(r[0]) for r in db.execute("""select a.result """+SQL+"""
            and a.status='completed' and json_extract(d.spec,'$.protocol.design')=?
            and json_extract(d.spec,'$.protocol.stage')='T4 V3 deployed acceleration bundle timing'
            and json_extract(a.result,'$.measured_fits')>0 order by a.id""",(v.NAME,))]
        usage=branch_usage(db.execute("""select json_extract(d.spec,'$.protocol.decision.trial'),
            json_extract(d.spec,'$.protocol.cohort'),a.status,
            case when a.status='completed' then json_extract(a.result,'$.method') end,
            case when a.status='completed' then json_extract(a.result,'$.used') end """+SQL+"""
            and json_extract(d.spec,'$.protocol.design')=? and a.status in ('started','completed')
            and json_extract(d.spec,'$.protocol.stage')='use proven equivalent computation at boundary'
            and json_extract(d.spec,'$.protocol.decision.trial') is not null""",(v.NAME,)))
        diagnoses=dict(db.execute("""select json_extract(a.result,'$.design'),a.id """+SQL+"""
            and a.status='completed' and json_extract(d.spec,'$.protocol.design')=?
            and json_extract(d.spec,'$.protocol.stage')='Frozen V3 sequence input support diagnosis'
            and json_extract(a.result,'$.committed_fits')=0 and json_extract(a.result,'$.admitted_orders')=0
            order by a.id""",(v.NAME,)))
        checked=db.execute("""select a.id, json_extract(a.result,'$.coverage') """+SQL+"""
            and json_extract(d.spec,'$.protocol.design')=? and a.status='completed'
            and json_extract(d.spec,'$.protocol.stage')='T4 V3 reconcile completed development training receipts'
            order by a.id desc limit 1""",(v.NAME,)).fetchone()
    active=progress.live(v.path('training','progress','active.json'))
    if active['plan']!=storage.digest(v.plan()):
        raise ValueError('Stale T4 snapshot')
    parallel=estimate['sustained']
    slots=parallel['pool']
    low,high=parallel['estimated_wall_hours']
    when=datetime.fromisoformat(active['at_utc']).astimezone(timezone(timedelta(hours=9))).strftime('%Y-%m-%d %H:%M')
    lines=['# T4 V3 训练耗时与内存', '',
        f'日本时间 {when} 的训练快照。仅使用 2026 年以前的开发期，全部为已暴露的研究范围。本表只比较计算效率，不涉及账户、收益或正式测试。',
        '',f"已封存 {active['sealed']} 条训练序列，提交 {active['origins']:,} 个时间折，累计 {active['fits']:,} 次拟合。拟合计数含不同输出、方向和时间折，不能当作独立算法数。",
        '', '。'.join(f"{PHASE[k]}已封存 {z['sealed']}/{z['total']} 组" for k,z in active['coverage'].items())+'。分母来自登记的完整名单，包含还没有建目录的组。空组封存后单独标为无可用样本。',
        '',f"历史方法按计算量估计完成 {estimate['progress']:.1f}%。按主队列的资源上限，预计还需 {estimate['estimated_wall_hours'][0]}–{estimate['estimated_wall_hours'][1]} 小时。若持续维持 {slots['slots']} 路，其中倒推 {slots['backward']} 路、密集森林 {slots['trees']} 路、序列和候选 {slots['sequence']} 路，估计还需 {low}–{high} 小时。区间根据历史成本、已提交折和各阶段并行数推算，尚未计入所有后续验收。负载、内存和剩余任务组合都会影响速度。",
        '',duration_summary(rows)+'并行作业的用时会重叠，加总只用于比较同等工作量。','',
    ]
    recent=estimate.get('recent')
    if recent:
        actual=recent['observed']
        low,high=recent['estimated_wall_hours']
        center=max(recent['hours_if_full'].values())
        lines+=['',f"近一小时平均有 {actual['slots']:.1f} 路训练，其中倒推 {actual['backward']:.1f} 路、密集森林 {actual['trees']:.1f} 路、时序和候选 {actual['sequence']:.1f} 路。按这段时间的任务分配，持续运行约需 {center:.1f} 小时，规划区间为 {low}–{high} 小时。", '',
            "用已结束和仍有在训记录的训练区间计算。重叠重试只计一次，排除性能试验和验收。某类平均不足一路时，假设后续至少分到一路。百分比按本次最新计时重新加权，可能随大组实际耗时修正。"]
    if 'terminal' in active.get('fit_support',{}):
        lines+=['## 当前工作量和并行安排','',
            '下表按估计剩余计算量排序。单路用时表示同一方法串行运行的大致成本，各方法之间可以并行。已启动的长折根据最后一次提交时间估计已用时间，最多折算典型单折的 90%，不计入封存数。','',
            '| 方法 | 已封存 / 登记 | 按计算量的进度 | 单路剩余小时 | 用于校时的可比组 |',
            '|---|---:|---:|---:|---:|']
        for k,h in sorted(estimate['details'].items(),key=lambda item:-item[1]['remaining_h']):
            lines.append(f"| {PHASE[k]} | {h['finished']} / {h['total']} | {100*h['weight']:.1f}% | {h['remaining_h']:.1f} | {h['samples']} |")
        lines+=['']
    if bundles:
        lines+=['## 同一时间折的整套优化实测','',
          '先后运行原版、全部已通过的改动、全部已通过的改动、原版。表内为每版两次的平均用时和最高内存。原版保留这轮优化前已有的基础加速。每次对齐实际拟合次数、折外行数和所有已保存的预测值。结果限于指定时间折。','',
          '| 组别与方法 | 第几折 | 拟合 | 折外行数 | 启用编号 | 原版 → 优化 | 耗时变化 | 速度比 | CPU 时间变化 | 峰值 MiB | 回执 |',
          '|---|---:|---:|---:|---|---|---:|---:|---:|---|---:|']
        for b in bundles:
            a,z=b['before'],b['after']
            methods='、'.join(b['versions'])
            lines.append(f"| {b['cohort']} {PHASE[b['phase']]} | {b['origin']+1} | {b['measured_fits']:,} | {b['rows']:,} | {methods} | {fmt(a['elapsed'])} → {fmt(z['elapsed'])} | {pct(a['elapsed'],z['elapsed'])} | {speed(a['elapsed'],z['elapsed'])} | {pct(a['cpu'],z['cpu'])} | {mem(a['peak'])} → {mem(z['peak'])} | {b['attempt']} |")
        lines+=['']
    if rows:
        lines+=['## 按方法汇总的实际整组用时','',
           '速度比等于以前用时除以本次用时。2.00× 表示同等工作量只用一半时间。每行先把匹配组的用时相加，包含变慢的组。峰值是这些组的进程提交内存最大值。','',
           '并行路数是各匹配组运行期间，同时在算的 T4 训练组数，包含自身，按时间加权。仅统计这两次训练中已完成和本轮仍在计算的登记区间，排除失败、未确认的旧实例、验收及测速。它不能代表 CPU 使用率或其他程序负载。不同并行度下的整组耗时不能单独证明算法的增益。','',
           '| 方法 | 加快组 / 可比组 | 拟合 | 以前 → 本次 | 耗时变化 | 速度比 | 平均并行路数（以前 → 本次） | 本次峰值 MiB |',
           '|---|---:|---:|---|---:|---:|---:|---:|']
        for k,h in sorted(by_phase(rows).items(),key=lambda p:-p[1]['now']):
            a,b=h['old'],h['now']
            load=' → '.join('—' if t is None else f'{t:.1f}' for t in concurrency[k])
            lines.append(f"| {PHASE[k]} | {h['faster']} / {len(h['seen'])} | {h['fits']:,} | {fmt(a)} → {fmt(b)} | {pct(a,b)} | {speed(a,b)} | {load} | {mem(h['peak'])} |")
        lines+=['']
    versions=bundle_groups(rows,uses)
    if versions:
        lines+=['## 从第一折起使用同一套优化的完整任务','',
            '按实际加载回执分组。只计首折开始加载且全程未增补的组，剔除续算。编号后的括号是对应的批准回执。耗时包含各自的运行负载和读写，不能分摊为单项改动的贡献。某个分支是否触发仍取决于数据。','',
            '| 方法 | 优化编号（批准回执） | 加快组 / 可比组 | 拟合 | 以前 → 本次 | 用时变化 | 本次峰值 MiB |',
            '|---|---|---:|---:|---|---:|---:|']
        for (phase,methods),h in sorted(versions.items(),key=lambda item:-item[1]['now']):
            names='、'.join(f'{i}（{ref}）' for i,ref in methods)
            a,b=h['old'],h['now']
            lines.append(f"| {PHASE[phase]} | {names} | {h['faster']} / {len(h['seen'])} | {h['fits']:,} | {fmt(a)} → {fmt(b)} | {pct(a,b)} | {mem(h['peak'])} |")
        lines+=['']
    lines+=['## 整组训练的同规模记录','',
        '按历史输入记录的组名、算法、折外行数、拟合次数和时间折数匹配。科技细分组采用原始输入投影的细分名称，避免与统一标记为 XLK 的母行业混合。排除本轮续算记录。ETF 后缀标记历史分段。进程峰值有时包括同一进程之前的任务。实际负载、样本身份和输入版本仍可能不同，不能把前后差异全部归因于程序改动。负数表示减少。加载列按登记的训练身份关联，中途加载标明开始折，横线表示没有可核对的动态加载回执。','',
        '| 对象 | 方法 | 折外行数 | 拟合次数 | 折数 | 以前 | 本次 | 用时变化 | 峰值 MiB 以前 → 本次 | 训练回执 以前 → 本次 | 加载编号 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|']
    for label,k,n,fits,origins,old,now,prev,memnow,a,b in rows:
        lines.append(f'| {label} | {PHASE.get(k,k)} | {n:,} | {fits:,} | {origins} | {fmt(old)} | {fmt(now)} | {pct(old,now)} | {mem(prev)} → {mem(memnow)} | {a} → {b} | {load_text(uses.get(b,{}))} |')
    if restart:
        lines+=['','## 中途续算的完整时间折','',
            '曾暂停的任务单独列出。本次按已提交时间折加总训练和预测用时，排除停机、失败重试、写盘以及启动开销。历史列是同规模整组进程的用时，计时口径不同，不并入整组加速统计。','',
            '| 对象 | 方法 | 折外行数 | 拟合次数 | 折数 | 历史整组 | 本次各折合计 | 续算回执 |',
            '|---|---|---:|---:|---:|---:|---:|---:|']
        for trial,label,k,n,fits,origins,old,now in restart:
            lines.append(f'| {label} | {PHASE[k]} | {n:,} | {fits:,} | {origins} | {fmt(old)} | {fmt(now)} | {trial} |')
    lines+=['','## 同输入优化对照','',
        '每个候选实现和当时基线各跑两次。通过表示该次对照满足验收标准，实际启用还要看对应训练回执。整折包括训练和预测。单项可能仅覆盖计算中的一个步骤，不能相加。两次计时受调度和缓存影响，CPU 时间与真实用时应同时看。','',
        '| 编号 | 优化 | 范围 | 用时秒 以前 → 候选 | 用时变化 | CPU 时间变化 | 峰值 MiB 以前 → 候选 | 判断 | 回执 |',
        '|---:|---|---|---:|---:|---:|---:|---|---:|']
    for i,t,name,duration,memory,cpu,label in perf:
        c=pct(*cpu) if cpu and isinstance(cpu,list) and len(cpu)==2 else '—'
        lines.append(f'| {i} | {DETAIL.get(i,"性能试验")} | {name} | {duration[0]:.3f} → {duration[1]:.3f} | {pct(*duration)} | {c} | {mem(memory[0])} → {mem(memory[1])} | {label} | {t} |')
    if usage:
        lines+=['','## 加速实现的加载与实际触发','',
            '组数按同一批准回执和训练对象去重。其余列按每条加载记录统计。有触发表示已完成记录中至少一次直接命中相应计算分支，不代表全组受益。零触发可能来自样本太小、上层实现接管计算或依赖未绑定。线程设置等没有计算分支计数的单列。运行中的记录待收尾后计数。', '',
            '| 优化 | 方法 | 加载组数 | 记录 | 有触发 | 零触发 | 无直接计数 | 运行中 | 优化回执 |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|']
        for i,t,name,*_ in perf:
            if t not in usage:continue
            cohorts,events,hits,zero,unknown,opened=usage[t]
            lines.append(f'| {DETAIL.get(i,i)} | {name} | {cohorts} | {events} | {hits} | {zero} | {unknown} | {opened} | {t} |')
    if active.get('fit_support'):
        lines+=['','## 各方法实际拟合覆盖','',
            '表内只统计已封存的训练组。零拟合指有折外行但未拟合新模型。终态模型不产生折外行，若执行了终态拟合步骤但没有可用的新模型，也纳入零拟合。无可用样本的组另列。是否达到执行标准还要看逐笔验收。','',
            '| 方法 | 有拟合组 | 零拟合组 | 无样本组 | 已封存拟合次数 |','|---|---:|---:|---:|---:|']
        for k,z in sorted(active['fit_support'].items()):
            if z['fitted']+len(z['zero'])+len(z['empty'])!=active['groups'][k]['sealed']:
                raise ValueError('Mismatch in fitted group coverage')
            lines.append(f"| {PHASE[k]} | {z['fitted']} | {len(z['zero'])} | {len(z['empty'])} | {z['fits']:,} |")
        una=[(l,diagnoses[h]) for l,h in active['fit_support'].get('densesequence',{}).get('zero',{}).items() if h in diagnoses]
        if una:
            lines+=['',f'本次复核 {len(una)} 组，具体记录如下。','',
                    '、'.join(f"{l}（{n}）" for l,n in sorted(una))+'。']
    if checked:
        groups=json.loads(checked[1])
        lines+=['','## 三个新系列的完整性核验','',
           f'复核记录 {checked[0]}。','',
           '| 方法 | 封存组 | 有样本组 | 拟合 | 时间折 | 含重叠的折外行数 |','|---|---:|---:|---:|---:|---:|']
        for k,z in groups.items():
            lines.append(f"| {PHASE[k]} | {z['seals']} | {z['seals']-len(z['empty'])} | {z['fits']:,} | {z['origins']:,} | {z['rows']:,} |")
    lines+=['','## 进度与记录',
        '',f"训练主队列回执 {estimate['queue']}。详情可在训练库按回执编号检查。训练状态以项目的 active.json、队列进度及各组完成回执为准。",
        '',f"训练记录位于 `{v.path('training','progress','active.json')}`。",f"计时细节位于 `{v.path('training','perf')}`。",'']
    dst=v.path('analysis','training-efficiency.md')
    dst.parent.mkdir(exist_ok=True,parents=True)
    payload='\n'.join(lines).encode('utf-8')
    if not dst.exists() or dst.read_bytes()!=payload:
        fd,temp=tempfile.mkstemp(dir=dst.parent,prefix='.pending-')
        try:
            with os.fdopen(fd,'wb') as output:
                output.write(payload)
            os.replace(temp,dst)
        finally:
            if os.path.exists(temp):os.unlink(temp)
    if dst.read_bytes()!=payload:raise ValueError('Report could not be verified')
    w.emit('time_review',matched=len(rows),comparisons=len(perf),bundles=len(bundles),summary=duration_summary(rows),path=str(dst),digest=storage.file_hash(dst))
if __name__=='__main__':
    report()
