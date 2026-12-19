"""Rebuild resource approvals and original fit links without any economic selection."""
from argparse import ArgumentParser
from collections import Counter
import json
from . import (study,storage,t4_wide as w,t4_wide_run as run,t4_tech_effort as gate,
    t4_tech_runtime_scope as scope,t4_tech_runtime_report as previous,t4_tech_compute as compute,
    t4_tech_dispatch as dispatch,t4_tech_plain as plain,t4_tech_pending as pending,
    t4_tech_clock as clock,t4_tech_runtime_fold as fold)
from .t4_sector import single_writer

TITLE={18:'复用对称矩阵分解',19:'按列连续读取树特征',20:'精确复现随机树分裂',21:'复用剪枝分解结果',
       22:'减少序列模型启动开销',23:'合并分钟窗口归一化',24:'直接写入样条矩阵',
       25:'同一分片复用采样树输入',26:'模型数组分块保存',27:'成批计算剪枝误差'}
PHASE={'forest':'采样森林','denseforest':'全分钟森林','backward':'倒推','window':'窗口模型',
       'pairedseq':'配对序列','sequence':'序列','densesequence':'全分钟序列','densepairedseq':'全分钟配对序列'}
CODE=('t4_tech_compute_report','t4_tech_runtime_report',*pending.CODE,*gate.CODE,
      't4_tech_continuation','t4_tech_tree_audit',*(compute.module_name(i) for i in TITLE))
RULE=dict(target='T4',stage='verify the opening resource budget 18 through 27 and actual rollout',
          opening=clock.POLICY,cutoff_exclusive=w.END,session=fold.DAY,methods=gate.RULE,
          evidence='Recalculate every decision. Confirm deployment on separately registered full fits followed by zero more fits or bytes. No economic scores or future data.')


def trials(db,keys,*,titles=TITLE):
    sql="""SELECT a.id,d.id,json_extract(a.result,'$.profile'),json_extract(a.result,'$.new_bytes'),
           json_extract(a.result,'$.new_fits') FROM attempts a JOIN designs d ON a.design_id=d.id
           WHERE d.stage='fit' AND a.status='completed' AND json_extract(d.spec,'$.protocol.target')='T4'
           AND json_extract(d.spec,'$.protocol.cutoff_exclusive')=?
           AND json_extract(d.spec,'$.protocol.stage')=?
           AND json_extract(d.spec,'$.protocol.opening.first_decision')=29
           AND json_extract(d.spec,'$.record.keys[0]')=? AND json_extract(d.spec,'$.record.keys[3]')=?
           AND json_extract(d.spec,'$.record.step') IN (SELECT value FROM json_each(?))
           ORDER BY a.id"""
    checks={}
    for n,uid,key,size,fits in db.execute(sql,(w.END,gate.RULE['stage'],keys[0],keys[3],json.dumps(list(titles)))):
        if fits!=0:
            raise ValueError('A decision may never create a fit')
        checks.setdefault(key,[]).append((n,uid,size))
    published=dispatch.published(db,keys)
    decisions=[]
    runs={}
    for key,links in checks.items():
        proof=gate.verify(key,keys,recheck=True)
        step=proof['step']
        design=run.key_for(dict(protocol=gate.RULE,record=proof))
        if (len(links)<2 or any(u!=design for _,u,_ in links) or not links[0][2] or any(size for _,_,size in links[1:])):
            raise ValueError('Missing independent reopening of this decision')
        for side,nums in proof['attempts'].items():
            for n in nums:
                (subject,phase),steps,route,signature,r=gate.read(db,n,side)
                if phase=='window' and not r.get('continuation_verified'):
                    raise ValueError('Incomplete expanding-state check')
                res=r['resources']
                runs[n]=dict(attempt=n,subject=subject,phase=phase,operations=','.join(map(str,steps)),
                     original=side=='original',wall_s=r['wall'],cpu_s=r['cpu'],training_s=r['training_s'],
                     prediction_s=r['prediction_s'],working_mib=res['process_peak_working_set_bytes']/gate.MIB,
                     commit_mib=res['job_peak_commit_bytes']/gate.MIB,scratch_bytes=r['scratch_bytes'],
                     rows=r['rows'],fits=r['new_fits'],values=r['proof']['values'],output_hash=r['proof']['hash'],
                     signature=signature,link=storage.digest(r))
        for case,q in proof['decisions'].items():
            name,phase=case.split('/')
            activated=published.get(phase,{}).get(step)==key
            if activated and not proof['approved']:
                raise ValueError('A failed comparison cannot be active')
            for baseline in ('current','original'):
                if baseline not in q:
                    continue
                m=q[baseline]
                l,r=m['before'],m['after']
                decisions.append(dict(round=step-17,step=step,change=titles[step],subject=name,phase=phase,
                   baseline=baseline,prior=','.join(map(str,proof['prefix'])) if baseline=='current' else 'pre16',
                   cpu_before=l['cpu'],cpu_after=r['cpu'],cpu_saved_pct=100*(1-m['cpu_ratio']),
                   wall_before=l['wall'],wall_after=r['wall'],wall_saved_pct=100*(1-m['wall_ratio']),
                   working_before_mib=l['peak'],working_after_mib=r['peak'],working_change_mib=m['peak_mib'],
                   commit_before_mib=l['commit'],commit_after_mib=r['commit'],commit_change_mib=m['commit_mib'],
                   meets=m['approved'],accepted=proof['approved'],activated=activated,
                   before=','.join(map(str,proof['attempts']['before' if baseline=='current' else 'original'])),
                   after=','.join(map(str,proof['attempts']['after'])),decision=links[0][0],reopened=links[1][0],receipt=key))
    if set(r['step'] for r in decisions)!=set(titles):
        raise ValueError('The measurement budget is incomplete')
    if not all(key in checks for values in published.values() for step,key in values.items() if step in titles):
        raise ValueError('Missing decision for a released implementation')
    return decisions,[runs[k] for k in sorted(runs)],published


def transfers(db,keys):
    results=[]
    approved=plain.approvals(db,keys)
    sql="""SELECT a.id,d.id,d.spec FROM attempts a JOIN designs d ON a.design_id=d.id WHERE d.stage='fit'
        AND a.status='completed' AND json_extract(d.spec,'$.protocol.target')='T4'
        AND json_extract(d.spec,'$.protocol.cutoff_exclusive')=? AND json_extract(d.spec,'$.protocol.stage')=?
        AND json_extract(d.spec,'$.protocol.opening.first_decision')=29
        AND json_extract(d.spec,'$.input.keys[0]')=? AND json_extract(d.spec,'$.input.keys[3]')=? ORDER BY a.id"""
    for n,key,raw in db.execute(sql,(w.END,plain.APPROVAL['stage'],keys[0],keys[3])):
        p=json.loads(raw)
        a=p['input']
        spec=plain.compare(keys,a['before'],a['after'])
        if key!=run.key_for(spec) or list(keys)!=a['keys']:
            raise ValueError('Could not reproduce earlier-profile measurement')
        m=spec['decision']
        phase=p['method']
        results.append(dict(attempt=n,phase=phase,subject=p['subject'],steps=','.join(str(i)for i,k in p['steps']),
            cpu_saved_pct=100*(1-m['cpu_ratio']),wall_saved_pct=100*(1-m['wall_ratio']),
            working_change_mib=m['peak_mib'],commit_change_mib=m['commit_mib'],meets=m['approved'],
            active=approved.get(phase,(None,))[0]==key,receipt=key))
    return results,approved



def rollout(db,keys,policy,active,older,first,again):
    spec,r=previous.registered(db,first)
    repeat,z=previous.registered(db,again)
    src=spec['input']['projection']
    phase=spec['protocol']['family']
    name=src['name']
    registered=src.get('optimizer',{})
    new=name in policy['subjects']
    trace=dispatch.frozen(db,keys if new else (*keys[:3],None),name)
    steps={int(i):key for i,key in spec['input'].get('runtime_checks',[])}
    if (first>=again or repeat!=spec or src['index']!=keys[0] or not steps or
        registered.get('efficiency')!=(policy if new else None) or registered['compute']['profile']!=keys[1]
        or registered['storage']['bin_profile']!=keys[2] or src['opening']!=clock.POLICY
        or spec['protocol']['opening']!=clock.POLICY or trace.get(phase)!=(r['fit'],steps)
        or src['modules']!=w.pipeline._implementation(*src['modules'])
        or spec['code']!=w.pipeline._implementation(*spec['code'])
        or dispatch.choose(active,trace,phase)!=steps):
        raise ValueError('Unknown full-fit route on '+str(first))
    cert=spec['input'].get('original_profile_comparison')
    if (new and cert is not None) or (not new and older.get(phase)!=(cert,steps)):
        raise ValueError('Mismatched earlier-profile release')
    a=r['by_sector'][name]
    b=z['by_sector'][name]
    root,forecasts=run.locations(r['fit'],name)
    done=root/'complete.json'
    series=storage.read(done)
    if (not r['new_fits'] or not r['new_bytes'] or z['new_fits'] or z['new_bytes'] or
        series['design']!=r['fit'] or series['sector']!=name or series['days']!=a['forward_stock_days']
        or series['eligible']!=a['has_fit'] or len(series['folds'])!=a['origins']
        or a['new_training_blocks']!=a['origins'] or series['folds'][-1][0]!='terminal'
        or series['fits']!=a['saved_fits'] or b.get('new_training_blocks') or b.get('new_prediction_blocks')
        or any(a[k]!=b[k] for k in ('origins','has_fit','saved_fits','forward_stock_days'))):
        raise ValueError('Incomplete or nonzero reopening on '+str(first))
    for i,item in enumerate(series['folds']):
        label=item[0]
        last=i==len(series['folds'])-1
        if (last!=(label=='terminal') or not last and label>=w.END or len(item)!=(2 if last else 3)
            or storage.file_hash(root/label/'manifest.json')!=item[1] or
            not last and storage.file_hash(forecasts/label/'manifest.json')!=item[2]):
            raise ValueError('Stale or incomplete receipt chain')
    res=r['resources']
    return dict(subject=name,method=phase,profile='new' if new else 'earlier',steps=','.join(map(str,steps)),
        first=first,again=again,fit=r['fit'],origins=a['origins'],fitted_origins=a['has_fit'],stock_days=series['days'],
        fits=series['fits'],working_mib=res['process_peak_working_set_bytes']/gate.MIB,
        commit_mib=res['job_peak_commit_bytes']/gate.MIB,elapsed_s=res['elapsed_s'],new_bytes=r['new_bytes'],
        loaded_mib=res['io_read_bytes']/gate.MIB,written_mib=res['io_write_bytes']/gate.MIB,
        reopen_bytes=z['new_bytes'],reopen_fits=z['new_fits'],complete=storage.file_hash(done),link=storage.digest([r,z]))


def audit(db,keys,n,signatures):
    row=db.execute("""SELECT d.id,d.spec,a.status,a.result FROM attempts a JOIN designs d ON d.id=a.design_id
        WHERE d.stage='fit' AND a.id=? AND json_extract(d.spec,'$.protocol.target')='T4'
        AND json_extract(d.spec,'$.protocol.cutoff_exclusive')=? AND json_extract(d.spec,'$.protocol.session')=?
        AND json_extract(d.spec,'$.protocol.opening.first_decision')=29 AND json_extract(d.spec,'$.input.keys[0]')=?
        AND json_extract(d.spec,'$.input.keys[3]')=?""",(n,w.END,fold.DAY,keys[0],keys[3])).fetchone()
    if not row:
        raise ValueError('Missing audit')
    identity,raw,state,answer=row
    spec=json.loads(raw)
    if run.key_for(spec)!=identity or spec['input']['keys']!=list(keys) or state not in ('completed','failed'):
        raise ValueError('Incompatible audit')
    name,method=spec['subject'],spec['method']
    data=dict(attempt=n,subject=name,method=method,state=state,stage=spec['protocol']['stage'],
           reason='',trees=0,nodes=0,alternatives=0,groups=0,reused=0,created=0,original_bytes=0,
           candidate_bytes=0,values=0,proof='',design=identity,link=storage.digest([raw,answer]))
    if state=='failed':
        data['reason']=answer
        return data
    if spec['code']!=w.pipeline._implementation(*spec['code']) or not spec.get('diagnostic'):
        raise ValueError('Unexpected audit implementation')
    result=json.loads(answer)
    counters=result.get('audit',{})
    if counters.get('fallback') or result['new_bytes']:
        raise ValueError('Unverified audit path')
    if 'canonical' in result:
        if result['new_fits'] or result['models']<=0:
            raise ValueError('Unexpected serialization workload')
        data.update(original_bytes=result['original'],candidate_bytes=result['candidate'],proof=result['canonical'])
    else:
        proof=result['proof']
        if (name,method,proof['hash']) not in signatures or not counters:
            raise ValueError('Unmatched numerical audit')
        data.update(values=proof['values'],proof=proof['hash'])
        for label in ('trees','nodes','alternatives','groups','reused','created'):
            data[label]=counters.get(label,0)
    return data


def inspect(args):
    keys=[args.index,args.profile,args.serial,args.receipt]
    earlier=w.verify(w.path('analysis','reports',args.previous),args.previous)
    if earlier['profile']!=keys[3] or earlier['rounds']!=list(previous.ops.STEPS):
        raise ValueError('Different preceding experiment')
    policy=scope.roster(*keys)
    with dispatch._read() as db:
        comparisons,runs,released=trials(db,keys)
        transferred,older=transfers(db,keys)
        examples=[rollout(db,keys,policy,released,older,*pair) for pair in args.reopen]
        cases={(r['subject'],r['phase'],r['output_hash']) for r in runs}
        evidence=[audit(db,keys,n,cases) for n in args.audit]
    if len(set(x['fit'] for x in examples))!=len(examples) or len(set(args.audit))!=len(args.audit):
        raise ValueError('Duplicate evidence')
    tables=dict(comparisons=comparisons,timings=runs,transfers=transferred,rollouts=examples,audits=evidence)
    spec=dict(protocol=RULE,protocol_id=storage.digest(RULE),weight=.5,
        fit_identity={x['subject']+'/'+x['method']:x['fit'] for x in examples},
        input=dict(keys=keys,previous=args.previous,reopen=args.reopen,audit=args.audit,
        tables={name:storage.digest(v) for name,v in tables.items()}),code=w.pipeline._implementation(*CODE))
    return spec,tables


def render(tmp,key,spec,tables):
    for filename,rows in tables.items():
        previous.table(tmp/(filename+'.csv'),rows)
    cases=tables['comparisons']
    tests=tables['timings']
    examples=tables['rollouts']
    main=[x for x in cases if x['baseline']=='current']
    activated=[x for x in main if x['activated']]
    effective=sorted({x['step'] for x in activated})
    by_hash={r['output_hash']:r['values'] for r in tests}
    failed=[a['attempt'] for a in tables['audits'] if a['state']=='failed']
    summary=dict(rounds=len(TITLE),verified=len(tests),matched_cases=len(by_hash),values=sum(by_hash.values()),
        decisions=len(main),active=len(activated),adopted=effective,failed_audits=failed,
        actual=len(examples),new_fits_on_reopen=sum(x['reopen_fits'] for x in examples),
        new_bytes_on_reopen=sum(x['reopen_bytes'] for x in examples))
    lines=['# T4 开盘半小时训练的十轮计算优化','',
       f"核对 {len(tests)} 个独立计时进程，按预测哈希去重后覆盖 {len(by_hash)} 组完整预测，共 {sum(by_hash.values()):,} 个数值。"
       f"共有 {len(activated)} 项方法对照启用，{len(main)-len(activated)} 项保留原实现。",
       f"另查验 {len(examples)} 个完整训练任务的正式折链。再次打开这些任务，新增拟合和正式文件字节均为零。",'',
       '## 为什么做这十轮','',
       '1. 倒推模型在拟合与剪枝时会遇到同一个对称矩阵。复用同一次分解，保留全部目标和原有阈值。',
       '2. 随机树反复扫描单个特征。把同一列连续存放，分别核对全分钟与采样训练的收益。',
       '3. 全分钟森林主要耗时在分裂计算。对连续列分批扫描，保持阈值、行排列和求和顺序，逐棵核验。',
       '4. 剪枝还有重复的矩阵求解。在原阈值确认满秩后直接使用已有分解，保留原筛选规则。',
       '5. 序列模型使用 CPU 逐步训练。省去未使用的图编译器，保留优化器状态和相同的梯度更新。',
       '6. 30 分钟窗口之间有重复的价格转换和成交量计算。只处理当次请求的窗口，直接写回原始顺序。',
       '7. 五结点样条展开产生中间数组。直接写入最终矩阵，并单独核对递推到以后各折的累计状态。',
       '8. 采样树会遇到有效行完全相同的多个目标。只在同一分片且掩码完全一致的情况下复用输入。',
       '9. 滚动训练反复保存和加载模型。分块保存数组，复原后比较数值与布局，再逐方法衡量时间和内存。',
       '10. 剪枝会逐个计算同一尺寸的候选。一次处理同批候选，核对误差、系数和并列时的选择顺序。','',
       '## 整折对照','',
       '同一行比较相同主体、方法、输入、折次和训练量。每个方案至少由两个独立进程运行，表中使用中位数。'
       '用时从读取训练历史到保存模型、读回和生成预测，包含落盘。两种内存指标覆盖整个进程，受整机负载影响。'
       '节省为正表示耗时下降，内存变化为负表示占用下降。各行有不同样本和起点，不能把百分比相加。','',
       '|轮次|改动|主体与方法|CPU 秒|CPU 节省|用时秒|用时节省|工作集变化 MiB|提交变化 MiB|结论|',
       '|---:|---|---|---:|---:|---:|---:|---:|---:|---|']
    for row in sorted(main,key=lambda r:(r['step'],r['phase'])):
        subject=row['subject'].removeprefix('hold_')+(' 成分股' if row['subject'].startswith('hold_') else '')
        verdict='已启用' if row['activated'] else '保留原配置'
        lines.append(f"|{row['round']}|{row['change']}|{subject} · {PHASE.get(row['phase'],row['phase'])}|"
          f"{row['cpu_before']:.2f} → {row['cpu_after']:.2f}|{row['cpu_saved_pct']:+.2f}%|"
          f"{row['wall_before']:.2f} → {row['wall_after']:.2f}|{row['wall_saved_pct']:+.2f}%|"
          f"{row['working_change_mib']:+.2f}|{row['commit_change_mib']:+.2f}|{verdict}|")
    lines+=['','每项改动启用前须满足至少一条预定条件。第一条要求 CPU 时间降低至少 5%，用时最多增加 3%，两种内存峰值最多增加 16 MiB。'
        '第二条要求至少一种峰值降低 16 MiB，另一种最多增加 4 MiB，CPU 时间与用时最多增加 2%。倒推模型同时与更早的原版本比较。','',
        '## 跨配置与正式训练','',
        '原计算配置保留原有特征、投影和已登记的拟合身份。下表只统计专门关闭前五项改动后重新做过的独立对照，按方法冻结。','',
        '|原配置对照|实际计算步骤|CPU 节省|用时节省|工作集变化 MiB|提交变化 MiB|状态|',
        '|---|---|---:|---:|---:|---:|---|']
    for row in tables['transfers']:
        lines.append(f"|{row['subject']} · {PHASE[row['phase']]}|{row['steps']}|{row['cpu_saved_pct']:+.2f}%|"
            f"{row['wall_saved_pct']:+.2f}%|{row['working_change_mib']:+.2f}|{row['commit_change_mib']:+.2f}|"
            +('已启用' if row['active'] else '不启用')+'|')
    lines+=['','下表为查验过的完整任务，计算步骤 18 至 27 对应本轮预算中的第 1 至 10 轮。已启动的任务固定首次采用的步骤。'
        '节点统计包含末端节点。没有成熟历史的节点继续保留。单进程峰值不能直接乘以任务总数作为整机实际峰值。','',
        '|主体与方法|步骤|有拟合节点 / 总节点|拟合次数|工作集峰值 MiB|提交峰值 MiB|原登记 / 复开|',
        '|---|---|---:|---:|---:|---:|---|']
    for row in examples:
        lines.append(f"|{row['subject']} · {PHASE.get(row['method'],row['method'])}|{row['steps']}|"
         f"{row['fitted_origins']} / {row['origins']}|{row['fits']:,}|{row['working_mib']:.1f}|"
         f"{row['commit_mib']:.1f}|{row['first']} / {row['again']}|")
    lines+=['','## 一致性与限制','',
        '所有对照都使用包含 2024 年 11 月 29 日短交易日的已完成开发折。训练只使用该折起点前已成熟的记录。'
        '首次判定在开盘后第 29 分钟，常规最早第 30 分钟成交，压力情景最早第 31 分钟。'
        '分支保留此前的窗口可用性、退回规则和旧基准时钟。未读取 2026 年测试观测或目标。','',
        '逐项核对每次拟合的数量、训练明细摘要和前推预测全部数组。窗口模型另核对累计统计量和前一折回执。'
        '模型读回比较覆盖全部有定义字段，结构体未定义的内存填充字节在比较时置零。'
        '不参与计时的树与剪枝审计、各文件量和失败身份见 [核验明细](audits.csv)。','',
        '树核最初的两次校验出现数值差异，保留失败记录，修正后才参加对照。一次采样森林基准进程因整机空闲内存不足触发保护，'
        '该次不计入中位数。恢复内存余量后重新计时。未通过的改动没有纳入正式计算步骤。','',
        '详细数据见 [对照](comparisons.csv)、[独立计时](timings.csv)、[原配置对照](transfers.csv) 和 [正式训练](rollouts.csv)。'
        '这些结论只反映计算成本与实现一致性。没有据此调整交易规则或评估策略获利能力。当前无建议使用金额。','',
        '研究回执 `'+key+'`。']
    (tmp/'resources.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    w.seal(tmp,key,summary=summary,links=spec['input']['tables'],clock=clock.POLICY)


def archived(spec):
    """Find a sealed predecessor only if all evidence and every non-renderer dependency match."""
    sql="""SELECT d.id,d.spec FROM designs d JOIN attempts a ON a.design_id=d.id
           WHERE d.stage='evaluation' AND a.status='completed'
             AND json_extract(d.spec,'$.protocol.target')='T4'
             AND json_extract(d.spec,'$.protocol.cutoff_exclusive')=?
             AND json_extract(d.spec,'$.protocol.opening.first_decision')=29
             AND json_extract(d.spec,'$.protocol.stage')=? AND json_extract(d.spec,'$.input.previous')=?
             AND json_extract(a.result,'$.new_fits')=0 AND json_extract(a.result,'$.new_bytes')>0
           ORDER BY a.id"""
    with dispatch._read() as db:
        for uid,raw in db.execute(sql,(w.END,RULE['stage'],spec['input']['previous'])):
            old=json.loads(raw)
            if storage.digest(dict(stage='evaluation',spec=old))!=uid:
                raise ValueError('Invalid historical report registration')
            if old==json.loads(storage.encode(spec)):
                return None
            if equivalent(old,spec):
                return uid
    return None


def equivalent(old,current):
    def bound(s):
        code=dict(s['code'])
        del code['t4_tech_compute_report']
        return storage.digest(dict(s,code=code))
    return bound(old)==bound(current)


def execute(args):
    spec,tables=inspect(args)
    linked=archived(spec)
    # A validation under a newer reader gets a fresh receipt, never a second copy of an old report.
    study_spec=dict(spec,verified_report=linked) if linked else spec
    with study.track(w.scope(),'evaluation',study_spec,planned_fit=tables['rollouts'][0]['fit'],weight=.5) as trial:
        key=linked or trial.key
        out=w.path('analysis','reports',key)
        with single_writer(w.path('training','locks',key,'analysis')):
            if (args.verify or linked) and not out.is_dir():
                raise ValueError('No earlier resource report to verify')
            made=False if linked else storage.publish(out,lambda tmp:render(tmp,key,spec,tables))
            meta=w.verify(out,key)
        if meta['links']!=spec['input']['tables'] or meta['clock']!=clock.POLICY:
            raise ValueError('Changed evidence')
        trial.result=dict(report=key,summary=meta['summary'],new_fits=0,
                          new_bytes=storage.tree_bytes(out) if made else 0)
        if linked:
            trial.result['verification']=trial.key
        w.emit('budget_report',attempt=trial.attempt,**trial.result)


if __name__=='__main__':
    p=ArgumentParser()
    for name in ('index','profile','serial','receipt','previous'):
        p.add_argument(name)
    p.add_argument('--reopen',type=int,nargs=2,action='append',required=True)
    p.add_argument('--audit',type=int,nargs='+',required=True)
    p.add_argument('--verify',action='store_true')
    execute(p.parse_args())
