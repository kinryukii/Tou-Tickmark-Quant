"""Publish the independent T4 resource probes with the exact confirmed full-run and reopen receipts."""
from argparse import ArgumentParser
from contextlib import closing
import csv,json,sqlite3
from . import (storage,study,t4_tech_runtime as ops,t4_tech_runtime_perf as bench,
               t4_tech_runtime_scope as scope,t4_tech_views as view,t4_tech_clock as clock,
               t4_wide as w,t4_wide_run as run)
from . import t4_tech_runtime_fold as fold
from .t4_sector import single_writer

MIB=2**20
TITLE={13:'实时特征直接拼接',14:'先定位训练分钟再取特征',15:'按批复用 30 分钟窗口',
       16:'分块构造样条矩阵',17:'只计算已入模的预测项'}
RULE=dict(target='T4',stage='independent resource probes with real training, rounds 13-17',
          opening=clock.POLICY,cutoff_exclusive=w.END,proof='All five isolated comparisons plus a completed full fit and reopen per used kernel, at least one industry and one constituent group.',
          purpose='Engineering evidence only. No comparative selection based on economic outcomes.')
ORDER=tuple((case,mode) for case in fold.CASES for mode in ('before','after'))+tuple((fold.CASES[-1],m) for m in ('after','before'))
CODE=('t4_tech_runtime_report','t4_tech_runtime_run',*fold.CODE)


def prior_report(key):
    if len(key)!=64 or set(key)-set('0123456789abcdef'):
        raise ValueError('Invalid reference')
    meta=w.verify(w.path('analysis','reports',key),key)
    if meta['rounds']!=12 or 'resources.md' not in meta['files']:
        raise ValueError('Earlier resource report required')
    return meta['files']['resources.md']


def registered(db,n):
    row=db.execute("""SELECT a.design_id,d.spec,a.result FROM attempts a JOIN designs d ON a.design_id=d.id
          WHERE a.id=? AND a.status='completed' AND d.stage='fit'
          AND json_extract(d.spec,'$.protocol.target')='T4' AND json_extract(d.spec,'$.protocol.cutoff_exclusive')=?
          AND json_extract(d.spec,'$.protocol.opening.first_decision')=29
          AND json_extract(d.spec,'$.input.scope')='full'
          AND json_extract(d.spec,'$.protocol.stage')='fit and emit precommitted T4 policy forecasts'""",(n,w.END)).fetchone()
    if not row:
        raise ValueError('Not a completed full fit')
    key,s,r=row
    s,r=json.loads(s),json.loads(r)
    if run.key_for(s)!=key or r['fit']!=key:
        raise ValueError('Fit receipt mismatch')
    return s,r


def applied(db,args,policy,first,repeat):
    spec,result=registered(db,first)
    second,reopen=registered(db,repeat)
    projection=spec['input']['projection']
    optimizer=projection['optimizer']
    name=projection['name']
    phase=spec['protocol']['family']
    active=ops.active(policy['choices'],phase)
    if (first>=repeat or not active or second!=spec or name not in policy['subjects'] or
        projection['index']!=args.index or projection['opening']!=clock.POLICY or
        spec['protocol']['opening']!=clock.POLICY or optimizer['efficiency']!=policy or
        optimizer['compute']['profile']!=args.profile or optimizer['storage']['bin_profile']!=args.serial or
        projection['modules']!=w.pipeline._implementation(*projection['modules']) or
        not set(scope.CODE).issubset(projection['modules']) or
        set(result['by_sector'])!={name} or set(reopen['by_sector'])!={name} or
        result['new_fits']<=0 or result['new_bytes']<=0 or reopen['new_fits'] or reopen['new_bytes']):
        raise ValueError('Unconfirmed adoption or nonempty reopen')
    path=run.locations(result['fit'],name)[0]/'complete.json'
    meta=storage.read(path)
    a=result['by_sector'][name]
    z=reopen['by_sector'][name]
    if (meta['sector']!=name or meta['design']!=result['fit'] or meta['fits']!=a['saved_fits']
        or len(meta['folds'])!=a['origins'] or a['new_training_blocks']!=a['origins']
        or meta['folds'][-1][0]!='terminal' or any(f[0]>=w.END for f in meta['folds'][:-1])
        or meta['eligible']!=a['has_fit'] or meta['days']!=a['forward_stock_days']
        or z.get('new_training_blocks',0) or z.get('new_prediction_blocks',0)
        or any(a[k]!=z[k] for k in ('origins','has_fit','saved_fits','forward_stock_days'))):
        raise ValueError('Incomplete fold coverage')
    r=result['resources']
    return dict(subject=name,method=phase,active='/'.join(map(str,active)),attempt=first,reopened=repeat,
                stock_days=a['forward_stock_days'],origins=a['origins'],with_fit=a['has_fit'],fits=a['saved_fits'],
                elapsed_s=r['elapsed_s'],working_mib=r['process_peak_working_set_bytes']/MIB,
                job_mib=r['job_peak_commit_bytes']/MIB,read_mib=r['io_read_bytes']/MIB,
                write_mib=r['io_write_bytes']/MIB,added_bytes=result['new_bytes'],reopened_bytes=reopen['new_bytes'],
                reopened_fits=reopen['new_fits'],fit=result['fit'],complete_hash=storage.file_hash(path),
                receipt_digest=storage.digest([result,reopen]))


def verify_replays(db,numbers,runs,policy):
    if len(set(numbers))!=len(ORDER) or len(numbers)!=len(ORDER) or numbers!=sorted(numbers):
        raise ValueError('Missing or repeated fold check')
    data=[]
    ids={(row['subject'],row['method']):row for row in runs}
    for j,attempt in enumerate(numbers):
        case,mode=ORDER[j]
        recorded=ids[case]
        row=db.execute("""SELECT d.id,d.spec,a.result FROM attempts a JOIN designs d ON d.id=a.design_id
            WHERE a.id=? AND d.stage='fit' AND a.status='completed'
            AND json_extract(d.spec,'$.protocol.target')='T4' AND json_extract(d.spec,'$.protocol.cutoff_exclusive')=?
            AND json_extract(d.spec,'$.protocol.opening.first_decision')=29
            AND json_extract(d.spec,'$.protocol.session')=?""",(attempt,w.END,fold.DAY)).fetchone()
        if not row:
            raise ValueError('Expected complete fold probe')
        key,raw,receipt=row
        spec,result=json.loads(raw),json.loads(receipt)
        info=spec['input']
        meta=info['info']
        if (key!=run.key_for(spec) or storage.digest(spec['protocol'])!=storage.digest(fold.RULE)
            or spec['code']!=w.pipeline._implementation(*fold.CODE) or spec['mode']!=mode
            or (info['subject'],info['method'])!=case or info['profile']!=policy['implementation']
            or info['source']!=recorded['fit'] or info['original']!=recorded['attempt']
            or meta['study']!=info['source'] or meta['sector']!=info['subject'] or info['receipt']!=recorded['complete_hash']
            or not meta['label']<=fold.DAY<meta['end_exclusive']<w.END or result['new_bytes']
            or info['active']!=list(ops.active(policy['choices'],info['method']))):
            raise ValueError('Mismatched benchmark, model or date')
        if j%2==0:
            folder,output=run.locations(info['source'],info['subject'])
            archive=storage.read(folder/'complete.json')
            current=folder/meta['label']
            expected=w.verify(current,meta['key'])
            forecast=output/meta['label']
            if (info['anchor'] not in archive['folds'] or
                info['anchor']!=[meta['label'],storage.file_hash(current/'manifest.json'),storage.file_hash(forecast/'manifest.json')]
                or expected['info']!=meta or expected['models']!=result['new_fits'] or expected['models']<=0 or
                storage.digest(expected['details'])!=result['details'] or fold.digest(forecast)!=result['proof']):
                raise ValueError('Changed original fold')
            reference=storage.digest([info,result['rows'],result['proof'],result['details'],result['new_fits']])
        elif reference!=storage.digest([info,result['rows'],result['proof'],result['details'],result['new_fits']]):
            raise ValueError('Forecast arrays differ')
        metrics=result['resources']
        data.append(dict(subject=case[0],method=case[1],mode=mode,attempt=attempt,source=recorded['attempt'],
                         date=meta['label'],end_exclusive=meta['end_exclusive'],rows=result['rows'],fits=result['new_fits'],
                         values=result['proof']['values'],sha256=result['proof']['hash'],wall_s=result['wall'],cpu_s=result['cpu'],
                         training_s=result['training_s'],prediction_s=result['prediction_s'],scratch_bytes=result['scratch_bytes'],
                         peak_mib=metrics['process_peak_working_set_bytes']/MIB,commit_mib=metrics['job_peak_commit_bytes']/MIB,
                         proof=storage.digest(result)))
    return data


def replay_text(examples):
    lines=['','## 同一个滚动节点从拟合到落盘','',
           '每次都在独立单线程进程中运行，使用覆盖 2024 年 11 月 29 日提前收盘的完整滚动节点。'
           '两侧均采用开盘半小时版本，只开关本次通过的计算优化。样本数、拟合明细和折外输出均与保存的原始结果一致。'
           '计时包括读取节点历史、拟合、模型读写、整段预测和结果保存，排除进程初始化和最后的校验。','',
           '| 训练对象 | 方法 | 折外股票日 | 耗时（秒） | 耗时变化 | CPU（秒） | 进程峰值（MiB） |',
           '|---|---|---:|---:|---:|---:|---:|']
    for a,z in zip(examples[::2],examples[1::2],strict=True):
        reversed_order=a['mode']=='after'
        if reversed_order:
            a,z=z,a
        label=a['subject'].removeprefix(view.HOLD)+(' 成分股' if a['subject'].startswith(view.HOLD) else ' 行业')
        method=a['method']+('（逆序复测）' if reversed_order else '')
        lines.append(f"| {label} | {method} | {a['rows']} | {a['wall_s']:.2f} → {z['wall_s']:.2f} | "
                     f"{z['wall_s']/a['wall_s']-1:+.1%} | {a['cpu_s']:.2f} → {z['cpu_s']:.2f} | "
                     f"{a['peak_mib']:.1f} → {z['peak_mib']:.1f} |")
    old,first,repeat,base=examples[-4:]
    if (old['sha256']!=base['sha256'] or old['date']!=base['date'] or old['method']!='backward'
        or [v['mode'] for v in (old,first,repeat,base)]!=['before','after','after','before']):
        raise ValueError('Unmatched order reversal')
    def average(a,b,k):
        return (a[k]+b[k])/2
    before=average(old,base,'wall_s')
    after=average(first,repeat,'wall_s')
    cpu=average(first,repeat,'cpu_s')/average(old,base,'cpu_s')-1
    lines+=['',f'反向递推首次耗时增加，交换先后顺序复测，表内仍按优化前到优化后排列。'
            f'两次平均耗时由 {before:.2f} 秒变为 {after:.2f} 秒（{after/before-1:+.1%}），平均 CPU 时间变化 {cpu:+.1%}。','',
            '此表的负数表示用时缩短。实测结果会受磁盘缓存和其他训练任务影响。它们用于检查实际计算与保存过程，不能视为整段历史的固定提速。'
            '样本量和方法不同，不能把单个节点等权加总。临时训练产物在核验后释放，不覆盖已有模型。[完整计时与预测校验值](folds.csv)']
    return lines


def inspect(args):
    old=prior_report(args.previous)
    policy=scope.roster(args.index,args.profile,args.serial,args.receipt)
    source=storage.read(view.index_location(args.index)/'spec.json')
    evidence=bench.verify(args.receipt,source['input']['binding'],args.profile)
    measures=bench.collect(evidence['configuration'],evidence['attempts'])
    if len(args.attempts)%2 or len(set(args.attempts))!=len(args.attempts):
        raise ValueError('Need distinct original and reopen pairs')
    with closing(sqlite3.connect((w.scope()/'research_trials.sqlite3').as_uri()+'?mode=ro',uri=True,timeout=40)) as db:
        runs=[applied(db,args,policy,*args.attempts[j:j+2]) for j in range(0,len(args.attempts),2)]
        examples=verify_replays(db,args.folds,runs,policy)
    methods={n for item in runs for n in ops.active(policy['choices'],item['method'])}
    names={r['subject'] for r in runs}
    if (methods!=set(ops.STEPS) or len({item['fit'] for item in runs})!=len(runs) or
            not names.intersection(view.SECTORS) or not any(n.startswith(view.HOLD) for n in names)):
        raise ValueError('Insufficient live adoption coverage')
    spec=dict(protocol=RULE,protocol_id=storage.digest(RULE),weight=.5,code=w.pipeline._implementation(*CODE),
              fit_identity={r['subject']+'/'+r['method']:r['fit'] for r in runs},
              input=dict(receipt=args.receipt,policy=policy,runs=runs,examples=examples,measures=evidence['evidence'],
                         prior=args.previous,prior_sha256=old,measurement_attempts=evidence['attempts']))
    return spec,evidence,measures,runs


def table(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def render(tmp,key,spec,evidence,benchmarks,runs):
    pairs=[]
    observations=0
    for j,i in enumerate(ops.STEPS):
        a,z=benchmarks[2*j:2*j+2]
        check=bench.assess(a,z)
        observations+=a['proof']['values']
        for offset,item in enumerate((a,z)):
            state=item['resource']
            pairs.append(dict(round=i,operation=TITLE[i],mode=('before','after')[offset],
                         attempt=evidence['attempts'][2*j+offset],rows=item['rows'],short=item['short'],
                         repeats=bench.REPEAT[i],wall_s=item['wall'],cpu_s=item['cpu'],
                         working_mib=state['process_peak_working_set_bytes']/MIB,commit_mib=state['job_peak_commit_bytes']/MIB,
                         temporary_mib=item['allocated']/MIB,sha256=item['proof']['hash'],values=item['proof']['values'],
                         accepted=check['approved'],wall_seconds=json.dumps(item['times']),cpu_seconds=json.dumps(item['process_times'])))
    table(tmp/'benchmarks.csv',pairs)
    table(tmp/'training.csv',runs)
    table(tmp/'folds.csv',spec['input']['examples'])
    route=spec['input']['policy']
    sectors=[n for n in route['subjects'] if n in view.SECTORS]
    pools=[n.removeprefix(view.HOLD) for n in route['subjects'] if n.startswith(view.HOLD)]
    text=['# T4 第 13 至 17 轮计算效率核对','',
          f'五项局部计算都通过了预设的等价与资源检查。优化前后合计核对 {observations:,} 个输出值，数组形状、类型和字节内容均一致。'
          f'整折耗时的变化小于局部测试，反向递推首测变慢，复测也保留在下表。下方列出已完成训练与复开的 {len(runs)} 项记录。','',
          '## 相同工作量的局部耗时与内存','',
          '| 轮次与环节 | 中位耗时（秒） | 缩短 | 进程峰值（MiB） | 单次临时分配峰值（MiB） |',
          '|---|---:|---:|---:|---:|']
    for a,z in zip(pairs[::2],pairs[1::2]):
        text.append(f"| {a['round']} {a['operation']} | {a['wall_s']:.3f} → {z['wall_s']:.3f} | "
                    f"{1-z['wall_s']/a['wall_s']:.1%} | {a['working_mib']:.1f} → {z['working_mib']:.1f} | "
                    f"{a['temporary_mib']:.2f} → {z['temporary_mib']:.2f} |")
    text+=['',f"每组使用 2024 年 11 月 XLK 的同一批 {benchmarks[0]['rows']} 个股票交易日，其中 {benchmarks[0]['short']} 个为提前收盘日。"
           '第 17 轮使用 2024 年 10 月 4 日节点的已保存模型。每个版本独立单线程运行，先预热，再记录 7 次耗时并取中位数。'
           '第 13 至 17 轮每次分别重复 16、5、2、1、2 遍。时间只含指定计算。各轮任务不同，不能把节省的百分比相加或外推到全部训练。','',
           '进程峰值为 Windows 工作集高水位。单次临时分配由 tracemalloc 在计时之外测量，表示可追踪内存，包含输出数组，不能代替全机 RAM。'
           '验收要求输出一致、耗时最多增加 8%、工作集及作业提交峰值各最多增加 16 MiB、可追踪分配最多增加 1 MiB。'
           '同时要求 CPU 时间至少减少 2%，或其中一种内存峰值至少减 4 MiB 且 CPU 时间最多增加 5%。','',
           *replay_text(spec['input']['examples']),'','## 新版本完整训练与复开','',
           '| 训练对象 | 方法 | 涉及轮次 | 股票交易日 | 有拟合的节点 / 全部节点 | 拟合次数 | 秒 | 峰值 MiB | 首次 / 复开编号 |',
           '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for r in runs:
        name=r['subject']
        label=name[5:]+' 成分股' if name.startswith(view.HOLD) else name+' 行业'
        text.append(f"| {label} | {r['method']} | {r['active']} | {r['stock_days']:,} | {r['with_fit']} / {r['origins']} | "
                    f"{r['fits']:,} | {r['elapsed_s']:.1f} | {r['working_mib']:.1f} | {r['attempt']} / {r['reopened']} |")
    text+=['','各组完成记录都与原始训练身份、折数、模型数和代码版本相符。复开没有新增拟合、预测块或写入训练产物。'
           '不同方法保存的子模型数量差异很大，次数不能用作进度权重。实际作业耗时包含读取、拟合、预测和保存，未做整套重训的旧版计时。','',
           '## 使用范围','',
           '按首次基准登记时是否已启动分组，已开训的整个组继续使用原版本，避免混合签名。新版本适用于行业 '
           +'、'.join(sectors)+' 以及下列 '+str(len(pools))+' 个 ETF 的成分股池。','',
           '、'.join(pools)+'。这里只表明适用范围，完成情况以上表及训练登记为准。','',
           '维持 34 组候选特征、买卖方向、数量、抽样步长和逐分钟执行判断。仅用 2026 年前已暴露的开发段，'
           '美东 09:59 起判断，正常情形最早 10:00 成交。需要完整 30 根已知分钟线的方法沿用等待期。'
           '未读取正式测试观测，未接账户。资源核对无法证明交易收益或给出可用资金规模。','',
           '[十次基准与校验值](benchmarks.csv) · [训练和复开凭据](training.csv) · '
           +f"[前十二轮的核对](../{spec['input']['prior']}/resources.md)",'',
           '使用配置 `'+spec['input']['receipt']+'`。']
    (tmp/'resources.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    w.seal(tmp,key,profile=spec['input']['receipt'],rounds=list(ops.STEPS),runs=len(runs),values=observations)


def execute(args):
    spec,evidence,measures,runs=inspect(args)
    with study.track(w.scope(),'evaluation',spec,planned_fit=runs[0]['fit'],weight=.5) as trial:
        out=w.path('analysis','reports',trial.key)
        with single_writer(w.path('training','locks',trial.key,'analysis')):
            made=storage.publish(out,lambda tmp:render(tmp,trial.key,spec,evidence,measures,runs))
            meta=w.verify(out,trial.key)
        trial.result=dict(report=trial.key,files=meta['files'],new_fits=0,new_bytes=storage.tree_bytes(out) if made else 0)
        w.emit('resources',attempt=trial.attempt,key=trial.key,new_bytes=trial.result['new_bytes'],runs=meta['runs'])


if __name__=='__main__':
    p=ArgumentParser()
    for name in ('index','profile','serial','receipt','previous'):
        p.add_argument(name)
    p.add_argument('attempts',type=int,nargs='+')
    p.add_argument('--folds',type=int,nargs=len(ORDER),required=True)
    execute(p.parse_args())
