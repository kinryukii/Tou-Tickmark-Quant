"""Evidence of the 12 T4 engineering comparisons and their actual use. No training or selection."""
from argparse import ArgumentParser
from contextlib import closing
import csv,json,sqlite3
from . import (storage,study,t4_wide as w,t4_wide_run as run,t4_wide_book as book,
               t4_tech_clock as clock,t4_tech_cost_report as base,t4_tech_cache as cache,
               t4_tech_fills as fills,t4_tech_fund_run as fund,t4_tech_views as view)
from .t4_sector import single_writer

RULE=dict(target='T4',stage='verify measured resource use and full fit adoption at open+30',
          cutoff_exclusive=w.END,opening=clock.POLICY,
          scope='engineering only; compare identical work within each measurement, no test or model selection',
          units='seconds elapsed, single process peak working set in MiB')
MIB=2**20
ORDER=('cost','original','bounded','application','cache','security','sector','holding','fund')
CODE=('t4_tech_application','t4_tech_cost_report','t4_tech_fills','t4_tech_cache','t4_tech_fund_run')


def evidence(numbers):
    if len(set(numbers))!=len(ORDER):
        raise ValueError('Distinct primary attempts required')
    studies={}
    with closing(sqlite3.connect((w.scope()/'research_trials.sqlite3').as_uri()+'?mode=ro',uri=True)) as db:
        for role,i in zip(ORDER,numbers,strict=True):
            stage='evaluation' if role in ORDER[:4] else 'fit'
            row=db.execute("""SELECT d.id,d.spec,a.result FROM attempts a JOIN designs d ON a.design_id=d.id
                   WHERE a.id=? AND a.status='completed' AND d.stage=? AND json_extract(d.spec,'$.protocol.target')='T4'
                   AND json_extract(d.spec,'$.protocol.cutoff_exclusive')=?""",(i,stage,w.END)).fetchone()
            if not row:
                raise ValueError('Unverified source '+role)
            key,raw,receipt=row
            spec,r=json.loads(raw),json.loads(receipt)
            if (key!=storage.digest(dict(stage=stage,spec=spec)) or r['new_bytes']<=0 or
                    (stage=='evaluation' and (key!=r['report'] or r['new_fits']!=0))):
                raise ValueError('Missing primary receipt')
            if stage=='evaluation':
                folder=w.path('analysis','reports',key)
                meta=w.verify(folder,key)
                if role=='cost':
                    if spec['protocol']!=base.RULE or meta['files']!=r['files']:
                        raise ValueError('Mismatched first ten rounds')
                elif (meta['source']!=spec['input']['links'] or meta['clock']!=clock.POLICY
                      or any(meta[k]!=r[k] for k in ('plans','aggregates'))):
                    raise ValueError('Unknown timing evidence')
            studies[role]=(spec,r)
    return studies


def verify_timings(a,b,c):
    sa,x=a
    sb,y=b
    sc,z=c
    if (sa['input']!={k:v for k,v in sb['input'].items() if k!='baseline'} or
        sa['fit_identity']!=sb['fit_identity'] or sb['input']['baseline']!=x['report'] or
        y['reference']!=x['report'] or x['aggregates']!=y['aggregates'] or x['plans']!=y['plans'] or
        x['subject']!='XLK' or x['group']!='intraday' or y['subject']!=x['subject'] or
        z['subject']!=view.ALL or z['group']!='individual' or sc['code']!=sb['code'] or
        any(s['protocol'].get('block')!=fills.BATCH for s in (sb,sc))):
        raise ValueError('Different first-fill populations or missing paired validation')


def verify_fit(role,s,r,profile,serial,grids):
    g=s['protocol']['family']
    projection=s['input']['projection']
    name=projection['name']
    opt=projection['optimizer']
    valid=dict(holding=name.startswith(view.HOLD) and g=='intraday',
               fund=name.startswith(view.ETF) and g in cache.PHASES,
               sector=name in view.SECTORS and g=='context',security=name==view.ALL and g=='individual')
    if (not valid[role] or s['input']['scope']!='full' or s['protocol']['opening']!=clock.POLICY or
        projection['opening']!=clock.POLICY or r['fit']!=run.key_for(s) or r['new_fits']<=0 or
        list(r['by_sector'])!=[name] or opt['compute']['profile']!=profile or
        opt['compute']['opening']!=[1,2,3,4,6] or opt['storage']['bin_profile']!=serial or
        not opt['storage']['use_bins'] or opt.get('grid_cache')!=grids):
        raise ValueError('Wrong training identity or optimizer')
    row=r['by_sector'][name]
    p=run.locations(r['fit'],name)[0]/'complete.json'
    data=storage.read(p)
    if (data['sector']!=name or data['design']!=r['fit'] or data['fits']!=row['saved_fits'] or
        len(data['folds'])!=row['origins'] or row['new_training_blocks']!=row['origins'] or
        not data['folds'] or data['folds'][-1][0]!='terminal' or
        any(f[0]>=w.END for f in data['folds'][:-1])):
        raise ValueError('Unconfirmed original fit')
    return dict(scope=name,method=g,folds=row['origins'],fits=r['new_fits'],seconds=r['resources']['elapsed_s'],
                peak_mib=r['resources']['process_peak_working_set_bytes']/MIB,written_mib=r['new_bytes']/MIB,
                fit=r['fit'],manifest=storage.file_hash(p))



def inspect(studies):
    top,earlier=studies['cost']
    profile,serial=map(top['input'].get,('profile','serial'))
    verify_timings(*(studies[k] for k in ORDER[1:4]))
    fit=top['fit_identity']['reference']
    if (studies['original'][0]['fit_identity']!={'intraday':fit} or
        studies['application'][0]['fit_identity']!={'individual':studies['security'][1]['fit']}):
        raise ValueError('Different source models')
    cert,result=studies['cache']
    ref=cert['input']
    idx=ref['index']
    cachekey=result['key']
    if (not result['accepted'] or fund.validate(idx,profile,cachekey)!=serial or
        storage.read(cache.location(cachekey)/'proof.json')['spec']!=cert):
        raise ValueError('Missing verified ETF memory budget')
    measures=base.load_trials(ref['receipts'])
    if not cache.compare(*measures):
        raise ValueError('Unverified memory gain')
    expected=dict(receipt=cachekey,limit=cache.LIMIT,phases=list(cache.PHASES),default=view.BUDGET)
    rows=[]
    for role in ORDER[5:]:
        spec,r=studies[role]
        if spec['input']['projection']['index']!=(idx if role=='fund' else studies['application'][0]['input']['ref']['index']):
            raise ValueError('Different projection')
        rows.append(verify_fit(role,spec,r,profile,serial,expected if role=='fund' else None))
    return rows,measures


def differences(n,name,a,b):
    pre,post=[x['resources']['process_peak_working_set_bytes']/MIB for x in (a,b)]
    start,end=[x['wall'] if n==12 else x['resources']['elapsed_s'] for x in (a,b)]
    return dict(round=n,operation=name,seconds_before=start,seconds_after=end,time_saved=1-end/start,
                peak_working_mib_before=pre,peak_working_mib_after=post,peak_saved=1-post/pre)


def write(tmp,key,studies,numbers,rows,measures):
    summary=studies['cost'][1]['report']
    original,changed,used=[studies[k][1] for k in ORDER[1:4]]
    before,after=measures
    prior=w.path('analysis','reports',summary)
    with (prior/'compute.csv').open(encoding='utf-8-sig') as stream:
        parsed=list(csv.DictReader(stream))
    if [int(x['round']) for x in parsed]!=[1,2,3,4,5,6,10]:
        raise ValueError('Missing compute trial')
    extra=[differences(11,'分批核对首笔成交',original,changed),
           differences(12,'单只 ETF 短窗口缓存',before,after)]
    book.csvfile(tmp/'incremental.csv',extra)
    book.csvfile(tmp/'applied.csv',[dict(attempt=n,**x) for n,x in zip(numbers[5:],rows,strict=True)])
    text=['# T4 半小时成交研究 · 十二轮效率实测','',
      '逐轮比较相同任务的耗时、内存和校验状态。', '',
      '## 同一工作量下的前后对照','',
      '| 轮次 | 任务 | 时间，秒 | 耗时减少 | 进程峰值，MiB | 峰值减少 | 采用 |',
      '|---:|---|---:|---:|---:|---:|:---:|']
    for x in [*parsed,*extra]:
        pre,post=[float(x['peak_working_mib_'+s]) for s in ('before','after')]
        text.append(f"| {x['round']} | {x['operation']} | {float(x['seconds_before']):.4f} → {float(x['seconds_after']):.4f} | "
            f"{float(x['time_saved']):.1%} | {pre:.1f} → {post:.1f} | {1-post/pre:.1%} | "
            f"{'否' if x.get('admitted')=='False' else '是'} |")
    text+=['','负值表示增加。第 7 至 9 轮比较文件读写与还原，不以体积推算 RAM。'
           f"[前十轮含模型读写明细](../{summary}/performance.md)。",'',
           f"第 11 轮对照同一批 XLK 的 {original['plans']:,} 笔计划。每批最多 {fills.BATCH} 个证券日，"
           f"首笔成交表和逐分钟统计逐字节一致。已用于 {used['plans']:,} 笔逐股计划。"
           f"[XLK 核对凭据](../{changed['report']}/timing.md) · [逐股核对](../{used['report']}/timing.md)。",'',
           f"第 12 轮在 {before['asset']} 的 {len(cache.MONTHS)} 个月中按固定次序访问 {before['days']:,} 个交易日，"
           f"共 {before['rows']:,} 次，调整前后均实际读取 {before['reads']:,} 次。"
           f"缓存上限从 {view.BUDGET/MIB:g} 降到 {cache.LIMIT/MIB:g} MiB，读取内容校验一致。"
           f"计时取预热后三次的中位数，CPU 时间从 {before['cpu']:.4f} 到 {after['cpu']:.4f} 秒。"
           '单项处理的耗时变化不能外推到整轮训练。','',
           '## 新口径下已完成的训练实例','',
           '| 对象 | 方法 | 更新次数 | 参数拟合数 | 耗时，秒 | 进程峰值，MiB | 写入，MiB |',
           '|---|---|---:|---:|---:|---:|---:|']
    names=dict(individual='逐股岭回归',context='日频特征组合',intraday='盘中双轮')
    for x in rows:
        text.append(f"| {x['scope']} | {names.get(x['method'],x['method'])} | {x['folds']} | {x['fits']:,} | "
                    f"{x['seconds']:.1f} | {x['peak_mib']:.1f} | {x['written_mib']:.1f} |")
    text+=['','上表只列核对过完整训练记录的实例，含最后一次拟合。不同对象的数据规模和重估成本不同，不能相互当作加速对照。'
           '工作集为单个进程的峰值。并发总占用取决于同时运行的阶段。原已启动的科技主批次保留启动时的计算设置。','',
           '仅统计早于 2026 年的已暴露开发期。未使用测试观测、账户或实盘执行。'
           '本报告不评估收益，最低可执行资金尚未测定，目前无建议使用金额。','',
           '[第 11 和 12 轮数据](incremental.csv) · [训练编号及校验值](applied.csv)','',
           '来源试验依次为 '+ '、'.join(str(n) for n in numbers)+'。']
    (tmp/'resources.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    w.seal(tmp,key,attempts=numbers,rounds=12,runs=len(rows))


def execute(numbers):
    studies=evidence(numbers)
    rows,measures=inspect(studies)
    fit=studies['fund'][1]['fit']
    spec=dict(protocol=RULE,protocol_id=storage.digest(RULE),weight=.5,
         fit_identity={k:studies[k][1]['fit'] for k in ORDER[5:]},
         input=dict(attempts=numbers,receipts=storage.digest(studies),runs=rows,measurements=storage.digest(measures)),
         code=w.pipeline._implementation(*CODE))
    with study.track(w.scope(),'evaluation',spec,planned_fit=fit,weight=.5) as trial:
        out=w.path('analysis','reports',trial.key)
        with single_writer(w.path('training','locks',trial.key,'analysis')):
            made=storage.publish(out,lambda tmp:write(tmp,trial.key,studies,numbers,rows,measures))
            meta=w.verify(out,trial.key)
        trial.result=dict(report=trial.key,files=meta['files'],new_fits=0,new_bytes=storage.tree_bytes(out) if made else 0)
        w.emit('resources',attempt=trial.attempt,key=trial.key,new_bytes=trial.result['new_bytes'])


if __name__=='__main__':
    p=ArgumentParser()
    for name in ORDER:
        p.add_argument(name,type=int)
    execute(list(vars(p.parse_args()).values()))
