"""Index the independent T4 development reports with their original cohorts and clocks.
No inference across reports. A row with forecasts but no model counts as unfitted.
"""
from argparse import ArgumentParser
from collections import Counter
from types import SimpleNamespace
from pathlib import Path
import json,os
from . import (storage,study,t4_tech_clock as clock,t4_tech_views as view,t4_tech_universe as plan,
               t4_tech_inputs as themes,t4_tech_dispatch as dispatch,t4_tech_digest as fixed,
               t4_wide as w,t4_wide_run as run,t4_wide_book as book,t4_wide_report as prior)
from .t4_sector import single_writer
from . import t4_tech_rounds as rounds

RULE=dict(target='T4',stage='T4 opening coverage, training identities and separate decision grids',
          cutoff_exclusive=w.END,opening=clock.POLICY,
          purpose='Describe registered results with their original eligibility and uncertainty. No refitting or reselection.',
          limits='Development only. Keep supplement and fixed comparisons separate. No additive inference on overlap.')
SOURCES={
 'stocks':('股票和成分股样本','coverage.md'),'funds':('基金样本与同单上限','funds.md'),
 'change':('补充行情覆盖变化','changes.md'),'issuer':('逐股与特征视图','opening.md'),
 'first_industry':('首批行业同单明细','paired.csv'),'first_hold':('首批持仓池同单明细','paired.csv'),
 'themes':('科技同单对照','opening.md'),
 'sample':('科技三类抽样方法','opening.md'),'instruments':('基金本身','opening.md'),
 'original':('前十二轮计算','resources.md'),'runtime':('第 13 至 17 轮计算','resources.md'),
 'cost':('本次十轮计算','resources.md'),'pairs':('其他行业及成分股同单对照','opening.md'),
 'supplement':('补充源独立重跑','opening.md'),'technology':('科技母行业和主题','report.md'),
 'equity':('其他行业和基金成分股','opening.md')}
PHASES=set(plan.FAMILIES)
TECH={view.P,*themes.THEMES}


def source(db,n,role):
    title,entry=('第 28 至 32 轮计算','resources.md') if role=='extension' else SOURCES[role]
    row=db.execute("""SELECT d.id,d.stage,d.spec,json_extract(a.result,'$.new_bytes') FROM attempts a
        JOIN designs d ON d.id=a.design_id WHERE a.id=? AND a.status='completed'
        AND json_extract(d.spec,'$.protocol.target')='T4' AND json_extract(a.result,'$.new_fits')=0
        AND coalesce(json_extract(d.spec,'$.protocol.cutoff_exclusive'),json_extract(d.spec,'$.protocol.cutoff'))=?""",
        (n,w.END)).fetchone()
    if not row:
        raise ValueError('Missing completed development result for '+role)
    uid,stage,raw,size=row
    spec=json.loads(raw)
    p=spec['protocol']
    if (not size or storage.digest(dict(stage=stage,spec=spec))!=uid or
        ((p.get('opening') or p.get('clock'))!=clock.POLICY if role!='technology' else p.get('first_minute')!=clock.FIRST)):
        raise ValueError('Invalid source or opening '+role)
    again=db.execute("""SELECT id FROM attempts WHERE design_id=? AND id>? AND status='completed'
            AND json_extract(result,'$.new_fits')=0 AND json_extract(result,'$.new_bytes')=0 ORDER BY id LIMIT 1""",
            (uid,n)).fetchone()
    first=role in ('first_industry','first_hold')
    folder=w.path('results','cards',uid) if first else w.path('analysis','reports',uid)
    meta=w.verify(folder,uid)
    if first:
        details=meta['coverage']
        name=details['cohort']
        if (p['stage']!=fixed.rel.POLICY['stage'] or spec['protocol_id']!=storage.digest(fixed.rel.POLICY) or
            details['focal']!=view.ALL or details['reference']!=name or
            (name not in set(w.SECTORS)-{view.P} if role=='first_industry' else not name.startswith(view.HOLD))):
            raise ValueError('Different individual comparison source')
    if (not again or entry not in meta['files'] or meta.get('clock',clock.POLICY)!=clock.POLICY):
        raise ValueError('Report not verified '+role)
    return SimpleNamespace(number=n,key=uid,role=role,folder=folder,meta=meta,data=spec['input'],spec=spec,
            link=dict(role=role,title=title,first=n,reopened=again[0],report=uid,file=entry,
                      sha256=storage.file_hash(folder/'manifest.json')))


def references(db,numbers):
    if len(numbers)!=len(SOURCES) or len(set(numbers))!=len(numbers):
        raise ValueError('Provide distinct report attempts in the published order')
    r={k:source(db,n,k) for k,n in zip(SOURCES,numbers)}
    if (r['stocks'].data['index']!=r['equity'].data['keys'][0] or
        r['stocks'].data['binding']!=r['technology'].data['binding'] or
        any(r[k].data['index']!=r['stocks'].data['index'] for k in ('first_industry','first_hold')) or
        r['funds'].data['binding']!=r['technology'].data['binding'] or
        r['funds'].data['stock']!=r['stocks'].key or r['funds'].data['index']!=r['instruments'].data['key'] or
        len(r['sample'].meta['inputs'])!=len(TECH) or r['original'].meta['rounds']!=12 or
        r['runtime'].meta['rounds']!=list(range(13,18)) or r['cost'].meta['summary']['rounds']!=10 or
        r['change'].data['report']!=r['funds'].key or r['change'].data['index']!=r['supplement'].data['key'] or
        r['original'].key!=r['runtime'].data['prior'] or r['cost'].data['previous']!=r['runtime'].key or
        r['runtime'].data['receipt']!=r['equity'].data['keys'][-1] or r['cost'].data['keys']!=r['equity'].data['keys'] or
        r['equity'].data['mode']!='stocks' or r['instruments'].data['mode']!='instruments' or
        r['supplement'].data['mode']!='supplement' or r['technology'].meta['first_minute']!=clock.FIRST):
        raise ValueError('Inconsistent stock, ETF or implementation references')
    return r


def decisions(report):
    if report.role=='technology':
        filenames=('parent_industry.csv','industry.csv')
    else:
        filenames=('decisions.csv',)
    for file in filenames:
        for row in prior.verified_rows(report.folder,file):
            name=row.get('theme') or row['sector']
            if report.role=='equity':
                label=prior.NAMES.get(name,name.removeprefix(view.HOLD)+' 成分股')
            else:
                label=row['name']
            # Use one schema. A terminal candidate list does not identify the inputs used at all dates.
            yield dict(source=report.role,subject=name,name=label,
                **{k:v for k,v in row.items() if k not in ('sector','name','theme','theme_cn')})


def families(report):
    if report.role=='sample':
        for ref in report.meta['inputs']:
            if ref['group']!='sampled' or set(ref['fit'])!={'sequence','forest','pairedseq'}:
                raise ValueError('Different supplemental methods')
            for m,uid in ref['fit'].items():
                yield ref['subject'],m,uid,None
    elif report.role=='technology':
        for filename in ('parent_families.csv','families.csv'):
            for x in prior.verified_rows(report.folder,filename):
                yield x['theme'],x['group'],x['fit'],int(x['parameters_or_fits'])
    else:
        for x in prior.verified_rows(report.folder,'families.csv'):
            yield x['sector'],x['group'],x['design'],int(x['saved_fits'])


def record(db,job,role,subject,method,fit,expected,projection):
    # A prefix timing trial shares the real fit key. Only the complete series
    # publishes a by-sector receipt, including when every fold was ineligible.
    tech=role in ('technology','sample')
    folder=view.P if tech else subject
    row=db.execute("""SELECT a.id,json_extract(d.spec,'$.input.projection.index'),
           json_extract(d.spec,'$.input.projection.binding'),json_extract(d.spec,'$.input.projection.name'),
           json_extract(d.spec,'$.input.projection.theme'),json_extract(d.spec,'$.input.runtime_checks'),
           json_extract(a.result,'$.by_sector'),json_extract(a.result,'$.resources')
           FROM attempts a JOIN designs d ON d.id=a.design_id WHERE d.id=? AND d.stage='fit'
           AND a.status='completed' AND json_extract(d.spec,'$.protocol.target')='T4'
           AND json_extract(d.spec,'$.protocol.cutoff_exclusive')=? AND json_extract(d.spec,'$.protocol.family')=?
           AND json_extract(d.spec,'$.protocol.opening.first_decision')=29 AND json_extract(d.spec,'$.input.scope')='full'
           AND json_extract(d.spec,'$.protocol.stage')=?
           AND json_extract(a.result,'$.fit')=d.id AND json_type(a.result,'$.by_sector')='object'
           ORDER BY a.id LIMIT 1""",
           (fit,w.END,method,dispatch.FIT_STAGE)).fetchone()
    if not row:
        raise ValueError('Missing original model '+fit)
    attempt,idx,binding,name,theme,checks,by,res=row
    if ((binding,theme) if tech else (idx,name))!=(projection,subject):
        raise ValueError('Disjoint training cohort')
    saved=json.loads(by)[folder]
    resources=json.loads(res)
    path=run.locations(fit,folder)[0]/'complete.json'
    series=storage.read(path)
    if (series['sector']!=folder or series['design']!=fit or series['folds'][-1][0]!='terminal' or
        any(x[0]>=w.END for x in series['folds'][:-1]) or series['fits']!=saved['saved_fits'] or
        series['days']!=saved['forward_stock_days'] or series['eligible']!=saved['has_fit'] or
        len(series['folds'])!=saved['origins'] or expected is not None and expected!=series['fits']):
        raise ValueError('Incomplete or changed chronological model '+fit)
    return dict(study=job,source=role,subject=subject,method=method,attempt=attempt,fit=fit,
        origins=saved['origins'],eligible=saved['has_fit'],fits=saved['saved_fits'],days=series['days'],
        operations=','.join(str(i) for i,key in json.loads(checks or '[]')),
        first_complete_seconds=resources['elapsed_s'],working_mib=round(resources['process_peak_working_set_bytes']/2**20,2),
        commit_mib=round(resources['job_peak_commit_bytes']/2**20,2),training_bytes=saved['training_bytes'],
        result_bytes=saved['result_bytes'],manifest_sha256=storage.file_hash(path))


def full_inventory(records,orders,expected):
    fit_ids=set()
    keys=set()
    for x in records:
        k=(x['study'],x['subject'],x['method'])
        if k in keys or x['fit'] in fit_ids:
            raise ValueError('Repeated job or model')
        keys.add(k)
        fit_ids.add(x['fit'])
    wanted={(grid,n,f) for grid,subjects in expected.items() for n in subjects for f in PHASES}
    wanted.add(('main',view.ALL,'individual'))
    if keys!=wanted:
        raise ValueError('Missing or additional historical method')
    directions=[('supplement' if x['source']=='supplement' else 'main',x['subject'],x['direction']) for x in orders]
    if (len(set(directions))!=len(directions) or
        set(directions)!={(grid,n,d) for grid,subjects in expected.items() for n in subjects for d in ('买入','卖出')}):
        raise ValueError('Missing or repeated buy/sell decision')
    return len(keys)


def paired_evidence(r,trained):
    total=set()
    themes_checked=set()
    for role in ('first_industry','first_hold','themes','pairs'):
        src=r[role]
        if role in ('first_industry','first_hold'):
            # These verified comparisons were stored as individual cards, never in a summary.
            items=[dict(group=fixed.PAIRS,key=src.key,subject=src.meta['coverage']['cohort'],
                        fit=src.spec['fit_identity'],proof=src.link['sha256'])]
        else:
            items=src.meta['inputs']
        for origin in items:
            if origin['group']!=fixed.PAIRS:
                continue
            name=origin['subject']
            folder=w.path('results','cards',origin['key'])
            verified=w.verify(folder,origin['key'])
            info=verified['coverage']
            if (verified['clock']!=clock.POLICY or info['cohort']!=name or
                storage.file_hash(folder/'manifest.json')!=origin['proof'] or
                origin['fit']!={n:trained[n,'individual' if n==view.ALL else 'context']
                                for n in (info['reference'],info['focal'])}):
                raise ValueError('Mismatched paired scopes')
            if info['focal']==view.ALL:
                if info['reference']!=name or info['unmatched_in_cohort'] or name in total:
                    raise ValueError('Incomplete issuer cross-check')
                total.add(name)
            elif info['reference']==view.P and info['focal']==name and name not in themes_checked:
                themes_checked.add(name)
            else:
                raise ValueError('Different comparison')
    return total,themes_checked


def collect(db,r):
    results=[]
    orders=[]
    stock=r['stocks']
    issuer=r['equity'].data['separate']
    meta=next(x for x in stock.meta['summary'] if x['subject']==view.ALL)
    if ((issuer['tickers'],issuer['stock_days'],issuer['plans'])!=(meta['n_assets'],meta['score_days'],meta['plans']) or
        not any(ref['key']==issuer['cards'] and ref['fit']=={'individual':issuer['fit']} for ref in r['issuer'].meta['inputs'])):
        raise ValueError('Changed issuer scope')
    for role,projection in (('technology',stock.data['binding']),('sample',stock.data['binding']),
                            ('equity',stock.data['index']),('instruments',r['funds'].data['index']),
                            ('supplement',r['change'].data['index'])):
        job='supplement' if role=='supplement' else 'main'
        results.extend(record(db,job,role,n,m,key,saved,projection) for n,m,key,saved in families(r[role]))
        if role!='sample':
            orders.extend(decisions(r[role]))
    results.append(record(db,'main','issuer',view.ALL,'individual',issuer['fit'],issuer['fits'],stock.data['index']))
    funds=set(r['instruments'].meta['links'])
    hold={view.HOLD+k.removeprefix(view.ETF) for k in funds}
    pool=set(w.SECTORS)|set(themes.THEMES)|hold
    subset=set(r['supplement'].meta['links'])
    if (len(funds)!=27 or len(pool)!=47 or len(subset)!=4 or not subset<=funds or
        not all(k.startswith(view.ETF) for k in funds) or
        set(r['equity'].meta['links'])!=pool-TECH or len(PHASES)!=15 or
        set(r['technology'].meta['verified'])!=set(themes.THEMES)):
        raise ValueError('Changed universe')
    scope=dict(main=pool|funds,supplement=subset)
    full_inventory(results,orders,scope)
    trained={(x['subject'],x['method']):x['fit'] for x in results if x['study']=='main'}
    if paired_evidence(r,trained)!=(pool,set(themes.THEMES)):
        raise ValueError('Missing cross-group evidence')
    return results,orders


def extension_evidence(report,previous,results):
    # Bind the additional cost evidence to the same stock input and the original ten rounds.
    from . import t4_tech_rounds_report as extra
    if (report.data['keys']!=previous.data['keys'] or report.data['previous']!=previous.link or
        report.spec['protocol_id']!=storage.digest(extra.RULE) or
        storage.digest(report.spec['protocol'])!=report.spec['protocol_id'] or
        report.meta['summary']['rounds']!=len(rounds.ADDITIONAL) or report.meta['links']!=report.data['links']):
        raise ValueError('Mismatched resource extension')
    deployed={x['phase']:x['steps'].split(',') for x in prior.verified_rows(report.folder,'combined.csv')}
    seen={}
    for r in results:
        steps=r['operations'].split(',')
        if not any(str(i) in steps for i in rounds.ADDITIONAL):
            continue
        if (r['study']!='main' or r['source']!='equity' or
            steps!=deployed.get(r['method'],[])[:len(steps)]):
            raise ValueError('Unverified additional operations on '+r['fit'])
        seen[r['subject']+'/'+r['method']]=r['fit']
    if not report.spec['fit_identity'] or any(seen.get(k)!=v for k,v in report.spec['fit_identity'].items()):
        raise ValueError('Unmatched resource rollout')


def findings(results,orders):
    metrics={}
    for role in ('main','supplement'):
        rows=[x for x in results if x['study']==role]
        used=[set(map(int,x['operations'].split(','))) for x in rows if x['operations']]
        metrics[role]=dict(methods=len(rows),nonempty=sum(x['fits']>0 for x in rows),empty=sum(x['fits']==0 for x in rows),
              origins=sum(x['origins'] for x in rows),fitted_origins=sum(x['eligible'] for x in rows),
              changed=len(used),prior_changed=sum(not op.isdisjoint(rounds.PRIOR) for op in used),
              extra_changed=sum(not op.isdisjoint(rounds.ADDITIONAL) for op in used),
              training_bytes=sum(x['training_bytes'] for x in rows),result_bytes=sum(x['result_bytes'] for x in rows))
    metrics['verdicts']={section:dict(Counter(x['conclusion'] for x in orders if x['source']==section))
                        for section in ('technology','equity','instruments','supplement')}
    return metrics


def save(folder,uid,r,results,orders,metrics):
    refs=[item.link for item in r.values()]
    for filename,data in (('training.csv',results),('directions.csv',orders),('sources.csv',refs)):
        book.csvfile(folder/filename,data)
    base=metrics['main']
    extra=metrics['supplement']
    stock=r['stocks'].meta
    full=next(x for x in stock['summary'] if x['subject']==view.ALL)
    held=next(x for x in stock['summary'] if x['subject']=='any_etf')
    etf=r['funds'].meta['summary']
    cost=r['cost'].meta['summary']
    changes=r['change'].meta['summary']
    def link(role):
        item=r[role]
        rel=Path(os.path.relpath(item.folder/item.link['file'],folder)).as_posix().replace(' ','%20')
        return f"[{item.link['title']}]({rel})"
    lines=['# T4 · 开盘半小时后的买卖执行','',
        f"主批次完成 {base['methods']:,} 项训练记录，其中 {base['nonempty']:,} 项有拟合、{base['empty']:,} 项各节点均无拟合。"
        f"另外四只基金用补充行情独立重跑了 {extra['methods']} 项，其中 {extra['nonempty']} 项有拟合。"
        '补充组和原比较可能是同一笔计划，不能合计为新增订单。','',
        '研究的决定是交易计划何时启动。股票或基金、买卖方向与股数事先确定。'
        '美东正常交易日 09:59 起每分钟比较立即启动与继续等候，常规最早 10:00 尝试成交，压力情形最早 10:01。'
        '每单只启动一次，成交窗口五分钟，最迟在收盘前七分钟启动。允许部分成交、零成交与证据缺失。','',
        '## 范围与判定','',
        '11 个行业、9 个科技主题、27 个按历史持仓建立的成分股组和 27 只基金本身各有 15 类方法。'
        '逐股模型另列一项，按证券和买卖方向独立拟合。末次全历史双轮拟合单独保存在各组报告中。','',
        '| 研究范围 | 买卖方向数 | 通过历史门槛 | 仅点估计达标 | 未达标 | 证据不足 |',
        '|---|---:|---:|---:|---:|---:|']
    for role,counts in metrics['verdicts'].items():
        order=['通过历史门槛','仅点估计达标','未达标','证据不足']
        if set(counts)-set(order):
            raise ValueError('Unknown historical gate')
        lines.append('| '+link(role)+' | '+str(sum(counts.values()))+' | '+' | '.join(str(counts.get(k,0)) for k in order)+' |')
    lines+=['','表中沿用各来源的分组和原同时区间。科技母行业和九个主题分别控制比较范围，不能把各表看成一次共同的显著性检验。'
        '每个方向至少 60 个配对交易日、200 笔订单。正常和压力情形下相对立即执行和延迟十分钟都至少节省 1 基点，成交率最多下降 0.5 个百分点。'
        '通过历史门槛还要求 95% 同时区间下界过线。','',
        '[按行业、成分股组和基金查看方向、成本、成交率与末次选列](directions.csv) · [逐方法训练身份、节点、模型数与资源](training.csv)','',
        '末次选列是该方向在训练末端的局部候选视图。各折可按更早的成熟历史选择不同特征，末次列表不能代表所有历史预测。'
        '科技的三类抽样试验单独报告，其他 12 类参加原有科技组评价。','',
        '## 样本与对照','',
        f"逐股评估去重后覆盖 {full['n_assets']:,} 只证券、{full['score_days']:,} 个股票日和 {full['plans']:,} 笔订单计划。"
        f"其中 {full['prior34']:,} 个股票日具备全部 34 列日频输入，占 {full['prior_fraction']:.2%}。"
        '特征不完整时保留原分钟模型和回退标记。公开排名前 200 名进入训练，前 150 名进入评估。','',
        f"基金持仓组去重后覆盖 {held['score_days']:,} 个股票日。股票可出现在多个组，原行业未知的记录不推断行业。"
        f"基金本身有 {etf['days']:,} 个可评价交易日，其中 {etf['prior34']:,} 个有完整 34 列输入。"
        f"四只基金补充行情后，两项基准都有证据的同单上限净变化 {changes['delta']:+,} 笔。实际配对还需策略自身的成交证据。",'',
        '同一证券、交易日、方向、股数下对照逐股与分组模型。47 个股票组均已核对，九个科技主题另对照母行业。'
        '固定策略和抽样比较属于描述性结果，不据此挑选新的交易规则。','',
        ' · '.join(link(k) for k in ('stocks','funds','change')),'',
        ' · '.join(link(k) for k in ('issuer','first_industry','first_hold','themes','pairs','sample')),'',
        '## 计算成本','',
        f"第 18 至 27 轮有 {cost['verified']} 次独立整折计时，{cost['decisions']} 项分支对照中有 {cost['active']} 项启用。"
        f"主批次中 {base['prior_changed']} 项训练使用了这十轮的改动，{base['extra_changed']} 项使用了第 28 至 32 轮的改动。"
        f"按训练身份去重后共 {base['changed']} 项。已启动的任务沿用原有版本。",'']
    if 'extension' in r:
        ext=r['extension'].meta['summary']
        lines+=[f"新增五轮完成 {ext['runs']} 次独立整折计时，{ext['values']:,} 个预测值逐位一致。"
                f"{ext['approved']} 轮获准启用，另核对 {ext['applications']} 项完整训练和零增量复开。",'']
    lines+=['各轮百分比不能相加，也不能直接折算为整个研究的提速倍数。','',
        ' · '.join(link(k) for k in ('extension','cost','runtime','original') if k in r),'',
        '训练表的时间与内存是各项首次成功完成的作业读数，不包含失败尝试及核对重开。磁盘字节只统计相应训练块和预测块，'
        '不含共用行情、账本、额外末次拟合、审计和报告。各进程并行运行，不能把这些耗时相加作为实际等待时间。','',
        '所有结果来自已暴露且严格早于 2026 年的开发样本。未使用 2026 年测试观测或目标。未执行账户回放、实盘下单或资金容量认证。','',
        '[报告身份及零增量复核](sources.csv)']
    (folder/'overview.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    w.seal(folder,uid,clock=clock.POLICY,summary=metrics,sources=refs)


def execute(numbers,verify=False,extension=None):
    with dispatch._read() as db:
        reports=references(db,numbers)
        rows,orders=collect(db,reports)
        if extension is not None:
            reports['extension']=source(db,extension,'extension')
            extension_evidence(reports['extension'],reports['cost'],rows)
    metrics=findings(rows,orders)
    ref=reports['equity'].data['separate']['fit']
    extra=('t4_tech_rounds_report',) if extension is not None else ()
    spec=dict(protocol=RULE,protocol_id=storage.digest(RULE),weight=.5,fit_identity=dict(individual=ref),
          input=dict(sources=[v.link for v in reports.values()],training=storage.digest(rows),orders=storage.digest(orders)),
          code=w.pipeline._implementation('t4_tech_overview','t4_tech_clock','t4_tech_universe','t4_wide_report','t4_wide_book','t4_tech_rounds',*extra))
    with study.track(w.scope(),'evaluation',spec,planned_fit=ref,weight=.5) as t:
        out=w.path('analysis','reports',t.key)
        with single_writer(w.path('training','locks',t.key,'analysis')):
            if verify and not out.is_dir():
                raise ValueError('No completed earlier-clock overview')
            new=storage.publish(out,lambda folder:save(folder,t.key,reports,rows,orders,metrics))
            receipt=w.verify(out,t.key)
        if receipt['sources']!=spec['input']['sources'] or receipt['summary']!=metrics:
            raise ValueError('Inconsistent T4 inventory')
        t.result=dict(report=t.key,new_fits=0,new_bytes=storage.tree_bytes(out) if new else 0,summary=metrics)
        w.emit('opening_overview',attempt=t.attempt,**t.result)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('attempts',nargs=len(SOURCES),type=int,help=', '.join(SOURCES))
    p.add_argument('--extension',type=int,help='First verified publication of the additional five cost checks')
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    execute(a.attempts,a.verify,a.extension)
