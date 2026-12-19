"""Publish the audit trail and the reader report separately from model weights and raw OOF rows."""
from collections import defaultdict
import gc
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import quote

from . import (storage,study,t3_long_inputs as li,t3_long_tables as tables,t3_long_explanation as notes,
               t3_long_compare as paired,t3_long_same as same,t3_long_numerics as numerics,
               t3_long_secondary as daily,t3_long_iteration_metrics as retry,t3_long_intraday_metrics as clocks,
               t3_long_anchors as anchors,t3_long_read as checks,t3_long_members as members,
               t3_deep as deep,t3_long_duration as duration,t3_long_three as three,t3_long_steps as steps,t3_sector_plan as plan,t3_review_bars as bars)
from . import t3_long_fund_attribution as funds,t3_long_fund_tables as fund_tables,t3_theme_checks as recovery
from .layout import safe_child
from .resources import JobMeter

NAME='historical-report'
POLICY=dict(target='T3',design=li.NAME+'-'+NAME,cutoff_exclusive=li.END,
    stage='exploratory development, no new selections, no trade or production recommendation',
    families=tables.BRANCHES,units='bp for returns, raw probability and loss for event scores',
    costs=plan.ROUND_TRIP_BPS,display='all predeclared comparisons, separate denominators and clocks',
    primary=paired.PRIMARY,minute=clocks.PRIMARY,three=three.RULE,eligibility=plan.MINIMUM,
    support='report missing or invalidated cohorts explicitly. Do not combine overlapping ETFs or date slots',
    fit_counts='published unique training manifest counts including terminal estimators, excluding repeated reads')


def inventory(layout,b,ek):
    sources={}
    entries={}
    fit_ids={}
    names=set(members.verified(layout,b)[1]['mapping'])
    if len(names)!=36 or sum(n.startswith('fund_') for n in names)!=27:
        raise ValueError('Unexpected technology comparison set')
    _,meta=deep.panels(layout,b,ek)
    calendar=sorted(meta['calendar'])
    if not calendar or calendar[-1]>=li.END:
        raise ValueError('Invalid historical coverage')
    for part in tables.BRANCHES:
        kind,scope=part.split('-')
        model={'recovery':recovery,'funds':funds,'steps':steps,'compare':paired,'same':same,'models':daily,'intraday':clocks,'numerics':numerics,'iterations':retry}[kind]
        key,spec,roots,inputs=model.design(layout,b,ek,scope)
        expected=names if scope=='themes' else set(plan.PRIMARY if kind in ('models','same','numerics','iterations') else plan.ACTIVE)
        if set(spec['protocol']['cohorts'])!=expected or spec['protocol']['cutoff_exclusive']!=li.END:
            raise ValueError('Wrong study coverage')
        f=roots['results']
        receipt=storage.read(safe_child(f,'receipt.json'))
        if receipt!=dict(evaluation=key,fit_identity=spec['fit_identity'],protocol_id=spec['protocol_id'],
                classification='exploratory_development',metrics=li.digest_key(receipt['metrics'])):
            raise ValueError('Unverified comparison '+part)
        for tag,(identity,locations,manifest) in inputs.items():
            item=spec['fit_identity'][tag]
            if item!=dict(fit=identity,manifest=storage.digest(manifest)) or manifest['fit']!=identity:
                raise ValueError('Unexpected predecessor')
            if identity in entries and fit_ids[identity]!=item['manifest']:
                raise ValueError('A reused fit changed')
            fit_ids[identity]=item['manifest']
            entry=entries.setdefault(identity,dict(summary=manifest,references=[],roots=locations))
            entry['references'].append((part,tag))
        sources[part]=(f,receipt,expected)
        print('report inputs',part,len(expected),flush=True)
    for scope in ('sector','themes'):
        key,_,roots,_=anchors.design(layout,b,ek,scope)
        item=checks.checked_group(roots,key,scope)
        fit_ids[key]=storage.digest(item)
        entries[key]=dict(summary=item,references=[('benchmark',scope)])
    supplements={}
    for batch in clocks.theme.BATCHES:
        loaded,availability=clocks.theme.partitions.verified(layout,batch)
        for symbol,(_,record) in loaded.items():
            supplements[symbol]={k:record[k] for k in ('first','last','rows','sha256')}
        for symbol in availability['absent']:
            supplements[symbol]=None
    if len(supplements)!=9:
        raise ValueError('Unexpected technology benchmark set')
    spec=dict(protocol=POLICY,protocol_id=storage.digest(POLICY),december=supplements,
        fit_identity=fit_ids,source={k:storage.digest(v[1]) for k,v in sources.items()},panel=meta['id'],
        input=storage.digest(b),early=ek,calendar=[calendar[0],calendar[-1],len(calendar),meta['first_native']],
        code=[storage.file_hash(f) for f in (__file__,notes.__file__,tables.__file__,fund_tables.__file__,duration.__file__,three.__file__,*three.mt.DEPS)])
    key=storage.digest(dict(stage='evaluation',spec=spec))
    folder=li.path(layout,'analysis',NAME,key)
    return key,spec,folder,sources,entries


def columns():
    books={'基础8':plan.BASE,'增强34':plan.ENHANCED,'适配32':plan.ADAPTED,'细分14':li.PLAN['peer']}
    if list(map(len,books.values()))!=[8,34,32,14]:
        raise ValueError('Changed feature contract')
    books.update({n+'专属':plan.EXTRA[n] for n in plan.ACTIVE})
    for name,items in books.items():
        for i,key in enumerate(items,1):
            kind='是否可用' if key.endswith('_present') else '输入值'
            if name=='细分14':
                kind='个股' if i<=5 else '加入基金' if i<=10 else '加入同行'
            yield [name,i,key,kind]


def training_rows(entries):
    """Expose the final mature supports once per cohort and view, never summed over folds."""
    data={}
    def put(name,view,stats):
        latest=stats.get('last_maturity',stats.get('last'))
        if (stats['rows'] and (not latest or latest>=li.END)) or (name,view) in data:
            raise ValueError('Missing maturity, overlapping or future support')
        complete=all(stats[k]>=bound for k,bound in plan.MINIMUM.items())
        if complete!=stats.get('admitted',complete):
            raise ValueError('Unexpected terminal support')
        data[name,view]=dict(rows=stats['rows'],dates=stats['dates'],multi=stats['multi'],
                              latest=latest,qualified=complete)
    for key,entry in entries.items():
        for source,tag in entry['references']:
            if (source,tag) in [('compare-sector','long'),('compare-sector','short')]:
                rec=entry['summary']
                path=safe_child(entry['roots']['training'],'terminal','receipt.json')
                expected=next(r for r in rec['folds'] if r['window']=='terminal')['fit_receipt']
                receipt=storage.read(path)
                if (storage.file_hash(path)!=expected or receipt['fit']!=key or not receipt['terminal']
                    or receipt['origin'][:10]!=li.END):
                    raise ValueError('Terminal control mismatch')
                for code,s in receipt['stats'].items():
                    n,view=code.split('/')
                    put(n,tag+'-'+view,s)
            if (source,tag)==('compare-themes','features'):
                for n,ref in entry['summary']['groups'].items():
                    if n in plan.ACTIVE:
                        continue
                    roots=entry['roots']
                    manifest=checks.checked_group(roots,key,n,expected=ref['manifest'])
                    path=safe_child(roots['training'],n,'terminal','receipt.json')
                    receipt=storage.read(path)
                    if (storage.file_hash(path)!=manifest['folds'][-1]['receipt'] or receipt['fit']!=key or
                        not receipt['terminal'] or receipt['origin'][:10]!=li.END):
                        raise ValueError('Terminal leaf mismatch')
                    for view in ('peer','enhanced','long'):
                        put(n,view,receipt['stats'][view])
    return data


def estimates(record):
    """Use each fold manifest once, including folds resumed from a measured probe."""
    if 'total_fits' in record:
        return record['total_fits'],record['last_support']
    if 'groups' not in record:
        terminal=[r['regressors'] for r in record['folds'] if r['window']=='terminal']
        if len(terminal)!=1 or record['regressors']!=sum(r['regressors'] for r in record['folds']):
            raise ValueError('Missing final controls')
        return record['regressors'],terminal[0]
    n=last=0
    for v in record['groups'].values():
        for r in ([v['baseline']]+([v['correction']] if 'correction' in v else []) if 'baseline' in v else [v]):
            n+=r['fits']
            last+=r['final'] if 'final' in r else r['terminal']
    if n!=record.get('regressors',n) or last>n:
        raise ValueError('Unreconciled estimates')
    return n,last


def census(entries):
    rows=[]
    for key,entry in sorted(entries.items()):
        summary=entry['summary']
        n,last=estimates(summary)
        refs=entry['references']
        if refs[0][0]=='benchmark':
            family='基准'
        elif refs[0][0].startswith('intraday-'):
            family='盘中'
        else:
            family='日频'
        rows.append([family,key,storage.digest(summary),','.join(a+'/'+b for a,b in refs),n,last])
    return rows


def link(origin,target):
    return quote(Path(os.path.relpath(target,origin)).as_posix(),safe='/-_.~')


def extract(part,source):
    folder,receipt,expected=source
    data=storage.read(safe_child(folder,'evaluation.json'))
    if (storage.digest(data)!=receipt['metrics'] or data['scope']!=part.split('-')[1] or
            set(data['groups'])!=expected):
        raise ValueError('Input digest or coverage mismatch '+part)
    groups=data['groups']
    if part.startswith('intraday-') and any(set(g['slots'])!=set(map(str,bars.SLOTS)) for g in groups.values()):
        raise ValueError('Missing review window')
    return groups


def content(key,spec,folder,sources,entries,layout,b,ek):
    outputs={}
    records={}
    sections={}
    fits=census(entries)
    all_tables={'fits.csv':tables.table('频率 拟合版本 汇总摘要 引用 分折及期末拟合数 期末拟合数',fits)}
    samples=training_rows(entries)
    by_year,calendars=duration.annual(layout,b,ek,samples)
    all_tables['years.csv']=tables.table('组别 分支 年份 首个样本日 末个样本日 证券数 成熟行 成熟日 多证券日 末次成熟时间 总样本达标',by_year)
    all_tables['minute_terminal.csv']=tables.table('组别 开盘后分钟 纽约时点 阶段 输入 成熟行 成熟日 多证券日 末次成熟时间 达标 拟合数',
                                         duration.minutes(entries))
    all_tables['input_columns.csv']=tables.table('输入组 序号 字段 含义',columns())
    all_tables['terminal.csv']=tables.table('组别 分支 首个样本日 末个样本日 证券数 成熟行 成熟日 多证券日 末次成熟时间 满足最低要求',
            [[n,v,r['first'],r['last'],r['assets'],r['rows'],r['dates'],r['multi'],r['latest'],r['qualified']] for (n,v),r in sorted(samples.items())])
    sections['training']=notes.support(samples)
    retried=None
    for part,source in sources.items():
        groups=extract(part,source)
        if part.startswith('compare-'):
            scope=part.split('-')[1]
            common={}
            for n,g in groups.items():
                if n!=plan.SHORT:
                    common[n]=three.compare(calendars[scope],g['contrasts'])
                for pair in g['contrasts'].values():
                    pair.pop('picks',None)
            all_tables[part+'_three.csv']=tables.table(three.HEADER,three.rows(common))
            sections['three-'+scope]=notes.triplets(scope,common)
        all_tables.update(tables.build(part,groups))
        f,r,_=source
        records[part]=dict(evaluation=r['evaluation'],metrics=r['metrics'],groups=len(groups),
            path=link(folder,safe_child(f,'evaluation.json')))
        if part in ('compare-sector','same-sector','compare-themes','intraday-sector'):
            sections['finding-'+part]=notes.finding(part,groups)
        if part=='iterations-sector':
            retried=groups
        else:
            sections[part]=fund_tables.block(groups) if part=='funds-themes' else notes.render(part,groups)
        if part=='models-sector':
            if retried is None:
                raise ValueError('Missing convergence sensitivity inputs')
            baseline={name:v['models']['points']['mlp']['paired'] for name,v in groups.items()}
            sections['iterations-sector']=notes.iterations('sector',retried,baseline)
        del groups
        gc.collect()
    counts=defaultdict(int)
    for freq,_,_,_,n,last in fits:
        counts[freq]+=n
        counts['期末']+=last
        counts['合计']+=n
    summary=dict(evaluation=key,classification='exploratory_development',protocol_id=spec['protocol_id'],
                 input=spec['input'],panel=spec['panel'],early=spec['early'],calendar=spec['calendar'],
                 studies=records,counts=dict(counts),december=duration.dated(layout,b,ek,spec['december']),fit_manifests=len(fits),cutoff_exclusive=li.END,
                 tables={name:n for name,(_,n) in all_tables.items()},formal_test=False,account=False)
    outputs.update({name:payload for name,(payload,_) in all_tables.items()})
    outputs['report.md']=notes.combine(summary,sections).encode('utf-8')
    outputs['index.json']=storage.encode(summary)
    hashes={name:hashlib.sha256(payload).hexdigest() for name,payload in outputs.items()}
    outputs['receipt.json']=storage.encode(dict(report=key,protocol=spec,files=hashes))
    return outputs,summary


def check_files(folder,files):
    if not folder.is_dir() or set(p.name for p in folder.iterdir())!=set(files):
        raise ValueError('Missing or additional report files')
    for name,data in files.items():
        if storage.file_hash(safe_child(folder,name))!=hashlib.sha256(data).hexdigest():
            raise ValueError('Published report changed '+name)


def run(layout,b,ek,*,verify=False):
    meter=JobMeter()
    key,spec,folder,sources,entries=inventory(layout,b,ek)
    before=storage.tree_bytes(folder)
    with study.track(li.scope(layout),'evaluation',spec,planned_fit=next(iter(entries))) as trial:
        li.record(trial)
        if trial.key!=key or trial.classification!='exploratory_development':
            raise ValueError('No independent comparison claim for a retrospective report')
        files,summary=content(key,spec,folder,sources,entries,layout,b,ek)
        def write(tmp):
            for name,payload in files.items():
                safe_child(tmp,name).write_bytes(payload)
        if not verify:
            storage.publish(folder,write)
        check_files(folder,files)
        trial.result=dict(evaluation=key,protocol_id=spec['protocol_id'],metrics=storage.digest(summary),
                         classification=trial.classification,files=len(files),new_fits=0,
                         new_bytes=storage.tree_bytes(folder)-before,resources=meter.snapshot())
        print(json.dumps(trial.result,ensure_ascii=False),flush=True)
        return dict(evaluation=key,files=len(files),counts=summary['counts'],folder=str(folder))
