"""Verify complete single-instrument T4 histories. Analyze the fixed adaptive policy without reselecting it."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from contextlib import closing
from hashlib import sha256
import sqlite3
import numpy as np
import pyarrow as pa
from threadpoolctl import threadpool_limits
from . import (study,storage,t4_wide as w,t4_wide_book as book,t4_wide_stats as stats,t4_wide_run as run,
               t4_wide_final as final,t4_wide_report as prior,t4_tech_train as train,t4_tech_views as view,
               t4_tech_clock as clock,t4_tech_fund_run as funds,t4_tech_augmented_run as extra,
               t4_tech_scores as packed)
from .t4_sector import single_writer
from .t4_research_ten_hooks import temporary
from .resources import JobMeter
from tools import t4_tech_full as jobs

RULE=dict(target='T4',stage='verify all opening ETF families and same-plan adaptive execution by instrument',
          opening=clock.POLICY,cutoff_exclusive=w.END,primary=prior.PRIMARY,cohort='all in one signed instrument grid',
          family='adjusted thresholds across eligible instruments, both sides, both baselines, both execution scenarios and both endpoints within this grid',
          limits='Exposed development evidence. Grids overlap. No cross-grid pooling, ranking or re-selection. Empty histories retained.')
CODE=('t4_tech_fund_report','t4_tech_fund_run','t4_tech_augmented_run','t4_tech_train','t4_tech_scores',
      't4_tech_clock','t4_tech_time_rules','t4_wide_stats','t4_wide_book','t4_wide_report','t4_wide_final')


def checkpoint(mode,key,profile,receipt):
    saved=jobs.batch.read_status(jobs.path(mode))
    if (saved['mode']!=mode or saved['check'] or saved['phase']!='completed' or saved['failed'] or
        saved['queued'] or saved['live'] or saved['empty'] or set(saved['items'])!=set(saved['completed']) or
        saved['input']!=dict(key=key,profile=profile,serial=receipt)):
        raise ValueError('Wait for complete, successful source jobs')
    expected=w.verify(view.index_location(key),key)['coverage']
    names=sorted(expected)
    if (len(names)!=(27 if mode=='instruments' else len(extra.SUBJECTS))
            or any(not n.startswith(view.ETF) for n in names)
            or set(saved['items'])!={name+'/'+phase for name in names for phase in train.PHASES}):
        raise ValueError('Incorrect grid coverage')
    return saved,names


def identity(db,progress,name,phase,digest):
    entry=progress['completed'][name+'/'+phase]
    category='evaluation' if phase in ('ledger','score') else 'fit'
    # Signed design already rebuilt against the current earlier clock, membership and cutoff.
    row=db.execute("""SELECT a.status FROM attempts a JOIN designs d ON a.design_id=d.id WHERE a.id=?
            AND d.id=? AND d.stage=? AND json_extract(d.spec,'$.protocol.target')='T4'""",
            (entry['attempt'],digest,category)).fetchone()
    if not row or row[0]!='completed' or entry['design']!=digest:
        raise ValueError('Unverified ETF job for '+name+'/'+phase)
    return entry['attempt']


def configure(mode,key,profile,receipt):
    saved,names=checkpoint(mode,key,profile,receipt)
    driver=funds if mode=='instruments' else extra
    groups={}
    fits={}
    links={}
    with (driver.resource(key,profile,receipt,'score') as serial,
          closing(sqlite3.connect((w.scope()/'research_trials.sqlite3').as_uri()+'?mode=ro',uri=True,timeout=40)) as db):
        for name in names:
            with train.model_scope(key,profile,serial,name) as (tape,ref,conf,io),packed.enabled():
                cat=train.catalog(tape)
                _,score,pairs=stats.specification(cat)
                full,_,source=final.contract(tape,False)
                end=run.key_for(full)
                if (max(ref.days)>=w.END or ref.first_minute!=clock.FIRST or source!=cat.fits['intraday'] or
                    cat.ref.id['index']!=key or cat.ref.id['name']!=name or set(cat.fits)!=set(train.group.FAMILIES)):
                    raise ValueError('Bad ETF registration')
                ids=dict(cat.fits,terminal=end,ledger=cat.key,score=score)
                attempts={k:identity(db,saved,name,k,v) for k,v in ids.items()}
                links[name]=dict(attempts=attempts,terminal=end,score=score,ledger=cat.key)
                fits[name]=cat.fits
                groups[name]=(cat,score,pairs,end)
    spec=dict(protocol=RULE,protocol_id=storage.digest(RULE),weight=.5,fit_identity=fits,
              input=dict(mode=mode,key=key,profile=profile,receipt=receipt,links=links,queue=saved['trial']),
              code=w.pipeline._implementation(*CODE))
    return spec,groups


def take_exact(stream,n):
    block=stream.read(n)
    if len(block)!=n:
        raise ValueError('Incomplete compressed ETF score stream')
    return block


class Digest:
    def __init__(self,source):
        self.source=source
        self.size=0
        self.sha=sha256()

    def read(self,n):
        value=take_exact(self.source,n)
        self.size+=len(value)
        self.sha.update(value)
        return value


def primary_grid(folder,meta,requested):
    """Validate the inner NPY hash in bounded chunks, keeping only requested policy slices."""
    pairs=meta['pairs']
    expected=(len(pairs),3,5,len(meta['dates']))
    if (meta['daily_format']!=packed.LABEL or not meta['dates'] or max(meta['dates'])>=w.END or
        meta['columns']!=['orders',*stats.ROLL] or meta['strata']!=[list(x) for x in stats.SUBGROUPS[:3]]):
        raise ValueError('Wrong score grid')
    selected={k for k,_,_ in requested}
    keep={}
    with pa.input_stream(str(folder/packed.FILE),compression='zstd') as source:
        stream=Digest(source)
        if np.lib.format.read_magic(stream)!=(1,0):
            raise ValueError('Unexpected compressed NPY format')
        shape,fortran,dtype=np.lib.format.read_array_header_1_0(stream)
        if shape!=expected or fortran or dtype!=np.dtype('float64'):
            raise ValueError('Daily matrix differs from scoring implementation')
        for k in range(len(pairs)):
            content=stream.read(3*5*len(meta['dates'])*dtype.itemsize)
            if k in selected:
                keep[k]=np.frombuffer(content,dtype=dtype).reshape(shape[1:])
        if (source.read(1) or stream.size!=meta['daily_bytes'] or stream.sha.hexdigest()!=meta['daily_sha']
            or set(keep)!=selected):
            raise ValueError('Missing or corrupted paired observations')
    return {(k,i):keep[k][i] for k,i,row in requested}


def histories(name,cat,ledger,links):
    if set(ledger['source'])!=set(cat.fits):
        raise ValueError('Incomplete method ledger')
    for family,key in cat.fits.items():
        path=run.locations(key,name)[0]/'complete.json'
        if storage.file_hash(path)!=ledger['source'][family]:
            raise ValueError('Training manifest changed')
        doc=storage.read(path)
        if (doc['design']!=key or doc['sector']!=name or doc['days']!=ledger['coverage']['days']
            or doc['folds'][-1][0]!='terminal' or any(r[0]>=w.END for r in doc['folds'][:-1])):
            raise ValueError('Incomplete or contaminated roll')
        yield dict(sector=name,group=family,attempt=links['attempts'][family],design=key,
                   origins=len(doc['folds']),fitted_origins=doc['eligible'],saved_fits=doc['fits'],
                   forward_days=doc['days'],sha256=ledger['source'][family])


def extract(name,group,links,output,entries,calendar,weights):
    cat,score,pairs,end=group
    ledger=book.where(cat,name)
    src=stats.folder(score,name)
    lm=w.verify(ledger,book.seal_identity(cat,name))
    sm=w.verify(src,storage.digest([score,name]))
    if (sm['receipt']!=storage.file_hash(ledger/'manifest.json') or sm['ledger']!=cat.key
        or sm['sector']!=name or lm['sector']!=name or sm['dates']!=lm['calendar'] or sm['dates']!=calendar
        or pairs!=tuple(map(tuple,sm['pairs'])) or tuple(lm['arms'])!=cat.arms):
        raise ValueError('Unexpected sector, dates or comparisons for '+name)
    families=list(histories(name,cat,lm,links))
    output['families'].extend(families)
    terminal=prior.end_fits(cat,[name],end)
    output['end_models'].extend(terminal)
    n=lm['coverage']
    output['coverage'].append(dict(sector=name,**n,methods=len(families),
        nonempty=sum(r['saved_fits']>0 for r in families),
        terminal_parameters=sum(r['parameters'] for r in terminal),ledger=cat.key,score=score,
        score_sha256=storage.file_hash(src/'manifest.json'),ledger_sha256=sm['receipt']))
    selected=[x for x in prior.verified_rows(ledger,'selection.csv') if x['origin']=='terminal']
    whole=[x for x in prior.verified_rows(src,'absolute.csv') if x['arm']==stats.ADAPT and
           x['quantity']=='all' and x['side'] in w.SIDES]
    if (len(selected)!=2 or len(whole)!=4 or {x['side'] for x in selected}!=set(w.SIDES)
        or any(x['sector']!=name for x in [*selected,*whole])):
        raise ValueError('Missing direction')
    output['terminal'].extend(selected)
    output['execution'].extend(whole)
    requests=[]
    for row in prior.verified_rows(src,'contrasts.csv'):
        if row['reference'] not in stats.BOTH or row['scope']!='policy' or row['side'] not in w.SIDES:
            continue
        if row['sector']!=name:
            raise ValueError('Mismatched sector')
        if row['quantity']=='all':
            output['methods'].append(row)
        if row['arm']!=stats.ADAPT:
            continue
        if row['quantity']!='all':
            output['sizes'].append(row)
            continue
        requests.append((pairs.index((row['arm'],row['reference'],row['scope'])),1+w.SIDES.index(row['side']),row))
        output['primary'].append(row)
    if len(requests)!=4 or len({(k,i) for k,i,_ in requests})!=4:
        raise ValueError('Missing policy benchmark')
    grid=primary_grid(src,sm,requests)
    checks=stats.intervals(grid,requests,weights)
    if len(checks)!=4:
        raise ValueError('Not all baselines were recomputed')
    for row,center,_ in checks:
        for k,mu in zip(('base_saved_bp','stress_saved_bp','base_fill_delta','stress_fill_delta'),center,strict=True):
            old=prior.number(row[k])
            if (old is None)!=bool(not np.isfinite(mu)) or (old is not None and not np.isclose(old,mu,rtol=1.e-10,atol=1.e-12)):
                raise ValueError('Original and reconstructed policy estimates differ')
    entries.extend(checks)
    prior.check(ledger,cat)


def write_md(folder,mode,data,summary):
    extra_grid=mode==extra.MODE
    header='补充行情的 4 只 ETF' if extra_grid else '27 只细分 ETF'
    labels={x['sector']:x for x in data['coverage']}
    lines=[f'# T4 · {header}自身的买卖执行','',
       f"核对 {summary['methods']} 项独立训练，涉及 {summary['plans']:,} 笔原始计划。"
       f"其中 {summary['nonempty']} 项保存了拟合结果，{summary['empty']} 项各节点均无拟合结果。"
       f"在最后的全历史双轮拟合中，{summary['terminal']} 只基金有参数。",'',
       '固定的自适应执行策略按每只基金的买卖方向分别评价。'
       +'，'.join(f"{label} {n} 项" for label,n in summary['decisions'].items())+'。'
       '只有同一订单在策略、立即执行和再等十分钟三方均有正常及压力情形成交证据时，才进入主要对照。'
       '原策略里的缺失回退仍保留。明确零成交和缺少证据分开处理。','',
       '补充源覆盖原批次中的同一批基金与交易日，不能与原表累加。' if extra_grid else
       '这里以基金本身为执行标的，基金成分股另行训练。补充行情的四只基金单独核对，不在此处重复加入。','',
       '## 训练覆盖','',
       '| 基金 | 有拟合的方法 / 15 | 折外基金日 | 有完整日频输入的基金日 | 计划 | 可比买单 | 可比卖单 | 末次双轮拟合有参数 |',
       '|---|---:|---:|---:|---:|---:|---:|---|']
    matched={(x['sector'],x['direction']):int(x['orders']) for x in data['decisions']}
    for name,x in labels.items():
        lines.append(f"| {name[4:]} | {x['nonempty']} / 15 | {x['days']:,} | {x['prior34']:,} | {x['plans']:,} | "
                     f"{matched[name,'买入']:,} | {matched[name,'卖出']:,} | {'有' if x['terminal_parameters'] else '无'} |")
    lines+=['','## 同一订单的成本和成交率','',
       '每格的两个数依次对照立即执行和再等十分钟。成本节省用基点，成交率差用百分点，正值有利于模型。'
       '先在交易日内平均，再给每个有证据的交易日相同权重。无有效配对时不计算经济结果。','',
       '| 基金 | 方向 | 配对日 | 正常节省 | 压力节省 | 正常成交差 | 压力成交差 | 开发段判定 |',
       '|---|---|---:|---:|---:|---:|---:|---|']
    for row in data['decisions']:
        def pair(prefix,scale=1.):
            keys=('fill_vs_now','fill_vs_wait10') if scale==100. else ('vs_now_bp','vs_wait10_bp')
            return ' / '.join(prior.display(row[prefix+k],2,scale,True) for k in keys)
        lines.append(f"| {row['name']} | {row['direction']} | {row['days']} | {pair('')} | {pair('stress_')} | "
                     f"{pair('',100.)} | {pair('stress_',100.)} | {row['conclusion']} |")
    lines+=['','## 判定方法与局限','',
       '证券、方向和股数事先确定。美东 09:59 起逐分钟判断，正常情形最早 10:00 尝试成交，压力情形最早 10:01。'
       '每张订单为 10 股或 1,000 股。不把首次判断当作已成交。自适应策略使用各折之前的验证结果选择局部特征和模型。','',
       '至少要有 60 个配对交易日和 200 笔订单。正常和压力情形对两项基准均需节省至少 1 个基点，成交率最多降低 0.5 个百分点。'
       '在本批可比较的方向、基准、情形和指标间，复用项目的 5 个交易日分块、400 次重抽样和 95% 同时区间。'
       '通过历史门槛要求各项区间下界也过线。其他方法的汇总仅用于核对，不据此改选当前策略。','',
       '无拟合结果表示全部节点保存的拟合数为零。回退仍可能生成订单，不能凭订单数量推断模型曾有效出分。'
       '全部数据来自已暴露的 2026 年前开发段。没有使用 2026 年测试数据，没有运行账户或发出订单，也未验证可用资金规模。','',
       '[分方法训练与校验值](families.csv) · [每只基金覆盖](coverage.csv) · [买卖门槛](decisions.csv) · [对照及区间](primary.csv)',
       '[按订单大小](sizes.csv) · [执行及回退](execution.csv) · [全部方法的基准对照](methods.csv) · [末次选择](terminal.csv) · [双轮拟合](end_models.csv)']
    (folder/'opening.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def build(tmp,identity,spec,groups,meter):
    data=defaultdict(list)
    entries=[]
    first=next(iter(groups))
    calendar=list(groups[first][0].ref.days[30:])
    if not calendar or calendar[-1]>=w.END:
        raise ValueError('Development observations only')
    weights=stats.blocks(len(calendar))
    for name,group in groups.items():
        if calendar!=list(group[0].ref.days[30:]):
            raise ValueError('Calendar changed between instruments')
        extract(name,group,spec['input']['links'][name],data,entries,calendar,weights)
        state=w.guard(meter)
        w.emit('verified_etf',name=name,methods=data['coverage'][-1]['nonempty'],
               peak_mib=state['process_peak_working_set_bytes']//2**20)
    adjusted=prior.simultaneous(entries)
    with temporary(prior,'NAMES',{n:n.removeprefix(view.ETF) for n in groups}):
        data['decisions']=list(prior.evidence_rows(data))
    if len(data['decisions'])!=2*len(groups) or len(data['families'])!=15*len(groups):
        raise ValueError('Incomplete per-instrument grid')
    for name,rows in data.items():
        book.csvfile(tmp/(name+'.csv'),rows)
    coverage=data['coverage']
    summary=dict(instruments=len(groups),plans=sum(r['plans'] for r in coverage),methods=len(data['families']),
                 nonempty=sum(r['nonempty'] for r in coverage),empty=sum(r['saved_fits']==0 for r in data['families']),
                 terminal=sum(r['terminal_parameters']>0 for r in coverage),adjustment=adjusted,
                 decisions=dict(Counter(r['conclusion'] for r in data['decisions'])))
    write_md(tmp,spec['input']['mode'],data,summary)
    w.seal(tmp,identity,summary=summary,clock=clock.POLICY,links=spec['input']['links'])


def execute(mode,key,profile,receipt,verify=False):
    meter=JobMeter()
    spec,groups=configure(mode,key,profile,receipt)
    parent=next(iter(groups.values()))[0].fits['context']
    with study.track(w.scope(),'evaluation',spec,planned_fit=parent,weight=.5) as trial,threadpool_limits(limits=1):
        out=w.path('analysis','reports',trial.key)
        w.emit('instrument_review',attempt=trial.attempt,report=trial.key,count=len(groups))
        with single_writer(w.path('training','locks',trial.key,'analysis')):
            if verify and not out.is_dir():
                raise ValueError('Missing report')
            made=storage.publish(out,lambda tmp:build(tmp,trial.key,spec,groups,meter))
            doc=w.verify(out,trial.key)
        if doc['clock']!=clock.POLICY or doc['links']!=spec['input']['links']:
            raise ValueError('Mismatched coverage sources')
        for row in prior.verified_rows(out,'coverage.csv'):
            name=row['sector']
            cat,score,_,_=groups[name]
            if (storage.file_hash(stats.folder(score,name)/'manifest.json')!=row['score_sha256'] or
                storage.file_hash(book.where(cat,name)/'manifest.json')!=row['ledger_sha256']):
                raise ValueError('Replaced settlement or score')
        trial.result=dict(report=trial.key,summary=doc['summary'],resources=w.guard(meter),new_fits=0,
                          new_bytes=storage.tree_bytes(out) if made else 0)
        w.emit('instrument_results',attempt=trial.attempt,**trial.result)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('mode',choices=('instruments',extra.MODE))
    for name in ('key','profile','receipt'):
        p.add_argument(name)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    execute(a.mode,a.key,a.profile,a.receipt,a.verify)
