"""Consolidate the pre-registered technology T4 rerun without selecting a winner on its scores."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
import gc
import numpy as np
from threadpoolctl import threadpool_limits

from . import (storage,study,t4_tech_inputs as inp,t4_tech_scope as tech,t4_tech_compare as pair,
               t4_tech_clock as clock,t4_tech_open_bank as opened,
               t4_wide as w,t4_wide_book as book,t4_wide_stats as stats,t4_wide_report as original,
               t4_wide_final as final,t4_wide_run as run)
from .t4_sector import single_writer
from .resources import JobMeter

P=inp.PARENT
THEMES=inp.THEMES
LABELS={**inp.LABELS,P:"信息技术母行业",pair.LABEL:"细分去重"}
REVIEW=dict(technical=inp.PLAN,primary=original.PRIMARY,incremental=pair.RULE,
            clock='first and by ten minutes: time of commitment, not proof of execution. Empirical order counts, not date weighted.',
            stage='exposed development only, no production or independent validation')


def design(key):
    manifest,bound=inp.verify(key)
    early=bound['protocol'].get('opening')==clock.POLICY
    provider=opened.provider if early else tech.scoped
    if early:
        with provider(key,P) as (tape,ref,_):
            parent=book.catalog(tape,False)
        if parent.ref.id['theme']!=P or parent.key==bound['input']['ledger']:
            raise ValueError('Opening XLK binding failed')
    else:
        parent=book.catalog(manifest['tape'],False)
        if parent.key!=bound['input']['ledger'] or parent.fits!=bound['input']['parent_fits']:
            raise ValueError('Archived XLK comparison no longer resolves')
    children={}
    fits={}
    tables={}
    arms=parent.arms
    for theme in THEMES:
        with provider(key,theme) as (tape,ref,shared):
            cat=book.catalog(tape,False)
            full,_,source=final.contract(tape,False)
            _,score,pairs=stats.specification(cat)
        if (source!=cat.fits['intraday'] or cat.arms!=arms or cat.ref.id['theme']!=theme
            or (cat.spec['protocol']!=parent.spec['protocol']) or cat.ref.days!=parent.ref.days):
            raise ValueError('Unaligned rolling studies')
        for g in book.GROUPS:
            if (storage.digest(cat.specs[g]['protocol'])!=storage.digest(parent.specs[g]['protocol'])
                or cat.specs[g]['code']!=parent.specs[g]['code']
                or cat.specs[g]['environment']!=parent.specs[g]['environment']
                or cat.specs[g]['input']['projection']!=ref.id):
                raise ValueError('Estimator change outside the membership split')
        fits[theme]={**cat.fits,'full_history_108':run.key_for(full)}
        tables[theme]=dict(ledger=cat.key,score=score)
        children[theme]=(cat,score,pairs,run.key_for(full))
    allids=[v for group in fits.values() for v in group.values()]
    if (len(set(allids))!=len(THEMES)*(len(book.GROUPS)+1) or set(allids)&set(parent.fits.values())
        or len({x['ledger'] for x in tables.values()})!=len(THEMES)):
        raise ValueError('Shared or repeated trained models')
    pc=parent_context(key,manifest,parent)
    spec=dict(protocol=dict(target='T4',design=clock.NAME if early else inp.NAME,stage='technology subgroup comparisons',
                            review=REVIEW,first_minute=getattr(parent.ref,'first_minute',60),cutoff=w.END,weight=.5),input=dict(binding=key,
                   parent=parent.key,parent_fits=parent.fits,parent_108=pc[3],parent_score=pc[1],children=tables),
              fit_identity=fits,protocol_id=storage.digest(REVIEW),
              code=w.pipeline._implementation('t4_tech_report','t4_tech_compare','t4_tech_scope','t4_tech_open_bank','t4_tech_clock','t4_tech_time_rules',
                                     't4_wide_stats','t4_wide_book','t4_wide_report'))
    return spec,manifest,parent,children


def parent_context(key,manifest,parent):
    from contextlib import nullcontext
    ctx=opened.provider(key,P) if getattr(parent.ref,'first_minute',60)==clock.FIRST else nullcontext()
    with ctx:
        full,_,source=final.contract(manifest['tape'],False)
        _,score,pairs=stats.specification(parent)
    if source!=parent.fits['intraday']:
        raise ValueError('Wrong parent family')
    return parent,score,pairs,run.key_for(full)


def family_rows(catalog,folder):
    groups=defaultdict(Counter)
    for r in original.verified_rows(folder,'folds.csv'):
        x=groups[r['group']]
        x.update(origins=1,fit_origins=int(int(r['models'])>0),scored_folds=int(int(r.get('stock_days') or 0)>0),
                 forward_rows=int(r.get('stock_days') or 0),parameters_or_fits=int(r['models']),
                 work_seconds=float(r['seconds'])+float(r.get('score_seconds') or 0))
        if r['origin']=='terminal':
            x['terminal']+=1
            x['terminal_fits']+=int(r['models'])
    if (set(groups)!=set(book.GROUPS) or {v['terminal'] for v in groups.values()}!={1}
        or len({v['forward_rows'] for v in groups.values()})!=1):
        raise ValueError('Incomplete family or timing coverage')
    for g,x in groups.items():
        f=run.locations(catalog.fits[g],P)[0]/'complete.json'
        receipt=storage.read(f)
        if (receipt['eligible']!=x['fit_origins'] or receipt['days']!=x['forward_rows']
            or receipt['fits']!=x['parameters_or_fits'] or len(receipt['folds'])!=x['origins']):
            raise ValueError('Fold accounting mismatch')
        yield dict(sector=P,group=g,fit=catalog.fits[g],**x)


def read_theme(name,context,compare,output,entries,coverage):
    cat,score,pairs,history=context
    src=stats.folder(score,P)
    ledger=book.where(cat,P)
    sm=w.verify(src,storage.digest([score,P]))
    lm=w.verify(ledger,book.seal_identity(cat,P))
    if (sm['receipt']!=storage.file_hash(ledger/'manifest.json') or
        storage.digest(pairs)!=storage.digest(sm['pairs']) or sm['dates']!=compare.parent.dates
        or len(lm['source'])!=len(book.GROUPS)
        or lm['coverage']['plans']!=coverage['oof_plans'] or lm['coverage']['prior34']!=coverage['oof34']):
        raise ValueError('Incorrect theme/plan identity')
    for family,digest in lm['source'].items():
        if storage.file_hash(run.locations(cat.fits[family],P)[0]/'complete.json')!=digest:
            raise ValueError('Replaced registered chain')
    local=defaultdict(list)
    local['families']=list(family_rows(cat,ledger))
    local['full_history_108']=original.end_fits(cat,[P],history)
    local['legacy']=original.legacy_table(ledger,P)
    local['terminal']=[r for r in original.verified_rows(ledger,'selection.csv') if r['origin']=='terminal']
    policies=list(original.verified_rows(src,'absolute.csv'))
    if len(policies)!=sm['policies'] or {x['arm'] for x in policies}!=set(cat.arms):
        raise ValueError('Missing policy diagnostics')
    local['execution']=[r for r in policies if r['arm']==stats.ADAPT]
    routes=[]
    for r in original.verified_rows(src,'contrasts.csv'):
        primary=r['arm']==stats.ADAPT and r['reference'] in stats.BOTH and r['scope']=='policy'
        if r['quantity']=='all':
            local['all_pairs'].append(r)
            if primary and r['side']!='both':
                local['primary'].append(r)
                routes.append((pairs.index((r['arm'],r['reference'],r['scope'])),1+w.SIDES.index(r['side']),r))
        elif primary:
            local['sizes'].append(r)
    if len(local['primary'])!=4 or len(local['terminal'])!=2 or len(local['all_pairs'])!=len(pairs)*3:
        raise ValueError('Missing T4 contrast')
    for r in original.verified_rows(src,'years.csv'):
        if (r['arm'] in (stats.ADAPT,stats.FULL,'context.ridge_all34','context.hist_all34')
            and r['reference'] in (*stats.BOTH,stats.INTRA,stats.FULL,'context.ridge_minute','context.hist_minute',
                                  'context.ridge_base8','context.hist_base8')):
            local['years'].append(r)
    daily=np.load(src/'daily.npy',mmap_mode='r',allow_pickle=False)
    if daily.shape!=(len(pairs),3,5,len(sm['dates'])):
        raise ValueError('Changed uncertainty grid')
    entries.extend(stats.intervals(daily,routes,compare.weights))
    del daily
    if name==P:
        for policy in compare.parent.order:
            compare.parent.read(policy)
        original.check(ledger,cat)
        checks=dict(stock_days=len(compare.base['day']),plans=compare.parent.size,
                    pointers=compare.parent.size*len(compare.parent.order),events=len(compare.parent.plan))
    else:
        checks=compare.check(cat,name,output)
    for target,rows in local.items():
        for r in rows:
            r.update(theme=name,theme_cn=LABELS[name])
        output[target].extend(rows)
    output['coverage'].append(dict(theme=name,theme_cn=LABELS[name],**coverage))
    return dict(**checks,ledger=cat.key,ledger_sha=sm['receipt'],score=score,score_sha=storage.file_hash(src/'manifest.json'),
                history=history,arms=len(cat.arms),pairs=len(pairs),families=len(local['families']))


def build(key,trial,manifest,parent,children,tmp,meter):
    output=defaultdict(list)
    entries=[]
    compare=pair.ParentComparison(key,parent)
    health={}
    for name in THEMES:
        health[name]=read_theme(name,children[name],compare,output,entries,manifest['coverage'][name])
        gc.collect()
        state=w.guard(meter)
        w.emit('checked',theme=name,plans=health[name]['plans'],working=state['process_peak_working_set_bytes'])
    parent_entries=[]
    parent_output=defaultdict(list)
    parent_check=read_theme(P,parent_context(key,manifest,parent),compare,parent_output,parent_entries,manifest['coverage']['parent'])
    union=compare.finish(output)
    decision=original.simultaneous(entries)
    parent_decision=original.simultaneous(parent_entries)
    for k,items in parent_output.items():
        if k!='coverage':
            output['parent_'+k]=items
    parent_local={k:[r for r in parent_output[k] if r.get('quantity','all')=='all']
                  for k in ('primary','execution','terminal')}
    output['parent_industry']=[dict(r,name=LABELS[P]) for r in original.evidence_rows(parent_local)]
    if (union['unique']!=manifest['coverage']['union']['oof_plans']
        or union['theme_plans']!=sum(r['plans'] for r in health.values())):
        raise ValueError('Membership or overlap error')
    for name in THEMES:
        local={t:[r for r in output[t] if r['theme']==name and r.get('quantity','all')=='all']
               for t in ('primary','execution','terminal')}
        for r in original.evidence_rows(local):
            r.update(theme=name,name=LABELS[name])
            output['industry'].append(r)
    for k,label in (('union','去重后的细分覆盖'),('parent','完整科技板块')):
        output['coverage'].append(dict(theme=k,theme_cn=label,**manifest['coverage'][k]))
    if len(output['industry'])!=2*len(THEMES) or len(output['families'])!=len(THEMES)*len(book.GROUPS):
        raise ValueError('Incomplete technology report')
    for name,rows in output.items():
        book.csvfile(tmp/(name+'.csv'),rows,None if rows else ['theme','orders'])
    counts=Counter(r['conclusion'] for r in output['industry'])
    info=dict(binding=key,parent=parent.key,first_minute=getattr(parent.ref,'first_minute',60),scope=REVIEW,gate=decision,parent_gate=parent_decision,parent_check=parent_check,verified=health,overlap=union,
              summary=dict(conclusions=dict(counts),chains=len(output['families']),
                  fit_origins=sum(r['fit_origins'] for r in output['families']),
                  fold_slots=sum(r['origins'] for r in output['families']),
                  history_parts=len(output['full_history_108']),
                  history_parameters=sum(r['parameters'] for r in output['full_history_108']),
                  pairs=len(output['all_pairs']),pointers=sum(v['pointers'] for v in health.values())))
    markdown(tmp,output,info)
    w.seal(tmp,trial.key,**info)


def write_summary(key,mode):
    meter=JobMeter()
    spec,manifest,parent,children=design(key)
    if mode=='plan':
        plan=dict(protocol=dict(spec['protocol'],stage='freeze group-wise comparisons before reading derived scores'),
                  config=spec,fit_identity=spec['fit_identity'],protocol_id=spec['protocol_id'])
        with study.track(w.scope(),'evaluation',plan,planned_fit=parent.fits['context'],weight=.5) as t:
            t.result=dict(summary=storage.digest(dict(stage='evaluation',spec=spec)),new_bytes=0,new_fits=0,
                          themes=len(children),chains=len(children)*len(book.GROUPS))
            w.emit('registered_comparisons',attempt=t.attempt,**t.result)
        return
    with study.track(w.scope(),'evaluation',spec,planned_fit=parent.fits['context'],weight=.5) as trial,threadpool_limits(limits=1):
        target=w.path('analysis','reports',trial.key)
        w.emit('report_registered',attempt=trial.attempt,identity=trial.key)
        with single_writer(target.parent/('lock-'+trial.key)):
            if mode=='verify' and not target.is_dir():
                raise ValueError('No completed technology report to verify')
            published=storage.publish(target,lambda tmp:build(key,trial,manifest,parent,children,tmp,meter))
            m=w.verify(target,trial.key)
            source=parent_context(key,manifest,parent)
            if (m['parent_check']['ledger_sha']!=storage.file_hash(book.where(parent,P)/'manifest.json')
                or m['parent_check']['score_sha']!=storage.file_hash(stats.folder(source[1],P)/'manifest.json')):
                raise ValueError('Changed parent results')
            for t,c in children.items():
                proof=m['verified'][t]
                if (proof['ledger_sha']!=storage.file_hash(book.where(c[0],P)/'manifest.json')
                    or proof['score_sha']!=storage.file_hash(stats.folder(c[1],P)/'manifest.json')):
                    raise ValueError('Changed reported source')
        trial.result=dict(summary=trial.key,new_fits=0,new_bytes=storage.tree_bytes(target) if published else 0,
                          resources=meter.snapshot(),counts=m['summary'])
        w.emit('report_complete',attempt=trial.attempt,location=str(target),**trial.result)



def market(minute):
    h,m=divmod(9*60+30+int(minute),60)
    return f'{h:02d}:{m:02d}'


def markdown(tmp,output,info):
    start=info['first_minute']
    c=info['summary']
    area={r['theme']:r for r in output['coverage']}
    union=area['union']
    sub=output['industry']
    parent=output['parent_industry']
    fmt=original.delta
    pct=original.pct
    table=original.mdtable
    lines=[f"# T4 科技执行择时 · 最早 {market(start+1)} 开始模拟成交",'',
        f"普通买卖计划在美东 {market(start)} 首次判断，正常延迟 1 分钟，压力延迟 2 分钟。"
        f"正常交易日最迟 15:53 决定，提前收盘日最迟 12:53。每笔只能启动一次，连续尝试 5 分钟。"
        f"立即执行和多等 10 分钟两项对照，正常情形分别从 {market(start+1)} 和 {market(start+11)} 开始尝试。",'',
        f"9 组去重后覆盖 {union['oof_names']} 只证券、{union['oof_stock_days']:,} 个折外股票交易日和 {union['oof_plans']:,} 笔模拟计划。"
        f"其中 {union['multi']:,} 个股票交易日同时属于多个主题。各组独立拟合，订单不能跨组相加。"
        f"两方向共 {len(sub)} 项历史判定，"+'，'.join(f'{k} {v} 项' for k,v in c['conclusions'].items())+'。','',
        '## 模型在做什么','',
        '证券、买卖方向、股数已经确定。每个决策分钟只读取当时已知信息，估计现在启动与再等的成本差。'
        '比较费用、滑点和收盘时未成交余量的机会成本，成本节省为正表示改进。'
        '正常情形每分钟参与率 1%，费用 1 基点，滑点 5 基点。压力情形参与率 0.5%，滑点 10 基点。','',
        '分钟线从本分钟开始计 2 分钟后可用。'
        +('09:59 只能看见 28 根已发布分钟线。能表达缺失值的模型保留头两次判断，必须看全 30 根的模型最早 10:01 出分，旧二选一对照仍按自己的历史时钟出分。' if start==clock.FIRST else '此处为重新训练的原窗口对照，使用原先 10:30 的首次判断。'),'',
        '34 个日频输入由 8 个基础字段、9 个路径信号、4 个同业信号及 13 个可用性标记构成。'
        '保持原先的同业计算口径。按组、按方向筛选的改变发生在拟合阶段。'
        '主策略在岭回归和直方图提升树、纯分钟与 5 种叠加日频输入之间选择，仅用当前折之前的验证数据。'
        '可选日频输入为基础 8 列、路径 26 列、同业 16 列、全部 34 列、用该组历史挑选的 16 列。'
        '资料不足时回退到有依据的简单方法，所列覆盖率与结果含回退。','',
        '## 细分历史结果','',
        '两项基准都必须在正常和压力情形节省至少 1 基点，成交比例下降不超过 0.5 个百分点。'
        '每项至少 60 日且 200 笔，按日等权、5 个交易日分块重采样 400 次。'
        '对细分组、方向、基准、情形及两个指标取联合 95% 界限。其他配对区间为探索性结果。'
        '母行业单独计算，未与细分组或另一时钟合并校正。下表各对数字依次为正常和压力下节省的基点。','']
    lines+=table(['范围','方向','可比计划','较立即','较等十分钟','正常成交比例','直接使用候选','历史判定'],
        [[r['name'],r['direction'],f"{int(r['orders']):,}",fmt(r['vs_now_bp'])+' / '+fmt(r['stress_vs_now_bp']),
          fmt(r['vs_wait10_bp'])+' / '+fmt(r['stress_vs_wait10_bp']),pct(r['confirmed_fill']),pct(r['direct34_share']),r['conclusion']]
         for r in parent+sub])
    lines+=['## 与同一时钟的科技母行业比较','',
       '相同股票、日期、方向和数量，使用同一行情与基准。按原始订单配对，正数为细分模型相对母行业节省的基点。'
       '去重结果要求该笔的全部细分组均可比较，再在同一笔内平均差值。它是统计描述，不能当作可交易的组合。','']
    lines+=table(['范围','方向','配对','正常节省及 95% 区间','压力节省','正常成交差（百分点）','改变启动时间'],
        [[LABELS[r['theme']],original.SIDE[r['side']],f"{r['orders']:,}",original.interval(r),fmt(r['stress_saved_bp']),
          original.display(r['base_fill_delta'],3,100,True),pct(r['changed_share'])] for r in output['vs_xlk']
         if r['arm']==stats.ADAPT and r['quantity']=='all' and r['side']!='both'])
    lines+=['## 什么时间启动','',
        '下表按原始计划计数。首次表示第一分钟决定启动。中位时间按正常执行延迟换算为最早可尝试成交的时间，仍可能部分成交、完全未成交或缺少证明。','']
    lines+=table(['范围','买卖','首次启动','10:30 前决定','正常开始时间中位数','到截止才启动','终点选择'],
        [[LABELS[r['theme']],original.SIDE[r['side']],pct(r['first']/r['orders']),pct(r['pre_1030_decisions']/r['orders']),
          market(start+1+r['p50_min']),pct(r['deadline']/r['orders']),
          next(y['terminal_branch'] for y in (parent if r['theme']==P else sub)
             if y['direction']==original.SIDE[r['side']] and y['name']==LABELS[r['theme']])] for r in output['decision_times']
         if r['quantity']=='all' and r['side']!='both'])
    lines+=['## 可用范围与复核','']
    lines+=table(['范围','训练池股票日','缺分钟或起点不可用','折外证券','折外股票日','具备 34 列','最早','最晚'],
         [[r['theme_cn'],r['train_stock_days'],r['minutes_missing'],r['oof_names'],r['oof_stock_days'],r['oof34'],
           r['first'],r['last']] for r in output['coverage']])
    lines += [f"细分部分核验 {c['chains']} 条训练链、{c['fold_slots']:,} 个计划折位置和 {c['fit_origins']:,} 个有拟合的折位置，含末次拟合。"
         f"另有 {c['history_parts']} 个全历史 108 分支。末次选择和全历史拟合不用于给自身打分。",'',
         '完整共同样本与区间见 primary.csv，分股数见 sizes.csv，年度见 years.csv，部分成交及机会成本见 execution.csv。'
         '细分与母行业配对见 vs_xlk.csv、vs_xlk_years.csv。全部方法见 all_pairs.csv，选择和具体本地字段见 terminal.csv，母行业表带 parent_ 前缀。','',
         '只使用 2026 年以前已暴露的开发历史。存量数据覆盖与先前探索限制外推，少数证券、缺少日频输入和主题交叉都可能影响结果。'
         '实际资金、在途、持仓与税后账户均未回放，最低已测可执行资金未确定，当前无建议使用金额。','',
         f"输入索引 {info['binding']}。母行业账本 {info['parent']}。"]
    (tmp/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    p=ArgumentParser()
    p.add_argument('binding')
    p.add_argument('mode',choices=['plan','report','verify'])
    a=p.parse_args()
    write_summary(a.binding,a.mode)


if __name__=='__main__':
    main()
