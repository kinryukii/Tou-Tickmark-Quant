"""Publish the industry repair comparison with its own input and fold lineage."""
from collections import defaultdict
import gc
import hashlib
import json

from . import (storage,study,t3_continuous as api,t3_continuous_market as market,t3_continuous_anchor as anchor,
               t3_continuous_compare as compare,t3_long_inputs as li,t3_long_report as base,t3_long_tables as tables,
               t3_long_explanation as notes,t3_long_duration as duration,t3_long_three as triple,t3_sector_plan as plan)
from . import t3_optimized_compare as efficient
from .layout import safe_child
from .resources import JobMeter

NAME='continuous-report'
RULES=dict(target='T3',design=li.NAME+'-'+NAME,cutoff_exclusive=li.END,market=market.RULES,
           comparison=compare.CONFIG,stage='exposed development extension after discovering lost sector ETF continuity',
           references='native = identical grid and constituents before ETF replacement, never a new holdout',
           count='new unique model summaries only, including terminal fits but excluding historical references')


def inventory(layout,b,ek):
    args=layout,b,ek
    _,meta=market.panels(*args)
    calendar=sorted(meta['calendar'])
    entries,prior,hashes,sources={},{},{},{}
    for part,task in api.METRICS.items():
        key,spec,roots,inputs=efficient.design(*args,task)
        expected=set(plan.ACTIVE if task in ('coverage','minutes') else plan.PRIMARY)
        r=storage.read(safe_child(roots['results'],'receipt.json'))
        if (set(spec['protocol']['cohorts'])!=expected or spec['protocol']['cutoff_exclusive']!=li.END
            or r!=dict(evaluation=key,protocol_id=spec['protocol_id'],fit_identity=spec['fit_identity'],
                       classification='exploratory_development',metrics=li.digest_key(r['metrics']))):
            raise ValueError('Unverified continuous assessment '+task)
        sources[part]=(roots['results'],r,expected)
        for tag,(fit,paths,m) in inputs.items():
            checksum=storage.digest(m)
            if (m['fit']!=fit or spec['fit_identity'][tag]!=dict(fit=fit,manifest=checksum)
                or hashes.setdefault(fit,checksum)!=checksum):
                raise ValueError('Mismatched continuous predecessor')
            if tag in ('original','prior'):
                target=prior
            else:
                target=entries
            entry=target.setdefault(fit,dict(summary=m,references=[],roots=paths))
            entry['references'].append((part,tag))
        print('continuous assessment',task,len(expected),flush=True)
    fit,_,roots,_=anchor.design(*args)
    m=base.checks.checked_group(roots,fit,'sector')
    hashes[fit]=storage.digest(m)
    entries[fit]=dict(summary=m,roots=roots,references=[('benchmark','sector')])
    if (prior.keys()&entries.keys() or len(prior)!=2 or
        len(entries)!=len(compare.models.METHODS)+len(compare.models.core.CORE)+2):
        raise ValueError('Duplicate, missing or unregistered T3 models')
    spec=dict(protocol=RULES,protocol_id=storage.digest(RULES),fit_identity=hashes,prior=sorted(prior),
          source={k:storage.digest(v[1]) for k,v in sources.items()},panel=meta['id'],input=storage.digest(b),
          calendar=[calendar[0],calendar[-1],len(calendar)],early=ek,
          code=[storage.file_hash(p) for p in (__file__,api.__file__,base.__file__,duration.__file__,
                      notes.__file__,tables.__file__,*efficient.CODES,*efficient.REVIEW_CODES)])
    key=storage.digest(dict(stage='evaluation',spec=spec))
    return key,spec,li.path(layout,'analysis',NAME,key),sources,entries,prior


def history(layout,b,ek,entries,prior):
    views={}
    for source,kind,tag in [(entries,'repaired','long'),(prior,'prior','short')]:
        for fit,v in source.items():
            if ('compare-sector',kind) in v['references']:
                views[fit]=dict(v,references=[('compare-sector',tag)])
    if len(views)!=2:
        raise ValueError('Both fitted panels required')
    records=base.training_rows(views)
    rows=[]
    for tag,ready in [('short',base.deep.panels(layout,b,ek)),('long',market.panels(layout,b,ek))]:
        for n in plan.ACTIVE:
            d=base.deep.Extended(layout,b,ready,n)
            p=d.p
            use=p.fit_mask(len(d.days))&(p.sector==p.code[n])
            for k in (('main','long') if n!=plan.SHORT else ('main',)):
                ix=use if k=='main' else use&p.joint
                item=records[n,tag+'-'+k]
                title=('补后' if tag=='long' else '补前')+('-短窗' if n==plan.SHORT else '-共同32' if k=='long' else '-增强34')
                rows.extend(duration.reconcile(n,title,item,d.days,d.asset[ix],p.day[ix],p.maturity[ix]))
            del d,p
            gc.collect()
    if sum(r[6] for r in rows)!=sum(v['rows'] for v in records.values()):
        raise ValueError('Annual counts do not reconcile')
    return records,rows


def new_coverage(groups,records):
    sample=[]
    expanded=[]
    ledger=[]
    names=(*notes.ORDER,plan.SHORT)
    for n in names:
        old=records[n,'short-main']
        new=records[n,'long-main']
        s=groups[n]['terminal_support']['custom' if n==plan.SHORT else 'enhanced']
        if (s['rows'],s['first'],s['last'],s['last_mature'])!=(new['rows'],new['first'],new['last'],new['latest']):
            raise ValueError('Terminal sample audit inconsistent '+n)
        full=records.get((n,'long-long'),{})
        sample.append([notes.label(n),old['rows'],new['rows'],new['rows']-old['rows'],new['dates'],
                      new['assets'],new['first'],new['last'],full.get('rows')])
        r=groups[n]['restored']
        if r['prior_days']-r['lost']+r['new_days']!=r['current_days']:
            raise ValueError('Unexplained date count')
        expanded.append([notes.label(n),r['prior_days'],r['current_days'],r['lost'],r['new_days'],r['new_paired'],
                         r['new_vs_rs20'],r['all_vs_rs20']['high']])
        ledger.append([n,r['arm'],old['rows'],new['rows'],full.get('rows'),*[
             r[k] for k in ('prior_rows','current_rows','same_candidates','newly_scored','no_longer_scored',
                 'prior_days','current_days','lost','new_days','new_paired','first_new','last_new','new_vs_rs20','years')]])
    table=tables.table('行业 预测方法 补前成熟 补后成熟 共同32 补前评分 补后评分 共同评分 新有预测 失去预测 '
                       '补前排名日 补后排名日 减少日 新增日 新增有结果 首个新增日 末个新增日 新增对强弱高成本净差 逐年新增',ledger)
    return table,'\n\n'.join([
       '## 恢复了哪些样本',
       '行业成员和个股日线保持不变。用同一来源的未复权开收盘，按生效日处理现金分红和拆股。'
       '六个主行业的前后记录数取 34 列特征齐全、相对标签已成熟的训练样本。'
       '共同 32 指同时满足旧量价特征历史要求的记录。末行只用四项短窗。日期指决策日。',
       notes.grid('行业 补前 补后 增加 交易日 证券数 首日 末日 共同32',sample),
       '下表按 34 列等权模型统计至少两只股票有预测的日期，日常消费按短窗岭回归。'
       '先判断能否排名，再检查结果。新增日和全部日净差均以 20 日相对强弱为基准，单位为基点。'
       '换股成本按完整时间顺序计算后再取新增日。新增日没有补前预测作直接对照。',
       notes.grid('行业 补前排名日 补后排名日 减少日 新增日 新增有结果 新增日净差 全部日净差',expanded),
       '可核对[逐年样本](years.csv)、[新增覆盖](restored.csv)、[逐项输入](input_columns.csv)和[候选缺失原因](compare-sector_reasons.csv)。'])


def blend_review(groups):
    """Separate changes in probability loss from changes in the selected stock."""
    rows=[]
    for n in notes.ORDER:
        m=groups[n]['models']
        ps=m['probabilities']
        row=[notes.label(n)]
        for key in ('C_logistic-logistic','C_gam-gam','Pool2Learned-Pool2Equal'):
            v=ps[key]
            delta=v.get('brier_gain')
            if delta is not None and v.get('reference_rows')!=v.get('rows'):
                raise ValueError('Unpaired Brier comparison '+n+' '+key)
            row.extend([v.get('reference_rows',0),f'{delta:+.6f}' if delta is not None else None])
        q=m['selection']['Pool2Learned_relative-Pool2Equal_relative']
        rows.append([*row,q['days'],q['high']])
    tech=groups['XLK']['models']['selection']
    experiments=[]
    for code,label in [('F01','稀疏权重'),('F02','只做排序'),('F03','历史可靠性'),('F04','按市场状态收缩')]:
        r=tech[code+'_relative-AB34']
        experiments.append([code+' '+label,*[r[k] for k in ('days','different','gross','normal','high')]])
    return '\n\n'.join([
        '### 校准和模型组合',
        '前三组对照分别看逻辑回归、广义加性模型校准前后，以及第二套组合学习权重对等权。'
        '用同一批可观测的个股五日方向，先在日内平均，再按日期等权。Brier 改善为原始分数减新分数，正值表示概率误差下降。'
        '最后两列在可选股的日期上单独比较第二套组合学习权重与等权的五日高成本净差，单位为基点。',
        notes.grid('行业 逻辑行 逻辑改善 加性行 加性改善 组合行 组合改善 选股日 选股净差',rows),
        '科技股四种融合方法分别与 34 列等权基准配对。共同日由各自覆盖决定，'
        '表中为五日收益差，单位为基点。只作已使用历史上的描述性比较，不能据此挑出独立样本的优胜模型。',
        notes.grid('科技方法 配对日 改选日 毛差 常规成本净差 高成本净差',experiments),
        '见[概率与分布误差](models-sector_diagnostics.csv)、[选股配对](models-sector_selection.csv)'
        '与[逐模型缺失原因](models-sector_audit.csv)。'])


def describe(summary,sections):
    n=summary['counts']
    a=summary['reconciliation']
    start,last,days=summary['calendar']
    original=summary['support']
    ledger=notes.grid('评价 组数 原始记录',[[k,v['groups'],'[逐项对照]('+v['path']+')']
                             for k,v in summary['studies'].items()])
    return '\n\n'.join([
       '# T3 行业 ETF 连续行情重训',
       f"**{start} 至 {last}，{days:,} 个决策日。** 六行业 34 列期末训练样本从 {original['old']:,} 增至 "
       f"{original['new']:,}，日常消费从 {original['old_short']:,} 增至 {original['new_short']:,}。"
       f"核对受保护的 {a['protected_rows']:,} 条记录及其字段。"
       f"恢复 {a['additional_labels']:,} 个相对标签。原有 {a['paired_y']:,} 个标签的最大变化为 {a['max_prior_delta_bp']:.3g} 个基点。",
       '本版单独重训一级行业。科技主题、单只基金成分组和长短训练区间对照保留在初版研究中。'
       '两版可比较的旧版预测均来自相同长区间，表中 native 表示本次修复前的行业版本。',
       sections['coverage'],sections['compare-sector'],
       '## 严格配对选股',
       '直方图提升树先固定训练和打分名单。按原先的选择和成本，只取三种首选股都能观察到结果的日期。'
       '表中为五日高成本净差，基点。区间同时校正同组内三种配对的两个方向。',
       sections['three'],
       '九种方法的比较先固定所有方法均能评分的候选，再要求九个首选结果都可观测。'
       '8 项对强弱一列以 20 日强弱为基准，随后七列均与 8 项等权比较。每组的十五项对照同时校正。',
       sections['same-sector'],
       '## 盘中修正',
       '用上一交易日的完整日线，从纽约时间 10 时起每半小时复核。只读复核前已结束的分钟，'
       '执行分钟开盘只用于计算目标。残差树只学习已成熟的历史折外误差。'
       '不同分钟方案共用复核时点，先在每天内平均，再按日等权。完整分钟一列仅比较无缺口的路径。'
       '见[逐时点](intraday-sector_clock.csv)、[缺失原因](intraday-sector_clock_coverage.csv)与[期末输入](minute_terminal.csv)。',
       sections['intraday-sector'],
       '## 不同模型的结果',
       '首表各列在各自的共同样本上与 34 列等权模型配对。净差以基点计。'
       '评分数量、方向概率、逐日误差、分布损失和缺失情况均按各自单位保留。',
       sections['models-sector'],sections['blend'],sections['numerics-sector'],sections['iterations-sector'],
       '## 复核范围',
       f"本版共 {summary['fit_manifests']} 个新拟合版本，核对日频 {n['日频']:,}、盘中 {n['盘中']:,}、"
       f"行业基准 {n['基准']:,} 次估计器拟合。合计 {n['合计']:,} 次，含期末 {n['期末']:,} 次。"
       '同一训练版本只计一次，跨折和模型内部的拟合分别计数。旧版比较基准不重复计入。'
       '见[模型清单](fits.csv)、[报告索引](index.json)与[核验回执](receipt.json)。',
       '联合校准、模型组合、科技股融合及后续评估沿用相同训练方法，采用按列读取、按行保存已成熟损失和按日检索的计算实现。'
       '盘中选股先在全体同口径候选中确定胜者，随后按完整日历核算五日换仓。未观测到胜者的收益时不另选。'
       '计算性能对照另见 DATA 的 T3 数据说明。',
       '时间窗口已用于开发。日线收盘后五分钟、分钟线结束后视为可用。'
       '不要求当年接收回执，仍按公开申报、有效成员和已成熟标签限定历史训练。'
       '2026 年行情和目标、MOOMOO 及正式测试均不在本研究内。'
       '首次排查遇到的两条超界 ASML 公告日期元数据不参与补证和拟合。'
       '五日结果有重叠，不能直接相加或年化，未包含账户税费和资金约束。当前无建议使用金额。',
       ledger])


def content(layout,b,ek,request):
    key,spec,folder,sources,entries,prior=request
    fits=base.census(entries)
    samples,annual=history(layout,b,ek,entries,prior)
    csv={'fits.csv':tables.table('频率 拟合版本 汇总摘要 引用 分折及期末拟合数 期末拟合数',fits),
         'years.csv':tables.table('行业 分支 年 首日 末日 证券数 成熟行 成熟日 多证券日 末次标签时间 总样本达标',annual),
         'minute_terminal.csv':tables.table('组别 开盘后分钟 纽约时点 阶段 输入 成熟行 成熟日 多证券日 末次成熟时间 达标 拟合数',
                                  duration.minutes(entries,sector_only=True)),
         'input_columns.csv':tables.table('输入组 序号 字段 含义',(v for v in base.columns() if v[0]!='细分14'))}
    sections={}
    refs={}
    retried=None
    for part,source in sources.items():
        groups=base.extract(part,source)
        csv.update(tables.build(part,groups))
        f,r,_=source
        refs[part]=dict(evaluation=r['evaluation'],metrics=r['metrics'],groups=len(groups),
            path=base.link(folder,safe_child(f,'evaluation.json')))
        if part=='compare-sector':
            csv['restored.csv'],sections['coverage']=new_coverage(groups,samples)
            threes={s:groups[s]['three'] for s in plan.PRIMARY}
            csv['compare-sector_three.csv']=tables.table(triple.HEADER,triple.rows(threes))
            sections['three']=notes.triplets('sector',threes)
            sections[part]=notes.sector(groups,continuous=True)
            del threes
        elif part=='iterations-sector':
            retried=groups
        else:
            sections[part]=notes.render(part,groups)
        if part=='models-sector':
            sections['blend']=blend_review(groups)
            baseline={name:v['models']['points']['mlp']['paired'] for name,v in groups.items()}
            sections['iterations-sector']=notes.iterations('sector',retried,baseline)
        del groups
        gc.collect()
    counts=defaultdict(int)
    for freq,_,_,_,n,last in fits:
        counts[freq]+=n
        counts['期末']+=last
        counts['合计']+=n
    audit=[market.checked(layout,b,ek,part)[2]['audit'] for part in market.BLOCKS]
    reconciliation={k:sum(v[k] for v in audit) for k in ('protected_rows','paired_y','additional_labels')}
    reconciliation['max_prior_delta_bp']=max(v['max_prior_delta_bp'] for v in audit)
    support={}
    for title,tag in [('old','short-main'),('new','long-main')]:
        support[title]=sum(samples[n,tag]['rows'] for n in plan.PRIMARY)
        support[title+'_short']=samples[plan.SHORT,tag]['rows']
    summary=dict(evaluation=key,classification='exploratory_development',protocol_id=spec['protocol_id'],
                 input=spec['input'],panel=spec['panel'],early=ek,calendar=spec['calendar'],
                 studies=refs,counts=dict(counts),fit_manifests=len(fits),cutoff_exclusive=li.END,
                 tables={name:n for name,(_,n) in csv.items()},formal_test=False,account=False,
                 support=support,reconciliation=reconciliation)
    outputs={name:payload for name,(payload,_) in csv.items()}
    outputs['report.md']=describe(summary,sections).encode('utf-8')
    outputs['index.json']=storage.encode(summary)
    hashes={name:hashlib.sha256(payload).hexdigest() for name,payload in outputs.items()}
    outputs['receipt.json']=storage.encode(dict(report=key,protocol=spec,files=hashes))
    return outputs,summary


def run(layout,b,ek,*,verify=False):
    meter=JobMeter()
    request=inventory(layout,b,ek)
    key,spec,folder,_,entries,_=request
    before=storage.tree_bytes(folder)
    with study.track(li.scope(layout),'evaluation',spec,planned_fit=next(iter(entries))) as trial:
        li.record(trial)
        if trial.key!=key or trial.classification!='exploratory_development':
            raise ValueError('Incorrect historical scope')
        files,summary=content(layout,b,ek,request)
        def publish(tmp):
            for name,payload in files.items():
                safe_child(tmp,name).write_bytes(payload)
        if not verify:
            storage.publish(folder,publish)
        base.check_files(folder,files)
        trial.result=dict(evaluation=key,protocol_id=spec['protocol_id'],metrics=storage.digest(summary),
                 classification=trial.classification,files=len(files),new_fits=0,
                 new_bytes=storage.tree_bytes(folder)-before,resources=meter.snapshot())
        print(json.dumps(trial.result,ensure_ascii=False),flush=True)
        return dict(evaluation=key,files=len(files),counts=summary['counts'],folder=str(folder))
